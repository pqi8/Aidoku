#!/usr/bin/env python3
"""
Locked Full-Chapter Sequential Pipeline Evaluator for Aidoku (/goal 9.4).

Evaluates real sequential held-out chapters (8 unseen chapters:
4 KO + 4 ES, 24 bubbles/chapter = 192 bubbles = 48 realistic 4-bubble pages) across:
  1. Current Aidoku pipeline (5 EN-only prev lines, no title/genres/lookahead/Pass-2)
  2. Rich-context + lookahead + bilingual rolling context
  3. Rich-context + Pass-2 scene editor
  4. Frontier ceiling (`gemma4:31b` with full chapter context)

Grades every page against the official/reference English chapter using DUAL judges
(`gemma4:26b` + `qwen3.5:9b`) on the 1-10 WEBTOON/Lezhin localization editor rubric,
with 95% bootstrap confidence intervals, visible judge failure tracking (zero silent
fallback scores), optional blinded A/B pairwise comparison, and objective chrF++/BLEU.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aidoku_prompts import (
    build_local_prompts,
    build_v6_editor_prompts,
    build_v6_rich_prompts,
    clean_single_response,
    parse_batch_response,
    sanitize_line,
)
from build_v6_dataset import extract_deterministic_glossary
from eval_gguf_metal import chrf_pp, corpus_bleu

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LLAMA_SERVER_BIN = "/Users/pqi-mbp/aidoku-translation-train/tools/llama-b12887/llama-server"
DEFAULT_EVAL_PATH = Path("/Users/pqi-mbp/aidoku-translation-train/datasets/v6_eval/chapter_eval_v6.jsonl")
DEFAULT_OUT_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/datasets/v6_eval/runs")


def load_chapters(path: Path, max_bubbles_per_chapter: int = 24) -> list[dict[str, Any]]:
    chapters = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for ch in chapters:
        ch["bubbles"] = ch["bubbles"][:max_bubbles_per_chapter]
    return chapters


def gate0_clean_ocr(text: str, lang: str) -> str:
    s = sanitize_line(text)
    if lang == "ko":
        s = re.sub(r"^7,\s*(?=[\uAC00-\uD7A3])", "그, ", s)
        s = re.sub(r"^0,\s*(?=[\uAC00-\uD7A3])", "어, ", s)
        s = re.sub(r"^0(?=[\uAC00-\uD7A3]{2,})", "", s)
    elif lang == "es":
        s = re.sub(r"¡[Ii](s[ií]|no|qu[eé]|espera|mierda|vaya|vamos|claro|basta)\b", r"¡\1", s)
        s = re.sub(r"\b¡Isí\b", "¡Sí", s)
    return s.strip()


def normalize_chapter_sources(
    raw_srcs: list[str],
    lang: str,
    *,
    ocr_bin: str = "",
) -> list[str]:
    if not raw_srcs:
        return []
    if ocr_bin:
        payload = json.dumps([{"language": lang, "text": s} for s in raw_srcs], ensure_ascii=False).encode("utf-8")
        res = subprocess.run([ocr_bin, "--normalize-stdin"], input=payload, check=True, capture_output=True)
        decoded = json.loads(res.stdout.decode("utf-8"))
        if len(decoded) != len(raw_srcs):
            raise RuntimeError(f"OCR binary returned {len(decoded)} items for {len(raw_srcs)} inputs")
        return [sanitize_line(item["normalized"]) for item in decoded]
    return [gate0_clean_ocr(s, lang) for s in raw_srcs]


def build_rich_translate_prompt(
    srcs: list[str],
    lang: str,
    title: str,
    genres: list[str],
    prev_pairs: list[tuple[str, str]],
    next_srcs: list[str],
    glossary: list[str] | None = None,
) -> tuple[str, str]:
    return build_v6_rich_prompts(
        srcs,
        src_lang=lang,
        title=title,
        genres=genres,
        glossary=glossary,
        prev_pairs=prev_pairs,
        next_bubbles=next_srcs,
    )


def build_scene_editor_prompt(
    srcs: list[str],
    drafts: list[str],
    lang: str,
    title: str,
    genres: list[str],
    prev_pairs: list[tuple[str, str]],
    glossary: list[str] | None = None,
) -> tuple[str, str]:
    return build_v6_editor_prompts(
        srcs,
        drafts,
        src_lang=lang,
        title=title,
        genres=genres,
        glossary=glossary,
        prev_pairs=prev_pairs,
    )


def build_glossary_prompt(srcs: list[str], drafts: list[str], lang: str, title: str, genres: list[str]) -> tuple[str, str]:
    lang_name = "Korean" if lang == "ko" else "Spanish"
    sys_p = (
        "Extract a concise comic Series Bible glossary from this chapter excerpt. "
        "List ONLY named characters (source spelling -> English spelling, gender, role/honorifics) "
        "and key recurring terms/tone notes, 1 bullet per line, max 8 bullets. No preamble."
    )
    lines = "\n".join(f"{i}. {s} => {d}" for i, (s, d) in enumerate(zip(srcs, drafts), 1))
    usr_p = f"Series: {title} | Genres: {', '.join(genres[:5])}\n\n{lang_name} => Draft EN:\n{lines}"
    return sys_p, usr_p


def chat_llama_server(port: int, sys_p: str, usr_p: str, max_tokens: int = 768, think: bool = False) -> str:
    payload: dict[str, Any] = {
        "model": "local",
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
        "max_tokens": max_tokens,
    }
    if not think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(OPENER.open(req, timeout=180).read().decode("utf-8"))
    return (resp["choices"][0]["message"].get("content") or "").strip()


def chat_ollama(
    model: str,
    sys_p: str,
    usr_p: str,
    max_tokens: int = 768,
    think: bool = False,
    response_format: Any = None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "stream": False,
        "think": think,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
    }
    if response_format is not None:
        payload["format"] = response_format
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(OPENER.open(req, timeout=240).read().decode("utf-8"))
    return (resp["message"].get("content") or "").strip()


def start_llama_server(gguf_path: str, port: int = 18089, ctx: int = 4096, lazy_gemma4: bool = True) -> subprocess.Popen:
    cmd = [
        LLAMA_SERVER_BIN,
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-ngl", "99",
        "--jinja",
        "--no-context-shift",
        "-np", "1",
    ]
    if lazy_gemma4:
        cmd.extend(["--lazy-mode", "on"])
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("llama-server failed to become healthy within 120s")


def run_chapter_mode(
    chapters: list[dict[str, Any]],
    call_fn,
    *,
    mode: str,
    page_size: int = 4,
    editor_call_fn=None,
    editor_window: int = 12,
    use_glossary: bool = False,
    ocr_bin: str = "",
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """
    Modes:
      - 'baseline': current Aidoku prompt (5 EN-only prev lines, no title/genres/lookahead)
      - 'rich': Gate-0 OCR + Title/Genres + 10 bilingual prev pairs + 2-bubble raw lookahead
      - 'rich_pass2': 'rich' Pass 1 (+ optional chapter glossary) -> Pass 2 scene editor (12-bubble windows)
    """
    t0 = time.perf_counter()
    all_preds: dict[str, list[str]] = {}
    parse_ok = 0
    parse_tot = 0
    edit_ok = 0
    edit_tot = 0

    for ch in chapters:
        cid = ch["id"]
        lang = ch["src_lang"]
        title = ch["title"]
        genres = ch.get("genres") or []
        raw_srcs = [b["src"] for b in ch["bubbles"]]
        srcs = normalize_chapter_sources(raw_srcs, lang, ocr_bin=ocr_bin) if mode != "baseline" else raw_srcs

        # Pass 1: page-by-page translation
        drafts: list[str] = []
        prev_en: list[str] = []
        prev_pairs: list[tuple[str, str]] = []

        for i in range(0, len(srcs), page_size):
            chunk = srcs[i : i + page_size]
            nxt = srcs[i + page_size : i + page_size + 2]
            if mode == "baseline":
                sys_p, usr_p = build_local_prompts(chunk, prev_en[-5:], "gemma4_local", src_lang=lang)
            else:
                live_glossary = extract_deterministic_glossary(prev_en)
                sys_p, usr_p = build_rich_translate_prompt(chunk, lang, title, genres, prev_pairs, nxt, glossary=live_glossary)

            raw_out = call_fn(sys_p, usr_p, max_tokens=512)
            parse_tot += 1
            if len(chunk) == 1:
                parsed = [clean_single_response(raw_out)]
                parse_ok += 1
            else:
                parsed = parse_batch_response(raw_out, len(chunk))
                if parsed is not None:
                    parse_ok += 1
                else:
                    # Fallback single-bubble
                    parsed = []
                    for s_item in chunk:
                        s1, u1 = build_local_prompts([s_item], prev_en[-5:], "gemma4_local", src_lang=lang)
                        parsed.append(clean_single_response(call_fn(s1, u1, max_tokens=200)))

            drafts.extend(parsed)
            prev_en.extend(parsed)
            prev_pairs.extend(zip(chunk, parsed))

        final_lines = list(drafts)

        if mode == "rich_pass2":
            ed_fn = editor_call_fn or call_fn
            glossary = extract_deterministic_glossary(drafts) if use_glossary else []

            polished: list[str] = []
            ed_prev: list[tuple[str, str]] = []
            for i in range(0, len(srcs), editor_window):
                w_src = srcs[i : i + editor_window]
                w_drf = drafts[i : i + editor_window]
                es, eu = build_scene_editor_prompt(w_src, w_drf, lang, title, genres, ed_prev, glossary=glossary)
                e_out = ed_fn(es, eu, max_tokens=1024)
                edit_tot += 1
                ep = parse_batch_response(e_out, len(w_src)) if len(w_src) > 1 else [clean_single_response(e_out)]
                if ep is not None and len(ep) == len(w_src):
                    edit_ok += 1
                    polished.extend(ep)
                    ed_prev.extend(zip(w_src, ep))
                else:
                    polished.extend(w_drf)
                    ed_prev.extend(zip(w_src, w_drf))
            final_lines = polished

        all_preds[cid] = final_lines

    elapsed = time.perf_counter() - t0
    stats = {
        "elapsed_s": round(elapsed, 1),
        "ms_per_page": round(1000.0 * elapsed / max(parse_tot, 1), 0),
        "parse_rate": round(100.0 * parse_ok / max(parse_tot, 1), 1),
        "edit_parse_rate": round(100.0 * edit_ok / max(edit_tot, 1), 1) if edit_tot else None,
    }
    return all_preds, stats


def bootstrap_stats(values: list[float], *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    if not values:
        return {"mean": None, "se": None, "ci95": None, "n": 0}
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return {"mean": round(mean, 2), "se": 0.0, "ci95": [round(mean, 2), round(mean, 2)], "n": 1}
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    se = math.sqrt(var / n)
    rng = random.Random(seed)
    boot_means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "mean": round(mean, 2),
        "se": round(se, 3),
        "ci95": [round(lo, 2), round(hi, 2)],
        "n": n,
    }


def _build_eval_pages(
    chapters: list[dict[str, Any]],
    preds: dict[str, list[str]],
    window: int,
) -> list[tuple[str, int, str, str, str, list[str], list[dict[str, Any]], list[str]]]:
    eval_items = []
    for ch in chapters:
        cid = ch["id"]
        lang = ch["src_lang"]
        title = ch["title"]
        genres = ", ".join(ch.get("genres") or [])
        bubs = ch["bubbles"]
        pr = preds[cid]
        if len(pr) != len(bubs):
            raise ValueError(f"Prediction count mismatch for {cid}: expected {len(bubs)}, got {len(pr)}")
        for page_idx, i in enumerate(range(0, len(bubs), window)):
            prev_refs = [b["ref_en"] for b in bubs[max(0, i - 4) : i]]
            sl_b = bubs[i : i + window]
            sl_p = pr[i : i + window]
            eval_items.append((cid, page_idx, lang, title, genres, prev_refs, sl_b, sl_p))
    return eval_items


def grade_dual_judge(
    label: str,
    chapters: list[dict[str, Any]],
    preds: dict[str, list[str]],
    judges: tuple[str, ...] = ("gemma4:26b", "qwen3.5:9b"),
    window: int = 4,
    strict_judge: bool = False,
) -> dict[str, Any]:
    sys_p = (
        "You are a senior comic localization editor at WEBTOON/Lezhin grading an AI comic translation "
        "page-by-page against the official/reference English localization, in full story context. "
        "Score the AI translation from 1 to 10:\n"
        "10 = publishable official quality (natural idiom, right tone, exact meaning & pronouns)\n"
        "9 = near-official quality, only tiny stylistic preference differences\n"
        "8 = very good and natural, minor nuance or punchiness gap\n"
        "6-7 = understandable but stiff/literal, minor pronoun/tone slip\n"
        "4-5 = noticeable meaning, subject/object, or OCR-garble error\n"
        "1-3 = broken, hallucinated, or untranslated.\n"
        "Reply ONLY JSON: {\"score\": int}"
    )

    eval_items = _build_eval_pages(chapters, preds, window)
    judge_results: dict[str, dict[str, Any]] = {}
    per_page_by_judge: dict[str, dict[tuple[str, int], tuple[str, int]]] = {}

    for jm in judges:
        def grade_one(item):
            cid, page_idx, lang, title, genres, prev_refs, sl_b, sl_p = item
            lang_tag = lang.upper()
            prev_txt = ("Prior story lines: " + " | ".join(prev_refs) + "\n\n") if prev_refs else ""
            body = "\n".join(
                f"[{k}] {lang_tag}: {b['src']}\n    OFFICIAL: {b['ref_en']}\n    AI: {p}"
                for k, (b, p) in enumerate(zip(sl_b, sl_p), 1)
            )
            usr_p = f"Series: {title} ({genres})\n{prev_txt}{body}\n\nReply ONLY JSON: {{\"score\": int}}"
            last_err = ""
            for _ in range(3):
                try:
                    raw = chat_ollama(jm, sys_p, usr_p, max_tokens=60, think=False)
                    i0, i1 = raw.find("{"), raw.rfind("}")
                    if i0 < 0 or i1 <= i0:
                        raise ValueError(f"No JSON braces in {raw!r}")
                    obj = json.loads(raw[i0 : i1 + 1])
                    sc = max(1, min(10, int(obj["score"])))
                    return cid, page_idx, lang, sc, None
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(0.3)
            return cid, page_idx, lang, None, last_err or "Unknown judge failure"

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            res = list(ex.map(grade_one, eval_items))

        failures = [
            {"cid": cid, "page_idx": pidx, "lang": l, "error": err}
            for cid, pidx, l, sc, err in res
            if sc is None
        ]
        failed_count = len(failures)
        if failed_count > 0:
            print(
                f"[WARN] Judge {jm} failed {failed_count}/{len(eval_items)} pages for {label}: {failures[:3]}",
                file=sys.stderr,
                flush=True,
            )
        if strict_judge and failed_count > 0:
            raise RuntimeError(f"Strict judge mode: {jm} failed {failed_count} pages for {label}")
        if failed_count > 0.05 * len(eval_items):
            raise RuntimeError(
                f"Judge {jm} exceeded 5% failure threshold ({failed_count}/{len(eval_items)}) for {label}"
            )

        valid = [(cid, pidx, l, sc) for cid, pidx, l, sc, _ in res if sc is not None]
        ko_s = [float(sc) for _, _, l, sc in valid if l == "ko"]
        es_s = [float(sc) for _, _, l, sc in valid if l == "es"]
        all_s = [float(sc) for _, _, _, sc in valid]
        per_page_by_judge[jm] = {(cid, pidx): (l, sc) for cid, pidx, l, sc in valid}

        all_boot = bootstrap_stats(all_s)
        ko_boot = bootstrap_stats(ko_s)
        es_boot = bootstrap_stats(es_s)

        judge_results[jm] = {
            "all": all_boot["mean"],
            "ko": ko_boot["mean"],
            "es": es_boot["mean"],
            "ci95_all": all_boot["ci95"],
            "ci95_ko": ko_boot["ci95"],
            "ci95_es": es_boot["ci95"],
            "se_all": all_boot["se"],
            "graded_count": len(valid),
            "total_count": len(eval_items),
            "failed_count": failed_count,
            "failures": failures,
            "ge9_pct": round(100.0 * sum(1 for s in all_s if s >= 9) / len(all_s), 1) if all_s else None,
            "le6_pct": round(100.0 * sum(1 for s in all_s if s <= 6) / len(all_s), 1) if all_s else None,
            "page_scores": [
                {"cid": cid, "page_idx": pidx, "lang": l, "score": sc}
                for cid, pidx, l, sc in valid
            ],
        }

    # Combine per-page dual-judge scores cleanly (average across judges that graded each page)
    dual_page_all: list[float] = []
    dual_page_ko: list[float] = []
    dual_page_es: list[float] = []
    for cid, page_idx, lang, *_ in eval_items:
        scores_here = [
            per_page_by_judge[jm][(cid, page_idx)][1]
            for jm in judges
            if (cid, page_idx) in per_page_by_judge[jm]
        ]
        if scores_here:
            avg_page = sum(scores_here) / len(scores_here)
            dual_page_all.append(avg_page)
            if lang == "ko":
                dual_page_ko.append(avg_page)
            else:
                dual_page_es.append(avg_page)

    dual_boot_all = bootstrap_stats(dual_page_all)
    dual_boot_ko = bootstrap_stats(dual_page_ko)
    dual_boot_es = bootstrap_stats(dual_page_es)

    # Objective chrF++ / BLEU (both exact-case and case-insensitive for ALL-CAPS official lettering)
    refs_ko, hyps_ko, refs_es, hyps_es = [], [], [], []
    for ch in chapters:
        r = [b["ref_en"] for b in ch["bubbles"]]
        h = preds[ch["id"]]
        if ch["src_lang"] == "ko":
            refs_ko.extend(r)
            hyps_ko.extend(h)
        else:
            refs_es.extend(r)
            hyps_es.extend(h)

    mean_all = round(sum(v["all"] for v in judge_results.values()) / len(judge_results), 2)
    mean_ko = round(sum(v["ko"] for v in judge_results.values()) / len(judge_results), 2)
    mean_es = round(sum(v["es"] for v in judge_results.values()) / len(judge_results), 2)
    total_failed = sum(v["failed_count"] for v in judge_results.values())
    summary = {
        "label": label,
        "dual_all": mean_all,
        "dual_ko": mean_ko,
        "dual_es": mean_es,
        "dual_ci95_all": dual_boot_all["ci95"],
        "dual_ci95_ko": dual_boot_ko["ci95"],
        "dual_ci95_es": dual_boot_es["ci95"],
        "dual_se_all": dual_boot_all["se"],
        "judge_failures": total_failed,
        "judges": judge_results,
        "chrf_all": round(chrf_pp(hyps_ko + hyps_es, refs_ko + refs_es), 2),
        "chrf_ko": round(chrf_pp(hyps_ko, refs_ko), 2),
        "chrf_es": round(chrf_pp(hyps_es, refs_es), 2),
        "chrf_ci_all": round(chrf_pp([x.lower() for x in hyps_ko + hyps_es], [x.lower() for x in refs_ko + refs_es]), 2),
        "chrf_ci_ko": round(chrf_pp([x.lower() for x in hyps_ko], [x.lower() for x in refs_ko]), 2),
        "chrf_ci_es": round(chrf_pp([x.lower() for x in hyps_es], [x.lower() for x in refs_es]), 2),
        "bleu_all": round(corpus_bleu(hyps_ko + hyps_es, refs_ko + refs_es), 2),
    }
    g_s = judge_results.get("gemma4:26b", {})
    q_s = judge_results.get("qwen3.5:9b", {})
    print(
        f"[{label:28s}] DUAL={mean_all:.2f}/10 {dual_boot_all['ci95']} (KO={mean_ko:.2f}, ES={mean_es:.2f}) | "
        f"g26={g_s.get('all',0):.2f}({g_s.get('ko',0):.2f}/{g_s.get('es',0):.2f}) "
        f"q9={q_s.get('all',0):.2f}({q_s.get('ko',0):.2f}/{q_s.get('es',0):.2f}) | "
        f"chrF={summary['chrf_all']:.2f} ci={summary['chrf_ci_all']:.2f} "
        f"(KO={summary['chrf_ko']:.2f}, ES={summary['chrf_es']:.2f}) fail={total_failed}",
        flush=True,
    )
    return summary


def grade_pairwise_dual(
    label_x: str,
    label_y: str,
    chapters: list[dict[str, Any]],
    preds_x: dict[str, list[str]],
    preds_y: dict[str, list[str]],
    out_dir: Path,
    judges: tuple[str, ...] = ("gemma4:26b", "qwen3.5:9b"),
    window: int = 4,
    seed: int = 42,
    strict_judge: bool = False,
) -> dict[str, Any]:
    """Blinded A/B pairwise chapter evaluation with randomized side assignment and visible failures."""
    sys_p = (
        "You are a senior comic localization editor comparing two AI English comic translations "
        "(Candidate A vs Candidate B) page-by-page against the official/reference English localization "
        "in story context. Judge meaning accuracy, pronoun/subject/gender consistency, naturalness of "
        "comic dialogue, and absence of OCR garble or leaks. "
        'Reply ONLY JSON: {"winner":"A"|"B"|"tie"}'
    )

    eval_items = []
    for ch in chapters:
        cid = ch["id"]
        lang = ch["src_lang"]
        title = ch["title"]
        genres = ", ".join(ch.get("genres") or [])
        bubs = ch["bubbles"]
        px = preds_x[cid]
        py = preds_y[cid]
        if len(px) != len(bubs) or len(py) != len(bubs):
            raise ValueError(f"Pairwise length mismatch on {cid}")
        for page_idx, i in enumerate(range(0, len(bubs), window)):
            prev_refs = [b["ref_en"] for b in bubs[max(0, i - 4) : i]]
            sl_b = bubs[i : i + window]
            eval_items.append((cid, page_idx, lang, title, genres, prev_refs, sl_b, px[i : i + window], py[i : i + window]))

    by_judge: dict[str, Any] = {}
    for jm in judges:
        def eval_one(idx_item):
            idx, (cid, page_idx, lang, title, genres, prev_refs, sl_b, sl_x, sl_y) = idx_item
            if [sanitize_line(s) for s in sl_x] == [sanitize_line(s) for s in sl_y]:
                return {
                    "cid": cid, "page_idx": page_idx, "src_lang": lang,
                    "x_outcome": "tie", "reason": "Identical outputs", "error": None,
                }
            flip = ((idx + seed) % 2 == 1)
            a_preds = sl_y if flip else sl_x
            b_preds = sl_x if flip else sl_y
            lang_tag = lang.upper()
            prev_txt = ("Prior story lines: " + " | ".join(prev_refs) + "\n\n") if prev_refs else ""
            body = "\n".join(
                f"[{k}] {lang_tag}: {b['src']}\n    OFFICIAL: {b['ref_en']}\n    A: {pa}\n    B: {pb}"
                for k, (b, pa, pb) in enumerate(zip(sl_b, a_preds, b_preds), 1)
            )
            usr_p = (
                f"Series: {title} ({genres})\n{prev_txt}{body}\n\n"
                'Reply ONLY JSON: {"winner":"A"|"B"|"tie"}'
            )
            pairwise_schema = {
                "type": "object",
                "properties": {
                    "winner": {"type": "string", "enum": ["A", "B", "tie"]},
                },
                "required": ["winner"],
            }
            last_err = ""
            for _ in range(3):
                try:
                    raw = chat_ollama(
                        jm,
                        sys_p,
                        usr_p,
                        max_tokens=40,
                        think=False,
                        response_format=pairwise_schema,
                    )
                    i0 = raw.find("{")
                    if i0 < 0:
                        raise ValueError(f"No JSON object in {raw!r}")
                    obj, _ = json.JSONDecoder().raw_decode(raw[i0:])
                    if not isinstance(obj, dict):
                        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
                    w = str(obj.get("winner", "")).strip().upper()
                    if w not in ("A", "B", "TIE"):
                        raise ValueError(f"Invalid winner: {w!r}")
                    reason = ""
                    if w == "TIE":
                        x_outcome = "tie"
                    elif (w == "A" and not flip) or (w == "B" and flip):
                        x_outcome = "win"
                    else:
                        x_outcome = "loss"
                    return {
                        "cid": cid, "page_idx": page_idx, "src_lang": lang,
                        "x_outcome": x_outcome, "reason": reason, "error": None,
                    }
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(0.3)
            return {
                "cid": cid, "page_idx": page_idx, "src_lang": lang,
                "x_outcome": None, "reason": "", "error": last_err or "Judge failure",
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            res = list(ex.map(eval_one, enumerate(eval_items)))

        failures = [r for r in res if r["x_outcome"] is None]
        if failures:
            print(
                f"[WARN] Pairwise judge {jm} failed {len(failures)}/{len(eval_items)}: {failures[:3]}",
                file=sys.stderr,
                flush=True,
            )
        if strict_judge and failures:
            raise RuntimeError(f"Strict judge mode: pairwise {jm} failed {len(failures)} items")
        if len(failures) > 0.05 * len(eval_items):
            raise RuntimeError(f"Pairwise judge {jm} exceeded 5% failures ({len(failures)}/{len(eval_items)})")

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            valid = [r for r in sub if r["x_outcome"] is not None]
            w = sum(1 for r in valid if r["x_outcome"] == "win")
            t = sum(1 for r in valid if r["x_outcome"] == "tie")
            l = sum(1 for r in valid if r["x_outcome"] == "loss")
            f = len(sub) - len(valid)
            n = max(1, len(valid))
            return {
                "graded": len(valid), "failed": f, "wins": w, "ties": t, "losses": l,
                "net_margin_pct": round(100.0 * (w - l) / n, 1),
            }

        safe_x = re.sub(r"[^A-Za-z0-9._-]+", "_", label_x)
        safe_y = re.sub(r"[^A-Za-z0-9._-]+", "_", label_y)
        safe_j = re.sub(r"[^A-Za-z0-9._-]+", "_", jm)
        (out_dir / f"pairwise_{safe_x}_vs_{safe_y}_{safe_j}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in res) + "\n", encoding="utf-8"
        )
        by_judge[jm] = {
            "overall": _agg(res),
            "ko": _agg([r for r in res if r["src_lang"] == "ko"]),
            "es": _agg([r for r in res if r["src_lang"] == "es"]),
        }
        print(
            f"[PAIRWISE {label_x} vs {label_y} | {jm}] "
            f"all={by_judge[jm]['overall']} ko={by_judge[jm]['ko']} es={by_judge[jm]['es']}",
            flush=True,
        )

    return {"label_x": label_x, "label_y": label_y, "judges": by_judge}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-bubbles", type=int, default=24)
    ap.add_argument("--gguf", type=str, default="", help="Primary local GGUF path.")
    ap.add_argument("--editor-gguf", type=str, default="", help="Optional separate GGUF for Pass-2 editor.")
    ap.add_argument("--tag", type=str, default="v5_e4b_iq4")
    ap.add_argument("--modes", nargs="*", default=["baseline", "rich", "rich_pass2"])
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ocr-bin", type=str, default="", help="Optional Swift ocr binary for --normalize-stdin parity.")
    ap.add_argument("--eval-preds", nargs="*", default=[], help="Existing label=path.json predictions to grade without re-running.")
    ap.add_argument("--pairwise-against", type=str, default="", help="Baseline preds.json path for blinded A/B pairwise comparison.")
    ap.add_argument("--pairwise-baseline-label", type=str, default="v5_baseline")
    ap.add_argument("--run-ceiling", action="store_true", help="Also run gemma4:31b full-chapter ceiling.")
    ap.add_argument("--skip-grade", action="store_true")
    ap.add_argument("--strict-judge", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chapters = load_chapters(args.eval_path, args.max_bubbles)
    print(f"Loaded {len(chapters)} chapters ({sum(len(c['bubbles']) for c in chapters)} bubbles)", flush=True)

    runs_preds: list[tuple[str, dict[str, list[str]], dict[str, Any]]] = []

    for spec in args.eval_preds:
        if "=" not in spec:
            raise ValueError(f"--eval-preds entries must be label=path.json, got {spec!r}")
        lbl, path_str = spec.split("=", 1)
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        runs_preds.append((lbl, data["preds"], data.get("stats") or {}))

    # 1) Local GGUF runs via llama-server (shut down before Ollama runs to avoid Metal RAM contention)
    local_modes = [m for m in args.modes if m in ("baseline", "rich", "rich_pass2")]
    if local_modes and args.gguf:
        proc = start_llama_server(args.gguf, port=18089, ctx=args.ctx)
        try:
            call_local = lambda s, u, max_tokens=512: chat_llama_server(18089, s, u, max_tokens=max_tokens, think=False)
            for m in local_modes:
                if m == "rich_pass2" and args.editor_gguf:
                    continue
                lbl = f"{args.tag}:{m}"
                preds, st = run_chapter_mode(
                    chapters,
                    call_local,
                    mode=m,
                    use_glossary=(m == "rich_pass2"),
                    ocr_bin=args.ocr_bin,
                )
                print(f"  Finished {lbl}: {st}", flush=True)
                (args.out_dir / f"{lbl.replace(':', '_')}_preds.json").write_text(
                    json.dumps({"stats": st, "preds": preds}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                runs_preds.append((lbl, preds, st))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            time.sleep(2.0)

    # Optional separate editor GGUF (e.g. base-gemma4-e4b with thinking!)
    if "rich_pass2" in args.modes and args.editor_gguf:
        p1_path = args.out_dir / f"{args.tag}_rich_preds.json"
        if p1_path.exists():
            p1_data = json.loads(p1_path.read_text(encoding="utf-8"))["preds"]
            proc = start_llama_server(args.editor_gguf, port=18090, ctx=args.ctx)
            try:
                ed_fn = lambda s, u, max_tokens=1024: chat_llama_server(18090, s, u, max_tokens=max_tokens, think=False)
                t0 = time.perf_counter()
                polished_all = {}
                ok, tot = 0, 0
                for ch in chapters:
                    cid, lang, title, genres = ch["id"], ch["src_lang"], ch["title"], ch.get("genres") or []
                    srcs = normalize_chapter_sources([b["src"] for b in ch["bubbles"]], lang, ocr_bin=args.ocr_bin)
                    drafts = p1_data[cid]
                    gs, gu = build_glossary_prompt(srcs, drafts, lang, title, genres)
                    g_out = ed_fn(gs, gu, max_tokens=300)
                    glossary = [ln.lstrip("-•* ").strip() for ln in g_out.splitlines() if ln.strip()][:8]
                    out_lines, ed_prev = [], []
                    for i in range(0, len(srcs), 12):
                        w_s, w_d = srcs[i : i + 12], drafts[i : i + 12]
                        es, eu = build_scene_editor_prompt(w_s, w_d, lang, title, genres, ed_prev, glossary=glossary)
                        e_out = ed_fn(es, eu, max_tokens=1024)
                        tot += 1
                        ep = parse_batch_response(e_out, len(w_s)) if len(w_s) > 1 else [clean_single_response(e_out)]
                        if ep and len(ep) == len(w_s):
                            ok += 1
                            out_lines.extend(ep)
                            ed_prev.extend(zip(w_s, ep))
                        else:
                            out_lines.extend(w_d)
                            ed_prev.extend(zip(w_s, w_d))
                    polished_all[cid] = out_lines
                st = {"elapsed_s": round(time.perf_counter() - t0, 1), "edit_parse_rate": round(100.0 * ok / max(tot, 1), 1)}
                lbl = f"{args.tag}:rich+ext_ed"
                print(f"  Finished {lbl}: {st}", flush=True)
                (args.out_dir / f"{lbl.replace(':', '_')}_preds.json").write_text(
                    json.dumps({"stats": st, "preds": polished_all}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                runs_preds.append((lbl, polished_all, st))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                time.sleep(2.0)

    # 2) Optional Frontier ceiling on Ollama (gemma4:31b with rich context + Pass-2)
    if args.run_ceiling:
        call_31b = lambda s, u, max_tokens=1024: chat_ollama("gemma4:31b", s, u, max_tokens=max_tokens, think=False)
        preds_31b, st_31b = run_chapter_mode(chapters, call_31b, mode="rich_pass2", use_glossary=True, ocr_bin=args.ocr_bin)
        print(f"  Finished ceiling-gemma4-31b:rich_pass2: {st_31b}", flush=True)
        (args.out_dir / "ceiling_gemma4_31b_rich_pass2_preds.json").write_text(
            json.dumps({"stats": st_31b, "preds": preds_31b}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        runs_preds.append(("ceiling-31b:rich_pass2", preds_31b, st_31b))

    # 3) Dual-judge grading & optional blinded A/B pairwise comparison
    if not args.skip_grade and runs_preds:
        baseline_preds = None
        if args.pairwise_against:
            baseline_preds = json.loads(Path(args.pairwise_against).read_text(encoding="utf-8"))["preds"]
        summaries = []
        summary_path = args.out_dir / f"summary_{args.tag}.json"
        for lbl, preds, st in runs_preds:
            s = grade_dual_judge(lbl, chapters, preds, strict_judge=args.strict_judge)
            s["stats"] = st
            if baseline_preds is not None:
                s["pairwise_vs_baseline"] = grade_pairwise_dual(
                    lbl,
                    args.pairwise_baseline_label,
                    chapters,
                    preds,
                    baseline_preds,
                    args.out_dir,
                    strict_judge=args.strict_judge,
                )
            summaries.append(s)
            summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
