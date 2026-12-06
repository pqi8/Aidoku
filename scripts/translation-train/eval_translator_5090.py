#!/usr/bin/env python3
"""
Frozen Blind Exam Evaluator, Blind Pairwise LLM Judge, and Visual HTML Digest
for Aidoku Manhwa Translation Bake-Off on RTX 5090.

Evaluates Base vs Fine-Tuned models across EXAONE-4.0-1.2B, Hy-MT2-1.8B, and Qwen3-8B
on the exact same unseen-series `blind_exam.jsonl`, runs randomized A/B blind judging
with Qwen3-14B, applies the strict promotion gate, exports `hard_cases.jsonl`, and
renders a self-contained visual `report.html` with cropped bubble thumbnails.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import difflib
import gc
import html
import json
import math
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import torch
    _NO_GRAD = torch.no_grad
except ImportError:  # Allows importing pure-Python scoring helpers on Mac without torch
    torch = None  # type: ignore[assignment]

    def _NO_GRAD():
        return lambda fn: fn

from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore  # noqa: E402


from aidoku_prompts import clean_single_response, parse_batch_response, render_chat_pair

CJK_OR_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F\u3040-\u30FF\u4E00-\u9FFF]")
ES_DIACRITIC_RE = re.compile(r"[¿¡ñÑáéíóúÁÉÍÓÚ]")

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial expert bilingual Korean/Spanish-to-English comic/manhwa localization judge. "
    "Compare Candidate A and Candidate B strictly on translation accuracy, natural comic dialogue, "
    "idiomatic tone, speech-bubble conciseness, and clean formatting. Reply ONLY with single-line JSON."
)


def compute_no_leak(src_text: str, pred_text: str, src_lang: str) -> bool:
    if not pred_text:
        return False
    if CJK_OR_HANGUL_RE.search(pred_text):
        return False
    if src_lang == "es":
        if ES_DIACRITIC_RE.search(pred_text):
            return False
        if len(src_text) >= 12 and difflib.SequenceMatcher(None, src_text.lower(), pred_text.lower()).ratio() >= 0.90:
            return False
    return True


@contextmanager
def keep_awake():
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    is_win = sys.platform == "win32"
    if is_win:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except Exception:
            pass
    try:
        yield
    finally:
        if is_win:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


# ---------------- Pure-Python SacreBLEU-compatible BLEU-4 & chrF++ ----------------

def _tokenize_words(text: str) -> list[str]:
    # Separate punctuation like SacreBLEU 13a lite
    s = re.sub(r"([.,!?;:\"'()\[\]~—–-])", r" \1 ", text.strip())
    return [t for t in s.split() if t]


def compute_corpus_bleu(preds: list[str], refs: list[str]) -> float:
    clipped_counts = [0] * 4
    total_counts = [0] * 4
    pred_len = 0
    ref_len = 0

    for p, r in zip(preds, refs):
        pt = _tokenize_words(p.lower())
        rt = _tokenize_words(r.lower())
        pred_len += len(pt)
        ref_len += len(rt)
        for n in range(1, 5):
            if len(pt) < n:
                continue
            p_ng = Counter(tuple(pt[i : i + n]) for i in range(len(pt) - n + 1))
            r_ng = Counter(tuple(rt[i : i + n]) for i in range(len(rt) - n + 1))
            total_counts[n - 1] += sum(p_ng.values())
            clipped_counts[n - 1] += sum(min(c, r_ng[g]) for g, c in p_ng.items())

    if pred_len == 0 or ref_len == 0:
        return 0.0
    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(1, pred_len))
    log_sum = 0.0
    for n in range(4):
        num = clipped_counts[n] + (0.0 if n == 0 else 1.0)
        den = total_counts[n] + (0.0 if n == 0 else 1.0)
        if num <= 0 or den <= 0:
            return 0.0
        log_sum += 0.25 * math.log(num / den)
    return round(100.0 * bp * math.exp(log_sum), 2)


def _char_ngrams(text: str, n: int) -> Counter[str]:
    s = re.sub(r"\s+", "", text)
    if len(s) < n:
        return Counter()
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def compute_chrf_pp_pair(pred: str, ref: str, beta: float = 2.0) -> float:
    f_scores: list[float] = []
    # Character 1..6-grams
    for n in range(1, 7):
        pn = _char_ngrams(pred, n)
        rn = _char_ngrams(ref, n)
        if not pn and not rn:
            continue
        tp = sum(min(c, rn[g]) for g, c in pn.items())
        p_tot = sum(pn.values())
        r_tot = sum(rn.values())
        if p_tot == 0 or r_tot == 0 or tp == 0:
            f_scores.append(0.0)
        else:
            prec = tp / p_tot
            rec = tp / r_tot
            f_scores.append((1 + beta * beta) * prec * rec / (beta * beta * prec + rec))
    # Word 1..2-grams (chrF++)
    pw = _tokenize_words(pred.lower())
    rw = _tokenize_words(ref.lower())
    for n in range(1, 3):
        if len(pw) < n and len(rw) < n:
            continue
        pn = Counter(tuple(pw[i : i + n]) for i in range(max(0, len(pw) - n + 1)))
        rn = Counter(tuple(rw[i : i + n]) for i in range(max(0, len(rw) - n + 1)))
        tp = sum(min(c, rn[g]) for g, c in pn.items())
        p_tot = sum(pn.values())
        r_tot = sum(rn.values())
        if p_tot == 0 or r_tot == 0 or tp == 0:
            f_scores.append(0.0)
        else:
            prec = tp / p_tot
            rec = tp / r_tot
            f_scores.append((1 + beta * beta) * prec * rec / (beta * beta * prec + rec))
    return (100.0 * sum(f_scores) / len(f_scores)) if f_scores else 0.0


def compute_corpus_chrf_pp(preds: list[str], refs: list[str]) -> float:
    if not preds:
        return 0.0
    scores = [compute_chrf_pp_pair(p, r) for p, r in zip(preds, refs)]
    return round(sum(scores) / len(scores), 2)


# ---------------- Batched Model Generation ----------------

@_NO_GRAD()
def evaluate_candidate(
    label: str,
    arch: str,
    model_path: str,
    blind_rows: list[dict[str, Any]],
    out_path: Path,
    batch_size: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    if out_path.exists() and not force:
        existing = read_jsonl(out_path)
        if len(existing) == len(blind_rows):
            print(f"[eval] Reusing cached predictions for {label} ({len(existing)} rows)", flush=True)
            return existing

    print(f"\n=== [eval] Loading {label} ({arch}): {model_path} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_kernels=False,
    )
    model.eval()

    prompts: list[str] = []
    for row in blind_rows:
        src_lang = row.get("src_lang", "ko")
        src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
        prompt, _ = render_chat_pair(
            arch=arch,
            src_bubbles=src_bubbles,
            prev_lines=row.get("prev_lines") or [],
            en_targets=None,
            src_lang=src_lang,
        )
        prompts.append(prompt)

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    old_side = tok.padding_side
    tok.padding_side = "left"

    for b0 in range(0, len(blind_rows), batch_size):
        b_rows = blind_rows[b0 : b0 + batch_size]
        b_prompts = prompts[b0 : b0 + batch_size]
        max_new = 560 if any(r["mode"] == "batch" for r in b_rows) else 192

        enc = tok(b_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        t_gen = time.perf_counter()
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        batch_ms = (time.perf_counter() - t_gen) * 1000.0
        per_item_ms = round(batch_ms / max(1, len(b_rows)))

        for i, row in enumerate(b_rows):
            src_lang = row.get("src_lang", "ko")
            src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
            raw_out = tok.decode(gen_ids[i, prompt_len:], skip_special_tokens=True).strip()
            expected_n = len(src_bubbles)
            if row["mode"] == "batch":
                parsed = parse_batch_response(raw_out, expected_n)
                parse_ok = parsed is not None
                preds = parsed if parsed is not None else [""] * expected_n
            else:
                single = clean_single_response(raw_out)
                parse_ok = bool(single)
                preds = [single]

            no_leak = [compute_no_leak(src_txt, p, src_lang) for src_txt, p in zip(src_bubbles, preds)]
            results.append(
                {
                    "id": row["id"],
                    "src_lang": src_lang,
                    "label": label,
                    "arch": arch,
                    "mode": row["mode"],
                    "expected_count": expected_n,
                    "parse_ok": parse_ok,
                    "preds": preds,
                    "no_leak_flags": no_leak,
                    "raw_output": raw_out[:800],
                    "latency_ms": per_item_ms,
                }
            )

        if (b0 + len(b_rows)) % 40 == 0 or (b0 + len(b_rows)) == len(blind_rows):
            print(f"  [{label}] {b0 + len(b_rows)}/{len(blind_rows)} evaluated", flush=True)

    tok.padding_side = old_side
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"  [{label}] Saved {len(results)} predictions in {elapsed}s -> {out_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _score_subset(sub_rows: list[dict[str, Any]], pred_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    batch_total = batch_ok = 0
    single_total = single_ok = 0
    all_preds: list[str] = []
    all_refs: list[str] = []
    parsed_preds: list[str] = []
    parsed_refs: list[str] = []
    leak_free_bubbles = 0
    total_bubbles = 0
    latencies: list[int] = []

    for row in sub_rows:
        pr = pred_by_id[row["id"]]
        latencies.append(int(pr.get("latency_ms", 0)))
        if row["mode"] == "batch":
            batch_total += 1
            if pr["parse_ok"]:
                batch_ok += 1
        else:
            single_total += 1
            if pr["parse_ok"]:
                single_ok += 1

        for p_txt, ref_txt, nl in zip(pr["preds"], row["en_targets"], pr["no_leak_flags"]):
            total_bubbles += 1
            if nl:
                leak_free_bubbles += 1
            all_preds.append(p_txt if nl else "")
            all_refs.append(ref_txt)
            if p_txt and nl:
                parsed_preds.append(p_txt)
                parsed_refs.append(ref_txt)

    len_ratio = (
        round(sum(len(p) for p in parsed_preds) / max(1, sum(len(r) for r in parsed_refs)), 3)
        if parsed_preds
        else 0.0
    )
    return {
        "items": len(sub_rows),
        "bubbles": total_bubbles,
        "batch_parse_pct": round(100.0 * batch_ok / max(1, batch_total), 1),
        "batch_hits": f"{batch_ok}/{batch_total}",
        "single_ok_pct": round(100.0 * single_ok / max(1, single_total), 1),
        "zero_leak_pct": round(100.0 * leak_free_bubbles / max(1, total_bubbles), 1),
        "chrf_pp": compute_corpus_chrf_pp(all_preds, all_refs),
        "bleu": compute_corpus_bleu(all_preds, all_refs),
        "len_ratio": len_ratio,
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies))),
    }


def score_candidate(blind_rows: list[dict[str, Any]], pred_rows: list[dict[str, Any]]) -> dict[str, Any]:
    pred_by_id = {r["id"]: r for r in pred_rows}
    overall = _score_subset(blind_rows, pred_by_id)
    by_lang: dict[str, Any] = {}
    for lang in ("ko", "es"):
        sub = [r for r in blind_rows if r.get("src_lang", "ko") == lang]
        if sub:
            by_lang[lang] = _score_subset(sub, pred_by_id)
    overall["by_lang"] = by_lang
    return overall


# ---------------- Blind Pairwise LLM-as-a-Judge ----------------

def parse_judge_json(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I)
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.I).replace("```", "").strip()
    i0 = cleaned.find("{")
    i1 = cleaned.rfind("}")
    if i0 < 0 or i1 <= i0:
        return None
    try:
        obj = json.loads(cleaned[i0 : i1 + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def build_judge_prompt(row: dict[str, Any], cand_a: str, cand_b: str) -> str:
    src_lang = row.get("src_lang", "ko")
    src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
    src_label = "Korean Raw" if src_lang == "ko" else "Spanish Source"
    ctx = "\n".join(f"- {x}" for x in (row.get("prev_lines") or [])[-3:])
    src = "\n".join(f"{i}. {b}" for i, b in enumerate(src_bubbles, 1))
    ref = "\n".join(f"{i}. {t}" for i, t in enumerate(row["en_targets"], 1))
    return (
        (f"Context:\n{ctx}\n\n" if ctx else "")
        + f"{src_label} ({len(src_bubbles)} bubble(s)):\n{src}\n\n"
        + f"Verified Human Reference:\n{ref}\n\n"
        + f"Candidate A:\n{cand_a}\n\n"
        + f"Candidate B:\n{cand_b}\n\n"
        + 'Which candidate is better overall for natural comic speech-bubble translation? Reply JSON: {"winner":"A"|"B"|"TIE","reason":"<=15 words"}'
    )


def format_pred_for_judge(pr: dict[str, Any]) -> str:
    if not pr["parse_ok"]:
        return f"[PARSE_FAILED] {pr['raw_output'][:250]}"
    if len(pr["preds"]) == 1:
        return pr["preds"][0]
    return "\n".join(f"{i}. {t}" for i, t in enumerate(pr["preds"], 1))


def _pick_balanced_judge_rows(blind_rows: list[dict[str, Any]], judge_max: int) -> list[dict[str, Any]]:
    if len(blind_rows) <= judge_max:
        return list(blind_rows)
    out: list[dict[str, Any]] = []
    ko_rows = [r for r in blind_rows if r.get("src_lang", "ko") == "ko"]
    es_rows = [r for r in blind_rows if r.get("src_lang", "ko") == "es"]
    if ko_rows and es_rows:
        half = judge_max // 2
        for sub, cap in ((ko_rows, half), (es_rows, judge_max - min(half, len(ko_rows)))):
            if len(sub) <= cap:
                out.extend(sub)
            else:
                idxs = sorted({int(round(i * (len(sub) - 1) / max(1, cap - 1))) for i in range(cap)})
                out.extend(sub[i] for i in idxs)
        return out
    indices = [int(round(i * (len(blind_rows) - 1) / max(1, judge_max - 1))) for i in range(judge_max)]
    return [blind_rows[i] for i in sorted(set(indices))]


@_NO_GRAD()
def run_blind_judge(
    pairs_to_judge: list[tuple[str, str, str]],  # (arch, base_label, ft_label)
    blind_rows: list[dict[str, Any]],
    preds_by_label: dict[str, list[dict[str, Any]]],
    judge_model_id: str,
    use_4bit: bool,
    out_dir: Path,
    judge_max: int = 200,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    eval_rows = _pick_balanced_judge_rows(blind_rows, judge_max)

    pred_maps = {
        lbl: {r["id"]: r for r in rows} for lbl, rows in preds_by_label.items()
    }

    summaries: dict[str, dict[str, Any]] = {}
    pending_pairs: list[tuple[str, str, str, Path, list[dict[str, Any]]]] = []

    for arch, base_lbl, ft_lbl in pairs_to_judge:
        j_path = out_dir / f"judge_{arch}.jsonl"
        if j_path.exists() and not force:
            cached = read_jsonl(j_path)
            if len(cached) == len(eval_rows):
                summaries[arch] = summarize_judge_rows(cached)
                print(f"[judge] Reusing cached judge results for {arch}: {summaries[arch]}", flush=True)
                continue
        pending_pairs.append((arch, base_lbl, ft_lbl, j_path, []))

    if not pending_pairs:
        return summaries

    print(f"\n=== [judge] Loading {judge_model_id} (4bit={use_4bit}) for {len(pending_pairs)} arch pairs ===", flush=True)
    load_kwargs: dict[str, Any] = {"device_map": "cuda:0", "dtype": torch.bfloat16, "use_kernels": False}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    tok = AutoTokenizer.from_pretrained(judge_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(judge_model_id, **load_kwargs)
    model.eval()

    for arch, base_lbl, ft_lbl, j_path, _ in pending_pairs:
        base_map = pred_maps[base_lbl]
        ft_map = pred_maps[ft_lbl]
        records: list[dict[str, Any]] = []
        llm_queue: list[tuple[int, dict[str, Any], str, str, bool]] = []

        for idx, row in enumerate(eval_rows):
            src_lang = row.get("src_lang", "ko")
            b_pr = base_map[row["id"]]
            f_pr = ft_map[row["id"]]
            b_txt = format_pred_for_judge(b_pr)
            f_txt = format_pred_for_judge(f_pr)

            if re.sub(r"\s+", " ", b_txt.strip().lower()) == re.sub(r"\s+", " ", f_txt.strip().lower()):
                records.append(
                    {"id": row["id"], "src_lang": src_lang, "arch": arch, "ft_outcome": "tie", "reason": "Identical outputs"}
                )
            elif f_pr["parse_ok"] and not b_pr["parse_ok"]:
                records.append(
                    {"id": row["id"], "src_lang": src_lang, "arch": arch, "ft_outcome": "win", "reason": "Fine-tuned parsed cleanly; base failed format"}
                )
            elif b_pr["parse_ok"] and not f_pr["parse_ok"]:
                records.append(
                    {"id": row["id"], "src_lang": src_lang, "arch": arch, "ft_outcome": "loss", "reason": "Base parsed cleanly; fine-tuned failed format"}
                )
            else:
                ft_is_a = (idx % 2 == 1)
                cand_a, cand_b = (f_txt, b_txt) if ft_is_a else (b_txt, f_txt)
                llm_queue.append((len(records), row, cand_a, cand_b, ft_is_a))
                records.append({"id": row["id"], "src_lang": src_lang, "arch": arch, "ft_outcome": "tie", "reason": "pending"})

        # Run batched judging
        old_side = tok.padding_side
        tok.padding_side = "left"
        for q0 in range(0, len(llm_queue), 8):
            chunk = llm_queue[q0 : q0 + 8]
            prompts = []
            for _, row, ca, cb, _ in chunk:
                msgs = [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": build_judge_prompt(row, ca, cb)},
                ]
                try:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p)
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            plen = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
            for k, (rec_idx, _, _, _, ft_is_a) in enumerate(chunk):
                raw_j = tok.decode(gen[k, plen:], skip_special_tokens=True).strip()
                obj = parse_judge_json(raw_j) or {}
                w = str(obj.get("winner", "TIE")).strip().upper()
                reason = str(obj.get("reason", ""))[:140]
                if w == "A":
                    outcome = "win" if ft_is_a else "loss"
                elif w == "B":
                    outcome = "loss" if ft_is_a else "win"
                else:
                    outcome = "tie"
                records[rec_idx]["ft_outcome"] = outcome
                records[rec_idx]["reason"] = reason or raw_j[:100]
        tok.padding_side = old_side

        with j_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summaries[arch] = summarize_judge_rows(records)
        print(f"[judge] {arch}: {summaries[arch]}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summaries


def _summarize_judge_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(1 for r in rows if r["ft_outcome"] == "win")
    t = sum(1 for r in rows if r["ft_outcome"] == "tie")
    l = sum(1 for r in rows if r["ft_outcome"] == "loss")
    return {
        "n": n,
        "wins": w,
        "ties": t,
        "losses": l,
        "win_pct": round(100.0 * w / max(1, n), 1),
        "tie_pct": round(100.0 * t / max(1, n), 1),
        "loss_pct": round(100.0 * l / max(1, n), 1),
        "net_margin_pct": round(100.0 * (w - l) / max(1, n), 1),
    }


def summarize_judge_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall = _summarize_judge_subset(rows)
    by_lang: dict[str, Any] = {}
    for lang in ("ko", "es"):
        sub = [r for r in rows if r.get("src_lang", "ko") == lang]
        if sub:
            by_lang[lang] = _summarize_judge_subset(sub)
    overall["by_lang"] = by_lang
    return overall


# ---------------- Visual HTML Report & Hard Cases ----------------

def img_to_data_url(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_html_report(
    scoreboard: dict[str, Any],
    blind_rows: list[dict[str, Any]],
    preds_by_label: dict[str, list[dict[str, Any]]],
    judge_rows_by_arch: dict[str, dict[str, dict[str, Any]]],
    crops_dir: Path,
    out_html: Path,
) -> None:
    pred_maps = {lbl: {r["id"]: r for r in rows} for lbl, rows in preds_by_label.items()}
    models_table_rows = []
    for entry in scoreboard["models"]:
        delta_chrf = entry.get("delta_chrf_pp")
        d_str = (
            f'<span class="delta {"pos" if delta_chrf >= 0 else "neg"}">{delta_chrf:+.2f}</span>'
            if delta_chrf is not None
            else "—"
        )
        promo = entry.get("promotion_status") or "Base"
        badge_cls = "badge-pass" if promo == "PROMOTED" else ("badge-hold" if promo == "HOLD" else "badge-base")
        m = entry["metrics"]
        ko_m = m.get("by_lang", {}).get("ko", {})
        es_m = m.get("by_lang", {}).get("es", {})
        ko_delta = entry.get("delta_ko_chrf_pp")
        es_delta = entry.get("delta_es_chrf_pp")
        ko_d = f' <span class="{"pos" if ko_delta >= 0 else "neg"}">({ko_delta:+.2f})</span>' if ko_delta is not None else ""
        es_d = f' <span class="{"pos" if es_delta >= 0 else "neg"}">({es_delta:+.2f})</span>' if es_delta is not None else ""
        models_table_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(entry['label'])}</b><br><span class='sub'>{html.escape(entry['arch'])}</span></td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(promo)}</span></td>"
            f"<td>{m['batch_parse_pct']}% <span class='sub'>({m['batch_hits']})</span></td>"
            f"<td>{m['zero_leak_pct']}%</td>"
            f"<td><b>{m['chrf_pp']}</b> {d_str}</td>"
            f"<td>{ko_m.get('chrf_pp', '—')}{ko_d}</td>"
            f"<td>{es_m.get('chrf_pp', '—')}{es_d}</td>"
            f"<td>{m['bleu']}</td>"
            f"<td>{m['avg_latency_ms']} ms</td>"
            f"</tr>"
        )

    judge_cards = []
    for arch, js in list(scoreboard["judge"].items()) + list((scoreboard.get("head_to_head") or {}).items()):
        net = js["net_margin_pct"]
        ko_j = js.get("by_lang", {}).get("ko", {})
        es_j = js.get("by_lang", {}).get("es", {})
        lang_line = (
            f"KO net {ko_j.get('net_margin_pct', 0):+.1f}% · ES net {es_j.get('net_margin_pct', 0):+.1f}%"
            if ko_j or es_j
            else ""
        )
        title_map = {
            "local_h2h_hymt2_vs_exaone4": "HY-MT2 FT vs EXAONE FT (Win=HY-MT2)",
            "fallback_gap_qwen3_vs_best_local": "Qwen3-8B FT vs HY-MT2 FT (Win=Qwen3-8B)",
            "local_h2h_qwen3_4b_vs_hymt2": "Qwen3-4B FT vs HY-MT2 FT (Win=Qwen3-4B)",
            "fallback_gap_qwen3_8b_vs_qwen3_4b": "Qwen3-8B FT vs Qwen3-4B FT (Win=Qwen3-8B)",
        }
        title_str = title_map.get(arch, f"{arch.upper()} Blind Judge (FT vs Base)")
        judge_cards.append(
            f"<div class='kpi'>"
            f"<div class='kpi-title'>{html.escape(title_str)}</div>"
            f"<div class='kpi-val {'pos' if net > 0 else 'neg'}'>{js['win_pct']}% Win / {js['tie_pct']}% Tie / {js['loss_pct']}% Loss</div>"
            f"<div class='sub' style='margin-bottom:6px'>{html.escape(lang_line)}</div>"
            f"<div class='bar-track'>"
            f"<div class='bar-win' style='width:{js['win_pct']}%'></div>"
            f"<div class='bar-tie' style='width:{js['tie_pct']}%'></div>"
            f"<div class='bar-loss' style='width:{js['loss_pct']}%'></div>"
            f"</div>"
            f"</div>"
        )

    # Visual comic bubble cards evenly across KO and ES cropped pairs
    visual_cards = []
    cropped_ko = [r for r in blind_rows if r.get("crop_raw") and r.get("src_lang", "ko") == "ko"][:24]
    cropped_es = [r for r in blind_rows if r.get("crop_raw") and r.get("src_lang", "ko") == "es"][:24]
    cropped_rows = []
    for i in range(max(len(cropped_ko), len(cropped_es))):
        if i < len(cropped_ko):
            cropped_rows.append(cropped_ko[i])
        if i < len(cropped_es):
            cropped_rows.append(cropped_es[i])
    cropped_rows = cropped_rows[:36]

    for row in cropped_rows:
        rid = row["id"]
        src_lang = row.get("src_lang", "ko")
        src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
        lang_badge = f"<span class='badge badge-lang-{src_lang}'>{src_lang.upper()}</span>"
        raw_uri = img_to_data_url(crops_dir / row["crop_raw"]) if row.get("crop_raw") else ""
        en_uri = img_to_data_url(crops_dir / row["crop_en"]) if row.get("crop_en") else ""
        src_text = "\n".join(f"{i}. {b}" for i, b in enumerate(src_bubbles, 1)) if len(src_bubbles) > 1 else src_bubbles[0]
        ref_text = "\n".join(f"{i}. {t}" for i, t in enumerate(row["en_targets"], 1)) if len(row["en_targets"]) > 1 else row["en_targets"][0]

        model_snippets = []
        for arch, base_lbl, ft_lbl in scoreboard["pair_specs"]:
            b_txt = format_pred_for_judge(pred_maps[base_lbl][rid])
            f_txt = format_pred_for_judge(pred_maps[ft_lbl][rid])
            jr = judge_rows_by_arch.get(arch, {}).get(rid)
            j_tag = f"[{jr['ft_outcome'].upper()}: {jr.get('reason','')}]" if jr else ""
            model_snippets.append(
                f"<div class='model-cmp'>"
                f"<div><b>{html.escape(arch)} Base:</b> {html.escape(b_txt)}</div>"
                f"<div><b>{html.escape(arch)} FT:</b> {html.escape(f_txt)} <span class='sub'>{html.escape(j_tag)}</span></div>"
                f"</div>"
            )

        visual_cards.append(
            f"<div class='card'>"
            f"<div class='card-hdr'>{lang_badge} <span><b>{html.escape(row['title'])}</b> · Ch.{row['chapter']} · {row['mode']} ({len(src_bubbles)} bubbles)</span></div>"
            f"<div class='card-body'>"
            f"<div class='thumbs'>"
            + (f"<img src='{raw_uri}' alt='raw'/>" if raw_uri else "")
            + (f"<img src='{en_uri}' alt='en'/>" if en_uri else "")
            + f"</div>"
            f"<div class='texts'>"
            f"<div><b>{src_lang.upper()} OCR:</b><pre>{html.escape(src_text)}</pre></div>"
            f"<div><b>Human Ref:</b><pre>{html.escape(ref_text)}</pre></div>"
            + "".join(model_snippets)
            + f"</div></div></div>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Aidoku KO+ES → EN Manhwa Translation 5090 Bake-Off Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #0f1117; color: #e6edf3; }}
  h1, h2 {{ margin: 0 0 12px; }}
  .sub {{ color: #8b949e; font-size: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .kpi-title {{ font-size: 13px; color: #8b949e; margin-bottom: 6px; }}
  .kpi-val {{ font-size: 16px; font-weight: 600; margin-bottom: 4px; }}
  .bar-track {{ display: flex; height: 10px; border-radius: 6px; overflow: hidden; background: #21262d; }}
  .bar-win {{ background: #2ea043; }}
  .bar-tie {{ background: #6e7681; }}
  .bar-loss {{ background: #f85149; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; margin-bottom: 24px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #21262d; text-align: left; font-size: 14px; }}
  th {{ background: #1f242c; color: #8b949e; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; margin-right: 6px; }}
  .badge-pass {{ background: #1f4d2e; color: #56d364; }}
  .badge-hold {{ background: #4c1f24; color: #ff7b72; }}
  .badge-base {{ background: #21262d; color: #8b949e; }}
  .badge-lang-ko {{ background: #1f3557; color: #79c0ff; }}
  .badge-lang-es {{ background: #4b3216; color: #ffa657; }}
  .pos {{ color: #56d364; }}
  .neg {{ color: #ff7b72; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .card-hdr {{ border-bottom: 1px solid #21262d; padding-bottom: 8px; margin-bottom: 10px; font-size: 14px; }}
  .card-body {{ display: grid; grid-template-columns: 320px 1fr; gap: 16px; }}
  .thumbs {{ display: flex; gap: 8px; align-items: flex-start; }}
  .thumbs img {{ max-width: 155px; border-radius: 6px; border: 1px solid #30363d; }}
  .texts pre {{ white-space: pre-wrap; margin: 4px 0 8px; background: #0d1117; padding: 8px; border-radius: 6px; font-family: inherit; font-size: 13px; }}
  .model-cmp {{ background: #0d1117; border-left: 3px solid #30363d; padding: 6px 10px; margin-top: 6px; font-size: 13px; border-radius: 4px; }}
</style>
</head>
<body>
  <h1>Aidoku Bilingual (KO + ES → EN) Manhwa Translation Bake-Off</h1>
  <p class="sub">Frozen Blind Exam across {len(scoreboard['blind_series'])} unseen series ({scoreboard['blind_items']} items, {scoreboard['blind_bubbles']} speech bubbles) · Generated {html.escape(scoreboard['generated_at'])}</p>
  <div class="kpis">{''.join(judge_cards)}</div>
  <table>
    <thead><tr><th>Model</th><th>Gate</th><th>Batch Parse %</th><th>Zero Leak</th><th>Overall chrF++</th><th>KO→EN chrF++</th><th>ES→EN chrF++</th><th>BLEU</th><th>Latency</th></tr></thead>
    <tbody>{''.join(models_table_rows)}</tbody>
  </table>
  <h2>Visual Blind-Exam Spot Checks ({len(visual_cards)} Cropped Pairs)</h2>
  {''.join(visual_cards)}
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Evaluate Base vs Fine-Tuned Aidoku translation models on frozen blind exam.")
    ap.add_argument("--blind-jsonl", type=Path, required=True)
    ap.add_argument("--crops-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--judge-model", default="Qwen/Qwen3-14B")
    ap.add_argument("--judge-4bit", action="store_true")
    ap.add_argument("--judge-max", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--exaone-ft", required=True)
    ap.add_argument("--hymt2-ft", required=True)
    ap.add_argument("--qwen3-ft", required=True)
    ap.add_argument("--qwen3-4b-ft", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    blind_rows = read_jsonl(args.blind_jsonl)
    assert blind_rows, f"Empty blind exam: {args.blind_jsonl}"
    preds_dir = args.out_dir / "eval_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("exaone4-base", "exaone4", "LGAI-EXAONE/EXAONE-4.0-1.2B"),
        ("exaone4-ft", "exaone4", args.exaone_ft),
        ("hymt2-base", "hymt2", "tencent/Hy-MT2-1.8B"),
        ("hymt2-ft", "hymt2", args.hymt2_ft),
        ("qwen3-base", "qwen3", "Qwen/Qwen3-8B"),
        ("qwen3-ft", "qwen3", args.qwen3_ft),
    ]
    pair_specs = [
        ("exaone4", "exaone4-base", "exaone4-ft"),
        ("hymt2", "hymt2-base", "hymt2-ft"),
        ("qwen3", "qwen3-base", "qwen3-ft"),
    ]
    if args.qwen3_4b_ft:
        candidates.extend([
            ("qwen3-4b-base", "qwen3_local", "Qwen/Qwen3-4B"),
            ("qwen3-4b-ft", "qwen3_local", args.qwen3_4b_ft),
        ])
        pair_specs.append(("qwen3_4b", "qwen3-4b-base", "qwen3-4b-ft"))

    with keep_awake():
        preds_by_label: dict[str, list[dict[str, Any]]] = {}
        metrics_by_label: dict[str, dict[str, Any]] = {}
        for lbl, arch, mpath in candidates:
            pr = evaluate_candidate(
                lbl,
                arch,
                mpath,
                blind_rows,
                preds_dir / f"{lbl}.jsonl",
                batch_size=args.batch_size,
                force=args.force,
            )
            preds_by_label[lbl] = pr
            metrics_by_label[lbl] = score_candidate(blind_rows, pr)
            print(f"[score] {lbl}: {json.dumps(metrics_by_label[lbl])}", flush=True)

        local_candidates = ["exaone4-ft", "hymt2-ft"] + (["qwen3-4b-ft"] if args.qwen3_4b_ft else [])
        best_local_lbl = max(local_candidates, key=lambda lbl: metrics_by_label[lbl]["chrf_pp"])
        h2h_specs = [
            ("local_h2h_hymt2_vs_exaone4", "exaone4-ft", "hymt2-ft"),
            ("fallback_gap_qwen3_vs_best_local", "hymt2-ft", "qwen3-ft"),
        ]
        if args.qwen3_4b_ft:
            h2h_specs.extend([
                ("local_h2h_qwen3_4b_vs_hymt2", "hymt2-ft", "qwen3-4b-ft"),
                ("fallback_gap_qwen3_8b_vs_qwen3_4b", "qwen3-4b-ft", "qwen3-ft"),
            ])
        all_judge_summaries = run_blind_judge(
            pair_specs + h2h_specs,
            blind_rows,
            preds_by_label,
            judge_model_id=args.judge_model,
            use_4bit=args.judge_4bit,
            out_dir=preds_dir,
            judge_max=args.judge_max,
            force=args.force,
        )
        judge_summaries = {k: all_judge_summaries[k] for k, _, _ in pair_specs}
        h2h_summaries = {k: all_judge_summaries[k] for k, _, _ in h2h_specs}

    judge_rows_by_arch: dict[str, dict[str, dict[str, Any]]] = {}
    for arch, _, _ in pair_specs:
        j_rows = read_jsonl(preds_dir / f"judge_{arch}.jsonl")
        judge_rows_by_arch[arch] = {r["id"]: r for r in j_rows}

    # Promotion gates (overall + no regression per language) + hard case mining
    models_summary: list[dict[str, Any]] = []
    promotions: dict[str, bool] = {}
    for arch, base_lbl, ft_lbl in pair_specs:
        bm = metrics_by_label[base_lbl]
        fm = metrics_by_label[ft_lbl]
        js = judge_summaries[arch]
        base_ko = bm.get("by_lang", {}).get("ko", {}).get("chrf_pp", bm["chrf_pp"])
        ft_ko = fm.get("by_lang", {}).get("ko", {}).get("chrf_pp", fm["chrf_pp"])
        base_es = bm.get("by_lang", {}).get("es", {}).get("chrf_pp", bm["chrf_pp"])
        ft_es = fm.get("by_lang", {}).get("es", {}).get("chrf_pp", fm["chrf_pp"])
        promoted = (
            (fm["chrf_pp"] > bm["chrf_pp"])
            and (ft_ko >= base_ko - 0.5)
            and (ft_es >= base_es - 0.5)
            and (js["win_pct"] > js["loss_pct"])
            and (fm["batch_parse_pct"] >= bm["batch_parse_pct"] - 1.0)
            and (fm["zero_leak_pct"] >= bm["zero_leak_pct"] - 0.5)
        )
        promotions[arch] = promoted
        models_summary.append({"label": base_lbl, "arch": arch, "metrics": bm, "promotion_status": "Base"})
        models_summary.append(
            {
                "label": ft_lbl,
                "arch": arch,
                "metrics": fm,
                "delta_chrf_pp": round(fm["chrf_pp"] - bm["chrf_pp"], 2),
                "delta_ko_chrf_pp": round(ft_ko - base_ko, 2),
                "delta_es_chrf_pp": round(ft_es - base_es, 2),
                "promotion_status": "PROMOTED" if promoted else "HOLD",
            }
        )

    # Mine hard cases where fine-tuned models struggled or lost to Base
    hard_cases: list[dict[str, Any]] = []
    pred_maps = {lbl: {r["id"]: r for r in rows} for lbl, rows in preds_by_label.items()}
    for row in blind_rows:
        rid = row["id"]
        src_lang = row.get("src_lang", "ko")
        src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
        reasons: list[str] = []
        for arch, _, ft_lbl in pair_specs:
            pr = pred_maps[ft_lbl][rid]
            if not pr["parse_ok"]:
                reasons.append(f"{arch}_parse_fail")
            elif any(not nl for nl in pr["no_leak_flags"]):
                reasons.append(f"{arch}_{src_lang}_leak")
            elif compute_corpus_chrf_pp(pr["preds"], row["en_targets"]) < 25.0:
                reasons.append(f"{arch}_low_chrf")
            jr = judge_rows_by_arch.get(arch, {}).get(rid)
            if jr and jr["ft_outcome"] == "loss":
                reasons.append(f"{arch}_judge_loss")
        if reasons:
            hard_cases.append({"id": rid, "src_lang": src_lang, "slug": row["slug"], "chapter": row["chapter"], "reasons": reasons, "src_bubbles": src_bubbles, "en_targets": row["en_targets"]})

    with (args.out_dir / "hard_cases.jsonl").open("w", encoding="utf-8") as f:
        for hc in hard_cases:
            f.write(json.dumps(hc, ensure_ascii=False) + "\n")

    scoreboard = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "blind_series": sorted({r["slug"] for r in blind_rows}),
        "blind_items": len(blind_rows),
        "blind_items_by_lang": {
            "ko": sum(1 for r in blind_rows if r.get("src_lang", "ko") == "ko"),
            "es": sum(1 for r in blind_rows if r.get("src_lang", "ko") == "es"),
        },
        "blind_bubbles": sum(len(r.get("src_bubbles") or r["ko_bubbles"]) for r in blind_rows),
        "promotions": promotions,
        "best_local_ft": best_local_lbl,
        "pair_specs": pair_specs,
        "models": models_summary,
        "judge": judge_summaries,
        "head_to_head": h2h_summaries,
        "hard_cases_count": len(hard_cases),
    }
    (args.out_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    build_html_report(
        scoreboard,
        blind_rows,
        preds_by_label,
        judge_rows_by_arch,
        args.crops_dir,
        args.out_dir / "report.html",
    )
    print("\n=== FINAL SCOREBOARD ===", flush=True)
    print(json.dumps(scoreboard, indent=2), flush=True)


if __name__ == "__main__":
    main()
