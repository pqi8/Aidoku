#!/usr/bin/env python3
"""
Clean & Teacher-Polish Aidoku Manhwa Translation Pairs (`gemma4:26b` via local Ollama).

Gate 1 modes:
- --mode blind   : cleans `v2_final/blind_exam.jsonl` (300 items / 558 bubbles + prev_lines)
                   -> `v3/blind_exam_v3.jsonl`
- --mode preview : cleans 60 contiguous quality==5 train bubbles (15 each across wt/toontop x ko/es)
                   -> `v3/train_preview_60.jsonl`
- --mode val     : cleans all pre-filtered quality==5 pairs from `val_series.json`
                   -> `v3/val_v3_pairs.jsonl`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_WORK_DIR = Path("/Users/pqi-mbp/aidoku-translation-train")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "gemma4:26b"

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MOAN_SFX_RE = re.compile(
    r"^(?:a+h+|u+g+h+|h+n+g+h+|m+m+|o+h+|e+h+|h+a+h*|k+y+a+|n+g+h+|g+a+s+p|p+h+e+w|"
    r"h+u+h|w+o+a+h|t+s+k|s+i+g+h|f+w+o+o+s+h|t+h+u+m+p|b+a+n+g|s+l+a+p|t+a+p|g+u+l+p|"
    r"w+a+v+e|p+o+p|u+m+p+h|h+m+|m+n+|s+h+|k+e+u+k|h+e+u+k|a+c+k|o+o+f|u+r+g+h|e+e+k|"
    r"s+q+u+e+e+z+e|r+u+s+t+l+e|c+l+a+c+k|c+r+e+a+k)[!?.~…\s\-,'\"]*$",
    re.I,
)
BAD_SRC_SYM_RE = re.compile(r"[®©™■□◆◇★☆]")
CJK_OR_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F\u3040-\u30FF\u4E00-\u9FFF]")
KO_WATERMARK_RE = re.compile(
    r"(구글\s*검색|뉴토끼|블랙툰|툰코|마나토끼|가장\s*빠른\s*웹툰|뉴엑스|뉴역스|뉴액|"
    r"최신화\s*업데이트|지금\s*바로\s*여기서\s*읽어보세요|wxtoor|thanks\s+for\s+visiting\s+and\s+reading)",
    re.I,
)
ES_WATERMARK_RE = re.compile(
    r"(templescan\w*|yugenmangas|olympusscan\w*|falco\s*scan|lust\s+uchuujin|"
    r"lectormanga|manhwaweb|le[eé]\s+antes\s+en|este\s+c[oó]mic\s+se\s+lee|"
    r"\b(traducci[oó]n|tipeo|correcci[oó]n|limpieza|cr[eé]ditos|creditos)\b)",
    re.I,
)
PT_LEAK_RE = re.compile(
    r"([ãõçÃÕÇ]|\b(?:não|nao|você|voce|vocês|então|entao|nossa|são|obrigado|obrigada|também|tambem|estou)\b)",
    re.I,
)

# Spanish input normalization matching Aidoku's ComicLanguageDetector.normalizeForTranslation
_ES_SENTENCE_START = set(".!?¡¿")
_ES_OPEN_WRAPPERS = set("\"'«»“”‘’()[]{}—–-")
_OCR_SL_RE = re.compile(r"(?<![A-Za-zÀ-ÿ])S[lL](?=[.,!?…~\s]|$)")
_OCR_LEADING_EQUE_RE = re.compile(r"^\s*e(qu[eé])\b", re.I)
_OCR_ES_INV_EXCL_RE = re.compile(
    r"(^|[.!?…]\s+)[Ii](no|s[ií]|qu[eé]|espera|mierda|vaya|vamos|claro|maldita|basta|"
    r"c[aá]llate|cuidado|dios|carajo|joder|qu[eé]date|d[eé]jame|su[eé]ltame|para|oye|"
    r"mira|te|lo|la|me|se|ya|ni|por|pero|as[ií])\b"
)

SYSTEM_PROMPT = (
    "You are a senior bilingual comic/manhwa localization editor producing gold-standard English speech-bubble translations.\n"
    "You receive consecutive bubbles from ONE comic chapter in reading order, each with source text (KO or ES) "
    "and an OCR'd human English reference (RAW_EN, often ALL-CAPS with occasional OCR typos).\n"
    "Rules:\n"
    "1. Set \"valid\": true whenever SRC is clean, readable text and RAW_EN translates that same comic line (even if you fix casing, typos, or phrasing). "
    "Set \"valid\": false if SRC itself contains unreadable/garbled/nonsensical OCR words (even 1-2 broken cursive gibberish words like 'Ullsio umno' in Spanish), "
    "if RAW_EN is a completely unrelated/misaligned bubble, or if SRC is nonsensical MTL.\n"
    "2. Keep RAW_EN's exact wording and character/place/item name spellings whenever RAW_EN accurately translates SRC; "
    "ONLY fix capitalization, punctuation, OCR/spelling typos, missing clauses, or clear mistranslations.\n"
    "3. Convert ALL-CAPS RAW_EN into natural English comic sentence/dialogue case: properly capitalize ALL character names, places, brands, titles, and 'I'; "
    "lowercase ordinary words after '...' or commas unless starting a new sentence.\n"
    "4. Use surrounding bubbles to keep speaker pronouns (I/you/he/she) consistent. Preserve uncensored comic slang, profanity, adult dialogue, "
    "and honorifics (Oppa, Noona, Hyung, Unnie, Sunbae).\n"
    "5. Never add markdown formatting (*italics*, **bold**) or commentary. Reply ONLY with a valid JSON array."
)


def is_all_caps_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 4:
        return False
    upper = sum(1 for c in letters if c.isupper())
    return (upper * 5) >= (len(letters) * 4)


def normalize_es_for_translation(text: str) -> str:
    """Exact port of ComicLanguageDetector.normalizeForTranslation(..., .spanish)."""
    out = text
    if is_all_caps_latin(text):
        lowered = text.lower()
        chars: list[str] = []
        cap_next = True
        for ch in lowered:
            if ch in _ES_SENTENCE_START:
                cap_next = True
                chars.append(ch)
            elif cap_next and ch.isalpha():
                chars.append(ch.upper())
                cap_next = False
            else:
                if cap_next and not (ch.isspace() or ch in _ES_OPEN_WRAPPERS):
                    cap_next = False
                chars.append(ch)
        out = "".join(chars)

    out = _OCR_SL_RE.sub("Sí", out)
    if "?" in out and _OCR_LEADING_EQUE_RE.search(out):
        out = _OCR_LEADING_EQUE_RE.sub("¿Qué", out, count=1)

    def _fix_inv_excl(m: re.Match[str]) -> str:
        prefix = m.group(1) or ""
        raw_word = m.group(2)
        if raw_word.lower() in ("si", "sí"):
            fixed = "Sí"
        else:
            fixed = raw_word[0].upper() + raw_word[1:]
        return f"{prefix}¡{fixed}"

    out = _OCR_ES_INV_EXCL_RE.sub(_fix_inv_excl, out)
    return out


def sanitize_target(text: str) -> str:
    cleaned = str(text or "").replace("*", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"') and '"' not in cleaned[1:-1]:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def is_valid_clean_target(text: str) -> bool:
    if not text:
        return False
    if not any("A" <= c <= "Z" or "a" <= c <= "z" for c in text):
        return False
    if CJK_OR_HANGUL_RE.search(text):
        return False
    return True


def call_ollama_json_array(
    items: list[tuple[str, str]],
    lang: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
) -> list[dict[str, Any]] | None:
    tag = lang.upper()
    lines = []
    for idx, (src_txt, raw_en) in enumerate(items, 1):
        lines.append(f"[{idx}] {tag}: {src_txt.strip()}\n    RAW_EN: {raw_en.strip()}")
    usr_prompt = (
        f"Clean these {len(items)} consecutive {tag}->EN comic bubbles.\n\n"
        + "\n".join(lines)
        + '\n\nReply ONLY with JSON: [{"idx":1,"valid":true,"en":"..."}, ...]'
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": usr_prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": max(512, len(items) * 80)},
    }
    data = json.dumps(payload).encode("utf-8")
    endpoint = ollama_url.rstrip("/") + "/api/chat"
    for attempt in range(3):
        req = urllib.request.Request(endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with _NO_PROXY_OPENER.open(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = str(body.get("message", {}).get("content") or "").strip()
            raw = re.sub(r"```(?:json)?", "", raw, flags=re.I).replace("```", "").strip()
            i0, i1 = raw.find("["), raw.rfind("]")
            if i0 >= 0 and i1 > i0:
                arr = json.loads(raw[i0 : i1 + 1])
                if isinstance(arr, list):
                    return [x for x in arr if isinstance(x, dict)]
        except Exception as exc:
            if attempt == 2:
                print(f"[warn] ollama JSON parse/HTTP failed: {exc}", flush=True)
            time.sleep(0.5 * (attempt + 1))
    return None


def clean_items_recursive(
    items: list[tuple[str, str]],
    lang: str,
    ollama_url: str,
    model: str,
) -> list[dict[str, Any]]:
    arr = call_ollama_json_array(items, lang, ollama_url=ollama_url, model=model)
    by_idx: dict[int, dict[str, Any]] = {}
    if arr:
        for obj in arr:
            try:
                by_idx[int(obj["idx"])] = obj
            except Exception:
                pass
    if len(by_idx) == len(items):
        out: list[dict[str, Any]] = []
        for idx, (_src, raw_en) in enumerate(items, 1):
            obj = by_idx[idx]
            en_clean = sanitize_target(obj.get("en") or "")
            valid = bool(obj.get("valid", False)) and is_valid_clean_target(en_clean)
            out.append({"valid": valid, "en": en_clean if valid else raw_en})
        return out

    if len(items) > 1:
        mid = len(items) // 2
        return clean_items_recursive(items[:mid], lang, ollama_url, model) + clean_items_recursive(
            items[mid:], lang, ollama_url, model
        )

    return [{"valid": False, "en": sanitize_target(items[0][1])}]


def prefilter_q5_pair(r: dict[str, Any]) -> bool:
    if not r.get("keep") or int(r.get("quality", 0)) < 5:
        return False
    lang = r.get("src_lang") or "ko"
    src_txt = (r.get("src_text") or r.get("ko") or "").strip()
    en_txt = (r.get("clean_en") or "").strip()
    if not src_txt or not en_txt:
        return False
    if BAD_SRC_SYM_RE.search(src_txt):
        return False
    if lang == "ko" and KO_WATERMARK_RE.search(src_txt):
        return False
    if lang == "es":
        if ES_WATERMARK_RE.search(src_txt) or PT_LEAK_RE.search(src_txt):
            return False
        if len(src_txt) >= 12 and difflib.SequenceMatcher(None, src_txt.lower(), en_txt.lower()).ratio() >= 0.90:
            return False
        if len(src_txt) >= 12:
            ratio = len(en_txt) / max(1, len(src_txt))
            if ratio > 2.6 or ratio < 0.35:
                return False
    if MOAN_SFX_RE.match(en_txt):
        return False
    en_letters = sum(1 for c in en_txt if c.isalpha())
    src_letters = sum(1 for c in src_txt if c.isalpha())
    if en_letters <= 2 or src_letters <= 1:
        return False
    return True


def load_audited_pairs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def run_blind_mode(args: argparse.Namespace) -> None:
    out_path = args.out_dir / "blind_exam_v3.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    blind_rows = [json.loads(l) for l in args.blind_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    aud_rows = load_audited_pairs(args.audited_jsonl)
    blind_series = set(json.loads(args.blind_series_json.read_text(encoding="utf-8")))

    # Index audited rows for raw_en lookup of both item bubbles and prev_lines
    by_src: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    by_clean_en: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for r in aud_rows:
        if r.get("slug") not in blind_series or not r.get("keep"):
            continue
        lang = r.get("src_lang") or "ko"
        ch = int(r["chapter"])
        src_t = (r.get("src_text") or r.get("ko") or "").strip()
        by_src[(r["slug"], ch, lang, src_t)] = r
        by_clean_en[(r["slug"], ch, lang, (r.get("clean_en") or "").strip())] = r

    # Group blind items by chapter so Gemma cleans each chapter's bubbles together for coreference consistency
    chapter_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in blind_rows:
        chapter_groups[(row["slug"], int(row["chapter"]), row.get("src_lang") or "ko")].append(row)

    def process_chapter(key: tuple[str, int, str], group_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        slug, ch, lang = key
        # Collect unique bubbles to clean in chapter order: prev_lines matches + item bubbles
        ordered_pairs: list[tuple[str, str]] = []
        pair_index_by_key: dict[tuple[str, str], int] = {}

        def register_pair(src_txt: str, raw_en: str) -> int:
            k = (src_txt.strip(), raw_en.strip())
            if k not in pair_index_by_key:
                pair_index_by_key[k] = len(ordered_pairs)
                ordered_pairs.append(k)
            return pair_index_by_key[k]

        unmatched_prevs: list[str] = []
        unmatched_prev_set: set[str] = set()
        for row in group_rows:
            for pl in row.get("prev_lines") or []:
                m = by_clean_en.get((slug, ch, lang, pl.strip()))
                if m:
                    s_txt = (m.get("src_text") or m.get("ko") or "").strip()
                    register_pair(s_txt, m["en_ocr_raw"])
                elif pl.strip() not in unmatched_prev_set:
                    unmatched_prev_set.add(pl.strip())
                    unmatched_prevs.append(pl.strip())
            srcs = row.get("src_bubbles") or row.get("ko_bubbles")
            raw_ens = row.get("en_ocr_raw") or row["en_targets"]
            for s_txt, r_en in zip(srcs, raw_ens):
                m = by_src.get((slug, ch, lang, s_txt.strip()))
                eff_raw = m["en_ocr_raw"] if m else r_en
                register_pair(s_txt, eff_raw)

        # Chunk into <= 16-bubble requests
        cleaned_list: list[dict[str, Any]] = []
        for start in range(0, len(ordered_pairs), args.chunk_size):
            batch = ordered_pairs[start : start + args.chunk_size]
            cleaned_list.extend(clean_items_recursive(batch, lang, args.ollama_url, args.model))

        # For any unmatched prev_line string, ask Gemma to normalize casing/names cleanly
        unmatched_map: dict[str, str] = {}
        if unmatched_prevs:
            syn_pairs = [(f"(prior {lang.upper()} context)", p) for p in unmatched_prevs]
            syn_res = clean_items_recursive(syn_pairs, lang, args.ollama_url, args.model)
            for orig, res in zip(unmatched_prevs, syn_res):
                unmatched_map[orig] = res["en"] if res["valid"] else orig

        updated_rows: dict[str, dict[str, Any]] = {}
        for row in group_rows:
            new_row = dict(row)
            old_en = list(row["en_targets"])
            new_row["en_targets_v2"] = old_en

            new_prevs: list[str] = []
            for pl in row.get("prev_lines") or []:
                m = by_clean_en.get((slug, ch, lang, pl.strip()))
                if m:
                    s_txt = (m.get("src_text") or m.get("ko") or "").strip()
                    pidx = pair_index_by_key[(s_txt.strip(), m["en_ocr_raw"].strip())]
                    res = cleaned_list[pidx]
                    new_prevs.append(res["en"] if res["valid"] else pl)
                else:
                    new_prevs.append(unmatched_map.get(pl.strip(), pl))
            new_row["prev_lines"] = new_prevs

            srcs = row.get("src_bubbles") or row.get("ko_bubbles")
            raw_ens = row.get("en_ocr_raw") or row["en_targets"]
            new_srcs = []
            new_tgts = []
            valid_flags = []
            for idx_b, (s_txt, r_en) in enumerate(zip(srcs, raw_ens)):
                m = by_src.get((slug, ch, lang, s_txt.strip()))
                eff_raw = m["en_ocr_raw"] if m else r_en
                pidx = pair_index_by_key[(s_txt.strip(), eff_raw.strip())]
                res = cleaned_list[pidx]
                norm_src = normalize_es_for_translation(s_txt) if lang == "es" else s_txt
                new_srcs.append(norm_src)
                new_tgts.append(res["en"] if res["valid"] else old_en[idx_b])
                valid_flags.append(bool(res["valid"]))

            new_row["src_bubbles"] = new_srcs
            new_row["ko_bubbles"] = new_srcs
            new_row["en_targets"] = new_tgts
            new_row["v3_valid_flags"] = valid_flags
            updated_rows[row["id"]] = new_row

        return updated_rows

    t0 = time.time()
    all_updated: dict[str, dict[str, Any]] = {}
    items = sorted(chapter_groups.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(process_chapter, k, v) for k, v in items]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            all_updated.update(fut.result())
            if done_i % 5 == 0 or done_i == len(futs):
                print(f"[blind] {done_i}/{len(futs)} chapter groups ({time.time() - t0:.1f}s)", flush=True)

    ordered_out = [all_updated[r["id"]] for r in blind_rows]
    with out_path.open("w", encoding="utf-8") as f:
        for r in ordered_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Hygiene report + samples
    total_bubs = sum(len(r["en_targets"]) for r in ordered_out)
    valid_bubs = sum(sum(1 for fl in r["v3_valid_flags"] if fl) for r in ordered_out)
    allcaps_tgts = sum(1 for r in ordered_out for t in r["en_targets"] if is_all_caps_latin(t))
    stars = sum(1 for r in ordered_out for t in r["en_targets"] if "*" in t)
    leaks = sum(1 for r in ordered_out for t in r["en_targets"] if CJK_OR_HANGUL_RE.search(t))
    print(
        f"[blind] DONE -> {out_path} ({len(ordered_out)} items, {total_bubs} bubs, "
        f"valid={valid_bubs}/{total_bubs}, allcaps={allcaps_tgts}, md_stars={stars}, cjk_leaks={leaks})"
    )


def pair_key(r: dict[str, Any]) -> tuple[str, int, str, int]:
    return (
        str(r["slug"]),
        int(r["chapter"]),
        str(r.get("src_lang") or "ko"),
        int(r["pair_idx"]),
    )


def clean_pair_list(
    pairs: list[dict[str, Any]],
    ollama_url: str,
    model: str,
    chunk_size: int,
    concurrency: int,
    label: str,
    checkpoint_path: Path | None = None,
    seed_checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    done_by_key: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for ck_path in (seed_checkpoint_path, checkpoint_path):
        if ck_path and ck_path.exists():
            with ck_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        done_by_key[pair_key(rec)] = rec
                    except Exception:
                        continue

    target_keys = {pair_key(r) for r in pairs}
    todo = [r for r in pairs if pair_key(r) not in done_by_key]
    if done_by_key:
        already = sum(1 for k in target_keys if k in done_by_key)
        print(f"[{label}] Resuming: {already}/{len(target_keys)} pairs already done, {len(todo)} remaining", flush=True)

    by_ch: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in todo:
        by_ch[(r["slug"], int(r["chapter"]), r.get("src_lang") or "ko")].append(r)

    jobs: list[tuple[tuple[str, int, str], list[dict[str, Any]]]] = []
    for key, ch_rows in sorted(by_ch.items()):
        ordered = sorted(ch_rows, key=lambda x: int(x["pair_idx"]))
        for i in range(0, len(ordered), chunk_size):
            jobs.append((key, ordered[i : i + chunk_size]))

    def run_job(job: tuple[tuple[str, int, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        (_slug, _ch, lang), chunk = job
        items = [((r.get("src_text") or r.get("ko") or "").strip(), r["en_ocr_raw"].strip()) for r in chunk]
        cleaned = clean_items_recursive(items, lang, ollama_url, model)
        out: list[dict[str, Any]] = []
        for r, res in zip(chunk, cleaned):
            nr = dict(r)
            src_txt = (r.get("src_text") or r.get("ko") or "").strip()
            nr["src_lang"] = lang
            nr["src_text_raw"] = src_txt
            nr["src_text"] = normalize_es_for_translation(src_txt) if lang == "es" else src_txt
            if lang == "ko":
                nr["ko"] = nr["src_text"]
            nr["clean_en_v2"] = r["clean_en"]
            nr["clean_en"] = res["en"]
            nr["v3_valid"] = bool(res["valid"])
            out.append(nr)
        return out

    write_lock = threading.Lock()
    ckpt_f = None
    if checkpoint_path and jobs:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_f = checkpoint_path.open("a", encoding="utf-8")

    try:
        t0 = time.time()
        new_bubs = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res_rows = fut.result()
                with write_lock:
                    new_bubs += len(res_rows)
                    for nr in res_rows:
                        done_by_key[pair_key(nr)] = nr
                        if ckpt_f is not None:
                            ckpt_f.write(json.dumps(nr, ensure_ascii=False) + "\n")
                    if ckpt_f is not None:
                        ckpt_f.flush()
                if done_i % 10 == 0 or done_i == len(futs):
                    elapsed = time.time() - t0
                    rate = new_bubs / max(0.1, elapsed)
                    print(
                        f"[{label}] {done_i}/{len(jobs)} chunks ({len(done_by_key)}/{len(target_keys)} bubs, "
                        f"{rate:.2f} bub/s, {elapsed:.1f}s)",
                        flush=True,
                    )
    finally:
        if ckpt_f is not None:
            ckpt_f.close()

    out_rows = [done_by_key[k] for k in target_keys if k in done_by_key]
    out_rows.sort(key=lambda r: pair_key(r))
    return out_rows


def run_preview_mode(args: argparse.Namespace) -> None:
    out_path = args.out_dir / "train_preview_60.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aud_rows = load_audited_pairs(args.audited_jsonl)
    val_s = set(json.loads(args.val_series_json.read_text(encoding="utf-8")))
    blind_s = set(json.loads(args.blind_series_json.read_text(encoding="utf-8")))

    by_bucket_ch: dict[tuple[str, str], dict[tuple[str, int], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in aud_rows:
        if r["slug"] in val_s or r["slug"] in blind_s:
            continue
        if not prefilter_q5_pair(r):
            continue
        lang = r.get("src_lang") or "ko"
        src_bucket = "wt" if r["slug"].startswith("wt-") else "toontop"
        by_bucket_ch[(src_bucket, lang)][(r["slug"], int(r["chapter"]))].append(r)

    chosen: list[dict[str, Any]] = []
    for key in [("wt", "ko"), ("toontop", "ko"), ("wt", "es"), ("toontop", "es")]:
        cands = [(k, sorted(v, key=lambda x: int(x["pair_idx"]))) for k, v in by_bucket_ch[key].items() if len(v) >= 20]
        cands.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        picked_ch, picked_rows = cands[len(cands) // 4]
        print(f"[preview] bucket={key}: picked {picked_ch} ({len(picked_rows)} q5 pairs -> taking first 15)")
        chosen.extend(picked_rows[:15])

    cleaned = clean_pair_list(chosen, args.ollama_url, args.model, chunk_size=15, concurrency=args.concurrency, label="preview")
    with out_path.open("w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    valid_cnt = sum(1 for r in cleaned if r["v3_valid"])
    print(f"[preview] DONE -> {out_path} ({len(cleaned)} rows, valid={valid_cnt}/{len(cleaned)})")


def run_val_mode(args: argparse.Namespace) -> None:
    out_path = args.out_dir / "val_v3_pairs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aud_rows = load_audited_pairs(args.audited_jsonl)
    val_s = set(json.loads(args.val_series_json.read_text(encoding="utf-8")))
    val_pairs = [r for r in aud_rows if r["slug"] in val_s and prefilter_q5_pair(r)]
    print(f"[val] Pre-filtered val Q5 pairs: {len(val_pairs)}")
    cleaned = clean_pair_list(val_pairs, args.ollama_url, args.model, chunk_size=args.chunk_size, concurrency=args.concurrency, label="val")
    with out_path.open("w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    valid_cnt = sum(1 for r in cleaned if r["v3_valid"])
    print(f"[val] DONE -> {out_path} ({len(cleaned)} rows, valid={valid_cnt}/{len(cleaned)})")


def select_round_robin_chapters(
    by_slug_ch: dict[str, dict[int, list[dict[str, Any]]]],
    target_pairs: int,
    min_rich_ch: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if target_pairs <= 0:
        picked = [
            p
            for slug in sorted(by_slug_ch.keys())
            for ch in sorted(by_slug_ch[slug].keys())
            for p in sorted(by_slug_ch[slug][ch], key=lambda x: int(x["pair_idx"]))
        ]
        ch_count = sum(len(chs) for chs in by_slug_ch.values())
        return picked, {"series": len(by_slug_ch), "chapters": ch_count, "pairs": len(picked)}

    slugs = sorted(by_slug_ch.keys())
    pass1_queues: dict[str, list[int]] = {}
    pass2_queues: dict[str, list[int]] = {}
    for s in slugs:
        rich, small = [], []
        for ch in sorted(by_slug_ch[s].keys()):
            if len(by_slug_ch[s][ch]) >= min_rich_ch:
                rich.append(ch)
            else:
                small.append(ch)
        pass1_queues[s] = rich
        pass2_queues[s] = small

    picked: list[dict[str, Any]] = []
    picked_series: set[str] = set()
    picked_chapters = 0
    for queues in (pass1_queues, pass2_queues):
        while len(picked) < target_pairs:
            progressed = False
            for s in slugs:
                if len(picked) >= target_pairs:
                    break
                q = queues[s]
                if not q:
                    continue
                ch = q.pop(0)
                rows = sorted(by_slug_ch[s][ch], key=lambda x: int(x["pair_idx"]))
                picked.extend(rows)
                picked_series.add(s)
                picked_chapters += 1
                progressed = True
            if not progressed:
                break

    return picked, {"series": len(picked_series), "chapters": picked_chapters, "pairs": len(picked)}


def run_train_mode(args: argparse.Namespace) -> None:
    out_path = args.out_dir / args.out_pairs_name
    sel_path = args.out_dir / args.selection_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    aud_rows = load_audited_pairs(args.audited_jsonl)
    val_s = set(json.loads(args.val_series_json.read_text(encoding="utf-8")))
    blind_s = set(json.loads(args.blind_series_json.read_text(encoding="utf-8")))
    extra_excl_s: set[str] = set()
    if args.exclude_series_json and args.exclude_series_json.exists():
        extra_excl_s = set(json.loads(args.exclude_series_json.read_text(encoding="utf-8")))
    assert val_s.isdisjoint(blind_s), "val_series and blind_series overlap!"

    buckets: dict[tuple[str, str], dict[str, dict[int, list[dict[str, Any]]]]] = {
        ("wt", "ko"): defaultdict(lambda: defaultdict(list)),
        ("wt", "es"): defaultdict(lambda: defaultdict(list)),
        ("toontop", "ko"): defaultdict(lambda: defaultdict(list)),
        ("toontop", "es"): defaultdict(lambda: defaultdict(list)),
    }
    for r in aud_rows:
        slug = r["slug"]
        if slug in val_s or slug in blind_s or slug in extra_excl_s:
            continue
        if not prefilter_q5_pair(r):
            continue
        lang = r.get("src_lang") or "ko"
        if lang not in ("ko", "es"):
            continue
        src_bucket = "wt" if slug.startswith("wt-") else "toontop"
        buckets[(src_bucket, lang)][slug][int(r["chapter"])].append(r)

    targets = {
        ("wt", "ko"): args.wt_ko_limit,
        ("wt", "es"): args.wt_es_limit,
        ("toontop", "ko"): args.toontop_ko_limit,
        ("toontop", "es"): args.toontop_es_limit,
    }
    selected: list[dict[str, Any]] = []
    sel_summary: dict[str, Any] = {}
    for bkey in [("wt", "ko"), ("wt", "es"), ("toontop", "ko"), ("toontop", "es")]:
        picked, stats = select_round_robin_chapters(buckets[bkey], targets[bkey])
        selected.extend(picked)
        sel_summary[f"{bkey[0]}_{bkey[1]}"] = stats

    selected_slugs = {r["slug"] for r in selected}
    assert selected_slugs.isdisjoint(val_s), "Leakage with val_series!"
    assert selected_slugs.isdisjoint(blind_s), "Leakage with blind_series!"
    assert selected_slugs.isdisjoint(extra_excl_s), "Leakage with exclude_series!"

    sel_manifest = {
        "total_selected": len(selected),
        "by_lang": dict(Counter(r.get("src_lang") or "ko" for r in selected)),
        "buckets": sel_summary,
        "excluded_extra_series": sorted(extra_excl_s),
    }
    sel_path.write_text(json.dumps(sel_manifest, indent=2), encoding="utf-8")
    print(f"[train] Selection written -> {sel_path}\n{json.dumps(sel_manifest, indent=2)}", flush=True)

    cleaned = clean_pair_list(
        selected,
        args.ollama_url,
        args.model,
        chunk_size=args.chunk_size,
        concurrency=args.concurrency,
        label="train",
        checkpoint_path=out_path,
        seed_checkpoint_path=args.seed_checkpoint,
    )
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)
    valid_cnt = sum(1 for r in cleaned if r["v3_valid"])
    print(f"[train] DONE -> {out_path} ({len(cleaned)} rows, valid={valid_cnt}/{len(cleaned)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean v3 Aidoku comic translation datasets using local Gemma 4 26B.")
    ap.add_argument("--mode", choices=["blind", "preview", "val", "train"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--audited-jsonl", type=Path, default=None)
    ap.add_argument("--blind-jsonl", type=Path, default=None)
    ap.add_argument("--val-series-json", type=Path, default=None)
    ap.add_argument("--blind-series-json", type=Path, default=None)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--wt-ko-limit", type=int, default=0)
    ap.add_argument("--wt-es-limit", type=int, default=0)
    ap.add_argument("--toontop-ko-limit", type=int, default=8000)
    ap.add_argument("--toontop-es-limit", type=int, default=6000)
    ap.add_argument("--exclude-series-json", type=Path, default=None)
    ap.add_argument("--seed-checkpoint", type=Path, default=None)
    ap.add_argument("--out-pairs-name", default="train_v3_pairs.jsonl")
    ap.add_argument("--selection-name", default="train_v3_selection.json")
    args = ap.parse_args()

    args.out_dir = args.out_dir or (args.work_dir / "datasets/v3")
    args.audited_jsonl = args.audited_jsonl or (args.work_dir / "datasets/audited_pairs_v2.jsonl")
    args.blind_jsonl = args.blind_jsonl or (args.work_dir / "datasets/v2_final/blind_exam.jsonl")
    args.val_series_json = args.val_series_json or (args.work_dir / "datasets/v2_final/val_series.json")
    args.blind_series_json = args.blind_series_json or (args.work_dir / "datasets/v2_final/blind_exam_series.json")

    if args.mode == "blind":
        run_blind_mode(args)
    elif args.mode == "preview":
        run_preview_mode(args)
    elif args.mode == "val":
        run_val_mode(args)
    elif args.mode == "train":
        run_train_mode(args)


if __name__ == "__main__":
    main()
