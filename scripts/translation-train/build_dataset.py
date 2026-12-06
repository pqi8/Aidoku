#!/usr/bin/env python3
"""
Leak-Free Dataset Builder for Aidoku Korean->English Manhwa Translation.

Reads `audited_pairs.jsonl` (output of `audit_pairs_5090.py`), enforces strict
series-level train/val/blind_exam isolation (persisting `blind_exam_series.json`
and `val_series.json` across runs), constructs both batch (2..5 / 2..10 bubbles)
and single-bubble Aidoku-faithful examples with rolling chapter context, and crops
visual bubble thumbnails for the frozen blind-exam HTML report.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from aidoku_prompts import render_chat_pair

DEFAULT_WORK_DIR = Path("/Users/pqi-mbp/aidoku-translation-train")
KO_WATERMARK_RE = re.compile(r"(구글\s*검색|뉴토끼|블랙툰|툰코|마나토끼|가장\s*빠른\s*웹툰)")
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
COMMON_ACRONYMS = {"ok", "tv", "pc", "ac", "ceo", "vip", "sos", "hp", "mp"}
_PRONOUN_I_RE = re.compile(r"\bi(?=(?:'(?:m|ll|ve|d|re)\b|\b))")
_ACRONYM_RE = re.compile(r"\b(" + "|".join(sorted(COMMON_ACRONYMS)) + r")\b", re.I)
_TIME_AMPM_RE = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*)(am|pm)\b", re.I)


def is_mostly_allcaps(text: str) -> bool:
    letters = [c for c in text if c.isalpha() and c.isascii()]
    if len(letters) < 4:
        return False
    upper = sum(1 for c in letters if c.isupper())
    return (upper * 5) >= (len(letters) * 4)


def truecase_if_allcaps(text: str) -> tuple[str, bool]:
    if not is_mostly_allcaps(text):
        return text, False
    lowered = text.lower()
    out: list[str] = []
    cap_next = True
    wrappers = set("\"'()[]{}—–- ")
    for ch in lowered:
        if ch in ".!?":
            cap_next = True
            out.append(ch)
        elif cap_next and ch.isalpha():
            out.append(ch.upper())
            cap_next = False
        else:
            if cap_next and ch not in wrappers and not ch.isspace():
                cap_next = False
            out.append(ch)
    res = "".join(out)
    res = _PRONOUN_I_RE.sub("I", res)
    res = _ACRONYM_RE.sub(lambda m: m.group(1).upper(), res)
    res = _TIME_AMPM_RE.sub(lambda m: m.group(1) + m.group(2).upper(), res)
    if res.lower() != text.lower():
        return text, False
    return res, True


def crop_bubble_thumbnail(
    slice_path_str: str,
    rect: list[float],
    out_path: Path,
    pad_frac: float = 0.35,
    max_width: int = 380,
) -> str | None:
    if not slice_path_str or not rect or len(rect) != 4:
        return None
    src = Path(slice_path_str)
    if not src.exists():
        return None
    try:
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            x, y, bw, bh = rect
            px = max(0.04, bw * pad_frac)
            py = max(0.008, bh * pad_frac)
            x0 = max(0, int((x - px) * w))
            y0 = max(0, int((y - py) * h))
            x1 = min(w, int((x + bw + px) * w))
            y1 = min(h, int((y + bh + py) * h))
            if x1 - x0 < 8 or y1 - y0 < 8:
                return None
            crop = rgb.crop((x0, y0, x1, y1))
            cw, ch = crop.size
            if cw > max_width:
                nh = max(1, int(round(ch * max_width / cw)))
                crop = crop.resize((max_width, nh), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out_path, format="JPEG", quality=82)
            return str(out_path.name)
    except Exception:
        return None


def _pick_spaced_subset(items: list[str], count: int) -> list[str]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    idxs = []
    used = set()
    for i in range(count):
        pos = int(round(i * (len(items) - 1) / (count - 1)))
        if pos not in used:
            idxs.append(pos)
            used.add(pos)
    for k in range(len(items)):
        if len(idxs) >= count:
            break
        if k not in used:
            idxs.append(k)
            used.add(k)
    return [items[i] for i in idxs[:count]]


def assign_series_splits(
    series_meta: dict[str, dict[str, Any]],
    out_dir: Path,
    blind_ko_count: int = 5,
    val_ko_count: int = 3,
    blind_es_count: int = 4,
    val_es_count: int = 2,
    min_series_pairs: int = 20,
    resplit: bool = False,
) -> tuple[set[str], set[str], set[str]]:
    eligible = sorted(
        slug for slug, info in series_meta.items() if info["kept"] >= min_series_pairs
    )
    if len(eligible) < 3:
        eligible = sorted(series_meta.keys())

    blind_file = out_dir / "blind_exam_series.json"
    val_file = out_dir / "val_series.json"

    if not resplit and blind_file.exists() and val_file.exists():
        blind_series = set(json.loads(blind_file.read_text(encoding="utf-8")))
        val_series = set(json.loads(val_file.read_text(encoding="utf-8")))
        train_series = {s for s in eligible if s not in blind_series and s not in val_series}
    else:
        def genre_key(s: str) -> tuple[str, int, str]:
            gs = series_meta[s].get("genres") or ["ZZZ"]
            return (gs[0], -series_meta[s]["kept"], s)

        es_eligible = sorted(
            [s for s in eligible if series_meta[s].get("kept_es", 0) >= min_series_pairs],
            key=genre_key,
        )
        # Allocate ES series into blind/val while leaving >= half of ES series (or >= 4) in train
        max_es_holdout = max(0, len(es_eligible) - max(3, len(es_eligible) // 2))
        eff_es_blind = min(blind_es_count, max(1, len(es_eligible) // 3)) if len(es_eligible) >= 4 else (1 if len(es_eligible) >= 3 else 0)
        eff_es_val = min(val_es_count, max(0, max_es_holdout - eff_es_blind))

        blind_es = set(_pick_spaced_subset(es_eligible, eff_es_blind))
        rem_es = [s for s in es_eligible if s not in blind_es]
        val_es = set(_pick_spaced_subset(rem_es, eff_es_val))

        ko_pool = sorted(
            [
                s for s in eligible
                if s not in blind_es and s not in val_es and series_meta[s].get("kept_ko", 0) >= min_series_pairs
            ],
            key=genre_key,
        )
        eff_ko_blind = min(blind_ko_count, max(1, len(ko_pool) // 5)) if ko_pool else 0
        eff_ko_val = min(val_ko_count, max(1, len(ko_pool) // 7)) if len(ko_pool) >= 4 else 0

        blind_ko = set(_pick_spaced_subset(ko_pool, eff_ko_blind))
        rem_ko = [s for s in ko_pool if s not in blind_ko]
        val_ko = set(_pick_spaced_subset(rem_ko, eff_ko_val))

        blind_series = blind_es | blind_ko
        val_series = val_es | val_ko
        train_series = {s for s in eligible if s not in blind_series and s not in val_series}

        out_dir.mkdir(parents=True, exist_ok=True)
        blind_file.write_text(json.dumps(sorted(blind_series), indent=2), encoding="utf-8")
        val_file.write_text(json.dumps(sorted(val_series), indent=2), encoding="utf-8")

    assert train_series.isdisjoint(val_series), "Series leakage between train and val!"
    assert train_series.isdisjoint(blind_series), "Series leakage between train and blind_exam!"
    assert val_series.isdisjoint(blind_series), "Series leakage between val and blind_exam!"
    return train_series, val_series, blind_series


def build_chapter_runs(pairs_in_chapter: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a chapter's pairs into contiguous kept runs (preserving natural dialogue continuity)."""
    ordered = sorted(pairs_in_chapter, key=lambda r: int(r["pair_idx"]))
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    last_idx: int | None = None
    for p in ordered:
        idx = int(p["pair_idx"])
        if not p.get("keep"):
            if cur:
                runs.append(cur)
                cur = []
            last_idx = None
            continue
        if last_idx is not None and idx - last_idx > 2:
            if cur:
                runs.append(cur)
                cur = []
        cur.append(p)
        last_idx = idx
    if cur:
        runs.append(cur)
    return runs


def make_rows_for_runs(
    runs: list[list[dict[str, Any]]],
    rng: random.Random,
    chunk_min: int,
    chunk_max: int,
    single_prob: float = 0.35,
    max_context_lines: int = 5,
    include_both_modes_for_train: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        pos = 0
        prev_context: list[str] = []
        while pos < len(run):
            remaining = len(run) - pos
            use_single = (remaining == 1) or (rng.random() < single_prob)
            if use_single:
                p = run[pos]
                lang = p.get("src_lang") or "ko"
                src_txt = p.get("src_text") or p.get("ko") or ""
                rows.append(
                    {
                        "id": f"{p['slug']}_ch{p['chapter']}_{lang}_s{p['pair_idx']}",
                        "slug": p["slug"],
                        "title": p.get("title", p["slug"]),
                        "genres": p.get("genres", []),
                        "chapter": int(p["chapter"]),
                        "src_lang": lang,
                        "mode": "single",
                        "prev_lines": list(prev_context[-max_context_lines:]),
                        "src_bubbles": [src_txt],
                        "ko_bubbles": [src_txt],
                        "en_targets": [p["clean_en"]],
                        "en_ocr_raw": [p["en_ocr_raw"]],
                        "first_pair": p,
                    }
                )
                prev_context.append(p["clean_en"])
                pos += 1
            else:
                sz = min(remaining, rng.randint(chunk_min, chunk_max))
                if sz == 1:
                    continue
                chunk = run[pos : pos + sz]
                lang = chunk[0].get("src_lang") or "ko"
                src_list = [x.get("src_text") or x.get("ko") or "" for x in chunk]
                rows.append(
                    {
                        "id": f"{chunk[0]['slug']}_ch{chunk[0]['chapter']}_{lang}_b{chunk[0]['pair_idx']}_{chunk[-1]['pair_idx']}",
                        "slug": chunk[0]["slug"],
                        "title": chunk[0].get("title", chunk[0]["slug"]),
                        "genres": chunk[0].get("genres", []),
                        "chapter": int(chunk[0]["chapter"]),
                        "src_lang": lang,
                        "mode": "batch",
                        "prev_lines": list(prev_context[-max_context_lines:]),
                        "src_bubbles": src_list,
                        "ko_bubbles": list(src_list),
                        "en_targets": [x["clean_en"] for x in chunk],
                        "en_ocr_raw": [x["en_ocr_raw"] for x in chunk],
                        "first_pair": chunk[0],
                    }
                )
                if include_both_modes_for_train:
                    sub_prev = list(prev_context[-max_context_lines:])
                    for x in chunk:
                        if rng.random() < 0.45:
                            x_src = x.get("src_text") or x.get("ko") or ""
                            rows.append(
                                {
                                    "id": f"{x['slug']}_ch{x['chapter']}_{lang}_xs{x['pair_idx']}",
                                    "slug": x["slug"],
                                    "title": x.get("title", x["slug"]),
                                    "genres": x.get("genres", []),
                                    "chapter": int(x["chapter"]),
                                    "src_lang": lang,
                                    "mode": "single",
                                    "prev_lines": list(sub_prev[-max_context_lines:]),
                                    "src_bubbles": [x_src],
                                    "ko_bubbles": [x_src],
                                    "en_targets": [x["clean_en"]],
                                    "en_ocr_raw": [x["en_ocr_raw"]],
                                    "first_pair": x,
                                }
                            )
                        sub_prev.append(x["clean_en"])
                prev_context.extend(x["clean_en"] for x in chunk)
                pos += sz
    return rows


def balance_train_languages(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Mildly upsample the smaller language (up to 1.5x) if count < 65% of larger language."""
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_lang[r.get("src_lang", "ko")].append(r)
    if len(by_lang) < 2:
        return list(rows)
    langs = sorted(by_lang.keys())
    small_lang = min(langs, key=lambda l: len(by_lang[l]))
    large_lang = max(langs, key=lambda l: len(by_lang[l]))
    n_small = len(by_lang[small_lang])
    n_large = len(by_lang[large_lang])
    out = list(rows)
    if n_small > 0 and n_small < 0.65 * n_large:
        target_extra = min(int(round(0.65 * n_large)) - n_small, int(round(0.5 * n_small)))
        extra_pool = list(by_lang[small_lang])
        rng.shuffle(extra_pool)
        out.extend(extra_pool[:target_extra])
    return out


def cap_blind_exam_bilingual(
    rows: list[dict[str, Any]],
    max_per_lang: int = 150,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for lang in ("ko", "es"):
        lang_rows = [r for r in rows if r.get("src_lang", "ko") == lang]
        batches = [r for r in lang_rows if r["mode"] == "batch"]
        singles = [r for r in lang_rows if r["mode"] == "single"]
        cap_b = max_per_lang // 2
        cap_s = max_per_lang - cap_b

        def balanced_sample(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
            if len(items) <= cap:
                return items
            by_slug: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in items:
                by_slug[it["slug"]].append(it)
            for sl in by_slug:
                rng.shuffle(by_slug[sl])
            picked: list[dict[str, Any]] = []
            slugs = sorted(by_slug.keys())
            idx = 0
            while len(picked) < cap and any(by_slug.values()):
                s = slugs[idx % len(slugs)]
                idx += 1
                if by_slug[s]:
                    picked.append(by_slug[s].pop(0))
            return picked

        out.extend(balanced_sample(batches, cap_b))
        out.extend(balanced_sample(singles, cap_s))

    out.sort(key=lambda r: (r["src_lang"], r["slug"], r["chapter"], r["id"]))
    return out


def strip_for_export(row: dict[str, Any], crop_raw: str | None = None, crop_en: str | None = None) -> dict[str, Any]:
    out = {
        "id": row["id"],
        "slug": row["slug"],
        "title": row["title"],
        "genres": row["genres"],
        "chapter": row["chapter"],
        "src_lang": row.get("src_lang", "ko"),
        "mode": row["mode"],
        "prev_lines": row["prev_lines"],
        "src_bubbles": row["src_bubbles"],
        "ko_bubbles": row["ko_bubbles"],
        "en_targets": row["en_targets"],
        "en_ocr_raw": row["en_ocr_raw"],
    }
    if crop_raw:
        out["crop_raw"] = crop_raw
    if crop_en:
        out["crop_en"] = crop_en
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free bilingual Aidoku translation train/val/blind_exam datasets.")
    ap.add_argument("--audited-jsonl", type=Path, default=DEFAULT_WORK_DIR / "datasets" / "audited_pairs.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_DIR / "datasets")
    ap.add_argument("--blind-ko-count", type=int, default=5)
    ap.add_argument("--val-ko-count", type=int, default=3)
    ap.add_argument("--blind-es-count", type=int, default=4)
    ap.add_argument("--val-es-count", type=int, default=2)
    ap.add_argument("--min-series-pairs", type=int, default=20)
    ap.add_argument("--resplit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-blind-per-lang", type=int, default=150)
    ap.add_argument("--max-blind-crops", type=int, default=48)
    args = ap.parse_args()

    by_chapter: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    series_meta: dict[str, dict[str, Any]] = {}
    truecased_count = 0
    watermark_dropped = 0
    pt_leak_dropped = 0
    es_ident_dropped = 0
    still_allcaps = 0
    with args.audited_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            lang = rec.get("src_lang") or "ko"
            src_txt = rec.get("src_text") or rec.get("ko") or ""
            rec["src_lang"] = lang
            rec["src_text"] = src_txt
            if rec.get("keep"):
                if lang == "ko" and KO_WATERMARK_RE.search(src_txt):
                    rec["keep"] = False
                    rec["drop_reason"] = "ko_watermark"
                    watermark_dropped += 1
                elif lang == "es" and ES_WATERMARK_RE.search(src_txt):
                    rec["keep"] = False
                    rec["drop_reason"] = "es_watermark"
                    watermark_dropped += 1
                elif lang == "es" and PT_LEAK_RE.search(src_txt):
                    rec["keep"] = False
                    rec["drop_reason"] = "pt_leak"
                    pt_leak_dropped += 1
                elif lang == "es" and len(src_txt) >= 12 and difflib.SequenceMatcher(None, src_txt.lower(), rec["clean_en"].lower()).ratio() >= 0.90:
                    rec["keep"] = False
                    rec["drop_reason"] = "es_identical_en"
                    es_ident_dropped += 1
                else:
                    clean, changed = truecase_if_allcaps(rec["clean_en"])
                    rec["clean_en"] = clean
                    if changed:
                        truecased_count += 1
                    if is_mostly_allcaps(rec["clean_en"]):
                        still_allcaps += 1
            slug = rec["slug"]
            ch = int(rec["chapter"])
            by_chapter[(slug, ch, lang)].append(rec)
            st = series_meta.setdefault(slug, {"kept": 0, "kept_ko": 0, "kept_es": 0, "total": 0, "genres": rec.get("genres", [])})
            st["total"] += 1
            if rec.get("keep"):
                st["kept"] += 1
                st[f"kept_{lang}"] = st.get(f"kept_{lang}", 0) + 1

    train_series, val_series, blind_series = assign_series_splits(
        series_meta,
        args.out_dir,
        blind_ko_count=args.blind_ko_count,
        val_ko_count=args.val_ko_count,
        blind_es_count=args.blind_es_count,
        val_es_count=args.val_es_count,
        min_series_pairs=args.min_series_pairs,
        resplit=args.resplit,
    )

    split_runs: dict[str, list[list[dict[str, Any]]]] = {"train": [], "val": [], "blind": []}
    for (slug, _ch, _lang) in sorted(by_chapter.keys()):
        if slug in blind_series:
            target_split = "blind"
        elif slug in val_series:
            target_split = "val"
        elif slug in train_series:
            target_split = "train"
        else:
            continue
        runs = build_chapter_runs(by_chapter[(slug, _ch, _lang)])
        split_runs[target_split].extend(runs)

    rng = random.Random(args.seed)

    # Local tier (2..5 bubbles matching LlamaCPPTranslationEngine.maxChunkSize = 5)
    local_train_raw = make_rows_for_runs(
        split_runs["train"], rng, chunk_min=2, chunk_max=5, single_prob=0.30, include_both_modes_for_train=True
    )
    local_val_raw = make_rows_for_runs(
        split_runs["val"], random.Random(args.seed + 1), chunk_min=2, chunk_max=5, single_prob=0.35
    )

    # Remote tier (2..10 bubbles matching RemoteLLMTranslationEngine.maxChunkSize = 12)
    remote_train_raw = make_rows_for_runs(
        split_runs["train"], random.Random(args.seed + 2), chunk_min=2, chunk_max=10, single_prob=0.25, include_both_modes_for_train=True
    )
    remote_val_raw = make_rows_for_runs(
        split_runs["val"], random.Random(args.seed + 3), chunk_min=2, chunk_max=10, single_prob=0.30
    )

    pre_bal_local = {
        "ko": sum(1 for r in local_train_raw if r["src_lang"] == "ko"),
        "es": sum(1 for r in local_train_raw if r["src_lang"] == "es"),
    }
    local_train_raw = balance_train_languages(local_train_raw, random.Random(args.seed + 10))
    remote_train_raw = balance_train_languages(remote_train_raw, random.Random(args.seed + 11))

    # Unified frozen bilingual blind exam
    blind_all = make_rows_for_runs(
        split_runs["blind"], random.Random(args.seed + 4), chunk_min=2, chunk_max=5, single_prob=0.40
    )
    blind_capped = cap_blind_exam_bilingual(
        blind_all, max_per_lang=args.max_blind_per_lang, seed=args.seed + 5
    )

    # Crop visual thumbnails evenly across BOTH languages
    crops_dir = args.out_dir / "blind_exam_crops"
    crop_indices: set[int] = set()
    for lang in ("ko", "es"):
        lang_idxs = [i for i, r in enumerate(blind_capped) if r["src_lang"] == lang]
        k_crop = min(args.max_blind_crops // 2, len(lang_idxs))
        if lang_idxs and k_crop > 0:
            picks = _pick_spaced_subset([str(i) for i in lang_idxs], k_crop)
            crop_indices.update(int(p) for p in picks)

    blind_export: list[dict[str, Any]] = []
    for idx, row in enumerate(blind_capped):
        c_raw = c_en = None
        if idx in crop_indices:
            fp = row["first_pair"]
            c_raw = crop_bubble_thumbnail(fp.get("raw_slice", ""), fp.get("raw_rect", []), crops_dir / f"{row['id']}_raw.jpg")
            c_en = crop_bubble_thumbnail(fp.get("en_slice", ""), fp.get("en_rect", []), crops_dir / f"{row['id']}_en.jpg")
        blind_export.append(strip_for_export(row, crop_raw=c_raw, crop_en=c_en))

    # Shuffle train rows deterministically
    rng.shuffle(local_train_raw)
    rng.shuffle(remote_train_raw)

    local_train = [strip_for_export(r) for r in local_train_raw]
    local_val = [strip_for_export(r) for r in local_val_raw]
    remote_train = [strip_for_export(r) for r in remote_train_raw]
    remote_val = [strip_for_export(r) for r in remote_val_raw]

    # Assert strict zero-leakage
    assert {r["slug"] for r in local_train}.isdisjoint({r["slug"] for r in local_val})
    assert {r["slug"] for r in local_train}.isdisjoint({r["slug"] for r in blind_export})
    assert {r["slug"] for r in local_val}.isdisjoint({r["slug"] for r in blind_export})

    write_jsonl(args.out_dir / "train_local.jsonl", local_train)
    write_jsonl(args.out_dir / "val_local.jsonl", local_val)
    write_jsonl(args.out_dir / "train_remote.jsonl", remote_train)
    write_jsonl(args.out_dir / "val_remote.jsonl", remote_val)
    write_jsonl(args.out_dir / "blind_exam.jsonl", blind_export)

    def count_by_lang(items: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "ko": sum(1 for r in items if r["src_lang"] == "ko"),
            "es": sum(1 for r in items if r["src_lang"] == "es"),
        }

    manifest = {
        "train_series": sorted(train_series),
        "val_series": sorted(val_series),
        "blind_series": sorted(blind_series),
        "hygiene": {
            "truecased_count": truecased_count,
            "watermark_dropped": watermark_dropped,
            "pt_leak_dropped": pt_leak_dropped,
            "es_ident_dropped": es_ident_dropped,
            "still_allcaps": still_allcaps,
        },
        "counts": {
            "train_local_pre_balance": pre_bal_local,
            "train_local": len(local_train),
            "train_local_by_lang": count_by_lang(local_train),
            "val_local": len(local_val),
            "val_local_by_lang": count_by_lang(local_val),
            "train_remote": len(remote_train),
            "train_remote_by_lang": count_by_lang(remote_train),
            "val_remote": len(remote_val),
            "val_remote_by_lang": count_by_lang(remote_val),
            "blind_exam": len(blind_export),
            "blind_exam_by_lang": count_by_lang(blind_export),
            "blind_exam_bubbles": sum(len(r["src_bubbles"]) for r in blind_export),
            "blind_crops": sum(1 for r in blind_export if r.get("crop_raw")),
        },
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)

    # Preview 1 rendered prompt per architecture & language
    for lang in ("ko", "es"):
        sample_row = next((r for r in blind_export if r["src_lang"] == lang and r["mode"] == "batch"), None)
        if sample_row:
            for arch in ("exaone4", "hymt2", "qwen3"):
                p, a = render_chat_pair(arch, sample_row["src_bubbles"], sample_row["prev_lines"], sample_row["en_targets"], src_lang=lang)
                print(f"\n--- Sample {arch} ({lang}) prompt ---\n{p[:420]}\n--- Completion ---\n{a[:220]}", flush=True)


if __name__ == "__main__":
    main()
