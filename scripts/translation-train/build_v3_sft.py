#!/usr/bin/env python3
"""
Build leak-free SFT train/val JSONL splits from cleaned v3 pairs.

Reads `cleaned pairs` (output of `clean_v3_dataset.py` with `v3_valid`), enforces
strict series isolation against `val_series.json` and `blind_exam_series.json`,
packs contiguous chapter runs (batch 2..5 or single) with rolling prior-line
context, and writes `train_local_v3.jsonl` / `val_local_v3.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_dataset import build_chapter_runs, make_rows_for_runs, strip_for_export, write_jsonl
from clean_v3_dataset import CJK_OR_HANGUL_RE, is_all_caps_latin, is_valid_clean_target

DEFAULT_WORK_DIR = Path("/Users/pqi-mbp/aidoku-translation-train")


def load_valid_pairs(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = Counter()
    valid_rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            stats["total"] += 1
            if r.get("v3_valid") is not True:
                stats["drop_not_v3_valid"] += 1
                continue
            en = (r.get("clean_en") or "").strip()
            if not is_valid_clean_target(en):
                stats["drop_invalid_en"] += 1
                continue
            if is_all_caps_latin(en):
                stats["drop_allcaps_en"] += 1
                continue
            nr = dict(r)
            nr["keep"] = True
            nr["clean_en"] = en
            valid_rows.append(nr)
            stats["kept"] += 1
    return valid_rows, dict(stats)


def pack_pairs_to_rows(
    pairs: list[dict[str, Any]],
    seed: int,
    chunk_min: int,
    chunk_max: int,
    single_prob: float,
    shuffle: bool,
) -> list[dict[str, Any]]:
    by_chapter: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in pairs:
        lang = r.get("src_lang") or "ko"
        by_chapter[(r["slug"], int(r["chapter"]), lang)].append(r)

    runs: list[list[dict[str, Any]]] = []
    for key in sorted(by_chapter.keys()):
        runs.extend(build_chapter_runs(by_chapter[key]))

    rng = random.Random(seed)
    packed = make_rows_for_runs(
        runs,
        rng,
        chunk_min=chunk_min,
        chunk_max=chunk_max,
        single_prob=single_prob,
        max_context_lines=5,
        include_both_modes_for_train=False,
    )
    if shuffle:
        rng.shuffle(packed)
    return [strip_for_export(r) for r in packed]


def verify_hygiene(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    id_counts = Counter(r["id"] for r in rows)
    dup_ids = sum(1 for c in id_counts.values() if c > 1)
    allcaps_tgts = sum(1 for r in rows for t in r["en_targets"] if is_all_caps_latin(t))
    md_stars = sum(1 for r in rows for t in r["en_targets"] if "*" in t)
    cjk_leaks = sum(1 for r in rows for t in r["en_targets"] if CJK_OR_HANGUL_RE.search(t))
    by_lang = Counter(r["src_lang"] for r in rows)
    by_mode = Counter(r["mode"] for r in rows)
    total_bubbles = sum(len(r["src_bubbles"]) for r in rows)

    assert dup_ids == 0, f"{name}: found {dup_ids} duplicate IDs"
    assert allcaps_tgts == 0, f"{name}: found {allcaps_tgts} all-caps targets"
    assert md_stars == 0, f"{name}: found {md_stars} markdown '*' chars in targets"
    assert cjk_leaks == 0, f"{name}: found {cjk_leaks} CJK/Hangul leaks in targets"

    return {
        "rows": len(rows),
        "bubbles": total_bubbles,
        "by_lang": dict(by_lang),
        "by_mode": dict(by_mode),
        "dup_ids": dup_ids,
        "allcaps_targets": allcaps_tgts,
        "md_stars": md_stars,
        "cjk_leaks": cjk_leaks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean v3 SFT JSONL splits from cleaned v3 pairs.")
    ap.add_argument("--train-pairs", type=Path, default=None, help="Optional cleaned train pairs JSONL.")
    ap.add_argument("--train-out-name", default="train_local_v3.jsonl")
    ap.add_argument(
        "--val-pairs",
        type=Path,
        default=DEFAULT_WORK_DIR / "datasets/v3/val_v3_pairs.jsonl",
    )
    ap.add_argument(
        "--val-series-json",
        type=Path,
        default=DEFAULT_WORK_DIR / "datasets/v2_final/val_series.json",
    )
    ap.add_argument(
        "--blind-series-json",
        type=Path,
        default=DEFAULT_WORK_DIR / "datasets/v2_final/blind_exam_series.json",
    )
    ap.add_argument("--exclude-series-json", type=Path, default=None)
    ap.add_argument("--val-out-name", default="val_local_v3.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_DIR / "datasets/v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single-prob", type=float, default=0.25)
    ap.add_argument("--chunk-min", type=int, default=2)
    ap.add_argument("--chunk-max", type=int, default=5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    val_series = set(json.loads(args.val_series_json.read_text(encoding="utf-8")))
    blind_series = set(json.loads(args.blind_series_json.read_text(encoding="utf-8")))
    extra_excl = set(json.loads(args.exclude_series_json.read_text(encoding="utf-8"))) if (args.exclude_series_json and args.exclude_series_json.exists()) else set()
    assert val_series.isdisjoint(blind_series), "val_series and blind_series overlap!"

    report: dict[str, Any] = {}

    if args.val_pairs and args.val_pairs.exists():
        val_pairs, val_filter_stats = load_valid_pairs(args.val_pairs)
        val_slugs = {r["slug"] for r in val_pairs}
        assert val_slugs.issubset(val_series), f"Unexpected non-val slugs in val_pairs: {val_slugs - val_series}"
        assert val_slugs.isdisjoint(blind_series), "Leakage between val_pairs and blind_series!"
        val_rows = pack_pairs_to_rows(
            val_pairs,
            seed=args.seed + 1,
            chunk_min=args.chunk_min,
            chunk_max=args.chunk_max,
            single_prob=args.single_prob,
            shuffle=False,
        )
        val_out = args.out_dir / args.val_out_name
        write_jsonl(val_out, val_rows)
        report["val_filter"] = val_filter_stats
        report[args.val_out_name] = verify_hygiene(val_rows, args.val_out_name)
        report["val_out"] = str(val_out)

    if args.train_pairs:
        train_pairs, tr_filter_stats = load_valid_pairs(args.train_pairs)
        train_slugs = {r["slug"] for r in train_pairs}
        assert train_slugs.isdisjoint(val_series), f"Leakage with val_series: {train_slugs & val_series}"
        assert train_slugs.isdisjoint(blind_series), f"Leakage with blind_series: {train_slugs & blind_series}"
        assert train_slugs.isdisjoint(extra_excl), f"Leakage with exclude_series: {train_slugs & extra_excl}"
        train_rows = pack_pairs_to_rows(
            train_pairs,
            seed=args.seed,
            chunk_min=args.chunk_min,
            chunk_max=args.chunk_max,
            single_prob=args.single_prob,
            shuffle=True,
        )
        train_out = args.out_dir / args.train_out_name
        write_jsonl(train_out, train_rows)
        report["train_filter"] = tr_filter_stats
        report[args.train_out_name] = verify_hygiene(train_rows, args.train_out_name)
        report["train_out"] = str(train_out)

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
