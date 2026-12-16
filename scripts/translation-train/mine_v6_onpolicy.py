#!/usr/bin/env python3
"""
Fast M1 Max Metal On-Policy Draft & Failure Miner for Aidoku v6.

Runs our shipped `Gemma4-E4B-Aidoku-v5-IQ4_XS.gguf` via `llama-server -np 4`
across ~1,600 contiguous training scenes from `train_v4_pairs.jsonl` (strictly
excluding `val_series` and `blind_series`) to harvest:
  1. Real on-policy `v5` drafts for Pass-2 Scene Editor SFT training
  2. Real on-policy `v5` failure pairs (`chrF < 72`) for Stage-2 On-Policy DPO
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aidoku_prompts import build_local_prompts, clean_single_response, parse_batch_response
from eval_gguf_metal import chrf_pp

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LLAMA_SERVER_BIN = "/Users/pqi-mbp/aidoku-translation-train/tools/llama-b12887/llama-server"
DEFAULT_GGUF = "/Users/pqi-mbp/aidoku-translation-train/exports/Gemma4-E4B-Aidoku-v5-IQ4_XS.gguf"
DEFAULT_ROOT = Path("/Users/pqi-mbp/aidoku-translation-train/datasets")


def start_server(gguf: str, port: int = 18092, slots: int = 4) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            LLAMA_SERVER_BIN,
            "-m", gguf,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(slots * 2048),
            "-ngl", "99",
            "--jinja",
            "-np", str(slots),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(90):
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("llama-server failed health check")


def call_server(port: int, sys_p: str, usr_p: str, max_tokens: int = 512) -> str:
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(OPENER.open(req, timeout=120).read().decode("utf-8"))
    return (resp["choices"][0]["message"].get("content") or "").strip()


def extract_scenes(pairs_path: Path, val_series: set[str], blind_series: set[str], max_per_lang: int, seed: int) -> list[dict[str, Any]]:
    by_ch: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for l in pairs_path.open("r", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("v3_valid") is not True:
            continue
        slug = r["slug"]
        assert slug not in val_series and slug not in blind_series, f"Leakage detected: {slug}"
        lang = r.get("src_lang") or "ko"
        by_ch[(lang, slug, int(r["chapter"]))].append(r)

    scenes_by_lang: dict[str, list[dict[str, Any]]] = {"ko": [], "es": []}
    rng = random.Random(seed)

    for (lang, slug, ch), rows in sorted(by_ch.items()):
        rows.sort(key=lambda x: int(x.get("pair_idx", 0)))
        title = rows[0].get("title") or slug
        genres = rows[0].get("genres") or []
        is_wt = slug.startswith("wt-")
        # Slice into contiguous 5..8 bubble scenes with up to 6 prior bilingual pairs
        i = 0
        while i < len(rows):
            win = rng.randint(5, 8)
            chunk = rows[i : i + win]
            if len(chunk) >= 4:
                prev_slice = rows[max(0, i - 6) : i]
                nxt_slice = rows[i + len(chunk) : i + len(chunk) + 2]
                srcs = [(x.get("src_text") or x.get("ko") or "").strip() for x in chunk]
                refs = [(x.get("clean_en") or x.get("clean_en_v2") or "").strip() for x in chunk]
                if all(srcs) and all(refs):
                    scenes_by_lang[lang].append(
                        {
                            "scene_id": f"{slug}_ch{ch}_{lang}_{i}",
                            "slug": slug,
                            "title": title,
                            "genres": genres,
                            "chapter": ch,
                            "src_lang": lang,
                            "is_wt": is_wt,
                            "prev_pairs": [
                                [(x.get("src_text") or x.get("ko") or "").strip(), (x.get("clean_en") or x.get("clean_en_v2") or "").strip()]
                                for x in prev_slice
                            ],
                            "src_bubbles": srcs,
                            "en_targets": refs,
                            "next_bubbles": [(x.get("src_text") or x.get("ko") or "").strip() for x in nxt_slice],
                        }
                    )
            i += win

    selected: list[dict[str, Any]] = []
    for lang in ("ko", "es"):
        pool = scenes_by_lang[lang]
        wt = [s for s in pool if s["is_wt"]]
        tt = [s for s in pool if not s["is_wt"]]
        rng.shuffle(wt)
        rng.shuffle(tt)
        # Prioritize official WEBTOON scenes (up to 55%) + diverse toontop scenes
        take_wt = wt[: int(max_per_lang * 0.55)]
        take_tt = tt[: max_per_lang - len(take_wt)]
        chosen = take_wt + take_tt
        rng.shuffle(chosen)
        print(f"[mine] {lang}: selected {len(chosen)} scenes (wt={len(take_wt)}, tt={len(take_tt)}) from {len(pool)} total", flush=True)
        selected.extend(chosen)

    rng.shuffle(selected)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--pairs", type=Path, default=DEFAULT_ROOT / "v4/train_v4_pairs.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_ROOT / "v6/onpolicy_v5_scenes.jsonl")
    ap.add_argument("--max-per-lang", type=int, default=800)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=601)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    val_series = set(json.loads((DEFAULT_ROOT / "v2_final/val_series.json").read_text()))
    blind_series = set(json.loads((DEFAULT_ROOT / "v2_final/blind_exam_series.json").read_text()))

    scenes = extract_scenes(args.pairs, val_series, blind_series, args.max_per_lang, args.seed)
    print(f"[mine] Starting llama-server ({args.slots} slots) for {len(scenes)} scenes...", flush=True)

    proc = start_server(args.gguf, port=18092, slots=args.slots)
    t0 = time.perf_counter()
    results = []
    failed = 0
    try:
        def run_one(sc: dict[str, Any]) -> dict[str, Any] | None:
            lang = sc["src_lang"]
            srcs = sc["src_bubbles"]
            prev_en = [p[1] for p in sc["prev_pairs"][-5:]]
            # Translate in 4-bubble chunks just like Aidoku runtime!
            drafts: list[str] = []
            rolling = list(prev_en)
            for idx in range(0, len(srcs), 4):
                chunk = srcs[idx : idx + 4]
                sys_p, usr_p = build_local_prompts(chunk, rolling[-5:], "gemma4_local", src_lang=lang)
                raw = call_server(18092, sys_p, usr_p, max_tokens=512)
                if len(chunk) == 1:
                    parsed = [clean_single_response(raw)]
                else:
                    parsed = parse_batch_response(raw, len(chunk))
                    if parsed is None:
                        return None
                drafts.extend(parsed)
                rolling.extend(parsed)
            if len(drafts) != len(srcs):
                return None
            sc_chrf = round(chrf_pp(drafts, sc["en_targets"]), 2)
            bub_chrfs = [round(chrf_pp([d], [r]), 2) for d, r in zip(drafts, sc["en_targets"])]
            out = dict(sc)
            out["v5_drafts"] = drafts
            out["scene_chrf"] = sc_chrf
            out["bubble_chrfs"] = bub_chrfs
            return out

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.slots) as ex:
            for res in ex.map(run_one, scenes):
                done += 1
                if res is None:
                    failed += 1
                else:
                    results.append(res)
                if done % 100 == 0 or done == len(scenes):
                    el = time.perf_counter() - t0
                    rate = done / max(el, 0.1)
                    eta = (len(scenes) - done) / max(rate, 0.01)
                    avg_c = sum(r["scene_chrf"] for r in results) / max(len(results), 1)
                    low_c = sum(1 for r in results if r["scene_chrf"] < 68.0)
                    print(
                        f"[mine] {done}/{len(scenes)} ({rate:.1f} sc/s, ETA {eta:.0f}s) | "
                        f"ok={len(results)} fail={failed} avg_chrF={avg_c:.2f} hard_scenes(<68)={low_c}",
                        flush=True,
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    with args.out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[mine] Saved {len(results)} on-policy scenes to {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
