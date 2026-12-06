#!/usr/bin/env python3
"""
Benchmark Mac Ollama baselines (e.g. glm-4.7-flash:latest, qwen3.5:9b) against the exact
frozen Aidoku blind exam (`blind_exam.jsonl`) using identical prompts, parsers, leak checks,
and corpus metrics (`chrF++`, `BLEU-4`, batch-parse %, latency) as `eval_translator_5090.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from aidoku_prompts import build_remote_prompts, clean_single_response, parse_batch_response
from eval_translator_5090 import compute_no_leak, read_jsonl, score_candidate

DEFAULT_OLLAMA_URL = "http://192.168.50.77:11434"
DEFAULT_BLIND_JSONL = Path("/Users/pqi-mbp/aidoku-translation-train/datasets/blind_exam.jsonl")
DEFAULT_OUT_JSON = Path("/Users/pqi-mbp/aidoku-translation-train/reports/v1/ollama_baselines.json")


def balanced_subset(rows: list[dict[str, Any]], cap: int = 100) -> list[dict[str, Any]]:
    if len(rows) <= cap:
        return list(rows)
    ko_rows = [r for r in rows if r.get("src_lang", "ko") == "ko"]
    es_rows = [r for r in rows if r.get("src_lang", "ko") == "es"]
    out: list[dict[str, Any]] = []
    if ko_rows and es_rows:
        half = cap // 2
        for sub, k in ((ko_rows, half), (es_rows, cap - min(half, len(ko_rows)))):
            idxs = sorted({int(round(i * (len(sub) - 1) / max(1, k - 1))) for i in range(k)})
            out.extend(sub[i] for i in idxs)
        return out
    idxs = sorted({int(round(i * (len(rows) - 1) / max(1, cap - 1))) for i in range(cap)})
    return [rows[i] for i in idxs]


def ollama_chat(
    base_url: str,
    model: str,
    sys_prompt: str,
    usr_prompt: str,
    use_think_flag: bool = True,
    timeout_s: float = 60.0,
) -> tuple[str, int, bool]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 512},
    }
    if use_think_flag:
        payload["think"] = False

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000.0)
        msg = data.get("message", {}).get("content", "")
        return str(msg).strip(), ms, use_think_flag
    except urllib.error.HTTPError as exc:
        if use_think_flag and exc.code == 400:
            return ollama_chat(base_url, model, sys_prompt, usr_prompt, use_think_flag=False, timeout_s=timeout_s)
        raise


def get_ollama_model_sizes(base_url: str) -> dict[str, int]:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {m["name"]: int(m.get("size", 0)) for m in data.get("models", [])}
    except Exception:
        return {}


def benchmark_model(
    base_url: str,
    model_name: str,
    blind_rows: list[dict[str, Any]],
    preds_dir: Path,
    warmup_cap_sec: float = 6.0,
) -> dict[str, Any]:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
    out_jsonl = preds_dir / f"ollama_{safe}.jsonl"

    # Warmup / speed probe on first batch row
    probe_row = next((r for r in blind_rows if r["mode"] == "batch"), blind_rows[0])
    p_lang = probe_row.get("src_lang", "ko")
    p_bubbles = probe_row.get("src_bubbles") or probe_row["ko_bubbles"]
    sys_w, usr_w = build_remote_prompts(p_bubbles, probe_row.get("prev_lines") or [], src_lang=p_lang)
    try:
        _, warm_ms, think_ok = ollama_chat(base_url, model_name, sys_w, usr_w, use_think_flag=True, timeout_s=60.0)
    except Exception as exc:
        print(f"[ollama] Skipping {model_name}: warmup failed ({exc})", flush=True)
        return {"model": model_name, "status": "error", "error": str(exc)}

    eval_rows = balanced_subset(blind_rows, 100) if (warm_ms / 1000.0) > warmup_cap_sec else list(blind_rows)
    print(
        f"[ollama] Benchmarking {model_name}: warmup={warm_ms}ms (think_flag={think_ok}) -> evaluating {len(eval_rows)}/{len(blind_rows)} rows",
        flush=True,
    )

    preds: list[dict[str, Any]] = []
    errors = 0
    for idx, row in enumerate(eval_rows, 1):
        src_lang = row.get("src_lang", "ko")
        src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
        sys_p, usr_p = build_remote_prompts(src_bubbles, row.get("prev_lines") or [], src_lang=src_lang)
        try:
            raw_out, ms, _ = ollama_chat(base_url, model_name, sys_p, usr_p, use_think_flag=think_ok, timeout_s=60.0)
        except Exception as exc:
            errors += 1
            raw_out, ms = f"[ERROR: {exc}]", 60000
            if errors >= 6:
                print(f"[ollama] Aborting {model_name} after {errors} errors", flush=True)
                return {"model": model_name, "status": "error", "error": f"too_many_errors:{exc}"}

        expected_n = len(src_bubbles)
        if row["mode"] == "batch":
            parsed = parse_batch_response(raw_out, expected_n)
            parse_ok = parsed is not None
            out_preds = parsed if parsed is not None else [""] * expected_n
        else:
            single = clean_single_response(raw_out)
            parse_ok = bool(single)
            out_preds = [single]

        no_leak = [compute_no_leak(src_txt, p, src_lang) for src_txt, p in zip(src_bubbles, out_preds)]
        preds.append(
            {
                "id": row["id"],
                "src_lang": src_lang,
                "label": model_name,
                "arch": "ollama",
                "mode": row["mode"],
                "expected_count": expected_n,
                "parse_ok": parse_ok,
                "preds": out_preds,
                "no_leak_flags": no_leak,
                "raw_output": raw_out[:800],
                "latency_ms": ms,
            }
        )
        if idx % 25 == 0 or idx == len(eval_rows):
            print(f"  [{model_name}] {idx}/{len(eval_rows)} done (last={ms}ms)", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in preds:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    metrics = score_candidate(eval_rows, preds)
    print(f"[ollama-score] {model_name} (n={len(eval_rows)}): {json.dumps(metrics)}", flush=True)
    return {
        "model": model_name,
        "status": "ok",
        "subset_n": len(eval_rows),
        "full_n": len(blind_rows),
        "think_flag": think_ok,
        "warmup_ms": warm_ms,
        "metrics": metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Mac Ollama models against frozen Aidoku blind exam.")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--blind-jsonl", type=Path, default=DEFAULT_BLIND_JSONL)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--models", nargs="+", default=["glm-4.7-flash:latest", "qwen3.5:9b"])
    ap.add_argument("--warmup-cap-sec", type=float, default=6.0)
    args = ap.parse_args()

    blind_rows = read_jsonl(args.blind_jsonl)
    assert blind_rows, f"Empty blind exam: {args.blind_jsonl}"
    sizes = get_ollama_model_sizes(args.ollama_url)
    preds_dir = args.out_json.parent / "ollama_preds"

    results = []
    for m in args.models:
        res = benchmark_model(
            args.ollama_url,
            m,
            blind_rows,
            preds_dir,
            warmup_cap_sec=args.warmup_cap_sec,
        )
        if m in sizes:
            res["size_gb"] = round(sizes[m] / (1024**3), 2)
        results.append(res)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ollama_url": args.ollama_url,
        "models": results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ollama] Saved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
