#!/usr/bin/env python3
"""
Merge saved step-660 v6_sft/lora_best (val_loss=0.6617), finish the remaining
0.5 epoch with bs=1 x grad_accum=32 (zero Windows WDDM VRAM spill), and run
Stage-2 True On-Policy DPO on RTX 5090 (.108).
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = Path(r"C:\Users\PQi\aidoku-translation-train\v6")
SNAP = Path(r"C:\Users\PQi\.cache\huggingface\hub\models--google--gemma-4-E4B-it\snapshots\4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")
HALF_MERGED = BASE / "runs" / "v6_sft_half" / "merged_bf16"
SFT_FINAL = BASE / "runs" / "v6_sft_final"
DPO_OUT = BASE / "runs" / "v6_dpo"


def merge_step660_lora() -> None:
    if (HALF_MERGED / "config.json").exists():
        print(f"[resume] {HALF_MERGED} already exists, skipping merge.", flush=True)
        return
    t0 = time.perf_counter()
    lora_dir = BASE / "runs" / "v6_sft" / "lora_best"
    print(f"[resume] Merging {lora_dir} onto {SNAP}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(SNAP))
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(SNAP),
        dtype=torch.bfloat16,
        device_map="cpu",
        use_kernels=False,
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged = peft_model.merge_and_unload()
    HALF_MERGED.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(HALF_MERGED), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(HALF_MERGED))
    for extra in ("chat_template.jinja", "processor_config.json"):
        src = SNAP / extra
        if src.exists():
            shutil.copy2(src, HALF_MERGED / extra)
    del merged, peft_model, base_model
    gc.collect()
    print(f"[resume] Merged step-660 checkpoint -> {HALF_MERGED} in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resume Aidoku v6 Stage-1B SFT and Stage-2 DPO on RTX 5090.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--save-every-sft", type=int, default=50)
    ap.add_argument("--save-every-dpo", type=int, default=25)
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-dpo", action="store_true")
    args = ap.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    merge_step660_lora()

    py = sys.executable
    # Stage-1B: finish remaining 0.5 epoch cleanly with atomic resume checkpoints
    if not args.skip_sft:
        sft_cmd = [
            py, str(BASE / "scripts" / "train_translator_5090.py"),
            "--arch", "gemma4_local",
            "--model", str(HALF_MERGED),
            "--train", str(BASE / "datasets" / "train_v6.jsonl"),
            "--valid", str(BASE / "datasets" / "val_v6.jsonl"),
            "--out-dir", str(SFT_FINAL),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--rank", "32",
            "--alpha", "64",
            "--lr", "4.5e-5",
            "--epochs", "0.5",
            "--max-seq-len", "1536",
            "--eval-every-frac", "0.25",
            "--save-every-steps", str(args.save_every_sft),
            "--max-val-rows", "300",
            "--seed", "142",
            "--resume",
        ]
        print(
            f"[resume] Running Stage-1B SFT finish (bs={args.batch_size} x {args.grad_accum}, 0.5 epoch)...",
            flush=True,
        )
        subprocess.run(sft_cmd, check=True)
    else:
        print("[resume] Skipping Stage-1B SFT (--skip-sft).", flush=True)

    # Stage-2: True On-Policy DPO (1,559 real v5-e4b failure pairs across rich, standard, and editor tasks)
    dpo_done = (DPO_OUT / "merged_bf16" / "config.json").exists() and (DPO_OUT / "dpo_metrics.json").exists()
    if args.skip_dpo or dpo_done:
        reason = "--skip-dpo" if args.skip_dpo else f"{DPO_OUT} already complete"
        print(f"[resume] Skipping Stage-2 DPO ({reason}).", flush=True)
    else:
        dpo_cmd = [
            py, str(BASE / "scripts" / "train_dpo_5090.py"),
            "--arch", "gemma4_local",
            "--model", str(SFT_FINAL / "merged_bf16"),
            "--train", str(BASE / "datasets" / "dpo_train_v6.jsonl"),
            "--valid", str(BASE / "datasets" / "dpo_val_v6.jsonl"),
            "--out-dir", str(DPO_OUT),
            "--rank", "32",
            "--alpha", "64",
            "--epochs", "1.25",
            "--grad-accum", "16",
            "--lr", "8e-6",
            "--beta", "0.1",
            "--nll-weight", "0.15",
            "--max-seq-len", "1536",
            "--save-every-steps", str(args.save_every_dpo),
            "--resume",
        ]
        print("[resume] Running Stage-2 True On-Policy DPO (1,559 pairs)...", flush=True)
        subprocess.run(dpo_cmd, check=True)
    print("[resume] ALL V6 TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
