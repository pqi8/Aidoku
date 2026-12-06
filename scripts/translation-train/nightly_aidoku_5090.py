#!/usr/bin/env python3
"""
Aidoku Night School — Unattended Iterative Raw->English Harvester, 5090 Fine-Tuner & Blind Evaluator.

Modeled directly on `home-dashboard/scripts/nightly_5090_runner.py`:
1. Discovers/expands paired Korean raw <-> English translated chapters on Mac (incremental, resumable).
2. Ships raw pairs to RTX 5090 (`PQi@192.168.50.108`) for Qwen3-14B alignment audit & truecasing.
3. Rebuilds `train_local.jsonl`, `train_remote.jsonl`, `val_*.jsonl` while keeping `blind_exam_series.json`
   100% frozen & isolated (never leaks new chapters from blind-exam series into train/val).
4. Trains candidate architectures (`exaone4`, `hymt2`, `qwen3`) with best-val-loss checkpointing.
5. Evaluates all 6 models (Base vs FT) on the frozen blind exam + blind LLM judge, emits `report.html`,
   and optionally converts promoted models to `b12887` GGUFs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = Path("/Users/pqi-mbp/aidoku-translation-train")
DEFAULT_SSH_HOST = "PQi@192.168.50.108"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "voice_rewriter_5090_ed25519"
WIN_ROOT = r"C:\Users\PQi\aidoku-translation-train"
WIN_PY = r"C:\Users\PQi\morrill-vlm-train\.venv\Scripts\python.exe"
WIN_GPU_LOCK = r"C:\Users\PQi\gpu-lock\gpu_lock.py"


def wrap_gpu_lock(job: str, cmd: str, timeout_min: int = 360) -> str:
    return rf'{WIN_PY} {WIN_GPU_LOCK} run --owner aidoku --job "{job}" --timeout-min {timeout_min} -- {cmd}'


def run_local(cmd: list[str]) -> None:
    print(f"[run] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_ssh(host: str, key: Path, cmd: str) -> None:
    print(f"[ssh] {cmd}", flush=True)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-i", str(key), host, cmd],
        check=True,
    )


def scp_to(host: str, key: Path, local_path: Path, remote_path: str) -> None:
    subprocess.run(
        ["scp", "-q", "-i", str(key), str(local_path), f"{host}:{remote_path}"],
        check=True,
    )


def scp_from(host: str, key: Path, remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["scp", "-q", "-i", str(key), f"{host}:{remote_path}", str(local_path)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Iterative Aidoku raw-vs-translated 5090 training runner.")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    ap.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    ap.add_argument("--run-tag", default=dt.datetime.now().strftime("v%Y%m%d"))
    ap.add_argument("--max-series", type=int, default=45)
    ap.add_argument("--max-chapters-per-series", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-harvest", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--force-retrain", action="store_true")
    args = ap.parse_args()

    mac_py = str(args.work_dir / ".venv" / "bin" / "python")
    if not Path(mac_py).exists():
        mac_py = sys.executable

    # 1. Incremental bilingual harvest (KO + ES, 50+ chapter priority) on Mac
    if not args.skip_harvest:
        run_local(
            [
                mac_py,
                str(SCRIPT_DIR / "harvest_pairs.py"),
                "--probe-es-and-50plus",
                "--workers",
                str(args.workers),
            ]
        )

    # 2. Sync scripts & harvested chapters to 5090, run resumable audit under shared GPU lock
    run_ssh(
        args.ssh_host,
        args.ssh_key,
        rf"if not exist {WIN_ROOT}\scripts mkdir {WIN_ROOT}\scripts && if not exist {WIN_ROOT}\data mkdir {WIN_ROOT}\data && if not exist {WIN_ROOT}\out mkdir {WIN_ROOT}\out",
    )
    for name in ("aidoku_prompts.py", "audit_pairs_5090.py", "train_translator_5090.py", "eval_translator_5090.py"):
        scp_to(args.ssh_host, args.ssh_key, SCRIPT_DIR / name, f"{WIN_ROOT}/scripts/{name}".replace("\\", "/"))

    harvested = args.work_dir / "datasets" / "harvested_chapters_bilingual.jsonl"
    if not harvested.exists():
        harvested = args.work_dir / "datasets" / "harvested_chapters.jsonl"
    scp_to(args.ssh_host, args.ssh_key, harvested, f"{WIN_ROOT}/data/{harvested.name}".replace("\\", "/"))

    run_ssh(
        args.ssh_host,
        args.ssh_key,
        wrap_gpu_lock(
            f"audit-{args.run_tag}",
            rf"{WIN_PY} {WIN_ROOT}\scripts\audit_pairs_5090.py --in-jsonl {WIN_ROOT}\data\{harvested.name} --out-jsonl {WIN_ROOT}\data\audited_pairs.jsonl --summary-json {WIN_ROOT}\data\audit_summary_bilingual.json --model Qwen/Qwen3-14B --4bit --chunk-size 10 --batch-size 8",
        ),
    )

    audited_local = args.work_dir / "datasets" / "audited_pairs.jsonl"
    summary_local = args.work_dir / "datasets" / "audit_summary_bilingual.json"
    scp_from(args.ssh_host, args.ssh_key, f"{WIN_ROOT}/data/audited_pairs.jsonl".replace("\\", "/"), audited_local)
    scp_from(args.ssh_host, args.ssh_key, f"{WIN_ROOT}/data/audit_summary_bilingual.json".replace("\\", "/"), summary_local)

    # 3. Rebuild datasets on Mac (frozen blind_exam_series.json preserved!)
    run_local(
        [
            mac_py,
            str(SCRIPT_DIR / "build_dataset.py"),
            "--audited-jsonl",
            str(audited_local),
            "--out-dir",
            str(args.work_dir / "datasets"),
        ]
    )

    for fname in ("train_local.jsonl", "val_local.jsonl", "train_remote.jsonl", "val_remote.jsonl", "blind_exam.jsonl"):
        scp_to(args.ssh_host, args.ssh_key, args.work_dir / "datasets" / fname, f"{WIN_ROOT}/data/{fname}".replace("\\", "/"))

    # Sync blind_exam_crops tarball
    crops_tar = args.work_dir / "datasets" / "blind_exam_crops.tar"
    run_local(["tar", "-cf", str(crops_tar), "-C", str(args.work_dir / "datasets"), "blind_exam_crops"])
    scp_to(args.ssh_host, args.ssh_key, crops_tar, f"{WIN_ROOT}/data/blind_exam_crops.tar".replace("\\", "/"))
    run_ssh(args.ssh_host, args.ssh_key, rf"tar -xf {WIN_ROOT}\data\blind_exam_crops.tar -C {WIN_ROOT}\data")

    # 4. Train candidates on RTX 5090 under shared GPU lock
    ex_dir = rf"{WIN_ROOT}\out\exaone4-1.2b-ko-es-en-{args.run_tag}"
    hy_dir = rf"{WIN_ROOT}\out\hymt2-1.8b-ko-es-en-{args.run_tag}"
    qw_dir = rf"{WIN_ROOT}\out\qwen3-8b-ko-es-en-{args.run_tag}"
    force_flag = " --force" if args.force_retrain else ""

    if not args.skip_train:
        run_ssh(
            args.ssh_host,
            args.ssh_key,
            wrap_gpu_lock(
                f"train-exaone4-{args.run_tag}",
                rf"{WIN_PY} {WIN_ROOT}\scripts\train_translator_5090.py --arch exaone4 --train {WIN_ROOT}\data\train_local.jsonl --valid {WIN_ROOT}\data\val_local.jsonl --out-dir {ex_dir} --epochs 2.5 --batch-size 4 --grad-accum 4 --lr 1.5e-4{force_flag}",
            ),
        )
        run_ssh(
            args.ssh_host,
            args.ssh_key,
            wrap_gpu_lock(
                f"train-hymt2-{args.run_tag}",
                rf"{WIN_PY} {WIN_ROOT}\scripts\train_translator_5090.py --arch hymt2 --train {WIN_ROOT}\data\train_local.jsonl --valid {WIN_ROOT}\data\val_local.jsonl --out-dir {hy_dir} --epochs 2.5 --batch-size 4 --grad-accum 4 --lr 1.5e-4{force_flag}",
            ),
        )
        run_ssh(
            args.ssh_host,
            args.ssh_key,
            wrap_gpu_lock(
                f"train-qwen3-{args.run_tag}",
                rf"{WIN_PY} {WIN_ROOT}\scripts\train_translator_5090.py --arch qwen3 --train {WIN_ROOT}\data\train_remote.jsonl --valid {WIN_ROOT}\data\val_remote.jsonl --out-dir {qw_dir} --epochs 2.0 --batch-size 2 --grad-accum 8 --lr 8e-5 --grad-ckpt{force_flag}",
            ),
        )

    # 5. Evaluate all 6 models vs frozen blind exam & blind LLM judge under shared GPU lock
    eval_out = rf"{WIN_ROOT}\out\eval-{args.run_tag}"
    run_ssh(
        args.ssh_host,
        args.ssh_key,
        wrap_gpu_lock(
            f"eval-{args.run_tag}",
            rf"{WIN_PY} {WIN_ROOT}\scripts\eval_translator_5090.py --blind-jsonl {WIN_ROOT}\data\blind_exam.jsonl --crops-dir {WIN_ROOT}\data\blind_exam_crops --out-dir {eval_out} --judge-model Qwen/Qwen3-14B --judge-4bit --judge-max 200 --batch-size 8 --exaone-ft {ex_dir}\merged_bf16 --hymt2-ft {hy_dir}\merged_bf16 --qwen3-ft {qw_dir}\merged_bf16",
        ),
    )

    rep_dir = args.work_dir / "reports" / args.run_tag
    rep_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("scoreboard.json", "report.html", "hard_cases.jsonl"):
        scp_from(args.ssh_host, args.ssh_key, f"{eval_out}/{fname}".replace("\\", "/"), rep_dir / fname)

    sb = json.loads((rep_dir / "scoreboard.json").read_text(encoding="utf-8"))
    print(f"[nightly] Completed run {args.run_tag}. Promotions: {sb.get('promotions')} | Report: {rep_dir / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
