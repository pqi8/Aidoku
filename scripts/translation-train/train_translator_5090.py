#!/usr/bin/env python3
"""
RTX 5090 BF16 LoRA Fine-Tuning Trainer for Aidoku Manhwa Translation Models.

Modeled on `home-dashboard/scripts/train_qwen35_vlm_5090.py` and
`pqi-voice-model/src/train_5090_peft.py`:
- Supports `--arch exaone4 | hymt2 | qwen3 | qwen3_local`
- Uses exact Aidoku prompt & chat template rendering via `aidoku_prompts.py`
- Strict assistant-only loss masking (`labels = -100` on prompt tokens)
- Best-val-loss checkpoint selection (prevents overfitting on small/medium splits)
- Merges best LoRA adapter into `merged_bf16/` ready for GGUF export & eval
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from aidoku_prompts import HY_EOS, render_chat_pair

DEFAULT_MODELS = {
    "exaone4": "LGAI-EXAONE/EXAONE-4.0-1.2B",
    "hymt2": "tencent/Hy-MT2-1.8B",
    "qwen3": "Qwen/Qwen3-8B",
    "qwen3_local": "Qwen/Qwen3-4B",
    "qwen3_2507_local": "Qwen/Qwen3-4B-Instruct-2507",
    "qwen35_local": "Qwen/Qwen3.5-4B",
    "gemma4_local": "google/gemma-4-E2B-it",
    "gemma3_local": "unsloth/gemma-3-4b-it",
    "translategemma_native": "google/translategemma-4b-it",
}

DEFAULT_LRS = {
    "exaone4": 1.5e-4,
    "hymt2": 1.5e-4,
    "qwen3": 8.0e-5,
    "qwen3_local": 1.0e-4,
    "qwen3_2507_local": 1.0e-4,
    "qwen35_local": 1.0e-4,
    "gemma4_local": 1.0e-4,
    "gemma3_local": 1.0e-4,
    "translategemma_native": 5.0e-5,
}

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Text-only projections on Qwen3.5 (24 GatedDeltaNet + 8 full-attn + 32 MLP), keeping ViT frozen.
QWEN35_TEXT_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj)"
    r")$"
)

# Text-only projections on multimodal Gemma 3 / Gemma 4, keeping vision & audio towers frozen.
GEMMA_TEXT_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj)"
    r")$"
)

NEEDS_BOS_ARCHS = {"gemma4_local", "gemma3_local", "translategemma_native"}
MULTIMODAL_TEXT_ARCHS = {"qwen35_local", "gemma4_local", "gemma3_local", "translategemma_native"}


def get_peak_rss_gb() -> float | None:
    """Return peak RSS in GiB on the Windows trainer or Linux."""
    if sys.platform == "win32":
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / (1024**3), 2)
        except (ImportError, AttributeError, OSError):
            return None
    status_path = Path("/proc/self/status")
    if status_path.exists():
        m = re.search(r"^VmHWM:\s+(\d+)\s+kB$", status_path.read_text(encoding="utf-8", errors="ignore"), re.M)
        if m:
            return round(int(m.group(1)) / (1024 * 1024), 2)
    return None


def checkpoint_signature(args: argparse.Namespace) -> dict:
    # The schedule is reconstructed from the seed, ordered data and batching options.
    # Refuse to skip a prefix of a different schedule after a restart.
    signature = {k: str(v) for k, v in vars(args).items() if k not in {
        "resume", "force", "save_every_steps", "out_dir", "skip_merge", "train", "valid"
    }}
    for key in ("train", "valid"):
        signature[key] = hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
    return signature


def save_training_state(path, signature, model, optimizer, scheduler, step, history, best_step, best_weights):
    """Checkpoint only at an optimizer boundary. Interrupted writes leave the previous file intact."""
    tmp = path.with_suffix(".tmp")
    torch.save({
        "signature": signature,
        "step": step,
        "adapter": get_peft_model_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "history": history,
        "best_step": best_step,
        "best_weights": best_weights,
    }, tmp)
    tmp.replace(path)
    print(f"[checkpoint] Saved optimizer step {step} to {path}", flush=True)


def restore_training_state(path, signature, model, optimizer, scheduler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise ValueError(f"Training data or configuration changed since {path}")
    set_peft_model_state_dict(model, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(f"[checkpoint] Restored step {state['step']} from {path}", flush=True)
    return state["step"], state["history"], state["best_step"], state["best_weights"]


def completion_loss(model, inp, mask, labels, *, reduction="mean"):
    """Project only the supervised suffix for Gemma 4's 262k-token vocabulary.

    The token preceding the first target predicts that target. Keep it and
    discard the last logit, which has no next token. Internal padding stays masked.
    """
    if model.config.model_type != "gemma4":
        return model(input_ids=inp, attention_mask=mask, labels=labels).loss
    start = int((labels[:, 1:] != -100).any(dim=0).int().argmax().item())
    logits = model(input_ids=inp, attention_mask=mask, logits_to_keep=inp.shape[1] - start).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].float().flatten(0, 1), labels[:, start + 1:].reshape(-1), reduction=reduction
    )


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
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _spaced_take(items: list[Any], count: int) -> list[Any]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    picks = []
    used = set()
    for i in range(count):
        pos = int(round(i * (len(items) - 1) / (count - 1)))
        if pos not in used:
            used.add(pos)
            picks.append(items[pos])
    return picks


def load_tokenized_examples(
    path: Path,
    tok: Any,
    arch: str,
    max_seq_len: int,
    max_rows: int = 0,
) -> tuple[list[tuple[list[int], list[int]]], int, dict[str, int]]:
    rows = read_jsonl(path)
    if max_rows > 0 and len(rows) > max_rows:
        # Preserve balanced KO/ES sampling across all series when capping validation rows
        ko_rows = [r for r in rows if r.get("src_lang", "ko") == "ko"]
        es_rows = [r for r in rows if r.get("src_lang", "ko") == "es"]
        if ko_rows and es_rows:
            half = max_rows // 2
            take_ko = _spaced_take(ko_rows, min(half, len(ko_rows)))
            take_es = _spaced_take(es_rows, min(max_rows - len(take_ko), len(es_rows)))
            rows = take_ko + take_es
        else:
            rows = _spaced_take(rows, max_rows)
    items: list[tuple[list[int], list[int]]] = []
    skipped = 0
    by_lang = {"ko": 0, "es": 0}
    for row in rows:
        src_lang = row.get("src_lang", "ko")
        src_bubbles = row.get("src_bubbles") or row["ko_bubbles"]
        raw_prev_pairs = row.get("prev_pairs") or []
        prev_pairs = [(p[0], p[1]) for p in raw_prev_pairs if isinstance(p, (list, tuple)) and len(p) == 2]
        prompt, completion = render_chat_pair(
            arch=arch,
            src_bubbles=src_bubbles,
            prev_lines=row.get("prev_lines") or [],
            en_targets=row["en_targets"],
            src_lang=src_lang,
            task=row.get("task", "standard"),
            title=row.get("title", ""),
            genres=row.get("genres") or [],
            glossary=row.get("glossary") or [],
            prev_pairs=prev_pairs,
            next_bubbles=row.get("next_bubbles") or [],
            draft_en=row.get("draft_en"),
        )
        p_ids = tok.encode(prompt, add_special_tokens=False)
        if arch in NEEDS_BOS_ARCHS and tok.bos_token_id is not None:
            if not p_ids or p_ids[0] != tok.bos_token_id:
                p_ids = [tok.bos_token_id] + p_ids
        a_ids = tok.encode(completion, add_special_tokens=False)
        full_ids = p_ids + a_ids
        if not a_ids or len(full_ids) > max_seq_len:
            skipped += 1
            continue
        labels = [-100] * len(p_ids) + a_ids
        items.append((full_ids, labels))
        by_lang[src_lang] = by_lang.get(src_lang, 0) + 1
    return items, skipped, by_lang


def verify_eos_tokenization(tok: Any, arch: str) -> None:
    expected_eos = {
        "exaone4": "[|endofturn|]",
        "hymt2": HY_EOS,
        "qwen3": "<|im_end|>",
        "qwen3_local": "<|im_end|>",
        "qwen3_2507_local": "<|im_end|>",
        "qwen35_local": "<|im_end|>",
        "gemma4_local": "<turn|>",
        "gemma3_local": "<end_of_turn>",
        "translategemma_native": "<end_of_turn>",
    }[arch]
    ids = tok.encode(expected_eos, add_special_tokens=False)
    if arch in ("gemma4_local", "gemma3_local", "translategemma_native"):
        assert len(ids) == 1, f"Turn-end token mismatch for {arch}: encode({ascii(expected_eos)})={ids}"
        assert tok.bos_token_id is not None, f"Missing bos_token_id for {arch}"
        print(
            f"[train] Verified special tokens for {arch}: bos={tok.bos_token_id}, "
            f"turn_end={ascii(expected_eos)} -> id={ids[0]}, eos={tok.eos_token_id}",
            flush=True,
        )
        return
    assert len(ids) == 1 and ids[0] == tok.eos_token_id, (
        f"EOS mismatch for {arch}: encode({ascii(expected_eos)})={ids}, tok.eos_token_id={tok.eos_token_id}"
    )
    print(f"[train] Verified special EOS token for {arch}: {ascii(expected_eos)} -> id={ids[0]}", flush=True)


def collate_batch(batch: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for ids, lbs in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(lbs + [-100] * pad_n)
    return (
        torch.tensor(input_ids, dtype=torch.long, device=device),
        torch.tensor(attn_mask, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


@torch.no_grad()
def compute_val_loss(
    model,
    val_items: list[tuple[list[int], list[int]]],
    pad_id: int,
    eval_bs: int,
    device: torch.device,
) -> float:
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    eval_bs = max(1, eval_bs)
    for i in range(0, len(val_items), eval_bs):
        batch = val_items[i : i + eval_bs]
        inp, msk, lbs = collate_batch(batch, pad_id, device)
        n_valid = int((lbs[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        tot_nll += float(completion_loss(model, inp, msk, lbs).item()) * n_valid
        tot_toks += n_valid
    model.train()
    torch.cuda.empty_cache()
    return tot_nll / max(1, tot_toks)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Train BF16 LoRA translator on RTX 4090 / 5090.")
    ap.add_argument(
        "--arch",
        required=True,
        choices=(
            "exaone4",
            "hymt2",
            "qwen3",
            "qwen3_local",
            "qwen3_2507_local",
            "qwen35_local",
            "gemma4_local",
            "gemma3_local",
            "translategemma_native",
        ),
    )
    ap.add_argument("--model", default="")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--valid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-val-rows", type=int, default=300)
    ap.add_argument("--eval-every-frac", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (only safe for <2B models).")
    ap.add_argument("--grad-ckpt", action="store_true", help="Deprecated no-op: gradient checkpointing is now enabled unconditionally.")
    ap.add_argument("--save-every-steps", type=int, default=200, help="Periodic disk checkpoint interval (optimizer steps).")
    ap.add_argument("--skip-merge", action="store_true", help="Skip merged_bf16 export (useful for quick pilots).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Save and resume full state at optimizer boundaries.")
    args = ap.parse_args()
    if args.force and args.resume:
        ap.error("--force and --resume are mutually exclusive")

    model_id = args.model or DEFAULT_MODELS[args.arch]
    lr = args.lr if args.lr > 0 else DEFAULT_LRS[args.arch]

    merged_dir = args.out_dir / "merged_bf16"
    metrics_path = args.out_dir / "train_metrics.json"
    if not args.force and (merged_dir / "config.json").exists() and metrics_path.exists():
        print(f"[train] Already complete at {args.out_dir}; skipping (--force to retrain).", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    with keep_awake():
        t_start = time.perf_counter()
        print(f"[train] Loading tokenizer & model {model_id} (arch={args.arch})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        verify_eos_tokenization(tok, args.arch)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        train_items, train_skipped, train_by_lang = load_tokenized_examples(args.train, tok, args.arch, args.max_seq_len)
        val_items, val_skipped, val_by_lang = load_tokenized_examples(
            args.valid, tok, args.arch, args.max_seq_len, max_rows=args.max_val_rows
        )
        assert train_items and val_items, f"Empty splits: train={len(train_items)}, val={len(val_items)}"
        print(
            f"[train] Tokenized train={len(train_items)} {train_by_lang} (skipped={train_skipped}), "
            f"val={len(val_items)} {val_by_lang} (skipped={val_skipped}), max_seq_len={args.max_seq_len}",
            flush=True,
        )

        is_qwen35 = args.arch == "qwen35_local"
        is_gemma_mm = args.arch in ("gemma4_local", "gemma3_local", "translategemma_native")
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if is_qwen35:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=compute_dtype,
                device_map="cuda:0",
                use_kernels=False,
                low_cpu_mem_usage=True,
            )
        elif is_gemma_mm:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=compute_dtype,
                device_map="cuda:0",
                use_kernels=False,
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=compute_dtype,
                device_map="cuda:0",
                low_cpu_mem_usage=True,
            )
        # Unconditional gradient checkpointing (prevents Windows WDDM VRAM spill on 4B+ models)
        use_ckpt = not args.no_grad_ckpt
        model.config.use_cache = False
        if hasattr(model.config, "text_config") and model.config.text_config is not None:
            model.config.text_config.use_cache = False
        if use_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()

        if is_qwen35:
            lora_targets: Any = QWEN35_TEXT_LORA_REGEX
        elif is_gemma_mm:
            lora_targets = GEMMA_TEXT_LORA_REGEX
        else:
            lora_targets = LORA_TARGETS
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            bias="none",
            target_modules=lora_targets,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        # Length-bucketed micro-batches per epoch (cuts padding overhead while preserving IID sampling)
        rng = random.Random(args.seed)
        steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
        total_micro_steps = max(1, int(round(steps_per_epoch * args.epochs)))
        total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
        if args.max_steps > 0:
            total_opt_steps = min(total_opt_steps, args.max_steps)
            total_micro_steps = min(total_micro_steps, total_opt_steps * args.grad_accum)
        warmup_steps = max(2, int(round(0.05 * total_opt_steps)))
        eval_interval = max(1, math.ceil((steps_per_epoch * args.eval_every_frac) / args.grad_accum))
        if args.max_steps > 0:
            eval_interval = min(eval_interval, max(1, total_opt_steps // 2))
        eval_bs = max(1, args.batch_size if (is_qwen35 or is_gemma_mm) else args.batch_size * 2)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
        )

        lora_dir = args.out_dir / "lora_best"
        lora_dir.mkdir(parents=True, exist_ok=True)
        latest_ckpt_dir = args.out_dir / "ckpt_latest"
        state_file = args.out_dir / "training_state.pt"
        signature = checkpoint_signature(args) if args.resume else None
        if args.resume and state_file.exists():
            opt_step, val_history, best_step, best_peft_sd = restore_training_state(
                state_file, signature, model, optimizer, scheduler
            )
            init_val = val_history[0]["val_loss"]
            best_val = min(row["val_loss"] for row in val_history)
        else:
            init_val = compute_val_loss(model, val_items, pad_id, eval_bs, device)
            print(
                f"[train] step=0/{total_opt_steps} init_val_loss={init_val:.4f} "
                f"(lr={lr:.1e}, bs={args.batch_size}x{args.grad_accum}, eval_bs={eval_bs}, grad_ckpt={use_ckpt})",
                flush=True,
            )
            best_val = init_val
            opt_step = best_step = 0
            best_peft_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            val_history = [{"opt_step": 0, "val_loss": init_val}]
            model.save_pretrained(str(lora_dir))

        schedule_batches: list[list[tuple[list[int], list[int]]]] = []
        pool_sz = args.batch_size * 32
        while len(schedule_batches) < total_micro_steps:
            ep = list(train_items)
            rng.shuffle(ep)
            ep_batches: list[list[tuple[list[int], list[int]]]] = []
            for p_start in range(0, len(ep), pool_sz):
                pool = sorted(ep[p_start : p_start + pool_sz], key=lambda x: len(x[0]))
                for b_start in range(0, len(pool), args.batch_size):
                    ep_batches.append(pool[b_start : b_start + args.batch_size])
            rng.shuffle(ep_batches)
            schedule_batches.extend(ep_batches)
        schedule_batches = schedule_batches[:total_micro_steps]

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        loss_cnt = 0
        t_window = time.perf_counter()
        window_steps = 0

        offset = opt_step * args.grad_accum
        for micro_idx, batch in enumerate(schedule_batches[offset:], start=offset):
            inp, msk, lbs = collate_batch(batch, pad_id, device)
            loss = completion_loss(model, inp, msk, lbs)
            running_loss += float(loss.item())
            loss_cnt += 1
            (loss / args.grad_accum).backward()

            is_update = ((micro_idx + 1) % args.grad_accum == 0) or (micro_idx + 1 == len(schedule_batches))
            if is_update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                window_steps += 1

                if opt_step % 20 == 0 or opt_step == total_opt_steps or (args.max_steps > 0 and opt_step % 2 == 0):
                    avg_tr = running_loss / max(1, loss_cnt)
                    running_loss = 0.0
                    loss_cnt = 0
                    now = time.perf_counter()
                    sec_per_step = (now - t_window) / max(1, window_steps)
                    t_window = now
                    window_steps = 0
                    elapsed = now - t_start
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    print(
                        f"  [opt {opt_step}/{total_opt_steps}] train_loss={avg_tr:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} {sec_per_step:.2f}s/step "
                        f"peak_vram={vram_gb:.2f}GB elapsed={elapsed:.0f}s",
                        flush=True,
                    )

                evaluated = opt_step % eval_interval == 0 or opt_step == total_opt_steps
                if evaluated:
                    vloss = compute_val_loss(model, val_items, pad_id, eval_bs, device)
                    val_history.append({"opt_step": opt_step, "val_loss": vloss})
                    marker = ""
                    if vloss < best_val:
                        best_val = vloss
                        best_step = opt_step
                        best_peft_sd = {
                            k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
                        }
                        model.save_pretrained(str(lora_dir))
                        marker = " [NEW BEST -> DISK]"
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    print(f"  [val {opt_step}/{total_opt_steps}] val_loss={vloss:.4f} peak_vram={vram_gb:.2f}GB{marker}", flush=True)

                periodic = args.save_every_steps > 0 and opt_step % args.save_every_steps == 0
                if args.resume and (periodic or evaluated):
                    save_training_state(
                        state_file, signature, model, optimizer, scheduler, opt_step, val_history, best_step, best_peft_sd
                    )
                elif periodic:
                    model.save_pretrained(str(latest_ckpt_dir))

        # Restore best checkpoint & export LoRA + merged BF16
        print(f"[train] Restoring best checkpoint from step={best_step} (val_loss={best_val:.4f})...", flush=True)
        set_peft_model_state_dict(model, best_peft_sd)
        del optimizer, scheduler, best_peft_sd
        gc.collect()
        torch.cuda.empty_cache()

        model.save_pretrained(str(lora_dir))

        if not args.skip_merge:
            merged = model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(str(merged_dir))
            src_dir = Path(model_id)
            if src_dir.is_dir():
                for extra_name in ("chat_template.jinja", "processor_config.json"):
                    extra_src = src_dir / extra_name
                    if extra_src.exists():
                        shutil.copy2(extra_src, merged_dir / extra_name)
            del merged

        peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        peak_ram_gb = get_peak_rss_gb()
        metrics = {
            "arch": args.arch,
            "base_model": model_id,
            "train_examples": len(train_items),
            "train_by_lang": train_by_lang,
            "val_examples": len(val_items),
            "val_by_lang": val_by_lang,
            "epochs": args.epochs,
            "lr": lr,
            "lora_r": args.rank,
            "lora_alpha": args.alpha,
            "total_opt_steps": total_opt_steps,
            "best_step": best_step,
            "init_val_loss": round(init_val, 5),
            "best_val_loss": round(best_val, 5),
            "val_history": val_history,
            "peak_vram_gb": peak_vram_gb,
            "peak_ram_gb": peak_ram_gb,
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        }
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(
            f"[train] Saved merged_bf16 -> {merged_dir} | peak_vram={peak_vram_gb} GB | "
            f"peak_ram={peak_ram_gb} GB | {metrics['elapsed_sec']}s",
            flush=True,
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
