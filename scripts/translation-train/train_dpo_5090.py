#!/usr/bin/env python3
"""
RTX 5090 BF16 LoRA DPO (+ NLL anchor) Refinement Trainer for Aidoku Manhwa Translation Models.

Starts from a merged SFT checkpoint (e.g., `out/qwen35_4b_v4_sft/merged_bf16`) and computes
exact reference log-probabilities in-place via `model.disable_adapter()`, requiring zero
duplicate reference-model VRAM.

Satisfies Homelab Training Gate 3:
  - Unconditional gradient checkpointing (zero Windows WDDM VRAM spill)
  - In-loop disk checkpointing on eval improvement + periodic step checkpoints
  - `--max-steps` micro-pilot support + peak VRAM/RAM telemetry
"""

from __future__ import annotations

import argparse
import ctypes
import gc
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
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from aidoku_prompts import render_chat_pair
from train_translator_5090 import (
    GEMMA_TEXT_LORA_REGEX,
    LORA_TARGETS,
    NEEDS_BOS_ARCHS,
    QWEN35_TEXT_LORA_REGEX,
    checkpoint_signature,
    completion_loss,
    get_peak_rss_gb,
    restore_training_state,
    save_training_state,
    verify_eos_tokenization,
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


def load_dpo_items(
    path: Path,
    tok: Any,
    arch: str,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            src_lang = r.get("src_lang", "ko")
            src_bubbles = r.get("src_bubbles") or r.get("ko_bubbles")
            prev_lines = r.get("prev_lines") or []
            chosen_targets = r.get("chosen_targets") or ([r["chosen"]] if isinstance(r.get("chosen"), str) else [])
            rejected_targets = r.get("rejected_targets") or ([r["rejected"]] if isinstance(r.get("rejected"), str) else [])
            if not src_bubbles or len(chosen_targets) != len(src_bubbles) or len(rejected_targets) != len(src_bubbles):
                continue
            if chosen_targets == rejected_targets:
                continue
            raw_prev_pairs = r.get("prev_pairs") or []
            prev_pairs = [(p[0], p[1]) for p in raw_prev_pairs if isinstance(p, (list, tuple)) and len(p) == 2]
            extra_kw = dict(
                task=r.get("task", "standard"),
                title=r.get("title", ""),
                genres=r.get("genres") or [],
                glossary=r.get("glossary") or [],
                prev_pairs=prev_pairs,
                next_bubbles=r.get("next_bubbles") or [],
                draft_en=r.get("draft_en"),
            )
            p_c, a_c = render_chat_pair(arch, src_bubbles, prev_lines, chosen_targets, src_lang=src_lang, **extra_kw)
            p_r, a_r = render_chat_pair(arch, src_bubbles, prev_lines, rejected_targets, src_lang=src_lang, **extra_kw)
            assert p_c == p_r
            p_ids = tok.encode(p_c, add_special_tokens=False)
            if arch in NEEDS_BOS_ARCHS and tok.bos_token_id is not None:
                if not p_ids or p_ids[0] != tok.bos_token_id:
                    p_ids = [tok.bos_token_id] + p_ids
            c_ids = tok.encode(a_c, add_special_tokens=False)
            r_ids = tok.encode(a_r, add_special_tokens=False)
            if not c_ids or not r_ids:
                continue
            if len(p_ids) + max(len(c_ids), len(r_ids)) > max_seq_len:
                continue
            items.append(
                {
                    "chosen_ids": p_ids + c_ids,
                    "chosen_labels": [-100] * len(p_ids) + c_ids,
                    "rejected_ids": p_ids + r_ids,
                    "rejected_labels": [-100] * len(p_ids) + r_ids,
                    "src_lang": src_lang,
                }
            )
    return items


def seq_logp_and_nll(model, ids: list[int], labels: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    lbs = torch.tensor([labels], dtype=torch.long, device=device)
    if model.config.model_type == "gemma4":
        nll = completion_loss(model, inp, None, lbs, reduction="sum")
        return -nll, nll / (lbs[:, 1:] != -100).sum().clamp(min=1)
    out = model(input_ids=inp)
    logits = out.logits[:, :-1, :].float()
    shift_lbs = lbs[:, 1:]
    mask = shift_lbs != -100
    safe_lbs = shift_lbs.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, safe_lbs.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * mask
    sum_lp = tok_lp.sum()
    n_tok = mask.sum().clamp(min=1)
    mean_nll = -sum_lp / n_tok
    return sum_lp, mean_nll


@torch.no_grad()
def eval_dpo(model, items: list[dict[str, Any]], beta: float, device: torch.device) -> tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    wins = 0
    for it in items:
        pi_c, _ = seq_logp_and_nll(model, it["chosen_ids"], it["chosen_labels"], device)
        pi_r, _ = seq_logp_and_nll(model, it["rejected_ids"], it["rejected_labels"], device)
        with model.disable_adapter():
            ref_c, _ = seq_logp_and_nll(model, it["chosen_ids"], it["chosen_labels"], device)
            ref_r, _ = seq_logp_and_nll(model, it["rejected_ids"], it["rejected_labels"], device)
        margin = (pi_c - ref_c) - (pi_r - ref_r)
        tot_loss += float(-F.logsigmoid(beta * margin).item())
        if float(margin.item()) > 0:
            wins += 1
    model.train()
    n = max(1, len(items))
    return tot_loss / n, 100.0 * wins / n


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="BF16 LoRA DPO refinement for Aidoku translators on RTX 5090.")
    ap.add_argument(
        "--arch",
        default="qwen35_local",
        choices=("qwen35_local", "qwen3_local", "qwen3", "gemma4_local", "gemma3_local", "translategemma_native", "hymt2", "exaone4"),
    )
    ap.add_argument("--model", required=True, help="Path to Stage-1 merged_bf16 SFT checkpoint.")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--valid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-val-rows", type=int, default=0)
    ap.add_argument("--save-every-steps", type=int, default=25)
    ap.add_argument("--resume", action="store_true", help="Save and resume full state at optimizer boundaries.")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    with keep_awake():
        t_start = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(args.model)
        verify_eos_tokenization(tok, args.arch)
        train_items = load_dpo_items(args.train, tok, args.arch, args.max_seq_len)
        val_items = load_dpo_items(args.valid, tok, args.arch, args.max_seq_len)
        if args.max_val_rows > 0:
            val_items = val_items[:args.max_val_rows]
        assert train_items and val_items, f"Empty DPO splits: train={len(train_items)}, val={len(val_items)}"
        print(f"[dpo] Loaded train={len(train_items)}, val={len(val_items)}", flush=True)

        is_qwen35 = args.arch == "qwen35_local"
        is_gemma_mm = args.arch in ("gemma4_local", "gemma3_local", "translategemma_native")
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if is_qwen35:
            model = AutoModelForImageTextToText.from_pretrained(
                args.model,
                dtype=compute_dtype,
                device_map="cuda:0",
                use_kernels=False,
                low_cpu_mem_usage=True,
            )
        elif is_gemma_mm:
            model = AutoModelForImageTextToText.from_pretrained(
                args.model,
                dtype=compute_dtype,
                device_map="cuda:0",
                use_kernels=False,
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                dtype=compute_dtype,
                device_map="cuda:0",
                low_cpu_mem_usage=True,
            )
        model.config.use_cache = False
        if hasattr(model.config, "text_config") and model.config.text_config is not None:
            model.config.text_config.use_cache = False
        # Unconditional gradient checkpointing (Gate 3)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        if is_qwen35:
            lora_targets: Any = QWEN35_TEXT_LORA_REGEX
        elif is_gemma_mm:
            lora_targets = GEMMA_TEXT_LORA_REGEX
        else:
            lora_targets = LORA_TARGETS
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.rank,
                lora_alpha=args.alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=lora_targets,
            ),
        )
        model.print_trainable_parameters()

        rng = random.Random(args.seed)
        schedule: list[dict[str, Any]] = []
        total_examples = max(1, int(round(len(train_items) * args.epochs)))
        while len(schedule) < total_examples:
            ep = list(train_items)
            rng.shuffle(ep)
            schedule.extend(ep)
        schedule = schedule[:total_examples]
        total_opt_steps = max(1, math.ceil(len(schedule) / args.grad_accum))
        if args.max_steps > 0:
            total_opt_steps = min(total_opt_steps, args.max_steps)
            schedule = schedule[: total_opt_steps * args.grad_accum]

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=max(2, total_opt_steps // 10), num_training_steps=total_opt_steps
        )

        lora_dir = args.out_dir / "lora_best"
        lora_dir.mkdir(parents=True, exist_ok=True)
        state_file = args.out_dir / "training_state.pt"
        signature = checkpoint_signature(args) if args.resume else None
        if args.resume and state_file.exists():
            opt_step, val_history, best_step, best_sd = restore_training_state(
                state_file, signature, model, optimizer, scheduler
            )
            init_vloss = val_history[0]["val_loss"]
            best_vloss = min(row["val_loss"] for row in val_history)
        else:
            init_vloss, init_acc = eval_dpo(model, val_items, args.beta, device)
            print(f"[dpo] step=0/{total_opt_steps} init_val_loss={init_vloss:.4f} val_pref_acc={init_acc:.1f}%", flush=True)
            best_vloss = init_vloss
            opt_step = best_step = 0
            best_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            val_history = [{"opt_step": 0, "val_loss": init_vloss, "val_pref_acc": round(init_acc, 2)}]
            model.save_pretrained(str(lora_dir))

        # A pilot or restart only needs reference scores for its remaining examples.
        offset = opt_step * args.grad_accum
        remaining = schedule[offset:]
        print(f"[dpo] Computing references for {len(remaining)} scheduled examples...", flush=True)
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for i, it in enumerate(remaining, 1):
                if "ref_c" not in it:
                    rc, _ = seq_logp_and_nll(model, it["chosen_ids"], it["chosen_labels"], device)
                    rr, _ = seq_logp_and_nll(model, it["rejected_ids"], it["rejected_labels"], device)
                    it["ref_c"] = float(rc.item())
                    it["ref_r"] = float(rr.item())
                if i % 100 == 0:
                    print(f"[dpo] Reference scores {i}/{len(remaining)}", flush=True)
        model.train()

        eval_every = max(1, total_opt_steps // 3)
        optimizer.zero_grad(set_to_none=True)
        acc_loss = 0.0
        acc_n = 0

        for idx, it in enumerate(remaining, start=offset):
            pi_c, nll_c = seq_logp_and_nll(model, it["chosen_ids"], it["chosen_labels"], device)
            pi_r, _ = seq_logp_and_nll(model, it["rejected_ids"], it["rejected_labels"], device)
            margin = (pi_c - it["ref_c"]) - (pi_r - it["ref_r"])
            dpo_loss = -F.logsigmoid(args.beta * margin)
            loss = dpo_loss + args.nll_weight * nll_c
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item())
            acc_n += 1

            is_upd = ((idx + 1) % args.grad_accum == 0) or (idx + 1 == len(schedule))
            if is_upd:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                if opt_step % 5 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [dpo {opt_step}/{total_opt_steps}] loss={acc_loss/max(1,acc_n):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} peak_vram={vram_gb:.2f}GB",
                        flush=True,
                    )
                    acc_loss = 0.0
                    acc_n = 0
                evaluated = opt_step % eval_every == 0 or opt_step == total_opt_steps
                if evaluated:
                    vl, va = eval_dpo(model, val_items, args.beta, device)
                    val_history.append({"opt_step": opt_step, "val_loss": vl, "val_pref_acc": round(va, 2)})
                    mark = ""
                    if vl < best_vloss:
                        best_vloss = vl
                        best_step = opt_step
                        best_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                        model.save_pretrained(str(lora_dir))
                        mark = " [NEW BEST -> DISK]"
                    print(f"  [val {opt_step}/{total_opt_steps}] val_loss={vl:.4f} val_pref_acc={va:.1f}%{mark}", flush=True)
                periodic = args.save_every_steps > 0 and opt_step % args.save_every_steps == 0
                if args.resume and (periodic or evaluated):
                    save_training_state(state_file, signature, model, optimizer, scheduler, opt_step, val_history, best_step, best_sd)
                elif periodic:
                    model.save_pretrained(str(args.out_dir / "ckpt_latest"))

        set_peft_model_state_dict(model, best_sd)
        del optimizer, scheduler, best_sd
        gc.collect()
        torch.cuda.empty_cache()
        model.save_pretrained(str(lora_dir))

        merged_dir = args.out_dir / "merged_bf16"
        if not args.skip_merge:
            merged = model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(str(merged_dir))
            src_dir = Path(args.model)
            if src_dir.is_dir():
                for extra_name in ("chat_template.jinja", "processor_config.json"):
                    extra_src = src_dir / extra_name
                    if extra_src.exists():
                        shutil.copy2(extra_src, merged_dir / extra_name)
            del merged

        peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        metrics = {
            "arch": args.arch,
            "base_model": args.model,
            "train_pairs": len(train_items),
            "val_pairs": len(val_items),
            "total_opt_steps": total_opt_steps,
            "best_step": best_step,
            "init_val_loss": round(init_vloss, 5),
            "best_val_loss": round(best_vloss, 5),
            "val_history": val_history,
            "peak_vram_gb": peak_vram_gb,
            "peak_ram_gb": get_peak_rss_gb(),
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        }
        (args.out_dir / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[dpo] DONE -> {merged_dir} | peak_vram={peak_vram_gb} GB | {metrics['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
