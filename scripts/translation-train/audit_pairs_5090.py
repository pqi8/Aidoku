#!/usr/bin/env python3
"""
RTX 5090 Teacher Alignment Audit & Grounded Truecasing (`Qwen/Qwen3-14B`).

Reads `harvested_chapters.jsonl`, verifies whether each paired Korean OCR <-> English OCR
bubble is an accurate, natural human translation (`aligned == True`, `quality >= 4`),
converts ALL-CAPS scanlation text into natural English sentence case WITHOUT paraphrasing
(enforced via a programmatic anti-rewrite similarity guardrail >= 0.82), and writes
resumable `audited_pairs.jsonl` + `audit_summary.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import difflib
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _NO_GRAD = torch.no_grad
except ImportError:  # Allow pure-Python unit tests / helpers on Mac without torch
    torch = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

    def _NO_GRAD():
        return lambda fn: fn

CJK_OR_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F\u3040-\u30FF\u4E00-\u9FFF]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
COMMON_ACRONYMS = {"ok", "tv", "pc", "ac", "ceo", "vip", "sos", "hp", "mp", "dj", "id", "ai", "vr", "ko", "vs"}
_PRONOUN_I_RE = re.compile(r"\bi(?=(?:'(?:m|ll|ve|d|re)\b|-i\b|\b))")
_ACRONYM_RE = re.compile(r"\b(" + "|".join(sorted(COMMON_ACRONYMS)) + r")\b", re.I)
_TIME_AMPM_RE = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*)(am|pm)\b", re.I)
_OCR_L_CONTRACT_RE = re.compile(r"\bl'(m|ll|ve|d|re)\b", re.I)
_OCR_L_VERB_RE = re.compile(r"\bl\s+(am|was|will|can|don't|didn't|think|know|want|have|need)\b")
_TITLE_STOPWORDS = {
    "of", "the", "is", "was", "are", "were", "and", "or", "to", "in", "on", "at", "for", "with", "from", "by",
    "a", "an", "my", "your", "his", "her", "our", "their", "this", "that", "who", "what", "when", "where",
    "why", "how", "you", "me", "him", "us", "them", "not", "just", "please", "no", "yes", "now", "here",
    "there", "has", "have", "had", "will", "would", "can", "could", "did", "does", "do", "don't", "didn't",
    "won't", "isn't",
}
_TITLE_PREFIX_RE = re.compile(
    r"\b(Mr\.?|Mrs\.?|Ms\.?|Miss|Dr\.?|Prof\.?|Aunt|Uncle|Lady|Lord|Sir|King|Queen|Prince|Princess|"
    r"Master|Elder|Captain|General|Chief|Director|Manager|President|Chairman|Senior|Junior)(\s+)([a-z]{2,}(?:'[a-z]+)?)\b",
    re.I,
)
_HONORIFIC_SUFFIX_RE = re.compile(
    r"\b([a-z]{2,})-(ssi|nim|hyung|oppa|noona|unnie|san|kun|chan|sama|senpai|sensei)\b"
)

AUDIT_SYSTEM_PROMPTS = {
    "ko": (
        "You are a strict bilingual Korean-to-English manhwa translation auditor. "
        "Output ONLY a valid JSON array matching the requested items, with no markdown fences or commentary."
    ),
    "es": (
        "You are a strict bilingual Spanish-to-English comic/manhwa translation auditor. "
        "Output ONLY a valid JSON array matching the requested items, with no markdown fences or commentary."
    ),
}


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


def normalize_for_sim(text: str) -> str:
    s = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def compute_rewrite_similarity(raw_en: str, clean_en: str) -> tuple[float, float]:
    raw_norm = normalize_for_sim(raw_en)
    clean_norm = normalize_for_sim(clean_en)
    raw_toks = WORD_RE.findall(raw_norm)
    clean_toks = WORD_RE.findall(clean_norm)
    if not raw_toks or not clean_toks:
        return 0.0, 0.0
    tok_sim = difflib.SequenceMatcher(None, raw_toks, clean_toks).ratio()
    char_sim = difflib.SequenceMatcher(None, raw_norm, clean_norm).ratio()
    return tok_sim, char_sim


def passes_antirewrite(raw_en: str, clean_en: str, min_sim: float = 0.82) -> tuple[bool, float]:
    tok_sim, char_sim = compute_rewrite_similarity(raw_en, clean_en)
    raw_toks = WORD_RE.findall(normalize_for_sim(raw_en))
    clean_toks = WORD_RE.findall(normalize_for_sim(clean_en))
    # For very short bubbles (<=4 words) where a single OCR fix like "l"->"I" drops token ratio,
    # allow if token count matches and character similarity >= min_sim.
    if len(raw_toks) == len(clean_toks) and len(raw_toks) <= 4:
        eff = max(tok_sim, char_sim)
    else:
        eff = min(tok_sim, char_sim) if len(raw_toks) > 4 else tok_sim
        if tok_sim >= min_sim and char_sim >= min_sim:
            eff = tok_sim
    ok = (tok_sim >= min_sim or (len(raw_toks) == len(clean_toks) and len(raw_toks) <= 4 and char_sim >= min_sim)) and char_sim >= min_sim
    return ok, round(eff, 4)


def build_audit_prompt(items: list[dict[str, Any]], src_lang: str = "ko", include_clean_en: bool = True) -> str:
    tag = "KO" if src_lang == "ko" else "ES"
    lang_desc = "Spanish->English comic" if src_lang == "es" else "Korean->English manhwa"
    aligned_rule = (
        '- "aligned": true ONLY if EN_OCR faithfully and completely translates ES (reject if ES is actually Portuguese, English, Thai, Japanese/Korean, swapped bubbles, truncated OCR, or scanlation credits/watermarks).\n'
        if src_lang == "es"
        else '- "aligned": true ONLY if EN_OCR faithfully and completely translates KO (reject swapped bubbles, missing clauses, truncated OCR, or unrelated text/watermarks).\n'
    )
    clean_bullet = (
        '- "clean_en": Convert ALL-CAPS scanlation text into natural English sentence/dialogue case (e.g. proper "I", sentence starts, character names), normalize spacing/punctuation (".."->"...") and obvious 1-char OCR slips ("l\'m"->"I\'m"). STRICT RULE: keep the human translator\'s exact wording, slang, and phrasing; NEVER paraphrase or add/remove words.\n'
        if include_clean_en
        else ""
    )
    schema_ex = (
        '[{"idx":1,"aligned":true,"quality":5,"clean_en":"..."}, ...]'
        if include_clean_en
        else '[{"idx":1,"aligned":true,"quality":5}, ...]'
    )
    lines = []
    for idx, it in enumerate(items, start=1):
        src_txt = it.get("src_text") or it.get("ko") or ""
        lines.append(f"[{idx}] {tag}: {src_txt}\n    EN_OCR: {it['en_ocr_raw']}")
    body = "\n".join(lines)
    return (
        f"Audit these {len(items)} {lang_desc} speech-bubble pairs.\n"
        "For each item [idx], output an object with:\n"
        '- "idx": integer (1..N)\n'
        f"{aligned_rule}"
        '- "quality": integer 1..5 (5=natural idiomatic English comic dialogue, 4=clear natural translation, <=3=stiff/broken MTL or bad OCR).\n'
        f"{clean_bullet}\n"
        f"Items:\n{body}\n\n"
        f"Reply ONLY with a JSON array: {schema_ex}"
    )


def parse_json_array(raw: str) -> list[dict[str, Any]] | None:
    if not raw:
        return None
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I)
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.I).replace("```", "").strip()
    i0 = cleaned.find("[")
    i1 = cleaned.rfind("]")
    if i0 < 0 or i1 <= i0:
        return None
    try:
        arr = json.loads(cleaned[i0 : i1 + 1])
    except Exception:
        return None
    if not isinstance(arr, list):
        return None
    return [x for x in arr if isinstance(x, dict)]


@_NO_GRAD()
def run_teacher_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 1200,
) -> list[str]:
    if not prompts:
        return []
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    tokenizer.padding_side = old_side
    prompt_len = enc["input_ids"].shape[1]
    gen_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    outs: list[str] = []
    for row_idx in range(gen_ids.shape[0]):
        new_toks = gen_ids[row_idx, prompt_len:]
        outs.append(tokenizer.decode(new_toks, skip_special_tokens=True).strip())
    return outs


def call_vllm_chat(
    vllm_url: str,
    model_name: str,
    src_lang: str,
    user_prompt: str,
    max_tokens: int,
    timeout: int = 120,
) -> str:
    endpoint = vllm_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": AUDIT_SYSTEM_PROMPTS[src_lang]},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"vLLM request failed at {endpoint}: {last_err}")
def index_by_idx(parsed: list[dict[str, Any]] | None) -> dict[int, dict[str, Any]]:
    by_idx: dict[int, dict[str, Any]] = {}
    if not parsed:
        return by_idx
    for obj in parsed:
        try:
            by_idx[int(obj["idx"])] = obj
        except Exception:
            pass
    return by_idx


def make_chat_prompt(tokenizer, user_prompt: str, src_lang: str = "ko") -> str:
    msgs = [
        {"role": "system", "content": AUDIT_SYSTEM_PROMPTS[src_lang]},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def clean_ocr_english(raw_en: str) -> str:
    s = raw_en.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\.{4,}", "...", s)
    letters = [c for c in s if c.isalpha() and c.isascii()]
    if len(letters) >= 2 and (sum(1 for c in letters if c.isupper()) * 5) >= (len(letters) * 4):
        lowered = s.lower()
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
        cand = "".join(out)
        cand = _PRONOUN_I_RE.sub("I", cand)
        cand = _ACRONYM_RE.sub(lambda m: m.group(1).upper(), cand)
        cand = _TIME_AMPM_RE.sub(lambda m: m.group(1) + m.group(2).upper(), cand)
        cand = _TITLE_PREFIX_RE.sub(
            lambda m: (
                f"{m.group(1)}{m.group(2)}{m.group(3).capitalize()}"
                if m.group(3).lower() not in _TITLE_STOPWORDS and "'" not in m.group(3)
                else m.group(0)
            ),
            cand,
        )
        cand = _HONORIFIC_SUFFIX_RE.sub(lambda m: f"{m.group(1).capitalize()}-{m.group(2)}", cand)
        if cand.lower() == s.lower():
            s = cand
    s = _OCR_L_CONTRACT_RE.sub(r"I'\1", s)
    s = _OCR_L_VERB_RE.sub(r"I \1", s)
    return s


def build_compact_audit_prompt(items: list[dict[str, Any]], src_lang: str = "ko") -> str:
    return build_audit_prompt(items, src_lang=src_lang, include_clean_en=False)


def evaluate_record(
    pair: dict[str, Any],
    verdict: dict[str, Any] | None,
    min_sim: float = 0.82,
    min_quality: int = 4,
    deterministic_clean: bool = False,
) -> dict[str, Any]:
    raw_en = pair["en_ocr_raw"]
    if verdict is None:
        return {
            **pair,
            "aligned": False,
            "quality": 0,
            "clean_en": clean_ocr_english(raw_en) if deterministic_clean else raw_en,
            "token_sim": 0.0,
            "keep": False,
            "drop_reason": "audit_parse_failed",
        }

    aligned = bool(verdict.get("aligned", False))
    try:
        quality = int(verdict.get("quality", 0))
    except Exception:
        quality = 0

    if deterministic_clean:
        clean_en = clean_ocr_english(raw_en)
        sim_ok, sim_score = True, 1.0
    else:
        clean_en = str(verdict.get("clean_en") or raw_en).strip()
        clean_en = re.sub(r"\s+", " ", clean_en)
        sim_ok, sim_score = passes_antirewrite(raw_en, clean_en, min_sim=min_sim)

    drop_reason = ""
    if not aligned:
        drop_reason = "not_aligned"
    elif quality < min_quality:
        drop_reason = f"low_quality_{quality}"
    elif not clean_en or not ASCII_LETTER_RE.search(clean_en):
        drop_reason = "empty_clean_en"
    elif CJK_OR_HANGUL_RE.search(clean_en):
        drop_reason = "cjk_hangul_in_en"
    elif not sim_ok:
        drop_reason = f"llm_rewrite_sim_{sim_score}"

    return {
        **pair,
        "aligned": aligned,
        "quality": quality,
        "clean_en": clean_en,
        "token_sim": sim_score,
        "keep": drop_reason == "",
        "drop_reason": drop_reason,
    }


def evaluate_compact_record(
    pair: dict[str, Any],
    verdict: dict[str, Any] | None,
    min_quality: int = 4,
) -> dict[str, Any]:
    return evaluate_record(pair, verdict, min_quality=min_quality, deterministic_clean=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Audit aligned raw/English pairs on RTX 5090 using Qwen3-14B.")
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--4bit", dest="use_4bit", action="store_true", help="Load teacher in 4-bit NF4")
    ap.add_argument("--chunk-size", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4, help="Number of chunks per GPU generate batch")
    ap.add_argument("--min-sim", type=float, default=0.82)
    ap.add_argument("--min-quality", type=int, default=4)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--compact", action="store_true", help="Compact boolean aligned + quality JSON (omits clean_en; uses deterministic clean_ocr_english)")
    ap.add_argument("--vllm-url", default="", help="Optional OpenAI-compatible vLLM base URL (e.g. http://192.168.50.177:11436/v1) for concurrent HTTP auditing")
    ap.add_argument("--concurrency", type=int, default=32, help="Max concurrent requests when --vllm-url is set")
    args = ap.parse_args()

    # Load harvested pairs (bilingual: ko and es)
    all_pairs: list[dict[str, Any]] = []
    with args.in_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            ch = json.loads(s)
            if ch.get("status") != "ok":
                continue
            slug = ch["slug"]
            chapter = int(ch["chapter"])
            title = ch.get("title", slug)
            genres = ch.get("genres", [])
            ch_lang = ch.get("src_lang") or "ko"
            for p in ch.get("pairs", []):
                p_lang = p.get("src_lang") or ch_lang
                src_text = p.get("src_text") or p.get("ko") or ""
                pid = (
                    f"{slug}__ch{chapter}__p{p['pair_idx']}"
                    if p_lang == "ko"
                    else f"{slug}__ch{chapter}__{p_lang}__p{p['pair_idx']}"
                )
                rec = {
                    "pair_id": pid,
                    "slug": slug,
                    "title": title,
                    "genres": genres,
                    "chapter": chapter,
                    **p,
                    "src_lang": p_lang,
                    "src_text": src_text,
                }
                if p_lang == "ko":
                    rec["ko"] = src_text
                all_pairs.append(rec)
    if args.max_pairs > 0:
        all_pairs = all_pairs[: args.max_pairs]

    # Resume existing audited pairs (preserves all previously audited KO records)
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.out_jsonl.exists():
        with args.out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rec = json.loads(s)
                    rec.setdefault("src_lang", "ko")
                    rec.setdefault("src_text", rec.get("ko", ""))
                    done_by_id[rec["pair_id"]] = rec

    pending = [p for p in all_pairs if p["pair_id"] not in done_by_id]
    print(f"[audit] Total pairs={len(all_pairs)}, already_audited={len(done_by_id)}, pending={len(pending)}", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if pending:
        # Group pending into chapter- and language-local chunks
        chunks: list[list[dict[str, Any]]] = []
        cur_key: tuple[str, int, str] | None = None
        cur_buf: list[dict[str, Any]] = []
        for p in pending:
            key = (p["slug"], p["chapter"], p["src_lang"])
            if cur_key != key or len(cur_buf) >= args.chunk_size:
                if cur_buf:
                    chunks.append(cur_buf)
                cur_buf = [p]
                cur_key = key
            else:
                cur_buf.append(p)
        if cur_buf:
            chunks.append(cur_buf)

        max_toks = max(220, args.chunk_size * 24) if args.compact else 1400
        retry_toks = max(140, args.chunk_size * 16) if args.compact else 900

        def _prompt_for(ch: list[dict[str, Any]]) -> str:
            return (
                build_compact_audit_prompt(ch, ch[0]["src_lang"])
                if args.compact
                else build_audit_prompt(ch, ch[0]["src_lang"])
            )

        def _eval_pair(pair: dict[str, Any], verdict: dict[str, Any] | None) -> dict[str, Any]:
            return (
                evaluate_compact_record(pair, verdict, min_quality=args.min_quality)
                if args.compact
                else evaluate_record(pair, verdict, args.min_sim, min_quality=args.min_quality)
            )

        if args.vllm_url.strip():
            vllm_url = args.vllm_url.strip()
            print(f"[audit] Using vLLM endpoint {vllm_url} (model={args.model}, concurrency={args.concurrency})...", flush=True)
            t0 = time.perf_counter()
            processed_pairs = 0

            def _audit_chunk_vllm(ch: list[dict[str, Any]]) -> list[dict[str, Any]]:
                src_lang = ch[0]["src_lang"]
                raw_out = call_vllm_chat(vllm_url, args.model, src_lang, _prompt_for(ch), max_toks)
                by_idx = index_by_idx(parse_json_array(raw_out))
                if len(by_idx) < len(ch) and len(ch) > 1:
                    half = len(ch) // 2
                    recs: list[dict[str, Any]] = []
                    for sub in (ch[:half], ch[half:]):
                        sub_out = call_vllm_chat(vllm_url, args.model, src_lang, _prompt_for(sub), retry_toks)
                        sub_map = index_by_idx(parse_json_array(sub_out))
                        for i_sub, pair in enumerate(sub, start=1):
                            recs.append(_eval_pair(pair, sub_map.get(i_sub)))
                    return recs
                return [_eval_pair(pair, by_idx.get(i_ch)) for i_ch, pair in enumerate(ch, start=1)]

            batch_sz = max(1, args.concurrency * 2)
            with args.out_jsonl.open("a", encoding="utf-8") as out_f:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                    for b0 in range(0, len(chunks), batch_sz):
                        batch_chunks = chunks[b0 : b0 + batch_sz]
                        for recs in pool.map(_audit_chunk_vllm, batch_chunks):
                            for rec in recs:
                                done_by_id[rec["pair_id"]] = rec
                                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            processed_pairs += len(recs)
                        out_f.flush()
                        elapsed = time.perf_counter() - t0
                        rate = processed_pairs / max(elapsed, 1e-6)
                        kept_so_far = sum(1 for r in done_by_id.values() if r.get("keep"))
                        print(
                            f"  [audit] {processed_pairs}/{len(pending)} ({rate:.1f} pairs/s) total_kept={kept_so_far}/{len(done_by_id)}",
                            flush=True,
                        )
        else:
            with keep_awake():
                print(f"[audit] Loading {args.model} (4bit={args.use_4bit})...", flush=True)
                load_kwargs: dict[str, Any] = {
                    "device_map": "cuda:0",
                    "dtype": torch.bfloat16,
                    "use_kernels": False,
                }
                if args.use_4bit:
                    from transformers import BitsAndBytesConfig

                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                    )
                tokenizer = AutoTokenizer.from_pretrained(args.model)
                model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
                model.eval()

                t0 = time.perf_counter()
                processed_pairs = 0
                with args.out_jsonl.open("a", encoding="utf-8") as out_f:
                    for b0 in range(0, len(chunks), args.batch_size):
                        batch_chunks = chunks[b0 : b0 + args.batch_size]
                        prompts = [
                            make_chat_prompt(tokenizer, _prompt_for(ch), ch[0]["src_lang"])
                            for ch in batch_chunks
                        ]
                        raw_outs = run_teacher_batch(model, tokenizer, prompts, max_new_tokens=max_toks)

                        for ch, raw_out in zip(batch_chunks, raw_outs):
                            src_lang = ch[0]["src_lang"]
                            by_idx = index_by_idx(parse_json_array(raw_out))

                            # Fallback half-chunk retry if JSON parse failed or missed items
                            if len(by_idx) < len(ch) and len(ch) > 1:
                                half = len(ch) // 2
                                for sub in (ch[:half], ch[half:]):
                                    sub_out = run_teacher_batch(
                                        model,
                                        tokenizer,
                                        [make_chat_prompt(tokenizer, _prompt_for(sub), src_lang)],
                                        max_new_tokens=retry_toks,
                                    )[0]
                                    sub_map = index_by_idx(parse_json_array(sub_out))
                                    for i_sub, pair in enumerate(sub, start=1):
                                        rec = _eval_pair(pair, sub_map.get(i_sub))
                                        done_by_id[rec["pair_id"]] = rec
                                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            else:
                                for i_ch, pair in enumerate(ch, start=1):
                                    rec = _eval_pair(pair, by_idx.get(i_ch))
                                    done_by_id[rec["pair_id"]] = rec
                                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                            out_f.flush()
                            processed_pairs += len(ch)

                        elapsed = time.perf_counter() - t0
                        rate = processed_pairs / max(elapsed, 1e-6)
                        kept_so_far = sum(1 for r in done_by_id.values() if r.get("keep"))
                        print(
                            f"  [audit] {processed_pairs}/{len(pending)} ({rate:.1f} pairs/s) total_kept={kept_so_far}/{len(done_by_id)}",
                            flush=True,
                        )

    # Summarize all audited pairs
    records = [done_by_id[p["pair_id"]] for p in all_pairs if p["pair_id"] in done_by_id]
    drop_counts: Counter[str] = Counter()
    series_stats: dict[str, dict[str, int]] = {}
    lang_stats: dict[str, dict[str, int]] = {}
    kept_n = 0
    for r in records:
        st = series_stats.setdefault(r["slug"], {"total": 0, "kept": 0})
        st["total"] += 1
        lang = r.get("src_lang") or "ko"
        ls = lang_stats.setdefault(lang, {"total": 0, "kept": 0})
        ls["total"] += 1
        if r.get("keep"):
            kept_n += 1
            st["kept"] += 1
            ls["kept"] += 1
        else:
            drop_counts[r.get("drop_reason") or "unknown"] += 1

    summary = {
        "model": args.model,
        "use_4bit": args.use_4bit,
        "compact": args.compact,
        "min_quality": args.min_quality,
        "total_pairs": len(records),
        "kept_pairs": kept_n,
        "keep_rate_pct": round(100.0 * kept_n / max(1, len(records)), 1),
        "by_lang": lang_stats,
        "drop_reasons": dict(drop_counts.most_common()),
        "series": series_stats,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[audit] Summary -> {args.summary_json}: kept {kept_n}/{len(records)} ({summary['keep_rate_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
