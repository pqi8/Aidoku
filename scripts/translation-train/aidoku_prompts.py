#!/usr/bin/env python3
"""
Exact Aidoku prompt and chat-template builders shared across dataset creation,
RTX 5090 BF16 LoRA training, and frozen blind-exam evaluation.

Matches:
- Aidoku/Core/Translation/Engines/LocalLLM/LlamaCPPTranslationEngine.swift
- Aidoku/Core/Translation/Engines/LocalLLM/LlamaCPPModelManager.swift
- Aidoku/Core/Translation/Engines/RemoteLLM/RemoteLLMTranslationEngine.swift
"""

from __future__ import annotations

import json
import re
from typing import Any


HY_BOS = "<\uff5chy_begin\u2581of\u2581sentence\uff5c>"
HY_SYS_SEP = "<\uff5chy_place\u2581holder\u2581no\u25813\uff5c>"
HY_USER = "<\uff5chy_User\uff5c>"
HY_ASSISTANT = "<\uff5chy_Assistant\uff5c>"
HY_EOS = "<\uff5chy_place\u2581holder\u2581no\u25812\uff5c>"
HY_EOT = "<\uff5chy_EOT\uff5c>"
HY_END_SENT = "<\uff5chy_end\u2581of\u2581sentence\uff5c>"


SRC_LANG_DISPLAY = {
    "ko": "Korean",
    "es": "Spanish",
}

REMOTE_LANG_GUIDANCE = {
    "ko": "Preserve exact speaker/subject/gender direction, Korean honorifics, colloquial endings (-래도, -는데, -잖아, -네), slang, adult/explicit dialogue accurately without softening or literalizing, and connect split sentences across bubbles.",
    "es": "Preserve Spanish informal speech, idioms, slang, and omitted subject pronouns accurately without softening.",
}


def sanitize_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def letter_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


korean_letter_count = letter_count


def _resolve_lang_name(src_lang: str) -> str:
    if src_lang not in SRC_LANG_DISPLAY:
        raise ValueError(f"Unsupported src_lang: {src_lang}")
    return SRC_LANG_DISPLAY[src_lang]


def build_local_prompts(
    src_bubbles: list[str],
    prev_lines: list[str],
    arch: str,
    src_lang: str = "ko",
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) matching LlamaCPPTranslationEngine.swift."""
    assert arch in (
        "exaone4",
        "hymt2",
        "qwen3_local",
        "qwen3_2507_local",
        "qwen35_local",
        "gemma4_local",
        "gemma3_local",
        "translategemma_native",
    )
    lang_name = _resolve_lang_name(src_lang)
    is_hymt2 = arch == "hymt2"
    n = len(src_bubbles)

    if arch == "translategemma_native":
        if n == 1:
            sanitized = sanitize_line(src_bubbles[0])
            user_prompt = (
                f"You are a professional {lang_name} ({src_lang}) to English (en) translator. "
                f"Your goal is to accurately convey the meaning and nuances of the original {lang_name} text "
                "while adhering to English grammar, vocabulary, and cultural sensitivities. "
                "Produce only the English translation, without any additional explanations or commentary. "
                f"Please translate the following {lang_name} text into English:\n\n\n{sanitized}"
            )
            return "", user_prompt
        numbered = "\n".join(f"{i}. {sanitize_line(b)}" for i, b in enumerate(src_bubbles, 1))
        user_prompt = (
            f"You are a professional {lang_name} ({src_lang}) to English (en) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {lang_name} text "
            "while adhering to English grammar, vocabulary, and cultural sensitivities. "
            f"Produce only the numbered English translations (1. to {n}.), without any additional explanations or commentary. "
            f"Please translate the following {lang_name} text into English:\n\n\n{numbered}"
        )
        return "", user_prompt

    if n > 1:
        system_prompt = (
            ""
            if is_hymt2
            else (
                f"You are a professional {lang_name}-to-English comic translator. "
                "Translate accurately into natural, concise English speech bubble dialogue. "
                f"Never output {lang_name}, notes, or explanations."
            )
        )
        sections: list[str] = []
        if prev_lines:
            ctx = "\n".join(f"- {sanitize_line(x)}" for x in prev_lines)
            if is_hymt2:
                sections.append(f"[Background Information]\n{ctx}")
            else:
                sections.append(f"Previous translated lines for reference only (do NOT repeat them):\n{ctx}")
        numbered = "\n".join(f"{i}. {sanitize_line(b)}" for i, b in enumerate(src_bubbles, 1))
        sections.append(
            f"Translate these {n} {lang_name} comic speech bubbles "
            f"into natural English. Output ONLY the numbered English translations "
            f"(1. to {n}.) with no {lang_name} text or explanations:\n{numbered}"
        )
        return system_prompt, "\n\n".join(sections)

    # Single-bubble fallback prompt matching translateIndividually + buildSinglePrompt
    src_line = src_bubbles[0]
    system_prompt = (
        ""
        if is_hymt2
        else (
            f"Translate {lang_name} into natural English. "
            "Output only the English translation."
        )
    )
    eff_prev = prev_lines if prev_lines else []
    sanitized = sanitize_line(src_line)

    if is_hymt2:
        if not eff_prev:
            user_prompt = (
                f"Translate the following {lang_name} text into natural English. "
                "Note that you should only output the translated result without any additional explanation:\n\n"
                + sanitized
            )
        else:
            ctx = "\n".join(f"- {sanitize_line(x)}" for x in eff_prev)
            user_prompt = (
                f"[Background Information]\n{ctx}\n\n"
                f"Please translate the following {lang_name} comic line into natural English, "
                "taking the provided background information into consideration. "
                "Only output the translated result without any additional explanation.\n\n"
                f"[Source Text]\n{sanitized}"
            )
        return system_prompt, user_prompt

    sections = []
    if eff_prev:
        ctx = "\n".join(f"- {sanitize_line(x)}" for x in eff_prev)
        sections.append(f"Previous translated lines for reference only (do NOT repeat them):\n{ctx}")
    sections.append(
        f"Translate this {lang_name} line into natural English. "
        f"Output ONLY the English translation, nothing else:\n{sanitized}"
    )
    return system_prompt, "\n\n".join(sections)


def build_remote_prompts(
    src_bubbles: list[str],
    prev_lines: list[str],
    src_lang: str = "ko",
    *,
    title: str = "",
    genres: list[str] | None = None,
    glossary: list[str] | None = None,
    prev_pairs: list[tuple[str, str]] | None = None,
    next_bubbles: list[str] | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) matching RemoteLLMTranslationEngine.swift."""
    lang_name = _resolve_lang_name(src_lang)
    guidance = REMOTE_LANG_GUIDANCE[src_lang]
    n = len(src_bubbles)

    sections: list[str] = []
    if title or genres:
        meta = f"Series: {sanitize_line(title)}" if title else "Series: Unknown"
        if genres:
            clean_genres = [sanitize_line(g) for g in genres[:5] if sanitize_line(g)]
            if clean_genres:
                meta += f" | Genres: {', '.join(clean_genres)}"
        sections.append(meta)
    if glossary:
        clean_g = [sanitize_line(g) for g in glossary[:10] if sanitize_line(g)]
        if clean_g:
            sections.append("Series Glossary (keep consistent):\n" + "\n".join(f"- {g}" for g in clean_g))
    if prev_pairs:
        ctx_lines = [f"- {sanitize_line(s)} => {sanitize_line(e)}" for s, e in prev_pairs[-10:] if s and e]
        if ctx_lines:
            sections.append("Recent dialogue for reference only (do NOT repeat):\n" + "\n".join(ctx_lines))
    elif prev_lines:
        ctx = "\n".join(f"- {sanitize_line(x)}" for x in prev_lines)
        sections.append(f"Previous translated lines for reference only (do NOT repeat them):\n{ctx}")

    if n > 1:
        system_prompt = (
            f"You are a senior {lang_name}-to-English comic/manga/manhwa localization translator. "
            "Translate speech bubbles into natural, idiomatic, concise English comic dialogue that fits inside speech bubbles. "
            f"{guidance} Silently repair minor OCR typos. "
            "Output ONLY the numbered English translations (1. to N.) matching the input count. "
            f"Never output {lang_name}, notes, explanations, or markdown asterisks around sound effects."
        )
        numbered = "\n".join(f"{i}. {sanitize_line(b)}" for i, b in enumerate(src_bubbles, 1))
        sections.append(
            f"Translate these {n} {lang_name} comic speech bubbles "
            f"into natural English (output ONLY 1. to {n}.):\n{numbered}"
        )
    else:
        src_line = src_bubbles[0]
        system_prompt = (
            f"You are a senior {lang_name}-to-English comic localization translator. "
            "Translate into natural, concise, uncensored English speech bubble dialogue preserving speaker direction and slang. "
            f"Output ONLY the English translation with no numbering, {lang_name} text, or explanations."
        )
        sections.append(
            f"Translate this {lang_name} comic speech bubble into natural English. "
            f"Output ONLY the English translation with no numbering or notes:\n{sanitize_line(src_line)}"
        )

    if next_bubbles:
        nxt_lines = [f"- {sanitize_line(x)}" for x in next_bubbles[:2] if sanitize_line(x)]
        if nxt_lines:
            sections.append(
                "Upcoming next bubbles (context ONLY — do NOT translate or merge their meaning into the current bubbles):\n"
                + "\n".join(nxt_lines)
            )

    return system_prompt, "\n\n".join(sections)


def format_target_text(en_targets: list[str]) -> str:
    if len(en_targets) == 1:
        return sanitize_line(en_targets[0])
    return "\n".join(f"{i}. {sanitize_line(t)}" for i, t in enumerate(en_targets, 1))


def build_v6_rich_prompts(
    src_bubbles: list[str],
    *,
    src_lang: str = "ko",
    title: str = "",
    genres: list[str] | None = None,
    glossary: list[str] | None = None,
    prev_pairs: list[tuple[str, str]] | None = None,
    next_bubbles: list[str] | None = None,
) -> tuple[str, str]:
    """Canonical Aidoku v6 rich-context prompt (used in SFT, DPO, Metal eval, and Swift)."""
    lang_name = _resolve_lang_name(src_lang)
    n = len(src_bubbles)
    if n > 1:
        sys_p = (
            f"You are a senior {lang_name}-to-English comic localization translator. "
            "Translate into natural, idiomatic, concise English speech bubble dialogue matching the series tone and story flow. "
            "Preserve exact speaker/subject direction, connect split sentences naturally, and silently repair OCR typos. "
            f"Output ONLY the numbered English translations (1. to {n}.) with no {lang_name} text or notes."
        )
    else:
        sys_p = (
            f"You are a senior {lang_name}-to-English comic localization translator. "
            "Translate into natural, idiomatic, concise English speech bubble dialogue matching the series tone and story flow. "
            f"Output ONLY the English translation with no {lang_name} text or notes."
        )

    sections: list[str] = []
    if title or genres:
        meta = f"Series: {sanitize_line(title)}" if title else "Series: Unknown"
        if genres:
            clean_genres = [sanitize_line(g) for g in genres[:5] if sanitize_line(g)]
            if clean_genres:
                meta += f" | Genres: {', '.join(clean_genres)}"
        sections.append(meta)
    if glossary:
        clean_g = [sanitize_line(g) for g in glossary[:10] if sanitize_line(g)]
        if clean_g:
            sections.append("Series Glossary (keep consistent):\n" + "\n".join(f"- {g}" for g in clean_g))
    if prev_pairs:
        ctx_lines = [f"- {sanitize_line(s)} => {sanitize_line(e)}" for s, e in prev_pairs[-10:] if s and e]
        if ctx_lines:
            sections.append("Recent dialogue for reference only (do NOT repeat):\n" + "\n".join(ctx_lines))

    if n > 1:
        numbered = "\n".join(f"{i}. {sanitize_line(b)}" for i, b in enumerate(src_bubbles, 1))
        sections.append(
            f"Translate these {n} {lang_name} comic speech bubbles into natural English "
            f"(output ONLY 1. to {n}.):\n{numbered}"
        )
    else:
        sections.append(
            f"Translate this {lang_name} comic speech bubble into natural English "
            f"(output ONLY the English line):\n{sanitize_line(src_bubbles[0])}"
        )

    if next_bubbles:
        nxt_lines = [f"- {sanitize_line(x)}" for x in next_bubbles[:2] if sanitize_line(x)]
        if nxt_lines:
            sections.append(
                "Upcoming next bubbles (context ONLY — do NOT translate or merge their meaning into the current bubbles):\n"
                + "\n".join(nxt_lines)
            )

    return sys_p, "\n\n".join(sections)


def build_v6_editor_prompts(
    src_bubbles: list[str],
    draft_en: list[str],
    *,
    src_lang: str = "ko",
    title: str = "",
    genres: list[str] | None = None,
    glossary: list[str] | None = None,
    prev_pairs: list[tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Canonical Aidoku v6 Pass-2 scene localization editor prompt."""
    lang_name = _resolve_lang_name(src_lang)
    n = len(src_bubbles)
    sys_p = (
        f"You are a senior {lang_name}-to-English comic localization editor. "
        "Polish the draft English dialogue against the original speech bubbles and story context into official comic release quality. "
        "Fix literal phrasing, split sentences across bubbles, omitted subjects/pronouns/gender, OCR typos, and tone mismatches; "
        "keep accurate natural lines intact. "
        f"Output ONLY the final numbered English lines (1. to {n}.) with exact 1-to-1 count and zero notes."
    )
    sections: list[str] = []
    if title or genres:
        meta = f"Series: {sanitize_line(title)}" if title else "Series: Unknown"
        if genres:
            clean_genres = [sanitize_line(g) for g in genres[:5] if sanitize_line(g)]
            if clean_genres:
                meta += f" | Genres: {', '.join(clean_genres)}"
        sections.append(meta)
    if glossary:
        clean_g = [sanitize_line(g) for g in glossary[:10] if sanitize_line(g)]
        if clean_g:
            sections.append("Series Glossary:\n" + "\n".join(f"- {g}" for g in clean_g))
    if prev_pairs:
        ctx_lines = [f"- {sanitize_line(s)} => {sanitize_line(e)}" for s, e in prev_pairs[-6:] if s and e]
        if ctx_lines:
            sections.append("Prior scene context (do NOT repeat):\n" + "\n".join(ctx_lines))

    paired = "\n".join(
        f"{i}. {lang_name}: {sanitize_line(s)}\n   Draft: {sanitize_line(d)}"
        for i, (s, d) in enumerate(zip(src_bubbles, draft_en), 1)
    )
    sections.append(f"Polish these {n} bubbles into official-quality English (output ONLY 1. to {n}.):\n{paired}")
    return sys_p, "\n\n".join(sections)


def render_chat_pair(
    arch: str,
    src_bubbles: list[str] | None = None,
    prev_lines: list[str] | None = None,
    en_targets: list[str] | None = None,
    *,
    src_lang: str = "ko",
    ko_bubbles: list[str] | None = None,
    task: str = "standard",
    title: str = "",
    genres: list[str] | None = None,
    glossary: list[str] | None = None,
    prev_pairs: list[tuple[str, str]] | None = None,
    next_bubbles: list[str] | None = None,
    draft_en: list[str] | None = None,
) -> tuple[str, str]:
    """
    Render exact (prompt_text, completion_with_eos) matching:
    - exaone4:     LlamaCPPModelManager.swift lines 965-973 + HF chat template
    - hymt2:       LlamaCPPModelManager.swift lines 978-987 + HF chat template
    - qwen3_local: Qwen3 non-thinking ChatML using local LlamaCPPTranslationEngine prompt
    - qwen3:       Qwen3 non-thinking ChatML (Ollama think=false)
    - gemma4_local: Gemma 4 turn format supporting standard, v6 rich, and v6 Pass-2 editor tasks
    """
    bubbles = src_bubbles if src_bubbles is not None else ko_bubbles
    if bubbles is None:
        raise ValueError("Either src_bubbles or ko_bubbles must be provided")
    prev = prev_lines or []

    if task == "rich":
        sys_p, usr_p = build_v6_rich_prompts(
            bubbles,
            src_lang=src_lang,
            title=title,
            genres=genres,
            glossary=glossary,
            prev_pairs=prev_pairs,
            next_bubbles=next_bubbles,
        )
    elif task == "editor":
        if not draft_en or len(draft_en) != len(bubbles):
            raise ValueError("task='editor' requires draft_en with same length as src_bubbles")
        sys_p, usr_p = build_v6_editor_prompts(
            bubbles,
            draft_en,
            src_lang=src_lang,
            title=title,
            genres=genres,
            glossary=glossary,
            prev_pairs=prev_pairs,
        )
    elif arch in (
        "exaone4",
        "hymt2",
        "qwen3_local",
        "qwen3_2507_local",
        "qwen35_local",
        "gemma4_local",
        "gemma3_local",
        "translategemma_native",
    ):
        sys_p, usr_p = build_local_prompts(bubbles, prev, arch, src_lang=src_lang)
    elif arch == "qwen3":
        sys_p, usr_p = build_remote_prompts(bubbles, prev, src_lang=src_lang)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    ans = format_target_text(en_targets) if en_targets is not None else ""

    if arch == "gemma4_local":
        if sys_p:
            prompt = (
                f"<|turn>system\n{sys_p}<turn|>\n"
                f"<|turn>user\n{usr_p}<turn|>\n"
                "<|turn>model\n"
            )
        else:
            prompt = (
                f"<|turn>user\n{usr_p}<turn|>\n"
                "<|turn>model\n"
            )
        completion = f"{ans}<turn|>\n" if en_targets is not None else ""
        return prompt, completion

    if arch in ("gemma3_local", "translategemma_native"):
        body = f"{sys_p}\n\n{usr_p}" if sys_p else usr_p
        prompt = f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"
        completion = f"{ans}<end_of_turn>\n" if en_targets is not None else ""
        return prompt, completion

    if arch == "exaone4":
        if sys_p:
            prompt = (
                f"[|system|]\n{sys_p}[|endofturn|]\n"
                f"[|user|]\n{usr_p}[|endofturn|]\n"
                "[|assistant|]\n<think>\n\n</think>\n\n"
            )
        else:
            prompt = (
                f"[|user|]\n{usr_p}[|endofturn|]\n"
                "[|assistant|]\n<think>\n\n</think>\n\n"
            )
        completion = f"{ans}[|endofturn|]\n" if en_targets is not None else ""
        return prompt, completion

    if arch == "hymt2":
        if sys_p:
            prompt = f"{HY_BOS}{sys_p}{HY_SYS_SEP}{HY_USER}{usr_p}{HY_ASSISTANT}"
        else:
            prompt = f"{HY_BOS}{HY_USER}{usr_p}{HY_ASSISTANT}"
        completion = f"{ans}{HY_EOS}" if en_targets is not None else ""
        return prompt, completion

    # qwen3 / qwen3_local / qwen35_local (think=False tags) vs qwen3_2507_local (pure ChatML)
    if arch == "qwen3_2507_local":
        prompt = (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            f"<|im_start|>user\n{usr_p}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    else:
        prompt = (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            f"<|im_start|>user\n{usr_p}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    completion = f"{ans}<|im_end|>\n" if en_targets is not None else ""
    return prompt, completion


def strip_reasoning_and_stops(raw: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"</think>", "", cleaned, flags=re.I)
    cleaned = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", cleaned, flags=re.I)
    cleaned = re.sub(r"<\|channel>thought.*$", "", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"```(?:[a-z]+)?", "", cleaned, flags=re.I).replace("```", "")
    for tok in (
        "[|endofturn|]",
        "<|im_end|>",
        "<|endoftext|>",
        "<|eos|>",
        "<turn|>",
        "<end_of_turn>",
        "<eos>",
        HY_EOS,
        HY_EOT,
        HY_END_SENT,
        HY_BOS,
        HY_ASSISTANT,
    ):
        cleaned = cleaned.replace(tok, "")
    cleaned = cleaned.strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"') and '"' not in cleaned[1:-1])
        or (cleaned.startswith("'") and cleaned.endswith("'") and "'" not in cleaned[1:-1])
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


_NUMBERED_LINE_RE = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[\.\)\:])\s*(.+)$")
_LEADING_NUM_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[\.\)\:])\s+")


def parse_batch_response(raw: str, expected_count: int) -> list[str] | None:
    """Exact port of LlamaCPPTranslationEngine.parseBatchResponse."""
    if expected_count <= 0:
        return []
    cleaned = strip_reasoning_and_stops(raw)
    if not cleaned:
        return None
    if cleaned.startswith("["):
        try:
            decoded = json.loads(cleaned)
            if isinstance(decoded, list) and len(decoded) == expected_count:
                norm = [strip_reasoning_and_stops(str(x)) for x in decoded]
                if all(norm):
                    return norm
        except Exception:
            pass

    items_by_idx: dict[int, str] = {}
    active_idx: int | None = None
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _NUMBERED_LINE_RE.match(line)
        if m:
            idx = int(m.group(1) or m.group(2))
            body = m.group(3).strip()
            if idx < 1 or idx > expected_count or idx in items_by_idx:
                return None
            items_by_idx[idx] = body
            active_idx = idx
        elif active_idx is not None and active_idx in items_by_idx:
            existing = items_by_idx[active_idx]
            items_by_idx[active_idx] = line if not existing else f"{existing} {line}"

    if len(items_by_idx) != expected_count:
        return None

    ordered: list[str] = []
    for idx in range(1, expected_count + 1):
        val = strip_reasoning_and_stops(items_by_idx[idx])
        if not val:
            return None
        ordered.append(val)
    return ordered


def clean_single_response(raw: str) -> str:
    cleaned = strip_reasoning_and_stops(raw)
    cleaned = _LEADING_NUM_RE.sub("", cleaned).strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"') and '"' not in cleaned[1:-1])
        or (cleaned.startswith("'") and cleaned.endswith("'") and "'" not in cleaned[1:-1])
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned
