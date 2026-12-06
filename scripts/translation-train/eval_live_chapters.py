#!/usr/bin/env python3
"""
Aidoku Live Chapter Evaluator & Version Comparison Runner.

Reads live translation telemetry collected by `serve_gguf.py` (`/Users/pqi-mbp/aidoku-translation-train/live_logs/events.jsonl`),
runs:
  1. Deterministic Gate 0 checks (source leaks, empty outputs, <think>/markdown leaks, OCR watermark/gibberish hints,
     plus implicit/explicit user signals: flags, retranslates, engine switches).
  2. Resumable Shadow Teacher Audit via local Ollama (`gemma4:26b` by default) separating `ocr_garbage` from genuine
     model errors (`mistranslation`, `pronoun_or_context`, `minor_awkward`) and generating clean fixes.
  3. Optional side-by-side replay of candidate local GGUF models (`--compare-gguf label:path.gguf`) through `llama-server`
     under exact Aidoku iOS greedy decoding (`eval_gguf_metal.py` parity).

Outputs:
  - `report.html`            : interactive per-chapter scorecard + worst/flagged bubble diffs
  - `summary.json`           : structured chapter & overall metrics
  - `dpo_candidates.jsonl`   : `(prompt, chosen, rejected)` preference candidates from genuine model errors
  - `live_eval_dataset.jsonl`: `blind_exam`-compatible rows ready for `eval_gguf_metal.py`
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import fcntl
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from aidoku_prompts import clean_single_response, parse_batch_response, render_chat_pair

DEFAULT_LOGS_JSONL = Path("/Users/pqi-mbp/aidoku-translation-train/live_logs/events.jsonl")
DEFAULT_CACHE_JSONL = Path("/Users/pqi-mbp/aidoku-translation-train/live_logs/teacher_audit_cache.jsonl")
DEFAULT_STATE_JSON = Path("/Users/pqi-mbp/aidoku-translation-train/live_logs/eval_state.json")
DEFAULT_LOCK_FILE = Path("/Users/pqi-mbp/aidoku-translation-train/live_logs/.eval.lock")
DEFAULT_REPORTS_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/reports")
DEFAULT_LATEST_DIR = DEFAULT_REPORTS_DIR / "live_eval_latest"
DEFAULT_LLAMA_SERVER = Path("/Users/pqi-mbp/aidoku-translation-train/tools/llama-b12887/llama-server")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_TEACHER_MODEL = "gemma4:26b"
RETRAIN_DPO_THRESHOLD = 150
RETRAIN_SERIES_THRESHOLD = 3

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F]")
KANA_CJK_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
ES_DIACRITIC_LEAK_RE = re.compile(r"[¿¡ñÑ]")
THINK_OR_MD_RE = re.compile(r"(</?think>|\*\*|```)")
WATERMARK_HINT_RE = re.compile(
    r"(toontop|toonily|manhwa18|newtoki|뉴토끼|블랙툰|구글\s*검색|templescan|olympusscan|"
    r"yugenmangas|discord\.gg|https?://|www\.|\.com\b|\.io\b)",
    re.I,
)
STOP_SEQS = ["<|im_end|>", "<|endoftext|>", "[|endofturn|>"]

TEACHER_SYSTEM_PROMPT = (
    "You are a senior bilingual comic/manhwa localization reviewer auditing live on-device speech-bubble translations.\n"
    "You receive consecutive bubbles from ONE comic page in reading order, along with optional prior translated lines.\n"
    "Each bubble has `id`, `src_lang`, `src` (OCR text sent to the model), and `model_en` (the on-device translation).\n"
    "For EACH bubble, classify it with ONE verdict:\n"
    "- \"good\": accurate, natural English comic dialogue fitting the bubble and context.\n"
    "- \"minor_awkward\": meaning is correct, but wording is stiff, overly literal, or casing/punctuation is slightly off.\n"
    "- \"mistranslation\": wrong meaning, missing clause, hallucinated content, or untranslated source text.\n"
    "- \"pronoun_or_context\": wrong speaker pronoun (I/you/he/she), honorific/register mismatch, or breaks continuity with prior lines.\n"
    "- \"ocr_garbage\": the `src` OCR itself is garbled gibberish, broken cursive, or a scanlation watermark (NOT a model fault).\n"
    "Rules:\n"
    "1. Reply ONLY with a valid JSON array with one object per input bubble in the exact same order:\n"
    "   [{\"id\": 1, \"verdict\": \"good\", \"better_en\": \"\", \"reason\": \"\"}, ...]\n"
    "2. If verdict is \"good\" or \"ocr_garbage\", set \"better_en\" to \"\".\n"
    "3. Otherwise provide a concise, natural, uncensored English comic bubble line in \"better_en\" (no markdown, no notes) and a short 1-sentence \"reason\"."
)


def norm_comp(text: str) -> str:
    kept = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())


def is_leaked(output: str, original: str, src_lang: str) -> bool:
    s = (output or "").strip()
    if not s:
        return True
    lang = (src_lang or "").lower()
    if lang.startswith("ko") and HANGUL_RE.search(s):
        return True
    if (lang.startswith("ja") or lang.startswith("zh")) and KANA_CJK_RE.search(s):
        return True
    if lang.startswith("es"):
        if ES_DIACRITIC_LEAK_RE.search(s):
            return True
        no, norg = norm_comp(s), norm_comp(original)
        if no and no == norg:
            words = no.split()
            letters = sum(1 for c in no if c.isalpha())
            if len(words) >= 2 and letters >= 10:
                return True
    return False


def has_ocr_warning(raw_ocr: str) -> bool:
    s = (raw_ocr or "").strip()
    if not s:
        return True
    if WATERMARK_HINT_RE.search(s):
        return True
    bad_syms = sum(1 for ch in s if ch in "®©™■□◆◇★☆|")
    return bad_syms >= 2


def parse_events(logs_jsonl: Path, chapter_filter: str | None, since: str | None) -> list[dict[str, Any]]:
    if not logs_jsonl.is_file():
        return []
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    with logs_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            ev_id = rec.get("eventId")
            if isinstance(ev_id, str) and ev_id:
                if ev_id in seen:
                    continue
                seen.add(ev_id)
            ts = str(rec.get("timestamp") or rec.get("receivedAt") or "")
            if since and ts and ts < since:
                continue
            if chapter_filter:
                meta = rec.get("metadata") or {}
                hay = f"{rec.get('chapterKey', '')} {meta.get('mangaTitle', '')} {meta.get('chapterTitle', '')}".lower()
                if chapter_filter.lower() not in hay:
                    continue
            events.append(rec)
    return events


def load_teacher_cache(cache_path: Path) -> dict[str, list[dict[str, Any]]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    if not cache_path.is_file():
        return cache
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                key = rec.get("cacheKey")
                items = rec.get("judgments")
                if isinstance(key, str) and isinstance(items, list):
                    cache[key] = items
            except json.JSONDecodeError:
                continue
    return cache


def append_teacher_cache(cache_path: Path, cache_key: str, judgments: list[dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cacheKey": cache_key, "judgments": judgments}, ensure_ascii=False) + "\n")


def extract_json_array(raw: str) -> list[dict[str, Any]] | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    return [x for x in parsed if isinstance(x, dict)]


def audit_page_with_teacher(
    ollama_url: str,
    model: str,
    page_event: dict[str, Any],
) -> list[dict[str, Any]] | None:
    bubbles = page_event.get("bubbles") or []
    if not bubbles:
        return []
    prev_lines = page_event.get("previousBubbles") or []
    payload_bubbles = [
        {
            "id": idx + 1,
            "src_lang": b.get("sourceLanguage") or page_event.get("sourceLanguage") or "ko",
            "src": b.get("normalizedText") or b.get("rawOCRText") or "",
            "model_en": b.get("translatedText") or "",
        }
        for idx, b in enumerate(bubbles)
    ]
    user_msg = json.dumps(
        {
            "previous_translated_lines": prev_lines[-5:],
            "bubbles": payload_bubbles,
        },
        ensure_ascii=False,
        indent=2,
    )
    req_body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": max(512, 140 * len(bubbles))},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY_OPENER.open(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str((data.get("message") or {}).get("content") or "")
    parsed = extract_json_array(content)
    if not parsed or len(parsed) != len(bubbles):
        return None
    normalized: list[dict[str, Any]] = []
    valid_verdicts = {"good", "minor_awkward", "mistranslation", "pronoun_or_context", "ocr_garbage"}
    for idx, item in enumerate(parsed):
        verdict = str(item.get("verdict") or "good").strip().lower()
        if verdict not in valid_verdicts:
            verdict = "minor_awkward"
        normalized.append(
            {
                "id": idx + 1,
                "verdict": verdict,
                "better_en": str(item.get("better_en") or "").strip(),
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    return normalized


def parse_compare_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split(":", 2)
    if len(parts) == 3:
        label, arch, path_str = parts
    elif len(parts) == 2:
        label, path_str = parts
        lower_name = Path(path_str).name.lower()
        if "3.5" in lower_name or "35" in lower_name or "v3" in lower_name:
            arch = "qwen35_local"
        elif "exaone" in lower_name:
            arch = "exaone4"
        elif "hy-mt" in lower_name or "hymt" in lower_name:
            arch = "hymt2"
        else:
            arch = "qwen3_local"
    else:
        path_str = parts[0]
        label = Path(path_str).stem
        arch = "qwen35_local" if ("3.5" in label.lower() or "v3" in label.lower()) else "qwen3_local"
    return label, arch, Path(path_str)


def query_llama_server(port: int, prompt: str, max_tokens: int) -> tuple[str, int]:
    t0 = time.time()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(
            {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": 0.0,
                "repeat_penalty": 1.0,
                "stop": STOP_SEQS,
                "cache_prompt": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY_OPENER.open(req, timeout=120) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt_ms = int(round((time.time() - t0) * 1000))
    return str(d.get("content") or "").strip(), dt_ms


def replay_gguf_on_pages(
    label: str,
    arch: str,
    gguf_path: Path,
    pages: list[dict[str, Any]],
    llama_server: Path,
    port: int,
) -> dict[str, Any]:
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")
    if not llama_server.is_file():
        raise FileNotFoundError(f"llama-server not found: {llama_server}")

    srv = subprocess.Popen(
        [
            str(llama_server),
            "-m",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "2048",
            "-ngl",
            "99",
            "--log-disable",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    outputs_by_event: dict[str, list[str]] = {}
    fallbacks = 0
    leaks = 0
    total_bubbles = 0
    total_ms = 0
    try:
        for _ in range(90):
            try:
                if _NO_PROXY_OPENER.open(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"llama-server failed to start for {gguf_path}")

        warm_p, _ = render_chat_pair(arch, src_bubbles=["안녕"], src_lang="ko")
        query_llama_server(port, warm_p, 32)

        for ev in pages:
            src_lang_raw = str(ev.get("sourceLanguage") or "ko").lower()
            src_lang = "es" if src_lang_raw.startswith("es") else "ko"
            bubbles = ev.get("bubbles") or []
            src_texts = [str(b.get("normalizedText") or b.get("rawOCRText") or "") for b in bubbles]
            prev = list(ev.get("previousBubbles") or [])[-5:]
            page_preds: list[str] = []

            for start in range(0, len(src_texts), 5):
                chunk = src_texts[start : start + 5]
                prompt, _ = render_chat_pair(arch, src_bubbles=chunk, prev_lines=prev, src_lang=src_lang)
                raw, dt_ms = query_llama_server(port, prompt, max(128, 72 * len(chunk)))
                total_ms += dt_ms
                if len(chunk) > 1:
                    parsed = parse_batch_response(raw, len(chunk))
                    if parsed is None:
                        fallbacks += 1
                        parsed = []
                        sub_prev = list(prev)
                        for line in chunk:
                            sp, _ = render_chat_pair(arch, src_bubbles=[line], prev_lines=sub_prev, src_lang=src_lang)
                            sraw, sdt = query_llama_server(port, sp, 128)
                            total_ms += sdt
                            cleaned = clean_single_response(sraw)
                            parsed.append(cleaned)
                            if not is_leaked(cleaned, line, src_lang):
                                sub_prev = (sub_prev + [cleaned])[-5:]
                else:
                    parsed = [clean_single_response(raw)]

                for src_line, pred in zip(chunk, parsed):
                    total_bubbles += 1
                    if is_leaked(pred, src_line, src_lang):
                        leaks += 1
                    page_preds.append(pred)
                prev = (prev + [p for s_l, p in zip(chunk, parsed) if not is_leaked(p, s_l, src_lang)])[-5:]

            outputs_by_event[str(ev.get("eventId") or "")] = page_preds
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()

    return {
        "label": label,
        "arch": arch,
        "gguf": str(gguf_path),
        "totalBubbles": total_bubbles,
        "leaks": leaks,
        "leakRate": round(100.0 * leaks / max(1, total_bubbles), 2),
        "batchFallbacks": fallbacks,
        "avgMsPerPage": round(total_ms / max(1, len(pages)), 1),
        "outputsByEvent": outputs_by_event,
    }


def render_html_report(
    summary: dict[str, Any],
    chapter_rows: list[dict[str, Any]],
    issue_items: list[dict[str, Any]],
    compare_labels: list[str],
) -> str:
    def esc(x: Any) -> str:
        return html.escape(str(x or ""))

    chapter_trs = []
    for ch in chapter_rows:
        pass_pct = f"{ch['teacherPassRate']:.1f}%" if ch.get("teacherAuditedBubbles", 0) > 0 else "—"
        chapter_trs.append(
            "<tr>"
            f"<td><strong>{esc(ch['mangaTitle'])}</strong><br><span class='muted'>{esc(ch['chapterLabel'])}</span></td>"
            f"<td><code>{esc(ch['engineId'])}</code></td>"
            f"<td>{esc(ch['sourceLanguage'])}</td>"
            f"<td>{ch['pages']} / {ch['bubbles']}</td>"
            f"<td>{ch['avgLatencyMs']:.0f} ms</td>"
            f"<td class='{'bad' if ch['leaks'] else 'ok'}'>{ch['leaks']}</td>"
            f"<td class='{'warn' if ch['userSignals'] else ''}'>{ch['userSignals']}</td>"
            f"<td>{pass_pct}</td>"
            f"<td class='{'bad' if ch['modelErrors'] else 'ok'}'>{ch['modelErrors']}</td>"
            f"<td class='{'warn' if ch['ocrBugs'] else ''}'>{ch['ocrBugs']}</td>"
            "</tr>"
        )

    compare_ths = "".join(f"<th>{esc(lbl)}</th>" for lbl in compare_labels)
    issue_trs = []
    for item in issue_items[:300]:
        badge_cls = {
            "mistranslation": "badge-bad",
            "pronoun_or_context": "badge-bad",
            "ocr_garbage": "badge-ocr",
            "minor_awkward": "badge-warn",
            "leaked": "badge-bad",
            "flagged": "badge-flag",
        }.get(item["category"], "badge-warn")
        cmp_tds = "".join(f"<td>{esc(item.get('comparisons', {}).get(lbl, ''))}</td>" for lbl in compare_labels)
        issue_trs.append(
            "<tr>"
            f"<td><span class='badge {badge_cls}'>{esc(item['category'])}</span>"
            f"<div class='muted'>{esc(item['mangaTitle'])} · p.{esc(item['pageIndex'])}</div></td>"
            f"<td><div>{esc(item['normalizedText'])}</div>"
            + (f"<div class='muted'>OCR: {esc(item['rawOCRText'])}</div>" if item["rawOCRText"] != item["normalizedText"] else "")
            + "</td>"
            f"<td>{esc(item['modelText'])}</td>"
            f"<td>{esc(item.get('teacherBetter', ''))}"
            + (f"<div class='muted'>{esc(item.get('reason', ''))}</div>" if item.get("reason") else "")
            + "</td>"
            f"{cmp_tds}"
            "</tr>"
        )

    compare_summary_html = ""
    if summary.get("comparisons"):
        cards = []
        for c in summary["comparisons"]:
            cards.append(
                f"<div class='card'><div class='muted'>{esc(c['label'])} ({esc(c['arch'])})</div>"
                f"<div class='metric'>{c['leakRate']}% leaks · {c['batchFallbacks']} fallbacks · {c['avgMsPerPage']} ms/pg</div></div>"
            )
        compare_summary_html = "<h2>Candidate GGUF Replay (Exact iOS Metal Greedy)</h2><div class='grid'>" + "".join(cards) + "</div>"

    readiness = summary.get("readiness") or {}
    readiness_cls = {
        "ready": "banner-ready",
        "ocr_action": "banner-warn",
        "collecting": "banner-info",
    }.get(readiness.get("status", "collecting"), "banner-info")
    readiness_html = (
        f"<div class='banner {readiness_cls}'>"
        f"<strong>{esc(readiness.get('headline', 'Auto-Eval Active'))}</strong>"
        f"<div class='muted' style='margin-top:4px;color:#c9d1d9;'>{esc(readiness.get('detail', ''))}</div>"
        "</div>"
        if readiness
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aidoku Live Translation Evaluation</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f1117; color: #e6edf3; margin: 24px; line-height: 1.45; }}
  h1, h2 {{ margin-top: 24px; }}
  .banner {{ border-radius: 10px; padding: 14px 16px; margin: 16px 0; border: 1px solid #30363d; }}
  .banner-ready {{ background: #12261e; border-color: #2ea043; }}
  .banner-warn {{ background: #2b2111; border-color: #d29922; }}
  .banner-info {{ background: #151d2a; border-color: #388bfd; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin: 16px 0; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .metric {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .muted {{ color: #8b949e; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; background: #161b22; border-radius: 8px; overflow: hidden; }}
  th, td {{ border-bottom: 1px solid #262c36; padding: 9px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #1c2128; color: #9ecbff; font-weight: 600; }}
  code {{ background: #21262d; padding: 2px 5px; border-radius: 4px; font-size: 11px; }}
  .ok {{ color: #3fb950; }}
  .warn {{ color: #d29922; }}
  .bad {{ color: #f85149; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-bad {{ background: #5a1e22; color: #ff7b72; }}
  .badge-ocr {{ background: #4a3512; color: #f2cc60; }}
  .badge-warn {{ background: #2b313a; color: #c9d1d9; }}
  .badge-flag {{ background: #1f3d5a; color: #79c0ff; }}
</style>
</head>
<body>
  <h1>Aidoku Live Chapter Evaluation Report</h1>
  <div class="muted">Generated {esc(summary['generatedAt'])} · Source: {esc(summary['logsPath'])} · Teacher: {esc(summary['teacherModel'] or 'disabled')}</div>
  {readiness_html}

  <div class="grid">
    <div class="card"><div class="muted">Chapters / Pages</div><div class="metric">{summary['chapters']} / {summary['pages']}</div></div>
    <div class="card"><div class="muted">Bubbles Evaluated</div><div class="metric">{summary['bubbles']}</div></div>
    <div class="card"><div class="muted">Source Leaks</div><div class="metric {'bad' if summary['leaks'] else 'ok'}">{summary['leaks']} ({summary['leakRate']}%)</div></div>
    <div class="card"><div class="muted">User Flags / Retries</div><div class="metric">{summary['userSignals']}</div></div>
    <div class="card"><div class="muted">Model Errors (Teacher)</div><div class="metric {'bad' if summary['modelErrors'] else 'ok'}">{summary['modelErrors']}</div></div>
    <div class="card"><div class="muted">OCR Bugs (Gate 0)</div><div class="metric {'warn' if summary['ocrBugs'] else 'ok'}">{summary['ocrBugs']}</div></div>
    <div class="card"><div class="muted">DPO / Eval Candidates</div><div class="metric">{summary['dpoCandidates']}</div></div>
  </div>

  {compare_summary_html}

  <h2>Per-Chapter Scorecard</h2>
  <table>
    <thead>
      <tr>
        <th>Chapter</th><th>Engine</th><th>Lang</th><th>Pages / Bubbles</th>
        <th>Avg Latency</th><th>Leaks</th><th>Flags / Retries</th>
        <th>Teacher Good %</th><th>Model Errors</th><th>OCR Bugs</th>
      </tr>
    </thead>
    <tbody>
      {"".join(chapter_trs) or "<tr><td colspan='10' class='muted'>No chapter translations logged yet.</td></tr>"}
    </tbody>
  </table>

  <h2>Priority Issues &amp; Flagged Bubbles (Top {min(len(issue_trs), 300)} of {len(issue_items)})</h2>
  <table>
    <thead>
      <tr>
        <th>Issue / Location</th><th>Source OCR</th><th>Logged Translation</th><th>Teacher Fix / Reason</th>{compare_ths}
      </tr>
    </thead>
    <tbody>
      {"".join(issue_trs) or "<tr><td colspan='4' class='ok'>No leaks, flags, or model errors detected!</td></tr>"}
    </tbody>
  </table>
</body>
</html>
"""


def check_ollama_model_ready(ollama_url: str, model: str) -> bool:
    try:
        with _NO_PROXY_OPENER.open(f"{ollama_url.rstrip('/')}/api/tags", timeout=3) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
        names = {str(m.get("name") or "") for m in data.get("models") or []}
        return model in names or f"{model}:latest" in names
    except Exception:
        return False


def compute_retrain_readiness(
    dpo_candidates: list[dict[str, Any]],
    chapter_rows: list[dict[str, Any]],
    tot_ocr_bugs: int,
    tot_bubbles: int,
) -> dict[str, Any]:
    unique_series = len({row.get("mangaTitle") or row.get("chapterKey") for row in chapter_rows})
    dpo_count = len(dpo_candidates)
    ocr_rate = (100.0 * tot_ocr_bugs / max(1, tot_bubbles)) if tot_bubbles else 0.0

    if tot_bubbles == 0:
        return {
            "status": "collecting",
            "readyForRetrain": False,
            "headline": "Automated Evaluator Active — Waiting for Synced Chapters",
            "detail": "Read chapters in Aidoku with translation on; logs sync automatically over Tailscale or Home Wi-Fi and are graded here within ~2 minutes.",
            "dpoCount": 0,
            "dpoTarget": RETRAIN_DPO_THRESHOLD,
            "uniqueSeries": 0,
            "seriesTarget": RETRAIN_SERIES_THRESHOLD,
        }

    if tot_ocr_bugs >= 10 and ocr_rate >= 5.0:
        return {
            "status": "ocr_action",
            "readyForRetrain": False,
            "headline": f"Gate 0 Action Needed: {tot_ocr_bugs} OCR / Filter Issues ({ocr_rate:.1f}%)",
            "detail": "Fix OCR/watermark/normalization bugs in Swift before spending GPU hours retraining. Model error candidates are still being collected in parallel.",
            "dpoCount": dpo_count,
            "dpoTarget": RETRAIN_DPO_THRESHOLD,
            "uniqueSeries": unique_series,
            "seriesTarget": RETRAIN_SERIES_THRESHOLD,
        }

    if dpo_count >= RETRAIN_DPO_THRESHOLD and unique_series >= RETRAIN_SERIES_THRESHOLD:
        return {
            "status": "ready",
            "readyForRetrain": True,
            "headline": f"Ready for vNext Improvement ({dpo_count} verified DPO/eval fixes across {unique_series} series)",
            "detail": "Accumulated enough high-signal production corrections for a targeted DPO/SFT refresh and eval_gguf_metal.py bake-off against v3.",
            "dpoCount": dpo_count,
            "dpoTarget": RETRAIN_DPO_THRESHOLD,
            "uniqueSeries": unique_series,
            "seriesTarget": RETRAIN_SERIES_THRESHOLD,
        }

    return {
        "status": "collecting",
        "readyForRetrain": False,
        "headline": f"Auto-Monitoring Live Chapters ({dpo_count} / {RETRAIN_DPO_THRESHOLD} DPO fixes · {unique_series} / {RETRAIN_SERIES_THRESHOLD} series)",
        "detail": "New chapters are automatically audited by gemma4:26b as they sync. Once thresholds are reached, you'll have a high-signal dataset for v4.",
        "dpoCount": dpo_count,
        "dpoTarget": RETRAIN_DPO_THRESHOLD,
        "uniqueSeries": unique_series,
        "seriesTarget": RETRAIN_SERIES_THRESHOLD,
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def install_launch_agent(
    logs_jsonl: Path,
    cache_jsonl: Path,
    latest_dir: Path,
    teacher_model: str,
    ollama_url: str,
    python_exe: str,
) -> None:
    plist_dir = Path.home() / "Library" / "LaunchAgents"
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path = plist_dir / "com.pqi.aidoku-live-eval.plist"
    script_path = Path(__file__).resolve()
    log_path = logs_jsonl.parent.parent / "logs" / "live-eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not logs_jsonl.exists():
        logs_jsonl.touch()

    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.pqi.aidoku-live-eval</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_exe}</string>
        <string>{script_path}</string>
        <string>--auto</string>
        <string>--logs-jsonl</string>
        <string>{logs_jsonl}</string>
        <string>--cache-jsonl</string>
        <string>{cache_jsonl}</string>
        <string>--out-dir</string>
        <string>{latest_dir}</string>
        <string>--teacher-model</string>
        <string>{teacher_model}</string>
        <string>--ollama-url</string>
        <string>{ollama_url}</string>
    </array>
    <key>WatchPaths</key>
    <array>
        <string>{logs_jsonl}</string>
    </array>
    <key>StartInterval</key>
    <integer>1800</integer>
    <key>ThrottleInterval</key>
    <integer>120</integer>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_path}</string>
    <key>StandardErrorPath</key>
    <string>{log_path}</string>
</dict>
</plist>
"""
    plist_path.write_text(plist, encoding="utf-8")
    uid = os.getuid()
    domain = f"gui/{uid}"
    service = f"{domain}/com.pqi.aidoku-live-eval"
    os.system(f"launchctl bootout '{service}' 2>/dev/null || launchctl unload '{plist_path}' 2>/dev/null || true")
    rc = os.system(f"launchctl bootstrap '{domain}' '{plist_path}' 2>/dev/null")
    if rc != 0:
        os.system(f"launchctl kickstart -k '{service}' 2>/dev/null || launchctl load -w '{plist_path}'")
    print(f"Installed & started LaunchAgent: {plist_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate live Aidoku chapter translations and compare GGUF versions.")
    ap.add_argument("--logs-jsonl", type=Path, default=DEFAULT_LOGS_JSONL)
    ap.add_argument("--cache-jsonl", type=Path, default=DEFAULT_CACHE_JSONL)
    ap.add_argument("--state-json", type=Path, default=DEFAULT_STATE_JSON)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--chapter", default=None, help="Filter chapters containing this substring.")
    ap.add_argument("--since", default=None, help="Only include events with ISO timestamp >= SINCE.")
    ap.add_argument("--flagged-only", action="store_true", help="Only audit pages with flags/retranslates/switches.")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    ap.add_argument("--no-teacher", action="store_true", help="Skip Ollama shadow teacher audit (Gate 0 checks only).")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="Automated incremental mode (file-locked, skips if unchanged, updates reports/live_eval_latest atomically).",
    )
    ap.add_argument("--install-launchd", action="store_true", help="Install & start com.pqi.aidoku-live-eval LaunchAgent.")
    ap.add_argument(
        "--compare-gguf",
        action="append",
        default=[],
        help="Replay logged pages on a local GGUF via llama-server (format: label:path.gguf or label:arch:path.gguf).",
    )
    ap.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--base-port", type=int, default=18090)
    args = ap.parse_args()

    if args.install_launchd:
        install_launch_agent(
            logs_jsonl=args.logs_jsonl,
            cache_jsonl=args.cache_jsonl,
            latest_dir=args.out_dir or DEFAULT_LATEST_DIR,
            teacher_model=args.teacher_model,
            ollama_url=args.ollama_url,
            python_exe=sys.executable,
        )
        return

    lock_handle = None
    if args.auto:
        lock_path = args.logs_jsonl.parent / ".eval.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = lock_path.open("w")
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[eval_live] Another automated eval run is already active; skipping.", flush=True)
            return

    try:
        _run_eval(args)
    finally:
        if lock_handle is not None:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            finally:
                lock_handle.close()


def _run_eval(args: argparse.Namespace) -> None:
    ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (DEFAULT_LATEST_DIR if args.auto else (DEFAULT_REPORTS_DIR / f"live_eval_{ts_tag}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    logs_stat = args.logs_jsonl.stat() if args.logs_jsonl.is_file() else None
    logs_size = logs_stat.st_size if logs_stat else 0
    logs_mtime = logs_stat.st_mtime if logs_stat else 0.0

    if args.auto and args.state_json.is_file() and (out_dir / "report.html").is_file():
        try:
            prev_state = json.loads(args.state_json.read_text(encoding="utf-8"))
            if (
                prev_state.get("logsSize") == logs_size
                and prev_state.get("logsMtime") == logs_mtime
                and prev_state.get("teacherComplete") is True
            ):
                print(f"[eval_live] Up to date (logsSize={logs_size}); skipping.", flush=True)
                return
        except Exception:
            pass

    events = parse_events(args.logs_jsonl, args.chapter, args.since)
    page_events = [e for e in events if e.get("kind") == "page_translation" and (e.get("bubbles") or [])]
    signal_events = [e for e in events if e.get("kind") in {"retranslate_page", "engine_switch", "language_override", "flag_issue"}]

    signals_by_chapter: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    flagged_pages: set[tuple[str, int | None]] = set()
    for sig in signal_events:
        ch_key = str(sig.get("chapterKey") or "")
        signals_by_chapter[ch_key].append(sig)
        flagged_pages.add((ch_key, sig.get("pageIndex")))

    if args.flagged_only:
        page_events = [
            ev
            for ev in page_events
            if (str(ev.get("chapterKey") or ""), ev.get("pageIndex")) in flagged_pages
            or str(ev.get("chapterKey") or "") in signals_by_chapter
        ]

    # Sort pages by chapter and page index
    page_events.sort(key=lambda e: (str(e.get("chapterKey") or ""), int(e.get("pageIndex") or 0), str(e.get("timestamp") or "")))

    teacher_cache = load_teacher_cache(args.cache_jsonl)
    teacher_results: dict[str, list[dict[str, Any]]] = {}
    teacher_enabled = not args.no_teacher
    teacher_complete = True

    if teacher_enabled and page_events:
        uncached = [ev for ev in page_events if f"{args.teacher_model}|{ev.get('eventId') or ''}" not in teacher_cache]
        ollama_ready = True if not uncached else check_ollama_model_ready(args.ollama_url, args.teacher_model)
        if uncached and not ollama_ready:
            print(f"[eval_live] Ollama/{args.teacher_model} not reachable; running Gate 0 checks and will retry teacher later.", flush=True)
            teacher_complete = False
        else:
            if uncached:
                print(f"[eval_live] Auditing {len(uncached)} new page(s) ({len(page_events)} total) with teacher={args.teacher_model}...", flush=True)
            for idx, ev in enumerate(page_events, 1):
                ev_id = str(ev.get("eventId") or f"idx-{idx}")
                ck = f"{args.teacher_model}|{ev_id}"
                if ck in teacher_cache:
                    teacher_results[ev_id] = teacher_cache[ck]
                    continue
                try:
                    judgments = audit_page_with_teacher(args.ollama_url, args.teacher_model, ev)
                    if judgments is not None:
                        teacher_results[ev_id] = judgments
                        append_teacher_cache(args.cache_jsonl, ck, judgments)
                    else:
                        teacher_complete = False
                except Exception as exc:
                    print(f"[eval_live] Warning: teacher failed on page {idx}/{len(page_events)}: {exc}", flush=True)
                    teacher_complete = False

    # Optional candidate GGUF replays
    compare_runs: list[dict[str, Any]] = []
    for idx, spec in enumerate(args.compare_gguf):
        label, arch, gguf_path = parse_compare_spec(spec)
        print(f"[eval_live] Replaying {len(page_events)} pages on {label} ({arch}) -> {gguf_path.name}...", flush=True)
        compare_runs.append(
            replay_gguf_on_pages(
                label=label,
                arch=arch,
                gguf_path=gguf_path,
                pages=page_events,
                llama_server=args.llama_server,
                port=args.base_port + idx,
            )
        )
    compare_labels = [c["label"] for c in compare_runs]

    by_chapter_engine: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for ev in page_events:
        by_chapter_engine[(str(ev.get("chapterKey") or ""), str(ev.get("engineId") or "unknown"))].append(ev)

    chapter_rows: list[dict[str, Any]] = []
    issue_items: list[dict[str, Any]] = []
    dpo_candidates: list[dict[str, Any]] = []
    live_eval_rows: list[dict[str, Any]] = []

    tot_bubbles = 0
    tot_leaks = 0
    tot_model_errors = 0
    tot_ocr_bugs = 0

    for (ch_key, engine_id), ch_pages in sorted(by_chapter_engine.items()):
        meta = next((p.get("metadata") for p in ch_pages if p.get("metadata")), {}) or {}
        manga_title = meta.get("mangaTitle") or ch_key
        ch_num = meta.get("chapterNumber")
        ch_title = meta.get("chapterTitle") or ""
        chapter_label = f"Ch. {ch_num:g}" + (f" · {ch_title}" if ch_title else "") if ch_num is not None else (ch_title or ch_key)
        src_lang = str(ch_pages[0].get("sourceLanguage") or "ko")

        ch_bubbles = 0
        ch_leaks = 0
        ch_model_errors = 0
        ch_ocr_bugs = 0
        ch_teacher_good = 0
        ch_teacher_audited = 0
        latencies = [int(p.get("latencyMs") or 0) for p in ch_pages if p.get("latencyMs") is not None]
        ch_signals = signals_by_chapter.get(ch_key, [])

        for p in ch_pages:
            ev_id = str(p.get("eventId") or "")
            p_idx = p.get("pageIndex")
            prev_lines = list(p.get("previousBubbles") or [])[-5:]
            bubbles = p.get("bubbles") or []
            judgments = teacher_results.get(ev_id)
            page_is_flagged = (ch_key, p_idx) in flagged_pages

            clean_src_bubbles: list[str] = []
            clean_en_targets: list[str] = []

            for b_idx, b in enumerate(bubbles):
                raw_ocr = str(b.get("rawOCRText") or "")
                norm_src = str(b.get("normalizedText") or raw_ocr)
                model_en = str(b.get("translatedText") or "")
                b_lang = str(b.get("sourceLanguage") or src_lang)

                ch_bubbles += 1
                tot_bubbles += 1

                leaked = is_leaked(model_en, norm_src, b_lang) or bool(THINK_OR_MD_RE.search(model_en))
                if leaked:
                    ch_leaks += 1
                    tot_leaks += 1

                j = judgments[b_idx] if (judgments and b_idx < len(judgments)) else None
                verdict = j["verdict"] if j else None
                better_en = j["better_en"] if j else ""
                reason = j["reason"] if j else ""

                if verdict is not None:
                    ch_teacher_audited += 1
                    if verdict == "good":
                        ch_teacher_good += 1
                    elif verdict == "ocr_garbage":
                        ch_ocr_bugs += 1
                        tot_ocr_bugs += 1
                    elif verdict in ("mistranslation", "pronoun_or_context"):
                        ch_model_errors += 1
                        tot_model_errors += 1
                elif has_ocr_warning(raw_ocr):
                    ch_ocr_bugs += 1
                    tot_ocr_bugs += 1

                comparisons = {}
                for run in compare_runs:
                    preds = run["outputsByEvent"].get(ev_id) or []
                    if b_idx < len(preds):
                        comparisons[run["label"]] = preds[b_idx]

                category = None
                if leaked:
                    category = "leaked"
                elif verdict in ("mistranslation", "pronoun_or_context", "ocr_garbage", "minor_awkward"):
                    category = verdict
                elif page_is_flagged:
                    category = "flagged"

                if category is not None:
                    issue_items.append(
                        {
                            "category": category,
                            "chapterKey": ch_key,
                            "mangaTitle": manga_title,
                            "pageIndex": p_idx if p_idx is not None else "?",
                            "rawOCRText": raw_ocr,
                            "normalizedText": norm_src,
                            "modelText": model_en,
                            "teacherBetter": better_en,
                            "reason": reason,
                            "comparisons": comparisons,
                        }
                    )

                if verdict in ("mistranslation", "pronoun_or_context", "minor_awkward") and better_en and better_en != model_en:
                    dpo_candidates.append(
                        {
                            "chapterKey": ch_key,
                            "mangaTitle": manga_title,
                            "pageIndex": p_idx,
                            "engineId": engine_id,
                            "src_lang": "es" if b_lang.lower().startswith("es") else "ko",
                            "prev_lines": prev_lines,
                            "src_bubbles": [norm_src],
                            "rejected": model_en,
                            "chosen": better_en,
                            "verdict": verdict,
                            "reason": reason,
                        }
                    )

                # Build blind_exam-compatible live eval row when OCR is clean and we have a clean English target
                if verdict != "ocr_garbage" and not has_ocr_warning(raw_ocr):
                    target_en = better_en if (verdict in ("mistranslation", "pronoun_or_context", "minor_awkward") and better_en) else (model_en if verdict == "good" else "")
                    if target_en and not is_leaked(target_en, norm_src, b_lang):
                        clean_src_bubbles.append(norm_src)
                        clean_en_targets.append(target_en)

            if clean_src_bubbles:
                live_eval_rows.append(
                    {
                        "id": f"live_{ev_id[:12]}",
                        "slug": re.sub(r"[^a-z0-9]+", "-", manga_title.lower()).strip("-") or "live",
                        "chapter": int(ch_num) if ch_num is not None else 0,
                        "src_lang": "es" if src_lang.lower().startswith("es") else "ko",
                        "mode": "batch" if len(clean_src_bubbles) > 1 else "single",
                        "prev_lines": prev_lines,
                        "src_bubbles": clean_src_bubbles,
                        "en_targets": clean_en_targets,
                    }
                )

        chapter_rows.append(
            {
                "chapterKey": ch_key,
                "mangaTitle": manga_title,
                "chapterLabel": chapter_label,
                "engineId": engine_id,
                "sourceLanguage": src_lang,
                "pages": len(ch_pages),
                "bubbles": ch_bubbles,
                "avgLatencyMs": round(sum(latencies) / max(1, len(latencies)), 1),
                "leaks": ch_leaks,
                "userSignals": len(ch_signals),
                "teacherAuditedBubbles": ch_teacher_audited,
                "teacherPassRate": round(100.0 * ch_teacher_good / max(1, ch_teacher_audited), 1),
                "modelErrors": ch_model_errors,
                "ocrBugs": ch_ocr_bugs,
            }
        )

    # Sort issues: leaks & mistranslations first, then pronoun/context, flagged, ocr_garbage, minor_awkward
    priority = {
        "leaked": 0,
        "mistranslation": 1,
        "pronoun_or_context": 2,
        "flagged": 3,
        "ocr_garbage": 4,
        "minor_awkward": 5,
    }
    issue_items.sort(key=lambda x: priority.get(x["category"], 9))

    readiness = compute_retrain_readiness(dpo_candidates, chapter_rows, tot_ocr_bugs, tot_bubbles)

    summary = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "logsPath": str(args.logs_jsonl),
        "teacherModel": None if args.no_teacher else args.teacher_model,
        "teacherComplete": teacher_complete,
        "chapters": len(chapter_rows),
        "pages": len(page_events),
        "bubbles": tot_bubbles,
        "leaks": tot_leaks,
        "leakRate": round(100.0 * tot_leaks / max(1, tot_bubbles), 2),
        "userSignals": len(signal_events),
        "modelErrors": tot_model_errors,
        "ocrBugs": tot_ocr_bugs,
        "dpoCandidates": len(dpo_candidates),
        "liveEvalRows": len(live_eval_rows),
        "readiness": readiness,
        "comparisons": [{k: v for k, v in c.items() if k != "outputsByEvent"} for c in compare_runs],
        "chapterRows": chapter_rows,
    }

    atomic_write_text(out_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    atomic_write_text(
        out_dir / "dpo_candidates.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dpo_candidates),
    )
    atomic_write_text(
        out_dir / "live_eval_dataset.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in live_eval_rows),
    )
    report_path = out_dir / "report.html"
    atomic_write_text(report_path, render_html_report(summary, chapter_rows, issue_items, compare_labels))

    if args.auto:
        atomic_write_text(
            args.state_json,
            json.dumps(
                {
                    "lastRunAt": summary["generatedAt"],
                    "logsSize": logs_size,
                    "logsMtime": logs_mtime,
                    "teacherComplete": teacher_complete,
                    "chapters": summary["chapters"],
                    "pages": summary["pages"],
                    "bubbles": summary["bubbles"],
                    "dpoCandidates": summary["dpoCandidates"],
                    "readiness": readiness,
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

    print(
        f"[eval_live] Done: chapters={summary['chapters']} pages={summary['pages']} "
        f"bubbles={summary['bubbles']} leaks={summary['leaks']} "
        f"model_errors={summary['modelErrors']} ocr_bugs={summary['ocrBugs']} "
        f"dpo_candidates={summary['dpoCandidates']}",
        flush=True,
    )
    print(f"[eval_live] Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
