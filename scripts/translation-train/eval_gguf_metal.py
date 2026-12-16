#!/usr/bin/env python3
"""
Local Apple Silicon Metal Evaluator & Blind Judge for Aidoku GGUF Models.

Evaluates any GGUF model via `llama-server` (`-ngl 99 -c 2048`) under exact Aidoku iOS
decoding conditions (greedy `temperature=0.0, repeat_penalty=1.0`, exact ChatML prompts,
exact `parse_batch_response` + single-bubble fallback tracking, KO/ES leak detection,
exact chrF++ & BLEU, plus cleaned Toonily ch. 70 pages 0-5).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import random
import re
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from aidoku_prompts import clean_single_response, parse_batch_response, render_chat_pair

DEFAULT_LLAMA_SERVER = Path("/Users/pqi-mbp/aidoku-translation-train/tools/llama-b12887/llama-server")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F]")
ES_DIACRITIC_LEAK_RE = re.compile(r"[¿¡ñÑ]")
STOP_SEQS = ["<|im_end|>", "<|endoftext|>", "[|endofturn|]", "<turn|>", "<end_of_turn>", "<eos>"]

CH70_PAGES = [
    ("ch70_p0", ["Después de que terminó el evento (?)...", "Bueno, a mí no me importa.", "Pensaste bien.", "Primero decidimos arreglar lo de onlyfans."]),
    ("ch70_p1", ["Entonces, espera un momento...", "¿Por qué pequeño?"]),
    ("ch70_p2", ["Pequeño, cumpliste tu promesa, ¿Eh?", "¿Promesa...?", "Condición 1: dejarlo cuando ganes suficiente dinero.", "Si haces esto demasiado tiempo, acabarán exponiendo tu identidad, ¿Sabes?", "AH...", "¡Sí...d"]),
    ("ch70_p3", ["Sr estoy ocupada, así que cuelgo~", "Ay... Chicos, deberian ayudarme un poco...", "Te dejo pasar porque vas al ejército.", "OYE...", "¿HM?"]),
    ("ch70_p4", ["Pero eso no significa que ahora vayas a ignorarme, ¿Verdad?", "¿Si me ignoro, mueres?", "No es eso.", "Si quieres ignorarme en el ejercito, intentalo.", "Porque te encontrare y te cortaré el pene.", "Juha... Habla más bonito..."]),
    ("ch70_p5", ["¡HUM!", "Ya queda muy poco, ¿De verdad no hay nada que quieras hacer?", "Mmm... No sé...", "Ay, ¿Qué va a saber un perdedor sin amigos...?"]),
]


def norm_comp(text: str) -> str:
    kept = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())


def is_leaked(output: str, original: str, src_lang: str) -> bool:
    if not output.strip():
        return True
    if HANGUL_RE.search(output):
        return True
    if src_lang == "es":
        if ES_DIACRITIC_LEAK_RE.search(output):
            return True
        no, norg = norm_comp(output), norm_comp(original)
        if no and no == norg:
            words = no.split()
            letters = sum(1 for c in no if c.isalpha())
            if len(words) >= 2 and letters >= 10:
                return True
    return False


def chrf_pp(hyps: list[str], refs: list[str]) -> float:
    def char_ngrams(s: str, n: int) -> collections.Counter[str]:
        s = re.sub(r"\s+", "", s)
        return collections.Counter(s[i : i + n] for i in range(max(0, len(s) - n + 1)))

    def word_ngrams(s: str, n: int) -> collections.Counter[tuple[str, ...]]:
        toks = re.findall(r"\w+|[^\w\s]", s)
        return collections.Counter(tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1)))

    total_f = 0.0
    orders = 0
    for n in range(1, 7):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            ch, cr = char_ngrams(h, n), char_ngrams(r, n)
            hyp_tot += sum(ch.values())
            ref_tot += sum(cr.values())
            match += sum((ch & cr).values())
        p = match / hyp_tot if hyp_tot else 0.0
        rec = match / ref_tot if ref_tot else 0.0
        total_f += (5.0 * p * rec / (4.0 * p + rec)) if (p + rec) else 0.0
        orders += 1
    for n in range(1, 3):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            wh, wr = word_ngrams(h, n), word_ngrams(r, n)
            hyp_tot += sum(wh.values())
            ref_tot += sum(wr.values())
            match += sum((wh & wr).values())
        p = match / hyp_tot if hyp_tot else 0.0
        rec = match / ref_tot if ref_tot else 0.0
        total_f += (5.0 * p * rec / (4.0 * p + rec)) if (p + rec) else 0.0
        orders += 1
    return 100.0 * total_f / orders


def corpus_bleu(hyps: list[str], refs: list[str]) -> float:
    def tok(s: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", s)

    hyp_len = ref_len = 0
    precisions = []
    for n in range(1, 5):
        match = total = 0
        for h, r in zip(hyps, refs):
            ht, rt = tok(h), tok(r)
            if n == 1:
                hyp_len += len(ht)
                ref_len += len(rt)
            hc = collections.Counter(tuple(ht[i : i + n]) for i in range(max(0, len(ht) - n + 1)))
            rc = collections.Counter(tuple(rt[i : i + n]) for i in range(max(0, len(rt) - n + 1)))
            total += sum(hc.values())
            match += sum((hc & rc).values())
        precisions.append((match + 0.0) / total if total else 0.0)
    if min(precisions) <= 0.0 or hyp_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / hyp_len))
    return 100.0 * bp * math.exp(sum(math.log(p) for p in precisions) / 4.0)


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


@contextmanager
def metal_server(llama_server: Path, gguf_path: Path, port: int, *, gemma4: bool):
    """Run one isolated slot with Aidoku's context size and Gemma per-layer embedding policy."""
    if not gguf_path.is_file():
        raise FileNotFoundError(gguf_path)
    # Never score another model that happened to be listening on our port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    args = [
        str(llama_server), "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(port),
        "-c", "2048", "-b", "512", "-np", "1", "-ngl", "99", "--no-context-shift",
        "--log-disable",
    ]
    if gemma4:
        args.extend(["--lazy-mode", "on"])
    srv = subprocess.Popen(args, stdout=subprocess.DEVNULL)
    try:
        for _ in range(120):
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited with {srv.returncode} for {gguf_path}")
            try:
                with _NO_PROXY_OPENER.open(f"http://127.0.0.1:{port}/health", timeout=1) as res:
                    if res.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"llama-server failed to start for {gguf_path}")
        yield
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def run_eval_model(
    label: str,
    gguf_path: Path,
    arch: str,
    blind_rows: list[dict[str, Any]],
    out_dir: Path,
    llama_server: Path,
    port: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with metal_server(llama_server, gguf_path, port, gemma4=arch == "gemma4_local"):
        # Warmup call (1 prompt)
        warm_p, _ = render_chat_pair(arch, src_bubbles=["안녕"], src_lang="ko")
        _ = query_llama_server(port, warm_p, 32)

        pred_rows: list[dict[str, Any]] = []
        batch_hits = batch_tot = 0
        latencies: list[int] = []
        leak_cnt = 0
        tot_bubs = 0

        for idx_item, item in enumerate(blind_rows, 1):
            srcs = item.get("src_bubbles") or item.get("ko_bubbles")
            lang = item["src_lang"]
            prev = item.get("prev_lines") or []
            tot_bubs += len(srcs)

            prompt, _ = render_chat_pair(arch, src_bubbles=srcs, prev_lines=prev, src_lang=lang)
            raw, dt_ms = query_llama_server(port, prompt, 512 if len(srcs) > 1 else 256)
            latencies.append(dt_ms)

            used_fallback = False
            if len(srcs) == 1:
                cleaned = clean_single_response(raw)
                preds = [cleaned]
                parse_ok = bool(cleaned)
            else:
                batch_tot += 1
                parsed = parse_batch_response(raw, len(srcs))
                if parsed is not None:
                    batch_hits += 1
                    preds = parsed
                    parse_ok = True
                else:
                    parse_ok = False
                    used_fallback = True
                    # Simulate Aidoku iOS fallback to single-bubble calls
                    preds = []
                    r_ctx = list(prev)
                    for sb in srcs:
                        sp, _ = render_chat_pair(arch, src_bubbles=[sb], prev_lines=r_ctx[-5:], src_lang=lang)
                        sr, s_ms = query_llama_server(port, sp, 256)
                        latencies[-1] += s_ms
                        sc = clean_single_response(sr) or sb
                        preds.append(sc)
                        r_ctx.append(sc)

            no_leak_flags = [not is_leaked(p, s, lang) for p, s in zip(preds, srcs)]
            leak_cnt += sum(1 for ok in no_leak_flags if not ok)

            pred_rows.append(
                {
                    "id": item["id"],
                    "src_lang": lang,
                    "label": label,
                    "arch": arch,
                    "mode": item["mode"],
                    "expected_count": len(srcs),
                    "parse_ok": parse_ok,
                    "used_fallback": used_fallback,
                    "preds": preds,
                    "no_leak_flags": no_leak_flags,
                    "raw_output": raw,
                    "latency_ms": latencies[-1],
                }
            )
            if idx_item % 50 == 0 or idx_item == len(blind_rows):
                print(f"[{label}] {idx_item}/{len(blind_rows)} blind items done", flush=True)

        # Evaluate cleaned Ch. 70 pages 0..5 sequentially
        ch70_out: list[dict[str, Any]] = []
        rolling: list[str] = []
        for pid, bubs in CH70_PAGES:
            page_preds: list[str] = []
            page_raws: list[str] = []
            for start in range(0, len(bubs), 5):
                chunk = bubs[start : start + 5]
                p, _ = render_chat_pair(arch, src_bubbles=chunk, prev_lines=rolling[-5:], src_lang="es")
                raw, _ = query_llama_server(port, p, 512 if len(chunk) > 1 else 256)
                page_raws.append(raw)
                parsed = [clean_single_response(raw)] if len(chunk) == 1 else (parse_batch_response(raw, len(chunk)) or [raw] + [""] * (len(chunk) - 1))
                page_preds.extend(parsed)
                rolling.extend(x for x in parsed if x and not is_leaked(x, "", "es"))
            ch70_out.append({"page": pid, "src": bubs, "preds": page_preds, "raws": page_raws})

        preds_path = out_dir / f"{label}_preds.jsonl"
        with preds_path.open("w", encoding="utf-8") as f:
            for r in pred_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / f"{label}_ch70.json").write_text(json.dumps(ch70_out, ensure_ascii=False, indent=2), encoding="utf-8")

        # Compute metrics
        def _subset_metrics(sub_preds: list[dict[str, Any]], sub_blind: list[dict[str, Any]]) -> dict[str, Any]:
            hyps = [p for r in sub_preds for p in r["preds"]]
            refs = [t for b in sub_blind for t in b["en_targets"]]
            b_items = [r for r in sub_preds if r["expected_count"] > 1]
            b_ok = sum(1 for r in b_items if r["parse_ok"])
            bub_n = sum(r["expected_count"] for r in sub_preds)
            no_leak = sum(sum(1 for fl in r["no_leak_flags"] if fl) for r in sub_preds)
            h_chars = sum(len(h) for h in hyps)
            r_chars = max(1, sum(len(ref) for ref in refs))
            return {
                "items": len(sub_preds),
                "bubbles": bub_n,
                "batch_parse_pct": round(100.0 * b_ok / max(1, len(b_items)), 1),
                "batch_hits": f"{b_ok}/{len(b_items)}",
                "zero_leak_pct": round(100.0 * no_leak / max(1, bub_n), 1),
                "chrf_pp": round(chrf_pp(hyps, refs), 2),
                "bleu": round(corpus_bleu(hyps, refs), 2),
                "len_ratio": round(h_chars / r_chars, 3),
                "avg_latency_ms": int(round(sum(r["latency_ms"] for r in sub_preds) / max(1, len(sub_preds)))),
            }

        summary = _subset_metrics(pred_rows, blind_rows)
        summary["label"] = label
        summary["arch"] = arch
        summary["gguf_bytes"] = gguf_path.stat().st_size
        summary["by_lang"] = {}
        for lang in ("ko", "es"):
            sp = [r for r in pred_rows if r["src_lang"] == lang]
            sb = [b for b in blind_rows if b["src_lang"] == lang]
            summary["by_lang"][lang] = _subset_metrics(sp, sb)
        return summary


def judge_pair(
    label_x: str,
    label_y: str,
    blind_rows: list[dict[str, Any]],
    out_dir: Path,
    ollama_url: str,
    judge_model: str,
    per_lang: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    px = {r["id"]: r for r in (json.loads(l) for l in (out_dir / f"{label_x}_preds.jsonl").read_text().splitlines() if l.strip())}
    py = {r["id"]: r for r in (json.loads(l) for l in (out_dir / f"{label_y}_preds.jsonl").read_text().splitlines() if l.strip())}

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for lang in ("ko", "es"):
        pool = [b for b in blind_rows if b["src_lang"] == lang]
        rng.shuffle(pool)
        chosen.extend(pool[:per_lang])

    sys_j = (
        "You are an impartial bilingual manhwa translation judge comparing two candidate English translations (Candidate A vs Candidate B) "
        "given the original comic lines and human reference translation. Judge fidelity to source meaning, naturalness of comic dialogue, "
        "pronoun/negation accuracy, and proper noun capitalization. Do NOT reward literalness over naturalness or vice versa unless meaning suffers. "
        'Reply ONLY with JSON: {"winner":"A"|"B"|"tie","reason":"one concise sentence"}'
    )

    def eval_one(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        i, b = idx_row
        rid = b["id"]
        lang = b["src_lang"].upper()
        srcs = b.get("src_bubbles") or b.get("ko_bubbles")
        refs = b["en_targets"]
        # Randomize A/B assignment deterministically
        flip = ((i + seed) % 2 == 1)
        a_preds = py[rid]["preds"] if flip else px[rid]["preds"]
        b_preds = px[rid]["preds"] if flip else py[rid]["preds"]

        lines = []
        for k, (s, ref, pa, pb) in enumerate(zip(srcs, refs, a_preds, b_preds), 1):
            lines.append(f"[{k}] {lang}: {s}\n    REF: {ref}\n    A:   {pa}\n    B:   {pb}")
        prev = b.get("prev_lines") or []
        prev_txt = ("Prev context: " + " | ".join(prev[-2:]) + "\n\n") if prev else ""
        usr_j = prev_txt + "\n".join(lines) + '\n\nReply ONLY with JSON: {"winner":"A"|"B"|"tie","reason":"..."}'

        payload = {
            "model": judge_model,
            "messages": [{"role": "system", "content": sys_j}, {"role": "user", "content": usr_j}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 180},
        }
        req = urllib.request.Request(
            ollama_url.rstrip("/") + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        winner = None
        reason = ""
        if a_preds == b_preds:
            return {"id": rid, "src_lang": b["src_lang"], "x_outcome": "tie", "reason": "Identical outputs"}
        for _ in range(3):
            try:
                raw = json.loads(_NO_PROXY_OPENER.open(req, timeout=90).read().decode("utf-8"))["message"]["content"].strip()
                i0, i1 = raw.find("{"), raw.rfind("}")
                if i0 >= 0 and i1 > i0:
                    obj = json.loads(raw[i0 : i1 + 1])
                    w = str(obj.get("winner", "")).strip().upper()
                    if w in ("A", "B", "TIE"):
                        winner = w.lower()
                        reason = str(obj.get("reason", ""))
                        break
            except Exception:
                time.sleep(0.3)

        if winner is None:
            raise RuntimeError(f"{judge_model} returned no valid judgment for {rid} after 3 attempts")
        # Convert back so outcome is relative to label_x vs label_y ("win" means label_x won!)
        if winner == "tie":
            x_outcome = "tie"
        elif (winner == "a" and not flip) or (winner == "b" and flip):
            x_outcome = "win"
        else:
            x_outcome = "loss"

        return {"id": rid, "src_lang": b["src_lang"], "x_outcome": x_outcome, "reason": reason}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(eval_one, enumerate(chosen)))

    (out_dir / f"judge_{label_x}_vs_{label_y}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in res) + "\n", encoding="utf-8"
    )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(1 for r in sub if r["x_outcome"] == "win")
        t = sum(1 for r in sub if r["x_outcome"] == "tie")
        l = sum(1 for r in sub if r["x_outcome"] == "loss")
        n = max(1, len(sub))
        return {"n": len(sub), "wins": w, "ties": t, "losses": l, "net_margin_pct": round(100.0 * (w - l) / n, 1)}

    return {
        "overall": _agg(res),
        "ko": _agg([r for r in res if r["src_lang"] == "ko"]),
        "es": _agg([r for r in res if r["src_lang"] == "es"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate GGUF Q4_K_M models on blind_exam_v3 and cleaned ch. 70.")
    ap.add_argument("--blind-jsonl", type=Path, default=Path("/Users/pqi-mbp/aidoku-translation-train/datasets/v3/blind_exam_v3.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/Users/pqi-mbp/aidoku-translation-train/datasets/v3/bakeoff"))
    ap.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--judge-model", default="gemma4:26b")
    ap.add_argument("--port", type=int, default=18441)
    ap.add_argument("--models-json", type=str, required=True, help='JSON list of {"label","gguf","arch"}')
    ap.add_argument("--judge-pairs-json", type=str, default="", help='Optional JSON list of [label_x, label_y] pairs to blind-judge')
    ap.add_argument("--skip-existing", action="store_true", help="Skip model eval if <label>_preds.jsonl already exists")
    args = ap.parse_args()

    blind_rows = [json.loads(l) for l in args.blind_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    models = json.loads(args.models_json)
    summaries: list[dict[str, Any]] = []
    for idx, m in enumerate(models):
        preds_file = args.out_dir / f"{m['label']}_preds.jsonl"
        if args.skip_existing and preds_file.exists():
            print(f"[{m['label']}] Using existing predictions at {preds_file}", flush=True)
            pred_rows = [json.loads(l) for l in preds_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if [r["id"] for r in pred_rows] != [b["id"] for b in blind_rows] or any(
                len(r["preds"]) != len(b["en_targets"]) for r, b in zip(pred_rows, blind_rows)
            ):
                raise ValueError(f"Cached predictions do not match the evaluation rows: {preds_file}")
            def _recompute(sub_preds, sub_blind):
                hyps = [p for r in sub_preds for p in r["preds"]]
                refs = [t for b in sub_blind for t in b["en_targets"]]
                b_items = [r for r in sub_preds if r["expected_count"] > 1]
                b_ok = sum(1 for r in b_items if r["parse_ok"])
                bub_n = sum(r["expected_count"] for r in sub_preds)
                no_leak = sum(sum(1 for fl in r["no_leak_flags"] if fl) for r in sub_preds)
                h_chars = sum(len(h) for h in hyps)
                r_chars = max(1, sum(len(ref) for ref in refs))
                return {
                    "items": len(sub_preds),
                    "bubbles": bub_n,
                    "batch_parse_pct": round(100.0 * b_ok / max(1, len(b_items)), 1),
                    "batch_hits": f"{b_ok}/{len(b_items)}",
                    "zero_leak_pct": round(100.0 * no_leak / max(1, bub_n), 1),
                    "chrf_pp": round(chrf_pp(hyps, refs), 2),
                    "bleu": round(corpus_bleu(hyps, refs), 2),
                    "len_ratio": round(h_chars / r_chars, 3),
                    "avg_latency_ms": int(round(sum(r["latency_ms"] for r in sub_preds) / max(1, len(sub_preds)))),
                }
            s = _recompute(pred_rows, blind_rows)
            s["label"] = m["label"]
            s["arch"] = m["arch"]
            s["gguf_bytes"] = Path(m["gguf"]).stat().st_size if Path(m["gguf"]).exists() else 0
            s["by_lang"] = {
                lang: _recompute([r for r in pred_rows if r["src_lang"] == lang], [b for b in blind_rows if b["src_lang"] == lang])
                for lang in ("ko", "es")
            }
        else:
            s = run_eval_model(
                label=m["label"],
                gguf_path=Path(m["gguf"]),
                arch=m["arch"],
                blind_rows=blind_rows,
                out_dir=args.out_dir,
                llama_server=args.llama_server,
                port=args.port + idx,
            )
        summaries.append(s)
        print("SUMMARY", json.dumps(s, ensure_ascii=False), flush=True)

    judge_results = {}
    labels = [m["label"] for m in models]
    if args.judge_pairs_json:
        pairs_to_judge = json.loads(args.judge_pairs_json)
    elif len(labels) >= 3:
        pairs_to_judge = [(labels[1], labels[2]), (labels[1], labels[0]), (labels[2], labels[0])]
    else:
        pairs_to_judge = []
    for lx, ly in pairs_to_judge:
        print(f"Running 100-item {args.judge_model} blind judge: {lx} vs {ly}...", flush=True)
        jr = judge_pair(lx, ly, blind_rows, args.out_dir, args.ollama_url, args.judge_model)
        judge_results[f"{lx}_vs_{ly}"] = jr
        print("JUDGE", f"{lx}_vs_{ly}", json.dumps(jr), flush=True)

    scoreboard = {"models": summaries, "judge": judge_results}
    (args.out_dir / "scoreboard.json").write_text(json.dumps(scoreboard, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED SCOREBOARD:", args.out_dir / "scoreboard.json")


if __name__ == "__main__":
    main()
