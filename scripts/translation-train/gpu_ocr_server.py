#!/usr/bin/env python3
"""Persistent localhost HTTP OCR server compatible with `aidoku-ocr` JSON schema."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HANGUL_RE = re.compile(r"[\uAC00-\uD7A3]")
CJK_OR_KANA_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\uF900-\uFAFF]")
LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
TRANSLATABLE_CHAR_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\uAC00-\uD7A3]")

PT_DIACRITICS_RE = re.compile(r"[ãõçÃÕÇàÀêÊôÔ]")
PT_STOPWORDS_RE = re.compile(
    r"\b(?:não|nao|você|voce|vocês|então|entao|nossa|são|obrigado|obrigada|também|tambem|"
    r"muito|isso|estou|mesmo|pra|meu|minha|seu|sua)\b",
    re.I,
)
ES_STRONG_PUNCT_RE = re.compile(r"[¿¡ñÑ]")
ES_ACCENTS_RE = re.compile(r"[áéíóúÁÉÍÓÚ]")
ES_STOPWORDS_RE = re.compile(
    r"\b(?:qué|que|cómo|como|dónde|donde|quién|quien|pero|ahora|aquí|aqui|porque|"
    r"tengo|tienes|puedo|puedes|espera|perdón|perdon|gracias|quiero|eres|soy|entonces|"
    r"todo|nada|muy|más|para|con|sin|los|las|del|una|uno|esto|eso|está|estás|no)\b",
    re.I,
)
EN_STOPWORDS_RE = re.compile(
    r"\b(?:the|you|your|what|that|this|with|have|for|are|was|were|not|don't|can't|"
    r"i'm|what's|here|there|just|know|who|why|when|how|she|he|they|and|but)\b",
    re.I,
)


def _has_unsupported_non_latin(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if o > 0x024F and unicodedata.category(ch).startswith("L"):
            return True
    return False


def _is_noise(text: str) -> bool:
    return not bool(TRANSLATABLE_CHAR_RE.search(text))


def _is_clean_latin_text(text: str) -> bool:
    if _is_noise(text) or not LATIN_LETTER_RE.search(text):
        return False
    if HANGUL_RE.search(text) or CJK_OR_KANA_RE.search(text):
        return False
    return not _has_unsupported_non_latin(text)


def _detect_latin_lang(texts: list[str]) -> str:
    valid = [t for t in texts if _is_clean_latin_text(t)]
    if not valid:
        return "other"
    joined = " ".join(valid)
    pt_hits = len(PT_DIACRITICS_RE.findall(joined)) + len(PT_STOPWORDS_RE.findall(joined))
    es_punct = len(ES_STRONG_PUNCT_RE.findall(joined))
    es_acc = len(ES_ACCENTS_RE.findall(joined))
    es_words = len(ES_STOPWORDS_RE.findall(joined))
    en_words = len(EN_STOPWORDS_RE.findall(joined))

    if pt_hits >= 2 and pt_hits >= (es_punct * 2 + es_acc + es_words):
        return "pt"
    es_score = es_punct * 3 + es_acc * 2 + es_words
    en_score = en_words * 2
    if pt_hits == 0 and (es_score >= 3 and es_score >= en_score):
        return "es"
    if es_punct >= 1 and pt_hits == 0 and en_words == 0:
        return "es"
    if pt_hits >= 1 and pt_hits > es_words:
        return "pt"
    if en_score >= 2 and en_score > es_score:
        return "en"
    if es_score > 0 and es_score >= en_score and pt_hits == 0:
        return "es"
    return "other"


def _compute_tiles(width: int, height: int, max_tile_h: int = 1800, overlap: int = 220) -> list[tuple[int, int]]:
    if height <= max_tile_h + 400 or width <= 0:
        return [(0, height)]
    step = max(400, max_tile_h - overlap)
    tiles: list[tuple[int, int]] = []
    y0 = 0
    while y0 < height:
        y1 = min(height, y0 + max_tile_h)
        tiles.append((y0, y1))
        if y1 >= height:
            break
        y0 += step
    return tiles


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-9, (bx1 - bx0) * (by1 - by0))
    return inter / max(1e-9, area_a + area_b - inter)


def _dedup_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(lines, key=lambda d: (-d["conf"], -(d["x1"] - d["x0"]) * (d["y1"] - d["y0"])))
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        ca = (cand["x0"], cand["y0"], cand["x1"], cand["y1"])
        cx = 0.5 * (ca[0] + ca[2])
        cy = 0.5 * (ca[1] + ca[3])
        dup = False
        for k in kept:
            kb = (k["x0"], k["y0"], k["x1"], k["y1"])
            if _box_iou(ca, kb) >= 0.45:
                dup = True
                break
            if kb[0] <= cx <= kb[2] and kb[1] <= cy <= kb[3] and cand["text"].strip().lower() in k["text"].strip().lower():
                dup = True
                break
        if not dup:
            kept.append(cand)
    return sorted(kept, key=lambda d: (d["y0"], d["x0"]))


def _cluster_lines_into_bubbles(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group vertically adjacent speech-bubble lines into top-left normalized boxes."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda d: (d["y0"], d["x0"]))
    clusters: list[dict[str, Any]] = []
    for ln in ordered:
        lw = max(1e-6, ln["x1"] - ln["x0"])
        lh = max(1e-6, ln["y1"] - ln["y0"])
        lcx = 0.5 * (ln["x0"] + ln["x1"])

        best_idx: int | None = None
        best_gap = 1e9
        for ci, cl in enumerate(clusters):
            vgap = ln["y0"] - cl["y1"]
            max_lh = max(cl["last_h"], lh)
            min_lh = min(cl["last_h"], lh)
            if vgap > 1.25 * max_lh or vgap < -0.5 * min_lh:
                continue
            cw = max(1e-6, cl["x1"] - cl["x0"])
            ccx = 0.5 * (cl["x0"] + cl["x1"])
            x_ov = min(cl["x1"], ln["x1"]) - max(cl["x0"], ln["x0"])
            x_gap = max(0.0, max(cl["x0"], ln["x0"]) - min(cl["x1"], ln["x1"]))
            ov_ratio = max(0.0, x_ov) / min(cw, lw)
            close_center = abs(ccx - lcx) <= 0.45 * max(cw, lw)
            if x_gap <= 0.08 and (ov_ratio >= 0.35 or close_center):
                if abs(vgap) < best_gap:
                    best_gap = abs(vgap)
                    best_idx = ci

        if best_idx is None:
            clusters.append(
                {
                    "x0": ln["x0"],
                    "y0": ln["y0"],
                    "x1": ln["x1"],
                    "y1": ln["y1"],
                    "last_h": lh,
                    "lines": [ln],
                }
            )
        else:
            cl = clusters[best_idx]
            cl["x0"] = min(cl["x0"], ln["x0"])
            cl["y0"] = min(cl["y0"], ln["y0"])
            cl["x1"] = max(cl["x1"], ln["x1"])
            cl["y1"] = max(cl["y1"], ln["y1"])
            cl["last_h"] = 0.5 * (cl["last_h"] + lh)
            cl["lines"].append(ln)

    bubbles: list[dict[str, Any]] = []
    for cl in sorted(clusters, key=lambda c: (c["y0"], c["x0"])):
        ordered_lines = sorted(cl["lines"], key=lambda d: (round(d["y0"], 4), d["x0"]))
        txt = re.sub(r"\s+", " ", " ".join(d["text"] for d in ordered_lines)).strip()
        if not txt:
            continue
        bubbles.append(
            {
                "x": max(0.0, min(1.0, float(cl["x0"]))),
                "y": max(0.0, min(1.0, float(cl["y0"]))),
                "w": max(0.0, min(1.0, float(cl["x1"] - cl["x0"]))),
                "h": max(0.0, min(1.0, float(cl["y1"] - cl["y0"]))),
                "text": txt,
            }
        )
    return bubbles


def _parse_rapid_output(res: Any) -> list[tuple[list[list[float]], str, float]]:
    if hasattr(res, "boxes") and hasattr(res, "txts"):
        boxes = res.boxes if res.boxes is not None else []
        txts = res.txts if res.txts is not None else []
        scores = res.scores if getattr(res, "scores", None) is not None else [1.0] * len(txts)
        return [(b.tolist() if hasattr(b, "tolist") else b, str(t), float(s)) for b, t, s in zip(boxes, txts, scores)]
    items = res[0] if isinstance(res, tuple) else res
    return [(it[0], str(it[1]), float(it[2])) for it in (items or [])]


class OCRServerBackend:
    """Thread-safe / thread-local OCR engine supporting RapidOCR PP-OCRv6, RapidOCR, and EasyOCR."""

    def __init__(self, backend: str = "auto", device: str = "auto", cpu_threads: int = 2) -> None:
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._tls = threading.local()
        self.device = device
        self.cpu_threads = max(1, int(cpu_threads))
        self.backend_name = self._resolve_backend(backend)
        self._cuda_engines: dict[str, Any] = {}
        self._easy_readers: dict[str, Any] = {}
        self._torch_supported: bool | None = None

    def _resolve_backend(self, backend: str) -> str:
        if backend != "auto":
            return backend
        if importlib.util.find_spec("rapidocr") is not None:
            return "rapidocr_v6"
        if importlib.util.find_spec("easyocr") is not None:
            return "easyocr"
        if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
            return "rapidocr"
        raise RuntimeError("No supported OCR package (rapidocr, easyocr, rapidocr_onnxruntime) is installed")

    def _rec_lang_for(self, lang: str) -> str:
        if lang == "en":
            return "en"
        if lang == "ko":
            return "korean"
        return "es"

    def _cuda_is_available(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _build_rapid_v6_cpu(self, rec_lang: str):
        from rapidocr import EngineType, RapidOCR

        return RapidOCR(
            params={
                "Rec.lang_type": rec_lang,
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Cls.engine_type": EngineType.ONNXRUNTIME,
                "EngineConfig.onnxruntime.use_cuda": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": self.cpu_threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )

    def _build_rapid_v6_torch_cuda(self, rec_lang: str):
        from rapidocr import EngineType, RapidOCR

        return RapidOCR(
            params={
                "Rec.lang_type": rec_lang,
                "Det.engine_type": EngineType.TORCH,
                "Rec.engine_type": EngineType.TORCH,
                "Cls.engine_type": EngineType.TORCH,
                "EngineConfig.torch.use_cuda": True,
            }
        )

    def _get_tls_v6_cpu(self, rec_lang: str):
        engines = getattr(self._tls, "v6_engines", None)
        if engines is None:
            engines = {}
            self._tls.v6_engines = engines
        if rec_lang not in engines:
            with self._init_lock:
                if rec_lang not in engines:
                    engines[rec_lang] = self._build_rapid_v6_cpu(rec_lang)
        return engines[rec_lang]

    def warmup(self) -> None:
        if self.backend_name == "rapidocr_v6":
            use_cuda = self.device == "cuda" or (self.device == "auto" and self._cuda_is_available())
            if use_cuda:
                try:
                    eng_es = self._build_rapid_v6_torch_cuda("es")
                    eng_en = self._build_rapid_v6_torch_cuda("en")
                    # Probe dummy forward to confirm weights/CUDA work
                    dummy = np.full((64, 128, 3), 255, dtype=np.uint8)
                    eng_es(dummy)
                    eng_en(dummy)
                    self._cuda_engines["es"] = eng_es
                    self._cuda_engines["en"] = eng_en
                    self._torch_supported = True
                    return
                except Exception as exc:
                    print(f"[gpu-ocr] rapidocr_v6 TORCH CUDA fallback -> ONNX CPU ({exc})", flush=True)
                    self._torch_supported = False
            self._torch_supported = False
            self._get_tls_v6_cpu("es")
            self._get_tls_v6_cpu("en")
        elif self.backend_name == "easyocr":
            self._get_easy_reader("latin")
        else:
            self._get_legacy_rapid()

    def _get_easy_reader(self, lang_group: str):
        if lang_group not in self._easy_readers:
            import easyocr

            langs = ["ko", "en"] if lang_group == "ko" else ["es", "en"]
            use_gpu = self.device != "cpu"
            self._easy_readers[lang_group] = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
        return self._easy_readers[lang_group]

    def _get_legacy_rapid(self):
        if "default" not in self._cuda_engines:
            from rapidocr_onnxruntime import RapidOCR

            use_cuda = self.device != "cpu"
            self._cuda_engines["default"] = RapidOCR(det_use_cuda=use_cuda, rec_use_cuda=use_cuda, cls_use_cuda=use_cuda)
        return self._cuda_engines["default"]

    def detect_tile_lines(self, tile_rgb: np.ndarray, lang: str) -> list[tuple[list[list[float]], str, float]]:
        if self.backend_name == "rapidocr_v6":
            rec_lang = self._rec_lang_for(lang)
            if self._torch_supported:
                with self._lock:
                    if rec_lang not in self._cuda_engines:
                        self._cuda_engines[rec_lang] = self._build_rapid_v6_torch_cuda(rec_lang)
                    res = self._cuda_engines[rec_lang](tile_rgb)
                return _parse_rapid_output(res)
            # CPU ONNX thread-local execution runs truly lock-free across HTTP worker threads
            eng = self._get_tls_v6_cpu(rec_lang)
            return _parse_rapid_output(eng(tile_rgb))

        with self._lock:
            if self.backend_name == "easyocr":
                lang_group = "ko" if lang == "ko" else "latin"
                reader = self._get_easy_reader(lang_group)
                raw = reader.readtext(tile_rgb, detail=1, paragraph=False)
                return [(item[0], str(item[1]), float(item[2])) for item in (raw or [])]
            eng = self._get_legacy_rapid()
            return _parse_rapid_output(eng(tile_rgb))


def extract_bubbles_from_image(engine: OCRServerBackend, path_str: str, lang: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {"path": path_str, "width": 0, "height": 0, "detected_lang": None, "bubbles": [], "error": "missing_file"}
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb)
    except Exception as exc:
        return {"path": path_str, "width": 0, "height": 0, "detected_lang": None, "bubbles": [], "error": str(exc)}

    if w <= 0 or h <= 0:
        return {"path": path_str, "width": 0, "height": 0, "detected_lang": None, "bubbles": [], "error": "empty_image"}

    tiles = _compute_tiles(w, h)
    raw_lines: list[dict[str, Any]] = []
    for ty0, ty1 in tiles:
        tile_arr = arr[ty0:ty1, :, :]
        for pts, text, conf in engine.detect_tile_lines(tile_arr, lang):
            txt = text.strip()
            if not txt:
                continue
            if conf < 0.25 and len(txt) <= 2 and not HANGUL_RE.search(txt):
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) + ty0 for p in pts]
            x0 = max(0.0, min(1.0, min(xs) / float(w)))
            x1 = max(0.0, min(1.0, max(xs) / float(w)))
            y0 = max(0.0, min(1.0, min(ys) / float(h)))
            y1 = max(0.0, min(1.0, max(ys) / float(h)))
            if x1 <= x0 or y1 <= y0:
                continue
            raw_lines.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": txt, "conf": conf})

    deduped = _dedup_lines(raw_lines)
    clustered = _cluster_lines_into_bubbles(deduped)

    detected_lang: str | None = None
    final_bubbles: list[dict[str, Any]] = []

    if lang == "ko":
        ko_b = [b for b in clustered if HANGUL_RE.search(b["text"]) and not _is_noise(b["text"])]
        detected_lang = "ko" if ko_b else "other"
        final_bubbles = ko_b
    elif lang == "en":
        en_b = [b for b in clustered if _is_clean_latin_text(b["text"])]
        detected_lang = "en" if en_b else "other"
        final_bubbles = en_b
    elif lang == "es":
        latin_b = [b for b in clustered if _is_clean_latin_text(b["text"])]
        latin_lang = _detect_latin_lang([b["text"] for b in latin_b])
        detected_lang = latin_lang
        if latin_lang != "pt":
            final_bubbles = latin_b
    else:  # auto
        hangul_b = [b for b in clustered if HANGUL_RE.search(b["text"]) and not _is_noise(b["text"])]
        latin_b = [b for b in clustered if _is_clean_latin_text(b["text"])]
        if len(hangul_b) >= 3 and len(hangul_b) >= len(latin_b):
            detected_lang = "ko"
            final_bubbles = hangul_b
        else:
            latin_lang = _detect_latin_lang([b["text"] for b in latin_b])
            detected_lang = latin_lang
            if latin_lang == "es":
                final_bubbles = latin_b

    indexed = [
        {"id": i, "x": round(b["x"], 6), "y": round(b["y"], 6), "w": round(b["w"], 6), "h": round(b["h"], 6), "text": b["text"]}
        for i, b in enumerate(final_bubbles)
    ]
    return {
        "path": path_str,
        "width": w,
        "height": h,
        "detected_lang": detected_lang,
        "bubbles": indexed,
        "error": None,
    }


def make_handler(engine: OCRServerBackend):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                mode = "cuda" if engine._torch_supported else "cpu"
                self._send_json(200, {"ok": True, "backend": engine.backend_name, "mode": mode})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/ocr":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            lang = str(req.get("lang") or "auto").lower()
            paths = [str(p) for p in (req.get("paths") or [])]
            res = [extract_bubbles_from_image(engine, p, lang) for p in paths]
            self._send_json(200, res)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Run persistent OCR HTTP server matching aidoku-ocr JSON.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--backend", choices=("auto", "rapidocr_v6", "rapidocr", "easyocr"), default="auto")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--cpu-threads", type=int, default=2, help="ONNX intra-op threads per worker when running on CPU")
    args = ap.parse_args()

    engine = OCRServerBackend(backend=args.backend, device=args.device, cpu_threads=args.cpu_threads)
    engine.warmup()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    mode = "cuda" if engine._torch_supported else "cpu"
    print(f"[gpu-ocr] Serving {engine.backend_name} ({mode}) on http://{args.host}:{args.port}/ocr", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
