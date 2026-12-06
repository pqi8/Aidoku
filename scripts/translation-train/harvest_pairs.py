#!/usr/bin/env python3
"""
Paired Korean Raw <-> Human-Translated English Manhwa Harvester & Pixel-Verified Bubble Aligner.

Discovers paired raw/English series from an Aidoku source (default: en.toonilyme / toontop.io),
downloads paired chapters, verifies visual alignment across both identically-sliced and re-sliced
webtoon strips using vectorized NumPy NCC, runs Aidoku's exact Swift Vision OCR CLI (`aidoku-ocr`),
and performs strict 1-to-1 geometric bubble pairing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_BASE_URL = "https://toontop.io"
DEFAULT_API_URL = "https://api.toontop.io"
DEFAULT_WORK_DIR = Path("/Users/pqi-mbp/aidoku-translation-train")
DEFAULT_OCR_BIN = DEFAULT_WORK_DIR / "bin" / "aidoku-ocr"
CURL_BIN = "/usr/bin/curl" if sys.platform == "darwin" else (shutil.which("curl") or "curl")
_OCR_URL: str = ""
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

EXCLUDED_GENRES = {
    "incest",
    "loli",
    "shota",
    "non-con",
    "rape",
    "bestiality",
    "gore",
}
EXCLUDED_TITLE_RE = re.compile(r"\b(incest|loli|shota)\b", re.I)

HANGUL_RE = re.compile(r"[\uAC00-\uD7A3]")
CJK_OR_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F\u3040-\u30FF\u4E00-\u9FFF]")
NON_LATIN_GARBAGE_RE = re.compile(r"[\u0370-\u1FFF\u2C00-\uD7AF\uF900-\uFAFF]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
CHAPTER_NUM_RE = re.compile(r"^chapter\s+(\d+)(?:\b|$)", re.I)

PT_LEAK_RE = re.compile(
    r"([ãõçÃÕÇ]|\b(?:não|nao|você|voce|vocês|então|entao|nossa|são|obrigado|obrigada|também|tambem|estou)\b)",
    re.I,
)
ES_MARKER_RE = re.compile(
    r"([¿¡ñÑáéíóúÁÉÍÓÚ]|\b(?:qué|cómo|dónde|quién|pero|ahora|aquí|porque|tengo|tienes|puedo|puedes|espera|perdón|gracias|quiero|eres|soy|entonces|todo|nada|muy|más|con|sin|los|las|del)\b)",
    re.I,
)

WATERMARK_RE = re.compile(
    r"(read\s+on|manhwa18|toontop|toonily|omegascans|reaperscans|asurascans|flamescans|"
    r"templescan\w*|yugenmangas|olympusscan\w*|falco\s*scan|lust\s+uchuujin|"
    r"lectormanga|manhwaweb|le[eé]\s+antes\s+en|este\s+c[oó]mic\s+se\s+lee|"
    r"discord\.gg|patreon\.com|ko-fi\.com|\bhttps?://|\bwww\.|"
    r"\.(com|net|org|io|me|to|gg|xyz)\b|"
    r"\b(translator|typesetter|proofreader|redrawer|cleaner|scanlation|"
    r"traducci[oó]n|tipeo|correcci[oó]n|limpieza|cr[eé]ditos|creditos|staff)\b|"
    r"\bpresenta:|"
    r"^\s*(next\s+chapter|previous\s+chapter|chapter\s+\d+|cap[ií]tulo\s+\d+)\s*$)",
    re.I,
)

ALIGN_WIDTH = 64
VIRTUAL_WIDTH = 1000.0
_RATE_LOCK = threading.Lock()
_LAST_REQ_TIME = 0.0


def redact_proxy(url_or_text: str) -> str:
    return re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^@\s/]+@", r"\1***@", url_or_text)


class ProxyPool:
    """Thread-safe rotating HTTP/HTTPS proxy pool using macOS `/usr/bin/curl -K -`."""

    def __init__(self, proxy_urls: list[str]) -> None:
        cleaned = [u.strip() for u in proxy_urls if u.strip() and not u.strip().startswith("#")]
        if not cleaned:
            raise ValueError("Proxy file contains no valid proxy URLs")
        self._lock = threading.Lock()
        self._cursor = 0
        self._entries = [
            {
                "url": u,
                "redacted": redact_proxy(u),
                "cooldown_until": 0.0,
                "ok": 0,
                "err": 0,
                "banned": False,
            }
            for u in cleaned
        ]

    @property
    def size(self) -> int:
        return len(self._entries)

    def pick(self) -> tuple[int, dict[str, Any]]:
        wait_sec = 0.0
        with self._lock:
            now = time.monotonic()
            n = len(self._entries)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                ent = self._entries[idx]
                if not ent["banned"] and now >= ent["cooldown_until"]:
                    self._cursor = (idx + 1) % n
                    return idx, ent
            active = [(i, e) for i, e in enumerate(self._entries) if not e["banned"]]
            if not active:
                active = list(enumerate(self._entries))
            idx, ent = min(active, key=lambda pair: pair[1]["cooldown_until"])
            wait_sec = max(0.0, min(15.0, ent["cooldown_until"] - now))
            self._cursor = (idx + 1) % n
        if wait_sec > 0:
            time.sleep(wait_sec)
        return idx, ent

    def mark_ok(self, idx: int, count: int = 1) -> None:
        with self._lock:
            self._entries[idx]["ok"] += count
            self._entries[idx]["cooldown_until"] = 0.0

    def mark_bad(self, idx: int, cooldown: float = 35.0) -> None:
        with self._lock:
            self._entries[idx]["err"] += 1
            self._entries[idx]["cooldown_until"] = max(
                self._entries[idx]["cooldown_until"],
                time.monotonic() + cooldown,
            )

    def stats_line(self) -> str:
        with self._lock:
            now = time.monotonic()
            tot_ok = sum(e["ok"] for e in self._entries)
            tot_err = sum(e["err"] for e in self._entries)
            healthy = sum(1 for e in self._entries if not e["banned"] and now >= e["cooldown_until"])
            return f"healthy={healthy}/{len(self._entries)} ok={tot_ok} err={tot_err}"


_PROXY_POOL: ProxyPool | None = None
_REQUIRE_PROXY = False


def configure_proxy_pool(proxy_file: Path | None, require_proxy: bool) -> None:
    global _PROXY_POOL, _REQUIRE_PROXY
    _REQUIRE_PROXY = bool(require_proxy)
    if proxy_file is not None:
        urls = proxy_file.read_text(encoding="utf-8").splitlines()
        _PROXY_POOL = ProxyPool(urls)
        print(f"[proxy] Configured ProxyPool with {_PROXY_POOL.size} verified proxies (credentials redacted)", flush=True)
    elif _REQUIRE_PROXY:
        raise RuntimeError("--require-proxy set without --proxy-file")


def normalize_title(title: str) -> str:
    s = title.strip()
    s = re.sub(r"\s*\(raw\)\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+raw\s*$", "", s, flags=re.I)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


DEFAULT_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def _curl_escape(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"')


def _fetch_via_curl_proxy(
    url: str,
    referer: str,
    entry: dict[str, Any],
    cookie: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
) -> tuple[int, bytes]:
    lines = [
        f'proxy = "{_curl_escape(entry["url"])}"',
        f'user-agent = "{_curl_escape(user_agent)}"',
    ]
    if referer:
        lines.append(f'referer = "{_curl_escape(referer)}"')
    if cookie:
        lines.append(f'cookie = "{_curl_escape(cookie)}"')
    cfg = ("\n".join(lines) + "\n").encode("utf-8")
    proc = subprocess.run(
        [CURL_BIN, "-sS", "-g", "-L", "--connect-timeout", "10", "-m", "25", "-K", "-", "-w", "\n__HTTP_CODE__:%{http_code}", url],
        input=cfg,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err_txt = redact_proxy(proc.stderr.decode("utf-8", errors="replace").strip())
        raise RuntimeError(f"curl exit {proc.returncode}: {err_txt}")
    body, sep, code_b = proc.stdout.rpartition(b"\n__HTTP_CODE__:")
    if not sep:
        raise RuntimeError("curl missing HTTP status marker")
    code = int(code_b.decode("ascii", errors="ignore").strip() or "0")
    return code, body


def http_get_bytes(
    url: str,
    referer: str,
    retries: int = 4,
    min_interval: float = 0.03,
    cookie: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
) -> bytes:
    global _LAST_REQ_TIME
    if _REQUIRE_PROXY and _PROXY_POOL is None:
        raise RuntimeError("Refusing unproxied HTTP request (--require-proxy active)")

    eff_interval = 0.01 if (_PROXY_POOL is not None and _PROXY_POOL.size >= 4) else min_interval
    last_err: Exception | None = None
    antibot_hits = 0
    for attempt in range(retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = eff_interval - (now - _LAST_REQ_TIME)
            if wait > 0:
                time.sleep(wait)
            _LAST_REQ_TIME = time.monotonic()

        if _PROXY_POOL is not None:
            p_idx, entry = _PROXY_POOL.pick()
            try:
                code, body = _fetch_via_curl_proxy(url, referer, entry, cookie=cookie, user_agent=user_agent)
                head = body[:4096].lower()
                if b"cf-turnstile" in head or b"just a moment..." in head or b"verify you are human" in head:
                    antibot_hits += 1
                    _PROXY_POOL.mark_bad(p_idx, cooldown=120.0)
                    last_err = RuntimeError(f"Anti-bot/CAPTCHA gate via {entry['redacted']} (HTTP {code})")
                    if antibot_hits >= 3:
                        raise last_err
                    continue
                if code == 200 and body:
                    _PROXY_POOL.mark_ok(p_idx)
                    return body
                _PROXY_POOL.mark_bad(p_idx, cooldown=45.0 if code in (403, 429) else 20.0)
                last_err = RuntimeError(f"HTTP {code} via {entry['redacted']}")
            except Exception as exc:
                _PROXY_POOL.mark_bad(p_idx, cooldown=20.0)
                last_err = RuntimeError(redact_proxy(str(exc)))
                time.sleep(0.35 * (attempt + 1))
        else:
            try:
                headers = {"User-Agent": user_agent}
                if referer:
                    headers["Referer"] = referer
                if cookie:
                    headers["Cookie"] = cookie
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return resp.read()
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def http_get_json(
    url: str,
    referer: str,
    cookie: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, Any]:
    return json.loads(http_get_bytes(url, referer, cookie=cookie, user_agent=user_agent).decode("utf-8"))


def fetch_next_data(
    url: str,
    referer: str,
    cookie: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, Any]:
    html = http_get_bytes(url, referer, cookie=cookie, user_agent=user_agent).decode("utf-8", errors="replace")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError(f"Missing __NEXT_DATA__ on {url}")
    return json.loads(m.group(1))["props"]["pageProps"]


def is_safe_series(item: dict[str, Any]) -> bool:
    name = str(item.get("name") or "")
    url = str(item.get("url") or "")
    if EXCLUDED_TITLE_RE.search(name) or EXCLUDED_TITLE_RE.search(url):
        return False
    for g in item.get("genres") or []:
        gname = str(g.get("name") or "").strip().lower()
        if gname in EXCLUDED_GENRES:
            return False
    return True


def discover_paired_catalog(
    base_url: str,
    api_url: str,
    out_path: Path,
    max_pages: int = 25,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    if out_path.exists() and not refresh:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[discover] Loaded cached catalog: {len(data)} paired series from {out_path}", flush=True)
        return data

    raw_candidates: list[dict[str, Any]] = []
    seen_raw_urls: set[str] = set()
    page = 1
    while True:
        if max_pages > 0 and page > max_pages:
            break
        d = http_get_json(f"{api_url}/titles/search?is_raw=true&sort=popular&page={page}", base_url + "/")
        items = d.get("data", {}).get("items", [])
        if not items:
            break
        for it in items:
            u = str(it.get("url") or "")
            if not u or u in seen_raw_urls:
                continue
            if not is_safe_series(it):
                continue
            seen_raw_urls.add(u)
            raw_candidates.append(it)
        pag = d.get("data", {}).get("pagination", {})
        if not pag.get("has_next"):
            break
        page += 1

    print(f"[discover] Found {len(raw_candidates)} safe raw candidates across {page} pages; matching English pairs...", flush=True)

    def match_one(raw_it: dict[str, Any]) -> dict[str, Any] | None:
        raw_name = str(raw_it.get("name") or "")
        raw_url = str(raw_it.get("url") or "")
        base_name = re.sub(r"\s*(?:\(raw\)|raw)\s*$", "", raw_name, flags=re.I).strip()
        target_norm = normalize_title(base_name)
        target_slug = re.sub(r"-raw$", "", raw_url)
        if not target_norm:
            return None
        try:
            q = urllib.parse.quote(base_name)
            res = http_get_json(f"{api_url}/titles/search?q={q}&limit=10", base_url + "/")
            candidates = res.get("data", {}).get("items", [])
        except Exception:
            return None

        best_en: dict[str, Any] | None = None
        for c in candidates:
            cu = str(c.get("url") or "")
            cn = str(c.get("name") or "")
            if cu == raw_url or cu.endswith("-raw") or cn.lower().strip().endswith(" raw"):
                continue
            if c.get("is_mtl"):
                continue
            if not is_safe_series(c):
                continue
            if cu == target_slug or normalize_title(cn) == target_norm:
                best_en = c
                break

        if not best_en:
            return None

        raw_max_ch = 0
        for lc in raw_it.get("latest_chapters") or []:
            m = re.search(r"chapter\s+(\d+)", str(lc.get("name") or ""), re.I)
            if m:
                raw_max_ch = max(raw_max_ch, int(m.group(1)))

        genres = sorted(
            {
                str(g.get("name")).strip()
                for g in (best_en.get("genres") or []) + (raw_it.get("genres") or [])
                if g.get("name") and str(g.get("name")).strip().lower() != "raw"
            }
        )
        return {
            "slug": best_en["url"].lstrip("/"),
            "title": best_en["name"],
            "raw_title": raw_name,
            "raw_url": raw_url,
            "en_url": best_en["url"],
            "genres": genres,
            "raw_max_chapter": raw_max_ch,
            "is_mtl": bool(best_en.get("is_mtl", False)),
        }

    paired: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(match_one, raw_candidates):
            if res is not None:
                paired.append(res)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(paired, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[discover] Paired {len(paired)}/{len(raw_candidates)} series -> {out_path}", flush=True)
    return paired


def select_diverse_series(catalog: list[dict[str, Any]], max_series: int, pinned_slugs: list[str] | None = None) -> list[dict[str, Any]]:
    by_slug = {s["slug"]: s for s in catalog}
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    for slug in pinned_slugs or []:
        if slug in by_slug and slug not in used:
            selected.append(by_slug[slug])
            used.add(slug)

    # Round-robin by primary/rare genre to maximize dialogue diversity across genres
    genre_buckets: dict[str, list[dict[str, Any]]] = {}
    for s in catalog:
        if s["slug"] in used:
            continue
        gs = s.get("genres") or ["Unknown"]
        primary = sorted(gs, key=lambda g: (g in ("Drama", "Romance", "Mature", "Adult"), g))[0]
        genre_buckets.setdefault(primary, []).append(s)

    bucket_keys = sorted(genre_buckets.keys())
    idx = 0
    while len(selected) < max_series and any(genre_buckets.values()):
        key = bucket_keys[idx % len(bucket_keys)]
        idx += 1
        bucket = genre_buckets[key]
        while bucket and bucket[0]["slug"] in used:
            bucket.pop(0)
        if bucket:
            item = bucket.pop(0)
            selected.append(item)
            used.add(item["slug"])

    return selected[:max_series]


def parse_chapter_map(chapters: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for ch in chapters:
        name = str(ch.get("name") or "").strip()
        m = CHAPTER_NUM_RE.match(name)
        if not m:
            continue
        # Reject decimal sub-chapters like 10.5
        if re.match(r"^chapter\s+\d+\.", name, re.I):
            continue
        num = int(m.group(1))
        if num >= 1 and num not in out:
            out[num] = ch
    return out


def pick_spaced_chapters(nums: list[int], count: int) -> list[int]:
    # Skip chapter 1 when plenty of later chapters exist because some series have Spanish/non-Korean ch1 uploads.
    pool = nums[2:] if len(nums) >= count + 6 else nums
    if len(pool) <= count:
        return list(pool)
    if count <= 1:
        return [pool[0]]
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(count):
        pos = round(i * (len(pool) - 1) / (count - 1))
        val = pool[pos]
        if val not in used:
            chosen.append(val)
            used.add(val)
    return chosen


def infer_image_ext(url: str) -> str:
    path = urllib.parse.urlparse(url).path.lower()
    for ext in (".webp", ".jpg", ".jpeg", ".png"):
        if path.endswith(ext):
            return ext
    return ".webp"


def _is_valid_image_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 256:
        return False
    try:
        with path.open("rb") as f:
            hdr = f.read(64).lstrip().lower()
        if hdr.startswith(b"<!doctype") or hdr.startswith(b"<html") or b"cf-turnstile" in hdr:
            return False
    except Exception:
        return False
    return True


def download_chapter_images(
    urls: list[str],
    out_dir: Path,
    referer: str,
    cookie: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
    parallel_max: int = 6,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path | None] = [None] * len(urls)
    missing: list[tuple[int, str, Path, Path]] = []

    for idx, url in enumerate(urls):
        ext = infer_image_ext(url)
        dst = out_dir / f"{idx:03d}{ext}"
        if dst.exists() and dst.stat().st_size > 256:
            paths[idx] = dst
        else:
            missing.append((idx, url, dst, dst.with_suffix(ext + ".tmp")))

    if not missing:
        return [p for p in paths if p is not None]

    # Batched curl --parallel download when using rotating Duo VPN proxies
    if _PROXY_POOL is not None and len(missing) >= 2:
        p_idx, entry = _PROXY_POOL.pick()
        cfg_blocks: list[str] = []
        for idx, url, _dst, tmp in missing:
            block = [
                f'proxy = "{_curl_escape(entry["url"])}"',
                f'user-agent = "{_curl_escape(user_agent)}"',
                f'url = "{_curl_escape(url)}"',
                f'output = "{_curl_escape(str(tmp))}"',
            ]
            if referer:
                block.append(f'referer = "{_curl_escape(referer)}"')
            if cookie:
                block.append(f'cookie = "{_curl_escape(cookie)}"')
            cfg_blocks.append("\n".join(block))
        cfg = "\nnext\n".join(cfg_blocks) + "\n"
        subprocess.run(
            [
                CURL_BIN,
                "-sS",
                "-g",
                "-L",
                "-Z",
                "--parallel-immediate",
                "--parallel-max",
                str(parallel_max),
                "--connect-timeout",
                "10",
                "-m",
                "55",
                "-K",
                "-",
            ],
            input=cfg.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        batch_ok = 0
        still_missing: list[tuple[int, str, Path, Path]] = []
        for item in missing:
            idx, url, dst, tmp = item
            if _is_valid_image_file(tmp):
                tmp.replace(dst)
                paths[idx] = dst
                batch_ok += 1
            else:
                tmp.unlink(missing_ok=True)
                still_missing.append(item)
        if batch_ok > 0:
            _PROXY_POOL.mark_ok(p_idx, count=batch_ok)
        else:
            _PROXY_POOL.mark_bad(p_idx, cooldown=25.0)
        missing = still_missing

    if missing:
        def fetch_one(item: tuple[int, str, Path, Path]) -> tuple[int, Path]:
            idx, url, dst, tmp = item
            data = http_get_bytes(url, referer, cookie=cookie, user_agent=user_agent)
            tmp.write_bytes(data)
            tmp.replace(dst)
            return idx, dst

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(missing))) as pool:
            for idx, p in pool.map(fetch_one, missing):
                paths[idx] = p

    return [p for p in paths if p is not None]


def load_slice_metadata(paths: list[Path]) -> list[dict[str, Any]]:
    slices: list[dict[str, Any]] = []
    virt_y = 0.0
    row_y = 0
    for idx, path in enumerate(paths):
        with Image.open(path) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                raise RuntimeError(f"Invalid image size {im.size} at {path}")
            virt_h = float(h) * (VIRTUAL_WIDTH / float(w))
            align_h = max(1, int(round(float(h) * (float(ALIGN_WIDTH) / float(w)))))
            thumb = np.asarray(
                im.convert("L").resize((ALIGN_WIDTH, align_h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        slices.append(
            {
                "index": idx,
                "path": path,
                "width": w,
                "height": h,
                "virt_y0": virt_y,
                "virt_y1": virt_y + virt_h,
                "virt_h": virt_h,
                "row_y0": row_y,
                "row_y1": row_y + align_h,
                "align_h": align_h,
                "thumb": thumb,
            }
        )
        virt_y += virt_h
        row_y += align_h
    return slices


def corr_2d(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        # Resize shorter/taller slightly if within small tolerance
        im_b = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR)
        b = np.asarray(im_b, dtype=np.float32)
    af = a.ravel() - float(a.mean())
    bf = b.ravel() - float(b.mean())
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(af, bf) / denom)


def align_strips_and_build_mapper(
    raw_slices: list[dict[str, Any]],
    en_slices: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Align raw and English chapters in virtual coordinates (width normalized to 1000).
    Returns:
      {
        "mode": "per_strip" | "stitched_ncc" | "rejected",
        "reason": str,
        "coverage": float,
        "mean_corr": float,
        "valid_raw_slices": set[int],
        "anchors": [(r_virt, e_virt, ncc), ...],
        "map_fn": callable(y_raw_virt) -> (y_en_virt | None, local_corr)
      }
    """
    if not raw_slices or not en_slices:
        return {"mode": "rejected", "reason": "empty_slices", "coverage": 0.0, "mean_corr": 0.0}

    # 1. Fast path when slice counts match
    if len(raw_slices) == len(en_slices):
        strip_corrs: list[float] = []
        valid_indices: set[int] = set()
        for rs, es in zip(raw_slices, en_slices):
            ratio = es["virt_h"] / max(rs["virt_h"], 1.0)
            if not (0.94 <= ratio <= 1.06):
                strip_corrs.append(0.0)
                continue
            c = corr_2d(rs["thumb"], es["thumb"])
            strip_corrs.append(c)
            if c >= 0.82:
                valid_indices.add(rs["index"])

        good_frac = len(valid_indices) / len(raw_slices)
        if good_frac >= 0.70 and len(valid_indices) >= 2:
            def map_per_strip(y_raw_virt: float) -> tuple[float | None, float]:
                for idx, rs in enumerate(raw_slices):
                    if rs["virt_y0"] - 1e-6 <= y_raw_virt <= rs["virt_y1"] + 1e-6:
                        if idx not in valid_indices:
                            return None, strip_corrs[idx]
                        es = en_slices[idx]
                        frac = (y_raw_virt - rs["virt_y0"]) / max(rs["virt_h"], 1e-6)
                        return es["virt_y0"] + frac * es["virt_h"], strip_corrs[idx]
                return None, 0.0

            mean_corr = sum(strip_corrs[i] for i in valid_indices) / len(valid_indices)
            return {
                "mode": "per_strip",
                "reason": "ok",
                "coverage": round(good_frac, 3),
                "mean_corr": round(mean_corr, 4),
                "valid_raw_slices": valid_indices,
                "anchors": [],
                "map_fn": map_per_strip,
            }

    # 2. General re-sliced vertical stitch + vectorized NCC alignment
    R = np.concatenate([s["thumb"] for s in raw_slices], axis=0)
    E = np.concatenate([s["thumb"] for s in en_slices], axis=0)
    H_R, H_E = R.shape[0], E.shape[0]
    win_h = 64
    if H_R < win_h + 10 or H_E < win_h + 10:
        return {"mode": "rejected", "reason": "chapter_too_short", "coverage": 0.0, "mean_corr": 0.0}

    row_to_virt_r = VIRTUAL_WIDTH / float(ALIGN_WIDTH)
    row_to_virt_e = VIRTUAL_WIDTH / float(ALIGN_WIDTH)

    # Extract textured anchor patches from R
    candidates: list[tuple[int, np.ndarray]] = []
    for y0 in range(0, H_R - win_h + 1, 40):
        patch = R[y0 : y0 + win_h]
        if float(patch.std()) < 12.0:
            continue
        grad = float(np.mean(np.abs(np.diff(patch, axis=0))))
        if grad < 3.5:
            continue
        pf = patch.ravel() - float(patch.mean())
        norm = float(np.linalg.norm(pf))
        if norm < 1e-6:
            continue
        candidates.append((y0, pf / norm))

    if len(candidates) < 6:
        return {"mode": "rejected", "reason": f"too_few_textured_anchors:{len(candidates)}", "coverage": 0.0, "mean_corr": 0.0}

    # Global coarse search on up to 12 evenly spaced anchors across entire E to discover any leading banner offset
    probe_indices = sorted({int(round(i * (len(candidates) - 1) / min(11, len(candidates) - 1))) for i in range(min(12, len(candidates)))})
    E_windows = np.lib.stride_tricks.sliding_window_view(E, (win_h, ALIGN_WIDTH))[:, 0, :, :]
    E_step4 = E_windows[::4].reshape(-1, win_h * ALIGN_WIDTH)
    E_step4_mean = E_step4.mean(axis=1, keepdims=True)
    E_step4_centered = E_step4 - E_step4_mean
    E_step4_norm = np.linalg.norm(E_step4_centered, axis=1, keepdims=True) + 1e-6
    E_step4_unit = E_step4_centered / E_step4_norm

    offsets: list[float] = []
    for pi in probe_indices:
        ry, unit_p = candidates[pi]
        scores = E_step4_unit @ unit_p
        best_k = int(np.argmax(scores))
        if float(scores[best_k]) >= 0.80:
            offsets.append(float(best_k * 4 - ry))

    if not offsets:
        return {"mode": "rejected", "reason": "no_coarse_ncc_match", "coverage": 0.0, "mean_corr": 0.0}
    median_offset = float(np.median(offsets))

    # Fine matching around predicted position (ry + median_offset) within generous +/- 1200 rows (handles extra banners mid-chapter)
    search_pad = max(1200, int(0.18 * H_E))
    raw_matches: list[tuple[int, int, float]] = []
    for ry, unit_p in candidates:
        center = int(round(ry + median_offset))
        lo = max(0, center - search_pad)
        hi = min(len(E_windows), center + search_pad + 1)
        if hi <= lo:
            continue
        sub_step4 = E_windows[lo:hi:4].reshape(-1, win_h * ALIGN_WIDTH)
        if len(sub_step4) == 0:
            continue
        sc = sub_step4 - sub_step4.mean(axis=1, keepdims=True)
        sn = np.linalg.norm(sc, axis=1, keepdims=True) + 1e-6
        scores = (sc / sn) @ unit_p
        best_rel = int(np.argmax(scores))
        best_row_approx = lo + best_rel * 4

        # Refine at step 1 within +/- 6 rows
        r_lo = max(0, best_row_approx - 6)
        r_hi = min(len(E_windows), best_row_approx + 7)
        fine = E_windows[r_lo:r_hi].reshape(-1, win_h * ALIGN_WIDTH)
        fc = fine - fine.mean(axis=1, keepdims=True)
        fn = np.linalg.norm(fc, axis=1, keepdims=True) + 1e-6
        f_scores = (fc / fn) @ unit_p
        f_idx = int(np.argmax(f_scores))
        best_score = float(f_scores[f_idx])
        best_ey = r_lo + f_idx
        if best_score >= 0.78:
            raw_matches.append((ry, best_ey, best_score))

    if len(raw_matches) < 6:
        return {"mode": "rejected", "reason": f"few_raw_matches:{len(raw_matches)}", "coverage": 0.0, "mean_corr": 0.0}

    # Longest monotonic chain DP allowing slight local scale differences + banner gaps
    n_m = len(raw_matches)
    dp_score = [m[2] for m in raw_matches]
    prev_idx = [-1] * n_m
    for i in range(n_m):
        ri, ei, si = raw_matches[i]
        for j in range(max(0, i - 25), i):
            rj, ej, _ = raw_matches[j]
            dr = ri - rj
            de = ei - ej
            if dr <= 0 or de <= 0:
                continue
            slope = de / dr
            # Allow normal 0.88..1.12 scaling OR inserted scanlator credit banner up to ~350 rows
            if (0.88 <= slope <= 1.12) or (de >= 0.85 * dr and de <= dr + 350):
                cand = dp_score[j] + si
                if cand > dp_score[i]:
                    dp_score[i] = cand
                    prev_idx[i] = j

    end_i = int(np.argmax(dp_score))
    chain: list[tuple[int, int, float]] = []
    cur = end_i
    while cur >= 0:
        chain.append(raw_matches[cur])
        cur = prev_idx[cur]
    chain.reverse()

    # Keep anchors supported by at least one nearby neighbor with slope ~1.0
    consistent: list[tuple[int, int, float]] = []
    for i, (ri, ei, si) in enumerate(chain):
        has_local_partner = False
        for j, (rj, ej, _) in enumerate(chain):
            if i == j:
                continue
            dr = abs(ri - rj)
            de = abs(ei - ej)
            if 20 <= dr <= 320 and 0.90 <= (de / dr) <= 1.10:
                has_local_partner = True
                break
        if has_local_partner:
            consistent.append((ri, ei, si))

    if len(consistent) < 6:
        return {"mode": "rejected", "reason": f"few_consistent_anchors:{len(consistent)}", "coverage": 0.0, "mean_corr": 0.0}

    span_r = (consistent[-1][0] - consistent[0][0] + win_h) / max(float(H_R), 1.0)
    if span_r < 0.50:
        return {"mode": "rejected", "reason": f"low_coverage:{span_r:.2f}", "coverage": round(span_r, 3), "mean_corr": 0.0}

    anchors_virt = [
        ((ry + win_h * 0.5) * row_to_virt_r, (ey + win_h * 0.5) * row_to_virt_e, sc)
        for ry, ey, sc in consistent
    ]
    rx_arr = np.array([a[0] for a in anchors_virt], dtype=np.float64)
    ex_arr = np.array([a[1] for a in anchors_virt], dtype=np.float64)
    sc_arr = np.array([a[2] for a in anchors_virt], dtype=np.float64)

    def map_stitched(y_raw_virt: float) -> tuple[float | None, float]:
        margin = 1400.0
        if y_raw_virt < rx_arr[0] - margin or y_raw_virt > rx_arr[-1] + margin:
            return None, 0.0
        idx = int(np.searchsorted(rx_arr, y_raw_virt))
        if idx == 0:
            slope = (ex_arr[1] - ex_arr[0]) / max(rx_arr[1] - rx_arr[0], 1.0)
            slope = min(max(slope, 0.92), 1.08)
            return float(ex_arr[0] + (y_raw_virt - rx_arr[0]) * slope), float(sc_arr[0])
        if idx >= len(rx_arr):
            slope = (ex_arr[-1] - ex_arr[-2]) / max(rx_arr[-1] - rx_arr[-2], 1.0)
            slope = min(max(slope, 0.92), 1.08)
            return float(ex_arr[-1] + (y_raw_virt - rx_arr[-1]) * slope), float(sc_arr[-1])
        dr = rx_arr[idx] - rx_arr[idx - 1]
        de = ex_arr[idx] - ex_arr[idx - 1]
        local_corr = float(min(sc_arr[idx - 1], sc_arr[idx]))
        # Reject points spanning an unanchored huge jump or inserted banner discontinuity
        if dr > 4500.0 or not (0.85 <= (de / max(dr, 1.0)) <= 1.18):
            dist_left = abs(y_raw_virt - rx_arr[idx - 1])
            dist_right = abs(rx_arr[idx] - y_raw_virt)
            if min(dist_left, dist_right) <= 900.0:
                if dist_left <= dist_right:
                    return float(ex_arr[idx - 1] + (y_raw_virt - rx_arr[idx - 1])), float(sc_arr[idx - 1])
                return float(ex_arr[idx] + (y_raw_virt - rx_arr[idx])), float(sc_arr[idx])
            return None, 0.0
        t = (y_raw_virt - rx_arr[idx - 1]) / max(dr, 1.0)
        return float(ex_arr[idx - 1] + t * de), local_corr

    mean_corr = float(sc_arr.mean())
    return {
        "mode": "stitched_ncc",
        "reason": "ok",
        "coverage": round(span_r, 3),
        "mean_corr": round(mean_corr, 4),
        "valid_raw_slices": set(range(len(raw_slices))),
        "anchors": anchors_virt,
        "map_fn": map_stitched,
    }


def run_aidoku_ocr(ocr_bin: Path, lang: str, image_paths: list[Path]) -> list[dict[str, Any]]:
    if not image_paths:
        return []
    if _OCR_URL:
        payload = json.dumps({"lang": lang, "paths": [str(p) for p in image_paths]}).encode("utf-8")
        req = urllib.request.Request(
            _OCR_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    cmd = [str(ocr_bin), "--lang", lang, "--images"] + [str(p) for p in image_paths]
    out = subprocess.check_output(cmd, text=True, timeout=180)
    return json.loads(out)


def find_series_for_probe(
    base_url: str,
    api_url: str,
    series: dict[str, Any],
) -> tuple[dict[int, str], dict[int, str]]:
    raw_page = fetch_next_data(f"{base_url}{series['raw_url']}", base_url + "/")
    en_page = fetch_next_data(f"{base_url}{series['en_url']}", base_url + "/")
    raw_id = raw_page["initialManga"]["id"]
    en_id = en_page["initialManga"]["id"]
    raw_chs = http_get_json(f"{api_url}/titles/{raw_id}/chapters", base_url + "/")["data"]["chapters"]
    en_chs = http_get_json(f"{api_url}/titles/{en_id}/chapters", base_url + "/")["data"]["chapters"]
    r_map = {k: v["url"] for k, v in parse_chapter_map(raw_chs).items()}
    e_map = {k: v["url"] for k, v in parse_chapter_map(en_chs).items()}
    return r_map, e_map


def enrich_catalog_with_chapter_counts(
    catalog: list[dict[str, Any]],
    catalog_path: Path,
    base_url: str,
    api_url: str,
    max_pages: int = 25,
) -> list[dict[str, Any]]:
    if all("raw_max_chapter" in item for item in catalog):
        return catalog

    raw_max_by_url: dict[str, int] = {}
    for page in range(1, max_pages + 1):
        try:
            d = http_get_json(
                f"{api_url}/titles/search?is_raw=true&sort=popular&page={page}",
                base_url + "/",
            )
        except Exception:
            break
        items = d.get("data", {}).get("items", [])
        if not items:
            break
        for it in items:
            max_ch = 0
            for lc in it.get("latest_chapters") or []:
                m = re.search(r"chapter\s+(\d+)", str(lc.get("name") or ""), re.I)
                if m:
                    max_ch = max(max_ch, int(m.group(1)))
            raw_max_by_url[str(it.get("url") or "")] = max_ch
        if not d.get("data", {}).get("pagination", {}).get("has_next"):
            break

    enriched = []
    for item in catalog:
        updated = dict(item)
        updated["raw_max_chapter"] = raw_max_by_url.get(item["raw_url"], updated.get("raw_max_chapter", 0))
        updated.setdefault("is_mtl", False)
        enriched.append(updated)
    catalog_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    n_50 = sum(1 for x in enriched if int(x.get("raw_max_chapter", 0)) >= 50)
    print(f"[catalog] Enriched {len(enriched)} series ({n_50} with 50+ chapters) -> {catalog_path}", flush=True)
    return enriched


def to_virtual_bubbles(
    ocr_results: list[dict[str, Any]],
    slices: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    bubbles: list[dict[str, Any]] = []
    for res, sl in zip(ocr_results, slices):
        virt0 = sl["virt_y0"]
        virt_h = sl["virt_h"]
        for b in res.get("bubbles", []):
            y0 = virt0 + float(b["y"]) * virt_h
            bh = float(b["h"]) * virt_h
            bubbles.append(
                {
                    "slice_idx": sl["index"],
                    "slice_path": str(sl["path"]),
                    "slice_w": int(sl["width"]),
                    "slice_h": int(sl["height"]),
                    "x": float(b["x"]),
                    "y_norm": float(b["y"]),
                    "w": float(b["w"]),
                    "h_norm": float(b["h"]),
                    "y0_virt": y0,
                    "y1_virt": y0 + bh,
                    "h_virt": bh,
                    "mid_x": float(b["x"]) + float(b["w"]) * 0.5,
                    "mid_y_virt": y0 + bh * 0.5,
                    "text": str(b["text"]).strip(),
                }
            )
    return bubbles


def is_valid_pre_pair(src_text: str, en_text: str, src_lang: str = "ko") -> bool:
    if len(src_text) < 2 or len(en_text) < 2:
        return False
    if not ASCII_LETTER_RE.search(en_text):
        return False
    if CJK_OR_HANGUL_RE.search(en_text) or NON_LATIN_GARBAGE_RE.search(en_text):
        return False
    if WATERMARK_RE.search(src_text) or WATERMARK_RE.search(en_text):
        return False

    if src_lang == "ko":
        if not HANGUL_RE.search(src_text):
            return False
        ratio = len(en_text) / max(len(src_text), 1)
        return 0.22 <= ratio <= 9.0

    if src_lang == "es":
        if not LATIN_LETTER_RE.search(src_text):
            return False
        if CJK_OR_HANGUL_RE.search(src_text) or NON_LATIN_GARBAGE_RE.search(src_text):
            return False
        if PT_LEAK_RE.search(src_text):
            return False
        ratio = len(en_text) / max(len(src_text), 1)
        if not (0.35 <= ratio <= 3.0):
            return False
        if len(src_text) >= 12:
            sim = difflib.SequenceMatcher(None, src_text.lower(), en_text.lower()).ratio()
            if sim >= 0.88:
                return False
        return True

    return False


def padded_iou(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
    pad_x: float, pad_y: float,
) -> float:
    ax0p, ax1p = ax0 - pad_x, ax1 + pad_x
    ay0p, ay1p = ay0 - pad_y, ay1 + pad_y
    bx0p, bx1p = bx0 - pad_x, bx1 + pad_x
    by0p, by1p = by0 - pad_y, by1 + pad_y

    ix0 = max(ax0p, bx0p)
    iy0 = max(ay0p, by0p)
    ix1 = min(ax1p, bx1p)
    iy1 = min(ay1p, by1p)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (ax1p - ax0p) * (ay1p - ay0p))
    area_b = max(1e-9, (bx1p - bx0p) * (by1p - by0p))
    return inter / max(1e-9, area_a + area_b - inter)


def match_bubbles(
    raw_bubbles: list[dict[str, Any]],
    en_bubbles: list[dict[str, Any]],
    alignment: dict[str, Any],
    src_lang: str = "ko",
) -> list[dict[str, Any]]:
    map_fn = alignment["map_fn"]
    candidates: list[tuple[float, int, int, float]] = []

    raw_scores_list: dict[int, list[tuple[float, int]]] = {}
    en_scores_list: dict[int, list[tuple[float, int]]] = {}

    for ri, rb in enumerate(raw_bubbles):
        mapped_mid, local_corr = map_fn(rb["mid_y_virt"])
        if mapped_mid is None:
            continue
        mapped_y0, _ = map_fn(rb["y0_virt"])
        mapped_y1, _ = map_fn(rb["y1_virt"])
        if mapped_y0 is None or mapped_y1 is None:
            bh_half = rb["h_virt"] * 0.5
            mapped_y0 = mapped_mid - bh_half
            mapped_y1 = mapped_mid + bh_half
        if mapped_y1 < mapped_y0:
            mapped_y0, mapped_y1 = mapped_y1, mapped_y0

        rx0, rx1 = rb["x"], rb["x"] + rb["w"]
        rh = max(20.0, mapped_y1 - mapped_y0)

        for ei, eb in enumerate(en_bubbles):
            dy_abs = abs(mapped_mid - eb["mid_y_virt"])
            if dy_abs > 180.0:
                continue
            dx_abs = abs(rb["mid_x"] - eb["mid_x"])
            if dx_abs > 0.32:
                continue

            pad_y = max(35.0, 0.35 * max(rh, eb["h_virt"]))
            ex0, ex1 = eb["x"], eb["x"] + eb["w"]
            # Convert x to same scale (~1000) for unified aspect-correct IoU
            iou = padded_iou(
                rx0 * VIRTUAL_WIDTH, mapped_y0, rx1 * VIRTUAL_WIDTH, mapped_y1,
                ex0 * VIRTUAL_WIDTH, eb["y0_virt"], ex1 * VIRTUAL_WIDTH, eb["y1_virt"],
                pad_x=0.04 * VIRTUAL_WIDTH,
                pad_y=pad_y,
            )
            if iou <= 0.04:
                continue
            score = iou - 0.5 * dx_abs - 1.5 * (dy_abs / VIRTUAL_WIDTH)
            candidates.append((score, ri, ei, local_corr))
            raw_scores_list.setdefault(ri, []).append((score, ei))
            en_scores_list.setdefault(ei, []).append((score, ri))

    # Reject ambiguous bubbles where a second candidate is nearly tied
    ambiguous_raw: set[int] = set()
    for ri, slist in raw_scores_list.items():
        if len(slist) >= 2:
            slist.sort(reverse=True)
            if slist[0][0] - slist[1][0] < 0.08 and slist[1][0] > 0.15:
                ambiguous_raw.add(ri)

    ambiguous_en: set[int] = set()
    for ei, slist in en_scores_list.items():
        if len(slist) >= 2:
            slist.sort(reverse=True)
            if slist[0][0] - slist[1][0] < 0.08 and slist[1][0] > 0.15:
                ambiguous_en.add(ei)

    candidates.sort(key=lambda t: t[0], reverse=True)
    used_r: set[int] = set()
    used_e: set[int] = set()
    matched: list[tuple[int, int, float, float]] = []

    for score, ri, ei, local_corr in candidates:
        if ri in used_r or ei in used_e:
            continue
        if ri in ambiguous_raw or ei in ambiguous_en:
            continue
        used_r.add(ri)
        used_e.add(ei)
        matched.append((ri, ei, score, local_corr))

    # Sort in reading order (original Korean bubble sequence)
    matched.sort(key=lambda x: x[0])

    pairs: list[dict[str, Any]] = []
    for ri, ei, score, local_corr in matched:
        rb = raw_bubbles[ri]
        eb = en_bubbles[ei]
        if not is_valid_pre_pair(rb["text"], eb["text"], src_lang=src_lang):
            continue
        item: dict[str, Any] = {
            "pair_idx": len(pairs),
            "src_lang": src_lang,
            "src_text": rb["text"],
            "raw_bubble_idx": ri,
            "en_bubble_idx": ei,
            "en_ocr_raw": eb["text"],
            "match_score": round(score, 4),
            "strip_corr": round(local_corr, 4),
            "raw_slice": rb["slice_path"],
            "raw_rect": [round(rb["x"], 4), round(rb["y_norm"], 4), round(rb["w"], 4), round(rb["h_norm"], 4)],
            "en_slice": eb["slice_path"],
            "en_rect": [round(eb["x"], 4), round(eb["y_norm"], 4), round(eb["w"], 4), round(eb["h_norm"], 4)],
        }
        if src_lang == "ko":
            item["ko"] = rb["text"]
        pairs.append(item)
    return pairs


def determine_chapter_source_language(
    raw_ocr: list[dict[str, Any]],
    raw_paths: list[Path],
    ocr_bin: Path,
    src_lang_mode: str,
) -> tuple[str | None, list[dict[str, Any]], str]:
    """Resolve chapter dominant source language (`ko` or `es`) cleanly across slices."""
    lang_slices: Counter[str] = Counter()
    lang_bubbles: Counter[str] = Counter()
    for r in raw_ocr:
        dl = r.get("detected_lang") or "other"
        lang_slices[dl] += 1
        lang_bubbles[dl] += len(r.get("bubbles") or [])

    if lang_slices.get("pt", 0) >= 2:
        return None, raw_ocr, f"portuguese_slices:{dict(lang_slices)}"

    ko_b = lang_bubbles.get("ko", 0)
    es_b = lang_bubbles.get("es", 0)
    if src_lang_mode == "ko":
        if ko_b < 12 or lang_slices.get("ko", 0) < 2:
            return None, raw_ocr, f"not_enough_ko:{dict(lang_bubbles)}"
        chap_lang = "ko"
    elif src_lang_mode == "es":
        if es_b < 12 or lang_slices.get("es", 0) < 2:
            return None, raw_ocr, f"not_enough_es:{dict(lang_bubbles)}"
        chap_lang = "es"
    else:
        if ko_b >= max(12, es_b) and lang_slices.get("ko", 0) >= 2:
            chap_lang = "ko"
        elif es_b >= max(12, ko_b) and lang_slices.get("es", 0) >= 2:
            chap_lang = "es"
        else:
            return None, raw_ocr, f"unsupported_lang_or_low_yield:{dict(lang_bubbles)}"

    # Keep only slices matching chap_lang; for ko also recover sparse 1-2 bubble "other" slices.
    sparse_indices: list[int] = []
    cleaned_ocr: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_ocr):
        dl = r.get("detected_lang") or "other"
        if dl == chap_lang:
            cleaned_ocr.append(r)
        else:
            if chap_lang == "ko" and dl == "other":
                sparse_indices.append(idx)
            cleaned_ocr.append({**r, "bubbles": []})

    if chap_lang == "ko" and sparse_indices:
        sparse_paths = [raw_paths[i] for i in sparse_indices]
        sparse_ocr = run_aidoku_ocr(ocr_bin, "ko", sparse_paths)
        for idx, sr in zip(sparse_indices, sparse_ocr):
            if sr.get("bubbles"):
                cleaned_ocr[idx] = sr

    if chap_lang == "es":
        all_txt = " ".join(b["text"] for r in cleaned_ocr for b in r.get("bubbles", []))
        pt_hits = len(PT_LEAK_RE.findall(all_txt))
        es_hits = len(ES_MARKER_RE.findall(all_txt))
        if pt_hits >= 2 and pt_hits >= es_hits:
            return None, raw_ocr, f"pt_chapter_markers:pt={pt_hits},es={es_hits}"
        if es_hits < 3 and pt_hits > 0:
            return None, raw_ocr, f"weak_es_with_pt:pt={pt_hits},es={es_hits}"

    return chap_lang, cleaned_ocr, "ok"


def process_chapter(
    series: dict[str, Any],
    chapter_num: int,
    raw_ch_url: str,
    en_ch_url: str,
    base_url: str,
    work_dir: Path,
    ocr_bin: Path,
    src_lang_mode: str = "auto",
    cache_filename: str = "aligned_chapter_v2.json",
    delete_images_after_ocr: bool = False,
    protected_slugs: set[str] | None = None,
) -> dict[str, Any]:
    slug = series["slug"]
    ch_dir = work_dir / "raw_cache" / slug / f"ch_{chapter_num}"
    raw_dir = ch_dir / "raw"
    en_dir = ch_dir / "en"
    meta_path = ch_dir / cache_filename

    def _maybe_cleanup_images() -> None:
        if delete_images_after_ocr and slug not in (protected_slugs or set()):
            shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.rmtree(en_dir, ignore_errors=True)

    if meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if src_lang_mode in ("auto", cached.get("src_lang")):
            _maybe_cleanup_images()
            return cached

    v1_meta_path = ch_dir / "aligned_chapter.json"
    raw_existing = sorted(p for p in raw_dir.glob("*") if p.is_file() and not p.name.endswith(".tmp")) if raw_dir.exists() else []
    en_existing = sorted(p for p in en_dir.glob("*") if p.is_file() and not p.name.endswith(".tmp")) if en_dir.exists() else []

    cache_complete = False
    if raw_existing and en_existing and v1_meta_path.exists():
        v1_meta = json.loads(v1_meta_path.read_text(encoding="utf-8"))
        if (
            len(raw_existing) >= int(v1_meta.get("raw_slice_count", 0)) > 0
            and len(en_existing) >= int(v1_meta.get("en_slice_count", 0)) > 0
        ):
            cache_complete = True

    if cache_complete:
        raw_paths = raw_existing
        en_paths = en_existing
    else:
        raw_props = fetch_next_data(f"{base_url}{raw_ch_url}", base_url + "/")
        en_props = fetch_next_data(f"{base_url}{en_ch_url}", base_url + "/")
        raw_imgs = raw_props.get("initialChapter", {}).get("images") or []
        en_imgs = en_props.get("initialChapter", {}).get("images") or []
        if not raw_imgs or not en_imgs:
            _maybe_cleanup_images()
            return {"slug": slug, "chapter": chapter_num, "status": "empty_images", "pairs": []}
        raw_paths = download_chapter_images(raw_imgs, raw_dir, base_url + "/")
        en_paths = download_chapter_images(en_imgs, en_dir, base_url + "/")

    raw_slices = load_slice_metadata(raw_paths)
    en_slices = load_slice_metadata(en_paths)

    alignment = align_strips_and_build_mapper(raw_slices, en_slices)
    if alignment["mode"] == "rejected":
        result = {
            "slug": slug,
            "title": series["title"],
            "genres": series.get("genres", []),
            "chapter": chapter_num,
            "status": "rejected",
            "reason": alignment["reason"],
            "raw_slice_count": len(raw_slices),
            "en_slice_count": len(en_slices),
            "raw_bubble_count": 0,
            "en_bubble_count": 0,
            "pairs": [],
        }
        ch_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        _maybe_cleanup_images()
        return result

    raw_ocr = run_aidoku_ocr(ocr_bin, "auto", raw_paths)
    chap_lang, filtered_ocr, lang_reason = determine_chapter_source_language(
        raw_ocr, raw_paths, ocr_bin, src_lang_mode
    )
    if chap_lang is None:
        result = {
            "slug": slug,
            "title": series["title"],
            "genres": series.get("genres", []),
            "chapter": chapter_num,
            "status": "non_target_or_low_yield",
            "reason": lang_reason,
            "align_mode": alignment["mode"],
            "coverage": alignment["coverage"],
            "mean_corr": alignment["mean_corr"],
            "raw_slice_count": len(raw_slices),
            "en_slice_count": len(en_slices),
            "raw_bubble_count": 0,
            "en_bubble_count": 0,
            "pairs": [],
        }
        ch_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        _maybe_cleanup_images()
        return result

    raw_bubbles = to_virtual_bubbles(filtered_ocr, raw_slices)
    if len(raw_bubbles) < 12:
        result = {
            "slug": slug,
            "title": series["title"],
            "genres": series.get("genres", []),
            "chapter": chapter_num,
            "src_lang": chap_lang,
            "status": "non_target_or_low_yield",
            "reason": f"low_raw_{chap_lang}_bubbles:{len(raw_bubbles)}",
            "align_mode": alignment["mode"],
            "coverage": alignment["coverage"],
            "mean_corr": alignment["mean_corr"],
            "raw_slice_count": len(raw_slices),
            "en_slice_count": len(en_slices),
            "raw_bubble_count": len(raw_bubbles),
            "en_bubble_count": 0,
            "pairs": [],
        }
        ch_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        _maybe_cleanup_images()
        return result

    en_ocr = run_aidoku_ocr(ocr_bin, "en", en_paths)
    en_bubbles = to_virtual_bubbles(en_ocr, en_slices)
    pairs = match_bubbles(raw_bubbles, en_bubbles, alignment, src_lang=chap_lang)

    status = "ok"
    reason = "ok"
    min_raw_frac = 0.30 if chap_lang == "ko" else 0.25
    if len(raw_bubbles) < max(12, int(min_raw_frac * len(en_bubbles))) or len(pairs) < 10:
        status = "non_target_or_low_yield"
        reason = f"low_yield_{chap_lang}:raw_b={len(raw_bubbles)},en_b={len(en_bubbles)},pairs={len(pairs)}"

    if chap_lang == "es" and status == "ok":
        ident = sum(
            1
            for p in pairs
            if difflib.SequenceMatcher(None, p["src_text"].lower(), p["en_ocr_raw"].lower()).ratio() >= 0.85
        )
        if ident > max(3, int(0.30 * len(pairs))):
            status = "non_target_or_low_yield"
            reason = f"es_identical_to_en:{ident}/{len(pairs)}"

    result = {
        "slug": slug,
        "title": series["title"],
        "genres": series.get("genres", []),
        "chapter": chapter_num,
        "src_lang": chap_lang,
        "status": status,
        "reason": reason,
        "align_mode": alignment["mode"],
        "coverage": alignment["coverage"],
        "mean_corr": alignment["mean_corr"],
        "raw_slice_count": len(raw_slices),
        "en_slice_count": len(en_slices),
        "raw_bubble_count": len(raw_bubbles),
        "en_bubble_count": len(en_bubbles),
        "pairs": pairs if status == "ok" else [],
    }
    ch_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    _maybe_cleanup_images()
    return result


def gather_series_chapter_tasks(
    series_list: list[dict[str, Any]],
    base_url: str,
    api_url: str,
    max_chapters_per_series: int,
    min_overlap: int = 4,
) -> list[tuple[dict[str, Any], int, str, str]]:
    tasks: list[tuple[dict[str, Any], int, str, str]] = []
    for s in series_list:
        try:
            raw_page = fetch_next_data(f"{base_url}{s['raw_url']}", base_url + "/")
            en_page = fetch_next_data(f"{base_url}{s['en_url']}", base_url + "/")
            raw_id = raw_page["initialManga"]["id"]
            en_id = en_page["initialManga"]["id"]
            raw_chs = http_get_json(f"{api_url}/titles/{raw_id}/chapters", base_url + "/")["data"]["chapters"]
            en_chs = http_get_json(f"{api_url}/titles/{en_id}/chapters", base_url + "/")["data"]["chapters"]
            r_map = parse_chapter_map(raw_chs)
            e_map = parse_chapter_map(en_chs)
            common = sorted(set(r_map.keys()) & set(e_map.keys()))
            if len(common) < min_overlap:
                print(f"  [skip] {s['slug']}: only {len(common)} common chapters (<{min_overlap})", flush=True)
                continue
            chosen = pick_spaced_chapters(common, max_chapters_per_series)
            print(f"  [series] {s['slug']} ({','.join(s.get('genres', [])[:3])}): {len(common)} common ch -> sampled {chosen}", flush=True)
            for ch_num in chosen:
                tasks.append((s, ch_num, r_map[ch_num]["url"], e_map[ch_num]["url"]))
        except Exception as exc:
            print(f"  [warn] failed chapter lookup for {s['slug']}: {exc}", flush=True)
    return tasks


def probe_series_languages(
    catalog: list[dict[str, Any]],
    base_url: str,
    api_url: str,
    work_dir: Path,
    ocr_bin: Path,
    probe_cache_path: Path,
    initial_limit: int = 160,
    min_es_series: int = 16,
    workers: int = 6,
    delete_probe_images: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Fast 2-slice probe of 3 spaced chapters per series to discover Spanish vs Korean
    runs (prioritizing 50+ chapter series, automatically widening if needed).
    """
    probe_data: dict[str, dict[str, Any]] = {}
    if probe_cache_path.exists():
        probe_data = json.loads(probe_cache_path.read_text(encoding="utf-8"))

    # Prioritize 50+ chapter non-MTL series, diverse genres
    non_mtl = [s for s in catalog if not s.get("is_mtl")]
    sorted_cat = sorted(
        non_mtl,
        key=lambda s: (-(int(s.get("raw_max_chapter", 0)) >= 50), -int(s.get("raw_max_chapter", 0)), s["slug"]),
    )

    def probe_one(s: dict[str, Any]) -> dict[str, Any]:
        slug = s["slug"]
        if slug in probe_data and "probes" in probe_data[slug] and not probe_data[slug].get("error"):
            return probe_data[slug]
        try:
            r_map, e_map = find_series_for_probe(base_url, api_url, s)
            common = sorted(set(r_map.keys()) & set(e_map.keys()))
            if len(common) < 4:
                return {"slug": slug, "common": [], "r_map": {}, "e_map": {}, "probes": []}
            # Probe early (skip ch1 when long), middle, and late chapters
            picks = [common[min(2, len(common) - 1)], common[len(common) // 2], common[max(0, len(common) - 2)]]
            picks = list(dict.fromkeys(picks))
            probes: list[dict[str, Any]] = []
            for ch in picks:
                try:
                    raw_props = fetch_next_data(f"{base_url}{r_map[ch]}", base_url + "/")
                    imgs = raw_props.get("initialChapter", {}).get("images") or []
                    if not imgs:
                        continue
                    slice_idxs = [1, len(imgs) // 2] if len(imgs) >= 4 else ([0, 1] if len(imgs) >= 2 else [0])
                    slice_urls = [imgs[i] for i in dict.fromkeys(slice_idxs)]
                    tmp_dir = work_dir / "raw_cache" / "_probe" / slug / f"ch_{ch}"
                    dl_paths = download_chapter_images(slice_urls, tmp_dir, base_url + "/")
                    ocr_res = run_aidoku_ocr(ocr_bin, "auto", dl_paths)
                    if delete_probe_images:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    langs = Counter(r.get("detected_lang") or "other" for r in ocr_res)
                    n_es = sum(len(r.get("bubbles") or []) for r in ocr_res if r.get("detected_lang") == "es")
                    n_ko = sum(len(r.get("bubbles") or []) for r in ocr_res if r.get("detected_lang") == "ko")
                    if langs.get("pt", 0) >= 1 and n_es == 0:
                        dom = "pt"
                    elif n_es >= 3 and n_es >= n_ko:
                        dom = "es"
                    elif n_ko >= 3:
                        dom = "ko"
                    else:
                        dom = langs.most_common(1)[0][0] if langs else "other"
                    probes.append({"ch": ch, "lang": dom, "n_ko": n_ko, "n_es": n_es})
                except Exception:
                    continue
            return {
                "slug": slug,
                "common": common,
                "r_map": {str(k): v for k, v in r_map.items()},
                "e_map": {str(k): v for k, v in e_map.items()},
                "probes": probes,
            }
        except Exception as exc:
            return {"slug": slug, "common": [], "r_map": {}, "e_map": {}, "probes": [], "error": redact_proxy(str(exc))}

    def run_batch(batch: list[dict[str, Any]]) -> None:
        todo = [
            s
            for s in batch
            if s["slug"] not in probe_data or "probes" not in probe_data[s["slug"]] or probe_data[s["slug"]].get("error")
        ]
        if not todo:
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(probe_one, s) for s in todo]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                probe_data[res["slug"]] = res
                if idx % 10 == 0 or idx == len(todo):
                    probe_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = probe_cache_path.with_suffix(".json.tmp")
                    tmp_p.write_text(json.dumps(probe_data, indent=2, ensure_ascii=False), encoding="utf-8")
                    tmp_p.replace(probe_cache_path)
                    es_n = sum(1 for v in probe_data.values() if any(p["lang"] == "es" for p in v.get("probes", [])))
                    p_stat = f" proxy=({_PROXY_POOL.stats_line()})" if _PROXY_POOL else ""
                    print(f"  [probe] {idx}/{len(todo)} checked (ES-hit series={es_n}){p_stat}", flush=True)

    print(f"[probe] Probing first {min(initial_limit, len(sorted_cat))} series (prioritizing 50+ chapters)...", flush=True)
    run_batch(sorted_cat[:initial_limit])

    es_hit_series = sum(
        1 for v in probe_data.values() if any(p["lang"] == "es" and p["n_es"] >= 4 for p in v.get("probes", []))
    )
    if es_hit_series < min_es_series and len(sorted_cat) > initial_limit:
        print(f"[probe] Only {es_hit_series} ES series found (<{min_es_series}); widening probe to all {len(sorted_cat)} catalog series...", flush=True)
        run_batch(sorted_cat[initial_limit:])

    return probe_data


def _normalize_existing_ok_chapter(row: dict[str, Any]) -> dict[str, Any]:
    lang = row.get("src_lang") or "ko"
    norm_pairs = []
    for p in row.get("pairs", []):
        src_txt = p.get("src_text") or p.get("ko") or ""
        np = {**p, "src_lang": p.get("src_lang") or lang, "src_text": src_txt}
        if np["src_lang"] == "ko":
            np["ko"] = src_txt
        norm_pairs.append(np)
    return {**row, "src_lang": lang, "pairs": norm_pairs}


def run_bilingual_50plus_harvest(
    args: argparse.Namespace,
    catalog: list[dict[str, Any]],
    catalog_path: Path,
) -> None:
    base_url = args.base_url.rstrip("/")
    api_url = args.api_url.rstrip("/")
    catalog = enrich_catalog_with_chapter_counts(catalog, catalog_path, base_url, api_url, max_pages=args.discover_pages)
    by_slug = {s["slug"]: s for s in catalog}

    # Step A: Load existing harvested chapters & re-evaluate cached non_korean chapters for Spanish
    existing_jsonl = args.work_dir / "datasets" / "harvested_chapters.jsonl"
    merged_chapters: dict[tuple[str, int, str], dict[str, Any]] = {}
    tried_keys: set[tuple[str, int]] = set()
    cached_non_ko_items: list[tuple[dict[str, Any], int]] = []

    if existing_jsonl.exists():
        with existing_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                slug = row["slug"]
                ch = int(row["chapter"])
                tried_keys.add((slug, ch))
                if row.get("status") == "ok":
                    nr = _normalize_existing_ok_chapter(row)
                    merged_chapters[(slug, ch, nr["src_lang"])] = nr
                elif row.get("status") == "non_korean_or_low_yield" and slug in by_slug:
                    ch_dir = args.work_dir / "raw_cache" / slug / f"ch_{ch}"
                    if (ch_dir / "raw").exists() and (ch_dir / "en").exists():
                        cached_non_ko_items.append((by_slug[slug], ch))

    print(
        f"[bilingual] Preserved {len(merged_chapters)} existing KO chapters "
        f"({sum(len(r['pairs']) for r in merged_chapters.values())} pairs). "
        f"Re-checking {len(cached_non_ko_items)} cached non-KO chapters for ES (zero downloads)...",
        flush=True,
    )

    if cached_non_ko_items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    process_chapter,
                    s,
                    ch,
                    "",
                    "",
                    base_url,
                    args.work_dir,
                    args.ocr_bin,
                    "es",
                    "aligned_chapter_v2.json",
                )
                for s, ch in cached_non_ko_items
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res.get("status") == "ok" and res.get("src_lang") == "es":
                    key = (res["slug"], int(res["chapter"]), "es")
                    merged_chapters[key] = res
                    print(f"  [recovered-es] {res['slug']} ch{res['chapter']}: pairs={len(res['pairs'])}", flush=True)

    # Step B: Probe 50+ch + catalog series for Spanish & deep Korean candidates
    probe_cache_path = args.work_dir / "catalog" / "language_probe_v1.json"
    probe_data = probe_series_languages(
        catalog,
        base_url=base_url,
        api_url=api_url,
        work_dir=args.work_dir,
        ocr_bin=args.ocr_bin,
        probe_cache_path=probe_cache_path,
        initial_limit=args.probe_limit,
        min_es_series=16,
        workers=max(4, args.workers),
    )

    # Rank Spanish candidates (prioritize 2+ ES probe hits & 50+ chapters, plus recovered cached ES series)
    recovered_es_counts = Counter(r["slug"] for r in merged_chapters.values() if r.get("src_lang") == "es")
    es_scored: list[tuple[tuple[int, int, int, int], dict[str, Any], dict[str, Any]]] = []
    ko_50plus: list[tuple[int, dict[str, Any], dict[str, Any]]] = []

    for slug, pd in probe_data.items():
        if slug not in by_slug or not pd.get("common"):
            continue
        s = by_slug[slug]
        common = pd["common"]
        probes = pd.get("probes", [])
        es_hits = sum(1 for p in probes if p.get("lang") == "es" and p.get("n_es", 0) >= 4)
        pt_hits = sum(1 for p in probes if p.get("lang") == "pt")
        ko_hits = sum(1 for p in probes if p.get("lang") == "ko" and p.get("n_ko", 0) >= 4)
        rec_es = recovered_es_counts.get(slug, 0)

        if (es_hits >= 1 or rec_es >= 1) and pt_hits <= 1:
            is_50 = 1 if len(common) >= 50 else 0
            es_scored.append(((es_hits + min(rec_es, 2), is_50, len(common), s["slug"]), s, pd))
        elif len(common) >= 50 and ko_hits >= 2 and pt_hits == 0:
            ko_50plus.append((len(common), s, pd))

    es_scored.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[0][3]))
    # Pick diverse 50+ch KO series prioritizing distinct primary genres
    ko_50plus.sort(key=lambda x: (-x[0], x[1]["slug"]))
    print(f"[plan] Found {len(es_scored)} ES candidate series and {len(ko_50plus)} 50+ch KO series", flush=True)

    # Step C1: Harvest ES -> EN chapters interleaved across series so diversity stays high
    es_by_series: list[list[tuple[dict[str, Any], int, str, str]]] = []
    for (hits, _is50, n_com, _), s, pd in es_scored[:24]:
        common = pd["common"]
        r_map = pd["r_map"]
        e_map = pd["e_map"]
        cap = args.es_ch_per_50plus if n_com >= 50 else min(16, len(common))
        if hits == 1 and n_com < 50:
            cap = min(cap, 10)
        chosen = [c for c in pick_spaced_chapters(common, cap + 6) if (s["slug"], c) not in tried_keys][:cap]
        s_list = [(s, c, r_map[str(c)], e_map[str(c)]) for c in chosen if str(c) in r_map and str(c) in e_map]
        if s_list:
            es_by_series.append(s_list)

    es_tasks: list[tuple[dict[str, Any], int, str, str]] = []
    max_es_len = max((len(lst) for lst in es_by_series), default=0)
    for idx in range(max_es_len):
        for lst in es_by_series:
            if idx < len(lst):
                es_tasks.append(lst[idx])

    # Step C2: Select genre-diverse 50+ch KO series and pick additional spaced chapters interleaved
    selected_ko_series: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_genres: set[str] = set()
    for _, s, pd in ko_50plus:
        if len(selected_ko_series) >= args.ko_50plus_series:
            break
        gs = [g for g in s.get("genres", []) if g not in ("Adult", "Mature", "Drama", "Romance")]
        primary = gs[0] if gs else (s.get("genres") or ["General"])[0]
        if primary not in seen_genres or len(selected_ko_series) >= 6:
            seen_genres.add(primary)
            selected_ko_series.append((s, pd))

    ko_by_series: list[list[tuple[dict[str, Any], int, str, str]]] = []
    for s, pd in selected_ko_series:
        common = pd["common"]
        r_map = pd["r_map"]
        e_map = pd["e_map"]
        chosen = [c for c in pick_spaced_chapters(common, args.ko_ch_per_50plus + 8) if (s["slug"], c) not in tried_keys][: args.ko_ch_per_50plus]
        print(f"  [ko-50+ch] {s['slug']} ({len(common)} common ch) -> +{len(chosen)} ch", flush=True)
        s_list = [(s, c, r_map[str(c)], e_map[str(c)]) for c in chosen if str(c) in r_map and str(c) in e_map]
        if s_list:
            ko_by_series.append(s_list)

    ko_tasks: list[tuple[dict[str, Any], int, str, str]] = []
    max_ko_len = max((len(lst) for lst in ko_by_series), default=0)
    for idx in range(max_ko_len):
        for lst in ko_by_series:
            if idx < len(lst):
                ko_tasks.append(lst[idx])

    def run_task_wave(
        wave_tasks: list[tuple[dict[str, Any], int, str, str]],
        mode: str,
        target_new_pairs: int,
    ) -> None:
        if not wave_tasks:
            return
        print(f"[harvest-{mode}] Processing up to {len(wave_tasks)} chapters (target_pairs={target_new_pairs}, workers={args.workers})...", flush=True)
        # Process in chunks of 28 so we can stop early once target_new_pairs is comfortably met
        added_pairs = sum(len(r["pairs"]) for r in merged_chapters.values() if r.get("src_lang") == mode) if mode == "es" else 0
        chunk_sz = 28
        for i0 in range(0, len(wave_tasks), chunk_sz):
            if added_pairs >= target_new_pairs:
                break
            chunk = wave_tasks[i0 : i0 + chunk_sz]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        process_chapter,
                        s,
                        ch,
                        r_url,
                        e_url,
                        base_url,
                        args.work_dir,
                        args.ocr_bin,
                        mode,
                        "aligned_chapter_v2.json",
                    )
                    for s, ch, r_url, e_url in chunk
                ]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if res.get("status") == "ok" and res.get("src_lang") == mode:
                        key = (res["slug"], int(res["chapter"]), mode)
                        if key not in merged_chapters:
                            merged_chapters[key] = res
                            added_pairs += len(res["pairs"])
                        print(f"  [{mode}-ok] {res['slug']} ch{res['chapter']}: pairs={len(res['pairs'])} (running {mode}={added_pairs})", flush=True)
                    else:
                        print(f"  [{mode}-skip] {res.get('slug')} ch{res.get('chapter')}: {res.get('status')} ({res.get('reason')})", flush=True)

    run_task_wave(es_tasks, "es", target_new_pairs=args.es_target_pairs)
    run_task_wave(ko_tasks, "ko", target_new_pairs=args.ko_extra_target_pairs)

    out_jsonl = args.work_dir / "datasets" / "harvested_chapters_bilingual.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ordered_rows = [merged_chapters[k] for k in sorted(merged_chapters.keys())]
    with out_jsonl.open("w", encoding="utf-8") as f:
        for res in ordered_rows:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    for lang in ("ko", "es"):
        sub = [r for r in ordered_rows if r.get("src_lang") == lang]
        n_series = len({r["slug"] for r in sub})
        n_pairs = sum(len(r["pairs"]) for r in sub)
        print(f"[bilingual-summary] {lang.upper()}: series={n_series}, ok_chapters={len(sub)}, raw_pairs={n_pairs}", flush=True)
    print(f"[bilingual-summary] Saved -> {out_jsonl}", flush=True)


def _interleaved_all_chapters(common: list[int], skip_chapters: set[int]) -> list[int]:
    """Order remaining chapters so early waves sweep early/middle/late arcs evenly, up to 100%."""
    pool = [c for c in sorted(common) if c not in skip_chapters]
    if len(pool) <= 6:
        return pool
    late = [c for c in pool if c <= 2]
    main = [c for c in pool if c > 2]
    stride = 8
    out: list[int] = []
    # Sweep offsets in bit-reversed / spaced order so even partial harvests cover the full arc
    for off in (0, 4, 2, 6, 1, 5, 3, 7):
        out.extend(main[off::stride])
    out.extend(late)
    return out


def run_massive_harvest(
    args: argparse.Namespace,
    catalog: list[dict[str, Any]],
    catalog_path: Path,
) -> None:
    base_url = args.base_url.rstrip("/")
    api_url = args.api_url.rstrip("/")
    if not all("raw_max_chapter" in item for item in catalog):
        catalog = enrich_catalog_with_chapter_counts(catalog, catalog_path, base_url, api_url, max_pages=args.discover_pages)
    by_slug = {s["slug"]: s for s in catalog}

    val_path = args.work_dir / "datasets" / "val_series.json"
    blind_path = args.work_dir / "datasets" / "blind_exam_series.json"
    assert val_path.exists() and blind_path.exists(), f"Missing held-out manifests: {val_path}, {blind_path}"
    val_series = set(json.loads(val_path.read_text(encoding="utf-8")))
    blind_series = set(json.loads(blind_path.read_text(encoding="utf-8")))
    heldout_slugs = val_series | blind_series

    out_jsonl: Path = args.out_jsonl or (args.work_dir / "datasets" / "harvested_chapters_massive.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Load existing OK chapters from own out_jsonl, and seed tried_keys from read-only seed JSONLs (resumable & shard-safe)
    merged_chapters: dict[tuple[str, int, str], dict[str, Any]] = {}
    tried_keys: set[tuple[str, int]] = set()
    seed_es_counts: Counter[str] = Counter()

    def _ingest_jsonl(sf: Path, into_merged: bool) -> None:
        if not sf.exists():
            return
        with sf.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    continue
                slug = row.get("slug")
                if not slug or "chapter" not in row:
                    continue
                ch = int(row["chapter"])
                tried_keys.add((slug, ch))
                if row.get("status") == "ok":
                    nr = _normalize_existing_ok_chapter(row)
                    if nr.get("src_lang") == "es":
                        seed_es_counts[slug] += 1
                    if into_merged:
                        merged_chapters[(slug, ch, nr["src_lang"])] = nr

    bilingual_seed = args.work_dir / "datasets" / "harvested_chapters_bilingual.jsonl"
    extra_seeds = list(getattr(args, "seed_jsonl", []) or [])
    solo_default_mode = args.shard_count == 1 and not extra_seeds and out_jsonl.name == "harvested_chapters_massive.jsonl"
    _ingest_jsonl(out_jsonl, into_merged=True)
    if bilingual_seed.resolve() != out_jsonl.resolve():
        _ingest_jsonl(bilingual_seed, into_merged=solo_default_mode)
    for sf in extra_seeds:
        if sf.exists() and sf.resolve() != out_jsonl.resolve() and sf.resolve() != bilingual_seed.resolve():
            _ingest_jsonl(sf, into_merged=False)

    # Also skip any chapter already attempted & cached on disk (rejected / PT / non-target)
    raw_cache_root = args.work_dir / "raw_cache"
    if raw_cache_root.exists():
        for meta_p in raw_cache_root.glob("*/ch_*/aligned_chapter_v2.json"):
            try:
                slug = meta_p.parent.parent.name
                ch = int(meta_p.parent.name.split("_", 1)[1])
                tried_keys.add((slug, ch))
            except Exception:
                continue

    # Write clean deduplicated baseline to out_jsonl right away so streaming appends have zero dupes
    ordered_init = [merged_chapters[k] for k in sorted(merged_chapters.keys())]
    tmp_init = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_init.open("w", encoding="utf-8") as f:
        for res in ordered_init:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    tmp_init.replace(out_jsonl)
    written_keys: set[tuple[str, int, str]] = set(merged_chapters.keys())

    ok_ko_ch = sum(1 for r in merged_chapters.values() if r.get("src_lang") == "ko")
    ok_es_ch = sum(1 for r in merged_chapters.values() if r.get("src_lang") == "es")
    tot_ko_pairs = sum(len(r["pairs"]) for r in merged_chapters.values() if r.get("src_lang") == "ko")
    tot_es_pairs = sum(len(r["pairs"]) for r in merged_chapters.values() if r.get("src_lang") == "es")
    print(
        f"[massive] Loaded {len(merged_chapters)} existing OK chapters "
        f"(KO={ok_ko_ch} ch/{tot_ko_pairs} pairs, ES={ok_es_ch} ch/{tot_es_pairs} pairs); "
        f"excluding {len(heldout_slugs)} held-out series ({len(tried_keys)} chapters already cached/tried).",
        flush=True,
    )

    probe_cache_path = args.work_dir / "catalog" / "language_probe_v1.json"
    probe_data = probe_series_languages(
        catalog,
        base_url=base_url,
        api_url=api_url,
        work_dir=args.work_dir,
        ocr_bin=args.ocr_bin,
        probe_cache_path=probe_cache_path,
        initial_limit=len(catalog) if args.probe_all else args.probe_limit,
        min_es_series=9999 if args.probe_all else 16,
        workers=max(4, args.workers),
        delete_probe_images=args.delete_images_after_ocr,
    )

    recovered_es_counts = seed_es_counts
    tried_by_slug: dict[str, set[int]] = {}
    for sl, ch in tried_keys:
        tried_by_slug.setdefault(sl, set()).add(ch)

    es_series_lists: list[tuple[tuple[int, int, str], list[tuple[dict[str, Any], int, str, str]]]] = []
    ko_series_lists: list[tuple[tuple[int, str], list[tuple[dict[str, Any], int, str, str]]]] = []
    skipped_heldout = 0

    for slug, pd in probe_data.items():
        if slug in heldout_slugs:
            skipped_heldout += 1
            continue
        if slug not in by_slug or not pd.get("common"):
            continue
        s = by_slug[slug]
        common = pd["common"]
        if len(common) < args.min_overlap:
            continue
        probes = pd.get("probes", [])
        es_hits = sum(1 for p in probes if p.get("lang") == "es" and p.get("n_es", 0) >= 3)
        pt_hits = sum(1 for p in probes if p.get("lang") == "pt")
        ko_hits = sum(1 for p in probes if p.get("lang") == "ko" and p.get("n_ko", 0) >= 3)
        rec_es = recovered_es_counts.get(slug, 0)

        if pt_hits >= 2 and es_hits == 0 and ko_hits == 0:
            continue

        r_map = pd["r_map"]
        e_map = pd["e_map"]
        chosen = _interleaved_all_chapters(common, tried_by_slug.get(slug, set()))
        s_tasks = [
            (s, c, r_map[str(c)], e_map[str(c)])
            for c in chosen
            if str(c) in r_map and str(c) in e_map
        ]
        if not s_tasks:
            continue

        if (es_hits >= 1 or rec_es >= 1) and pt_hits <= 1:
            es_series_lists.append(((-(es_hits + min(rec_es, 2)), -len(common), slug), s_tasks))
        elif ko_hits >= 1 or pt_hits == 0:
            ko_series_lists.append(((-len(common), slug), s_tasks))

    es_series_lists.sort(key=lambda x: x[0])
    ko_series_lists.sort(key=lambda x: x[0])

    lang_filter = getattr(args, "lang_filter", "all")
    shard_count = max(1, int(getattr(args, "shard_count", 1)))
    shard_index = int(getattr(args, "shard_index", 0))
    if lang_filter == "ko":
        es_series_lists = []
    elif lang_filter == "es":
        ko_series_lists = []
    if shard_count > 1:
        es_series_lists = [x for i, x in enumerate(es_series_lists) if i % shard_count == shard_index]
        ko_series_lists = [x for i, x in enumerate(ko_series_lists) if i % shard_count == shard_index]

    def _round_robin(series_lists: list[tuple[Any, list[tuple[dict[str, Any], int, str, str]]]]) -> list[tuple[dict[str, Any], int, str, str]]:
        out: list[tuple[dict[str, Any], int, str, str]] = []
        queues = [lst for _, lst in series_lists]
        max_len = max((len(q) for q in queues), default=0)
        for i in range(max_len):
            for q in queues:
                if i < len(q):
                    out.append(q[i])
        return out

    es_queue = _round_robin(es_series_lists)
    ko_queue = _round_robin(ko_series_lists)
    print(
        f"[massive] Task queues ready (skipped {skipped_heldout} held-out series): "
        f"ES={len(es_queue)} ch across {len(es_series_lists)} series, "
        f"KO={len(ko_queue)} ch across {len(ko_series_lists)} series | "
        f"targets: KO>={args.target_ko_chapters} ch, ES>={args.target_es_chapters} ch",
        flush=True,
    )

    chunk_sz = 24
    es_idx = 0
    ko_idx = 0
    done_attempts = 0
    antibot_abort = False
    t_start = time.perf_counter()

    with out_jsonl.open("a", encoding="utf-8") as append_f:
        while True:
            need_es = ok_es_ch < args.target_es_chapters and es_idx < len(es_queue)
            need_ko = ok_ko_ch < args.target_ko_chapters and ko_idx < len(ko_queue)
            if not need_es and not need_ko:
                break

            chunk: list[tuple[dict[str, Any], int, str, str]] = []
            while len(chunk) < chunk_sz:
                took = False
                if need_es and es_idx < len(es_queue) and ok_es_ch < args.target_es_chapters:
                    chunk.append(es_queue[es_idx])
                    es_idx += 1
                    took = True
                if len(chunk) < chunk_sz and need_ko and ko_idx < len(ko_queue) and ok_ko_ch < args.target_ko_chapters:
                    chunk.append(ko_queue[ko_idx])
                    ko_idx += 1
                    took = True
                if not took:
                    break

            if not chunk:
                break

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(
                        process_chapter,
                        s,
                        ch,
                        r_url,
                        e_url,
                        base_url,
                        args.work_dir,
                        args.ocr_bin,
                        "auto",
                        "aligned_chapter_v2.json",
                        args.delete_images_after_ocr,
                        blind_series,
                    ): (s["slug"], ch)
                    for s, ch, r_url, e_url in chunk
                }
                for fut in concurrent.futures.as_completed(futs):
                    sl, ch = futs[fut]
                    done_attempts += 1
                    try:
                        res = fut.result()
                    except Exception as exc:
                        msg = redact_proxy(str(exc))
                        if "Anti-bot" in msg or "CAPTCHA" in msg:
                            print(f"[massive-FATAL] {msg}", flush=True)
                            antibot_abort = True
                        else:
                            print(f"  [err] {sl} ch{ch}: {msg}", flush=True)
                        continue

                    if res.get("status") == "ok":
                        lang = res.get("src_lang") or "ko"
                        key = (res["slug"], int(res["chapter"]), lang)
                        if key not in written_keys:
                            merged_chapters[key] = res
                            written_keys.add(key)
                            append_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                            n_p = len(res.get("pairs", []))
                            if lang == "ko":
                                ok_ko_ch += 1
                                tot_ko_pairs += n_p
                            elif lang == "es":
                                ok_es_ch += 1
                                tot_es_pairs += n_p

            append_f.flush()
            elapsed_min = max((time.perf_counter() - t_start) / 60.0, 1e-4)
            rate_ch_min = done_attempts / elapsed_min
            rem_ko = max(0, args.target_ko_chapters - ok_ko_ch) if ko_idx < len(ko_queue) else 0
            rem_es = max(0, args.target_es_chapters - ok_es_ch) if es_idx < len(es_queue) else 0
            # Rough ETA accounting for current chapter yield rate
            eta_min = (rem_ko + rem_es) / max(rate_ch_min * 0.65, 0.5)
            p_stat = f" proxy=({_PROXY_POOL.stats_line()})" if _PROXY_POOL else ""
            print(
                f"[massive] tried={done_attempts} | "
                f"ok_ko={ok_ko_ch}/{args.target_ko_chapters} ({tot_ko_pairs} pairs) | "
                f"ok_es={ok_es_ch}/{args.target_es_chapters} ({tot_es_pairs} pairs) | "
                f"total_pairs={tot_ko_pairs + tot_es_pairs} | "
                f"rate={rate_ch_min:.1f} ch/min | eta~{eta_min:.0f}m{p_stat}",
                flush=True,
            )
            if antibot_abort:
                break

    # Final clean sorted atomic rewrite
    ordered_final = [merged_chapters[k] for k in sorted(merged_chapters.keys())]
    tmp_final = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_final.open("w", encoding="utf-8") as f:
        for res in ordered_final:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    tmp_final.replace(out_jsonl)
    print(
        f"[massive-done] Saved {len(ordered_final)} OK chapters -> {out_jsonl} "
        f"(KO={ok_ko_ch} ch/{tot_ko_pairs} pairs, ES={ok_es_ch} ch/{tot_es_pairs} pairs)",
        flush=True,
    )
    if antibot_abort:
        raise RuntimeError("Aborted harvest after repeated anti-bot / CAPTCHA gate detection.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest and pixel-align Korean/Spanish raw <-> English manhwa pairs.")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-url", default=DEFAULT_API_URL)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--ocr-bin", type=Path, default=DEFAULT_OCR_BIN)
    ap.add_argument("--proxy-file", type=Path, default=None)
    ap.add_argument("--require-proxy", action="store_true")
    ap.add_argument("--delete-images-after-ocr", action="store_true")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--refresh-catalog", action="store_true")
    ap.add_argument("--discover-pages", type=int, default=25)
    ap.add_argument("--harvest", action="store_true")
    ap.add_argument("--probe-es-and-50plus", action="store_true")
    ap.add_argument("--massive-harvest", action="store_true")
    ap.add_argument("--probe-all", action="store_true")
    ap.add_argument("--probe-limit", type=int, default=160)
    ap.add_argument("--target-ko-chapters", type=int, default=2500)
    ap.add_argument("--target-es-chapters", type=int, default=1500)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--es-target-pairs", type=int, default=10000)
    ap.add_argument("--es-ch-per-50plus", type=int, default=30)
    ap.add_argument("--ko-50plus-series", type=int, default=10)
    ap.add_argument("--ko-ch-per-50plus", type=int, default=16)
    ap.add_argument("--ko-extra-target-pairs", type=int, default=7500)
    ap.add_argument("--max-series", type=int, default=30)
    ap.add_argument("--max-chapters-per-series", type=int, default=8)
    ap.add_argument("--min-overlap", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--lang-filter", choices=("all", "ko", "es"), default="all")
    ap.add_argument("--ocr-url", default="", help="Optional HTTP OCR endpoint (e.g. http://127.0.0.1:18080/ocr) instead of --ocr-bin")
    ap.add_argument("--seed-jsonl", type=Path, action="append", default=[], help="Additional read-only JSONL files to skip already-harvested chapters")
    ap.add_argument("--print-sample", type=int, default=0)
    ap.add_argument("--pinned-slugs", default="secret-class,milf-hunting-in-another-world")
    args = ap.parse_args()

    assert args.shard_count >= 1 and 0 <= args.shard_index < args.shard_count, (
        f"Invalid shard args: index={args.shard_index}, count={args.shard_count}"
    )
    global _OCR_URL
    _OCR_URL = args.ocr_url.strip()

    configure_proxy_pool(args.proxy_file, args.require_proxy)

    if not args.discover and not args.harvest and not args.probe_es_and_50plus and not args.massive_harvest:
        args.discover = True
        args.harvest = True

    catalog_path = args.work_dir / "catalog" / "paired_catalog.json"
    if args.discover or not catalog_path.exists():
        catalog = discover_paired_catalog(
            base_url=args.base_url.rstrip("/"),
            api_url=args.api_url.rstrip("/"),
            out_path=catalog_path,
            max_pages=args.discover_pages,
            refresh=args.refresh_catalog,
        )
    else:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    if args.massive_harvest:
        if not _OCR_URL:
            assert args.ocr_bin.exists(), f"Missing OCR binary: {args.ocr_bin}"
        run_massive_harvest(args, catalog, catalog_path)
        return

    if args.probe_es_and_50plus:
        if not _OCR_URL:
            assert args.ocr_bin.exists(), f"Missing OCR binary: {args.ocr_bin}"
        run_bilingual_50plus_harvest(args, catalog, catalog_path)
        return

    if not args.harvest:
        return

    if not _OCR_URL:
        assert args.ocr_bin.exists(), f"Missing OCR binary: {args.ocr_bin}"
    pinned = [s.strip() for s in args.pinned_slugs.split(",") if s.strip()]
    # Request extra candidate series so if any have < min_overlap chapters we still hit max_series
    candidate_series = select_diverse_series(catalog, max_series=min(len(catalog), args.max_series + 15), pinned_slugs=pinned)

    # Filter down to at most max_series valid series with sufficient chapter overlap
    tasks: list[tuple[dict[str, Any], int, str, str]] = []
    accepted_series = 0
    for s in candidate_series:
        if accepted_series >= args.max_series:
            break
        s_tasks = gather_series_chapter_tasks(
            [s],
            base_url=args.base_url.rstrip("/"),
            api_url=args.api_url.rstrip("/"),
            max_chapters_per_series=args.max_chapters_per_series,
            min_overlap=args.min_overlap,
        )
        if s_tasks:
            tasks.extend(s_tasks)
            accepted_series += 1

    print(f"[harvest] Running {len(tasks)} paired chapters across {accepted_series} series (workers={args.workers})...", flush=True)

    results_by_idx: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()

    def _run_one(item: tuple[int, tuple[dict[str, Any], int, str, str]]) -> tuple[int, dict[str, Any]]:
        idx, (s, ch_num, r_url, e_url) = item
        try:
            res = process_chapter(
                series=s,
                chapter_num=ch_num,
                raw_ch_url=r_url,
                en_ch_url=e_url,
                base_url=args.base_url.rstrip("/"),
                work_dir=args.work_dir,
                ocr_bin=args.ocr_bin,
            )
            return idx, res
        except Exception as exc:
            return idx, {"slug": s["slug"], "chapter": ch_num, "status": "error", "reason": str(exc), "pairs": []}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, (idx, task)) for idx, task in enumerate(tasks)]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            idx, res = fut.result()
            results_by_idx[idx] = res
            done_n += 1
            n_pairs = len(res.get("pairs", []))
            st = res.get("status")
            extra = (
                f"mode={res.get('align_mode')} corr={res.get('mean_corr')} raw_b={res.get('raw_bubble_count')} en_b={res.get('en_bubble_count')}"
                if st == "ok"
                else f"reason={res.get('reason')}"
            )
            print(f"  [{done_n}/{len(tasks)}] {res['slug']} ch{res['chapter']}: {st} pairs={n_pairs} ({extra})", flush=True)

    results = [results_by_idx[i] for i in range(len(tasks))]

    out_jsonl = args.work_dir / "datasets" / "harvested_chapters.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total_pairs = 0
    total_raw_b = 0
    ok_chapters = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            if res.get("status") == "ok":
                ok_chapters += 1
                total_pairs += len(res.get("pairs", []))
                total_raw_b += int(res.get("raw_bubble_count", 0))

    elapsed = time.perf_counter() - t0
    align_rate = (100.0 * total_pairs / total_raw_b) if total_raw_b else 0.0
    print(
        f"[harvest] Done in {elapsed:.1f}s: ok_chapters={ok_chapters}/{len(results)}, "
        f"total_pairs={total_pairs}, total_raw_bubbles={total_raw_b} ({align_rate:.1f}% aligned) -> {out_jsonl}",
        flush=True,
    )

    if args.print_sample > 0:
        printed = 0
        print(f"\n=== SAMPLE MATCHED PAIRS (up to {args.print_sample}) ===")
        for res in results:
            if res.get("status") != "ok":
                continue
            for p in res.get("pairs", []):
                print(f"[{res['slug']} ch{res['chapter']} #{p['pair_idx']} score={p['match_score']} corr={p['strip_corr']}]")
                print(f"  KO: {p['ko']}")
                print(f"  EN: {p['en_ocr_raw']}")
                printed += 1
                if printed >= args.print_sample:
                    return


if __name__ == "__main__":
    main()
