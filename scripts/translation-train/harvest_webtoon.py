#!/usr/bin/env python3
"""
Mainstream Genre (Action / Fantasy / Comedy / Slice-of-Life) Official Webtoon Harvester.

Complements `harvest_pairs.py` (`toontop.io`) by pulling clean, official commercial
translations from:
- Naver Webtoon (`comic.naver.com`, KO) <-> LINE Webtoon (`www.webtoons.com/en`, EN),
  linked via MangaDex public API metadata (`attributes.links.raw` + `engtl`).
- LINE Webtoon Spanish (`www.webtoons.com/es`) <-> LINE Webtoon English (`www.webtoons.com/en`),
  matched via canonical Webtoon URL slug across public genre catalogs.

All HTTP traffic routes through `harvest_pairs.ProxyPool` (`--proxy-file` + `--require-proxy`),
verifies panel alignment with `align_strips_and_build_mapper`, OCRs with `aidoku-ocr`, and writes
identical JSONL records for unified dataset building.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import difflib
from PIL import Image

import harvest_pairs as hp

DEFAULT_WORK_DIR = hp.DEFAULT_WORK_DIR
DEFAULT_OCR_BIN = hp.DEFAULT_OCR_BIN
DEFAULT_WEBTOON_GENRES = (
    "action",
    "fantasy",
    "comedy",
    "slice_of_life",
    "super_hero",
    "drama",
    "sf",
    "thriller",
)
MD_USER_AGENT = "AidokuTranslationResearch/1.0 (local offline research; non-commercial)"


def _check_antibot_or_login(html_text: str, url: str) -> None:
    low = html_text[:8192].lower()
    if any(tok in low for tok in ("cf-turnstile", "just a moment...", "verify you are human", "g-recaptcha")):
        raise RuntimeError(f"CAPTCHA/anti-bot gate encountered at {url}")
    if "nid.naver.com/nidlogin" in low:
        raise RuntimeError(f"Login wall encountered at {url}")


def _extract_naver_title_id(url: str) -> str | None:
    m = re.search(r"titleId=(\d+)", url)
    return m.group(1) if m else None


def _extract_webtoon_info(url: str) -> tuple[str, str, str] | None:
    m = re.search(r"webtoons\.com/(en|es)/([^/]+)/([^/?#]+)/list\?[^\"']*title_no=(\d+)", url)
    if m:
        return m.group(2), m.group(3), m.group(4)
    m2 = re.search(r"title_no=(\d+)", url)
    if m2:
        return "webtoon", f"wt-{m2.group(1)}", m2.group(1)
    return None


def discover_webtoon_catalog(
    out_path: Path,
    max_md_pages: int = 8,
    genres: tuple[str, ...] = DEFAULT_WEBTOON_GENRES,
    refresh: bool = False,
) -> dict[str, Any]:
    if out_path.exists() and not refresh:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(
            f"[wt-discover] Loaded cached catalog: KO={len(data.get('ko_en', []))} ES={len(data.get('es_en', []))} -> {out_path}",
            flush=True,
        )
        return data

    # 1. Discover official Naver KO <-> LINE Webtoon EN pairs via MangaDex public metadata
    ko_en_by_tid: dict[str, dict[str, Any]] = {}
    for page in range(max_md_pages):
        offset = page * 100
        md_url = (
            "https://api.mangadex.org/manga"
            "?originalLanguage[]=ko&contentRating[]=safe&contentRating[]=suggestive"
            f"&limit=100&offset={offset}&order[followedCount]=desc"
        )
        try:
            d = hp.http_get_json(md_url, "", user_agent=MD_USER_AGENT)
        except Exception as exc:
            print(f"[wt-discover] MangaDex page {page} skipped: {hp.redact_proxy(str(exc))}", flush=True)
            break
        items = d.get("data", [])
        if not items:
            break
        for it in items:
            attr = it.get("attributes") or {}
            links = attr.get("links") or {}
            raw_u = str(links.get("raw") or "")
            eng_u = str(links.get("engtl") or "")
            if "comic.naver.com" not in raw_u or "webtoons.com/en/" not in eng_u:
                continue
            tid = _extract_naver_title_id(raw_u)
            wt = _extract_webtoon_info(eng_u)
            if not tid or not wt:
                continue
            genre, slug, en_no = wt
            if not slug or slug == "-":
                continue
            titles = attr.get("title") or {}
            title = titles.get("en") or next(iter(titles.values()), slug)
            tags = [
                str((t.get("attributes") or {}).get("name", {}).get("en") or "")
                for t in (attr.get("tags") or [])
                if (t.get("attributes") or {}).get("group") == "genre"
            ]
            if tid not in ko_en_by_tid:
                ko_en_by_tid[tid] = {
                    "kind": "naver_ko_en",
                    "src_lang": "ko",
                    "slug": f"wt-{slug}",
                    "wt_slug": slug,
                    "title": title,
                    "genres": sorted({g for g in tags if g} | {genre.replace("_", " ").title()}),
                    "naver_title_id": tid,
                    "en_title_no": en_no,
                    "en_genre": genre,
                }
        time.sleep(0.35)

    # 2. Discover official LINE Webtoon ES <-> EN pairs across clean genres
    def scan_genre(lang: str, genre: str) -> dict[str, dict[str, Any]]:
        url = f"https://www.webtoons.com/{lang}/genres/{genre}"
        html_txt = hp.http_get_bytes(url, "https://www.webtoons.com/", cookie=f"pagGDPR=true; locale={lang}").decode(
            "utf-8", errors="ignore"
        )
        _check_antibot_or_login(html_txt, url)
        entries: dict[str, dict[str, Any]] = {}
        pat = re.compile(
            rf'href="(https?://www\.webtoons\.com/{lang}/([^/]+)/([^/]+)/list\?[^"]*title_no=(\d+))"[^>]*>(.*?)</a>',
            re.S,
        )
        for m in pat.finditer(html_txt):
            _u, g_cat, slug, tno, body = m.groups()
            auth_m = re.search(r'class="author[^"]*"[^>]*>(.*?)</', body, re.S)
            auth = re.sub(r"<[^>]+>", "", auth_m.group(1)).strip() if auth_m else ""
            title = slug.replace("-", " ").title()
            entries[tno] = {
                "lang": lang,
                "genre": g_cat,
                "slug": slug,
                "title_no": tno,
                "author": auth,
                "title": title,
            }
        return entries

    en_cards: dict[str, dict[str, Any]] = {}
    es_cards: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [(lang, g, pool.submit(scan_genre, lang, g)) for g in genres for lang in ("en", "es")]
        for lang, g, fut in futs:
            try:
                res = fut.result()
                if lang == "en":
                    en_cards.update(res)
                else:
                    es_cards.update(res)
            except Exception as exc:
                print(f"[wt-discover] Genre {lang}/{g} failed: {hp.redact_proxy(str(exc))}", flush=True)

    en_by_slug: dict[str, list[dict[str, Any]]] = {}
    for card in en_cards.values():
        en_by_slug.setdefault(card["slug"], []).append(card)

    es_en_pairs: list[dict[str, Any]] = []
    seen_es: set[str] = set()
    for es_c in es_cards.values():
        cands = en_by_slug.get(es_c["slug"])
        if not cands:
            continue
        best = cands[0]
        if len(cands) > 1 and es_c["author"]:
            for c in cands:
                if c["author"].lower() == es_c["author"].lower():
                    best = c
                    break
        if best["author"] and es_c["author"]:
            sim = difflib.SequenceMatcher(None, best["author"].lower(), es_c["author"].lower()).ratio()
            if sim < 0.45:
                continue
        if es_c["title_no"] in seen_es:
            continue
        seen_es.add(es_c["title_no"])
        es_en_pairs.append(
            {
                "kind": "webtoon_es_en",
                "src_lang": "es",
                "slug": f"wt-{es_c['slug']}-es",
                "wt_slug": es_c["slug"],
                "title": best["title"],
                "genres": [best["genre"].replace("_", " ").title()],
                "es_title_no": es_c["title_no"],
                "en_title_no": best["title_no"],
                "en_genre": best["genre"],
                "es_genre": es_c["genre"],
            }
        )

    catalog = {
        "ko_en": sorted(ko_en_by_tid.values(), key=lambda x: x["slug"]),
        "es_en": sorted(es_en_pairs, key=lambda x: x["slug"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[wt-discover] Paired KO(Naver<->EN)={len(catalog['ko_en'])}, ES(Webtoon ES<->EN)={len(catalog['es_en'])} -> {out_path}",
        flush=True,
    )
    return catalog


def fetch_naver_free_episodes(title_id: str, max_pages: int = 25) -> dict[int, dict[str, Any]]:
    eps: dict[int, dict[str, Any]] = {}
    ref = f"https://comic.naver.com/webtoon/list?titleId={title_id}"
    for page in range(1, max_pages + 1):
        d = hp.http_get_json(
            f"https://comic.naver.com/api/article/list?titleId={title_id}&page={page}&sort=ASC",
            ref,
        )
        arts = d.get("articleList") or []
        if not arts:
            break
        for a in arts:
            if a.get("charge"):
                continue
            no = int(a["no"])
            eps[no] = {"ep_no": no, "title_id": title_id, "subtitle": str(a.get("subtitle") or "")}
        tot_pages = int((d.get("pageInfo") or {}).get("totalPages") or page)
        if page >= tot_pages:
            break
    return eps


def fetch_webtoon_episodes(title_no: str, lang: str = "en", max_cursor_hops: int = 20) -> dict[int, dict[str, Any]]:
    eps: dict[int, dict[str, Any]] = {}
    cursor = ""
    cookie = f"pagGDPR=true; locale={lang}"
    for _ in range(max_cursor_hops):
        q = f"https://m.webtoons.com/api/v1/webtoon/{title_no}/episodes?pageSize=200"
        if cursor:
            q += f"&cursor={cursor}"
        d = hp.http_get_json(q, "https://m.webtoons.com/", cookie=cookie)
        res = d.get("result") or {}
        ep_list = res.get("episodeList") or []
        if not ep_list:
            break
        for ep in ep_list:
            no = int(ep["episodeNo"])
            vlink = str(ep.get("viewerLink") or "")
            if vlink:
                eps[no] = {"ep_no": no, "viewer_link": vlink, "title": str(ep.get("episodeTitle") or "")}
        nxt = res.get("nextCursor")
        if not nxt:
            break
        cursor = str(nxt)
    return eps


def fetch_naver_strip_urls(title_id: str, ep_no: int) -> list[str]:
    url = f"https://comic.naver.com/webtoon/detail?titleId={title_id}&no={ep_no}"
    html_txt = hp.http_get_bytes(url, f"https://comic.naver.com/webtoon/list?titleId={title_id}").decode(
        "utf-8", errors="ignore"
    )
    _check_antibot_or_login(html_txt, url)
    m = re.search(r'<div[^>]+class="wt_viewer"[^>]*>(.*?)</div>', html_txt, re.S)
    if not m:
        return []
    raw_imgs = re.findall(r'(?:data-src|src)="(https?://image-comic\.pstatic\.net/[^"]+)"', m.group(1))
    return [u for u in raw_imgs if "/static/" not in u and "agerate" not in u]


def fetch_webtoon_strip_urls(viewer_link: str, lang: str) -> list[str]:
    full = viewer_link if viewer_link.startswith("http") else f"https://www.webtoons.com{viewer_link}"
    html_txt = hp.http_get_bytes(full, "https://www.webtoons.com/", cookie=f"pagGDPR=true; locale={lang}").decode(
        "utf-8", errors="ignore"
    )
    _check_antibot_or_login(html_txt, full)
    m = re.search(r'<div[^>]+id="_imageList"[^>]*>(.*?)</div>', html_txt, re.S)
    if not m:
        return []
    imgs = re.findall(r'(?:data-url|src)="(https?://webtoon-phinf\.pstatic\.net/[^"]+)"', m.group(1))
    return [u for u in imgs if "/static/" not in u and "trans_loading" not in u]


def _stitch_micro_strips(paths: list[Path], out_dir: Path, target_h: int = 1800) -> list[Path]:
    """Combine hundreds of short ~150px Webtoon micro-slices into ~1800px vertical strips."""
    if len(paths) <= 35:
        return paths
    stitch_dir = out_dir / "_stitched"
    stitch_dir.mkdir(parents=True, exist_ok=True)
    groups: list[tuple[int, int, list[tuple[Path, int, int]]]] = []
    cur_w: int | None = None
    cur_h = 0
    cur_items: list[tuple[Path, int, int]] = []

    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        if cur_items and (w != cur_w or cur_h + h > target_h):
            groups.append((cur_w or w, cur_h, cur_items))
            cur_items = []
            cur_h = 0
        cur_w = w
        cur_items.append((p, w, h))
        cur_h += h
    if cur_items:
        groups.append((cur_w or cur_items[0][1], cur_h, cur_items))

    stitched: list[Path] = []
    for idx, (gw, gh, items) in enumerate(groups):
        canvas = Image.new("RGB", (gw, gh), (255, 255, 255))
        y = 0
        for p, _w, h in items:
            with Image.open(p) as im:
                canvas.paste(im.convert("RGB"), (0, y))
            y += h
        dst = stitch_dir / f"{idx:03d}.jpg"
        canvas.save(dst, format="JPEG", quality=92)
        stitched.append(dst)
    return stitched


def _determine_webtoon_source_language(
    raw_ocr: list[dict[str, Any]],
    raw_paths: list[Path],
    ocr_bin: Path,
    src_lang_mode: str,
) -> tuple[str | None, list[dict[str, Any]], str]:
    if src_lang_mode != "es":
        return hp.determine_chapter_source_language(raw_ocr, raw_paths, ocr_bin, src_lang_mode)

    # Official LINE Webtoon `/es/` chapters can have 1-2 short SFX slices misclassified as `pt`;
    # allow tiny `pt` noise when `es` strongly dominates, while keeping strict marker filtering.
    lang_slices: dict[str, int] = {}
    lang_bubbles: dict[str, int] = {}
    for r in raw_ocr:
        dl = r.get("detected_lang") or "other"
        lang_slices[dl] = lang_slices.get(dl, 0) + 1
        lang_bubbles[dl] = lang_bubbles.get(dl, 0) + len(r.get("bubbles") or [])

    es_s = lang_slices.get("es", 0)
    pt_s = lang_slices.get("pt", 0)
    es_b = lang_bubbles.get("es", 0)
    if es_s < 2 or es_b < 12:
        return None, raw_ocr, f"not_enough_es:{lang_bubbles}"
    if pt_s >= 2 and pt_s * 4 > es_s:
        return None, raw_ocr, f"portuguese_slices:{lang_slices}"

    cleaned_ocr = [
        r if (r.get("detected_lang") or "other") == "es" else {**r, "bubbles": []}
        for r in raw_ocr
    ]
    all_txt = " ".join(b["text"] for r in cleaned_ocr for b in r.get("bubbles", []))
    pt_hits = len(hp.PT_LEAK_RE.findall(all_txt))
    es_hits = len(hp.ES_MARKER_RE.findall(all_txt))
    if pt_hits >= 2 and pt_hits >= es_hits:
        return None, raw_ocr, f"pt_chapter_markers:pt={pt_hits},es={es_hits}"
    return "es", cleaned_ocr, "ok"


def _align_episode_pair(
    slug: str,
    title: str,
    genres: list[str],
    src_lang: str,
    src_ep: int,
    en_ep: int,
    src_urls: list[str],
    src_ref: str,
    src_cookie: str,
    en_urls: list[str],
    work_dir: Path,
    ocr_bin: Path,
    delete_images: bool,
    force: bool = False,
) -> dict[str, Any]:
    ch_dir = work_dir / "raw_cache" / "_webtoon" / slug / f"ch_{en_ep}"
    meta_path = ch_dir / "aligned_chapter_v2.json"
    if not force and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    raw_dir = ch_dir / "raw"
    en_dir = ch_dir / "en"
    try:
        if len(src_urls) < 2 or len(en_urls) < 2:
            res = {"slug": slug, "chapter": en_ep, "status": "empty_images", "pairs": []}
            ch_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res
        raw_dl = hp.download_chapter_images(src_urls, raw_dir, src_ref, cookie=src_cookie)
        en_dl = hp.download_chapter_images(en_urls, en_dir, "https://www.webtoons.com/", cookie="pagGDPR=true; locale=en")
        raw_paths = _stitch_micro_strips(raw_dl, raw_dir)
        en_paths = _stitch_micro_strips(en_dl, en_dir)
        raw_slices = hp.load_slice_metadata(raw_paths)
        en_slices = hp.load_slice_metadata(en_paths)
        alignment = hp.align_strips_and_build_mapper(raw_slices, en_slices)
        if alignment["mode"] == "rejected":
            res = {"slug": slug, "chapter": en_ep, "status": "rejected", "reason": alignment["reason"], "pairs": []}
            ch_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        raw_ocr = hp.run_aidoku_ocr(ocr_bin, "auto", raw_paths)
        chap_lang, filtered_ocr, lang_reason = _determine_webtoon_source_language(raw_ocr, raw_paths, ocr_bin, src_lang)
        if chap_lang is None:
            res = {"slug": slug, "chapter": en_ep, "status": "non_target_or_low_yield", "reason": lang_reason, "pairs": []}
            ch_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        raw_bubbles = hp.to_virtual_bubbles(filtered_ocr, raw_slices)
        if len(raw_bubbles) < 10:
            res = {"slug": slug, "chapter": en_ep, "status": "low_bubbles", "pairs": []}
            ch_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        en_ocr = hp.run_aidoku_ocr(ocr_bin, "en", en_paths)
        en_bubbles = hp.to_virtual_bubbles(en_ocr, en_slices)
        pairs = hp.match_bubbles(raw_bubbles, en_bubbles, alignment, src_lang=chap_lang)

        status = "ok" if len(pairs) >= 10 else "low_yield"
        res = {
            "slug": slug,
            "title": title,
            "genres": genres,
            "chapter": en_ep,
            "src_episode": src_ep,
            "src_lang": chap_lang,
            "source": "naver_webtoon" if src_lang == "ko" else "line_webtoon",
            "status": status,
            "reason": "ok" if status == "ok" else f"pairs={len(pairs)}",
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
        meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res
    finally:
        if delete_images:
            shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.rmtree(en_dir, ignore_errors=True)


def calibrate_offset(
    item: dict[str, Any],
    src_eps: dict[int, dict[str, Any]],
    en_eps: dict[int, dict[str, Any]],
    work_dir: Path,
) -> int | None:
    src_lang = item["src_lang"]
    common_en = sorted(en_eps.keys())
    if len(common_en) < 4:
        return None
    anchor_en = common_en[min(3, len(common_en) - 1)]
    en_urls = fetch_webtoon_strip_urls(en_eps[anchor_en]["viewer_link"], "en")
    if len(en_urls) < 3:
        return None

    calib_dir = work_dir / "raw_cache" / "_webtoon_calib" / f"{item['slug']}_{anchor_en}"
    try:
        en_paths = hp.download_chapter_images(en_urls[:14], calib_dir / "en", "https://www.webtoons.com/", cookie="pagGDPR=true; locale=en")
        en_slices = hp.load_slice_metadata(en_paths)
        for delta in (0, 1, -1, 2, -2, 3):
            cand_src = anchor_en + delta
            if cand_src not in src_eps:
                continue
            if src_lang == "ko":
                src_urls = fetch_naver_strip_urls(item["naver_title_id"], cand_src)
                ref = f"https://comic.naver.com/webtoon/list?titleId={item['naver_title_id']}"
                cookie = ""
            else:
                src_urls = fetch_webtoon_strip_urls(src_eps[cand_src]["viewer_link"], "es")
                ref = "https://www.webtoons.com/"
                cookie = "pagGDPR=true; locale=es"
            if len(src_urls) < 3:
                continue
            src_paths = hp.download_chapter_images(src_urls[:14], calib_dir / f"src_{delta}", ref, cookie=cookie)
            src_slices = hp.load_slice_metadata(src_paths)
            al = hp.align_strips_and_build_mapper(src_slices, en_slices)
            if al["mode"] != "rejected" and float(al.get("mean_corr", 0.0)) >= 0.78:
                return delta
    finally:
        shutil.rmtree(calib_dir, ignore_errors=True)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest official Naver/LINE Webtoon bilingual KO/ES <-> EN pairs.")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--ocr-bin", type=Path, default=DEFAULT_OCR_BIN)
    ap.add_argument("--proxy-file", type=Path, default=None)
    ap.add_argument("--require-proxy", action="store_true")
    ap.add_argument("--delete-images-after-ocr", action="store_true")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--refresh-catalog", action="store_true")
    ap.add_argument("--max-md-pages", type=int, default=8)
    ap.add_argument("--max-series", type=int, default=40)
    ap.add_argument("--max-chapters-per-series", type=int, default=12)
    ap.add_argument("--target-ko-chapters", type=int, default=600)
    ap.add_argument("--target-es-chapters", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--lang-filter", choices=("all", "ko", "es"), default="all")
    ap.add_argument("--ocr-url", default="", help="Optional HTTP OCR endpoint instead of --ocr-bin")
    ap.add_argument("--seed-jsonl", type=Path, action="append", default=[], help="Additional read-only JSONL files whose chapters should be skipped")
    ap.add_argument("--out-jsonl", type=Path, default=None)
    args = ap.parse_args()

    assert args.shard_count >= 1 and 0 <= args.shard_index < args.shard_count, (
        f"Invalid shard args: index={args.shard_index}, count={args.shard_count}"
    )
    hp._OCR_URL = args.ocr_url.strip()
    if not hp._OCR_URL:
        assert args.ocr_bin.exists(), f"Missing OCR binary: {args.ocr_bin}"
    hp.configure_proxy_pool(args.proxy_file, args.require_proxy)

    cat_path = args.work_dir / "catalog" / "webtoon_paired_catalog.json"
    if args.discover or not cat_path.exists():
        catalog = discover_webtoon_catalog(cat_path, max_md_pages=args.max_md_pages, refresh=args.refresh_catalog)
    else:
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))

    out_jsonl: Path = args.out_jsonl or (args.work_dir / "datasets" / "harvested_webtoon_mainstream.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[tuple[str, int, str], dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                existing[(r["slug"], int(r["chapter"]), r["src_lang"])] = r

    seed_keys: set[tuple[str, int, str]] = set()
    for sf in args.seed_jsonl:
        if not sf.exists() or sf.resolve() == out_jsonl.resolve():
            continue
        for line in sf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                seed_keys.add((r["slug"], int(r["chapter"]), r["src_lang"]))

    # Write clean deduplicated baseline at startup, then append streaming as episodes complete
    ordered_init = [existing[k] for k in sorted(existing.keys())]
    tmp_init = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_init.open("w", encoding="utf-8") as f:
        for r in ordered_init:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_init.replace(out_jsonl)

    ko_all = catalog.get("ko_en", [])
    es_all = catalog.get("es_en", [])
    if args.lang_filter == "ko":
        ko_list = ko_all[: args.max_series]
        es_list = []
    elif args.lang_filter == "es":
        ko_list = []
        es_list = es_all[: args.max_series]
    else:
        ko_cap = min(len(ko_all), max(1, args.max_series // 2))
        ko_list = ko_all[:ko_cap]
        es_list = es_all[: max(1, args.max_series - len(ko_list))]
    if args.shard_count > 1:
        ko_list = [x for i, x in enumerate(ko_list) if i % args.shard_count == args.shard_index]
        es_list = [x for i, x in enumerate(es_list) if i % args.shard_count == args.shard_index]
    interleaved_series: list[dict[str, Any]] = []
    for i in range(max(len(ko_list), len(es_list))):
        if i < len(ko_list):
            interleaved_series.append(ko_list[i])
        if i < len(es_list):
            interleaved_series.append(es_list[i])

    state_lock = threading.Lock()
    state = {
        "ok_ko": sum(1 for r in existing.values() if r["src_lang"] == "ko"),
        "ok_es": sum(1 for r in existing.values() if r["src_lang"] == "es"),
        "ko_pairs": sum(len(r["pairs"]) for r in existing.values() if r["src_lang"] == "ko"),
        "es_pairs": sum(len(r["pairs"]) for r in existing.values() if r["src_lang"] == "es"),
    }
    print(
        f"[wt-start] Seeded {len(existing)} OK chapters (KO={state['ok_ko']}, ES={state['ok_es']}); "
        f"queued {len(ko_list)} KO + {len(es_list)} ES series (workers={args.workers})",
        flush=True,
    )

    append_f = out_jsonl.open("a", encoding="utf-8")

    def _record_ok(res: dict[str, Any]) -> None:
        key = (res["slug"], int(res["chapter"]), res["src_lang"])
        n_p = len(res.get("pairs", []))
        with state_lock:
            if key in existing:
                return
            existing[key] = res
            append_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            append_f.flush()
            if res["src_lang"] == "ko":
                state["ok_ko"] += 1
                state["ko_pairs"] += n_p
            else:
                state["ok_es"] += 1
                state["es_pairs"] += n_p

    def run_series(item: dict[str, Any]) -> None:
        src_lang = item["src_lang"]
        with state_lock:
            if src_lang == "ko" and state["ok_ko"] >= args.target_ko_chapters:
                return
            if src_lang == "es" and state["ok_es"] >= args.target_es_chapters:
                return
        en_eps = fetch_webtoon_episodes(item["en_title_no"], "en")
        if src_lang == "ko":
            src_eps = fetch_naver_free_episodes(item["naver_title_id"])
            ref = f"https://comic.naver.com/webtoon/list?titleId={item['naver_title_id']}"
            cookie = ""
        else:
            src_eps = fetch_webtoon_episodes(item["es_title_no"], "es")
            ref = "https://www.webtoons.com/"
            cookie = "pagGDPR=true; locale=es"

        delta = item.get("calibrated_offset")
        if delta is None:
            delta = calibrate_offset(item, src_eps, en_eps, args.work_dir)
            if delta is None:
                print(f"  [wt-skip] {item['slug']}: offset calibration failed", flush=True)
                return
            with state_lock:
                item["calibrated_offset"] = delta

        matched_en = sorted(en_no for en_no in en_eps if (en_no + delta) in src_eps)
        chosen = hp.pick_spaced_chapters(matched_en, args.max_chapters_per_series)
        print(f"  [wt-series] {item['slug']} ({src_lang}): offset={delta:+d}, matched={len(matched_en)}, sampled={len(chosen)}", flush=True)

        for en_no in chosen:
            key = (item["slug"], en_no, src_lang)
            with state_lock:
                if key in existing or key in seed_keys:
                    continue
                if src_lang == "ko" and state["ok_ko"] >= args.target_ko_chapters:
                    break
                if src_lang == "es" and state["ok_es"] >= args.target_es_chapters:
                    break
            en_urls = fetch_webtoon_strip_urls(en_eps[en_no]["viewer_link"], "en")
            res: dict[str, Any] = {}
            for shift_idx, local_shift in enumerate((0, 1, -1)):
                src_no = en_no + delta + local_shift
                if src_no not in src_eps:
                    continue
                if src_lang == "ko":
                    src_urls = fetch_naver_strip_urls(item["naver_title_id"], src_no)
                else:
                    src_urls = fetch_webtoon_strip_urls(src_eps[src_no]["viewer_link"], "es")
                res = _align_episode_pair(
                    slug=item["slug"],
                    title=item["title"],
                    genres=item["genres"],
                    src_lang=src_lang,
                    src_ep=src_no,
                    en_ep=en_no,
                    src_urls=src_urls,
                    src_ref=ref,
                    src_cookie=cookie,
                    en_urls=en_urls,
                    work_dir=args.work_dir,
                    ocr_bin=args.ocr_bin,
                    delete_images=args.delete_images_after_ocr,
                    force=(shift_idx > 0),
                )
                if res.get("status") != "rejected":
                    if local_shift != 0:
                        delta += local_shift
                        with state_lock:
                            item["calibrated_offset"] = delta
                    break
            if res.get("status") == "ok":
                _record_ok(res)
                print(
                    f"    [wt-ok] {item['slug']} ep{en_no} ({src_lang}, {len(res['pairs'])} pairs, corr={res['mean_corr']})",
                    flush=True,
                )

    batch_sz = max(1, args.workers * 2)
    antibot_abort: str | None = None
    try:
        for b0 in range(0, len(interleaved_series), batch_sz):
            with state_lock:
                done_all = state["ok_ko"] >= args.target_ko_chapters and state["ok_es"] >= args.target_es_chapters
            if done_all or antibot_abort:
                break
            batch = interleaved_series[b0 : b0 + batch_sz]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_series, it): it for it in batch}
                for fut in concurrent.futures.as_completed(futs):
                    it = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        msg = hp.redact_proxy(str(exc))
                        print(f"  [wt-err] {it['slug']}: {msg}", flush=True)
                        if "CAPTCHA" in msg or "anti-bot" in msg:
                            antibot_abort = msg

            with state_lock:
                cat_tmp = cat_path.with_suffix(".json.tmp")
                cat_tmp.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
                cat_tmp.replace(cat_path)
                p_stat = f" proxy=({hp._PROXY_POOL.stats_line()})" if hp._PROXY_POOL else ""
                print(
                    f"[wt-prog] series={min(b0 + batch_sz, len(interleaved_series))}/{len(interleaved_series)} | "
                    f"ok_ko={state['ok_ko']}/{args.target_ko_chapters} ({state['ko_pairs']} pairs) | "
                    f"ok_es={state['ok_es']}/{args.target_es_chapters} ({state['es_pairs']} pairs) | "
                    f"total_pairs={state['ko_pairs'] + state['es_pairs']}{p_stat}",
                    flush=True,
                )
    finally:
        append_f.close()

    with state_lock:
        cat_tmp = cat_path.with_suffix(".json.tmp")
        cat_tmp.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
        cat_tmp.replace(cat_path)
        ordered = [existing[k] for k in sorted(existing.keys())]
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)
    ko_pairs = sum(len(r["pairs"]) for r in ordered if r["src_lang"] == "ko")
    es_pairs = sum(len(r["pairs"]) for r in ordered if r["src_lang"] == "es")
    print(f"[wt-done] KO={state['ok_ko']} ch ({ko_pairs} pairs), ES={state['ok_es']} ch ({es_pairs} pairs) -> {out_jsonl}", flush=True)
    if antibot_abort:
        raise RuntimeError(f"Aborted after anti-bot/CAPTCHA gate: {antibot_abort}")


if __name__ == "__main__":
    main()
