#!/usr/bin/env python3
"""
Build Leak-Free Multi-Task Aidoku v6 SFT & On-Policy DPO Datasets.

Outputs in `/Users/pqi-mbp/aidoku-translation-train/datasets/v6/`:
  - `train_v6.jsonl`       (Multi-task: rich_translate + standard_translate + Pass-2 scene_editor)
  - `val_v6.jsonl`         (Strictly `val_series.json`, covering rich + standard tasks)
  - `dpo_train_v6.jsonl`   (True on-policy `v5-e4b` failure pairs across rich, standard, and editor tasks)
  - `dpo_val_v6.jsonl`     (Series-disjoint DPO validation split)

Enforces Homelab Training Gate 2:
  - Strict series disjointness against `val_series.json` and `blind_exam_series.json`
  - Zero duplicate IDs, zero ALL-CAPS targets, zero markdown `*`, zero Hangul/CJK leaks
  - Official WEBTOON (`wt-*`) 2x weighting with shifted chunk boundaries (zero duplicate rows)
  - ~10% realistic iOS Vision OCR noise augmentation on source text only
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_v3_dataset import CJK_OR_HANGUL_RE, is_all_caps_latin, is_valid_clean_target
from eval_gguf_metal import chrf_pp

DEFAULT_ROOT = Path("/Users/pqi-mbp/aidoku-translation-train/datasets")

# Common English words that start sentences or get capitalized — excluded from deterministic proper-noun glossary
COMMON_CAP_WORDS = {
    "I", "I'm", "I've", "I'll", "I'd", "You", "You're", "He", "He's", "She", "She's",
    "We", "We're", "They", "They're", "It", "It's", "The", "This", "That", "These", "Those",
    "What", "Why", "Who", "Where", "When", "How", "Yes", "No", "Yeah", "Nope", "Wait",
    "Stop", "Hey", "Well", "Oh", "Ah", "Uh", "Huh", "Haa", "Ugh", "Hmm", "Okay", "Ok",
    "Right", "Sure", "Fine", "Good", "Great", "Nice", "Sorry", "Please", "Thanks", "Thank",
    "Look", "Listen", "Come", "Go", "Let", "Let's", "Don't", "Do", "Did", "Does", "Can",
    "Can't", "Could", "Would", "Should", "Will", "Won't", "Just", "Now", "Then", "Here",
    "There", "And", "But", "Or", "So", "If", "Because", "Because", "Maybe", "Actually",
    "Really", "Even", "Still", "Already", "Never", "Always", "All", "Some", "Not", "My",
    "Your", "His", "Her", "Our", "Their", "Me", "Him", "Us", "Them", "Damn", "Fuck", "Shit",
    "God", "Jesus", "Hell", "Mom", "Dad", "Mother", "Father", "Brother", "Sister", "Sir",
    "Ma'am", "Miss", "Mr", "Mrs", "Ms", "Dr", "Boss", "Chief", "Director", "President",
    "Professor", "Teacher", "Doctor", "Manager", "Captain", "Master", "Lord", "Lady",
    "Are", "Is", "Am", "Was", "Were", "Have", "Has", "Had", "Be", "Been", "Being",
    "Wait", "Hold", "Give", "Take", "Get", "Got", "Make", "Made", "Know", "Think", "See",
    "Say", "Said", "Tell", "Told", "Want", "Need", "Feel", "Like", "Love", "Hate", "Leave",
    "Stay", "Keep", "Put", "Try", "Use", "Work", "Play", "Run", "Walk", "Sit", "Stand",
    "One", "Two", "Three", "First", "Last", "Next", "Only", "More", "Most", "Very", "Too",
    "Much", "Many", "Nothing", "Something", "Everything", "Anything", "Someone", "Anyone",
    "Everyone", "Nobody", "Somebody", "Anybody", "Everybody", "Today", "Tomorrow", "Yesterday",
    "Morning", "Night", "Anyway", "Seriously", "Honestly", "Wait", "Whoa", "Wow", "Gasp",
    "Sigh", "Hmph", "Tsk", "Agh", "Ack", "Argh", "Ouch", "Phew", "Whew", "Yikes", "Oops",
    "Of", "In", "On", "At", "To", "For", "From", "With", "By", "About", "Into", "Out", "Up",
    "Down", "Off", "Over", "Under", "Again", "Back", "Away", "After", "Before", "Since",
    "While", "Until", "Though", "Although", "Unless", "Whether", "Either", "Neither", "Both",
    "Such", "Much", "Little", "Few", "Enough", "Quite", "Rather", "Pretty", "Almost",
    "Excuse", "Pardon", "Welcome", "Hello", "Hi", "Bye", "Goodbye", "See", "Later",
}

HONORIFIC_TERMS = {
    "Oppa", "Noona", "Hyung", "Unnie", "Sunbae", "Hoobae", "Ahjussi", "Ahjumma",
    "Team Leader", "Department Head", "Section Chief", "My Lady", "Your Grace", "Your Highness",
}

PROPER_NOUN_RE = re.compile(r"(?<![.!?…]\s)(?<!^)\b([A-Z][a-z]{2,}(?:[- ][A-Z][a-z]{2,})?)\b")


def extract_deterministic_glossary(prior_en_lines: list[str]) -> list[str]:
    """Deterministically extract recurring character names & honorifics from prior chapter lines."""
    if not prior_en_lines:
        return []
    counts: Counter[str] = Counter()
    for line in prior_en_lines:
        for h in HONORIFIC_TERMS:
            if re.search(rf"\b{re.escape(h)}\b", line):
                counts[h] += 1
        for m in PROPER_NOUN_RE.finditer(line):
            cand = m.group(1).strip()
            parts = cand.split()
            if all(p in COMMON_CAP_WORDS for p in parts):
                continue
            if parts[0] in COMMON_CAP_WORDS and len(parts) == 1:
                continue
            counts[cand] += 1

    # Require >= 2 occurrences OR a 2-word Korean-style name / honorific
    glossary = []
    for term, cnt in counts.most_common(12):
        if cnt >= 2 or term in HONORIFIC_TERMS or (" " in term and len(term) >= 6):
            glossary.append(term)
        if len(glossary) >= 8:
            break
    return glossary


def inject_ocr_noise(text: str, lang: str, rng: random.Random) -> str:
    """Inject realistic iOS Vision OCR noise observed in live Aidoku comic logs."""
    s = text
    if lang == "ko":
        roll = rng.random()
        if roll < 0.25 and s.startswith("그,"):
            return "7," + s[2:]
        if roll < 0.35 and s.startswith("어,"):
            return "0," + s[2:]
        if roll < 0.50 and "하아" in s:
            return s.replace("하아", rng.choice(["하야", "하가"]), 1)
        if roll < 0.65 and ("고..." in s or "고…" in s):
            return s.replace("고...", "7...", 1).replace("고…", "7…", 1)
        if roll < 0.80 and len(s) >= 4 and "\uAC00" <= s[0] <= "\uD7A3":
            return rng.choice(["0", "7, "]) + s
        # Drop one space between Hangul words
        if " " in s:
            parts = s.split(" ")
            if len(parts) >= 3:
                idx = rng.randint(0, len(parts) - 2)
                return " ".join(parts[:idx] + [parts[idx] + parts[idx + 1]] + parts[idx + 2 :])
        return s
    else:
        roll = rng.random()
        if roll < 0.22 and "¡Sí" in s:
            return s.replace("¡Sí", rng.choice(["¡Isí", "Sl"]), 1)
        if roll < 0.36 and "Puede" in s:
            return s.replace("Puede", "Phede", 1)
        if roll < 0.48 and "puede" in s:
            return s.replace("puede", "phede", 1)
        if roll < 0.65 and s.startswith("¡"):
            return "I" + s[1:]
        if roll < 0.82 and s.startswith("¿"):
            return s[1:]
        # Strip Spanish accents or uppercase
        if roll < 0.92:
            tbl = str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU")
            cand = s.translate(tbl)
            if cand != s:
                return cand
        return s.upper()


def load_clean_pairs(path: Path) -> list[dict[str, Any]]:
    rows = []
    for l in path.open("r", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("v3_valid") is not True:
            continue
        src = (r.get("src_text") or r.get("ko") or "").strip()
        en = (r.get("clean_en") or r.get("clean_en_v2") or "").strip()
        if not src or not en:
            continue
        if not is_valid_clean_target(en) or is_all_caps_latin(en) or CJK_OR_HANGUL_RE.search(en) or "*" in en:
            continue
        rows.append(
            {
                "slug": r["slug"],
                "title": (r.get("title") or r["slug"]).strip(),
                "genres": r.get("genres") or [],
                "chapter": int(r["chapter"]),
                "pair_idx": int(r.get("pair_idx", 0)),
                "src_lang": r.get("src_lang") or "ko",
                "src": src,
                "en": en,
            }
        )
    return rows


def pack_chapter_rows(
    pairs: list[dict[str, Any]],
    *,
    task: str,
    seed: int,
    single_prob: float = 0.18,
    ocr_noise_prob: float = 0.10,
    pass_tag: str = "p1",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_ch: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in pairs:
        by_ch[(r["src_lang"], r["slug"], r["chapter"])].append(r)

    out_rows: list[dict[str, Any]] = []
    for (lang, slug, ch), items in sorted(by_ch.items()):
        items.sort(key=lambda x: x["pair_idx"])
        title = items[0]["title"]
        genres = items[0]["genres"]
        n = len(items)
        i = 0
        prior_pairs: list[list[str]] = []
        prior_en: list[str] = []

        while i < n:
            if rng.random() < single_prob or (n - i) == 1:
                sz = 1
            else:
                sz = min(rng.randint(2, 5), n - i)
            chunk = items[i : i + sz]
            nxt = items[i + sz : i + sz + 2]

            srcs = [x["src"] for x in chunk]
            refs = [x["en"] for x in chunk]

            # Optional realistic Vision OCR noise on source only
            if ocr_noise_prob > 0 and rng.random() < ocr_noise_prob:
                k_idx = rng.randrange(len(srcs))
                srcs[k_idx] = inject_ocr_noise(srcs[k_idx], lang, rng)

            row_id = f"{task}_{pass_tag}_{slug}_ch{ch}_{lang}_{i}_{i+sz-1}"
            if task == "rich":
                glossary = extract_deterministic_glossary(prior_en)
                out_rows.append(
                    {
                        "id": row_id,
                        "task": "rich",
                        "slug": slug,
                        "title": title,
                        "genres": genres,
                        "chapter": ch,
                        "src_lang": lang,
                        "mode": "single" if sz == 1 else "batch",
                        "glossary": glossary,
                        "prev_pairs": prior_pairs[-10:],
                        "prev_lines": prior_en[-5:],
                        "src_bubbles": srcs,
                        "next_bubbles": [x["src"] for x in nxt],
                        "en_targets": refs,
                    }
                )
            else:
                out_rows.append(
                    {
                        "id": row_id,
                        "task": "standard",
                        "slug": slug,
                        "title": title,
                        "genres": genres,
                        "chapter": ch,
                        "src_lang": lang,
                        "mode": "single" if sz == 1 else "batch",
                        "prev_lines": prior_en[-5:],
                        "src_bubbles": srcs,
                        "en_targets": refs,
                    }
                )

            for x in chunk:
                prior_pairs.append([x["src"], x["en"]])
                prior_en.append(x["en"])
            i += sz

    return out_rows


def build_editor_and_dpo_from_onpolicy(
    onpolicy_path: Path,
    val_series: set[str],
    blind_series: set[str],
    seed: int = 602,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build:
      1. Pass-2 Scene Editor SFT rows (real on-policy v5 drafts -> verified official/human EN)
      2. On-policy DPO train rows (series-disjoint from DPO val!)
      3. On-policy DPO val rows
    """
    rng = random.Random(seed)
    scenes = [json.loads(l) for l in onpolicy_path.open("r", encoding="utf-8") if l.strip()]

    editor_sft: list[dict[str, Any]] = []
    dpo_candidates: list[dict[str, Any]] = []

    for sc in scenes:
        slug = sc["slug"]
        assert slug not in val_series and slug not in blind_series, f"On-policy leakage: {slug}"
        lang = sc["src_lang"]
        srcs = sc["src_bubbles"]
        refs = sc["en_targets"]
        drafts = sc["v5_drafts"]
        if len(srcs) != len(refs) or len(srcs) != len(drafts):
            continue
        # Hygiene verify targets
        if any((not is_valid_clean_target(t) or is_all_caps_latin(t) or CJK_OR_HANGUL_RE.search(t) or "*" in t) for t in refs):
            continue
        # Guard against rare misaligned scene where v5 is completely unrelated (< 18 chrF overall)
        if sc["scene_chrf"] < 18.0:
            continue

        prior_en = [p[1] for p in sc["prev_pairs"]]
        glossary = extract_deterministic_glossary(prior_en)

        # 1) Full-scene Pass-2 Editor SFT example (all scenes: both hard scenes needing fixes AND good scenes teaching surgical restraint!)
        editor_sft.append(
            {
                "id": f"ed_real_{sc['scene_id']}",
                "task": "editor",
                "slug": slug,
                "title": sc["title"],
                "genres": sc["genres"],
                "chapter": sc["chapter"],
                "src_lang": lang,
                "mode": "batch",
                "glossary": glossary,
                "prev_pairs": sc["prev_pairs"][-6:],
                "prev_lines": prior_en[-5:],
                "src_bubbles": srcs,
                "draft_en": drafts,
                "en_targets": refs,
            }
        )

        # Also add a clean-identity editor example for 25% of scenes (draft == ref) so Pass 2 never over-rewrites already-official lines
        if rng.random() < 0.25:
            editor_sft.append(
                {
                    "id": f"ed_keep_{sc['scene_id']}",
                    "task": "editor",
                    "slug": slug,
                    "title": sc["title"],
                    "genres": sc["genres"],
                    "chapter": sc["chapter"],
                    "src_lang": lang,
                    "mode": "batch",
                    "glossary": glossary,
                    "prev_pairs": sc["prev_pairs"][-6:],
                    "prev_lines": prior_en[-5:],
                    "src_bubbles": srcs,
                    "draft_en": refs,
                    "en_targets": refs,
                }
            )

        # 2) Mine On-Policy DPO pairs from hard scenes & hard 2-4 bubble subchunks
        # Condition: meaningful quality gap (22 <= chrF <= 72) AND sane length ratio (prevents misaligned refs!)
        def sane_len(a_list: list[str], b_list: list[str]) -> bool:
            la = max(1, sum(len(x) for x in a_list))
            lb = max(1, sum(len(x) for x in b_list))
            ratio = la / lb
            return 0.45 <= ratio <= 2.25

        # (a) Rich-context translation DPO on hard 3-4 bubble sub-chunks
        for start in range(0, len(srcs), 4):
            sub_s = srcs[start : start + 4]
            sub_r = refs[start : start + 4]
            sub_d = drafts[start : start + 4]
            if len(sub_s) < 2 or sub_r == sub_d:
                continue
            c = chrf_pp(sub_d, sub_r)
            if 24.0 <= c <= 70.0 and sane_len(sub_r, sub_d):
                sub_prev = sc["prev_pairs"] + [[s, r] for s, r in zip(srcs[:start], refs[:start])]
                sub_nxt = srcs[start + len(sub_s) : start + len(sub_s) + 2] or sc.get("next_bubbles", [])
                dpo_candidates.append(
                    {
                        "id": f"dpo_rich_{sc['scene_id']}_{start}",
                        "task": "rich",
                        "slug": slug,
                        "title": sc["title"],
                        "genres": sc["genres"],
                        "src_lang": lang,
                        "glossary": glossary,
                        "prev_pairs": sub_prev[-10:],
                        "prev_lines": [p[1] for p in sub_prev[-5:]],
                        "src_bubbles": sub_s,
                        "next_bubbles": sub_nxt[:2],
                        "chosen_targets": sub_r,
                        "rejected_targets": sub_d,
                        "v5_chrf": round(c, 2),
                    }
                )
                # Also 40% chance of standard-prompt DPO on the same hard failure so zero-context improves too!
                if rng.random() < 0.40:
                    dpo_candidates.append(
                        {
                            "id": f"dpo_std_{sc['scene_id']}_{start}",
                            "task": "standard",
                            "slug": slug,
                            "title": sc["title"],
                            "genres": sc["genres"],
                            "src_lang": lang,
                            "prev_lines": [p[1] for p in sub_prev[-5:]],
                            "src_bubbles": sub_s,
                            "chosen_targets": sub_r,
                            "rejected_targets": sub_d,
                            "v5_chrf": round(c, 2),
                        }
                    )

        # (b) Pass-2 Scene Editor DPO: chosen=official EN vs rejected=rubber-stamped v5 draft!
        if 25.0 <= sc["scene_chrf"] <= 68.0 and drafts != refs and sane_len(refs, drafts):
            dpo_candidates.append(
                {
                    "id": f"dpo_ed_{sc['scene_id']}",
                    "task": "editor",
                    "slug": slug,
                    "title": sc["title"],
                    "genres": sc["genres"],
                    "src_lang": lang,
                    "glossary": glossary,
                    "prev_pairs": sc["prev_pairs"][-6:],
                    "prev_lines": prior_en[-5:],
                    "src_bubbles": srcs,
                    "draft_en": drafts,
                    "chosen_targets": refs,
                    "rejected_targets": drafts,
                    "v5_chrf": sc["scene_chrf"],
                }
            )

    # Balance KO/ES and split DPO by series (90% train / 10% val)
    ko_dpo = [d for d in dpo_candidates if d["src_lang"] == "ko"]
    es_dpo = [d for d in dpo_candidates if d["src_lang"] == "es"]
    rng.shuffle(ko_dpo)
    rng.shuffle(es_dpo)
    # Cap so KO/ES stay balanced and DPO runs in ~10-12 min on Colab G4 (~1,600 train + ~160 val)
    per_lang_cap = min(900, max(len(ko_dpo), len(es_dpo)))
    balanced = ko_dpo[:per_lang_cap] + es_dpo[:per_lang_cap]

    all_slugs = sorted({d["slug"] for d in balanced})
    rng.shuffle(all_slugs)
    val_slug_count = max(8, len(all_slugs) // 10)
    dpo_val_slugs = set(all_slugs[:val_slug_count])

    dpo_train = [d for d in balanced if d["slug"] not in dpo_val_slugs]
    dpo_val = [d for d in balanced if d["slug"] in dpo_val_slugs]
    rng.shuffle(dpo_train)
    rng.shuffle(dpo_val)
    return editor_sft, dpo_train, dpo_val


def verify_sft_hygiene(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    ids = Counter(r["id"] for r in rows)
    assert all(c == 1 for c in ids.values()), f"{name}: duplicate IDs!"
    for r in rows:
        for t in r["en_targets"]:
            assert not is_all_caps_latin(t), f"{name}: all-caps target in {r['id']}: {t}"
            assert "*" not in t, f"{name}: markdown '*' in {r['id']}: {t}"
            assert not CJK_OR_HANGUL_RE.search(t), f"{name}: CJK/Hangul leak in {r['id']}: {t}"
    return {
        "rows": len(rows),
        "bubbles": sum(len(r["src_bubbles"]) for r in rows),
        "by_lang": dict(Counter(r["src_lang"] for r in rows)),
        "by_task": dict(Counter(r.get("task", "standard") for r in rows)),
        "by_mode": dict(Counter(r.get("mode", "batch") for r in rows)),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pairs", type=Path, default=DEFAULT_ROOT / "v4/train_v4_pairs.jsonl")
    ap.add_argument("--val-pairs", type=Path, default=DEFAULT_ROOT / "v3/val_v3_pairs.jsonl")
    ap.add_argument("--onpolicy", type=Path, default=DEFAULT_ROOT / "v6/onpolicy_v5_scenes.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_ROOT / "v6")
    ap.add_argument("--seed", type=int, default=600)
    args = ap.parse_args()

    val_series = set(json.loads((DEFAULT_ROOT / "v2_final/val_series.json").read_text()))
    blind_series = set(json.loads((DEFAULT_ROOT / "v2_final/blind_exam_series.json").read_text()))
    assert val_series.isdisjoint(blind_series)

    train_pairs = load_clean_pairs(args.train_pairs)
    val_pairs = load_clean_pairs(args.val_pairs)

    tr_slugs = {r["slug"] for r in train_pairs}
    va_slugs = {r["slug"] for r in val_pairs}
    assert tr_slugs.isdisjoint(val_series), "Train leaks val_series!"
    assert tr_slugs.isdisjoint(blind_series), "Train leaks blind_series!"
    assert va_slugs.issubset(val_series), "Val has non-val series!"
    assert va_slugs.isdisjoint(blind_series), "Val leaks blind_series!"

    # 1) Rich-context SFT rows (all train pairs + shifted 2nd pass on official WEBTOON wt-* with batch-only >=2 chunks)
    rich_all = pack_chapter_rows(train_pairs, task="rich", seed=args.seed + 1, single_prob=0.18, ocr_noise_prob=0.10, pass_tag="p1")
    wt_pairs = [r for r in train_pairs if r["slug"].startswith("wt-")]
    rich_wt_2 = pack_chapter_rows(wt_pairs, task="rich", seed=args.seed + 2, single_prob=0.0, ocr_noise_prob=0.06, pass_tag="wt2")

    # 2) Backward-compatible standard SFT rows (sampled from train_pairs with shifted boundaries)
    std_all = pack_chapter_rows(train_pairs, task="standard", seed=args.seed + 3, single_prob=0.22, ocr_noise_prob=0.08, pass_tag="std")
    rng = random.Random(args.seed + 4)
    rng.shuffle(std_all)
    std_take = std_all[:11000]

    # 3) Real On-Policy Pass-2 Scene Editor SFT + On-Policy DPO pairs
    editor_sft, dpo_train, dpo_val = build_editor_and_dpo_from_onpolicy(
        args.onpolicy, val_series, blind_series, seed=args.seed + 5
    )

    # 4) Validation split (rich + standard from val_series only, deduplicated)
    val_rich = pack_chapter_rows(val_pairs, task="rich", seed=args.seed + 10, single_prob=0.20, ocr_noise_prob=0.0, pass_tag="valr")
    val_std = pack_chapter_rows(val_pairs, task="standard", seed=args.seed + 11, single_prob=0.25, ocr_noise_prob=0.0, pass_tag="vals")
    val_v6 = val_rich + val_std

    # Gate 2: Zero exact input/pair leakage against val_v6, blind_exam_v3, and chapter_eval_v6
    def norm_in_key(bubbles: list[str]) -> str:
        return "\n".join(b.strip().lower() for b in bubbles)

    forbidden_inputs: set[str] = {norm_in_key(r["src_bubbles"]) for r in val_v6}
    blind_path = DEFAULT_ROOT / "v3/blind_exam_v3.jsonl"
    if blind_path.exists():
        for l in blind_path.open("r", encoding="utf-8"):
            if l.strip():
                b = json.loads(l)
                forbidden_inputs.add(norm_in_key(b.get("src_bubbles") or b.get("ko_bubbles") or []))
    ch_eval_path = DEFAULT_ROOT / "v6_eval/chapter_eval_v6.jsonl"
    if ch_eval_path.exists():
        for l in ch_eval_path.open("r", encoding="utf-8"):
            if l.strip():
                ch = json.loads(l)
                for b in ch.get("bubbles", []):
                    forbidden_inputs.add(norm_in_key([b["src"]]))

    # Assemble train_v6 with priority: editor_sft -> rich_all -> std_take -> rich_wt_2, deduplicating exact (src, tgt) pairs
    raw_train = editor_sft + rich_all + std_take + rich_wt_2
    seen_pairs: set[tuple[str, str]] = set()
    train_v6: list[dict[str, Any]] = []
    dropped_leak = 0
    dropped_dup = 0
    for r in raw_train:
        in_k = norm_in_key(r["src_bubbles"])
        if in_k in forbidden_inputs:
            dropped_leak += 1
            continue
        pair_k = (in_k, norm_in_key(r["en_targets"]))
        if pair_k in seen_pairs:
            dropped_dup += 1
            continue
        seen_pairs.add(pair_k)
        train_v6.append(r)

    rng.shuffle(train_v6)
    print(f"[build_v6] Filtered train_v6: kept={len(train_v6)}, dropped_leak={dropped_leak}, dropped_dup={dropped_dup}", flush=True)

    write_jsonl(args.out_dir / "train_v6.jsonl", train_v6)
    write_jsonl(args.out_dir / "val_v6.jsonl", val_v6)
    write_jsonl(args.out_dir / "dpo_train_v6.jsonl", dpo_train)
    write_jsonl(args.out_dir / "dpo_val_v6.jsonl", dpo_val)

    report = {
        "train_v6": verify_sft_hygiene(train_v6, "train_v6"),
        "val_v6": verify_sft_hygiene(val_v6, "val_v6"),
        "dpo_train_v6": {
            "rows": len(dpo_train),
            "by_lang": dict(Counter(d["src_lang"] for d in dpo_train)),
            "by_task": dict(Counter(d["task"] for d in dpo_train)),
        },
        "dpo_val_v6": {
            "rows": len(dpo_val),
            "by_lang": dict(Counter(d["src_lang"] for d in dpo_val)),
            "by_task": dict(Counter(d["task"] for d in dpo_val)),
        },
    }
    (args.out_dir / "v6_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
