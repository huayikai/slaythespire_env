"""Load or extract winning deck templates for synthetic combat practice.

Supports:
  1. Compact JSON / JSONL deck bank files: {"cards": ["Barricade+", ...], "relics": ["Coffee Dripper", ...]}
  2. Standard Slay the Spire .run / .json / .json.gz history files (including Mega Crit 77M dataset chunks).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
from typing import Iterable

from . import native


_CHAR_ALIASES = {
    "ironclad": "IRONCLAD",
    "silent": "THE_SILENT",
    "the_silent": "THE_SILENT",
    "defect": "DEFECT",
    "watcher": "WATCHER",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _build_lookup() -> tuple[dict[str, int], dict[str, int]]:
    card_map: dict[str, int] = {}
    for table_name in ("CARD_GAME_IDS", "CARD_NAMES"):
        table = getattr(native, table_name, ())
        for idx, name in enumerate(table):
            if idx == 0 or not name or name == "INVALID":
                continue
            card_map.setdefault(name, idx)
            card_map.setdefault(_norm(name), idx)
    relic_map: dict[str, int] = {}
    for table_name in ("RELIC_GAME_IDS", "RELIC_NAMES"):
        table = getattr(native, table_name, ())
        for idx, name in enumerate(table):
            if not name or name in ("INVALID", "Invalid"):
                continue
            relic_map.setdefault(name, idx)
            relic_map.setdefault(_norm(name), idx)
    return card_map, relic_map


def parse_card_entry(raw, card_map: dict[str, int]) -> tuple[int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and isinstance(raw[0], int):
        cid, upg = int(raw[0]), int(raw[1])
        return (cid, max(0, upg)) if 0 < cid < len(native.CARD_NAMES) else None
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    upgrades = 0
    if "+" in text:
        base, suffix = text.rsplit("+", 1)
        if suffix == "":
            upgrades = 1
            text = base.strip()
        elif suffix.isdigit():
            upgrades = int(suffix)
            text = base.strip()
    cid = card_map.get(text)
    if cid is None:
        cid = card_map.get(_norm(text))
    if cid is None or cid <= 0:
        return None
    return (cid, upgrades)


def parse_relic_entry(raw, relic_map: dict[str, int]) -> int | None:
    if isinstance(raw, int):
        return raw if 0 <= raw < len(native.RELIC_NAMES) else None
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    rid = relic_map.get(text)
    if rid is None:
        rid = relic_map.get(_norm(text))
    return rid


def _iter_records(path: Path) -> Iterable[dict]:
    files = [path] if path.is_file() else sorted(
        p for p in path.rglob("*")
        if p.is_file() and (p.suffix in (".json", ".jsonl", ".run") or p.name.endswith(".json.gz") or p.name.endswith(".jsonl.gz"))
    )
    for fp in files:
        opener = gzip.open if fp.suffix == ".gz" else open
        try:
            with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                if fp.name.endswith(".jsonl") or fp.name.endswith(".jsonl.gz"):
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            yield obj
                else:
                    data = json.load(f)
                    if isinstance(data, dict):
                        if "decks" in data and isinstance(data["decks"], list):
                            for item in data["decks"]:
                                if isinstance(item, dict):
                                    yield item
                        else:
                            yield data
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict):
                                yield item
        except (OSError, json.JSONDecodeError, EOFError):
            continue


def _unwrap_record(rec: dict) -> dict:
    if "event" in rec and isinstance(rec["event"], dict):
        return rec["event"]
    return rec


def load_deck_bank(
    path: str | Path,
    character: str = "ironclad",
    *,
    min_ascension: int = 0,
    heart_only: bool = False,
    max_decks: int = 50000,
) -> list[tuple[list[tuple[int, int]], list[int]]]:
    """Load deck templates as [(cards[(id, upgrades)], relics[id]), ...] for VecEnv.set_practice_deck_bank."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Practice deck bank not found: {src}")
    want_char = _CHAR_ALIASES.get(character.lower(), character.upper())
    card_map, relic_map = _build_lookup()
    out: list[tuple[list[tuple[int, int]], list[int]]] = []
    for raw_rec in _iter_records(src):
        rec = _unwrap_record(raw_rec)
        # Compact bank format: {"cards": [...], "relics": [...]} (optional character metadata)
        is_run_record = "master_deck" in rec or "victory" in rec or "character_chosen" in rec
        if is_run_record:
            if rec.get("is_daily") or rec.get("is_endless") or rec.get("is_trial") or rec.get("chose_seed"):
                continue
            ch = str(rec.get("character_chosen", "")).upper()
            if ch and ch != want_char:
                continue
            if "victory" in rec and not rec.get("victory"):
                continue
            if int(rec.get("ascension_level", 0) or 0) < min_ascension:
                continue
            if heart_only and int(rec.get("floor_reached", 0) or 0) < 56:
                continue
            raw_cards = rec.get("master_deck") or rec.get("cards") or rec.get("deck") or []
            raw_relics_check = rec.get("relics") or []
            if len(raw_relics_check) > 35 or len(raw_cards) > 60:
                continue
        else:
            ch = str(rec.get("character", "")).upper()
            if ch and _CHAR_ALIASES.get(ch.lower(), ch) != want_char:
                continue
            raw_cards = rec.get("cards") or rec.get("deck") or []
        raw_relics = rec.get("relics") or []
        cards = [c for item in raw_cards if (c := parse_card_entry(item, card_map)) is not None]
        if len(cards) < 5:
            continue
        relics = [r for item in raw_relics if (r := parse_relic_entry(item, relic_map)) is not None]
        out.append((cards, relics))
        if max_decks and len(out) >= max_decks:
            break
    return out


def export_deck_bank(
    src: str | Path,
    dst: str | Path,
    character: str = "ironclad",
    *,
    min_ascension: int = 20,
    heart_only: bool = True,
    max_decks: int = 50000,
) -> int:
    """Filter raw .run / .json.gz archives into a compact JSONL deck bank using game string IDs."""
    templates = load_deck_bank(src, character, min_ascension=min_ascension, heart_only=heart_only, max_decks=max_decks)
    card_ids = getattr(native, "CARD_GAME_IDS", native.CARD_NAMES)
    relic_ids = getattr(native, "RELIC_GAME_IDS", native.RELIC_NAMES)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as f:
        for cards, relics in templates:
            row = {
                "character": character.lower(),
                "cards": [f"{card_ids[cid]}+{upg}" if upg > 1 else (f"{card_ids[cid]}+" if upg == 1 else card_ids[cid])
                          for cid, upg in cards],
                "relics": [relic_ids[rid] for rid in relics],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(templates)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Extract a compact JSONL practice deck bank from STS1 .run/.json.gz logs.")
    p.add_argument("src", help="Input file or directory (.run, .json, .jsonl, .json.gz)")
    p.add_argument("-o", "--out", required=True, help="Output .jsonl path")
    p.add_argument("--character", choices=("ironclad", "silent", "defect", "watcher"), default="ironclad")
    p.add_argument("--min-ascension", type=int, default=20)
    p.add_argument("--heart-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-decks", type=int, default=50000)
    args = p.parse_args(argv)
    n = export_deck_bank(
        args.src, args.out, args.character,
        min_ascension=args.min_ascension, heart_only=args.heart_only, max_decks=args.max_decks,
    )
    print(f"Exported {n} {args.character} decks -> {args.out}")


if __name__ == "__main__":
    main()
