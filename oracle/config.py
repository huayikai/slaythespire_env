"""Local paths from sts.config.json (git-ignored; template: sts.config.example.json).

    steam_game_dir      the Slay the Spire install (only read)
    steam_workshop_dir  Steam's workshop/content/646570 folder (only read): ModTheSpire and BaseMod come from here
    truth_dir           our own folder: the game copy (game/), profiles/ and appdata/; created by scripts/setup_game.py

The file is looked up in $STS_CONFIG, then the repo root and its parents.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEYS = ("steam_game_dir", "steam_workshop_dir", "truth_dir")


def config_path() -> Path:
    if os.environ.get("STS_CONFIG"):
        return Path(os.environ["STS_CONFIG"])
    for d in (REPO, *REPO.parents):
        if (d / "sts.config.json").is_file():
            return d / "sts.config.json"
    raise SystemExit(f"no sts.config.json: copy {REPO / 'sts.config.example.json'} to {REPO / 'sts.config.json'} "
                     "and set your game paths")


def load() -> dict:
    path = config_path()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in KEYS if not cfg.get(k)]
    if missing:
        raise SystemExit(f"{path}: missing {', '.join(missing)}")
    return cfg


def truth_root() -> Path:
    return Path(load()["truth_dir"])
