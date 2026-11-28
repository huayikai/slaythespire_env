"""Build the pinned "unlocked" truth profile under <truth_dir>/profiles/unlocked/.

The profile is a set of game preference files in the format of ``com.megacrit.cardcrawl.helpers.Prefs``: one JSON object
of string -> string per file.  Content:

* ``preferences/STSUnlocks``: every key passed to ``UnlockTracker.addCard/addRelic/addCharacter`` in ``refresh()`` set to
  ``"2"`` (2 = hard-unlocked, ``UnlockTracker.addCard`` keeps a card out of ``lockedCards`` iff ``getInteger(key) == 2``).
* ``preferences/STSUnlockProgress``: ``<CLASS>UnlockLevel = 5`` for the four characters (bundles exist for levels 0-4),
  so no unlock screens appear after a run.
* ``preferences/STSSeenBosses``: every boss key that ``UnlockTracker.isBossSeen`` is asked for (GUARDIAN, GHOST, SLIME,
  CHAMP, AUTOMATON, COLLECTOR, CROW, DONUT, WIZARD) = ``"1"`` (``markBossAsSeen`` writes ``putInteger(key, 1)``, a
  decimal string like every other int pref).  Without it a fresh profile fixes the act boss (``Exordium.initializeBoss``:
  first unseen boss only) instead of shuffling all three with ``monsterRng``; with it the boss order draws from the RNG
  like a veteran profile.
* ``preferences/STSTips``: every tip key of ``TipTracker.refresh()`` = true.  This matters: with ``NEOW_SKIP`` false (a
  brand-new profile) the very first run skips Neow (``Exordium``: ``EmptyRoom`` instead of ``NeowRoom``).
* ``preferences/STSGameplaySettings``: Upload Data false (no metrics upload), Fast Mode true (shorter animations only),
  Particle Effects off.  ``preferences/STSSound``: all volumes 0.
* ``info.displayconfig``: copied from the truth copy (1280x720 windowed, 60 fps).
* ``--act4`` only: ``preferences/STSPlayer`` with ``IRONCLAD_WIN``, ``THE_SILENT_WIN``, ``DEFECT_WIN`` = true, so
  ``Settings.setFinalActAvailability()`` enables act 4: the three
  keys (Recall at rest sites, sapphire key with a chest relic, emerald key elite) and the door to the Heart.  Profile
  name convention: ``unlocked_act4``.

Seeded runs (CommunicationMod ``start ... <seed>`` sets ``Settings.seedSet``) give Neow all options regardless of the
profile (``NeowEvent``: ``bossCount = seedSet ? 1 : 0``), so what the profile changes for a seeded run is: the card/relic
pools (locked vs unlocked), the act boss selection (seen bosses), whether Neow appears at all and its tip popups
(``NEOW_INTRO`` / ``NEOW_SKIP`` tips), and the tutorial tips.

Usage:  python -m oracle.make_profile [--name unlocked] [--act4] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from . import launch

SEEN_BOSSES = ("GUARDIAN", "GHOST", "SLIME", "CHAMP", "AUTOMATON", "COLLECTOR", "CROW", "DONUT", "WIZARD")
CLASSES = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")
ACT4_CLASSES = ("IRONCLAD", "THE_SILENT", "DEFECT")


KEYS = json.loads((Path(__file__).parent / "profile_keys.json").read_text(encoding="utf-8"))


def write_prefs(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="unlocked")
    ap.add_argument("--force", action="store_true", help="replace an existing snapshot")
    ap.add_argument("--act4", action="store_true", help="mark the first three classes as won (final act available)")
    a = ap.parse_args(argv)
    dst = launch.profile_dir(a.name)
    if dst.exists():
        if not a.force:
            raise SystemExit(f"{dst} exists (use --force)")
        shutil.rmtree(dst)
    prefs = dst / "preferences"
    write_prefs(prefs / "STSUnlocks", KEYS["unlocks"])
    write_prefs(prefs / "STSUnlockProgress", {f"{c}UnlockLevel": "5" for c in CLASSES})
    write_prefs(prefs / "STSTips", KEYS["tips"])
    write_prefs(prefs / "STSSeenBosses", {k: "1" for k in SEEN_BOSSES})
    write_prefs(prefs / "STSGameplaySettings", {"Upload Data": "false", "Fast Mode": "true", "Particle Effects": "true"})
    write_prefs(prefs / "STSSound", {"Master Volume": "0.0", "Music Volume": "0.0", "Sound Volume": "0.0",
                                     "Ambience On": "false", "Mute in Bg": "true"})
    if a.act4:
        write_prefs(prefs / "STSPlayer", {f"{c}_WIN": "true" for c in ACT4_CLASSES})
    (dst / "saves").mkdir()
    (dst / "betaPreferences").mkdir()
    shutil.copy2(launch.write_display_config(0), dst / "info.displayconfig")
    print(dst, launch.profile_hash(a.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
