"""Replay a kept run.

    python -m sts_rl.replay <run.json>                 # re-simulate, check it reproduces, print the summary
    python -m sts_rl.replay <run.json> --log           # ... and every step: screen, hp, action as text
    python -m sts_rl.replay <run.json> --log --render  # ... with the full screen before each action
    python -m sts_rl.replay <run.json> --game [--delay 0.6]  # watch it in the real game
    python -m sts_rl.replay --seed 12345 --actions 3,81,...   # without a file

A run is (seed, ascension, final_act, actions); the sim is deterministic, so the same inputs give the same run.
(Run from the repo root with bindings/ on the path: PYTHONPATH=bindings.)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import native
from .archive import load_run
from .obs import decode, describe_action, render
from .seeds import seed_string

REPO = Path(__file__).resolve().parents[2]


def resimulate(run: dict, log=None, show=False) -> dict:
    """Step a fresh Env through the run's actions. Returns its episode dict; raises if an action is not valid."""
    e = native.Env()
    e.reset(int(run["seed"]), int(run.get("ascension", 0)), bool(run.get("final_act", True)),
            run.get("character", "IRONCLAD"), run.get("start_cards", []), bool(run.get("start_thin", False)))
    for k, a in enumerate(run["actions"]):
        if log is not None:
            obs = e.observe()
            if show:
                log(render(obs))
            d = decode(obs)
            log(f"{k:5d}  act{d['act']} F{d['floor']:<2d} {d['screen']:<10s} hp {d['hp']:>3d}/{d['max_hp']:<3d}  "
                f"{describe_action(obs, a)}")
        if not e.step(int(a)):
            raise RuntimeError(f"action {k} ({a}) is not valid: the run does not reproduce")
    return e.episode()


def check(run: dict, ep: dict) -> list:
    """Fields where the re-simulated run differs from the recorded one."""
    keys = ("won", "lost", "floor", "act", "hp", "max_hp", "gold", "deck", "relics")
    return [k for k in keys if k in run and run[k] != ep[k]]


def summary(ep: dict) -> str:
    res = "WON" if ep["won"] else (f"died on floor {ep['floor']}" if ep["lost"] else f"stopped on floor {ep['floor']}")
    lines = [f"{ep.get('character', 'IRONCLAD').lower()}  seed {ep['seed']} ({seed_string(ep['seed'])})  A{ep['ascension']}  {res}  "
             f"hp {ep['hp']}/{ep['max_hp']}  gold {ep['gold']}  {len(ep['actions'])} actions"]
    if ep.get("death"):
        d = ep["death"]
        lines.append(f"death: act {d['act']} floor {d['floor']} {d['room']} {d['encounter'] or d['event']}")
    lines.append(f"deck ({len(ep['deck'])}): " + ", ".join(ep["deck"]))
    lines.append("relics: " + ", ".join(ep["relics"]))
    lines.append("picks: " + ", ".join(f"F{o['floor']} {o['picked'] or 'skip'}" for o in ep["card_offers"]))
    lines.append("upgrades: " + ", ".join(f"F{u['floor']} {u['card']} ({u['source']})" for u in ep["upgrades"]))
    if ep["cards_removed"]:
        lines.append("removed: " + ", ".join(f"F{u['floor']} {u['card']} ({u['source']})" for u in ep["cards_removed"]))
    lines.append("path: " + " ".join(f"{f['floor']}{f['room'][:1]}" + (f"[{f['encounter']} -{f['hp_before'] - f['hp_after']}]"
                                                                      if f.get("fought") else "") for f in ep["path"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sts_rl.replay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="a kept run (.json with seed, ascension, final_act, actions)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--character", default="IRONCLAD", help="with --seed")
    ap.add_argument("--actions", help="comma-separated action indices (with --seed)")
    ap.add_argument("--log", action="store_true", help="print every step")
    ap.add_argument("--render", action="store_true", help="with --log: the full screen before each step")
    ap.add_argument("--game", action="store_true", help="convert to game commands and play them in the real game (scripts/setup_game.py first)")
    ap.add_argument("--delay", type=float, default=0.6, help="with --game: seconds before each command")
    ap.add_argument("--convert-only", action="store_true", help="with --game: only write the playback file")
    ap.add_argument("--out", help="with --game: where to write the playback file")
    a = ap.parse_args(argv)
    if a.run:
        run = load_run(a.run)
    elif a.seed is not None and a.actions:
        run = {"seed": a.seed, "ascension": a.ascension, "final_act": True, "character": a.character.upper(),
               "actions": [int(x) for x in a.actions.split(",") if x]}
    else:
        ap.error("give a run file, or --seed and --actions")
    ep = resimulate(run, log=print if a.log else None, show=a.render)
    print(summary(ep))
    diff = check(run, ep)
    if diff:
        print("MISMATCH with the recorded run: " + ", ".join(diff))
        if run.get("core"):
            from .archive import core_version
            print(f"recorded on core {run['core']}, replayed on {core_version()} (a core change can alter a run)")
        return 1
    print("reproduces: yes" if "deck" in run else "(no recorded end state to compare)")
    if a.game:
        if not a.run:
            ap.error("--game needs a run file")
        out = str(Path(a.out).resolve()) if a.out else str(REPO / "runs" / "playback" / (Path(a.run).stem + ".game.json"))
        cmd = [sys.executable, "-m", "verify.env_replay", str(Path(a.run).resolve()), "--out", out]
        print(" ".join(cmd))
        rc = subprocess.call(cmd, cwd=REPO)
        if rc or a.convert_only:
            return rc
        cmd = [sys.executable, "-m", "verify.playback", out, "--delay", str(a.delay)]
        print(" ".join(cmd))
        return subprocess.call(cmd, cwd=REPO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
