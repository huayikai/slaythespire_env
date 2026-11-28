"""Play a sim-made run back in the real game on the same seed, then score the sim against it.

    python -m verify.playback runs/env_replay/run.cm.json --delay 0.6   # an RL env run (verify.env_replay)

The game gets exactly the sim's commands, in order (the game is never asked which move to make). Each step prints
whether the game state matches the sim's own state for that command (sections run + combat), so you can watch both.
The real-game trace is written like oracle.run_trace (header with TARGET hashes, canonical snapshots, footer) and
scored with verify.replay against a fresh lightspeed replay: the sim continues from its own state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from oracle import launch, run_trace
from oracle.driver import ProtocolError

from . import replay, trace_cache
from .lightspeed_adapter import LightspeedAdapter

SECTIONS = ("run", "combat")


class CommandList:
    """Policy for run_trace: the sim's commands after "start", in order; prints the live comparison."""

    def __init__(self, run: dict, live: bool = True):
        self.cmds = run["commands"][1:]
        self.sim = run["sim"]
        self.i = 0
        self.live = live
        self.view = LightspeedAdapter(sections=SECTIONS)   # projection only; no sim process is started
        self.bad = 0

    def __call__(self, state: dict):
        # ``state`` is the game's reply to command i (0 = start); compare it with the sim's state after that command.
        if self.live:
            want = self.view.project({"_proj": True, **self.sim[self.i]})
            got = self.view.project(state)
            d = replay.diff(got, want)
            self.bad += bool(d)
            cmd = "start" if self.i == 0 else self.cmds[self.i - 1]
            tag = "ok  " if not d else "DIFF"
            gs = state.get("game_state") or {}
            print(f"  {self.i:4d} {tag} {cmd:<14} floor {gs.get('floor')} hp {gs.get('current_hp')} "
                  f"{gs.get('screen_type')}" + ("" if not d else f"  {d[0]}"), flush=True)
        if self.i >= len(self.cmds):
            return None
        cmd = self.cmds[self.i]
        self.i += 1
        return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify.playback")
    ap.add_argument("run", type=Path, help="verify.env_replay output")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds before each command (watching: 0.5-1)")
    ap.add_argument("--profile", help="truth profile (default: the run file's \"profile\", else unlocked)")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    raw = a.run.read_bytes()
    run = json.loads(raw)
    policy_name = f"playback:{run['policy']}:{hashlib.sha256(raw).hexdigest()[:16]}"
    out = a.out or launch.REPO / "runs" / "playback" / (a.run.stem + ".jsonl")
    print(f"{a.run.name}: seed {run['seed']} A{run['ascension']}, {len(run['commands'])} commands "
          f"(sim stop: {run['stop']})", flush=True)
    profile = a.profile or run.get("profile", "unlocked")
    pol = CommandList(run)
    # The game's playtime for this run (recorder Patches.FreezePlaytime): an env run keeps Secret Portal in the pool.
    os.environ["STS_RECORDER_PLAYTIME"] = str(run.get("playtime", 0))
    try:
        run_trace.record(run["seed"], run["character"], run["ascension"], policy_name, len(run["commands"]) + 1,
                         profile, out, a.instance, policy=pol, delay_s=a.delay)
    except launch.LaunchError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    except ProtocolError as e:
        print(f"PROTOCOL ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    t = trace_cache.validate_lines(out.read_text(encoding="utf-8").splitlines(), str(out))
    r = replay.replay(t, LightspeedAdapter(sections=SECTIONS))
    fd = r["first_divergence"]
    print(f"result: {r['status']}, {r['compared']} steps compared, {r['differing_steps']} differ"
          + (f", first at seq {fd['seq']} {fd['command']!r}: {fd['diffs'][:3]}" if fd else "")
          + (f", stop {r['stop']}" if r["stop"] else "") + f"; footer {t['footer']}")
    print(out)
    return 0 if r["status"] == "exact" else 1


if __name__ == "__main__":
    sys.exit(main())
