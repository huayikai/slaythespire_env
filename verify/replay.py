"""Comparator: replay cached truth traces through a simulator, without the game.

A simulator adapter gets the trace header (seed, character, ascension) and then the trace's commands, one at a time.
It never sees a truth snapshot: there is no way to hand it truth state, so a replay continues from the simulator's own
state to the end. Each step's snapshot is compared with truth after both go through the adapter's
``project`` (the fields the adapter claims to model; the same function is applied to both sides, and the report states
the projection so partial coverage is visible, never silent).

Result per trace:
* ``exact``: every step equal under the projection, and the simulator ran every command.
* ``diverged``: first differing step recorded (seq, command, leaf diffs); later steps still run and are counted. A
  trace that differs once is diverged even if later steps match again.
* ``sim_stopped``: the simulator refused or could not run a command (``SimStop``: unsupported / illegal / crash);
  steps before it are still compared, and a divergence before it is reported too.
List order is compared everywhere (piles, hand, powers, monsters, action queue), so reordered effects differ.

Exit code: 0 if every trace is exact, 1 otherwise, 2 on a cache error (corrupt / truncated / refused trace).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import trace_cache

MAX_DIFFS = 20


class SimStop(Exception):
    """The simulator cannot run this command (unsupported content, illegal in its state, internal error)."""


class Adapter:
    """Interface every simulator adapter implements."""
    name = "base"
    projection = "full canonical snapshot"

    def reset(self, header: dict) -> dict:
        """Start a run from the header's seed / character / ascension; return the seq 0 snapshot (main menu)."""
        raise NotImplementedError

    def step(self, command: str) -> dict:
        raise NotImplementedError

    def project(self, snapshot: dict) -> Any:
        return snapshot

    def close(self) -> None:
        pass


def diff(a: Any, b: Any, path: str = "") -> list:
    """(path, truth, sim) for every leaf difference (same rules as oracle.canon.diff)."""
    out: list = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((f"{path}/{k}", "<missing>", b[k]))
            elif k not in b:
                out.append((f"{path}/{k}", a[k], "<missing>"))
            else:
                out.extend(diff(a[k], b[k], f"{path}/{k}"))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, f"{path}[{i}]"))
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))
    return out


def replay(trace: dict, adapter: Adapter) -> dict:
    records = trace["records"]
    res: Dict[str, Any] = {"case": trace.get("case"), "sim": adapter.name, "projection": adapter.projection,
                           "steps": len(records), "compared": 0, "differing_steps": 0, "first_divergence": None,
                           "stop": None}
    t0 = time.perf_counter()

    def compare(seq: int, sim_snap: dict) -> None:
        d = diff(adapter.project(records[seq]["snapshot"]), adapter.project(sim_snap))
        res["compared"] += 1
        if d:
            res["differing_steps"] += 1
            if res["first_divergence"] is None:
                res["first_divergence"] = {"seq": seq, "command": records[seq]["command"], "n_diffs": len(d),
                                           "diffs": [list(x) for x in d[:MAX_DIFFS]]}

    try:
        compare(0, adapter.reset(dict(trace["header"])))
        for seq in range(1, len(records)):
            cmd = records[seq]["command"]
            try:
                snap = adapter.step(cmd)
            except SimStop as e:
                res["stop"] = {"seq": seq, "command": cmd, "reason": str(e)}
                break
            compare(seq, snap)
    except SimStop as e:
        res["stop"] = {"seq": 0, "command": None, "reason": str(e)}
    finally:
        adapter.close()
    res["seconds"] = round(time.perf_counter() - t0, 3)
    if res["stop"] is not None:
        res["status"] = "sim_stopped"
    elif res["first_divergence"] is not None:
        res["status"] = "diverged"
    else:
        res["status"] = "exact"
    return res


class EchoAdapter(Adapter):
    """Self-test: replays a given trace's own snapshots.  Proves the plumbing (a trace equals itself); it is built from
    the trace explicitly, outside the comparator, and is not a simulator."""
    name = "echo"

    def __init__(self, trace: dict):
        self._snaps = [r["snapshot"] for r in trace["records"]]
        self._i = 0

    def reset(self, header: dict) -> dict:
        self._i = 0
        return self._snaps[0]

    def step(self, command: str) -> dict:
        self._i += 1
        return self._snaps[self._i]


def _make_adapter(kind: str, trace: dict) -> Adapter:
    if kind == "echo":
        return EchoAdapter(trace)
    if kind == "lightspeed":
        from .lightspeed_adapter import LightspeedAdapter
        return LightspeedAdapter()
    raise ValueError(f"unknown sim {kind!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify.replay")
    ap.add_argument("set")
    ap.add_argument("--sim", default="echo")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--json", type=Path, help="write all results here")
    a = ap.parse_args(argv)
    results: List[dict] = []
    try:
        idx = trace_cache.read_index(a.set)
        for case in a.cases or sorted(idx["traces"]):
            t = trace_cache.load(a.set, case, idx)
            r = replay(t, _make_adapter(a.sim, t))
            results.append(r)
            fd, st = r["first_divergence"], r["stop"]
            extra = ""
            if fd:
                extra += f" first diff seq {fd['seq']} ({fd['command']}): {fd['diffs'][0][0]}"
            if st:
                extra += f" stopped seq {st['seq']} ({st['command']}): {st['reason']}"
            print(f"  {case} {r['status']} {r['compared']}/{r['steps']} steps, {r['differing_steps']} differ{extra}")
    except trace_cache.TraceError as e:
        print(f"cache error: {e}", file=sys.stderr)
        return 2
    by: Dict[str, int] = {}
    for r in results:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print("summary: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0 if results and all(r["status"] == "exact" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
