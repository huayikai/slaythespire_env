"""Recheck completed local truth traces, including RNG streams, and save coverage."""
import json
from pathlib import Path
import sys
import os
from collections import Counter

sys.path.insert(0, os.environ.get("STS_ENV_BUILD", str(Path(__file__).resolve().parents[1] / "build/core/Release")))
import sts_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify import replay, trace_cache
from verify.lightspeed_adapter import LightspeedAdapter


def diagnose_rng(trace):
    adapter = LightspeedAdapter(sections=("rng",))
    counts = Counter()
    first = {}
    try:
        for index, record in enumerate(trace["records"]):
            state = adapter.reset(trace["header"]) if index == 0 else adapter.step(record["command"])
            truth = record["snapshot"]
            scope = "combat" if (truth.get("game_state") or {}).get("combat_state") else "outside_combat"
            for path, want, got in replay.diff(adapter.project(truth), adapter.project(state)):
                key = scope + path
                counts[key] += 1
                first.setdefault(key, {"seq": record["seq"], "command": record["command"], "truth": want, "sim": got})
    finally:
        adapter.close()
    return {"difference_counts": dict(counts), "first_examples": first}


def check_playability(trace, path):
    converted = json.loads((ROOT / "runs/env_replay/test" / path.name.replace(".jsonl", ".json")).read_text())
    records = {r["seq"]: r for r in trace["records"]}
    env = sts_env.Env()
    env.reset(converted["env_seed"], converted["ascension"], converted["final_act"], converted["character"])
    checked = 0
    differences = []
    for action_index, command_start, count in converted["env_map"]:
        snapshot = records[command_start]["snapshot"]
        state = snapshot.get("game_state") or {}
        combat = state.get("combat_state")
        mask = env.mask()
        if combat and "play" in snapshot.get("available_commands", []):
            for slot, card in enumerate(combat["hand"]):
                got = bool(mask[5 * slot:5 * slot + 5].any())
                want = bool(card["is_playable"])
                checked += 1
                if got != want:
                    differences.append({"action_index": action_index, "hand_slot": slot,
                                        "card": card["id"], "truth": want, "sim": got})
            checked += 1
            if bool(mask[80]) != ("end" in snapshot["available_commands"]):
                differences.append({"action_index": action_index, "action": "end"})
        if not env.step(converted["env_actions"][action_index]):
            raise RuntimeError(f"Invalid recorded action {action_index}")
    return {"checked": checked, "differences": differences,
            "scope": "per-card playability and end-turn at ordinary combat decisions"}


def main():
    results = []
    for path in sorted((ROOT / "runs/playback").glob("*.cm.jsonl")):
        if not path.stat().st_size:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if json.loads(lines[-1]).get("type") != "footer":
            continue
        trace = trace_cache.validate_lines(lines, str(path))
        row = {"trace": path.name}
        for label, sections in (("state", ("run", "combat")),
                                ("state_and_rng", ("run", "combat", "rng"))):
            row[label] = replay.replay(trace, LightspeedAdapter(sections=sections))
        row["playability"] = check_playability(trace, path)
        row["rng_diagnosis"] = diagnose_rng(trace)
        row["coverage"] = {"full_legal_action_set": False, "powers_and_counters": False,
                           "enemy_intent": False, "all_observation_columns": False}
        results.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)
    out = ROOT / "runs/local_correctness.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if results and all(r["state"]["status"] == "exact" and not r["playability"]["differences"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
