"""Run reproducible environment checks without installing or starting the game."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--batch-envs", type=int, default=8)
    parser.add_argument("--batch-steps", type=int, default=200)
    args = parser.parse_args()
    if min(args.games, args.batch_envs, args.batch_steps) < 1:
        parser.error("Check sizes must be positive")
    build = ROOT / "build/core/Release"
    suffix = ".exe" if platform.system() == "Windows" else ""
    native = build / f"sts_env_check{suffix}"
    replay = build / f"sts_replay{suffix}"
    if not native.is_file() or not replay.is_file():
        parser.error("Build first with python scripts/build.py")
    output = ROOT / "build/validation"
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STS_ENV_BUILD=str(build), STS_REPLAY_EXE=str(replay))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "bindings"), str(ROOT), env.get("PYTHONPATH", "")])
    commands = [
        ("native_a0", [str(native), "check", str(args.games), "0", "IRONCLAD"]),
        ("native_a20", [str(native), "check", str(args.games), "20", "IRONCLAD"]),
        ("leak_negative_controls", [str(native), "control", "10", "IRONCLAD"]),
        ("python_batch_parity", [sys.executable, "-m", "sts_rl.check_env", "--n", str(args.batch_envs),
                                "--steps", str(args.batch_steps)]),
        ("combat_practice", [sys.executable, "-c", "from sts_rl.check_env import check_practice; check_practice()"]),
        ("command_conversion", [sys.executable, "-m", "verify.env_replay", "--test", "2",
                                "--out-dir", str(output / "env_conversion")]),
    ]
    rows = []
    for name, command in commands:
        print(f"Running {name}", flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        (output / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        rows.append({"check": name, "returncode": result.returncode, "passed": result.returncode == 0})
        print(f"{name}: {'PASS' if result.returncode == 0 else 'FAIL'}", flush=True)
    summary = {"passed": all(row["passed"] for row in rows), "python": sys.version,
               "checks": rows, "scope": "simulator consistency and command conversion; no live-game comparison"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {output / 'summary.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
