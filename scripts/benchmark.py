"""Check the Python environment and measure masked batched sampling throughput."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("STS_ENV_BUILD", str(ROOT / "build/core/Release")))
import sts_env


def check_python():
    env = sts_env.Env()
    env.reset(12345, 0, False, "ironclad")
    clone = env.clone()
    rng = np.random.default_rng(42)
    steps = 0
    while not env.done and steps < 2000:
        np.testing.assert_array_equal(env.observe(), clone.observe())
        np.testing.assert_array_equal(env.mask(), clone.mask())
        assert np.isfinite(env.observe()).all()
        legal = np.flatnonzero(env.mask())
        assert legal.size, "Live environment has no legal actions"
        action = int(rng.choice(legal))
        assert env.step(action) and clone.step(action)
        steps += 1
    assert env.done, "Episode did not finish within 2000 decisions"
    episode = env.episode()
    np.testing.assert_array_equal(env.observe(), clone.observe())
    return {"clone_steps": steps, "floor": env.floor, "won": env.won,
            "episode_fields": sorted(episode)}


def benchmark(n, threads, seconds, seed):
    env = sts_env.VecEnv(n, 0, threads=threads, max_steps=2000,
                         final_act=False, record=False, characters="ironclad")
    env.reset(list(range(seed, seed + n)))
    rng = np.random.default_rng(seed)
    steps = episodes = truncated = 0
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        mask = np.asarray(env.mask)
        assert mask.any(axis=1).all()
        # Uniform over legal actions, including Python/NumPy action selection in timing.
        ranks = rng.integers(0, mask.sum(axis=1))
        actions = (mask.cumsum(axis=1) > ranks[:, None]).argmax(axis=1).astype(np.int32)
        invalid = env.step(actions)
        assert invalid == 0, f"{invalid} invalid actions"
        steps += n
        episodes += int(np.asarray(env.terminated).sum())
        truncated += int(np.asarray(env.truncated).sum())
    elapsed = time.perf_counter() - started
    return {"envs": n, "threads": threads, "seconds": elapsed, "steps": steps,
            "steps_per_second": steps / elapsed, "terminated": episodes,
            "truncated": truncated, "invalid_actions": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "python_benchmark.json")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    result = {"python": sys.version, "platform": platform.platform(),
              "logical_cpus": os.cpu_count(), "obs_size": sts_env.OBS_SIZE,
              "actions": sts_env.N_ACTIONS, "policy": "uniform legal random",
              "ascension": 0, "character": "ironclad", "final_act": False,
              "neural_inference": False, "checks": check_python(), "benchmarks": []}
    for n, threads in ((1, 1), (64, 1), (256, 4), (256, 8)):
        row = benchmark(n, threads, args.seconds, 10000)
        result["benchmarks"].append(row)
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
