"""Random-policy rollout with stats, an archive of the best runs and an HTML report: the shape of a training loop.

    python examples/random_policy.py --steps 2000000 --n 256 --out runs/rl/random
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RewardConfig, RunArchive, RunStats, StsVecEnv  # noqa: E402
from sts_rl.archive import list_runs  # noqa: E402
from sts_rl.vec import random_actions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000, help="agent steps (all envs)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--ascension", type=int, default=0, choices=(0, 20))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=20000, help="truncate a run after this many env steps")
    ap.add_argument("--out", default="runs/rl/random")
    a = ap.parse_args()

    stats = RunStats()
    archive = RunArchive(a.out, keep_top=20, meta=vars(a))
    env = StsVecEnv(n=a.n, ascension=a.ascension, threads=a.threads, max_steps=a.max_steps,
                    reward=RewardConfig(win=1.0, floor=0.01), stats=stats, archive=archive, copy=False)
    rng = np.random.default_rng(a.seed)
    obs, info = env.reset(seed=a.seed)
    t0, last = time.perf_counter(), 0.0
    while env.total_steps < a.steps:
        obs, rew, term, trunc, info = env.step(random_actions(info["mask"], rng))
        now = time.perf_counter()
        if now - last > 10:
            last = now
            print(f"{env.total_steps:>11,d} steps  {env.total_steps / (now - t0):>10,.0f} steps/s  "
                  f"{stats.runs} runs  win {stats.win_rate:.2%}  floor {stats.mean('floor'):.1f}")
    archive.close()
    dt = time.perf_counter() - t0
    print(f"{env.total_steps:,d} agent steps in {dt:.1f}s = {env.total_steps / dt:,.0f} steps/s (random policy, Python loop)")
    print(stats.summary())
    from sts_rl.report import html_report
    out = Path(a.out) / "report.html"
    out.write_text(html_report(stats, title=f"random policy A{a.ascension}", runs=list_runs(a.out)), encoding="utf-8")
    print(f"report: {out}")
    best = archive.best("floor")
    if best:
        print(f"best run: floor {best[0][0]}  replay: python -m sts_rl.replay {best[0][1]} --log")


if __name__ == "__main__":
    main()
