"""Scalar / batch / thread / slot-reuse agreement and Python-side throughput of the sts_env module.

    python -m sts_rl.check_env [--n 64] [--steps 3000] [--asc 0]

Needs build/core/Release/sts_env*.pyd (python scripts/build.py), or the directory in the
environment variable STS_ENV_BUILD. A mixed batch (all four characters) must equal each slot run alone. The policy is a seeded uniform
choice among the masked actions, so every run of this check makes the same decisions.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("STS_ENV_BUILD", str(Path(__file__).resolve().parents[2] / "build" / "core" / "Release")))
import sts_env  # noqa: E402
from .vec import StsVecEnv  # noqa: E402

BASE_SEED = 0x5157534D32   # fixed seed list: BASE_SEED + i


def pick(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One uniformly random valid action per row."""
    r = rng.random(mask.shape) * mask
    return r.argmax(axis=1).astype(np.int32)


def run_vec(n: int, steps: int, asc: int, threads: int, characters=None):
    v = sts_env.VecEnv(n, asc, threads, characters=characters)
    v.reset([BASE_SEED + i for i in range(n)])
    rng = np.random.default_rng(1)
    obs, acts, dones = [v.obs.copy()], [], []
    finals, eps = [], []
    for _ in range(steps):
        a = pick(v.mask, rng)
        if v.step(a):
            raise SystemExit("FAIL: VecEnv refused a masked action")
        acts.append(a)
        obs.append(v.obs.copy())
        dones.append((v.terminated | v.truncated).astype(bool))
        finals.append({i: (v.final_obs[i].copy(), bool(v.won[i]), int(v.seed[i])) for i in np.flatnonzero(dones[-1])})
        eps.extend(v.pop_episodes())
    return obs, acts, dones, finals, eps


def check_critic_relic_order():
    env = sts_env.VecEnv(1, 0, 1)
    env.enable_critic_training()
    env.reset([3109438970169009266])
    *prefix, relics = sts_env.CRITIC_INPUT_LAYOUT
    start, width = sum(prefix), relics // 5
    common = env.critic_inputs()[0, start:start + width]
    first = sts_env.RELIC_NAMES.index('Akabeko') + 1
    assert common[0] == first
    assert env.step(np.array([sts_env.ACT_CHOOSE + 1], dtype=np.int32)) == 0
    offset, rows, stride = sts_env.OBS_LAYOUT['relics']
    assert first in env.obs[0, offset:offset + rows * stride:stride]
    after = env.critic_inputs()[0, start:start + width]
    np.testing.assert_array_equal(after[:-1], common[1:])
    assert after[-1] == 0
    print('critic relic order: Neow consumes the first common relic')


def check_practice():
    settings = dict(n=4, max_steps=64, copy=True)
    mixed = StsVecEnv(**settings, threads=1, practice_slots=2, practice_pool_capacity=8)
    parallel = StsVecEnv(**settings, threads=4, practice_slots=2, practice_pool_capacity=8)
    full = StsVecEnv(**settings, threads=1)
    obs, info = mixed.reset(seed=42)
    parallel.reset(seed=42)
    _, full_info = full.reset(seed=42)
    rng = np.random.default_rng(123)
    starts, practices, hands = {}, {}, {}
    practice_seeds = set()
    completed = 0

    def block(state, name):
        offset, rows, width = sts_env.OBS_LAYOUT[name]
        return state[offset:offset + rows * width].reshape(rows, width)

    for _ in range(800):
        before, mask = obs, mixed.practice_mask()
        seeds = mixed.native.seed.copy()
        actions = pick(info["mask"], rng)
        obs, reward, term, trunc, info = mixed.step(actions)
        other_obs, other_reward, other_term, other_trunc, other_info = parallel.step(actions)
        for x, y in ((obs, other_obs), (reward, other_reward), (term, other_term), (trunc, other_trunc)):
            np.testing.assert_array_equal(x, y)
        assert info["episodes"] == other_info["episodes"]

        full_actions = full_info["mask"].argmax(axis=1)
        full_actions[:2] = actions[:2]
        full_obs, full_reward, _, _, full_info = full.step(full_actions)
        np.testing.assert_array_equal(obs[:2], full_obs[:2])
        np.testing.assert_array_equal(reward[:2], full_reward[:2])
        assert not mixed.practice_mask()[:2].any()

        ended = term | trunc
        after = np.where(ended[:, None], info["final_obs"], obs)
        for i in range(2):
            if after[i, 7] and (not before[i, 7] or after[i, 3] != before[i, 3]):
                starts[(int(seeds[i]), after[i, 3], after[i, 8])] = after[i]
        for i in np.flatnonzero(mixed.practice_mask() & ended):
            practices[int(mixed.native.seed[i])] = obs[i]
        for ep in info["episodes"]:
            if not ep.get("practice"):
                continue
            i, seed = ep["slot"], ep["seed"]
            assert i >= 2 and mask[i] and seed not in practice_seeds and seed != ep["source_seed"]
            practice_seeds.add(seed)
            entry = practices.pop(seed)
            key = (ep["source_seed"], entry[3], entry[8])
            source = starts[key]
            resource_cols = [0, 1, 2, 3, 4, 8, *range(12, 22)]
            np.testing.assert_array_equal(entry[resource_cols], source[resource_cols])
            np.testing.assert_array_equal(block(entry, "deck"), block(source, "deck"))
            np.testing.assert_array_equal(block(entry, "relics")[:, 0], block(source, "relics")[:, 0])
            np.testing.assert_array_equal(block(entry, "monsters")[:, 0], block(source, "monsters")[:, 0])
            hands.setdefault(key, set()).add(tuple(block(entry, "hand")[:, 0]))
            assert term[i] != trunc[i]
            assert after[i, 3] == entry[3]   # no progression to the next fight or floor
            if term[i]:
                completed += 1
                hp_loss = max(before[i, 0] - max(after[i, 0], 0), 0) / before[i, 1]
                np.testing.assert_allclose(reward[i], (1 if ep["won"] else -1) - hp_loss, rtol=1e-6)

    assert 0 < mixed.native.practice_pool_size <= 12 * 8
    assert completed and any(len(orders) > 1 for orders in hands.values())
    mixed.reset(seed=42)
    assert mixed.native.practice_pool_size == 0 and not mixed.practice_mask().any()
    print(f"combat practice: {completed} terminal fights, fresh seeds and hands, producer and thread parity")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--asc", type=int, default=0)
    args = ap.parse_args()
    n, steps, asc = args.n, args.steps, args.asc
    fails = 0
    check_critic_relic_order()

    # thread parity: 1 thread vs 8
    o1, a1, d1, f1, e1 = run_vec(n, steps, asc, 1)
    o8, _, _, _, e8 = run_vec(n, steps, asc, 8)
    if any(not np.array_equal(x, y) for x, y in zip(o1, o8)):
        print("FAIL: VecEnv 1 thread != 8 threads"); fails += 1
    games = int(sum(d.sum() for d in d1))
    if len(e1) != games or [e["actions"] for e in e1] != [e["actions"] for e in e8]:
        print("FAIL: finished runs (pop_episodes) differ from the done flags or between thread counts"); fails += 1
    print(f"thread parity: {n} envs x {steps} steps, {games} games finished (auto-reset)")

    # scalar vs batch, with slot reuse: slot i replayed on one scalar Env, reset on done with the slot's next seed;
    # per-slot flags, final_obs, seeds and the finished run's actions must match too
    by_slot = {}
    for ep in e1:
        by_slot.setdefault(ep["slot"], []).append(ep)
    for i in range(min(n, 8)):
        e = sts_env.Env()
        seed = BASE_SEED + i
        e.reset(seed, asc)
        k = 0
        for t in range(steps):
            if not np.array_equal(e.observe(), o1[t][i]):
                print(f"FAIL: scalar != batch, slot {i} step {t}"); fails += 1
                break
            assert e.step(int(a1[t][i]))
            if bool(e.done) != bool(d1[t][i]):
                print(f"FAIL: done flag slot {i} step {t}: scalar {e.done} batch {d1[t][i]}"); fails += 1
                break
            if e.done:
                fo, won, _ = f1[t][i]
                ep = by_slot[i][k]
                k += 1
                if not np.array_equal(e.observe(), fo) or won != e.won or ep["seed"] != seed                         or ep["actions"] != e.episode()["actions"]:
                    print(f"FAIL: final_obs / won / episode slot {i} step {t}"); fails += 1
                    break
                seed += n
                e.reset(seed, asc)
    print("scalar == batch for 8 slots (obs, done, final_obs, won, episode)")

    # clone from Python: a clone and its original stay identical under the same actions; diverging leaves it alone
    e = sts_env.Env()
    e.reset(BASE_SEED, asc)
    rng = np.random.default_rng(2)
    for _ in range(40):
        e.step(int(pick(e.mask()[None, :], rng)[0]))
    c, d = e.clone(), e.clone()
    for _ in range(30):
        if d.done:
            break
        d.step(int(pick(d.mask()[None, :], rng)[0]))
    for _ in range(30):
        if e.done:
            break
        a = int(pick(e.mask()[None, :], rng)[0])
        e.step(a)
        c.step(a)
    if not np.array_equal(e.observe(), c.observe()) or not np.array_equal(e.mask(), c.mask()):
        print("FAIL: clone diverged"); fails += 1
    print("clone ok")

    # mixed characters: one batch with all four, each slot replayed alone on a scalar Env of its character
    chars = [sts_env.CHARACTERS[i % 4] for i in range(8)]
    om, am, dm, _, _ = run_vec(8, 1000, asc, 4, chars)
    for i in range(8):
        e = sts_env.Env()
        seed = BASE_SEED + i
        e.reset(seed, asc, True, chars[i])
        if e.character != chars[i]:
            print(f"FAIL: slot {i} character {e.character} != {chars[i]}"); fails += 1
        for t in range(1000):
            if not np.array_equal(e.observe(), om[t][i]):
                print(f"FAIL: mixed batch != alone, slot {i} ({chars[i]}) step {t}"); fails += 1
                break
            e.step(int(am[t][i]))
            if e.done:
                seed += 8
                e.reset(seed, asc, True, chars[i])
    print(f"mixed batch == alone for {', '.join(sorted(set(chars)))}")
    # throughput from Python, policy included
    for threads in (1, 8, 16):
        nn = 256 if threads > 1 else 64
        v = sts_env.VecEnv(nn, asc, threads, record=False)
        v.reset([BASE_SEED + i for i in range(nn)])
        rng = np.random.default_rng(3)
        t0, k = time.perf_counter(), 0
        while time.perf_counter() - t0 < 3.0:
            v.step(pick(v.mask, rng))
            k += 1
        dt = time.perf_counter() - t0
        print(f"python VecEnv n={nn} threads={threads}: {k * nn / dt:,.0f} agent steps/s (random policy in numpy)")

    print("FAILED" if fails else "OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
