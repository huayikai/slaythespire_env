"""Reward examples: built-in terms, a RewardConfig subclass, and rewards computed from the full observation.

    python examples/custom_rewards.py                 # run every example with a random policy
    python examples/custom_rewards.py --only poison   # one example (names: see EXAMPLES at the bottom)

Copy what you need into your trainer. Weights are starting points, not tuned values: keep shaping terms small next
to floor / win, or the agent learns the shaping instead of winning.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RewardConfig, StsVecEnv, native  # noqa: E402
from sts_rl.rewards import G_FLOOR, G_GOLD, G_HP, G_MAX_HP  # noqa: E402
from sts_rl.vec import random_actions  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# 1. Built-in terms. RewardConfig defaults: win=1.0, heart=1.0, floor=0.01, every other term 0.

FLOORS = RewardConfig(win=0.0, heart=0.0, floor=0.01)                 # 0.01 per floor climbed
ACTS = RewardConfig(win=0.0, heart=0.0, floor=0.0, act=0.25)          # 0.25 each time the act number goes up
KEYS = RewardConfig(win=0.0, heart=0.0, floor=0.0, key=0.2)           # 0.2 per key (ruby, emerald, sapphire)
COMBO = RewardConfig(win=1.0, heart=1.0, floor=0.01, act=0.25, key=0.2)
# Other terms: combat, elite, boss (per fight won), hp, max_hp, gold, loss, step, act4.


# ---------------------------------------------------------------------------------------------------------------
# 2. A RewardConfig subclass: uses only the global block (first 32 floats: hp, max hp, gold, floor, act, keys, room,
#    ...). StsVecEnv calls compute(before, after, won, lost) every step; `after` is already the final observation of
#    a run that ended.

class HealthyClimb(RewardConfig):
    """The built-in terms, plus a floor bonus scaled by the hp fraction left and a small gold term."""

    def compute(self, before, after, won, lost):
        r = super().compute(before, after, won, lost)
        hp_frac = after[:, G_HP] / np.maximum(after[:, G_MAX_HP], 1)
        new_floor = after[:, G_FLOOR] > before[:, G_FLOOR]
        r += 0.05 * new_floor * hp_frac
        r += 0.001 * np.maximum(after[:, G_GOLD] - before[:, G_GOLD], 0)
        return r.astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# 3. Rewards from the full observation (deck, monsters, powers, orbs, ...). A wrapper keeps the previous observation
#    and adds fn(prev, after) to the env's reward. Blocks and columns: docs/env.md (Observation), native.OBS_LAYOUT.

class ObsReward:
    """Adds sum of fn(prev_obs, after_obs) -> float [n] to the env's reward.

    after_obs is info["final_obs"] for slots whose run ended this step (their obs is already the next run's first
    observation), so a term never compares two different runs.

    Only the reward returned here has these terms. ep["return"] in info["episodes"], RunStats, RunArchive and the HTML
    report are computed inside StsVecEnv from its RewardConfig, so they leave them out; log your own return if you
    need it.
    """

    def __init__(self, env: StsVecEnv, *fns):
        self.env, self.fns = env, fns

    def reset(self, seed: int = 0):
        obs, info = self.env.reset(seed=seed)
        self.prev = obs.copy()
        return obs, info

    def step(self, actions):
        obs, rew, term, trunc, info = self.env.step(actions)
        after = np.where((term | trunc)[:, None], info["final_obs"], obs)
        for fn in self.fns:
            rew = rew + fn(self.prev, after).astype(np.float32)
        self.prev = obs.copy()
        return obs, rew, term, trunc, info


def block(obs, name):
    """[n, rows, width] view of one observation block."""
    off, rows, width = native.OBS_LAYOUT[name]
    return obs[:, off:off + rows * width].reshape(len(obs), rows, width)


# 3a. Damage dealt: monster hp lost this step (monsters block: column 0 id + 1, column 1 hp).

def damage_dealt(weight=0.01):
    def fn(prev, after):
        hp = lambda o: block(o, "monsters")[:, :, 1].sum(axis=1)
        same_fight = block(prev, "monsters")[:, :, 0] == block(after, "monsters")[:, :, 0]
        return weight * np.maximum(hp(prev) - hp(after), 0) * same_fight.all(axis=1)
    return fn


# 3b. Deck synergy: pays `weight` per matching card added to the deck and takes it back when one is removed
#     (deck block: column 0 card id + 1, column 1 upgraded). Paid on change, so holding a card pays nothing more.

POISON = ["Deadly Poison", "Poisoned Stab", "Bouncing Flask", "Noxious Fumes", "Catalyst",
          "Corpse Explosion", "Crippling Cloud", "Envenom", "Bane"]
STRENGTH = ["Inflame", "Spot Weakness", "Limit Break", "Demon Form", "Flex", "Heavy Blade",
            "Sword Boomerang", "Twin Strike", "Whirlwind", "Pummel", "Reaper"]


def card_ids(names):
    """Observation ids (enum value + 1) for game card names as in native.CARD_NAMES."""
    all_names = list(native.CARD_NAMES)
    return np.array([all_names.index(c) + 1 for c in names])


def deck_synergy(names, weight=0.05):
    ids = card_ids(names)

    def fn(prev, after):
        count = lambda o: np.isin(block(o, "deck")[:, :, 0], ids).sum(axis=1)
        return weight * (count(after) - count(prev))
    return fn


# ---------------------------------------------------------------------------------------------------------------

EXAMPLES = {
    "floors": lambda n: StsVecEnv(n=n, reward=FLOORS),
    "acts": lambda n: StsVecEnv(n=n, reward=ACTS),
    "keys": lambda n: StsVecEnv(n=n, reward=KEYS),
    "combo": lambda n: StsVecEnv(n=n, reward=COMBO),
    "healthy_climb": lambda n: StsVecEnv(n=n, reward=HealthyClimb()),
    "damage": lambda n: ObsReward(StsVecEnv(n=n, reward=FLOORS), damage_dealt(0.01)),
    "poison": lambda n: ObsReward(StsVecEnv(n=n, characters="silent"), deck_synergy(POISON, 0.05)),
    "strength": lambda n: ObsReward(StsVecEnv(n=n, characters="ironclad"), deck_synergy(STRENGTH, 0.05)),
    "poison_and_damage": lambda n: ObsReward(StsVecEnv(n=n, characters="silent"),
                                             deck_synergy(POISON, 0.05), damage_dealt(0.005)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(EXAMPLES))
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2000, help="env steps per example (each steps all n slots)")
    a = ap.parse_args()
    for name in [a.only] if a.only else EXAMPLES:
        env = EXAMPLES[name](a.n)
        rng = np.random.default_rng(0)
        obs, info = env.reset(seed=0)
        total = 0.0
        for _ in range(a.steps):
            obs, rew, term, trunc, info = env.step(random_actions(info["mask"], rng))
            total += float(rew.sum())
        print(f"{name:<18} mean reward per env step {total / (a.steps * a.n):+.5f} (random policy)")


if __name__ == "__main__":
    main()
