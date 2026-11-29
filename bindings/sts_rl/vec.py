"""Batched env with a gymnasium-style step API, rewards, truncation and episode bookkeeping."""
from typing import List, Optional

import numpy as np

from . import native
from .rewards import G_HP, G_MAX_HP, REWARD_OBS_COLS, RewardConfig, combat_hp_lost
from .seeds import run_seed


NG = 16   # global observation columns the rewards read (sts_rl.rewards)

class StsVecEnv:
    """n runs stepped together in C++ (OpenMP); results do not depend on ``threads``.

    reset(seed) -> obs, info;  step(actions) -> obs, reward, terminated, truncated, info

    - obs: float32 [n, OBS_SIZE]; info["mask"]: uint8 [n, N_ACTIONS] (1 = valid). ``action_masks()`` returns it too.
    - A run that ends is reset at once: obs is then the new run's first observation, info["final_obs"][i] the last
      one of the ended run (use it to bootstrap the value of a truncated run).
    - terminated: game over (win or death). truncated: ``max_steps`` env steps without an end (0 = no limit; the core
      itself has none).
    - info["episodes"]: the runs that ended this step, as dicts (seed, won, floor, death, deck, card offers and picks,
      upgrades, relics, path, actions, "return", "length", ...). Pass ``stats`` / ``archive`` to collect them.
    - Seeds: slot i starts with run_seed(seed, i) and continues with +n per finished run, so every run is replayable
      from its "seed" and "actions".
    - copy=True returns copies; copy=False returns the native buffers, which the next step overwrites.
    - start_share, start_max: training option, not the real game. That share of runs starts with one random rare and two
      random uncommons of the class in the deck, plus random class cards up to start_max in all (``start_cards`` in the run; the archive does not keep such runs).
    - thin_share: training option, not the real game. A further share of runs starts with two Strikes and two Defends
      removed (``start_thin`` in the run; the archive does not keep them either).
    - characters: "ironclad" (default), one name for every slot, or a list of n names (any mix). A slot
      keeps its character across its resets; ``self.characters`` / the observation's class block say which.
    - practice_slots: use the last slots for single fights from full-run starts once the pool is populated.
      Requires a single character and recording. Practice reports are tagged with ``"practice": True``.
    """

    def __init__(self, n: int = 64, ascension: int = 0, threads: Optional[int] = None, max_steps: int = 0,
                 reward: Optional[RewardConfig] = None, final_act: bool = True, record: bool = True,
                 stats=None, archive=None, copy: bool = True, characters="ironclad", start_share: float = 0.0,
                 start_max: int = 0, thin_share: float = 0.0, practice_slots: int = 0,
                 practice_pool_capacity: int = 128):
        if not 0 <= ascension <= 20:
            raise ValueError("ascension 0 to 20")
        if not record and (stats is not None or archive is not None):
            raise ValueError("stats / archive need record=True (finished runs are reported from the episode log)")
        import os
        self.n, self.ascension = n, ascension
        self.threads = threads or min(n, os.cpu_count() or 1)
        self.max_steps = max_steps
        self.reward_config = reward or RewardConfig()
        self.stats, self.archive, self.copy = stats, archive, copy
        chars = [characters] * n if isinstance(characters, (str, int, np.integer)) else list(characters)
        if len(chars) != n:
            raise ValueError("characters: one name, or one per env")
        self.native = native.VecEnv(n, ascension, self.threads, max_steps, final_act, record, list(chars), start_share, start_max, thin_share)
        self.practice_slots = practice_slots
        if practice_slots:
            if not hasattr(self.native, "configure_practice"):
                raise RuntimeError("Combat practice requires rebuilding the updated slaythespire_env")
            if not 0 < practice_slots < n:
                raise ValueError("practice_slots must leave at least one full-run slot")
            self.native.configure_practice(n - practice_slots, practice_pool_capacity)
        self.characters = [native.CHARACTERS[c] for c in self.native.character]
        self._ret = np.zeros(n, np.float64)
        self._len = np.zeros(n, np.int64)
        self.total_steps = 0
        self.total_episodes = 0

    # ---------------------------------------------------------------- core API
    def reset(self, seed: int = 0):
        self.native.reset([run_seed(seed, i) for i in range(self.n)])
        self._ret[:] = 0
        self._len[:] = 0
        return self._out(self.native.obs), {"mask": self._out(self.native.mask)}

    def practice_mask(self) -> np.ndarray:
        return self.native.practice.astype(bool)

    def step(self, actions):
        v = self.native
        actions = np.asarray(actions, dtype=np.int32)
        bad = ~v.mask[np.arange(self.n), actions].astype(bool)
        if bad.any():   # checked before stepping, so a caught error leaves every slot and its return unchanged
            raise ValueError(f"{int(bad.sum())} actions were not valid (slots {np.flatnonzero(bad)[:8].tolist()})")
        before = v.obs[:, :REWARD_OBS_COLS].copy()
        practice = self.practice_mask() if self.practice_slots else None
        v.step(actions)
        term, trunc, won = v.terminated.astype(bool), v.truncated.astype(bool), v.won.astype(bool)
        ended = term | trunc
        after = v.obs[:, :REWARD_OBS_COLS].copy()
        if ended.any():
            after[ended] = v.final_obs[ended, :REWARD_OBS_COLS]
        reward = self.reward_config.compute(before, after, won, term & ~won, actions)
        if practice is not None and practice.any():
            b, a = before[practice], after[practice]
            hp_loss = combat_hp_lost(b, a[:, G_HP])
            damage = (self.reward_config.combat_hp_loss * hp_loss if self.reward_config.combat_hp_loss
                      else hp_loss / np.maximum(b[:, G_MAX_HP], 1))
            reward[practice] = won[practice].astype(np.float32) - (term & ~won)[practice] - damage
        self._ret += reward
        self._len += 1
        self.total_steps += self.n
        episodes: List[dict] = []
        if ended.any():
            episodes = v.pop_episodes()
            for ep in episodes:
                i = ep["slot"]
                ep["return"] = float(self._ret[i])
                ep["length"] = int(self._len[i])
                self._ret[i] = 0
                self._len[i] = 0
                if ep.get("practice"):
                    continue
                if self.stats is not None:
                    self.stats.add(ep)
                if self.archive is not None and "start_cards" not in ep and "start_thin" not in ep:   # not real games: nothing to play back
                    self.archive.add(ep)
            self.total_episodes += sum(not ep.get("practice") for ep in episodes)
        info = {"mask": self._out(v.mask), "final_obs": self._out(v.final_obs), "episodes": episodes}
        return self._out(v.obs), reward, term, trunc, info

    def action_masks(self) -> np.ndarray:
        return self._out(self.native.mask)

    def action_previews(self) -> np.ndarray:
        """Public per-action features, shape (n, N_ACTIONS, ACTION_PREVIEW_W)."""
        return self.native.action_previews()

    # ---------------------------------------------------------------- inspection
    def episode(self, i: int) -> dict:
        """Slot i's run so far (same fields as a finished run)."""
        return self.native.episode(i)

    def env(self, i: int):
        """A copy of slot i as a native Env (clone, step and inspect it freely)."""
        return self.native.env(i)

    def render(self, i: int = 0) -> str:
        from .obs import render
        return render(self.native.obs[i], self.native.mask[i])

    def _out(self, a):
        return a.copy() if self.copy else a


def random_actions(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One uniformly random valid action per row (a baseline policy)."""
    return (rng.random(mask.shape) * mask).argmax(axis=1).astype(np.int32)
