"""Batched env with a gymnasium-style step API, rewards, truncation and episode bookkeeping."""
from typing import List, Optional

import numpy as np

from . import native
from .rewards import (G_ACT, G_FLOOR, G_HP, G_MAX_HP, G_ROOM, REWARD_OBS_COLS, ROOM_BOSS, ROOM_ELITE,
                      RewardConfig, combat_hp_lost)
from .seeds import run_seed


NG = 16   # global observation columns the rewards read (sts_rl.rewards)
SLIME_BOSS = native.MONSTER_NAMES.index("SLIME_BOSS") + 1
SPLIT_SLIMES = [i + 1 for i, name in enumerate(native.MONSTER_NAMES)
                if name.startswith(("ACID_SLIME_", "SPIKE_SLIME_"))]


def boss_damage_fraction(initial, final):
    # Monster slots are stable for the encounter. Ignore new summons and replacement monsters.
    maximum = initial[..., 2]
    original = (initial[..., 0] != 0) & (initial[..., 0] == final[..., 0])
    hp = np.where(final[..., 4] == 0, np.maximum(final[..., 1], 0), 0)
    remaining = np.where(original, np.minimum(hp, maximum), 0).sum(axis=1)
    # Slime Boss's descendants are part of the encounter, unlike summoned minions.
    slime_boss = (initial[..., 0] == SLIME_BOSS).any(axis=1)
    remaining += slime_boss * np.where(np.isin(final[..., 0], SPLIT_SLIMES), hp, 0).sum(axis=1)
    total = maximum.sum(axis=1)
    return np.clip(total - remaining, 0, total) / np.maximum(total, 1)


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
    - synergy_start_share: training option, not the real game. A further share of runs starts with a curated
      archetype synergy pair (60%) or single core seed (40%) (``start_curriculum`` in the run).
    - characters: "ironclad" (default), one name for every slot, or a list of n names (any mix). A slot
      keeps its character across its resets; ``self.characters`` / the observation's class block say which.
    - practice_slots: use the last slots for single fights from full-run starts once the pool is populated.
      Requires a single character and recording. Practice reports are tagged with ``"practice": True``.
    - practice_boss_fraction / practice_act_weights: opt into stratified practice sampling.
    - practice_mix_fraction / practice_synergy_share / practice_bank_share: fixed share of synthetic mixed/synergy/bank decks.
    - practice_deck_bank: optional external path (.json/.jsonl/.run dir) or pre-parsed list of winning deck templates.
    - practice_boss_damage_coef: partial credit for damage on a lost Boss practice fight.
    - practice_hp_loss_coef: override the per-HP charge on practice fights (0 disables it).
    """

    def __init__(self, n: int = 64, ascension: int = 0, threads: Optional[int] = None, max_steps: int = 0,
                 reward: Optional[RewardConfig] = None, final_act: bool = True, record: bool = True,
                 stats=None, archive=None, copy: bool = True, characters="ironclad", start_share: float = 0.0,
                 start_max: int = 0, thin_share: float = 0.0, synergy_start_share: float = 0.0, practice_slots: int = 0,
                 practice_pool_capacity: int = 128, practice_boss_fraction: Optional[float] = None,
                 practice_act_weights=(1.0, 1.0, 1.0, 1.0), practice_mix_fraction: float = 0.0,
                 practice_synergy_share: float = 0.0, practice_bank_share: float = 0.0,
                 practice_deck_bank=None, practice_boss_chain: bool = False,
                 practice_boss_damage_coef: float = 0.0,
                 practice_hp_loss_coef: Optional[float] = None, practice_boss_win_bonus: float = 0.0,
                 practice_net_hp_coef: float = 0.0, loop_cut: bool = False, stall_turns: int = 0):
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
        if (not 0 <= start_share <= 1 or not 0 <= thin_share <= 1 or not 0 <= synergy_start_share <= 1
                or start_share + thin_share + synergy_start_share > 1.0 + 1e-9):
            raise ValueError("start_share, thin_share, synergy_start_share must be in [0, 1] with sum <= 1")
        if synergy_start_share > 0.0:
            try:
                self.native = native.VecEnv(n, ascension, self.threads, max_steps, final_act, record, list(chars),
                                            start_share, start_max, thin_share, loop_cut, stall_turns,
                                            synergy_start_share)
            except TypeError as exc:
                raise RuntimeError("synergy_start_share > 0 requires rebuilding the updated slaythespire_env") from exc
        else:
            self.native = native.VecEnv(n, ascension, self.threads, max_steps, final_act, record, list(chars),
                                        start_share, start_max, thin_share, loop_cut, stall_turns)
        self.practice_slots = practice_slots
        self.practice_mix_fraction = practice_mix_fraction
        self.practice_synergy_share = practice_synergy_share
        self.practice_bank_share = practice_bank_share
        self.practice_boss_chain = bool(practice_boss_chain)
        self.practice_boss_damage_coef = practice_boss_damage_coef
        self.practice_hp_loss_coef = practice_hp_loss_coef
        self.practice_boss_win_bonus = practice_boss_win_bonus
        self.practice_net_hp_coef = practice_net_hp_coef
        self._practice_monsters = None
        self._practice_start_hp = np.zeros(n, dtype=np.float32)
        self._practice_start_max = np.ones(n, dtype=np.float32)
        if (not 0 <= practice_mix_fraction <= 1 or not 0 <= practice_synergy_share <= 1
                or not 0 <= practice_bank_share <= 1 or practice_synergy_share + practice_bank_share > 1.0 + 1e-9):
            raise ValueError("practice_mix_fraction, synergy_share, bank_share must be in [0, 1] with synergy + bank <= 1")
        if not 0 <= practice_boss_damage_coef <= 1:
            raise ValueError("practice_boss_damage_coef must be in [0, 1]")
        if practice_hp_loss_coef is not None and (not np.isfinite(practice_hp_loss_coef) or practice_hp_loss_coef < 0):
            raise ValueError("practice_hp_loss_coef must be finite and nonnegative")
        if not np.isfinite(practice_boss_win_bonus) or practice_boss_win_bonus < 0:
            raise ValueError("practice_boss_win_bonus must be finite and nonnegative")
        if not np.isfinite(practice_net_hp_coef) or practice_net_hp_coef < 0:
            raise ValueError("practice_net_hp_coef must be finite and nonnegative")
        if practice_slots:
            if not hasattr(self.native, "configure_practice"):
                raise RuntimeError("Combat practice requires rebuilding the updated slaythespire_env")
            if not 0 < practice_slots < n:
                raise ValueError("practice_slots must leave at least one full-run slot")
            self.native.configure_practice(n - practice_slots, practice_pool_capacity)
            if practice_boss_fraction is not None:
                if not hasattr(self.native, "configure_practice_sampling"):
                    raise RuntimeError("Stratified combat practice requires rebuilding slaythespire_env")
                self.native.configure_practice_sampling(practice_boss_fraction, practice_act_weights)
            if practice_deck_bank is not None:
                if not hasattr(self.native, "set_practice_deck_bank"):
                    raise RuntimeError("Practice deck bank requires rebuilding slaythespire_env")
                if isinstance(practice_deck_bank, (str, os.PathLike)):
                    from .deck_bank import load_deck_bank
                    char_name = native.CHARACTERS[self.native.character[0]].lower()
                    templates = load_deck_bank(practice_deck_bank, character=char_name)
                else:
                    templates = practice_deck_bank
                if not templates:
                    raise ValueError(f"Practice deck bank contained 0 valid decks for {native.CHARACTERS[self.native.character[0]]}")
                self.native.set_practice_deck_bank(templates)
            if practice_mix_fraction > 0 or practice_synergy_share > 0 or practice_bank_share > 0:
                if not hasattr(self.native, "configure_practice_mix"):
                    raise RuntimeError("Mixed synthetic combat practice requires rebuilding slaythespire_env")
                self.native.configure_practice_mix(practice_mix_fraction, practice_synergy_share, practice_bank_share)
            if practice_boss_chain:
                if not hasattr(self.native, "configure_practice_chain"):
                    raise RuntimeError("Practice Act-3 double-boss chain requires rebuilding slaythespire_env")
                self.native.configure_practice_chain(True)
            if practice_boss_damage_coef:
                _, rows, width = native.OBS_LAYOUT["monsters"]
                self._practice_monsters = np.zeros((n, rows, width), dtype=np.float32)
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
        self._practice_start_hp[:] = self.native.obs[:, G_HP]
        self._practice_start_max[:] = np.maximum(self.native.obs[:, G_MAX_HP], 1)
        if self._practice_monsters is not None:
            self._practice_monsters.fill(0)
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
        if self.practice_slots:
            chain_handoff = (
                practice & ~term & (after[:, G_FLOOR] > before[:, G_FLOOR])
                & (
                    ((before[:, G_ACT] == 3) & (before[:, G_ROOM] == ROOM_BOSS))
                    | ((before[:, G_ACT] == 4) & (before[:, G_ROOM] == ROOM_ELITE))
                )
            )
        else:
            chain_handoff = None
        if practice is not None and practice.any():
            b, a = before[practice], after[practice]
            hp_loss = combat_hp_lost(b, a[:, G_HP])
            coef = self.practice_hp_loss_coef
            if coef is None:
                if self.practice_net_hp_coef > 0:
                    damage = np.zeros_like(hp_loss)
                else:
                    coef = self.reward_config.combat_hp_loss
                    damage = coef * hp_loss if coef else hp_loss / np.maximum(b[:, G_MAX_HP], 1)
            else:
                damage = coef * hp_loss
            reward[practice] = won[practice].astype(np.float32) - (term & ~won)[practice] - damage
            if chain_handoff.any():
                reward[chain_handoff] += 1.0
            finished_p = practice & term
            if self.practice_net_hp_coef > 0 and finished_p.any():
                hp_end = np.where(won[finished_p], np.maximum(after[finished_p, G_HP], 0), 0.0)
                reward[finished_p] += (self.practice_net_hp_coef
                                       * (hp_end - self._practice_start_hp[finished_p])
                                       / self._practice_start_max[finished_p])
            if self.practice_boss_win_bonus > 0:
                won_boss = finished_p & won & (before[:, G_ROOM] == ROOM_BOSS)
                if won_boss.any():
                    reward[won_boss] += self.practice_boss_win_bonus
        if self.practice_slots and ended.any():
            starts = ended & self.practice_mask()
            if starts.any():
                self._practice_start_hp[starts] = v.obs[starts, G_HP]
                self._practice_start_max[starts] = np.maximum(v.obs[starts, G_MAX_HP], 1)
        if self._practice_monsters is not None:
            offset, rows, width = native.OBS_LAYOUT["monsters"]
            cols = slice(offset, offset + rows * width)
            lost_boss = practice & term & ~won & (before[:, G_ROOM] == ROOM_BOSS)
            if lost_boss.any():
                final = v.final_obs[lost_boss, cols].reshape(-1, rows, width)
                reward[lost_boss] += self.practice_boss_damage_coef * boss_damage_fraction(
                    self._practice_monsters[lost_boss], final)
            starts = ended & self.practice_mask()
            if self.practice_boss_chain and chain_handoff is not None:
                starts = starts | chain_handoff
            if starts.any():
                self._practice_monsters[starts] = v.obs[starts, cols].reshape(-1, rows, width)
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
