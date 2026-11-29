"""Rewards from observation deltas. The trainer owns the weights; these are only starting points.

Reward for a step = sum of the enabled terms between the observation before and after it (after = final_obs when the
run ended). All inputs are player-visible numbers from the observation's global block.

Act 4: beating the act 3 boss pays ``win`` whether the run ends there (no keys) or goes on to act 4 (all three keys),
so taking the keys never costs the act 3 reward. Entering act 4 also pays ``act4``; beating the Heart pays ``heart``
(in place of a second ``win``). ``key`` is paid per key picked up (ruby, emerald, sapphire).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import native

G_HP, G_MAX_HP, G_GOLD, G_FLOOR, G_ACT = 0, 1, 2, 3, 4
G_ASCENSION, G_IN_BATTLE, G_ROOM = 5, 7, 8   # G_ROOM = Room + 1 (sim/include/constants/Rooms.h: ELITE 3, BOSS 6)
ROOM_ELITE, ROOM_BOSS = 3 + 1, 6 + 1
G_POTIONS = slice(17, 22)
REWARD_OBS_COLS = G_POTIONS.stop
SMOKE_BOMB = native.POTION_NAMES.index("Smoke Bomb") + 1
G_KEYS = slice(12, 15)   # red, green, blue key flags


def combat_hp_lost(before: np.ndarray, after_hp: np.ndarray) -> np.ndarray:
    """Positive net HP lost during a combat step, capped at the HP available."""
    return (before[:, G_IN_BATTLE] > 0) * np.maximum(before[:, G_HP] - np.maximum(after_hp, 0), 0)


@dataclass
class RewardConfig:
    win: float = 1.0           # the act 3 boss is beaten (the run is won, or it goes on to act 4)
    act4: float = 0.0          # act 4 is entered (all three keys), on top of win
    heart: float = 1.0         # the Heart is beaten (the act 4 win)
    key: float = 0.0           # per key picked up
    loss: float = 0.0          # the player died
    floor: float = 0.01        # per floor climbed (55 floors to the Heart)
    act: float = 0.0           # per act finished (counted when the act number goes up)
    combat: float = 0.0        # per fight won (any room but elite / boss; event fights included)
    elite: float = 0.0         # per elite fight won
    boss: float = 0.0          # per boss fight won (the act reward comes later, when the act number goes up)
    hp: float = 0.0            # per point of hp change, as a fraction of max hp (negative when hurt)
    max_hp: float = 0.0        # per point of max hp change
    gold: float = 0.0          # per point of gold change
    gold_earned: float = 0.0   # per point of gold gained: holding it pays nothing, spending or losing it costs nothing
    step: float = 0.0          # per env step (negative = time pressure)
    progress_score: float = 0.0  # scale of immediate floor, elite and Act 1-3 boss points
    combat_hp_loss: float = 0.0  # penalty weight per point of net HP lost during combat

    def to_dict(self) -> dict:
        return asdict(self)

    def compute(self, before: np.ndarray, after: np.ndarray, won: np.ndarray, lost: np.ndarray,
                actions: np.ndarray | None = None) -> np.ndarray:
        """before / after: [n, OBS_SIZE] observations; won / lost: [n] bools. Returns float32 [n]."""
        b, a = before[:, :16].astype(np.float64), after[:, :16].astype(np.float64)
        r = np.zeros(len(before))
        floors = np.maximum(a[:, G_FLOOR] - b[:, G_FLOOR], 0)
        if self.floor:
            r += self.floor * floors
        if self.progress_score:
            if actions is None:
                raise ValueError("progress_score requires the actions used for this transition")
            battle = b[:, G_IN_BATTLE] > 0
            boss = b[:, G_ROOM] == ROOM_BOSS
            act = b[:, G_ACT]
            # At A20 the first Act 3 boss hands off directly to the second boss.
            boss_handoff = (boss & (act == 3) & (b[:, G_ASCENSION] == 20) & (a[:, G_ACT] == 3)
                            & (a[:, G_IN_BATTLE] > 0) & (a[:, G_ROOM] == ROOM_BOSS) & (floors > 0))
            won_fight = battle & ((a[:, G_IN_BATTLE] == 0) | boss_handoff) & ~lost & (a[:, G_HP] > 0)
            use_potion = (actions >= native.ACT_POTION) & (actions < native.ACT_DISCARD)
            slot = np.clip((actions - native.ACT_POTION) // 5, 0, 4)
            escaped = use_potion & (before[:, G_POTIONS][np.arange(len(before)), slot] == SMOKE_BOMB)
            in_main_acts = (act >= 1) & (act <= 3)
            elite = b[:, G_ROOM] == ROOM_ELITE
            points = 5 * floors + (won_fight & ~escaped & in_main_acts) * act * (10 * elite + 50 * boss)
            r += self.progress_score * points
        if self.combat or self.elite or self.boss:
            won_fight = (b[:, G_IN_BATTLE] > 0) & (a[:, G_IN_BATTLE] == 0) & ~lost & (a[:, G_HP] > 0)
            room = b[:, G_ROOM]
            r += won_fight * np.where(room == ROOM_ELITE, self.elite, np.where(room == ROOM_BOSS, self.boss,
                                                                               self.combat))
        if self.act:
            r += self.act * np.maximum(a[:, G_ACT] - b[:, G_ACT], 0)
        if self.combat_hp_loss:
            r -= self.combat_hp_loss * combat_hp_lost(b, a[:, G_HP])
        if self.hp:
            r += self.hp * (a[:, G_HP] - b[:, G_HP]) / np.maximum(b[:, G_MAX_HP], 1)
        if self.max_hp:
            r += self.max_hp * (a[:, G_MAX_HP] - b[:, G_MAX_HP])
        if self.gold:
            r += self.gold * (a[:, G_GOLD] - b[:, G_GOLD])
        if self.gold_earned:
            r += self.gold_earned * np.maximum(a[:, G_GOLD] - b[:, G_GOLD], 0)
        if self.key:
            r += self.key * np.maximum(a[:, G_KEYS] - b[:, G_KEYS], 0).sum(axis=1)
        to_act4 = (b[:, G_ACT] == 3) & (a[:, G_ACT] == 4)
        heart = won & (a[:, G_ACT] == 4)
        r += self.step
        r += self.win * ((won & ~heart) | to_act4) + self.act4 * to_act4 + self.heart * heart + self.loss * lost
        return r.astype(np.float32)
