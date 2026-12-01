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
    act1_boss: float = 0.0     # AlphaDefect milestone: Act 1 boss cleared
    act2_boss: float = 0.0     # AlphaDefect milestone: Act 2 boss cleared
    act3_boss: float = 0.0     # AlphaDefect milestone: Act 3 boss (or A20 first Act 3 boss) cleared
    act3_boss2: float = 0.0    # AlphaDefect milestone: A20 second Act 3 boss cleared

    @classmethod
    def alphadefect(cls, act1_boss: float = 0.5, heart: float = 2.0) -> "RewardConfig":
        """AlphaDefect Ironclad milestone rewards (no HP shaping, no potion discard penalty)."""
        return cls(
            win=2.0,
            heart=heart,
            floor=0.02,
            act1_boss=act1_boss,
            act2_boss=0.5,
            act3_boss=1.5,
            act3_boss2=2.0,
        )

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
        need_fight = bool(self.progress_score or self.combat or self.elite or self.boss
                          or self.act1_boss or self.act2_boss or self.act3_boss or self.act3_boss2)
        if need_fight:
            battle = b[:, G_IN_BATTLE] > 0
            boss = b[:, G_ROOM] == ROOM_BOSS
            act = b[:, G_ACT]
            # At A20 the first Act 3 boss hands off directly to the second boss.
            boss_handoff = (boss & (act == 3) & (b[:, G_ASCENSION] == 20) & (a[:, G_ACT] == 3)
                            & (a[:, G_IN_BATTLE] > 0) & (a[:, G_ROOM] == ROOM_BOSS) & (floors > 0))
            won_fight = battle & ((a[:, G_IN_BATTLE] == 0) | boss_handoff) & ~lost & (a[:, G_HP] > 0)
            if actions is not None:
                use_potion = (actions >= native.ACT_POTION) & (actions < native.ACT_DISCARD)
                slot = np.clip((actions - native.ACT_POTION) // 5, 0, 4)
                escaped = use_potion & (before[:, G_POTIONS][np.arange(len(before)), slot] == SMOKE_BOMB)
            elif self.progress_score:
                raise ValueError("progress_score requires the actions used for this transition")
            else:
                escaped = np.zeros(len(before), dtype=bool)
            clean_win = won_fight & ~escaped
            elite = b[:, G_ROOM] == ROOM_ELITE
            if self.progress_score:
                in_main_acts = (act >= 1) & (act <= 3)
                points = 5 * floors + (clean_win & in_main_acts) * act * (10 * elite + 50 * boss)
                r += self.progress_score * points
            if self.combat or self.elite or self.boss:
                r += clean_win * np.where(elite, self.elite, np.where(boss, self.boss, self.combat))
            if self.act1_boss:
                r += self.act1_boss * (clean_win & boss & (act == 1))
            if self.act2_boss:
                r += self.act2_boss * (clean_win & boss & (act == 2))
            if self.act3_boss or self.act3_boss2:
                act3_boss_win = clean_win & boss & (act == 3)
                a20 = b[:, G_ASCENSION] == 20
                if self.act3_boss:
                    # Pays on A0-19 single Act 3 boss win, or A20 first Act 3 boss handoff.
                    r += self.act3_boss * (act3_boss_win & (~a20 | boss_handoff))
                if self.act3_boss2:
                    # Pays on A20 second Act 3 boss win.
                    r += self.act3_boss2 * (act3_boss_win & a20 & ~boss_handoff)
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
