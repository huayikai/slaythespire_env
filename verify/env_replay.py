"""Convert an RL env run (sts_env / env::Env actions) into CommunicationMod commands, to watch it in the real game.

    python -m verify.env_replay run.json --out runs/env_replay/run.cm.json
    python -m verify.playback runs/env_replay/run.cm.json --delay 0.6        # watch it (profile from the file)
    python -m verify.env_replay --test 10 [--deep 10 --pool 2000] [--out-dir runs/env_replay/test]   # A0 + A20

Input: {"seed": <uint64>, "ascension": 0|20, "final_act": true, "actions": [int, ...]} (docs/env.md action indices).
Output: the file shape that verify.playback plays (seed string, commands, the sim's projection after
every command), plus "profile": "unlocked_act4" (final act available, as final_act=True), "env_actions" and
"env_map" ([env step, first command index, command count] per env step).

Method. Two sts_replay processes on the same seed: the env side applies each env action with env::Env's own code
(sim/apps/replay.cpp op "env"), the CM side is verify.lightspeed_adapter (CM command -> sim op, with its emulation of
CM-only pages). For every env action the converter searches the shortest CM command sequence that brings the CM side's
sim state to exactly the env side's state (the whole sts_replay state JSON: run, battle, every RNG stream, screen info)
and the same env-pending selection (many-card hand select picks, Match and Keep first pick). Intermediate commands of a
sequence may only change the adapter's CM page flags, never sim state, so a sequence is "CM pages + one real move".
CM pages the adapter does not track itself (the rest site's proceed) are tracked here (``CMAdapter``), and the pages
CM requires are forced the way the game needs them (leave page, result pages, grid confirm, hand select
confirm, event fight page, Pandora confirm grid, A20 second boss proceed).

Env steps with no CM state of their own are not matched one by one: a many-card hand select's picks (picking again
un-picks; CM has no un-pick) become the final pick list's "choose" commands at the env's confirm; a partial grid pick
becomes its "choose" at once (the adapter applies a grid when it is complete); the shop's card removal button is matched
together with the grid pick that follows it. A step that finds no sequence may be matched together with the next one
(at most MAX_DEFER steps, generic fallback); past that the conversion fails loudly with the step, action, both sides'
screens and the closest candidate's differences; the commands up to there are still written ("stop" says why).
The conversion proves the commands reproduce the env run on our sim through the CM adapter; whether the real game
follows is what verify.playback shows step by step (DIFF lines, first divergence in its result line).

The env side is also checked against the Python module (sts_env.Env on the same seed and actions: observation and mask
equal after every step), so the commands are a translation of the run the RL code produced, not of a look-alike.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl.seeds import seed_string  # noqa: E402

from .lightspeed_adapter import (CARD_SELECT, EXE, LightspeedAdapter, MAP, MULTI_TASKS, REST, REWARDS, SHOP,
                                 final_act_available, seed_long)
from .replay import SimStop, diff

REPO = Path(__file__).resolve().parents[1]
ENV_BUILD = os.environ.get("STS_ENV_BUILD", str(REPO / "build" / "core" / "Release"))   # sts_env pyd
PROFILE = "unlocked_act4"
SECTIONS = ("run", "combat")
ACT_POTION, ACT_DISCARD, ACT_END, ACT_CHOOSE, ACT_CONFIRM, N_ACTIONS = 50, 75, 80, 81, 145, 146
SHOP_REMOVE = 13
MAX_DEPTH_OUT, MAX_DEPTH_BATTLE = 6, 3
MAX_DEFER = 2                 # env steps that may be matched together with the following ones (generic fallback)
STOP_ERRORS = (SimStop, LookupError, ValueError, TypeError)


def core_fp(st: dict) -> str:
    return json.dumps(st, sort_keys=True)


# ------------------------------------------------------------------------------------------------- the two sides
class EnvSide:
    """sts_replay process stepped with env actions only (env::Env semantics); holds the run's true env state."""

    def __init__(self, seed_signed: int, asc: int, final_act: bool, character: str = "IRONCLAD"):
        if not EXE.exists():
            raise SystemExit(f"{EXE} not built")
        self.proc = subprocess.Popen([str(EXE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.multi_sel: List[int] = []
        self.match_first = -1
        self.st = self._call({"op": "reset", "seed": str(seed_signed), "asc": asc, "final_act": final_act,
                              "character": character})["state"]
        self.obs = self.mask = None
        self.done = False

    def _call(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        out = json.loads(self.proc.stdout.readline())
        if not out.get("ok"):
            raise SimStop(f"env side: {out.get('error')}")
        return out

    def step(self, a: int, obs: bool = False) -> None:
        out = self._call({"op": "env", "a": a, "multi_sel": self.multi_sel, "match_first": self.match_first,
                          "obs": obs})
        self.st = out["state"]
        self.multi_sel, self.match_first = out["env"]["multi_sel"], out["env"]["match_first"]
        self.done = out["env"]["done"]
        self.obs, self.mask = out.get("obs"), out.get("mask")

    def pending(self) -> Tuple[tuple, int]:
        return tuple(self.multi_sel), self.match_first

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class CMAdapter(LightspeedAdapter):
    """LightspeedAdapter plus the CM pages it leaves to its callers: after a rest site option the
    game keeps the rest room up until "proceed" (the adapter is on the map already); an event's card choice opened
    straight from the event returns to the event on "choose 0"."""

    def _reset_flags(self) -> None:
        super()._reset_flags()
        self.rest_left = False
        self.direct_card = False

    def step(self, command: str) -> dict:
        st = self.st
        if (self.rest_left and command == "proceed" and st is not None and not st["in_battle"]
                and st["screen"] == MAP):
            self.rest_left = False
            return self._snapshot()
        # "proceed" here is a rest site with no usable option: the room is left already, no second "proceed"
        was_rest = (command != "proceed" and st is not None and self.in_game and not st["in_battle"]
                    and st["screen"] == REST and st["outcome"] == 1)
        # Dream Catcher: resting opens a card reward over the rest room; the "proceed" that leaves the (now empty)
        # reward page in the sim is the game's rest-room proceed, so no second one on the map
        rest_reward = (self.rest_left and command == "proceed" and st is not None and not st["in_battle"]
                       and st["screen"] == REWARDS)
        snap = super().step(command)
        if was_rest:
            self.rest_left = True
        if rest_reward:
            self.rest_left = False
        if self.st is not None:
            if self.event_card:
                self.direct_card = True
            elif self.st["in_battle"] or self.st["screen"] != REWARDS:
                self.direct_card = False
        return snap

    def pending(self) -> Tuple[tuple, int]:
        st = self.st
        b = st.get("battle") if st["in_battle"] else None
        multi = b is not None and b["input_state"] == 2 and b["select_task"] in MULTI_TASKS
        return (tuple(self.hand_sel) if multi else ()), (-1 if self.match_first is None else self.match_first)


def forced(a: CMAdapter) -> Optional[List[str]]:
    """The only command CM accepts on a page the adapter models as a flag (None: no such page is up)."""
    st = a.st
    if a.boss2_wait:
        return ["proceed"]
    if a.fight_page:
        return ["choose 0"]
    if a.pandora_hide:
        return ["confirm"]
    if st["in_battle"]:
        b = st["battle"]
        if a.hand_sel and b["select_task"] not in MULTI_TASKS:
            return ["confirm"]
        return None
    scr = st["screen"]
    if a.rest_left and scr == MAP:
        return ["proceed"]
    if a.pending_leave and a.card_screen is None and scr == MAP:
        return ["choose 0"]
    if a.skip_clicks:
        return ["choose 0"]
    if a.grid_ready and (scr == CARD_SELECT or a.purge_pending):
        return ["confirm"]
    empty = scr == REWARDS and not any(st["info"][k] for k in ("gold", "cards", "relics", "potions"))
    if empty and a.card_screen is None:
        return ["choose 0" if a.direct_card else "proceed"]
    return None


def battle_target(b: dict, slot: int) -> Optional[int]:
    order = b.get("order") or list(range(len(b["monsters"])))
    return order.index(slot) if slot in order else None


def candidates(a: CMAdapter, act: int) -> List[str]:
    st = a.st
    f = forced(a)
    if not st["in_battle"] and ACT_POTION <= act < ACT_END:
        # CM takes potion commands on any out-of-combat screen, also while a page above is up
        s = (act - ACT_POTION) // 5 if act < ACT_DISCARD else act - ACT_DISCARD
        return [f"potion use {s}" if act < ACT_DISCARD else f"potion discard {s}"] + (f or [])
    if f is not None:
        return f
    out: List[str] = []
    if st["in_battle"]:
        b = st["battle"]
        if b["input_state"] == 2:
            if b["select_task"] in ("DISCOVERY", "CODEX", "FOREIGN_INFLUENCE"):   # three cards; the skip is "skip"
                return ["choose 0", "choose 1", "choose 2", "skip"]
            n = max(len(b["hand"]), len(b["draw_pile"]), len(b["discard_pile"]), len(b["exhaust_pile"]), 4)
            return [f"choose {i}" for i in range(min(n, 64))] + ["skip", "confirm"]
        if act < ACT_POTION:
            h, t = divmod(act, 5)
            if h < len(b["hand"]):
                if b["hand"][h]["target"]:
                    g = battle_target(b, t)
                    if g is not None:
                        out.append(f"play {h + 1} {g}")
                else:
                    out.append(f"play {h + 1}")
        elif act < ACT_DISCARD:
            s, t = divmod(act - ACT_POTION, 5)
            g = battle_target(b, t)
            out += [f"potion use {s}"] + ([f"potion use {s} {g}"] if g is not None else [])
        elif act < ACT_END:
            out.append(f"potion discard {act - ACT_DISCARD}")
        elif act == ACT_END:
            out.append("end")
        return out
    n = 15
    if st["screen"] == CARD_SELECT or a.purge_pending:
        n = max(n, len(st["deck"]) + 1, len(st["info"].get("cards") or []))
    return [f"choose {i}" for i in range(min(n, 64))] + ["proceed", "skip", "confirm", "leave"]


def search(a: CMAdapter, act: int, goal: str, goal_pend: tuple, max_depth: int) -> Optional[List[str]]:
    """Shortest command list taking the CM side to the env state ``goal`` (+ pending); every earlier command may only
    change CM page flags (sim state unchanged)."""
    root = core_fp(a.st)
    seen = {a.fingerprint()}
    frontier: List[List[str]] = [[]]
    for _ in range(max_depth):
        nxt: List[List[str]] = []
        for path in frontier:
            a.save()
            try:
                for c in path:
                    a.step(c)
                for c in candidates(a, act):
                    a.save()
                    try:
                        a.step(c)
                    except STOP_ERRORS:
                        a.restore()
                        continue
                    cf = core_fp(a.st)
                    hit = cf == goal and a.pending() == goal_pend
                    fp = a.fingerprint()
                    a.restore()
                    if hit:
                        return path + [c]
                    if cf == root and fp not in seen:
                        seen.add(fp)
                        nxt.append(path + [c])
            finally:
                a.restore()
        frontier = nxt
        if not frontier:
            break
    return None


def closest(a: CMAdapter, act: int, goal: dict) -> str:
    """The one-command candidate nearest to the env state, with its first differences (failure reports)."""
    best = None
    for c in candidates(a, act):
        a.save()
        try:
            a.step(c)
            d = diff(goal, a.st)
            if best is None or len(d) < len(best[1]):
                best = (c, d)
        except STOP_ERRORS:
            pass
        finally:
            a.restore()
    if best is None:
        return "no candidate runs"
    return f"{best[0]!r}: {len(best[1])} diffs (env, CM) {best[1][:4]}"


def describe(st: dict) -> str:
    if st["in_battle"]:
        b = st["battle"]
        return (f"floor {st['floor']} battle turn {b['turn']} input {b['input_state']} task {b['select_task']} "
                f"hand {[c['id'] for c in b['hand']]}")
    return f"floor {st['floor']} screen {st['screen']} room {st['cur_room']} event {st['cur_event']}"


# ------------------------------------------------------------------------------------------------- conversion
class Converter:
    def __init__(self, run: dict, check_module: bool = True):
        self.seed = int(run["seed"]) & ((1 << 64) - 1)
        self.asc = int(run["ascension"])
        self.character = {"SILENT": "THE_SILENT"}.get(str(run.get("character", "IRONCLAD")).upper(),
                                                      str(run.get("character", "IRONCLAD")).upper())
        if not 0 <= self.asc <= 20:
            raise SystemExit(f"ascension {self.asc}: not 0 to 20")
        if not run.get("final_act", True):
            raise SystemExit("final_act=False: no truth profile for it is set up (unlocked_act4 = final act)")
        self.actions = [int(x) for x in run["actions"]]
        self.seed_str = seed_string(self.seed)
        if not self.seed_str:
            raise SystemExit("seed 0 has no game seed string")
        signed = self.seed - (1 << 64) if self.seed >> 63 else self.seed
        if seed_long(self.seed_str) != signed:
            raise SystemExit(f"seed {self.seed}: string {self.seed_str} does not round-trip")
        header = {"seed": self.seed_str, "ascension": self.asc, "character": self.character, "final_act": True}
        if final_act_available(header) is not True:
            raise SystemExit(f"truth profile {PROFILE} does not have the final act available")
        self.env = EnvSide(signed, self.asc, True, self.character)
        self.cm = CMAdapter(sections=SECTIONS)
        self.cm.reset(header)
        self.commands: List[str] = []
        self.proj: List[dict] = []
        self.env_map: List[list] = []
        self.module = None
        if check_module:
            sys.path.insert(0, ENV_BUILD)
            try:
                import numpy as np
                import sts_env
                self.np = np
                self.module = sts_env.Env()
                self.module.reset(self.seed, self.asc, True, self.character)
            except ImportError:
                self.module = None
        self._do(f"start {self.character} {self.asc} {self.seed_str}")

    def _do(self, cmd: str) -> None:
        self.proj.append(self.cm.step(cmd))
        self.commands.append(cmd)

    def _check_module(self, k: int, act: int) -> None:
        if self.module is None:
            return
        if not self.module.step(act):
            raise SimStop(f"sts_env refused action {act} at env step {k}")
        np = self.np
        o, m = self.module.observe(), self.module.mask()
        eo, em = np.asarray(self.env.obs, dtype=np.float32), np.asarray(self.env.mask, dtype=np.uint8)
        if not np.array_equal(m, em):
            raise SimStop(f"env side and sts_env masks differ after env step {k}")
        bad = np.nonzero(o != eo)[0]
        # Match and Keep: the face-down cards seen so far (Env::matchSeen) live only in the Python env; the env side
        # is a fresh Env per step. The choice block is the only place they show.
        lo, hi = 32 + 80 + 210, 32 + 80 + 210 + 64 * 6
        if len(bad) and not all(lo <= i < hi for i in bad):
            raise SimStop(f"env side and sts_env observations differ after env step {k} at {bad[:8].tolist()}")

    def run(self) -> str:
        pending_steps: List[int] = []    # env steps not matched yet (deferred)
        for k, act in enumerate(self.actions):
            if self.env.done:
                return f"env actions after the game ended (step {k})"
            pre = self.env.st
            pre_multi = (pre["in_battle"] and pre["battle"]["input_state"] == 2
                         and pre["battle"]["select_task"] in MULTI_TASKS)
            picks = list(self.env.multi_sel)
            try:
                self.env.step(act, obs=self.module is not None)
            except SimStop as e:
                return f"failed: env step {k} action {act}: {e} ({describe(pre)})"
            self._check_module(k, act)
            first = len(self.commands)
            st = self.env.st
            if pre_multi and ACT_CHOOSE <= act < ACT_CONFIRM:
                self.env_map.append([k, first, 0])     # a pick: CM gets the final pick list at the confirm
                continue
            if pre_multi and act == ACT_CONFIRM:
                cmds = self._multi_confirm(pre, picks)
                err = self._apply_checked(cmds, k, act, pre)
                if err:
                    return err
                self.env_map.append([k, first, len(cmds)])
                continue
            pre_scry = pre["in_battle"] and pre["battle"]["input_state"] == 2 and pre["battle"]["select_task"] == "SCRY"
            if pre_scry and ACT_CHOOSE <= act < ACT_CONFIRM:
                self.env_map.append([k, first, 0])     # a Scry pick: CM gets the picks at the confirm (any number)
                continue
            if pre_scry and act == ACT_CONFIRM:
                cmds = [f"choose {i}" for i in picks] + ["confirm"]   # the grid keeps its indices while picking
                err = self._apply_checked(cmds, k, act, pre)
                if err:
                    return err
                self.env_map.append([k, first, len(cmds)])
                continue
            if (not pre["in_battle"] and pre["screen"] == CARD_SELECT and not st["in_battle"]
                    and st["screen"] == CARD_SELECT and len(st["info"]["cards"]) == len(pre["info"]["cards"]) - 1
                    and st["info"]["count"] == pre["info"]["count"]):
                # partial grid pick: the adapter keeps picks until the grid is complete (indices into its full list)
                rest = [i for i in range(len(self.cm.st["info"]["cards"])) if i not in self.cm.grid_sel]
                cmd = f"choose {rest[act - ACT_CHOOSE]}"
                try:
                    self._do(cmd)
                except STOP_ERRORS as e:
                    return f"failed: env step {k} grid pick {cmd!r}: {e}"
                self.env_map.append([k, first, 1])
                continue
            if not pre["in_battle"] and pre["screen"] == SHOP and act == ACT_CHOOSE + SHOP_REMOVE:
                pending_steps.append(k)            # card removal: matched with the grid pick that follows
                self.env_map.append([k, first, 0])
                continue
            depth = MAX_DEPTH_BATTLE if (st["in_battle"] and self.cm.st["in_battle"]) else MAX_DEPTH_OUT
            depth += 2 * len(pending_steps)
            path = search(self.cm, act, core_fp(st), self.env.pending(), depth)
            if path is None:
                if len(pending_steps) < MAX_DEFER and k + 1 < len(self.actions) and not self.env.done:
                    pending_steps.append(k)
                    self.env_map.append([k, first, 0])
                    continue
                return (f"failed: env step {k} action {act}: no CM command sequence reaches the env state "
                        f"(env {describe(st)}; CM side {describe(self.cm.st)}; deferred steps {pending_steps}; "
                        f"closest {closest(self.cm, act, st)})")
            for c in path:
                self._do(c)
            pending_steps = []
            self.env_map.append([k, first, len(path)])
        if pending_steps:
            return f"failed: run ends with unmatched env steps {pending_steps}"
        return "env_done" if self.env.done else "actions_exhausted"

    @staticmethod
    def _multi_confirm(pre: dict, order: List[int]) -> List[str]:
        """CM indexes the hand minus the cards picked so far; picks are applied in pick order on confirm."""
        rest = list(range(len(pre["battle"]["hand"])))
        out = []
        for i in order:
            out.append(f"choose {rest.index(i)}")
            rest.remove(i)
        return out + ["confirm"]

    def _apply_checked(self, cmds: List[str], k: int, act: int, pre: dict) -> Optional[str]:
        try:
            for c in cmds:
                self._do(c)
        except STOP_ERRORS as e:
            return f"failed: env step {k} action {act}: {cmds} rejected: {e} ({describe(pre)})"
        if core_fp(self.cm.st) != core_fp(self.env.st) or self.cm.pending() != self.env.pending():
            return f"failed: env step {k} action {act}: {cmds} does not reach the env state ({describe(pre)})"
        return None

    def close(self) -> None:
        self.env.close()
        self.cm.close()


def convert(run: dict, check_module: bool = True) -> dict:
    conv = Converter(run, check_module)
    try:
        try:
            stop = conv.run()
        except SimStop as e:
            stop = f"failed: {e}"
    finally:
        conv.close()
    return {"seed": conv.seed_str, "env_seed": conv.seed, "ascension": conv.asc, "character": conv.character,
            "profile": PROFILE, "playtime": 1000, "final_act": True, "policy": run.get("policy", "env_run"), "stop": stop,
            "commands": conv.commands, "sim": conv.proj, "env_actions": conv.actions, "env_map": conv.env_map}


# ------------------------------------------------------------------------------------------------- test runs
TEST_SEED_MUL = 0x9E3779B97F4A7C15     # seed i = (i + 1) * golden-ratio constant mod 2^64 (fixed formula)


def random_run(seed: int, asc: int, rng_seed: int, biased: bool = False, max_steps: int = 5000,
               character: str = "IRONCLAD") -> dict:
    """A seeded random policy over the env mask (sts_env.Env), as an RL rollout would record it. ``biased``: never
    discard a potion and end the turn only when nothing else is valid (lives longer, so it sees more screens)."""
    sys.path.insert(0, ENV_BUILD)
    import numpy as np
    import sts_env
    e = sts_env.Env()
    e.reset(seed, asc, True, character)
    rng = random.Random(rng_seed)
    acts: List[int] = []
    while not e.done and len(acts) < max_steps:
        valid = np.nonzero(e.mask())[0].tolist()
        if biased:
            valid = [x for x in valid if not ACT_DISCARD <= x <= ACT_END] or valid
        a = rng.choice(valid)
        if not e.step(a):
            raise SystemExit(f"sts_env refused masked action {a}")
        acts.append(a)
    return {"seed": seed, "ascension": asc, "character": character, "final_act": True, "actions": acts, "policy": f"{'biased' if biased else 'uniform'}_random:{rng_seed}",
            "won": e.won, "floor": e.floor}


def greedy_run(seed: int, asc: int, rng_seed: int, max_steps: int = 20000) -> dict:
    """Seeded one-step greedy combat (2 hp + block / 2 - monster hp, each valid move tried on an env-side copy), random
    elsewhere; potions are never discarded. It lives much longer than a random policy, so later acts get converted."""
    signed = seed - (1 << 64) if seed >> 63 else seed
    e = EnvSide(signed, asc, True)
    rng = random.Random(rng_seed)
    acts: List[int] = []

    def value() -> float:
        st = e.st
        if st["outcome"] != 1:
            return 1e6 if st["outcome"] == 2 else -1e6
        if not st["in_battle"]:
            return 1e5
        b = st["battle"]
        return (2 * b["player"]["hp"] + 0.5 * b["player"]["block"]
                - sum(m["hp"] for m in b["monsters"] if not m["gone"]))

    try:
        while not e.done and len(acts) < max_steps:
            e.step(-1, obs=True)
            valid = [i for i, v in enumerate(e.mask) if v and not ACT_DISCARD <= i < ACT_END]
            if not valid:
                valid = [i for i, v in enumerate(e.mask) if v]
            st = e.st
            a = None
            if st["in_battle"] and st["battle"]["input_state"] == 1:
                base, best = value(), None
                pend = (list(e.multi_sel), e.match_first)
                for x in valid:
                    if x == ACT_END:
                        continue
                    e._call({"op": "push"})
                    e.step(x)
                    v = value()
                    e._call({"op": "pop"})
                    e.multi_sel, e.match_first = list(pend[0]), pend[1]
                    if best is None or v > best[0]:
                        best = (v, x)
                e.st = e._call({"op": "state"})["state"]
                e.done = False
                if best is not None and best[0] > base:
                    a = best[1]
                elif ACT_END in valid:
                    a = ACT_END
            if a is None:
                if ACT_CONFIRM in valid and rng.random() < 0.4:
                    a = ACT_CONFIRM
                else:
                    a = rng.choice(valid)
            e.step(a)
            acts.append(a)
        st = e.st
        return {"seed": seed, "ascension": asc, "final_act": True, "actions": acts, "policy": f"greedy:{rng_seed}",
                "won": st["outcome"] == 2, "floor": st["floor"]}
    finally:
        e.close()


def test_runs(n: int, deep: int, pool: int) -> List[Tuple[str, dict]]:
    """Fixed set: seeds ``(i + 1 [+ 1000 at A20]) * TEST_SEED_MUL``, i < n; policy by i % 3 (uniform random, random
    without potion discards / early end turn, one-step greedy). Deep set (coverage of later floors, chosen by the
    floor the env run reached, never by its conversion): of ``pool`` biased random runs on seeds
    ``(i + 1 + 10**6 [+ 10**7 at A20]) * TEST_SEED_MUL``, the ``deep`` that reached the highest floor."""
    out: List[Tuple[str, dict]] = []
    for asc in (0, 20):
        for i in range(n):
            seed = ((i + 1 + 1000 * (asc == 20)) * TEST_SEED_MUL) & ((1 << 64) - 1)
            if i % 3 == 2:
                run = greedy_run(seed, asc, rng_seed=i)
            else:
                run = random_run(seed, asc, rng_seed=i, biased=i % 3 == 1)
            out.append((f"a{asc}_{i:03d}", run))
        if deep:
            cand = []
            for i in range(pool):
                seed = ((i + 1 + 10 ** 6 + 10 ** 7 * (asc == 20)) * TEST_SEED_MUL) & ((1 << 64) - 1)
                cand.append((i, random_run(seed, asc, rng_seed=i, biased=True)))
            cand.sort(key=lambda x: (-x[1]["floor"], x[0]))
            out += [(f"a{asc}_deep{i:04d}", run) for i, run in cand[:deep]]
    return out


def test(n: int, out_dir: Path, deep: int = 0, pool: int = 0) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run in test_runs(n, deep, pool):
        asc = run["ascension"]
        (out_dir / f"{name}.run.json").write_text(json.dumps(run) + "\n", encoding="utf-8")
        res = convert(run)
        (out_dir / f"{name}.cm.json").write_text(json.dumps(res) + "\n", encoding="utf-8")
        ok = not res["stop"].startswith("failed")
        rows.append((name, ok, res["stop"]))
        print(f"{name} seed {res['seed']} A{asc} {run['policy']}: {len(run['actions'])} env actions -> "
              f"{len(res['commands'])} commands, floor {run['floor']}, {'OK' if ok else 'FAIL'} {res['stop']}",
              flush=True)
    good = sum(ok for _, ok, _ in rows)
    print(f"converted {good}/{len(rows)}")
    for name, ok, stop in rows:
        if not ok:
            print(f"  {name}: {stop}")
    return 0 if good == len(rows) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify.env_replay")
    ap.add_argument("run", type=Path, nargs="?", help='env run JSON {"seed", "ascension", "final_act", "actions"}')
    ap.add_argument("--out", type=Path, help="CM command file (verify.playback input)")
    ap.add_argument("--test", type=int, metavar="N", help="convert N seeded random env runs at A0 and at A20")
    ap.add_argument("--deep", type=int, default=0, metavar="K", help="also the K deepest of --pool random runs per "
                    "ascension (chosen by floor reached)")
    ap.add_argument("--pool", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, default=REPO / "runs" / "env_replay" / "test")
    ap.add_argument("--no-module-check", action="store_true", help="skip the sts_env.Env parity check")
    a = ap.parse_args(argv)
    if a.test:
        return test(a.test, a.out_dir, a.deep, a.pool)
    if a.run is None or a.out is None:
        ap.error("run and --out are required (or --test N)")
    run = json.loads(a.run.read_text(encoding="utf-8"))
    res = convert(run, check_module=not a.no_module_check)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res) + "\n", encoding="utf-8")
    print(f"{a.run.name}: seed {res['seed']} A{res['ascension']}, {len(res['env_actions'])} env actions -> "
          f"{len(res['commands'])} commands; stop {res['stop']}")
    print(f"watch: python -m verify.playback {a.out} --delay 0.6")
    return 0 if not res["stop"].startswith("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
