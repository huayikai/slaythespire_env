"""Simulator adapter for verify.replay: the simulator in sim/.

The driver is build/core/Release/sts_replay.exe (sim/apps/replay.cpp). It translates CommunicationMod commands
into lightspeed actions. lightspeed has no CommunicationMod screens, so the adapter emulates the few CM-only screen
steps (Neow "talk", event "leave", shop room / shop screen, chest "open" on a boss chest, confirm buttons) from its own
state and CM's choice-list rules. It never sees truth.

Projection (both sides, ``sections`` picks which):
* ``run``: in_game, floor, act, hp, max_hp, gold, deck (id + upgrades, in order), relic ids, potion ids.
* ``combat``: player hp / block / energy; monsters still in the fight in the game's list order (game id, hp, max_hp,
  block; dead monsters are left out on both sides; core's ``order`` maps the list to slots); hand, draw, discard and exhaust
  piles (id + upgrades, in order; the draw pile's top is the last element on both sides).
* ``rng``: counter + state of every stream both model (in combat lightspeed's battle copies of its combat streams).

A command the adapter cannot translate raises SimStop("adapter: ..."); one lightspeed rejects raises
SimStop("lightspeed: ..."), so the two are told apart in the report.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .replay import Adapter, SimStop

REPO = Path(__file__).resolve().parents[1]
ENGINES = {"core": REPO / "build" / "core" / "Release" / "sts_replay.exe"}
ENGINE = os.environ.get("STS_ENGINE", "core")
REC_STRENGTH = 100
if ENGINE not in ENGINES:
    raise SystemExit(f"STS_ENGINE={ENGINE!r}: expected one of {sorted(ENGINES)}")
EXE = Path(os.environ["STS_REPLAY_EXE"]) if os.environ.get("STS_REPLAY_EXE") else ENGINES[ENGINE]

SEED_CHARS = "0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"   # SeedHelper alphabet (no 'O'), base 35
TARGET_POTIONS = ("FearPotion", "Fire Potion", "Poison Potion", "Weak Potion")

MONSTER_IDS = {
    "BEAR": "BanditBear", "BLUE_SLAVER": "SlaverBlue", "FAT_GREMLIN": "GremlinFat", "GREEN_LOUSE": "FuzzyLouseDefensive",
    "MAD_GREMLIN": "GremlinWarrior", "MYSTIC": "Healer", "POINTY": "BanditChild", "RED_LOUSE": "FuzzyLouseNormal",
    "RED_SLAVER": "SlaverRed", "ROMEO": "BanditLeader", "SHIELD_GREMLIN": "GremlinTsundere",
    "SNEAKY_GREMLIN": "GremlinThief", "THE_CHAMP": "Champ", "THE_MAW": "Maw",
}
GAME_MONSTER_IDS = [
    "AcidSlime_L", "AcidSlime_M", "AcidSlime_S", "Apology Slime", "AwakenedOne", "BanditBear", "BanditLeader",
    "BanditChild", "BookOfStabbing", "BronzeAutomaton", "BronzeOrb", "Byrd", "Centurion", "Champ", "Chosen",
    "CorruptHeart", "Cultist", "Darkling", "Deca", "Donu", "Exploder", "FungiBeast", "GiantHead", "GremlinFat",
    "GremlinLeader", "GremlinNob", "GremlinThief", "GremlinTsundere", "GremlinWarrior", "GremlinWizard", "Healer",
    "Hexaghost", "HexaghostBody", "HexaghostOrb", "JawWorm", "Lagavulin", "Looter", "FuzzyLouseDefensive",
    "FuzzyLouseNormal", "Maw", "Mugger", "Nemesis", "Orb Walker", "Reptomancer", "Repulsor", "Sentry",
    "Shelled Parasite", "SlaverBlue", "SlaverRed", "SlimeBoss", "Dagger", "SnakePlant", "Snecko", "SphericGuardian",
    "SpikeSlime_L", "SpikeSlime_M", "SpikeSlime_S", "Spiker", "Serpent", "SpireShield", "SpireSpear", "SlaverBoss",
    "TheCollector", "TheGuardian", "TimeEater", "TorchHead", "Transient", "WrithingMass"]
_CLASS_NAMES = {
    "SnakeDagger": "Dagger", "SpireGrowth": "Serpent", "Taskmaster": "SlaverBoss", "LouseDefensive": "FuzzyLouseDefensive",
    "LouseNormal": "FuzzyLouseNormal", "BanditPointy": "BanditChild", "ApologySlime": "Apology Slime",
    "OrbWalker": "Orb Walker", "ShelledParasite": "Shelled Parasite"}


def _game_order(b: dict) -> List[dict]:
    """Sim monsters in the game's list order (core ``order``; the vendor build: slot order)."""
    order = b.get("order")
    if order is None:
        return b["monsters"]
    return [b["monsters"][i] for i in order if i >= 0]


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


_BY_NORM = {_norm(i): i for i in GAME_MONSTER_IDS}
_BY_NORM.update({_norm(k): v for k, v in _CLASS_NAMES.items()})


def monster_id(enum_name: str) -> str:
    if enum_name in MONSTER_IDS:
        return MONSTER_IDS[enum_name]
    return _BY_NORM.get(_norm(enum_name), "LS:" + enum_name)


def seed_long(s: str) -> int:
    v = 0
    for ch in s.upper():
        v = v * 35 + SEED_CHARS.index(ch)
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >> 63 else v


# ScreenState values (GameContext.h)
EVENT, REWARDS, BOSS_RELIC, CARD_SELECT, MAP, TREASURE, REST, SHOP, BATTLE = range(1, 10)
# RewardsActionType (GameAction.h) at bits 27-29
R_CARD, R_GOLD, R_KEY, R_POTION, R_RELIC, R_CARD_REMOVE, R_SKIP = range(7)
REST_ORDER = (0, 1, 3, 4, 5, 2)   # game CampfireUI button order: rest, smith, lift, toke, dig, recall
EVENT_INTRO = {"Bonfire Elementals": 2, "Face Trader": 1, "Note For Yourself": 1, "Wheel of Change": 1,
               "Match and Keep": 2, "Winding Halls": 1, "Falling": 1,
               "Nest": 1, "Designer": 1, "Sensory Stone": 1, "Knowing Skull": 1, "The Joust": 1}
EVENT_CARD_LIST = ("Sensory Stone",)
EVENT_DEFER = {("Liars Game", 0): 1, ("Mushrooms", 0): 1,   # Mushrooms: "stomp" then a "fight" page
               ("Mysterious Sphere", 0): 1, ("Secret Portal", 0): 1}
# Events whose option can start a fight behind a CM "fight" page that lightspeed does not have (the page shows only
# when the option leads to the fight; traces: Dead Adventurer "continue" -> "fight").
EVENT_FIGHT_PAGE = ("Dead Adventurer",)
EVENT_GRID_TO_MAP = ("Beggar",)
EVENT_REWARDS_TO_MAP = ("Lab", "NEOW")   # NEOW: a boss swap to Calling Bell (its three relic rewards, then the map)
EVENT_LEAVE_PAGE = ("Dead Adventurer",)
EVENT_LAST_OPTION_TO_MAP = ("Tomb of Lord Red Mask", "Addict")
EVENT_OPTION_TO_MAP = {("Colosseum", 0)}
EVENT_AFTER = {("Golden Wing", 0): 1, ("Masked Bandits", 0): 2, ("Beggar", 0): 1,   # Masked Bandits pay: two "continue" pages
               ("The Joust", 0): 2, ("The Joust", 1): 2}
# Card select tasks the game runs on the hand select screen (HandCardSelectScreen, applied on confirm); the others are
# grid / card-reward screens applied on the pick.
HAND_TASKS = ("ARMAMENTS", "DUAL_WIELD", "EXHAUST_ONE", "EXHAUST_MANY", "FORETHOUGHT", "FORETHOUGHT_MANY", "GAMBLE",
              "RECYCLE", "SETUP",
              "WARCRY", "NIGHTMARE")
FILTERED_HAND_TASKS = ("ARMAMENTS", "DUAL_WIELD")
# Hand select tasks with any number of picks, applied together on confirm in pick order.
MULTI_TASKS = ("EXHAUST_MANY", "FORETHOUGHT_MANY", "GAMBLE", "DISCARD", "RETAIN")   # hand selects confirmed as a set
COMBAT_STREAMS = ("aiRng", "cardRandomRng", "miscRng", "monsterHpRng", "potionRng", "shuffleRng")
COMPARED_STREAMS = ("aiRng", "cardRandomRng", "cardRng", "eventRng", "merchantRng", "miscRng", "monsterHpRng",
                    "monsterRng", "potionRng", "relicRng", "shuffleRng", "treasureRng")


def final_act_available(header: dict) -> Optional[bool]:
    """The final act is available when the profile's STSPlayer prefs mark IRONCLAD, THE_SILENT
    and DEFECT as won. None (engine default: available) when the header names no truth profile."""
    if "final_act" in header:
        if not isinstance(header["final_act"], bool):
            raise SimStop("adapter: explicit final_act must be a boolean")
        return header["final_act"]
    name = header.get("profile")
    if not name:
        return None
    from oracle import config
    root = config.truth_root() / "profiles" / name
    if not root.is_dir():
        raise SimStop(f"adapter: truth profile {name!r} not found under {root.parent}")
    path = root / "preferences" / "STSPlayer"
    if not path.exists():
        return False
    prefs = json.loads(path.read_text(encoding="utf-8"))
    return all(prefs.get(f"{c}_WIN") == "true" for c in ("IRONCLAD", "THE_SILENT", "DEFECT"))


def _eligible(b: dict) -> List[int]:
    """Hand indices the sim accepts for the open single card select (its valid actions of type 2)."""
    return sorted(v[1] for v in b["valid"] if v[0] == 2)


def gbits(idx1: int = 0, idx2: int = 0, rtype: Optional[int] = None) -> int:
    b = (idx1 & 0xFF) | ((idx2 & 0xFF) << 8)
    if rtype is not None:
        b |= rtype << 27
    return b


GRID_TRANSFORM, GRID_TRANSFORM_UPGRADE, GRID_UPGRADE, GRID_REMOVE, GRID_BONFIRE = 1, 2, 3, 4, 8   # CardSelectScreenType


def grid_confirms(info: dict, event: str = "") -> bool:
    """Whether the game shows a confirm button once an out-of-combat grid has all its picks: only grids opened with
    forUpgrade, forTransform or (one card) forPurge. Every upgrade grid is forUpgrade; the one-card transforms and removes are
    forTransform / forPurge, the 2-3 card ones (Neow, Drug Dealer, Astrolabe, Empty Cage) are not. The one-card
    removes of Back to Basics and A Note For Yourself open without forPurge.
    """
    t, n = info["type"], info["count"]
    if event in ("Back to Basics", "Note For Yourself"):
        return False
    if t == GRID_UPGRADE:
        return True
    return t in (GRID_TRANSFORM, GRID_TRANSFORM_UPGRADE, GRID_REMOVE, GRID_BONFIRE) and n == 1


def _cards(lst) -> list:
    return [[c["id"], c["upgrades"]] for c in lst]


class LightspeedAdapter(Adapter):
    name = "lightspeed"

    def __init__(self, sections=("run", "combat", "rng")):
        self.sections = tuple(sections)
        self.projection = "+".join(self.sections)
        self.proc: Optional[subprocess.Popen] = None
        self.st: Optional[dict] = None
        self._saved: List[dict] = []
        self._reset_flags()

    # ---------------------------------------------------------------- process
    def _call(self, req: dict) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            if not EXE.exists():
                raise SimStop(f"adapter: {EXE} not built")
            self.proc = subprocess.Popen([str(EXE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, bufsize=1)
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except OSError as e:
            raise SimStop(f"lightspeed: process died ({e})") from None
        if not line:
            raise SimStop(f"lightspeed: process died (exit {self.proc.poll()}) on {req}")
        out = json.loads(line)
        if not out.get("ok"):
            raise SimStop(f"lightspeed: {out.get('error')} on {req}")
        self.st = out["state"]
        return self.st

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None

    def save(self) -> None:
        """Push the sim state and the CM emulation flags; ``restore`` undoes everything done since."""
        self._call({"op": "push"})
        self._saved.append({k: copy.deepcopy(v) for k, v in self.__dict__.items() if k not in ("proc", "_saved")})

    def restore(self) -> None:
        self._call({"op": "pop"})
        self.__dict__.update(self._saved.pop())

    def fingerprint(self) -> str:
        """Sim state plus flags: equal before and after a command means the command did nothing."""
        return json.dumps({k: v for k, v in self.__dict__.items() if k not in ("proc", "_saved")}, sort_keys=True,
                          default=str)

    # ---------------------------------------------------------------- CM emulation state
    def _reset_flags(self) -> None:
        self.in_game = False
        self.neow_talked = False
        self.fight_page = False         # an event fight's CM-only "fight" page is next (EVENT_FIGHT_PAGE)
        self.pandora_hide = 0           # Pandora's Box cards on the game's confirmation grid, not yet in the deck
        self.pandora_hp = (0, 0)        # (hp, max_hp) the hidden cards' obtain gave (Darkstone Periapt on the bell curse)
        self.pandora_gold = 0           # gold those cards give on obtain (Ceramic Fish), also not yet in the game
        self.joust_gold = 0             # The Joust winnings: the game pays them on the result page, two pages on
        self.event_rewards = False      # the open reward screen came from an event option, not a fight
        self.pending_leave = False      # CM still shows an event / Neow "leave" button lightspeed does not have
        self.card_screen: Optional[int] = None   # open card reward (index into lightspeed cardRewards)
        self.shop_open = False
        self.grid_sel: List[int] = []
        self.seek_sel: List[int] = []   # Seek grid positions picked so far (CM indexes the full grid)
        self.pile_sel: List[int] = []   # Scry grid positions / Meditate discard pile indexes, in pick order
        self.grid_ready = False
        self.event_card = False
        self.purge_pending = False
        self.event_visit = None
        self.event_clicks = 0           # CM-only intro pages left (EVENT_INTRO)
        self.deferred = None            # [option, pages] the game applies after CM-only pages (EVENT_DEFER)
        self.skip_clicks = 0
        self.joust_gold = 0
        self.hand_sel: List[int] = []
        self.match_first: Optional[int] = None   # Match and Keep: grid position of the face-up first pick
        self._boss_chest_opened = False  # CM's boss chest "open" click done (pending_boss_chest_open)
        self._matryoshka_relic = None    # chest relic added by Matryoshka (listed before the chest's gold)
        self.victory_room = False       # act 3 win: CM proceeded into the Spire Heart victory room (floor 51)
        self.victory_pages = 0          # victory room pages clicked (3 Spire Heart pages + the game over screen)
        self.boss2_wait = False         # A20 act 3: CM shows the first boss's COMPLETE screen; lightspeed is in boss 2
        self.true_victory = False       # Heart win: CM proceeded from the COMPLETE screen to GAME_OVER (TrueVictoryRoom)
        self.act4_entry = None          # act 3 win with the three keys: "complete" (boss floor), then Spire Heart pages
        self.act4_pages = 0

    def reset(self, header: dict) -> dict:
        self._reset_flags()
        self._seed = str(seed_long(header["seed"]))
        self._asc = int(header["ascension"])
        self._final_act = final_act_available(header)
        # CM class names: IRONCLAD, THE_SILENT, DEFECT, WATCHER (the replay tool takes either spelling)
        self._character = str(header.get("character") or "IRONCLAD").upper()
        # recorder resets GameTips to the 33 unshuffled tips at run start (header game_tips); older traces: unknown list
        self._game_tips = header.get("game_tips") == "reset_33"
        self._speedrun_pace = header.get("playtime") == "frozen_0"
        return {"_proj": True, "in_game": False}

    def _act3_victory(self) -> bool:
        return self.st["outcome"] == 2 and self.st["act"] == 3

    def _game(self, bits: int) -> None:
        self._call({"op": "game", "bits": bits})

    # ---------------------------------------------------------------- commands
    def step(self, command: str) -> dict:
        parts = command.split()
        verb, args = parts[0].lower(), parts[1:]
        if verb == "start":
            req = {"op": "reset", "seed": self._seed, "asc": self._asc, "character": self._character,
                   "game_tips": self._game_tips, "speedrun_pace": self._speedrun_pace}
            if self._final_act is not None:
                req["final_act"] = self._final_act
            self._call(req)
            self.in_game = True
        elif not self.in_game or self.st is None:
            raise SimStop(f"adapter: {command!r} before start")
        elif verb == "rec_heal":
            self._call({"op": "heal"})
        elif verb == "rec_strength":
            self._call({"op": "strength", "amount": REC_STRENGTH})
        elif self._act3_victory():
            if not self.victory_room and verb == "proceed":
                self.victory_room = True
            elif self.victory_room and verb == "choose" and args == ["0"] and self.victory_pages < 4:
                self.victory_pages += 1
            elif self.victory_room and verb == "proceed" and self.victory_pages == 4:
                self.in_game = False
                return {"_proj": True, "in_game": False}
            else:
                raise SimStop(f"adapter: {command!r} in the act 3 victory room (page {self.victory_pages})")
        elif self.st["outcome"] == 2 and self.st["act"] == 4 and not self.true_victory and verb == "proceed":
            self.true_victory = True
        elif self.st["outcome"] != 1:   # GameOutcome: PLAYER_LOSS=0, UNDECIDED=1, PLAYER_VICTORY=2
            if verb != "proceed":
                raise SimStop(f"adapter: {command!r} after the game ended")
            self.in_game = False        # CM: proceed on the game over screen returns to the main menu
            return {"_proj": True, "in_game": False}
        elif verb == "confirm" and self.pandora_hide:
            self.pandora_hide = 0
            self.pandora_hp = (0, 0)
            self.pandora_gold = 0
        elif self.act4_entry is not None:
            if self.act4_entry == "complete" and verb == "proceed":
                self.act4_entry = "room"
            elif self.act4_entry == "room" and verb == "choose" and args == ["0"]:
                self.act4_pages += 1
                if self.act4_pages == 4:
                    self.act4_entry = None
            else:
                raise SimStop(f"adapter: {command!r} on the act 4 entry ({self.act4_entry}, page {self.act4_pages})")
        elif self.boss2_wait:
            if verb != "proceed":
                raise SimStop(f"adapter: {command!r} on the first act 3 boss's COMPLETE screen")
            self.boss2_wait = False
        elif self.st["in_battle"]:
            floor, act = self.st["floor"], self.st["act"]
            self._battle(verb, args, command)
            if self.st["in_battle"] and self.st["floor"] == floor + 1:
                self.boss2_wait = True
            elif act == 3 and self.st["act"] == 4:
                self.act4_entry, self.act4_pages = "complete", 0
                self.pending_leave = False   # the boss came from Secret Portal: no event page to go back to
        else:
            had = any(r["id"] == "Pandora's Box" for r in self.st["relics"])
            had_bell = any(r["id"] == "Calling Bell" for r in self.st["relics"])
            deck_size = len(self.st["deck"])
            starters = sum(1 for c in self.st["deck"] if c["id"].startswith(("Strike_", "Defend_")))
            gold, hp, max_hp = self.st["gold"], self.st["hp"], self.st["max_hp"]
            self._out_of_battle(verb, args, command)
            if not had and any(r["id"] == "Pandora's Box" for r in self.st["relics"]):
                self.pandora_hide = starters
                self.pandora_gold = self.st["gold"] - gold if starters else 0
            elif not had_bell and any(r["id"] == "Calling Bell" for r in self.st["relics"]):
                self.pandora_hide = len(self.st["deck"]) - deck_size   # 0 when Omamori took the curse
                self.pandora_gold = self.st["gold"] - gold
                self.pandora_hp = (self.st["hp"] - hp, self.st["max_hp"] - max_hp)
        return self._snapshot()

    @staticmethod
    def _target(b: dict, t: int) -> int:
        """CM target index (the game's monster list, dead monsters included) -> sim slot. The vendor build has no
        game list (``order``): its slots are used as they are."""
        order = b.get("order")
        if order is None:
            return t
        if not 0 <= t < len(order) or order[t] < 0:
            raise SimStop(f"adapter: target {t} is not a monster with a slot (game list {order})")
        return order[t]

    def _battle(self, verb: str, args: List[str], command: str) -> None:
        b = self.st["battle"]
        if self.fight_page:
            self.fight_page = False
            if verb == "choose" and args == ["0"]:
                return   # the event's "fight" page (EVENT_FIGHT_PAGE)
        if self.hand_sel and verb != "confirm":   # no confirm came: the pick stands
            if b["select_task"] in MULTI_TASKS and verb != "choose":
                raise SimStop(f"adapter: {command!r} during a multi card select")
            if b["select_task"] not in MULTI_TASKS:
                self._call({"op": "select", "idx": self.hand_sel[0]})
                self.hand_sel = []
                b = self.st["battle"]
            b = self.st["battle"]
        selecting = b["input_state"] != 1   # InputState: EXECUTING_ACTIONS=0, PLAYER_NORMAL=1, CARD_SELECT=2
        if verb == "play" and not selecting:
            self._call({"op": "card", "hand": int(args[0]) - 1,
                        "target": self._target(b, int(args[1])) if len(args) > 1 else 0})
        elif verb == "end" and not selecting:
            self._call({"op": "end"})
        elif verb == "potion" and not selecting:
            slot = int(args[1])
            if args[0] == "use":
                if len(args) < 3 and b["potions"][slot] in TARGET_POTIONS:
                    # CM: 'Argument missing in command "potion use 0". Selected potion requires a target.'
                    raise SimStop(f"adapter: {command!r} without a target for {b['potions'][slot]}")
                self._call({"op": "bpotion", "slot": slot,
                            "target": self._target(b, int(args[2])) if len(args) > 2 else 0})
            else:
                self._call({"op": "bpotion", "slot": slot, "target": -1})
        elif verb == "choose" and selecting:
            if b["select_task"] in MULTI_TASKS:
                # CM indexes the hand minus the cards picked so far; the game resolves picks in pick order on confirm
                rest = [k for k in range(len(b["hand"])) if k not in self.hand_sel]
                i = int(args[0])
                if i >= len(rest):
                    raise SimStop(f"adapter: multi select {i} of {len(rest)} cards")
                self.hand_sel.append(rest[i])
            elif b["select_task"] in HAND_TASKS:
                i = int(args[0])
                if b["select_task"] in FILTERED_HAND_TASKS:
                    shown = _eligible(b)
                    if i >= len(shown):
                        raise SimStop(f"adapter: hand select {i} of {len(shown)} eligible cards")
                    i = shown[i]
                self.hand_sel = [i]   # the game applies a hand select on its confirm button
            elif b["select_task"] in ("SCRY", "MEDITATE"):
                i = int(args[0])
                if i in self.pile_sel:
                    self.pile_sel.remove(i)   # the grid toggles a picked card off
                else:
                    self.pile_sel.append(i)
                if b["select_task"] == "MEDITATE" and len(self.pile_sel) >= b["select_pick_count"]:
                    self._apply_pile_sel()
            elif b["select_task"] in ("SEEK", "LIQUID_MEMORIES_POTION"):
                i = int(args[0])
                if i in self.seek_sel:
                    raise SimStop(f"adapter: Seek grid pick {i} toggled off")
                idx = i - sum(1 for k in self.seek_sel if k < i)
                self.seek_sel.append(i)
                self._call({"op": "select", "idx": idx})
                nb = self.st["battle"]
                if nb["input_state"] != 2 or nb["select_task"] != b["select_task"]:
                    self.seek_sel = []
            else:
                self._call({"op": "select", "idx": int(args[0])})
        elif verb == "confirm" and selecting and b["select_task"] in ("SCRY", "MEDITATE"):
            self._apply_pile_sel()
        elif verb == "confirm" and selecting and b["select_task"] in MULTI_TASKS:
            self._call({"op": "multiselect", "mask": sum(1 << k for k in self.hand_sel), "order": self.hand_sel})
            self.hand_sel = []
        elif verb == "confirm" and selecting and self.hand_sel:
            self._call({"op": "select", "idx": self.hand_sel[0]})
            self.hand_sel = []
        elif verb == "confirm" and not selecting:
            pass   # CM's grid confirm after a single pick: lightspeed applied the pick already
        elif verb == "skip" and selecting and b["select_task"] in ("DISCOVERY", "CODEX", "FOREIGN_INFLUENCE") \
                and ENGINE == "core":
            self._call({"op": "select", "idx": 3})   # core: select index 3 skips a potion's / Codex / Foreign Influence choice
        else:
            raise SimStop(f"adapter: {command!r} in battle (input_state {b['input_state']}, task {b['select_task']})")

    def _apply_pile_sel(self) -> None:
        order = self.pile_sel
        self.pile_sel = []
        self._call({"op": "multiselect", "mask": sum(1 << k for k in order if k < 10), "order": order})

    def _out_of_battle(self, verb: str, args: List[str], command: str) -> None:
        st = self.st
        scr = st["screen"]
        if verb == "potion":
            self._call({"op": "potion", "slot": int(args[1]), "discard": args[0] == "discard"})
            return
        if self.skip_clicks and verb == "choose" and args == ["0"]:
            self.skip_clicks -= 1      # a CM-only result page lightspeed does not have (EVENT_AFTER)
            if not self.skip_clicks:
                self.joust_gold = 0
            return
        if self.grid_ready and verb != "confirm" and scr == CARD_SELECT:
            self._apply_grid()     # no confirm came: the picks stand
            st, scr = self.st, self.st["screen"]
        empty_rewards = scr == REWARDS and not any(st["info"][k] for k in ("gold", "cards", "relics", "potions"))
        if self.pending_leave and verb == "choose" and args == ["0"] and self.card_screen is None                 and (scr == MAP or empty_rewards):
            self.pending_leave = self.event_rewards = False
            if empty_rewards:
                self._game(gbits(rtype=R_SKIP))   # lightspeed keeps an emptied event reward screen open
            return
        if scr == EVENT:
            self._event(verb, args, command)
        elif scr == REWARDS:
            self._rewards(verb, args, command)
        elif scr == CARD_SELECT:
            # lightspeed opens some events' grids at once (Bonfire): the intro pages arrive here
            if not (st["cur_room"] == "EVENT" and verb == "choose" and self._event_intro(int(args[0]))):
                self._grid(verb, args, command)
        elif scr == MAP:
            if verb == "choose":
                nxt = sorted(set(st["info"]["next_x"]))
                i = int(args[0])
                if not nxt:            # y == 14: the boss node is the only choice
                    self._game(gbits(0))
                elif i < len(nxt):
                    self._game(gbits(nxt[i]))
                else:
                    raise SimStop(f"adapter: map choice {i} of {nxt}")
            elif verb in ("proceed", "confirm", "skip", "leave"):
                pass   # leaving a finished screen (rest, chest, shop, rewards) that lightspeed already left
            else:
                raise SimStop(f"adapter: {command!r} on the map")
        elif scr == REST:
            valid = {a["bits"] & 0xFF for a in st["actions"]}
            opts = [o for o in REST_ORDER if o in valid]
            if verb == "proceed" and not opts:
                self._game(gbits(6))
                return
            if verb != "choose":
                raise SimStop(f"adapter: {command!r} at a rest site")
            self._game(gbits(opts[int(args[0])]))
            info = self.st["info"]
            if (self.st["screen"] == REWARDS and info["cards"] and not (info["gold"] or info["relics"] or info["potions"])
                    and st["cur_event"] not in EVENT_CARD_LIST):
                self.card_screen = 0   # Dream Catcher: the game opens the card reward screen directly
        elif scr == TREASURE:
            if verb == "choose":
                def matryoshka(s):
                    return next((r["data"] for r in s["relics"] if r["id"] == "Matryoshka"), 0)
                before = matryoshka(st)
                self._game(gbits(0))
                self._matryoshka_relic = None
                if self.st["screen"] == REWARDS and matryoshka(self.st) < before and self.st["info"]["relics"]:
                    self._matryoshka_relic = self.st["info"]["relics"][0]
            elif verb == "proceed":
                self._game(gbits(1))
            else:
                raise SimStop(f"adapter: {command!r} at a chest")
        elif scr == BOSS_RELIC:
            if verb == "choose" and self.pending_boss_chest_open():
                return
            if verb == "choose":
                if not 0 <= int(args[0]) < 3:   # CM lists the 3 relics only; leaving is "skip" / "proceed"
                    raise SimStop(f"adapter: {command!r} at boss relics")
                self._game(gbits(int(args[0])))
                if self.st["screen"] != BOSS_RELIC:
                    self._boss_chest_opened = False   # the relic left the chest (Calling Bell opens its rewards)
            elif verb == "skip" and not st["info"].get("boss_relic_taken"):
                pass   # CM skip returns to the open chest; its proceed (below) leaves
            elif verb == "proceed":
                self._game(gbits(3))   # the chest's proceed button after the pick or the skip
                self._boss_chest_opened = False
            else:
                raise SimStop(f"adapter: {command!r} at boss relics")
        elif scr == SHOP:
            self._shop(verb, args, command)
        else:
            raise SimStop(f"adapter: {command!r} on lightspeed screen {scr}")

    def pending_boss_chest_open(self) -> bool:
        # CM: the boss chest is a CHEST screen ("open") before BOSS_REWARD; lightspeed goes straight to the relics.
        if not getattr(self, "_boss_chest_opened", False):
            self._boss_chest_opened = True
            return True
        return False

    def _event_intro(self, i: int) -> bool:
        """Consume a CM-only intro page click (EVENT_INTRO); True when the click was one."""
        st = self.st
        visit = (st["floor"], st["cur_event"])
        if visit != self.event_visit:
            self.event_visit = visit
            self.event_clicks = EVENT_INTRO.get(st["cur_event"], 0)
        if not self.event_clicks:
            return False
        if i != 0:
            raise SimStop(f"adapter: choice {i} on {st['cur_event']}'s intro page")
        self.event_clicks -= 1
        return True

    def _event(self, verb: str, args: List[str], command: str) -> None:
        st = self.st
        if verb != "choose":
            raise SimStop(f"adapter: {command!r} in event {st['cur_event']}")
        i = int(args[0])
        if st["cur_event"] == "NEOW" and not self.neow_talked:
            self.neow_talked = True    # CM Neow "talk" button
            return
        if self._event_intro(i):
            return
        if self.deferred is not None:
            if i != 0:
                raise SimStop(f"adapter: choice {i} on {st['cur_event']}'s result page")
            self.deferred[1] -= 1
            if self.deferred[1] > 0:
                return
            i, self.deferred = self.deferred[0], None
        elif EVENT_DEFER.get((st["cur_event"], i)):
            self.deferred = [i, EVENT_DEFER[(st["cur_event"], i)]]
            return
        if st["cur_event"] == "Match and Keep":
            down = [p for p in st["info"]["match_down"] if p != self.match_first]
            if i >= len(down):
                raise SimStop(f"adapter: Match and Keep choice {i} of {down}")
            if self.match_first is None:
                self.match_first = down[i]
                return
            first, self.match_first = self.match_first, None
            self._game(gbits(first, down[i]))
            if self.st["screen"] != EVENT:
                self.pending_leave = True   # the game's "Leave" page after the fifth try
            return
        bits = st["info"]["valid_bits"]
        valid = [k for k in range(32) if bits >> k & 1]
        if i >= len(valid):
            raise SimStop(f"adapter: event {st['cur_event']} choice {i} of valid {valid}")
        self.skip_clicks = EVENT_AFTER.get((st["cur_event"], i), 0)
        gold = st["gold"]
        self._game(gbits(valid[i]))
        if st["cur_event"] == "The Joust":
            self.joust_gold = self.st["gold"] - (gold - 50)
        if self.st["in_battle"] and st["cur_event"] in EVENT_FIGHT_PAGE:
            self.fight_page = True
        if self.st["screen"] != EVENT:
            # an event whose last page's only option is the game's own "leave" (EVENT_LEAVE_PAGE) needs no extra click
            self.pending_leave = not ((st["cur_event"] in EVENT_LEAVE_PAGE and len(valid) == 1)
                                      or (st["cur_event"], i) in EVENT_OPTION_TO_MAP
                                      or (st["cur_event"] in EVENT_LAST_OPTION_TO_MAP and i == len(valid) - 1))
            # an option's own reward screen (no fight): proceeding returns to the event's "leave" page
            self.event_rewards = self.st["screen"] == REWARDS and st["cur_event"] not in EVENT_REWARDS_TO_MAP
            info = self.st["info"]
            if (self.st["screen"] == REWARDS and info["cards"] and not (info["gold"] or info["relics"] or info["potions"])
                    and st["cur_event"] not in EVENT_CARD_LIST):
                self.card_screen = 0   # the game opens the card reward screen directly (no reward list)
                self.event_card = True

    def _reward_list(self) -> List[tuple]:
        """Game reward order : gold, relics (+ sapphire key), emerald key, potions, cards. Colosseum adds
        the Nobs fight's rare and uncommon relic before its gold."""
        r = self.st["info"]
        # The vendor build appends stolen gold after the room's gold; the game (and core) list it first.
        golds = range(len(r["gold"]))
        out: List[tuple] = [("gold", k) for k in (reversed(golds) if ENGINE == "vendor" else golds)]
        first = self._matryoshka_relic if self.st["cur_room"] == "TREASURE" else None
        for i in range(len(r["relics"])):
            if r["relics"][i] == first:
                out.insert(0, ("relic", i))
                first = None
            else:
                out.append(("relic", i))
        if self.st["cur_room"] == "EVENT" and self.st["cur_event"] == "Colosseum":
            out = [x for x in out if x[0] == "relic"] + [x for x in out if x[0] == "gold"]
        if r["sapphire_key"]:
            out.append(("sapphire_key", 0))
        if r["emerald_key"]:
            out.append(("emerald_key", 0))
        out += [("potion", i) for i in range(len(r["potions"]))]
        out += [("card", i) for i in range(len(r["cards"]))]
        return out

    def _rewards(self, verb: str, args: List[str], command: str) -> None:
        if self.card_screen is not None:
            if verb == "choose":
                cards = self.st["info"]["cards"][self.card_screen]
                j = int(args[0])
                self._game(gbits(self.card_screen, 5 if j >= len(cards) else j, R_CARD))   # j past the cards: bowl
                self.card_screen = None
            elif verb == "skip":
                self.card_screen = None
                if self.event_card:   # an event's card choice: skipping closes it (the reward is gone)
                    self._game(gbits(rtype=R_SKIP))
            else:
                raise SimStop(f"adapter: {command!r} on a card reward")
            self.event_card = False
            return
        if verb == "proceed":
            self._game(gbits(rtype=R_SKIP))
            # after a fight the game goes from the reward screen straight to the map; an event option's rewards
            # return to the event's "leave" page (traces: Cursed Tome, Sensory Stone, Woman in Blue, Wheel of Change)
            self.pending_leave, self.event_rewards = self.event_rewards, False
            return
        if verb != "choose":
            raise SimStop(f"adapter: {command!r} on combat rewards")
        lst = self._reward_list()
        i = int(args[0])
        if i >= len(lst):
            raise SimStop(f"adapter: reward choice {i} of {lst}")
        kind, k = lst[i]
        if kind == "card":
            self.card_screen = k
        elif kind == "gold":
            self._game(gbits(k, rtype=R_GOLD))
        elif kind in ("sapphire_key", "emerald_key"):
            self._game(gbits(rtype=R_KEY))
        elif kind == "relic":
            self._game(gbits(k, rtype=R_RELIC))
        elif kind == "potion":
            sozu = any(r["id"] == "Sozu" for r in self.st["relics"])
            if "EMPTY_POTION_ID" not in self.st["potions"] and not sozu:
                return   # full slots: the game keeps the reward and does nothing
            self._game(gbits(k, rtype=R_POTION))

    def _grid(self, verb: str, args: List[str], command: str) -> None:
        info = self.st["info"]
        if verb == "choose":
            i = int(args[0])
            if i in self.grid_sel:
                self.grid_sel.remove(i)   # CM toggles a selected card off
                return
            self.grid_sel.append(i)
            self.grid_ready = len(self.grid_sel) >= info["count"]
            if self.grid_ready and not grid_confirms(info, self.st["cur_event"] if self.st["cur_room"] == "EVENT" else ""):
                self._apply_grid()
        elif verb == "confirm":
            if not self.grid_ready:
                raise SimStop(f"adapter: confirm with {len(self.grid_sel)} of {info['count']} cards picked")
            self._apply_grid()
        else:
            raise SimStop(f"adapter: {command!r} on a card select screen")

    def _apply_grid(self) -> None:
        # lightspeed removes each picked entry from toSelectCards: shift later indices.
        done: List[int] = []
        for k in self.grid_sel:
            self._game(gbits(k - sum(1 for d in done if d < k)))
            done.append(k)
        self.grid_sel = []
        self.grid_ready = False
        if self.st["cur_room"] == "EVENT" and self.st["screen"] != CARD_SELECT:
            # the game shows the event's "leave" page after its grid (Bonfire), except EVENT_GRID_TO_MAP
            self.pending_leave = self.st["cur_event"] not in EVENT_GRID_TO_MAP

    def _shop(self, verb: str, args: List[str], command: str) -> None:
        info, gold = self.st["info"], self.st["gold"]
        if not self.shop_open:
            if verb == "choose":
                self.shop_open = True        # SHOP_ROOM: open the shop screen (talk to the merchant)
            elif verb == "proceed":
                self._game(gbits(rtype=R_SKIP))
            else:
                raise SimStop(f"adapter: {command!r} in the shop room")
            return
        if self.purge_pending:
            if verb == "choose":
                self.grid_sel, self.grid_ready = [int(args[0])], True
            elif verb == "confirm" and self.grid_ready:
                self._game(gbits(rtype=R_CARD_REMOVE))
                self.purge_pending = False
                self._apply_grid()
            else:
                raise SimStop(f"adapter: {command!r} on the purge grid")
            return
        if verb == "leave":
            self.shop_open = False
            return
        if verb != "choose":
            raise SimStop(f"adapter: {command!r} on the shop screen")
        items: List[tuple] = []
        if 0 <= info["remove_cost"] <= gold:
            items.append(("purge", 0))
        items += [("card", i) for i, c in enumerate(info["cards"]) if 0 <= c["price"] <= gold]
        items += [("relic", i) for i, c in enumerate(info["relics"]) if 0 <= c["price"] <= gold]
        items += [("potion", i) for i, c in enumerate(info["potions"]) if 0 <= c["price"] <= gold]
        i = int(args[0])
        if i >= len(items):
            raise SimStop(f"adapter: shop choice {i} of {items}")
        kind, k = items[i]
        if kind == "purge":
            self.purge_pending = True   # the game takes the gold and removes the card on the grid's confirm
            return
        rt = {"card": R_CARD, "relic": R_RELIC, "potion": R_POTION}[kind]
        self._game(gbits(k, rtype=rt))
        if self.st["screen"] == REWARDS:
            self.shop_open = False   # Cauldron, Orrery: their rewards lead to the map; a later shop opens anew

    # ---------------------------------------------------------------- projection
    def _maw_bank(self) -> int:
        """Maw Bank's gold on entering a room (12 while not spent; Ectoplasm blocks it)."""
        rel = {r["id"]: r["data"] for r in self.st["relics"]}
        return 12 if rel.get("MawBank") and "Ectoplasm" not in rel else 0

    def _snapshot(self) -> dict:
        st = self.st
        snap: Dict[str, Any] = {"_proj": True}
        if "run" in self.sections:
            snap.update(in_game=True, floor=st["floor"], act=st["act"], hp=st["hp"] - self.pandora_hp[0], max_hp=st["max_hp"] - self.pandora_hp[1],
                        gold=st["gold"] - self.pandora_gold - self.joust_gold, deck=_cards(st["deck"][:len(st["deck"]) - self.pandora_hide]),
                        relics=[r["id"] for r in st["relics"]],
                        potions=["Potion Slot" if p == "EMPTY_POTION_ID" else p for p in st["potions"]])
            if (self._act3_victory() and not self.victory_room) or self.boss2_wait or self.act4_entry == "complete":
                snap["floor"] = st["floor"] - 1   # still on the boss floor until proceed (see step)
                snap["gold"] -= self._maw_bank()   # lightspeed entered the next room; the game does on proceed
            if self.act4_entry is not None:
                snap["act"] = 3
                snap["hp"] = st["hp_before_act_heal"]
            if self.true_victory:
                snap["floor"] = st["floor"] + 1    # TrueVictoryRoom                    # the game changes act on the Spire Heart's fourth click
        else:
            snap["in_game"] = True
        if st["in_battle"] and not self.boss2_wait:
            b = st["battle"]
            if "run" in self.sections:   # in combat the battle copy is current
                snap.update(hp=b["player"]["hp"], max_hp=b["player"]["max_hp"], gold=b["player"]["gold"],
                            potions=["Potion Slot" if p == "EMPTY_POTION_ID" else p for p in b["potions"]])
            if "combat" in self.sections and not self.fight_page:   # CM's "fight" page: no combat yet
                snap["combat"] = {
                    "player": [b["player"]["hp"], b["player"]["block"], b["player"]["energy"]],
                    "monsters": [[monster_id(m["id"]), m["hp"], m["max_hp"], m["block"]]
                                 for m in _game_order(b) if not m["gone"]],
                    "hand": _cards(b["hand"]), "draw": _cards(b["draw_pile"]), "discard": _cards(b["discard_pile"]),
                    "exhaust": _cards(b["exhaust_pile"])}
                if b.get("orbs"):   # orb slots in order (Defect; compared only when there are slots)
                    snap["combat"]["orbs"] = [list(o) for o in b["orbs"]]
                if b["input_state"] == 2 and b["select_task"] == "LIQUID_MEMORIES_POTION" and self.seek_sel:
                    # the game moves the picks together when the grid closes: show them still in the discard pile
                    n = len(self.seek_sel)
                    picked, snap["combat"]["hand"] = snap["combat"]["hand"][-n:], snap["combat"]["hand"][:-n]
                    for i, c in sorted(zip(self.seek_sel, picked)):
                        snap["combat"]["discard"].insert(i, c)
                if b["input_state"] == 2 and b["select_task"] in FILTERED_HAND_TASKS:
                    keep = [k for k in _eligible(b) if k not in self.hand_sel]
                    snap["combat"]["hand"] = [snap["combat"]["hand"][k] for k in keep]
                elif self.hand_sel and max(self.hand_sel) < len(b["hand"]):
                    # CM hand select before confirm: the picked cards sit in the screen's selection, not in the hand.
                    for k in sorted(self.hand_sel, reverse=True):
                        snap["combat"]["hand"].pop(k)
        streams = self._streams()
        if streams:
            rng = dict(st["rng"])
            if st["in_battle"]:
                rng.update({k: st["battle"]["rng"][k] for k in COMBAT_STREAMS})
            snap["rng"] = {k: rng[k] for k in streams}
        return snap

    def _streams(self) -> tuple:
        """Section "rng" = every compared stream; "rng:<name>" = that stream only."""
        out: List[str] = []
        for sec in self.sections:
            if sec == "rng":
                out += COMPARED_STREAMS
            elif sec.startswith("rng:"):
                out.append(sec[4:])
        return tuple(out)

    def project(self, snapshot: dict) -> Any:
        if snapshot.get("_proj"):
            out = dict(snapshot)
            out.pop("_proj")
            return out
        out: Dict[str, Any] = {}
        gs = snapshot.get("game_state")
        if not snapshot.get("in_game") or gs is None:
            return {"in_game": False}
        out["in_game"] = True
        if "run" in self.sections:
            out.update(floor=gs["floor"], act=gs["act"], hp=gs["current_hp"], max_hp=gs["max_hp"], gold=gs["gold"],
                       deck=_cards(gs["deck"]), relics=[r["id"] for r in gs["relics"]],
                       potions=[p["id"] for p in gs["potions"]])
        cs = gs.get("combat_state")
        if cs is not None and "combat" in self.sections:
            p = cs["player"]
            out["combat"] = {
                "player": [p["current_hp"], p["block"], p["energy"]],
                "monsters": [[m["id"], m["current_hp"], m["max_hp"], m["block"]]
                             for m in cs["monsters"] if not m["is_gone"]],
                "hand": _cards(cs["hand"]), "draw": _cards(cs["draw_pile"]), "discard": _cards(cs["discard_pile"]),
                "exhaust": _cards(cs["exhaust_pile"])}
            if p.get("orbs"):   # CM: an empty slot has no id (name "Orb Slot")
                out["combat"]["orbs"] = [[o.get("id", "Empty"), o["evoke_amount"], o["passive_amount"]]
                                         for o in p["orbs"]]
        streams = self._streams()
        if streams:
            rng = (snapshot.get("recorder") or {}).get("rng") or {}
            out["rng"] = {k: rng.get(k) for k in streams}
        return out
