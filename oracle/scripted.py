"""Simple deterministic scripted policies for truth traces.

A policy is ``policy(raw_state) -> command string`` (or ``None`` to stop).  They look only at the CommunicationMod state
(``available_commands``, ``game_state.screen_type`` / ``screen_state`` / ``choice_list`` and the combat hand) and keep no
randomness.  Runs use ``make_policy(name)``: the policy wrapped in a per-run ``RunMemory`` (shop visits and card-reward
skips per floor, to break two vanilla loops), whose only state is the run's own command history, so a trace is a pure
function of the game, the profile, the seed and the policy name.
CommunicationMod command syntax:
``play <1-based hand position> [monster index]``, ``choose <0-based index>``, ``end``, ``proceed``/``confirm``,
``skip``/``cancel``/``leave``/``return``, ``potion use <0-based slot> [monster index]``.

No-op potion picks (skipped by every policy): with every potion slot full, a potion pick changes nothing in vanilla
and the game sends no new state, stalling the run.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

Policy = Callable[[dict], Optional[str]]

CONFIRM_WORDS = ("confirm", "proceed")
CANCEL_WORDS = ("skip", "cancel", "leave", "return")
EMPTY_POTION_SLOT = "Potion Slot"

ATTACK_INTENTS = frozenset({"ATTACK", "ATTACK_BUFF", "ATTACK_DEBUFF", "ATTACK_DEFEND", "DEBUG"})

POWER_PRIORITY = ["Offering", "Demon Form", "Barricade", "Limit Break", "Inflame", "Metallicize", "Corruption",
                  "Dark Embrace", "Feel No Pain", "Juggernaut", "Evolve", "Rupture", "Brutality", "Combust",
                  "Fire Breathing",
                  "Wraith Form v2", "A Thousand Cuts", "After Image", "Envenom", "Noxious Fumes", "Footwork",
                  "Accuracy", "Infinite Blades", "Caltrops", "Tools of the Trade", "Well Laid Plans",
                  # Defect
                  "Echo Form", "Biased Cognition", "Defragment", "Electrodynamics", "Creative AI", "Buffer",
                  "Capacitor", "Loop", "Storm", "Static Discharge", "Heatsinks", "Machine Learning", "Self Repair",
                  "Hello World",
                  # Watcher
                  "DevaForm", "Devotion", "MentalFortress", "Adaptation", "LikeWater", "BattleHymn", "Establishment",
                  "Fasting2", "MasterReality", "Nirvana", "Study", "Wireheading", "Discipline"]
BLOCK_PRIORITY = ["Defend_R", "Shrug It Off", "Flame Barrier", "Iron Wave", "True Grit", "Impervious",
                  "Ghostly Armor", "Power Through", "Entrench", "Second Wind",
                  "Defend_G", "Survivor", "Backflip", "Dodge and Roll", "Deflect", "Cloak And Dagger", "Leg Sweep",
                  "Blur", "Escape Plan", "PiercingWail", "Malaise",
                  "Defend_B", "Glacier", "Coolheaded", "Leap", "Hologram", "Steam", "Stack", "Auto Shields",
                  "BootSequence", "Force Field", "Reinforced Body", "Genetic Algorithm", "Conserve Battery", "Chill",
                  "Zap", "Dualcast", "Darkness", "Chaos", "Fusion", "Tempest", "Rainbow", "Turbo", "Seek", "Skim",
                  "Multi-Cast",
                  "Defend_P", "Vigilance", "Halt", "Protect", "Sanctity", "SpiritShield", "ThirdEye", "Perseverance",
                  "EmptyBody", "Prostrate", "Swivel", "Evaluate", "DeceiveReality", "WreathOfFlame", "InnerPeace",
                  "EmptyMind", "Crescendo", "Pray", "Worship", "Collect", "ConjureBlade", "Indignation", "Meditate",
                  "Scrawl", "Alpha", "Vengeance", "WaveOfTheHand", "ClearTheMind", "DeusExMachina",
                  "Omniscience", "Wish", "ForeignInfluence", "Vault", "Judgement", "PathToVictory", "Unraveling"]
AOE_PRIORITY = ["Whirlwind", "Immolate", "Reaper", "Cleave", "Thunderclap",
                "Die Die Die", "Dagger Spray", "All Out Attack", "Crippling Poison", "Bouncing Flask",
                "Corpse Explosion",
                "Hyperbeam", "Thunder Strike", "Blizzard", "Doom and Gloom", "Sweeping Beam", "Rip and Tear",
                "Ragnarok", "Conclude", "Consecrate"]
ATTACK_PRIORITY = ["Uppercut", "Clothesline", "Carnage", "Heavy Blade", "Feed", "Headbutt", "Pommel Strike",
                   "Sword Boomerang", "Dropkick", "Twin Strike", "Wild Strike", "Perfected Strike", "Body Slam",
                   "Rampage", "Searing Blow", "Anger", "Clash", "Strike_R",
                   "Neutralize", "Catalyst", "Deadly Poison", "Bane", "Poisoned Stab", "Skewer", "Glass Knife",
                   "Predator", "Dash", "Heel Hook", "Sucker Punch", "Flying Knee", "Eviscerate", "Riddle With Holes",
                   "Finisher", "Choke", "Backstab", "Endless Agony", "Masterful Stab", "Unload", "Dagger Throw",
                   "Quick Slash", "Slice", "Underhanded Strike", "Flechettes", "Blade Dance", "Strike_G",
                   "Meteor Strike", "Core Surge", "All For One", "Sunder", "Melter", "Lockon", "Cold Snap",
                   "Ball Lightning", "Compile Driver", "Go for the Eyes", "Streamline", "Gash", "Beam Cell", "FTL",
                   "Scrape", "Barrage", "Rebound", "Strike_B",
                   "Brilliance", "LessonLearned", "Wallop", "CarveReality", "SandsOfTime", "Tantrum", "WheelKick",
                   "WindmillStrike", "TalkToTheHand", "BowlingBash", "CrushJoints", "CutThroughFate", "SashWhip",
                   "FollowUp", "FearNoEvil", "SignatureMove", "ReachHeaven", "Weave", "JustLucky", "FlyingSleeves",
                   "EmptyFist", "Eruption", "FlurryOfBlows", "Strike_P"]
WRATH_ENTRY = frozenset({"Eruption", "Tantrum", "Crescendo", "Indignation"})
WRATH_EXIT = ["EmptyBody", "Vigilance", "ClearTheMind", "EmptyMind", "EmptyFist", "Meditate", "InnerPeace"]
NEVER_PLAY = frozenset({"Blasphemy"})
CARD_TAKE_PRIORITY = POWER_PRIORITY + ["Shrug It Off", "Flame Barrier", "True Grit", "Impervious", "Ghostly Armor",
                                       "Power Through", "Entrench", "Second Wind", "Iron Wave"] + AOE_PRIORITY + \
                     ATTACK_PRIORITY  # card rewards / upgrades: take by priority, else skip
PURGE_PRIORITY = ["Strike_R", "Defend_R", "Strike_G", "Defend_G", "Strike_B", "Defend_B", "Strike_P", "Defend_P",
                  "AscendersBane", "CurseOfTheBell", "Clumsy", "Decay", "Doubt", "Injury",
                  "Normality", "Pain", "Parasite", "Regret", "Shame", "Writhe"]  # shop card removal, worst first


def _potion_slots_full(gs: dict) -> bool:
    return all(p.get("id") != EMPTY_POTION_SLOT for p in gs.get("potions") or [])


def _has_sozu(gs: dict) -> bool:
    return any(r.get("id") == "Sozu" for r in gs.get("relics") or [])


def _shop_choice_kinds(gs: dict) -> List[str]:
    """Kind ("purge"/"card"/"relic"/"potion") of each shop choice, in ``choice_list`` order
    (purge first when affordable, then affordable cards, relics,
    potions)."""
    ss = gs.get("screen_state") or {}
    gold = gs.get("gold", 0)
    kinds: List[str] = []
    if ss.get("purge_available") and gold >= ss.get("purge_cost", 0):
        kinds.append("purge")
    for c in ss.get("cards") or []:
        if c.get("price", 0) <= gold:
            kinds.append("card")
    for r in ss.get("relics") or []:
        if r.get("price", 0) <= gold:
            kinds.append("relic")
    for p in ss.get("potions") or []:
        if p.get("price", 0) <= gold:
            kinds.append("potion")
    return kinds


def useful_choice_indices(state: dict) -> List[int]:
    """Indices into ``game_state.choice_list`` whose choice changes game state.

    A potion pick is a no-op when every potion slot is full (combat reward and shop) or the player holds Sozu
    (shop only); the game then sends no new state and the run stalls.  Screens where no no-op is possible (and any
    unknown or shape-mismatched screen) return every index, so a real choice is never skipped.
    """
    gs = state.get("game_state") or {}
    choices = gs.get("choice_list") or []
    if not choices:
        return []
    screen = gs.get("screen_type")
    if screen == "COMBAT_REWARD":
        rewards = (gs.get("screen_state") or {}).get("rewards") or []
        if len(rewards) != len(choices):
            return list(range(len(choices)))
        if not _potion_slots_full(gs):
            return list(range(len(choices)))
        return [i for i, r in enumerate(rewards) if r.get("reward_type") != "POTION"]
    if screen == "SHOP_SCREEN":
        kinds = _shop_choice_kinds(gs)
        if len(kinds) != len(choices):
            return list(range(len(choices)))
        potion_noop = _potion_slots_full(gs) or _has_sozu(gs)
        return [i for i, kind in enumerate(kinds) if kind != "potion" or not potion_noop]
    if screen == "GRID":
        # A multi-card grid (Empty Cage: 2 purges) keeps its picks in selected_cards; choosing a picked card again
        # unselects it, so a policy that repeats its first pick toggles forever.
        ss = gs.get("screen_state") or {}
        cards = ss.get("cards") or []
        picked = {c.get("uuid") for c in ss.get("selected_cards") or []}
        if len(cards) != len(choices) or not picked:
            return list(range(len(choices)))
        return [i for i, c in enumerate(cards) if c.get("uuid") not in picked]
    return list(range(len(choices)))


def _first_non_combat(state: dict) -> Optional[str]:
    """First legal option: first useful choice, else proceed/confirm, else end turn, else cancel/skip.

    Useful choices skip no-op potion picks (full potion slots / Sozu) that would otherwise stall the run; when no
    useful choice remains, falls back to proceed/confirm/leave."""
    cmds = state.get("available_commands", [])
    if "choose" in cmds:
        useful = useful_choice_indices(state)
        if useful:
            return f"choose {useful[0]}"
    for w in CONFIRM_WORDS:
        if w in cmds:
            return w
    if "end" in cmds:
        return "end"
    for w in CANCEL_WORDS:
        if w in cmds:
            return w
    return None


def always_first(state: dict) -> Optional[str]:
    """First legal option: first useful choice, else proceed/confirm, else end turn, else cancel/skip."""
    return _first_non_combat(state)


def play_first_else_end(state: dict) -> Optional[str]:
    """In combat: play the first playable card (first living monster as target when needed), else end turn.
    Everywhere else: same as ``always_first``."""
    cmds = state.get("available_commands", [])
    gs = state.get("game_state") or {}
    cs = gs.get("combat_state")
    if "play" in cmds and cs:
        monsters = cs.get("monsters", [])
        target = next((i for i, m in enumerate(monsters) if not m.get("is_gone") and not m.get("half_dead")), 0)
        energy = cs["player"]["energy"]
        for i, c in enumerate(cs.get("hand", [])):
            if c.get("is_playable") and (c.get("cost", 0) <= energy):
                return f"play {i + 1}" + (f" {target}" if c.get("has_target") else "")
        return "end" if "end" in cmds else None
    return _first_non_combat(state)


def _h(*xs) -> int:
    """Small deterministic mix of visible state numbers (no Python hash(): it is salted per process)."""
    v = 0x9E3779B1
    for x in xs:
        v = ((v ^ (int(x) & 0xFFFFFFFF)) * 0x01000193) & 0xFFFFFFFF
    return v


def varied(state: dict) -> Optional[str]:
    """Deterministic but spread-out choices for coverage: options picked by a mix of floor, HP, gold, energy, hand
    size and deck size; drinks a usable potion on some turns; otherwise like ``play_first_else_end``."""
    cmds = state.get("available_commands", [])
    gs = state.get("game_state") or {}
    key = (gs.get("floor", 0), gs.get("current_hp", 0), gs.get("gold", 0), len(gs.get("deck", [])))
    cs = gs.get("combat_state")
    if cs and ("play" in cmds or "end" in cmds):
        monsters = cs.get("monsters", [])
        alive = [i for i, m in enumerate(monsters) if not m.get("is_gone") and not m.get("half_dead")] or [0]
        p = cs["player"]
        hand = cs.get("hand", [])
        mix = _h(*key, p["energy"], len(hand), cs.get("turn", 0))
        target = alive[mix % len(alive)]
        if "potion" in cmds and mix % 5 == 0:
            for slot, pot in enumerate(gs.get("potions", [])):
                if pot.get("can_use"):
                    return f"potion use {slot}" + (f" {target}" if pot.get("requires_target") else "")
        playable = [i for i, c in enumerate(hand) if c.get("is_playable") and c.get("cost", 0) <= p["energy"]]
        if "play" in cmds and playable:
            i = playable[mix % len(playable)]
            return f"play {i + 1}" + (f" {target}" if hand[i].get("has_target") else "")
        return "end" if "end" in cmds else None
    if "choose" in cmds:
        useful = useful_choice_indices(state)
        if useful:
            return f"choose {useful[_h(*key) % len(useful)]}"
    return _first_non_combat(state)


def _alive_monsters(monsters: list) -> List[int]:
    return [i for i, m in enumerate(monsters) if not m.get("is_gone") and not m.get("half_dead")]


def _weakest_target(monsters: list, alive: List[int]) -> Optional[int]:
    return min(alive, key=lambda i: (monsters[i].get("current_hp", 0), i)) if alive else None


def _playable_indices(hand: list, energy: int) -> List[int]:
    """Hand indices that respect ``is_playable`` and energy (negative cost = X cost: spends all energy)."""
    out = []
    for i, c in enumerate(hand):
        cost = c.get("cost", 0)
        if c.get("is_playable") and (cost < 0 or cost <= energy):
            out.append(i)
    return out


def _first_by_id(cards: list, indices: List[int], ids: List[str]) -> Optional[int]:
    """First index in ``indices`` whose card id comes earliest in ``ids`` (ids are priority order)."""
    for want in ids:
        for i in indices:
            if cards[i].get("id") == want:
                return i
    return None


def _incoming_damage(monsters: list, alive: List[int]) -> int:
    return sum(max(0, monsters[i].get("move_adjusted_damage") or 0) * max(1, monsters[i].get("move_hits") or 1)
               for i in alive if monsters[i].get("intent") in ATTACK_INTENTS)


def _wrath_filter(hand: list, playable: List[int], energy: int, stance: Optional[str]) -> Tuple[List[int], Optional[int]]:
    """(playable without Blasphemy and without unsafe Wrath entries, the Wrath exit to play now or None)."""
    def cost(i):
        c = hand[i].get("cost", 0)
        return energy if c < 0 else c
    playable = [i for i in playable if hand[i].get("id") not in NEVER_PLAY]
    exits = [i for i in playable if hand[i].get("id") in WRATH_EXIT]
    if stance == "Wrath":
        if not exits:
            return playable, None
        ex = min(exits, key=lambda i: (cost(i), WRATH_EXIT.index(hand[i].get("id")), i))
        keep = [i for i in playable if i == ex or (i not in exits and cost(i) <= energy - cost(ex))]
        keep = [i for i in keep if hand[i].get("id") not in WRATH_ENTRY or i == ex]
        return keep, (ex if keep == [ex] else None)
    out = []
    for i in playable:
        if hand[i].get("id") in WRATH_ENTRY:
            left = energy - cost(i)
            if not any(j != i and cost(j) <= left for j in exits):
                continue
        out.append(i)
    return out, None


def _strong_combat(gs: dict, cs: dict, cmds: list, stance: Optional[str] = None) -> Optional[str]:
    player = cs.get("player") or {}
    hand = cs.get("hand") or []
    monsters = cs.get("monsters") or []
    alive = _alive_monsters(monsters)
    energy = player.get("energy", 0)
    hp = gs.get("current_hp", 1)
    max_hp = max(gs.get("max_hp", 1), 1)

    def play(idx: int) -> str:
        if hand[idx].get("has_target"):
            t = _weakest_target(monsters, alive)
            if t is not None:
                return f"play {idx + 1} {t}"
        return f"play {idx + 1}"

    # Potions in elite/boss fights or when HP < 40% (target a living monster when the potion requires one).
    if "potion" in cmds and (gs.get("room_type") in ("MonsterRoomElite", "MonsterRoomBoss")
                             or hp * 5 < max_hp * 2):
        target = _weakest_target(monsters, alive)
        for slot, pot in enumerate(gs.get("potions") or []):
            if not pot.get("can_use"):
                continue
            if pot.get("requires_target"):
                if target is not None:
                    return f"potion use {slot} {target}"
                continue
            return f"potion use {slot}"

    if "play" not in cmds or not alive:
        return "end" if "end" in cmds else None
    incoming = _incoming_damage(monsters, alive)
    block = player.get("block", 0)
    playable, wrath_exit = _wrath_filter(hand, _playable_indices(hand, energy), energy, stance)
    if wrath_exit is not None:
        return play(wrath_exit)
    owned_powers = {p.get("id") for p in player.get("powers") or []}
    # Powers first; never duplicate one we already carry, and no Offering (self-damage) at low HP.
    for want in POWER_PRIORITY:
        if want in owned_powers or (want == "Offering" and hp * 5 < max_hp * 2):
            continue
        idx = _first_by_id(hand, playable, [want])
        if idx is not None:
            return play(idx)
    skills_punished = any(p.get("id") == "Anger" for i in alive for p in monsters[i].get("powers") or [])
    if skills_punished:
        playable = [i for i in playable if hand[i].get("type") != "SKILL"]
    if incoming > block and not skills_punished:
        idx = _first_by_id(hand, playable, BLOCK_PRIORITY)
        if idx is not None:
            return play(idx)
    target = _weakest_target(monsters, alive)
    if target is not None and not any(p.get("id") == "Vulnerable"
                                      for p in monsters[target].get("powers") or []):
        idx = _first_by_id(hand, playable, ["Bash"])
        if idx is not None:
            return play(idx)
    if len(alive) >= 2:
        idx = _first_by_id(hand, playable, AOE_PRIORITY)
        if idx is not None:
            return play(idx)
    idx = _first_by_id(hand, playable, ATTACK_PRIORITY)
    if idx is not None:
        return play(idx)
    for i in playable:  # any playable attack outside the priority lists
        if hand[i].get("type") == "ATTACK":
            return play(i)
    if stance == "Wrath":  # nothing else to do: leave Wrath before ending the turn
        idx = _first_by_id(hand, playable, WRATH_EXIT)
        if idx is not None:
            return play(idx)
    return "end" if "end" in cmds else None


def _strong_card_reward(gs: dict, cmds: list) -> Optional[str]:
    ss = gs.get("screen_state") or {}
    cards = ss.get("cards") or []
    choices = gs.get("choice_list") or []
    idx = _first_by_id(cards, list(range(min(len(cards), len(choices)))), CARD_TAKE_PRIORITY)
    if idx is not None:
        return f"choose {idx}"
    for w in ("skip",) + CANCEL_WORDS:  # no deck bloat: skip when nothing worth taking
        if w in cmds:
            return w
    if ss.get("bowl_available") and len(choices) > len(cards):
        return f"choose {len(cards)}"  # singing bowl entry is appended after the cards
    return f"choose 0" if choices else None


def _keys(state: dict) -> dict:
    return ((state.get("recorder") or {}).get("keys")) or {}


def _emerald_route(gs: dict, nodes: list, target: Optional[dict]) -> List[int]:
    """Indices of ``next_nodes`` from which the burning elite (``target``) can still be reached via the map's
    children links."""
    if not target:
        return []
    children = {(n.get("x"), n.get("y")): [(c.get("x"), c.get("y")) for c in n.get("children") or []]
                for n in gs.get("map") or []}
    goal = (target.get("x"), target.get("y"))
    out = []
    for i, n in enumerate(nodes):
        todo, seen = [(n.get("x"), n.get("y"))], set()
        while todo:
            xy = todo.pop()
            if xy == goal:
                out.append(i)
                break
            if xy in seen:
                continue
            seen.add(xy)
            todo.extend(children.get(xy, []))
    return out


def _strong_map(gs: dict, cmds: list, emerald_node: Optional[dict] = None) -> Optional[str]:
    ss = gs.get("screen_state") or {}
    nodes = ss.get("next_nodes") or []
    if not nodes or "choose" not in cmds:
        return None
    if ss.get("boss_available"):
        return "choose 0"
    hp = gs.get("current_hp", 1)
    max_hp = max(gs.get("max_hp", 1), 1)
    if hp * 2 < max_hp:
        order = ("R", "$", "M", "?", "T", "E")
    elif hp * 5 < max_hp * 3:
        order = ("M", "?", "T", "R", "$", "E")  # below 60%: avoid elites
    else:
        order = ("M", "E", "?", "T", "R", "$")
    rank = {s: i for i, s in enumerate(order)}
    route = _emerald_route(gs, nodes, emerald_node)  # act 4: every path goes through the burning elite until taken
    pool = route or list(range(len(nodes)))
    best = min(pool, key=lambda i: (rank.get(nodes[i].get("symbol"), 99), i))
    return f"choose {best}"


def _strong_rest(gs: dict, cmds: list) -> Optional[str]:
    ss = gs.get("screen_state") or {}
    options = ss.get("rest_options") or []
    if options and "choose" in cmds:
        hp = gs.get("current_hp", 1)
        max_hp = max(gs.get("max_hp", 1), 1)
        want = "rest" if hp * 2 < max_hp else "smith"
        for word in ("recall", want, "rest", "smith"):  # rest_options aligns 1:1 with choice_list
            if word in options:
                return f"choose {options.index(word)}"
    return None


def _strong_grid(gs: dict, cmds: list) -> Optional[str]:
    ss = gs.get("screen_state") or {}
    if ss.get("confirm_up"):
        return "confirm" if "confirm" in cmds else None
    cards = ss.get("cards") or []
    choices = gs.get("choice_list") or []
    if cards and ss.get("any_number") and gs.get("combat_state"):
        picked = {c.get("uuid") for c in ss.get("selected_cards") or []}
        junk = [i for i, c in enumerate(cards) if i < len(choices) and c.get("uuid") not in picked
                and c.get("type") in ("STATUS", "CURSE")]
        if junk and "choose" in cmds:
            return f"choose {junk[0]}"
        return "confirm" if "confirm" in cmds else None
    if cards and "choose" in cmds:
        ids = CARD_TAKE_PRIORITY if ss.get("for_upgrade") else PURGE_PRIORITY  # purge / transform: junk first
        open_idx = [i for i in useful_choice_indices({"game_state": gs}) if i < len(cards)]  # skip picked cards
        if not open_idx:
            return None
        idx = _first_by_id(cards, open_idx, ids)
        return f"choose {idx if idx is not None else open_idx[0]}"
    return None


def _strong_shop(gs: dict, cmds: list) -> Optional[str]:
    ss = gs.get("screen_state") or {}
    gold = gs.get("gold", 0)
    if ("choose" in cmds and ss.get("purge_available") and gold >= ss.get("purge_cost", 0)
            and any(c.get("id") in PURGE_PRIORITY for c in gs.get("deck") or [])):
        return "choose 0"
    for w in CANCEL_WORDS:  # otherwise leave the shop
        if w in cmds:
            return w
    return None


def strong(state: dict) -> Optional[str]:
    """Deterministic heuristic Ironclad policy built for deep runs (acts 2-4) at A0/A20.

    Pure function of the CommunicationMod state (no random, no hash(), no clock): the same state always yields the
    same command, and every in-game screen yields some command so runs never stall.  Combat: powers first, block
    when the incoming attack beats our block, then attacks (Bash for Vulnerable, AOE when outnumbered, weakest
    target).  Rewards: take priority cards only, else skip.  Rest when HP < 50%, else smith.  Map: rest/shop when
    low, no elites below 60% HP.  Shops: buy purge when it cleans the deck, else leave; every other screen takes the
    first safe choice.
    """
    cmds = state.get("available_commands", [])
    gs = state.get("game_state") or {}
    if not gs:
        return None
    cs = gs.get("combat_state")
    if cs and ("play" in cmds or "end" in cmds):
        cmd = _strong_combat(gs, cs, cmds, (state.get("recorder") or {}).get("stance"))
        if cmd is not None:
            return cmd
    screen = gs.get("screen_type")
    cmd = None
    if screen == "COMBAT_REWARD":
        useful = useful_choice_indices(state)
        rewards = (gs.get("screen_state") or {}).get("rewards") or []
        keyed = [i for i in useful if i < len(rewards) and rewards[i].get("reward_type") == "SAPPHIRE_KEY"]
        if (keyed or useful) and "choose" in cmds:
            cmd = f"choose {(keyed or useful)[0]}"
    elif screen == "CARD_REWARD":
        cmd = _strong_card_reward(gs, cmds)
    elif screen == "MAP":
        emerald = None if _keys(state).get("emerald") else (state.get("recorder") or {}).get("emerald_node")
        cmd = _strong_map(gs, cmds, emerald)
    elif screen == "REST":
        cmd = _strong_rest(gs, cmds)
    elif screen == "GRID":
        cmd = _strong_grid(gs, cmds)
    elif screen == "SHOP_SCREEN":
        cmd = _strong_shop(gs, cmds)
    elif screen in ("EVENT", "CHEST", "BOSS_REWARD", "SHOP_ROOM", "HAND_SELECT") and "choose" in cmds:
        useful = useful_choice_indices(state)
        if useful:
            cmd = f"choose {useful[0]}"
    if cmd is not None:
        return cmd
    fallback = _first_non_combat(state)
    if fallback is not None:
        return fallback
    return "wait" if "wait" in cmds else None


HEAL_COMMAND = "rec_heal"
HEAL_MAX_TURN = 60
HEAL_MAX_TURN_ACT4 = 80


def strong_heal(state: dict) -> Optional[str]:
    """``strong`` plus the recorded heal cheat: in combat, on our move, heal to full when HP minus the
    unblocked incoming attack would be below half. Lets deterministic runs reach acts 2-4 at A0 and A20; the sim replays the same debug action."""
    cmds = state.get("available_commands", [])
    gs = state.get("game_state") or {}
    cs = gs.get("combat_state")
    if cs and ("play" in cmds or "end" in cmds):
        monsters = cs.get("monsters") or []
        alive = _alive_monsters(monsters)
        unblocked = max(0, _incoming_damage(monsters, alive) - (cs.get("player") or {}).get("block", 0))
        hp, max_hp = gs.get("current_hp", 0), max(gs.get("max_hp", 1), 1)
        cap = HEAL_MAX_TURN_ACT4 if gs.get("act", 1) >= 4 else HEAL_MAX_TURN
        if (hp - unblocked) * 2 < max_hp and hp < max_hp and cs.get("turn", 0) <= cap:
            return HEAL_COMMAND
    return strong(state)


STRENGTH_COMMAND = "rec_strength"
STRENGTH_AMOUNT = 100


def strong_heal_str(state: dict) -> Optional[str]:
    """``strong_heal`` plus the recorded Strength cheat: on turn 1 of every
    fight in acts 1-3, +100 Strength once. Act 4 fights stay unchanged (Surrounded facing, the Heart's Invincible
    cap are what those runs are for)."""
    cmds = state.get("available_commands", [])
    gs = state.get("game_state") or {}
    cs = gs.get("combat_state")
    if cs and ("play" in cmds or "end" in cmds) and cs.get("turn") == 1 and gs.get("act", 1) <= 3:
        powers = (cs.get("player") or {}).get("powers") or []
        if sum(p.get("amount", 0) for p in powers if p.get("id") == "Strength") < STRENGTH_AMOUNT:
            return STRENGTH_COMMAND
    return strong_heal(state)


class RunMemory:
    """Per-run memory around a policy, so loops that a pure state -> command function cannot see do not eat the run.

    Two vanilla loops: leaving a shop returns to the shop room, whose only choice re-opens the
    shop; skipping a card reward returns to the combat reward screen, which
    still lists the card reward. The memory is the run's own command history (floor of each shop visit and card
    skip), so a trace stays a pure function of game, profile, seed and policy name.
    """

    def __init__(self, base: Policy):
        self.base = base
        self.shop_floors: set = set()
        self.card_skip_floors: set = set()

    def __call__(self, state: dict) -> Optional[str]:
        cmds = state.get("available_commands", [])
        gs = state.get("game_state") or {}
        floor = gs.get("floor")
        screen = gs.get("screen_type")
        if screen == "SHOP_ROOM" and floor in self.shop_floors and "proceed" in cmds:
            return "proceed"
        if screen == "COMBAT_REWARD" and floor in self.card_skip_floors and "choose" in cmds:
            rewards = (gs.get("screen_state") or {}).get("rewards") or []
            useful = useful_choice_indices(state)
            if len(rewards) == len(gs.get("choice_list") or []):
                left = [i for i in useful if rewards[i].get("reward_type") != "CARD"]
                if left:
                    return f"choose {left[0]}"
                if "proceed" in cmds:
                    return "proceed"
        cmd = self.base(state)
        if screen == "SHOP_ROOM" and cmd and cmd.startswith("choose"):
            self.shop_floors.add(floor)
        if screen == "CARD_REWARD" and cmd in ("skip",) + CANCEL_WORDS:
            self.card_skip_floors.add(floor)
        return cmd


def make_policy(name: str) -> Policy:
    """A fresh policy for one run: ``POLICIES[name]`` wrapped in its own ``RunMemory``."""
    return RunMemory(POLICIES[name])


POLICIES: Dict[str, Policy] = {
    "varied": varied,
    "always_first": always_first,
    "play_first_else_end": play_first_else_end,
    "strong": strong,
    "strong_heal": strong_heal,
    "strong_heal_str": strong_heal_str,
}
