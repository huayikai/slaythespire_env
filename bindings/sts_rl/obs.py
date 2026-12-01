"""Readable views of an observation and of actions (debugging, logs, replays). Pure Python over the native name tables;
the layout is the one in sim/include/env/Env.h (OBS_LAYOUT), the field meanings the ones in Env::observe()."""
from typing import Optional

import numpy as np

from . import native

L = native.OBS_LAYOUT
N = native


def _name(table, v) -> str:
    """Observation ids are raw enum value + 1 (0 = empty)."""
    i = int(v) - 1
    return table[i] if 0 <= i < len(table) else "?"


def _block(obs, name):
    off, rows, width = L[name]
    return np.asarray(obs[off:off + rows * width]).reshape(rows, width)


def _card(row) -> Optional[str]:
    return None if row[0] == 0 else _name(N.CARD_NAMES, row[0]) + ("+" if row[1] else "")


def decode(obs) -> dict:
    """The observation as a nested dict of names and numbers (only what is on screen)."""
    g = _block(obs, "global")[0]
    battle = bool(g[7])
    c = _block(obs, "class")[0]
    out = {
        "character": _name(N.CHARACTERS, c[0]),
        "hp": int(g[0]), "max_hp": int(g[1]), "gold": int(g[2]), "floor": int(g[3]), "act": int(g[4]),
        "ascension": int(g[5]), "screen": N.SCREEN_NAMES[int(g[6])] if int(g[6]) < len(N.SCREEN_NAMES) else "?",
        "room": _name(N.ROOM_NAMES, g[8]), "event": _name(N.EVENT_NAMES, g[9]) if g[9] else None,
        "map_pos": (int(g[10]), int(g[11])), "keys": {"ruby": bool(g[12]), "emerald": bool(g[13]), "sapphire": bool(g[14])},
        "boss": _name(N.ENCOUNTER_NAMES, g[15]),
        "potions": [_name(N.POTION_NAMES, p) if p else None for p in g[17:17 + int(g[16])]],
        "outcome": int(g[31]),
        "relics": [_name(N.RELIC_NAMES, r[0]) for r in _block(obs, "relics") if r[0]],
        "deck": [c for c in (_card(r) for r in _block(obs, "deck")) if c],
    }
    choices = []
    shop = out["screen"] == "SHOP"
    for i, q in enumerate(_block(obs, "choices")):
        if q[0] == 0:
            continue
        kind = N.CHOICE_KINDS[int(q[0])]
        choice = {"index": i, "kind": kind, "valid": bool(q[5]), "what": _choice_text(kind, q, shop)}
        if kind == "EVENT_OPTION":
            gold, hp, max_hp, card, upgraded, potion, relic = q[N.CHOICE_EVENT:]
            choice["offer"] = {
                "gold": int(gold), "hp": int(hp), "max_hp": int(max_hp),
                "lose_card": _card((card, upgraded)), "card_misc": int(q[4]),
                "lose_potion": _name(N.POTION_NAMES, potion) if potion else None,
                "lose_relic": _name(N.RELIC_NAMES, relic) if relic else None,
            }
        choices.append(choice)
    out["choices"] = choices
    if battle:
        p = _block(obs, "player")[0]
        nb = N.N_PLAYER_BASE
        out["player"] = {
            "hp": int(p[0]), "max_hp": int(p[1]), "block": int(p[2]), "energy": int(p[3]), "turn": int(p[4]),
            "energy_per_turn": int(p[8]), "cards_played": int(p[9]),
            "attacks_played": int(p[10]), "cards_discarded": int(p[11]),
            "skills_played": int(p[12]), "orange_pellets_mask": int(p[13]),
            "last_targeted_monster": int(p[14]),
            "status": {N.PLAYER_STATUS_NAMES[i]: int(p[nb + i]) for i in range(1, len(p) - nb) if p[nb + i]},
        }
        mons = []
        mb = N.MONSTER_BASE
        for slot, q in enumerate(_block(obs, "monsters")):
            if q[0] == 0:
                continue
            m = {"slot": slot, "name": _name(N.MONSTER_NAMES, q[0]), "hp": int(q[1]), "max_hp": int(q[2]),
                 "block": int(q[3]), "dead": bool(q[4]), "intent": _name(N.INTENT_NAMES, q[7]) if q[7] else None}
            if q[9]:
                m["damage"] = f"{int(q[8])}x{int(q[9])}" if q[9] > 1 else str(int(q[8]))
            if int(q[10]) > 0 and int(q[10]) < len(N.CRITIC_MOVE_NAMES):
                m["prev_move"] = N.CRITIC_MOVE_NAMES[int(q[10])]
            if int(q[11]):
                m["misc_info"] = int(q[11])
            m["status"] = {N.MONSTER_STATUS_NAMES[k]: int(q[mb + k]) for k in range(len(q) - mb) if q[mb + k]}
            mons.append(m)
        out["monsters"] = mons
        out["hand"] = [{"card": _card(q), "cost": int(q[2]), "playable": bool(q[3]), "target": bool(q[4]),
                        "retain": bool(c[N.CLASS_RETAIN + h]), "card_misc": int(q[6])}
                       for h, q in enumerate(_block(obs, "hand")) if q[0]]
        out["stance"] = N.STANCE_NAMES[int(c[1])] if int(c[1]) < len(N.STANCE_NAMES) else "?"
        orbs = c[N.CLASS_ORBS:N.CLASS_ORBS + N.MAX_ORBS * N.ORB_W].reshape(N.MAX_ORBS, N.ORB_W)
        out["orbs"] = [{"orb": _name(N.ORB_NAMES, o[0]),
                        "passive": int(o[1]), "evoke": int(o[2])} for o in orbs[:int(c[2])]]
        defect = dict(zip(("storm", "heatsinks", "machine_learning", "self_repair", "lightning_channeled",
                           "frost_channeled"), (int(x) for x in c[N.CLASS_DEFECT:N.CLASS_DEFECT + 6])))
        if any(defect.values()):
            out["defect"] = defect
        for pile in ("draw", "discard", "exhaust"):
            out[pile] = [c for c in (_card(r) for r in _block(obs, pile)) if c]
    return out


def _choice_text(kind, q, shop=False) -> str:
    if kind == "CARD":
        s = _name(N.CARD_NAMES, q[1]) + ("+" if q[2] else "")
        return s + (f" ({int(q[3])}g)" if shop else "")
    if kind in ("RELIC", "POTION"):
        s = _name(N.RELIC_NAMES if kind == "RELIC" else N.POTION_NAMES, q[1])
        return s + (f" ({int(q[3])}g)" if q[3] else "")
    if kind == "GOLD":
        return f"{int(q[1])} gold"
    if kind == "SINGING_BOWL":
        return f"+2 max hp, for card reward {int(q[3])}"
    if kind == "MAP_NODE":
        return f"x={int(q[1])} {_name(N.ROOM_NAMES, q[2])}"
    if kind == "CARD_REMOVE":
        return f"remove a card ({int(q[3])}g)"
    if kind == "KEY":
        return "emerald key" if q[1] == 1 else "sapphire key"
    if kind == "MATCH_CARD":
        return ("face down" if q[2] else "taken") + ("" if q[1] <= 0 else f" seen {_name(N.CARD_NAMES, q[1])}")
    if kind in ("EVENT_OPTION", "REST_OPTION"):
        return f"option {int(q[1])}"
    if kind == "NEOW_OPTION":
        return f"reward {int(q[1]) - 1} / drawback {int(q[2]) - 1}"
    return kind.lower()


def describe_action(obs, action: int) -> str:
    """One action as text, read against the observation it was taken in."""
    a = int(action)
    if a == N.ACT_END_TURN:
        return "end turn"
    if a == N.ACT_CONFIRM:
        return "confirm selection"
    if N.ACT_PLAY <= a < N.ACT_POTION:
        h, t = divmod(a - N.ACT_PLAY, 5)
        hand = _block(obs, "hand")
        card = _card(hand[h]) if h < len(hand) else None
        tgt = ""
        if hand[h][4]:
            m = _block(obs, "monsters")[t]
            tgt = f" -> {_name(N.MONSTER_NAMES, m[0])}[{t}]"
        return f"play {card}{tgt}"
    if N.ACT_POTION <= a < N.ACT_DISCARD:
        s, t = divmod(a - N.ACT_POTION, 5)
        g = _block(obs, "global")[0]
        return f"drink {_name(N.POTION_NAMES, g[17 + s])}" + (f" -> target {t}" if t else "")
    if N.ACT_DISCARD <= a < N.ACT_END_TURN:
        s = a - N.ACT_DISCARD
        return f"discard potion {_name(N.POTION_NAMES, _block(obs, 'global')[0][17 + s])}"
    i = a - N.ACT_CHOOSE
    q = _block(obs, "choices")[i]
    if q[0] == 0:
        return f"choose {i}"
    kind = N.CHOICE_KINDS[int(q[0])]
    shop = N.SCREEN_NAMES[int(_block(obs, "global")[0][6])] == "SHOP"
    return f"choose {i}: {kind.lower()} {_choice_text(kind, q, shop)}"


def render(obs, mask=None) -> str:
    """A compact multi-line text view of the screen (what a player would see)."""
    d = decode(obs)
    lines = [f"{d['character'].lower()} A{d['ascension']} act {d['act']} floor {d['floor']}  {d['screen']}  hp {d['hp']}/{d['max_hp']}  "
             f"gold {d['gold']}  room {d['room']}" + (f"  event {d['event']}" if d["event"] else "")]
    lines.append("potions: " + ", ".join(p or "-" for p in d["potions"]))
    lines.append(f"relics ({len(d['relics'])}): " + ", ".join(d["relics"]))
    lines.append(f"deck ({len(d['deck'])}): " + ", ".join(d["deck"]))
    if "player" in d:
        p = d["player"]
        lines.append(f"turn {p['turn']}  energy {p['energy']}  block {p['block']}  " +
                     ("" if d["stance"] == "NEUTRAL" else f"stance {d['stance'].lower()}  ") +
                     " ".join(f"{k}={v}" for k, v in p["status"].items()))
        if d["orbs"]:
            lines.append("orbs: " + ", ".join(f"{o['orb'].lower()}({o['passive']}/{o['evoke']})" for o in d["orbs"]))
        for m in d["monsters"]:
            if m["dead"]:
                continue
            st = " ".join(f"{k}={v}" for k, v in m["status"].items())
            lines.append(f"  [{m['slot']}] {m['name']} {m['hp']}/{m['max_hp']} block {m['block']}  "
                         f"intent {m['intent']} {m.get('damage', '')}  {st}")
        lines.append("hand: " + ", ".join(f"{h['card']}({h['cost']}){'' if h['playable'] else '*'}"
                                          f"{' R' if h['retain'] else ''}" for h in d["hand"]))
        lines.append(f"draw {len(d['draw'])}  discard {len(d['discard'])}  exhaust {len(d['exhaust'])}")
    for c in d["choices"]:
        lines.append(f"  choice {c['index']}: {c['kind'].lower()} {c['what']}" + ("" if c["valid"] else " (n/a)"))
    if mask is not None:
        valid = np.flatnonzero(np.asarray(mask))
        lines.append("valid: " + "; ".join(f"{a}={describe_action(obs, a)}" for a in valid))
    return "\n".join(lines)
