"""Canonical decision snapshot from a CommunicationMod 1.2.1 state message.

Goal: two runs of the same pinned build, profile, seed and commands must give byte-identical canonical JSON, and any
difference must be a real game-state difference, not serialisation noise.  Everything not listed below is kept
verbatim.

Dropped / rewritten (each with the reason):

* ``game_state.combat_state.*.uuid`` and ``...power.card.uuid`` (every card JSON): ``card.uuid`` is
  ``UUID.randomUUID()`` assigned when a card object is constructed, so it differs between processes.  It is replaced by
  ``"c<k>"`` where ``k`` numbers distinct uuids by first appearance, walking the snapshot with sorted keys, and the
  mapping persists across all snapshots of one trace (``Canonicalizer`` instance).  Object identity of a card across
  snapshots is therefore preserved (the same card keeps the same ``c<k>``), which a plain deletion would lose.
* ``recorder.diag_unlisted_sites``: diagnostic list of unrouted non-cosmetic draw sites; depends on frame timing.

Kept on purpose: ``game_state.current_action`` (the action waiting on a hand/grid selection decides what the choice
means; a non-null value on an ordinary reply would also expose a state sent mid-action).
* ``available_commands`` is sorted: it is built from a fixed list of booleans (a set, order not meaningful).

Everything else keeps the game's order, because it is meaningful: ``draw_pile`` / ``discard_pile`` / ``exhaust_pile`` /
``hand`` / ``limbo`` are the real ``CardGroup.group`` lists (draw order, hand slot order), ``choice_list`` order is the
choice index, ``monsters`` order is the target index, ``powers`` / ``relics`` / ``potions`` / ``deck`` are in the order
the game holds them.  Object key order is not meaningful (CommunicationMod serialises ``HashMap``s) and JSON is written
with sorted keys.

Not removed on purpose: ``seed`` (long), ``floor``, ``turn``, ``ready_for_command`` (error replies carry
``ready_for_command`` too), every cosmetic-looking-but-state field such as ``is_screen_up`` and ``room_phase``.

``recorder`` slot: the future recorder mod (Java) is expected to add a top-level ``"recorder"`` object to the state
message (RNG stream states / counters, per-stream draw counts, etc.).  ``canonicalize`` moves it to the canonical
snapshot's ``recorder`` key (sorted, otherwise untouched); without the mod the slot is ``{}``.  Fields in it are
compared like any other field, so the recorder must not put timestamps or object identities there.
"""
from __future__ import annotations

import json
from typing import Any, Dict

SCHEMA = "sts-sim.oracle.canon/1"
DROPPED_GAME_STATE_KEYS: tuple = ()
RECORDER_KEY = "recorder"
# Recorder fields that are diagnostics, not state: which unlisted non-cosmetic sites drew from the clock-seeded
# global generator (depends on frame timing, kept only in the raw trace).
RECORDER_DIAG_KEYS = ("diag_unlisted_sites",)


class Canonicalizer:
    """Stateful per trace: keeps the uuid -> ordinal map so card identity is stable across snapshots."""

    def __init__(self) -> None:
        self._uuid_map: Dict[str, str] = {}

    def _uuid(self, u: str) -> str:
        if u not in self._uuid_map:
            self._uuid_map[u] = "c%d" % (len(self._uuid_map) + 1)
        return self._uuid_map[u]

    def _walk(self, node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k in sorted(node):
                v = node[k]
                if k == "uuid" and isinstance(v, str):
                    out[k] = self._uuid(v)
                else:
                    out[k] = self._walk(v)
            return out
        if isinstance(node, list):
            return [self._walk(x) for x in node]
        return node

    def canonicalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        raw = dict(raw)
        recorder = dict(raw.pop(RECORDER_KEY, None) or {})
        for k in RECORDER_DIAG_KEYS:
            recorder.pop(k, None)
        gs = raw.get("game_state")
        if isinstance(gs, dict):
            gs = {k: v for k, v in gs.items() if k not in DROPPED_GAME_STATE_KEYS}
            raw["game_state"] = gs
        if isinstance(raw.get("available_commands"), list):
            raw["available_commands"] = sorted(raw["available_commands"])
        snap = self._walk(raw)
        snap[RECORDER_KEY] = self._walk(recorder)
        return snap


def dumps(snapshot: Dict[str, Any]) -> str:
    """Canonical text form: sorted keys, no whitespace, ASCII."""
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def diff(a: Any, b: Any, path: str = "") -> list:
    """List of (path, a_value, b_value) for every leaf difference between two canonical snapshots."""
    out: list = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((f"{path}/{k}", "<missing>", b[k]))
            elif k not in b:
                out.append((f"{path}/{k}", a[k], "<missing>"))
            else:
                out.extend(diff(a[k], b[k], f"{path}/{k}"))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, f"{path}[{i}]"))
    elif a != b:
        out.append((path, a, b))
    return out
