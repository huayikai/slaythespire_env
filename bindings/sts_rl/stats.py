"""Aggregate statistics over finished runs: win rate, death floors and causes, card picks and skips, upgrades,
removals, relics, final decks. Feed it episode dicts (StsVecEnv(stats=...) does that) and read ``to_scalars()``
(for TensorBoard / wandb), ``tables()`` or ``report_markdown()`` / ``report_html()``.

All counts are plain Counters, so two RunStats merge with ``merge`` and survive ``save`` / ``load`` as JSON.
Runs of several characters are also split: ``by_character[name]`` is a RunStats of that character's runs,
and ``to_scalars`` adds ``<prefix><character>/...`` keys once more than one character is seen.
"""
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional


def _base(card: str) -> str:
    return card[:-1] if card.endswith("+") else card


class RunStats:
    def __init__(self, episodes: Optional[Iterable[dict]] = None, split: bool = True):
        self.split = split   # keep by_character (the per-character RunStats have none of their own)
        self.reset()
        for ep in episodes or ():
            self.add(ep)

    def reset(self):
        self.runs = 0
        self.wins = 0
        self.truncated = 0
        self.sum = Counter()              # floor, return, length, steps, gold, potions_used, deck_size, ...
        self.sumsq = Counter()
        self.max_floor = 0
        self.death_floor = Counter()      # floor -> deaths
        self.death_act = Counter()
        self.death_cause = Counter()      # encounter (or event / room) -> deaths
        self.end_floor = Counter()        # floor reached, every run
        self.offered = Counter()          # card (base name) -> times shown in a card reward
        self.picked = Counter()           # card -> times taken from a card reward
        self.offers = 0
        self.skips = 0
        self.added = Counter()            # card -> added to the deck by any source
        self.added_by_source = Counter()  # source -> cards added
        self.upgraded = Counter()         # card -> upgrades
        self.upgrade_source = Counter()   # source -> upgrades (rest, event, shop, ...)
        self.removed = Counter()          # card -> removals
        self.relics = Counter()           # relic -> runs that got it
        self.relic_wins = Counter()       # relic -> won runs that had it
        self.final_deck = Counter()       # card (base) -> copies in final decks
        self.final_deck_wins = Counter()
        self.fights = Counter()           # encounter -> fights
        self.fight_hp_lost = Counter()    # encounter -> total hp lost
        self.fight_turns = Counter()
        self.rooms = Counter()            # room type -> visits
        self.characters = Counter()       # character -> runs
        self.by_character = {}            # character -> RunStats of its runs (split=True only)

    # ------------------------------------------------------------------ input
    def add(self, ep: dict):
        ch = ep.get("character", "IRONCLAD")
        self.characters[ch] += 1
        if self.split:
            self.by_character.setdefault(ch, RunStats(split=False)).add(ep)
        self.runs += 1
        won = bool(ep.get("won"))
        self.wins += won
        self.truncated += bool(ep.get("truncated"))
        floor = int(ep.get("floor", 0))
        self.max_floor = max(self.max_floor, floor)
        self.end_floor[floor] += 1
        for k, v in (("floor", floor), ("return", ep.get("return", 0.0)), ("length", ep.get("length", ep.get("steps", 0))),
                     ("gold", ep.get("gold", 0)), ("potions_used", ep.get("potions_used", 0)),
                     ("deck_size", len(ep.get("deck", ()))), ("relic_count", len(ep.get("relics", ()))),
                     ("cards_picked", sum(o["picked"] is not None for o in ep.get("card_offers", ()))),
                     ("cards_added", len(ep.get("cards_added", ()))), ("upgrades", len(ep.get("upgrades", ()))),
                     ("cards_removed", len(ep.get("cards_removed", ()))), ("act", ep.get("act", 0))):
            self.sum[k] += float(v)
            self.sumsq[k] += float(v) ** 2
        for k, v in (ep.get("quality") or {}).items():   # play quality counters (env episode "quality")
            self.sum["q_" + k] += float(v)
        death = ep.get("death")
        if death:
            self.death_floor[int(death["floor"])] += 1
            self.death_act[int(death["act"])] += 1
            self.death_cause[death.get("encounter") or death.get("event") or death.get("room") or "?"] += 1
        for o in ep.get("card_offers", ()):
            self.offers += 1
            for c in o["cards"]:
                self.offered[_base(c)] += 1
            if o["picked"] is None:
                self.skips += 1
            else:
                self.picked[_base(o["picked"])] += 1
        for d in ep.get("cards_added", ()):
            self.added[d["card"]] += 1
            self.added_by_source[d["source"]] += 1
        for d in ep.get("upgrades", ()):
            self.upgraded[d["card"]] += 1
            self.upgrade_source[d["source"]] += 1
        for d in ep.get("cards_removed", ()):
            self.removed[d["card"]] += 1
        for r in set(ep.get("relics", ())):
            self.relics[r] += 1
            self.relic_wins[r] += won
        for c in ep.get("deck", ()):
            self.final_deck[_base(c)] += 1
            if won:
                self.final_deck_wins[_base(c)] += 1
        for f in ep.get("path", ()):
            self.rooms[f["room"]] += 1
            if f.get("fought"):
                e = f["encounter"]
                self.fights[e] += 1
                self.fight_hp_lost[e] += max(0, f["hp_before"] - f["hp_after"])
                self.fight_turns[e] += f["turns"]

    def merge(self, other: "RunStats") -> "RunStats":
        for k, v in vars(other).items():
            mine = getattr(self, k)
            if k == "split":
                continue
            if k == "by_character":
                for ch, st in v.items():
                    mine.setdefault(ch, RunStats(split=False)).merge(st)
            elif isinstance(v, Counter):
                mine.update(v)
            elif k == "max_floor":
                self.max_floor = max(mine, v)
            else:
                setattr(self, k, mine + v)
        return self

    # ------------------------------------------------------------------ output
    def mean(self, key: str) -> float:
        return self.sum[key] / self.runs if self.runs else 0.0

    def std(self, key: str) -> float:
        if not self.runs:
            return 0.0
        m = self.mean(key)
        return math.sqrt(max(0.0, self.sumsq[key] / self.runs - m * m))

    @property
    def win_rate(self) -> float:
        return self.wins / self.runs if self.runs else 0.0

    def to_scalars(self, prefix: str = "sts/") -> dict:
        """Flat numbers for a logger. Per-run means unless named otherwise."""
        s = {"runs": self.runs, "win_rate": self.win_rate, "truncated_rate": self.truncated / max(1, self.runs),
             "max_floor": self.max_floor, "skip_rate": self.skips / max(1, self.offers),
             "floor_std": self.std("floor"), "return_std": self.std("return")}
        for k in self.sum:
            s[f"{k}_mean"] = self.mean(k)
        s.update(self.quality_rates())
        s["pick_entropy_bits"] = pick_entropy(self.picked)
        deaths = sum(self.death_floor.values())
        if deaths:
            s["death_floor_mean"] = sum(f * n for f, n in self.death_floor.items()) / deaths
        for a in (1, 2, 3, 4):
            s[f"death_rate_act{a}"] = self.death_act[a] / max(1, self.runs)
        out = {prefix + k: float(v) for k, v in s.items()}
        if len(self.by_character) > 1:
            for ch, st in self.by_character.items():
                out.update(st.to_scalars(f"{prefix}{ch.lower()}/"))
        return out

    def quality_rates(self) -> dict:
        """Play quality as rates (estimates, docs/env.md): per end turn, and per run."""
        q = {k[2:]: v for k, v in self.sum.items() if k.startswith("q_")}
        if not q:
            return {}
        ends = max(1.0, q.get("end_turns", 0.0))
        r = max(1, self.runs)
        return {"end_turn_with_plays_rate": q.get("end_turn_with_plays", 0.0) / ends,
                "missed_kill_rate": q.get("missed_kill", 0.0) / ends,
                "missed_lethal_rate": q.get("missed_lethal", 0.0) / ends,
                "missed_kill_per_run": q.get("missed_kill", 0.0) / r,
                "missed_lethal_per_run": q.get("missed_lethal", 0.0) / r,
                "vuln_after_attack_per_run": q.get("vuln_after_attack", 0.0) / r}

    def trend_row(self, label: str, top: int = 4) -> dict:
        """One row of the report's "over time" table for the runs in this RunStats."""
        total = max(1, sum(self.picked.values()))
        row = {"runs": label, "mean_floor": self.mean("floor"), "skip_rate": self.skips / max(1, self.offers),
               "pick_entropy_bits": pick_entropy(self.picked), "distinct_picks": len(self.picked),
               "top_picks": ", ".join(f"{c} {k / total:.0%}" for c, k in self.picked.most_common(top))}
        q = self.quality_rates()
        if q:
            row["missed_kill_rate"] = q["missed_kill_rate"]
            row["vuln_after_attack_per_run"] = q["vuln_after_attack_per_run"]
        return row

    def pick_rate(self, card: str) -> float:
        return self.picked[card] / self.offered[card] if self.offered[card] else 0.0

    def tables(self, top: int = 20) -> dict:
        """Lists of rows (dicts), most frequent first."""
        r = max(1, self.runs)
        return {
            "picks": [{"card": c, "picked_per_run": self.picked[c] / r, "offered": self.offered[c],
                       "picked": self.picked[c], "pick_rate": self.pick_rate(c)}
                      for c, _ in self.picked.most_common(top)],
            "most_skipped": sorted(({"card": c, "offered": n, "pick_rate": self.pick_rate(c)}
                                    for c, n in self.offered.items() if n >= 5),
                                   key=lambda x: x["pick_rate"])[:top],
            "upgrades": [{"card": c, "per_run": n / r, "count": n} for c, n in self.upgraded.most_common(top)],
            "upgrade_sources": [{"source": s, "per_run": n / r} for s, n in self.upgrade_source.most_common()],
            "added_sources": [{"source": s, "per_run": n / r} for s, n in self.added_by_source.most_common()],
            "removed": [{"card": c, "per_run": n / r, "count": n} for c, n in self.removed.most_common(top)],
            "death_floor": [{"floor": f, "deaths": n, "share": n / r} for f, n in sorted(self.death_floor.items())],
            "death_cause": [{"cause": c, "deaths": n, "share": n / r} for c, n in self.death_cause.most_common(top)],
            "fights": [{"encounter": e, "fights": n, "hp_lost_mean": self.fight_hp_lost[e] / n,
                        "turns_mean": self.fight_turns[e] / n, "deaths": self.death_cause[e],
                        "death_rate": self.death_cause[e] / n}
                       for e, n in self.fights.most_common(top)],
            "relics": [{"relic": x, "runs": n, "share": n / r,
                        "win_rate_with": self.relic_wins[x] / n} for x, n in self.relics.most_common(top)],
            "final_deck": [{"card": c, "copies_per_run": n / r,
                            "copies_per_win": self.final_deck_wins[c] / max(1, self.wins)}
                           for c, n in self.final_deck.most_common(top)],
        }

    def summary(self) -> str:
        """A few lines for a console."""
        if not self.runs:
            return "no finished runs"
        t = self.tables(5)
        lines = [f"{self.runs} runs  win {self.win_rate:.1%}  floor {self.mean('floor'):.1f} +- {self.std('floor'):.1f} "
                 f"(max {self.max_floor})  return {self.mean('return'):.3f}  steps {self.mean('length'):.0f}",
                 f"per run: picked {self.mean('cards_picked'):.1f} cards (skip {self.skips / max(1, self.offers):.0%}),"
                 f" upgrades {self.mean('upgrades'):.1f}, removed {self.mean('cards_removed'):.1f},"
                 f" relics {self.mean('relic_count'):.1f}, deck {self.mean('deck_size'):.1f}",
                 "deaths: " + ", ".join(f"{d['cause']} {d['deaths']}" for d in t["death_cause"]),
                 "top picks: " + ", ".join(f"{p['card']} {p['picked_per_run']:.2f}/run ({p['pick_rate']:.0%})"
                                           for p in t["picks"]),
                 "top upgrades: " + ", ".join(f"{u['card']} {u['per_run']:.2f}/run" for u in t["upgrades"])]
        return "\n".join(lines)

    def report_markdown(self, top: int = 25) -> str:
        out = ["# Run statistics", "", "```", self.summary(), "```", ""]
        for name, rows in self.tables(top).items():
            if not rows:
                continue
            out += [f"## {name.replace('_', ' ')}", "", "| " + " | ".join(rows[0]) + " |",
                    "|" + "---|" * len(rows[0])]
            out += ["| " + " | ".join(_fmt(v) for v in row.values()) + " |" for row in rows]
            out.append("")
        return "\n".join(out)

    def report_html(self, top: int = 25, title: str = "sts-rl run statistics", runs: Optional[list] = None) -> str:
        from .report import html_report
        return html_report(self, top=top, title=title, runs=runs)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {k: ({c: st.to_dict() for c, st in v.items()} if k == "by_character"
                    else dict(v) if isinstance(v, Counter) else v) for k, v in vars(self).items()}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_dict(cls, d: dict, split: bool = True) -> "RunStats":
        s = cls(split=split)
        for k, v in d.items():
            cur = getattr(s, k, None)
            if k == "split":
                continue
            if k == "by_character":
                s.by_character = {c: cls.from_dict(x, split=False) for c, x in v.items()}
            elif isinstance(cur, Counter):
                # JSON keys are strings; floors / acts were ints
                setattr(s, k, Counter({(int(a) if a.lstrip("-").isdigit() else a): b for a, b in v.items()}))
            else:
                setattr(s, k, v)
        return s   # stats saved before the split load with by_character empty

    @classmethod
    def load(cls, path) -> "RunStats":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_jsonl(cls, path) -> "RunStats":
        """Rebuild from an archive's episodes.jsonl (RunArchive)."""
        s = cls()
        with open(path) as f:
            for line in f:
                if line.strip():
                    s.add(json.loads(line))
        return s


def pick_entropy(picked: Counter) -> float:
    """Shannon entropy (bits) of the card pick distribution: low = the same few cards every run."""
    n = sum(picked.values())
    if not n:
        return 0.0
    return float(-sum(c / n * math.log2(c / n) for c in picked.values() if c))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)
