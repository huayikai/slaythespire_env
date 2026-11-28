"""Static HTML report for an archive (or any RunStats).

    python -m sts_rl.report runs/rl/exp1                  # -> runs/rl/exp1/report.html
    python -m sts_rl.report runs/rl/exp1 --out x.html --top 40
    python -m sts_rl.report runs/rl/exp1 --text           # the same numbers in the console

The page shows win rate and floor numbers, the death-floor histogram, death causes, card picks (per run and pick
rate), upgrades, removals, relics, final decks, fights, and the kept runs (wins first) with their seeds and the
command that replays each.
"""
import argparse
import html
import sys
from pathlib import Path

from .archive import list_runs
from collections import Counter

from .stats import RunStats, _base, _fmt, pick_entropy

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--bar:#3a6ea5;--bar2:#b5543a;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#18181a;--fg:#e8e6e1;--mute:#9a9893;--line:#333336;--bar:#6c9fd6;
--bar2:#e07a5a;--card:#202023}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:1100px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.mute{color:var(--mute)}.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:120px}
.kpi b{display:block;font-size:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mute);font-weight:500}td.n{text-align:right}.wrap{overflow-x:auto}
code{font-size:12px;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:1px 4px}
svg text{fill:var(--mute);font-size:10px}
details{border-bottom:1px solid var(--line);padding:4px 0}summary{cursor:pointer}
.tl{margin:6px 0 10px 12px;font-size:13px}.tl div{padding:1px 0}.skip{color:var(--bar2);font-weight:600}
.pick{color:var(--bar);font-weight:600}
"""


def _table(rows, cols=None):
    if not rows:
        return "<p class=mute>none</p>"
    cols = cols or list(rows[0])
    h = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in cols)
    body = []
    for r in rows:
        tds = []
        for c in cols:
            v = r.get(c, "")
            cls = " class=n" if isinstance(v, (int, float)) else ""
            if isinstance(v, float) and ("rate" in c or "share" in c):
                s = f"{v:.1%}"
            else:
                s = html.escape(_fmt(v)) if not isinstance(v, str) or not v.startswith("<") else v
            tds.append(f"<td{cls}>{s}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<div class=wrap><table><tr>{h}</tr>{''.join(body)}</table></div>"


def _hist(counter, max_x, label):
    """Bar chart of counter[x] for x in 0..max_x as inline SVG."""
    w, h, pad = 700, 140, 20
    top = max(counter.values(), default=0) or 1
    bw = (w - pad) / (max_x + 1)
    bars, ticks = [], []
    for x in range(max_x + 1):
        v = counter.get(x, 0)
        bh = (h - 30) * v / top
        bars.append(f'<rect x="{pad + x * bw:.1f}" y="{h - 16 - bh:.1f}" width="{max(1, bw - 1):.1f}" height="{bh:.1f}" '
                    f'fill="var(--bar)"><title>{label} {x}: {v}</title></rect>')
        if x % 5 == 0:
            ticks.append(f'<text x="{pad + x * bw:.1f}" y="{h - 3}">{x}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label} histogram">'
            + "".join(bars) + "".join(ticks) + "</svg>")


def _trend(history, windows=10, top=4):
    """The run history (episodes.jsonl order) cut into equal windows: is the policy still exploring card picks?"""
    if not history or len(history) < windows:
        return []
    n = len(history)
    rows = []
    for w in range(windows):
        part = history[w * n // windows:(w + 1) * n // windows]
        picked, offers, skips = Counter(), 0, 0
        for ep in part:
            for o in ep.get("card_offers", ()):
                offers += 1
                if o["picked"] is None:
                    skips += 1
                else:
                    picked[_base(o["picked"])] += 1
        total = max(1, sum(picked.values()))
        rows.append({"runs": f"{w * n // windows + 1}-{(w + 1) * n // windows}",
                     "mean_floor": sum(ep.get("floor", 0) for ep in part) / len(part),
                     "skip_rate": skips / max(1, offers), "pick_entropy_bits": pick_entropy(picked),
                     "distinct_picks": len(picked),
                     "top_picks": ", ".join(f"{c} {k / total:.0%}" for c, k in picked.most_common(top))})
    return rows


def _timeline(d) -> str:
    """One kept run, floor by floor: fights, card rewards (offered / picked / skipped), relics, deck changes."""
    by_floor = {}
    def at(f):
        return by_floor.setdefault(int(f), [])
    for f in d.get("path", ()):
        if f.get("fought"):
            at(f["floor"]).append(f"fight {html.escape(f['encounter'])}: hp {f['hp_before']} -> {f['hp_after']}"
                                  f" / {f['max_hp']}, {f['turns']} turns")
        elif f.get("event"):
            at(f["floor"]).append(f"event {html.escape(f['event'])}")
    for o in d.get("card_offers", ()):
        shown = ", ".join(html.escape(c) for c in o["cards"])
        if o["picked"] is None:
            at(o["floor"]).append(f"card reward [{shown}]: <span class=skip>SKIP</span>")
        else:
            at(o["floor"]).append(f"card reward [{shown}]: <span class=pick>{html.escape(o['picked'])}</span>")
    for r in d.get("relics_gained", ()):
        at(r["floor"]).append(f"relic {html.escape(r['relic'])} ({r['source']})")
    for key, word in (("cards_added", "add"), ("upgrades", "upgrade"), ("cards_removed", "remove")):
        for x in d.get(key, ()):
            if key == "cards_added" and str(x.get("source", "")).lower() == "reward":
                continue   # shown with its card reward
            at(x["floor"]).append(f"{word} {html.escape(x['card'])} ({x.get('source', '').lower()})")
    rooms = {int(f["floor"]): f["room"] for f in d.get("path", ())}
    lines = [f"<div><b>F{fl}</b> <span class=mute>{rooms.get(fl, '')}</span> &middot; " + " &middot; ".join(ev)
             + "</div>" for fl, ev in sorted(by_floor.items())]
    q = d.get("quality") or {}
    if q:
        lines.append("<div class=mute>play quality: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in q.items())
                     + "</div>")
    if d.get("death"):
        lines.append(f"<div class=mute>died: floor {d['death']['floor']}"
                     f" {html.escape(d['death'].get('encounter') or d['death'].get('event') or '')}</div>")
    return "<div class=tl>" + "".join(lines) + "</div>"


def html_report(stats: RunStats, top=25, title="sts-rl run statistics", runs=None, history=None, trend=None) -> str:
    """history: episode dicts in order (cut into windows); trend: precomputed rows (a trainer's own windows)."""
    s, t = stats, stats.tables(top)
    kpis = [("runs", f"{s.runs}"), ("win rate", f"{s.win_rate:.1%}"),
            ("mean floor", f"{s.mean('floor'):.1f} ± {s.std('floor'):.1f}"), ("max floor", f"{s.max_floor}"),
            ("mean return", f"{s.mean('return'):.3f}"), ("steps / run", f"{s.mean('length'):.0f}"),
            ("cards picked / run", f"{s.mean('cards_picked'):.2f}"), ("skip rate", f"{s.skips / max(1, s.offers):.1%}"),
            ("upgrades / run", f"{s.mean('upgrades'):.2f}"), ("removals / run", f"{s.mean('cards_removed'):.2f}"),
            ("final deck", f"{s.mean('deck_size'):.1f}"), ("truncated", f"{s.truncated}")]
    qr = s.quality_rates()
    if qr:
        kpis += [("missed kill / end turn", f"{qr['missed_kill_rate']:.1%}"),
                 ("missed lethal / end turn", f"{qr['missed_lethal_rate']:.1%}"),
                 ("ended turn with plays", f"{qr['end_turn_with_plays_rate']:.1%}"),
                 ("vuln after attack / run", f"{qr['vuln_after_attack_per_run']:.2f}")]
    kpis.append(("pick diversity", f"{pick_entropy(s.picked):.2f} bits"))
    deaths = sum(s.death_floor.values())
    if deaths:
        kpis.insert(4, ("mean death floor", f"{sum(f * n for f, n in s.death_floor.items()) / deaths:.1f}"))
    parts = [f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
             f"initial-scale=1'><title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>",
             f"<h1>{html.escape(title)}</h1><p class=mute>Runs that ended (won, died or truncated). Card names are"
             f" base names; pick rate = taken / shown in card rewards.</p>",
             "<div class=kpis>" + "".join(f"<div class=kpi><span class=mute>{k}</span><b>{v}</b></div>" for k, v in kpis)
             + "</div>",
             (("<h2>By character</h2>" + _table([
                 {"character": ch.lower(), "runs": st.runs, "win_rate": st.win_rate, "mean_floor": st.mean("floor"),
                  "max_floor": st.max_floor, "mean_return": st.mean("return")}
                 for ch, st in sorted(s.by_character.items())])) if len(s.by_character) > 1 else ""),
             "<h2>Floor reached (every run)</h2>", _hist(s.end_floor, max(56, s.max_floor), "floor"),
             "<h2>Death floor</h2>", _hist(s.death_floor, max(56, s.max_floor), "death floor"),
             "<div class=grid>",
             "<section><h2>Death causes</h2>" + _table(t["death_cause"]) + "</section>",
             "<section><h2>Fights</h2>" + _table(t["fights"]) + "</section>",
             "<section><h2>Cards picked (card rewards)</h2>" + _table(t["picks"]) + "</section>",
             "<section><h2>Least picked (shown 5+ times)</h2>" + _table(t["most_skipped"]) + "</section>",
             "<section><h2>Upgrades</h2>" + _table(t["upgrades"]) + _table(t["upgrade_sources"]) + "</section>",
             "<section><h2>Cards added by source</h2>" + _table(t["added_sources"]) + "</section>",
             "<section><h2>Removed</h2>" + _table(t["removed"]) + "</section>",
             "<section><h2>Relics</h2>" + _table(t["relics"]) + "</section>",
             "<section><h2>Final decks</h2>" + _table(t["final_deck"]) + "</section>",
             "</div>"]
    if qr:
        parts += ["<h2>Play quality (estimates)</h2><p class=mute>Counted at each end turn: a card was still playable;"
                  " one playable attack (one hit, base damage through the damage pipeline) would have killed a monster;"
                  " the playable attacks within the energy left would have killed the last monster. Vuln after attack:"
                  " a monster hit by an attack while not Vulnerable got Vulnerable later in the same turn.</p>",
                  _table([{"measure": k, "value": v} for k, v in qr.items()])]
    trend = trend or _trend(history)
    if trend:
        parts += ["<h2>Over time (card picks)</h2><p class=mute>The run history in windows, oldest first."
                  " Falling pick diversity with the same top picks = the policy has settled on one deck plan.</p>",
                  _table(trend)]
    if runs:
        rows = []
        for d, p in runs[:200]:
            rows.append({"character": d.get("character", "IRONCLAD").lower(),
                         "result": "WIN" if d.get("won") else f"floor {d.get('floor')}",
                         "return": float(d.get("return", 0.0)), "seed": d["seed"], "seed_string": d.get("seed_string", ""),
                         "A": d.get("ascension", 0), "kept_for": ",".join(d.get("kept_for", ())),
                         "replay": f"<code>python -m sts_rl.replay {html.escape(str(p))} --log</code>"})
        timelines = []
        for d, p in runs[:60]:
            res = "WIN" if d.get("won") else f"floor {d.get('floor')}"
            timelines.append(f"<details><summary>{html.escape(d.get('character', 'IRONCLAD').lower())} {res}"
                             f" &middot; seed {html.escape(str(d.get('seed_string', d['seed'])))}"
                             f" &middot; return {float(d.get('return', 0.0)):.2f}</summary>{_timeline(d)}</details>")
        parts += ["<h2>Kept runs, floor by floor</h2><p class=mute>Every card reward with what was offered and what"
                  " was taken (SKIP = no card).</p>"] + timelines
        parts += ["<h2>Kept runs (replayable)</h2><p class=mute>Re-simulate with the command; add <code>--game</code> to"
                  " convert for in-game playback. Enter the seed string in the game's custom seed to start the same"
                  " run by hand.</p>", _table(rows)]
    parts.append("</main></body></html>")
    return "\n".join(parts)


def _read_jsonl(path):
    import json
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except FileNotFoundError:
        pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sts_rl.report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="archive root (has episodes.jsonl and runs/)")
    ap.add_argument("--out")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    stats = RunStats.from_jsonl(root / "episodes.jsonl")
    history = _read_jsonl(root / "episodes.jsonl")
    if a.text:
        print(stats.report_markdown(a.top))
        return 0
    out = Path(a.out) if a.out else root / "report.html"
    out.write_text(html_report(stats, a.top, f"sts-rl: {root.name}", list_runs(root), history), encoding="utf-8")
    print(f"{stats.runs} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
