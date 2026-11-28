"""Run archive: every finished run's summary in episodes.jsonl, and the full replayable record (seed, ascension,
final act, every action) of the runs worth watching: all wins, the top-K returns, the top-K floors, and an optional
random sample. A kept run replays exactly with ``python -m sts_rl.replay <run.json>`` (sim) and can be played back in
the real game (docs/env.md, "Watching a run").

    archive = RunArchive("runs/rl/exp1", keep_top=20)
    env = StsVecEnv(n=256, archive=archive, stats=RunStats())
    ...
    archive.best()   # [(return, path)], highest first
"""
import heapq
import json
import random
from pathlib import Path
from typing import Optional

from .seeds import seed_string

# fields left out of the per-run summary line (the full record keeps them)
HEAVY = ("actions",)


class RunArchive:
    def __init__(self, root, keep_wins: int = 1000, keep_top: int = 20, keep_floor: int = 20,
                 sample_rate: float = 0.0, summaries: bool = True, sample_seed: int = 0, meta: Optional[dict] = None):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.keep_wins, self.keep_top, self.keep_floor = keep_wins, keep_top, keep_floor
        self.sample_rate = sample_rate
        self._rng = random.Random(sample_seed)
        self.summaries = summaries
        # reopening a root continues its numbering (file names stay unique); runs kept earlier are never evicted
        jl = self.root / "episodes.jsonl"
        self.count = max([0] + [int(p.name.split("_")[0]) for p in self.runs_dir.glob("*.json")])
        if jl.exists():
            with open(jl) as f:
                self.count = max(self.count, sum(1 for line in f if line.strip()))
        self._jsonl = open(jl, "a") if summaries else None
        self.n_wins = 0
        self._top = []      # min-heaps of (score, count, path)
        self._floor = []
        self._refs = {}     # path -> number of reasons it is kept
        # a run replays exactly only on the core it was recorded with: core fixes can change legal moves and RNG use
        self.core = core_version()
        (self.root / "meta.json").write_text(json.dumps({"core": self.core, **(meta or {})}, indent=1))

    def add(self, ep: dict):
        self.count += 1
        ep = dict(ep)
        ep["seed_string"] = seed_string(ep["seed"])
        ep["core"] = self.core
        ep["index"] = self.count
        if self._jsonl:
            self._jsonl.write(json.dumps({k: v for k, v in ep.items() if k not in HEAVY}) + "\n")
        reasons = []
        if ep.get("won") and self.n_wins < self.keep_wins:
            self.n_wins += 1
            reasons.append("win")
        ret = float(ep.get("return", 0.0))
        if self.keep_top and (len(self._top) < self.keep_top or ret > self._top[0][0]):
            reasons.append("top")
        if self.keep_floor and (len(self._floor) < self.keep_floor or ep["floor"] > self._floor[0][0]):
            reasons.append("floor")
        if self.sample_rate and self._rng.random() < self.sample_rate:
            reasons.append("sample")
        if not reasons:
            return None
        ch = "" if ep.get("character", "IRONCLAD") == "IRONCLAD" else ep["character"].lower() + "_"
        path = self.runs_dir / f"{self.count:09d}_{ch}{'win' if ep.get('won') else 'f%02d' % ep['floor']}_{ep['seed_string']}.json"
        ep["kept_for"] = reasons
        path.write_text(json.dumps(ep))
        self._refs[path] = 0
        for r in reasons:
            if r in ("win", "sample"):
                self._refs[path] += 1       # kept for good
            elif r == "top":
                self._push(self._top, self.keep_top, ret, path)
            elif r == "floor":
                self._push(self._floor, self.keep_floor, ep["floor"], path)
        return path

    def _push(self, heap, k, score, path):
        self._refs[path] += 1
        heapq.heappush(heap, (score, self.count, str(path)))
        if len(heap) > k:
            _, _, old = heapq.heappop(heap)
            old = Path(old)
            self._refs[old] -= 1
            if self._refs[old] <= 0:
                old.unlink(missing_ok=True)
                del self._refs[old]

    def flush(self):
        if self._jsonl:
            self._jsonl.flush()

    def close(self):
        if self._jsonl:
            self._jsonl.close()
            self._jsonl = None

    def best(self, by: str = "return"):
        heap = self._top if by == "return" else self._floor
        return [(s, Path(p)) for s, _, p in sorted(heap, reverse=True)]

    def kept(self):
        return sorted(self.runs_dir.glob("*.json"))

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def core_version() -> str:
    """The git commit of the checkout (``+dirty`` with local changes), or "unknown"."""
    import subprocess
    repo = Path(__file__).resolve().parents[2] / "sim"
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "include", "bindings/sts_env.cpp"], cwd=repo,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (rev + ("+dirty" if dirty else "")) or "unknown"
    except Exception:
        return "unknown"


def load_run(path) -> dict:
    """A kept run (or any dict with seed, ascension, final_act, actions)."""
    return json.loads(Path(path).read_text())


def list_runs(root, wins_only: bool = False):
    """Kept runs under an archive root as (summary dict without actions, path), best return first."""
    out = []
    for p in sorted(Path(root, "runs").glob("*.json")):
        d = load_run(p)
        if wins_only and not d.get("won"):
            continue
        d.pop("actions", None)
        out.append((d, p))
    out.sort(key=lambda x: (-int(bool(x[0].get("won"))), -x[0].get("return", 0.0), -x[0].get("floor", 0)))
    return out
