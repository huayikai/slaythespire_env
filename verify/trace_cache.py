"""Reads and checks recorded trace lines (playback compares a played run with the sim through it)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional

REPO = Path(__file__).resolve().parents[1]
TRACES = REPO / "verify" / "traces"
TARGET = REPO / "TARGET.json"
SCHEMA = "sts-sim.oracle.canon/1"     # oracle.canon.SCHEMA; repeated so loading needs nothing from oracle/
INDEX_SCHEMA = "sts-sim.trace-cache/1"


class TraceError(Exception):
    """A cached trace failed validation; it must not be compared."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pinned_target() -> Dict[str, str]:
    return {k: v["sha256"] for k, v in json.loads(TARGET.read_text(encoding="utf-8"))["files"].items()}


def _gzip(b: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0, filename="") as f:
        f.write(b)
    return buf.getvalue()


def validate_lines(lines: List[str], where: str = "") -> dict:
    """Parse and validate one canonical trace.  Returns {"header", "records", "footer"}."""
    if not lines:
        raise TraceError(f"{where}: empty trace")
    try:
        objs = [json.loads(l) for l in lines]
    except json.JSONDecodeError as e:
        raise TraceError(f"{where}: bad JSON: {e}") from None
    header, footer = objs[0], objs[-1]
    if header.get("type") != "header":
        raise TraceError(f"{where}: first line is not a header")
    if footer.get("type") != "footer" or len(objs) < 3:
        raise TraceError(f"{where}: no footer (truncated trace)")
    if header.get("schema") != SCHEMA:
        raise TraceError(f"{where}: schema {header.get('schema')!r}, expected {SCHEMA!r}")
    records = objs[1:-1]
    for i, r in enumerate(records):
        if r.get("type") is not None or r.get("seq") != i:
            raise TraceError(f"{where}: record {i} has seq {r.get('seq')!r} (expected {i})")
        if (r.get("command") is None) != (i == 0) or (i and not isinstance(r["command"], str)):
            raise TraceError(f"{where}: record {i} command {r.get('command')!r}")
        if not isinstance(r.get("snapshot"), dict):
            raise TraceError(f"{where}: record {i} has no snapshot")
    if footer.get("commands") != len(records) - 1:
        raise TraceError(f"{where}: footer says {footer.get('commands')} commands, trace has {len(records) - 1}")
    pinned = pinned_target()
    got = header.get("target_sha256") or {}
    bad = [k for k, v in pinned.items() if got.get(k) != v]
    if bad:
        raise TraceError(f"{where}: REFUSED: target hashes differ from TARGET.json: {', '.join(bad)}")
    return {"header": header, "records": records, "footer": footer}


def set_dir(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"bad set name {name!r}")
    return TRACES / name


def read_index(name: str) -> dict:
    p = set_dir(name) / "index.json"
    if not p.exists():
        raise TraceError(f"no index {p}")
    idx = json.loads(p.read_text(encoding="utf-8"))
    if idx.get("schema") != INDEX_SCHEMA:
        raise TraceError(f"{p}: index schema {idx.get('schema')!r}")
    return idx


def load(name: str, case: str, index: Optional[dict] = None) -> dict:
    """Load one cached trace, verifying it against the index.  Returns {"case", "header", "records", "footer"}."""
    idx = index or read_index(name)
    ent = idx["traces"].get(case)
    if ent is None:
        raise TraceError(f"{name}: case {case} not cached")
    path = set_dir(name) / ent["file"]
    if not path.exists():
        raise TraceError(f"{path}: missing")
    data = path.read_bytes()
    if _sha(data) != ent["sha256"]:
        raise TraceError(f"{path}: file sha256 differs from the index (corrupt)")
    try:
        content = gzip.decompress(data)
    except (OSError, EOFError) as e:
        raise TraceError(f"{path}: bad gzip: {e}") from None
    if _sha(content) != ent["content_sha256"]:
        raise TraceError(f"{path}: content sha256 differs from the index (corrupt)")
    t = validate_lines(content.decode("utf-8").splitlines(), str(path))
    if len(t["records"]) != ent["records"]:
        raise TraceError(f"{path}: {len(t['records'])} records, index says {ent['records']}")
    t["case"] = case
    return t


def iter_set(name: str, cases: Optional[List[str]] = None) -> Iterator[dict]:
    idx = read_index(name)
    for case in cases or sorted(idx["traces"]):
        yield load(name, case, idx)


def _add(traces: dict, case: dict, src: Path, origin: str, out: Path) -> None:
    content = src.read_bytes()
    t = validate_lines(content.decode("utf-8").splitlines(), str(src))
    for k in ("seed", "ascension", "character", "policy", "max_commands"):
        if t["header"].get(k) != case.get(k):
            raise TraceError(f"{src}: header {k}={t['header'].get(k)!r}, case says {case.get(k)!r}")
    gz = _gzip(content)
    fname = f"{case['id']}.jsonl.gz"
    (out / fname).write_bytes(gz)
    traces[case["id"]] = {"file": fname, "sha256": _sha(gz), "content_sha256": _sha(content),
                          "records": len(t["records"]), "case": case, "header": t["header"], "footer": t["footer"],
                          "origin": origin}


def ingest(name: str, results_dir: Path, extra: Optional[Path] = None) -> int:
    rows = [json.loads(l) for l in (results_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if l]
    out = set_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    traces: dict = {}
    excluded: list = []
    for row in sorted(rows, key=lambda r: r["case"]["id"]):
        case, cid = row["case"], row["case"]["id"]
        if row.get("status") == "identical":
            _add(traces, case, results_dir / f"{cid}-a.jsonl", f"{results_dir.as_posix()} (identical pair, run a)", out)
            continue
        alt = extra / f"{cid}.jsonl" if extra else None
        if alt is not None and alt.exists():
            try:
                _add(traces, case, alt, f"{extra.as_posix()} (single run; repeat pair was {row.get('status')})", out)
                continue
            except TraceError as e:
                excluded.append({"case": cid, "reason": f"repeat pair {row.get('status')}; single re-run invalid: {e}"})
                continue
        excluded.append({"case": cid, "reason": f"repeat pair {row.get('status')}, no re-run"})
    idx = {"schema": INDEX_SCHEMA, "set": name, "traces": traces, "excluded": excluded}
    (out / "index.json").write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{name}: {len(traces)} cached, {len(excluded)} excluded")
    for e in excluded:
        print(f"  excluded {e['case']}: {e['reason']}")
    return 0


def check(name: str) -> int:
    idx = read_index(name)
    bad = 0
    for case in sorted(idx["traces"]):
        try:
            t = load(name, case, idx)
            print(f"  {case} ok ({len(t['records'])} records, stop {t['footer'].get('stop_reason')})")
        except TraceError as e:
            bad += 1
            print(f"  {case} FAIL {e}")
    print(f"{name}: {len(idx['traces']) - bad} ok, {bad} failed, {len(idx['excluded'])} excluded")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify.trace_cache")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("set")
    a.add_argument("results_dir", type=Path)
    a.add_argument("--extra", type=Path)
    c = sub.add_parser("check")
    c.add_argument("set")
    ns = ap.parse_args(argv)
    if ns.cmd == "ingest":
        return ingest(ns.set, ns.results_dir, ns.extra)
    return check(ns.set)


if __name__ == "__main__":
    sys.exit(main())
