"""A kernel trial built into the run's own engine and timed there (X-Forge ``x-forge-skill
inmodel``, frontend/inmodel.py), read for the kernel panel.

On a CPU, for a kernel of an engine the run built (native, or a framework patch with a build
script), X-Forge builds each trial into the engine, checks it against its PyTorch reference and
the model's output, and times it against the baseline's kernel in alternating rounds. Each
measurement is ``<workspace>/.inmodel/<key>/result.json``, beside ``trial.digest``: the digest
of the trial's files, which is how a measurement is matched to its trial here.

A measurement that failed says why (``BUILD_FAILED``, ``NUMERIC_FAILED``, ``OUTPUT_FAILED``);
one that passed holds, per variant, the baseline's and the trial's microseconds and the
per-round speedups. The verdict is derived as X-Forge's ``answer`` derives it.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .store import read_json

# What each verdict means to a person reading the panel.
LABELS = {
    "MEASURED": "measured",
    "INDISTINGUISHABLE": "within noise",
    "SAME_SOURCE": "same as the baseline",
    "BUILD_FAILED": "the engine did not build with it",
    "NUMERIC_FAILED": "wrong results against its reference",
    "OUTPUT_FAILED": "the model's output fails its check",
    "TIMING_FAILED": "timing failed",
}


def digest(path: Path) -> str:
    """X-Forge's ``inmodel._digest``: a file's name and bytes, or a directory's paths and bytes."""
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        h.update(str(f.relative_to(path) if path.is_dir() else f.name).encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def _band() -> float:
    try:
        return float(os.environ.get("BENCHMARK_MIN_EFFECT", "0.02"))
    except ValueError:
        return 0.02


def _variant(v: dict, same: bool, band: float) -> dict:
    ratios = [float(r) for r in v.get("ratios") or []]
    speedup = sorted(ratios)[len(ratios) // 2] if ratios else None
    agree = bool(ratios) and (min(ratios) > 1 or max(ratios) < 1)
    if same:
        verdict = "SAME_SOURCE"
    elif speedup is None or not agree or abs(speedup - 1.0) < band:
        verdict = "INDISTINGUISHABLE"
    else:
        verdict = "MEASURED"
    return {"baseline_us": v.get("baseline_us"), "trial_us": v.get("trial_us"), "speedup": speedup,
            "low": min(ratios) if ratios else None, "high": max(ratios) if ratios else None,
            "verdict": verdict}


def summarize(result: dict) -> dict:
    """One measurement, as the panel shows it."""
    if not result.get("correctness"):
        verdict = str(result.get("verdict") or "FAILED")
        return {"ok": False, "verdict": verdict, "label": LABELS.get(verdict, verdict.lower()),
                "why": result.get("why"), "log": (result.get("log") or "")[-3000:] or None, "variants": {}}
    band = _band()
    variants = {k: _variant(v, bool(result.get("same")), band) for k, v in (result.get("variants") or {}).items()}
    verdicts = {v["verdict"] for v in variants.values()}
    verdict = "SAME_SOURCE" if result.get("same") else "MEASURED" if "MEASURED" in verdicts else "INDISTINGUISHABLE"
    return {"ok": True, "verdict": verdict, "label": LABELS[verdict], "variants": variants,
            "rounds": result.get("rounds"), "iters": result.get("iters"), "warmup": result.get("warmup"),
            "note": (result.get("flush_note") or "").strip() or None}


def results(ws: Path) -> dict[str, dict]:
    """``{trial id: measurement}`` for the trials of one kernel workspace that were measured."""
    store = ws / ".inmodel"
    if not store.is_dir():
        return {}
    by_digest: dict[str, dict] = {}
    for mark in store.glob("*/trial.digest"):
        res = mark.parent / "result.json"
        if res.is_file():
            try:
                by_digest[mark.read_text().strip()] = summarize(read_json(res))
            except OSError:
                continue
    if not by_digest:
        return {}
    out: dict[str, dict] = {}
    for state_path in ws.glob("trials*/*/state.json"):
        state = read_json(state_path)
        for tid, t in (state.get("trials") or {}).items():
            f = state_path.parent / str(t.get("file") or "")
            if t.get("file") and f.exists():
                got = by_digest.get(digest(f))
                if got:
                    out[tid] = got
    return out
