"""One e2e kernel's workspace, for the run page: what is being optimized and how far it got.

Read from what X-Forge and its agent leave in ``workspace/workspaces/<kernel>__<variant>/``:
the spec's scored shapes (``test_kernels/*.yaml``), the agent's profiles
(``experiments/*.md``), the baseline it measures against (``test_kernels/``), and the
milestones of its session (``claude-session.log``). Nothing here runs anything.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from . import inmodel, roofline
from .store import SESSION_LOG, read_json, session_result

_TEXT_LIMIT = 400 << 10  # a profile larger than this is cut, and says so
_MILESTONES = 60
_DIMS_SHOWN = 12


def _rel(path: Path, run_dir: Path) -> str:
    return str(path.relative_to(run_dir))


def _profiles(ws: Path, run_dir: Path) -> list[dict]:
    out = []
    for p in sorted((ws / "experiments").glob("*.md")):
        text = p.read_text(errors="replace")
        out.append({"name": p.stem.replace("_", " "), "path": _rel(p, run_dir),
                    "text": text[:_TEXT_LIMIT], "truncated": len(text) > _TEXT_LIMIT,
                    "updated": p.stat().st_mtime})
    return out


def _spec(ws: Path) -> Path | None:
    return next(iter(sorted((ws / "test_kernels").glob("*.yaml"))), None)


_shape_cache: dict[tuple[str, float], dict] = {}


def _shapes(ws: Path) -> dict:
    """The shapes the score is made of: the spec's ``weights``, each with its dims. A spec
    runs to megabytes, so it is parsed once per version of the file."""
    spec = _spec(ws)
    if spec is None:
        return {"default": None, "shapes": []}
    key = (str(spec), spec.stat().st_mtime)
    if key not in _shape_cache:
        _shape_cache.clear() if len(_shape_cache) > 64 else None
        _shape_cache[key] = _parse_shapes(spec)
    return _shape_cache[key]


def _parse_shapes(spec: Path) -> dict:
    try:
        d = yaml.load(spec.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    except (OSError, yaml.YAMLError):
        return {"default": None, "shapes": []}
    if not isinstance(d, dict):
        return {"default": None, "shapes": []}
    weights = d.get("weights") if isinstance(d.get("weights"), dict) else {}
    names = list(weights) or ([d["default_variant"]] if d.get("default_variant") else [])
    shapes = []
    for name in names:
        cases = d.get(name) if isinstance(d.get(name), list) else []
        first = cases[0] if cases and isinstance(cases[0], dict) else {}
        dims = first.get("dims") or {}
        shapes.append({
            "name": name, "weight": weights.get(name), "dtype": first.get("dtype"),
            "rtol": first.get("rtol"), "atol": first.get("atol"),
            "dims": dict(list(dims.items())[:_DIMS_SHOWN]), "n_dims": len(dims),
        })
    return {"default": d.get("default_variant"), "shapes": shapes}


def _baseline(ws: Path, run_dir: Path) -> list[dict]:
    out = []
    for p in sorted((ws / "test_kernels").glob("*")):
        if p.is_file() and p.suffix != ".pyc":
            out.append({"name": p.name, "path": _rel(p, run_dir), "bytes": p.stat().st_size,
                        "updated": p.stat().st_mtime})
    return out


def _first_line(text: str, limit: int = 240) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line[:limit]


def milestones(log: Path) -> dict:
    """What the agent did, in order: subagent tasks, commands by their description, what it
    said, and how background work ended. The last ``_MILESTONES`` of them, and counts."""
    items: list[dict] = []
    turns = 0
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            kind = e.get("type")
            if kind == "assistant" and e.get("parent_tool_use_id") is None:
                turns += 1
                for c in (e.get("message") or {}).get("content") or []:
                    if c.get("type") == "text" and c.get("text", "").strip():
                        items.append({"kind": "said", "text": _first_line(c["text"])})
                    elif c.get("type") == "tool_use":
                        inp = c.get("input") or {}
                        what = inp.get("description") or inp.get("command") or inp.get("file_path") or ""
                        items.append({"kind": "tool", "tool": c.get("name"), "text": str(what)[:240]})
            elif kind == "system" and e.get("subtype") == "task_notification":
                items.append({"kind": "done" if e.get("status") == "completed" else "stopped",
                              "text": _first_line(str(e.get("summary") or e.get("status") or ""))})
    return {"items": items[-_MILESTONES:], "total": len(items), "turns": turns}


def kernel(run_dir: Path, ws_root: Path, rel: str, calibration: Path | None = None) -> dict:
    """The panel for ``rel`` (``workspaces/<key>__<variant>``, relative to ``ws_root``)."""
    ws = (ws_root / rel).resolve()
    if not ws.is_relative_to(ws_root.resolve()) or not ws.is_dir():
        raise KeyError(rel)
    status = read_json(ws.with_name(ws.name + ".status.json"))
    log = ws / SESSION_LOG
    done = session_result(log) if "exit_code" in status else None
    started = (ws / "CLAUDE.md").stat().st_mtime if (ws / "CLAUDE.md").is_file() else None
    ended = log.stat().st_mtime if done and log.is_file() else None
    return {
        "workspace": rel,
        "started": started,
        "elapsed_s": status.get("seconds") or (round((ended or time.time()) - started) if started else None),
        "exit_code": status.get("exit_code"),
        "result": {"text": done.get("result"), "cost_usd": done.get("total_cost_usd"),
                   "turns": done.get("num_turns")} if done else None,
        "shapes": _shapes(ws),
        "profiles": _profiles(ws, run_dir),
        "baseline": _baseline(ws, run_dir),
        "progress": milestones(log),
        "session_path": _rel(log, run_dir) if log.is_file() else None,
        "unitrace": roofline.trials(ws),  # every trial's profiles: unitrace on a GPU, perf on a CPU
        "inmodel": inmodel.results(ws),
        "card": roofline.card(calibration),
    }
