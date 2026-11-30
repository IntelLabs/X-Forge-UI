"""Find X-Forge run directories and read what they measured.

A run directory is an X-Forge workspace, or a UI-launched run whose ``workspace/`` is
one. Everything here reads the files X-Forge writes -- ``trials/<kernel>/state.json``,
``claude-session.log``, ``config.yaml``, ``test_kernels/``, ``output/`` -- and never
imports ``xe_forge``.
"""

from __future__ import annotations

import base64
import glob
import json
import re
import time
from pathlib import Path

import yaml

from . import e2e, store
from .config import Settings
from .store import JOB_FILE, SESSION_LOG, session_result

_LIVE = ("running", "queued")
_SKIP_DIRS = {
    "trials", "test_kernels", "profiles", "knowledge_base", "output", "experiments",
    "__pycache__", "node_modules", "attempts", "repos",
}
_RECENT_S = 600  # a run with no result whose files changed this recently is treated as live


# --------------------------------------------------------------------------- ids


def encode_id(path: Path) -> str:
    return base64.urlsafe_b64encode(str(path).encode()).decode().rstrip("=")


def decode_id(run_id: str, settings: Settings) -> Path:
    pad = "=" * (-len(run_id) % 4)
    try:
        path = Path(base64.urlsafe_b64decode(run_id + pad).decode()).resolve()
    except Exception as e:  # noqa: BLE001
        raise KeyError(run_id) from e
    if not any(_is_under(path, base) for base in scan_bases(settings)) or not is_run_dir(path):
        raise KeyError(run_id)
    return path


def _is_under(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- discovery


def scan_bases(settings: Settings) -> list[Path]:
    bases = []
    for pattern in settings.scan_roots:
        pat = str(settings.resolve(pattern))
        bases.extend(Path(p).resolve() for p in glob.glob(pat) if Path(p).is_dir())
    bases.append(settings.runs_path.resolve())
    return list(dict.fromkeys(bases))


def is_run_dir(p: Path) -> bool:
    return (p / SESSION_LOG).is_file() or (p / "trials").is_dir() or (p / JOB_FILE).is_file() \
        or e2e.is_e2e(p)


def discover(settings: Settings, max_depth: int = 3) -> list[Path]:
    found: list[Path] = []
    for base in scan_bases(settings):
        frontier = [(base, 0)]
        while frontier:
            d, depth = frontier.pop()
            if is_run_dir(d):
                found.append(d)
                continue
            if depth >= max_depth:
                continue
            try:
                children = [c for c in d.iterdir() if c.is_dir()]
            except OSError:
                continue
            for c in children:
                if c.name.startswith(".") or c.name in _SKIP_DIRS:
                    continue
                frontier.append((c, depth + 1))
    return found


def workspace_of(run_dir: Path) -> Path:
    ws = run_dir / "workspace"
    return ws if (run_dir / JOB_FILE).is_file() else run_dir


# --------------------------------------------------------------------------- trials


def rank(trial: dict) -> tuple[float, int, float] | None:
    """Mirror of ``xe_forge.core.trial_manager._rank``: how a trial orders, or None.

    Correct trials only; a gated trial (both times, no ratio) ranks at parity; on equal
    rank a measured result wins and then the faster time.
    """
    if trial.get("correctness") != "pass" or trial.get("validation") == "fail":
        return None
    us = trial.get("triton_us")
    neg_us = -float(us) if us is not None else float("-inf")
    if trial.get("speedup") is not None:
        return (float(trial["speedup"]), 1, neg_us)
    if trial.get("baseline_us") is not None and us is not None:
        return (1.0, 0, neg_us)
    return None


def _trial_order(tid: str) -> int:
    try:
        return int(tid.lstrip("t"))
    except ValueError:
        return 1 << 30


def outcome(trial: dict) -> str:
    """One word for how a trial came out, for colouring."""
    if trial.get("validation") == "fail" or trial.get("status") == "failed":
        return "failed"
    if trial.get("correctness") == "fail":
        return "incorrect"
    r = rank(trial)
    if r is None:
        return "pending"
    if r[1] == 0:
        return "parity"
    if r[0] > 1.0:
        return "win"
    if r[0] < 1.0:
        return "regression"
    return "parity"


def read_state(path: Path) -> dict | None:
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    for t in state.get("trials", {}).values():
        if "pytorch_us" in t and "baseline_us" not in t:
            t["baseline_us"] = t.pop("pytorch_us")
    return state


def kernel_tree(state: dict, workspace: str = "") -> dict:
    trials = []
    for tid in sorted(state.get("trials", {}), key=_trial_order):
        t = state["trials"][tid]
        trials.append({
            "id": tid,
            "parent": t.get("parent"),
            "file": t.get("file"),
            "strategy": t.get("strategy", ""),
            "correctness": t.get("correctness"),
            "validation": t.get("validation"),
            "speedup": t.get("speedup"),
            "baseline_us": t.get("baseline_us"),
            "time_us": t.get("triton_us"),
            "status": t.get("status"),
            "verdict": t.get("verdict"),
            "outcome": outcome(t),
        })
    ranked = [(rank(state["trials"][t["id"]]), t["id"]) for t in trials]
    ranked = [r for r in ranked if r[0] is not None]
    best = state.get("best_trial") or (max(ranked)[1] if ranked else None)
    best_t = next((t for t in trials if t["id"] == best), None)
    baseline = state.get("baseline_us")
    if isinstance(baseline, list):
        baseline = baseline[0] if baseline else None
    if baseline is None and best_t:
        baseline = best_t["baseline_us"]
    return {
        "id": f"{workspace}:{state.get('kernel_name')}",
        "workspace": workspace,
        "kernel": state.get("kernel_name"),
        "baseline_type": state.get("baseline_type"),
        "baseline_file": state.get("pytorch_file"),
        "baseline_us": baseline,
        "best_trial": best,
        "best_speedup": best_t["speedup"] if best_t else None,
        "best_us": best_t["time_us"] if best_t else None,
        "best_outcome": best_t["outcome"] if best_t else None,
        "n_trials": len(trials),
        "n_pass": sum(1 for t in trials if t["correctness"] == "pass"),
        "trials": trials,
    }


# --------------------------------------------------------------------------- session log


def _short(value, limit: int = 400) -> str:
    s = value if isinstance(value, str) else json.dumps(value)
    return s if len(s) <= limit else s[:limit] + f"… (+{len(s) - limit} chars)"


def _tool_summary(name: str, inp: dict) -> str:
    for key in ("command", "description", "file_path", "pattern", "prompt", "url"):
        if key in inp:
            return _short(str(inp[key]), 300)
    return _short(inp, 300)


def parse_session_event(e: dict) -> list[dict]:
    """Turn one stream-JSON line into zero or more timeline entries. An entry a helper agent
    produced (claude's ``parent_tool_use_id``: the Task/Agent call that started it) carries that
    call's id as ``parent``, so the page can fold it under the call."""
    out = _parse_session_event(e)
    parent = e.get("parent_tool_use_id")
    if parent:
        for x in out:
            x["parent"] = parent
    return out


def _parse_session_event(e: dict) -> list[dict]:
    t, st = e.get("type"), e.get("subtype")
    out: list[dict] = []
    if t == "system" and st == "init":
        out.append({"kind": "init", "text": f"session started · model {e.get('model', '?')}"})
    elif t == "system" and st in ("task_started", "task_notification"):
        desc = e.get("description") or e.get("summary") or e.get("status") or ""
        out.append({"kind": "task", "text": f"{st.replace('_', ' ')}: {_short(desc, 200)}"})
    elif t == "system" and st == "compact_boundary":
        out.append({"kind": "info", "text": "context compacted"})
    elif t == "assistant":
        for b in e.get("message", {}).get("content", []):
            if b.get("type") == "text" and b.get("text", "").strip():
                out.append({"kind": "text", "text": b["text"]})
            elif b.get("type") == "tool_use":
                inp = b.get("input") or {}
                helper = inp.get("subagent_type") if b.get("name") in ("Task", "Agent") else None
                out.append({
                    "kind": "tool",
                    "tool": b.get("name"),
                    "id": b.get("id"),
                    "text": _tool_summary(b.get("name", ""), inp),
                    **({"agent": helper} if helper else {}),  # a helper agent dispatched here
                })
    elif t == "user":
        content = e.get("message", {}).get("content")
        for b in content if isinstance(content, list) else []:
            if b.get("type") == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                out.append({
                    "kind": "result",
                    "id": b.get("tool_use_id"),
                    "error": bool(b.get("is_error")),
                    "text": _short(c or "", 2000),
                })
    elif t == "result":
        out.append({
            "kind": "done",
            "error": bool(e.get("is_error")) or st != "success",
            "text": _short(e.get("result", ""), 4000),
            "duration_ms": e.get("duration_ms"),
            "num_turns": e.get("num_turns"),
        })
    return out


def read_session(path: Path, offset: int = 0, max_bytes: int = 4 << 20) -> tuple[list[dict], int]:
    """Timeline entries from byte *offset*; returns the offset after the last full line."""
    if not path.is_file():
        return [], offset
    with path.open("rb") as f:
        f.seek(offset)
        chunk = f.read(max_bytes)
    end = chunk.rfind(b"\n")
    if end < 0:
        return [], offset
    events = []
    for line in chunk[: end + 1].splitlines():
        try:
            events.extend(parse_session_event(json.loads(line)))
        except ValueError:
            if line.strip():
                events.append({"kind": "raw", "text": _short(line.decode(errors="replace"))})
    return events, offset + end + 1


# --------------------------------------------------------------------------- run summary


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


_read_json = store.read_json


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def state_files(ws: Path) -> list[Path]:
    return sorted((ws / "trials").glob("*/state.json"))


def _tree_sources(ws: Path, is_e2e: bool) -> list[tuple[Path, str]]:
    """(state.json, workspace relative to ``ws``) for every trial tree of the run."""
    if not is_e2e:
        return [(p, "") for p in state_files(ws)]
    out = []
    for pattern in ("workspaces/*/trials*/*/state.json", "fuse/workspaces/*/trials*/*/state.json"):
        for p in sorted(ws.glob(pattern)):
            out.append((p, str(p.parent.parent.parent.relative_to(ws))))
    return out


def _trees(ws: Path, is_e2e: bool) -> list[dict]:
    pairs = ((read_state(p), rel) for p, rel in _tree_sources(ws, is_e2e))
    return [kernel_tree(s, rel) for s, rel in pairs if s]


def kernel_speedups(ws: Path) -> dict[str, float]:
    """Each e2e kernel's best correct speedup so far, by its manifest name."""
    by_ws = {t["workspace"]: t for t in _trees(ws, True)}
    rows = e2e.kernels(ws, False, by_ws)[::-1]  # a kernel wins over a fusion of the same name
    return {r["name"]: r["speedup"] for r in rows
            if isinstance(r.get("speedup"), (int, float))}


def _is_e2e(job: dict, ws: Path) -> bool:
    return (job.get("kind") == "e2e") or (not job and e2e.is_e2e(ws))


def attempt_of(run_dir: Path) -> Path:
    return store.attempt_dir(run_dir, store.read_json(run_dir / JOB_FILE))


def _signature(run_dir: Path) -> tuple:
    ws = workspace_of(run_dir)
    job = store.read_json(run_dir / JOB_FILE)
    attempt = store.attempt_dir(run_dir, job)
    files = [run_dir / JOB_FILE, attempt / "exit_code", attempt / "started", ws / SESSION_LOG, run_dir / "review.json"]
    is_e2e = _is_e2e(job, ws)
    files += [p for p, _ in _tree_sources(ws, is_e2e)]
    if is_e2e:
        files += e2e.marker_files(ws)
    return tuple((str(f), _mtime(f)) for f in files)


_cache: dict[Path, tuple[tuple, dict]] = {}


def summarize(run_dir: Path, settings: Settings, slurm_active: dict | None = None) -> dict:
    sig = _signature(run_dir)
    hit = _cache.get(run_dir)
    if hit and hit[0] == sig and hit[1]["status"] not in _LIVE:
        return hit[1]
    summary = _summarize(run_dir, settings, slurm_active)
    _cache[run_dir] = (sig, summary)
    return summary


def _input_kernel_name(tk: Path) -> str | None:
    """The kernel a workspace was prepared for, before any trial exists."""
    for p in sorted(tk.glob("*")) if tk.is_dir() else []:
        if p.suffix in (".py", ".cpp", ".cu") and not p.stem.endswith("_pytorch"):
            return p.stem
    return None


def _summarize(run_dir: Path, settings: Settings, slurm_active: dict | None) -> dict:
    from .launch import job_status  # local import: launch does not depend on runs

    ws = workspace_of(run_dir)
    job = _read_json(run_dir / JOB_FILE)
    spec = job.get("spec", {})
    cfg = _read_yaml(ws / "config.yaml")
    is_e2e = _is_e2e(job, ws)
    trees = _trees(ws, is_e2e)

    name = (
        spec.get("model")
        or (_e2e_name(ws) if is_e2e else None)
        or spec.get("kernel_name")
        or (trees[0]["kernel"] if trees else None)
        or next((p.stem for p in sorted((ws / "test_kernels").glob("*.yaml"))), None)
        or _input_kernel_name(ws / "test_kernels")
        or run_dir.name
    )
    variant = spec.get("variant")
    if not variant and "__" in run_dir.parent.name:
        variant = run_dir.parent.name.split("__", 1)[1]

    result = session_result(ws / SESSION_LOG)
    if job:
        status = job_status(run_dir, job)
    elif is_e2e and (ws / "results" / "SUMMARY.md").is_file():
        status = "finished"
    elif is_e2e:
        newest = max([_mtime(p) for p in e2e.marker_files(ws)] + [_mtime(ws / "session.log")])
        status = "running" if time.time() - newest < _RECENT_S else "stopped"
    elif result is not None:
        status = "failed" if result.get("is_error") or result.get("subtype") != "success" else "finished"
    elif slurm_active and run_dir.name in slurm_active:
        status = "queued" if slurm_active[run_dir.name] == "PENDING" else "running"
    else:
        latest = max([_mtime(ws / SESSION_LOG)] + [_mtime(p) for p in state_files(ws)])
        status = "running" if latest and time.time() - latest < _RECENT_S else "stopped"

    problem = None
    if is_e2e and status == "finished":
        # `xe-forge run` exits 0 with a summary even when no kernel session could start, so a
        # clean exit is not a finished run when every session it started failed before a trial.
        problem = _all_sessions_failed(ws, trees)
        if problem:
            status = "failed"
    elif is_e2e and status == "failed":
        problem = _forge_error(run_dir)

    best = None
    for tree in trees:
        if tree["best_trial"] is None:
            continue
        cand = {
            "workspace": tree["workspace"],
            "kernel": tree["kernel"],
            "trial": tree["best_trial"],
            "speedup": tree["best_speedup"],
            "baseline_us": tree["baseline_us"],
            "best_us": tree["best_us"],
            "outcome": tree["best_outcome"],
        }
        if best is None or (cand["speedup"] or 0) > (best["speedup"] or 0):
            best = cand

    created = job.get("created") or min(
        [t for t in (_mtime(ws / "CLAUDE.md"), _mtime(ws / "config.yaml"), _mtime(run_dir)) if t]
        or [0.0]
    )
    updated = max([m for _, m in _signature(run_dir)] or [0.0])
    try:
        rel = str(run_dir.relative_to(settings.root))
    except ValueError:
        rel = str(run_dir)
    attempts = job.get("attempts") or []
    return {
        "id": encode_id(run_dir),
        "kind": "e2e" if is_e2e else "kernel",
        "framework": spec.get("framework"),
        "target": job.get("target"),
        "attempt": attempts[-1]["n"] if attempts else None,
        "n_attempts": len(attempts),
        "path": str(run_dir),
        "rel": rel,
        "name": name,
        "dsl": spec.get("dsl") or cfg.get("dsl"),
        "device": spec.get("device") or cfg.get("device"),
        "engine": spec.get("engine") or ("claude" if (ws / SESSION_LOG).exists() else None),
        "variant": variant,
        "launcher": job.get("launcher") or ("slurm" if run_dir.name.isdigit() else None),
        "handle": job.get("handle") or ({"job_id": run_dir.name} if run_dir.name.isdigit() else {}),
        "status": status,
        "problem": problem,
        "created": created,
        "updated": updated or created,
        "duration_ms": result.get("duration_ms") if result else None,
        "num_turns": result.get("num_turns") if result else None,
        "best": best,
        "n_trials": sum(t["n_trials"] for t in trees),
        "n_pass": sum(t["n_pass"] for t in trees),
        "kernels": [t["kernel"] for t in trees],
        "ui_launched": bool(job),
        "can_continue": bool(job) and status not in (*_LIVE, "finished"),
        "workload": spec.get("workload") or "text",
        # an image or video run that finished: has a person looked at what it generated?
        "review": (store.read_json(run_dir / "review.json") or {}).get("verdict")
        if spec.get("workload") == "vision" else None,
    }


def session_stop_reason(workspace: Path, log: Path | None = None) -> str:
    """Why one kernel session stopped, in a line: the verdict X-Forge's benchmark gave
    (``VERDICT: BASELINE_NOT_CAPTURED_KERNEL``, with its ``Error:`` line), else the first sentence
    of the agent's final report, else the last meaningful line of its log."""
    done = store.session_result(workspace / store.SESSION_LOG) or {}
    text = str(done.get("result") or "")
    verdict = re.search(r"VERDICT:\s*([A-Z_]+)", text)
    if verdict:
        err = re.search(r"Error:\s*([^\n`]+)", text)
        return verdict.group(1) + (f": {err.group(1).strip()[:240]}" if err else "")
    # the first line of prose: a heading ("## Status") or a code fence says nothing by itself
    first = next((ln.strip(" *") for ln in text.splitlines()
                  if ln.strip(" *") and not ln.lstrip().startswith(("#", "```", "|"))), "")
    if first:
        return re.split(r"(?<=[.!?])\s", first, maxsplit=1)[0][:240]
    try:
        lines = (log.read_text(errors="replace").splitlines() if log else [])
    except OSError:
        lines = []
    # a separator or a table border says nothing
    return next((ln.strip()[:240] for ln in reversed(lines) if re.search(r"[A-Za-z]{3}", ln)), "")


def _forge_error(run_dir: Path) -> str | None:
    """Why X-Forge itself stopped (its exit was not 0): the last line of the attempt's log in
    X-Forge's own "<step>: <what>" form, shortened -- e.g. prove's "arms ran different work"."""
    try:
        lines = stdout_path(run_dir).read_text(errors="replace").splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        s = ln.strip()
        if re.match(r"^[a-z][a-z ]{1,40}: \S", s) and not s.startswith(("run: /", "capture parse:", "+ ")):
            return s if len(s) <= 200 else s[:160].rstrip() + " … (the whole line is in the attempt's log)"
    return None


def _all_sessions_failed(ws: Path, trees: list[dict]) -> str | None:
    """Why the run's kernel sessions all failed, when they did: none recorded a trial and every
    one exited non-zero. Each session's reason (session_stop_reason), the same ones counted once."""
    sidecars = sorted(ws.glob("workspaces/*.status.json")) + sorted(ws.glob("fuse/workspaces/*.status.json"))
    started = [p for p in sidecars if not store.read_json(p).get("skipped")]
    if not started or any(t["n_trials"] for t in trees):
        return None
    codes = [store.read_json(p).get("exit_code") for p in started]
    if any(c in (0, None) for c in codes):
        return None
    reasons: dict[str, list[str]] = {}
    for p in started:
        name = p.name.removesuffix(".status.json")
        log = Path(str(store.read_json(p).get("log") or p.with_suffix("").with_suffix(".log")))
        why = (session_stop_reason(p.with_name(name), log) or "no reason recorded").rstrip(" .")
        key = why.split(":")[0] if re.match(r"^[A-Z_]+:", why) else why
        reasons.setdefault(key, []).append(f"{name.split('__')[0]}: {why}")
    parts = [items[0] + (f" (and {len(items) - 1} more the same)" if len(items) > 1 else "") for items in reasons.values()]
    return f"all {len(started)} kernel sessions failed before a trial. " + "; ".join(parts)


def _first_line(path: Path) -> str | None:
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def _e2e_name(ws: Path) -> str | None:
    """The model of a run not launched from here, from its capture's meta file."""
    model = _read_json(ws / "raw" / "meta.json").get("model")
    return model.get("name") if isinstance(model, dict) else None


def detail(run_dir: Path, settings: Settings) -> dict:
    ws = workspace_of(run_dir)
    summary = summarize(run_dir, settings)
    job = _read_json(run_dir / JOB_FILE)
    is_e2e = summary["kind"] == "e2e"
    trees = _trees(ws, is_e2e)
    attempt = store.attempt_dir(run_dir, job)
    out = {
        **summary,
        "trees": trees,
        "job": job or None,
        "has_session": (ws / SESSION_LOG).is_file(),
        "has_stdout": (attempt / "stdout.log").is_file(),
        "script_path": str((attempt / "launch.sh").relative_to(run_dir)) if job else None,
        "metrics_library": _first_line(attempt / "metrics-library"),
        "attempts": job.get("attempts") or [],
        "artifacts": artifacts(run_dir),
        "inputs": inputs(run_dir),
        "e2e": None,
        "sessions": [],
    }
    if is_e2e:
        spec = job.get("spec") or {}
        by_ws = {t["workspace"]: t for t in trees}
        info = e2e.detail(run_dir, ws, spec, summary["status"], by_ws)
        out["e2e"] = info
        out["has_session"] = bool(info["sessions"])
        out["sessions"] = info["sessions"]
        if info["awaiting_review"]:
            out["can_continue"] = True
    else:
        main = [{"path": str((ws / SESSION_LOG).relative_to(run_dir)), "label": "Latest session",
                 "step": None}] if out["has_session"] else []
        out["sessions"] = main + e2e._archived(run_dir)
    return out


def artifacts(run_dir: Path) -> list[dict]:
    ws = workspace_of(run_dir)
    out = []
    is_e2e = _is_e2e(_read_json(run_dir / JOB_FILE), ws)
    for sub in ("results", "prove", "fuse/results") if is_e2e else ("output", "profiles"):
        d = ws / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out.append({"path": str(p.relative_to(run_dir)), "size": p.stat().st_size})
            if len(out) > 400:
                return out
    return out


def inputs(run_dir: Path) -> list[dict]:
    """The kernel, reference and spec the run started from (workspace test_kernels/)."""
    ws = workspace_of(run_dir)
    if _is_e2e(_read_json(run_dir / JOB_FILE), ws):
        files = [ws / n for n in ("kernels.yaml", "analysis.json", "names.json", "inputs/inputs.json",
                                  "launcher/run.sh", "prompt.md")]
        return [{"path": str(p.relative_to(run_dir)), "name": p.name, "size": p.stat().st_size}
                for p in files if p.is_file()]
    d = ws / "test_kernels"
    if not d.is_dir():
        return []
    return [
        {"path": str(p.relative_to(run_dir)), "name": p.name, "size": p.stat().st_size}
        for p in sorted(d.iterdir())
        if p.is_file()
    ]


MEDIA = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".gif": "image",
         ".mp4": "video", ".webm": "video", ".mov": "video", ".wav": "audio"}


def _output_group(name: str) -> tuple[str, str, int]:
    """(group key, label, order) of an X-Forge output's name (frontend/cli.py _collect_outputs:
    "<parent>-<dir>-" of where the model wrote it): the capture, a prove arm, or a result."""
    if name.startswith("raw-"):
        return "capture", "The capture (the model as it was)", 0
    m = re.match(r"^(?:prove-)?([AB])(?:-r(\d+)|-(check))?(?:-raw)?-", name)
    if m:
        arm, rep, check = m.group(1), m.group(2), m.group(3)
        which = "without the patches" if arm == "A" else "with the patches"
        if check:  # the short correctness run of an arm, not a timed capture
            return f"check-{arm}", f"Check run, {which} ({arm})", 5 if arm == "A" else 6
        return f"arm-{arm}", f"In the model, {which} ({arm}{f', capture {int(rep)}' if rep else ''})", 1 if arm == "A" else 2
    m = re.match(r"^(.+?)-output-", name)
    if m:
        return f"result-{m.group(1)}", f"Result: {m.group(1)}", 3
    return "run", "The run", 4


def outputs(run_dir: Path) -> list[dict]:
    """What the model generated (``workspace/outputs/``, gathered by X-Forge), and what the run
    started from (``inputs/images``, ``inputs/videos``), for a person to look at."""
    out = []
    for p in sorted((run_dir / "inputs").glob("*/*")):
        kind = MEDIA.get(p.suffix.lower())
        if kind and p.is_file() and p.parent.name in ("images", "videos"):
            out.append({"path": str(p.relative_to(run_dir)), "name": p.name, "kind": kind, "group": "input",
                        "label": "What the run started from", "order": -1, "bytes": p.stat().st_size})
    ws = workspace_of(run_dir)
    found = [p for p in sorted((ws / "outputs").iterdir())] if (ws / "outputs").is_dir() else []
    # X-Forge gathers outputs/ once, right after the capture: the prove arms' are made later and
    # are read where they were written, under the names its _collect_outputs gives them.
    named = {p.name for p in found}
    later = []
    for place in sorted(ws.glob("prove/*/raw")) + sorted(ws.glob("prove/*")):
        if not place.is_dir():
            continue
        for p in sorted(place.iterdir()):
            name = f"{place.parent.name}-{place.name}-{p.name}"
            if p.is_file() and p.suffix.lower() in MEDIA and p.stat().st_size >= 1024 and name not in named:
                named.add(name)
                later.append((p, name))
    for p, name in [(p, p.name) for p in found] + later:
        kind = MEDIA.get(p.suffix.lower()) or ("array" if p.suffix == ".npy" else None)
        if kind and p.is_file():
            key, label, order = _output_group(name)
            out.append({"path": str(p.relative_to(run_dir)), "name": name, "kind": kind, "group": key,
                        "label": label, "order": order, "bytes": p.stat().st_size})
    return sorted(out, key=lambda o: (o["order"], o["name"]))


def safe_file(run_dir: Path, rel: str) -> Path:
    p = (run_dir / rel).resolve()
    if not _is_under(p, run_dir) or not p.is_file():
        raise KeyError(rel)
    return p


def session_path(run_dir: Path, log: str | None) -> Path:
    """The session log to show: a path inside the run, else the run's own main log."""
    if log:
        p = (run_dir / log).resolve()
        if not _is_under(p, run_dir.resolve()) or not p.name.endswith(".log"):
            raise KeyError(log)
        return p
    return workspace_of(run_dir) / SESSION_LOG


def stdout_path(run_dir: Path) -> Path:
    return attempt_of(run_dir) / "stdout.log"


def trial_source(run_dir: Path, kernel: str, trial_id: str | None, workspace: str | None = None) -> dict:
    """Source of one trial (or of the baseline when *trial_id* is None) as text."""
    ws = workspace_of(run_dir)
    if workspace:
        ws = (ws / workspace).resolve()
        if not _is_under(ws, run_dir.resolve()):
            raise KeyError(workspace)
    kdir = next((d / kernel for d in [ws / "trials", *sorted(ws.glob("trials*"))]
                 if (d / kernel / "state.json").is_file()), ws / "trials" / kernel)
    state = read_state(kdir / "state.json")
    if state is None:
        raise KeyError(kernel)
    if trial_id is None:
        rel = state.get("pytorch_file")
        if not rel:
            raise KeyError("baseline")
        path = Path(rel) if Path(rel).is_absolute() else ws / rel
    else:
        trial = state.get("trials", {}).get(trial_id)
        if trial is None:
            raise KeyError(trial_id)
        path = kdir / trial["file"]
    path = path.resolve()
    if not (_is_under(path, run_dir.resolve()) or _is_under(path, ws.resolve())):
        raise KeyError(str(path))
    return {"name": path.name, "text": _read_source(path)}


def _read_source(path: Path, limit: int = 2 << 20) -> str:
    if path.is_dir():
        parts = []
        for p in sorted(x for x in path.rglob("*") if x.is_file()):
            parts.append(f"// ===== {p.relative_to(path)} =====\n{p.read_text(errors='replace')}")
        return "\n".join(parts)[:limit]
    if not path.is_file():
        return ""
    return path.read_text(errors="replace")[:limit]
