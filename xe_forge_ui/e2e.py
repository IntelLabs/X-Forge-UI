"""What an end-to-end run has done so far, read from the files ``xe-forge run`` writes.

X-Forge records no step state, so each step is judged by the output it leaves. A step is done
when that output exists; the first one that is not is the one running (or the one that stopped).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from .store import SESSION_LOG, read_json, session_result

STEPS = ("setup", "patch", "capture", "name", "rows", "analyze", "inputs", "optimize", "collect", "fuse", "prove")
_OPTIONAL = ("setup", "patch", "rows", "fuse", "prove")
_INSTALL_LOG = "framework-install.log"
_LABELS = {"setup": "Install", "patch": "Patch framework", "capture": "Capture", "name": "Name ops", "rows": "Capture rows", "analyze": "Analyze", "inputs": "Choose inputs",
           "optimize": "Optimize", "collect": "Collect", "fuse": "Fuse", "prove": "Prove in model"}
_STEP_LOGS = {"setup": _INSTALL_LOG, "capture": "session.log", "name": "name/session.log", "inputs": "inputs/session.log",
              "fuse": "fuse/session.log", "prove": "prove/session.log"}
_MARKERS = ("capture.json", "names.json", "kernels.yaml", "results/SUMMARY.md")


def is_e2e(ws: Path) -> bool:
    if (ws / "capture.json").is_file():
        return True
    return (ws / "kernels.yaml").is_file() and (ws / "specs").is_dir()


def marker_files(ws: Path) -> list[Path]:
    return [ws / m for m in _MARKERS] + sorted(ws.glob("workspaces/*.status.json"))


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


_yaml_cache: dict[Path, tuple[float, dict]] = {}


def _manifest(path: Path) -> dict:
    m = _mtime(path)
    hit = _yaml_cache.get(path)
    if hit and hit[0] == m:
        return hit[1]
    try:
        data = yaml.safe_load(path.read_text()) if m else {}
    except (OSError, yaml.YAMLError):
        data = {}
    data = data if isinstance(data, dict) else {}
    _yaml_cache[path] = (m, data)
    return data


def _key(entry: dict) -> str:
    return Path(entry["spec"]).stem if entry.get("spec") else entry.get("name", "?")


def inputs_complete(ws: Path) -> bool:
    """The inputs agent answered and the manifest was written with its answer."""
    answer = ws / "inputs" / "inputs.json"
    manifest = ws / "kernels.yaml"
    return answer.is_file() and manifest.is_file() and _mtime(manifest) >= _mtime(answer)


def _kernel_state(ws: Path, rel: str, live: bool, newest: bool) -> tuple[str, dict]:
    """(state, status sidecar) of one kernel's workspace."""
    workspace = ws / rel
    status = read_json(workspace.with_name(workspace.name + ".status.json"))
    if status.get("skipped"):
        return "skipped", status
    if "exit_code" in status:
        if status["exit_code"] == 0:
            return "finished", status
        r = session_result(workspace / SESSION_LOG)
        if r and r.get("subtype") == "success" and not r.get("is_error"):
            return "finished", status
        if r and r.get("subtype") == "error_max_turns":
            return "turn limit", status
        return "error", status
    if workspace.is_dir():
        return ("running" if live and newest else "interrupted"), status
    return "pending", status


def _rows(ws: Path, base: str, phase: str, live: bool, trees: dict[str, dict]) -> list[dict]:
    manifest = _manifest(ws / base / "kernels.yaml" if base else ws / "kernels.yaml")
    prefix = f"{base}/workspaces" if base else "workspaces"
    rows, pending = [], []
    for e in manifest.get("kernels") or []:
        if not isinstance(e, dict) or not e.get("name"):
            continue
        key, variants = _key(e), e.get("variants") or []
        rel = f"{prefix}/{key}__{variants[0]}" if variants else None
        row = {"name": e["name"], "key": key, "phase": phase, "repo": e.get("repo"),
               "dsl": e.get("dsl"), "enabled": bool(e.get("enabled")), "reason": e.get("reason"),
               "priority": e.get("priority"), "variant": variants[0] if variants else None,
               "workspace": rel, "state": "skipped", "speedup": None, "n_trials": 0,
               "tree_id": None, "session": None, "outcome": None, "log": None,
               "exit_code": None, "seconds": None, "message": None, "cost_usd": None}
        rows.append(row)
        if row["enabled"] and rel:
            pending.append(row)
    in_flight = [r for r in pending if (ws / r["workspace"]).is_dir()
                 and not (ws / f"{r['workspace']}.status.json").is_file()]
    newest = max(in_flight, key=lambda r: _mtime(ws / r["workspace"]))["workspace"] if in_flight else None
    results = {f"{r.get('kernel')}__{r.get('variant')}": r for r in _summary_rows(ws, base)}
    for r in pending:
        r["state"], status = _kernel_state(ws, r["workspace"], live, r["workspace"] == newest)
        r.update(exit_code=status.get("exit_code"), seconds=status.get("seconds"))
        if (ws / f"{r['workspace']}.log").is_file():
            r["log"] = f"{r['workspace']}.log"
        if (ws / r["workspace"] / SESSION_LOG).is_file():
            r["session"] = r["workspace"] + "/" + SESSION_LOG
            # What the agent said last: why a kernel with no trial stopped (no GPU, a build).
            done = session_result(ws / r["workspace"] / SESSION_LOG) if "exit_code" in status else None
            if done:
                r.update(message=str(done.get("result") or "")[:4000] or None,
                         cost_usd=done.get("total_cost_usd"))
        tree = trees.get(r["workspace"])
        if tree:
            r.update(speedup=tree["best_speedup"], n_trials=tree["n_trials"], tree_id=tree["id"])
        elif r["state"] == "finished" and r["exit_code"] not in (None, 0):
            r["state"] = "error"  # the session ended cleanly, but stopped before any trial
        got = results.get(f"{r['name']}__{r['variant']}") or {}
        r.update(outcome=got.get("outcome"), patches=got.get("patches") or [],
                 mergeable=got.get("mergeable"), result=got.get("result"))
    return rows


def _summary_rows(ws: Path, base: str) -> list[dict]:
    import json

    path = ws / base / "results" / "summary.json" if base else ws / "results" / "summary.json"
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def kernels(ws: Path, live: bool, trees: dict[str, dict]) -> list[dict]:
    return _rows(ws, "", "kernels", live, trees) + _rows(ws, "fuse", "fusions", live, trees)


def _text(path: Path, limit: int = 1 << 20) -> str | None:
    try:
        return path.read_text(errors="replace")[:limit]
    except OSError:
        return None


def awaiting(ws: Path, spec: dict, status: str) -> bool:
    """Stopped after analysis, as asked, with no kernel started yet."""
    return status == "finished" and bool(spec.get("review") or spec.get("analyze_only")) \
        and (ws / "kernels.yaml").is_file() and not any((ws / "workspaces").glob("*__*"))


def steps(ws: Path, spec: dict, status: str, rows: list[dict]) -> list[dict]:
    live = status in ("running", "queued")
    enabled = [r for r in rows if r["enabled"] and r["workspace"] and r["phase"] == "kernels"]
    settled = [r for r in enabled if r["state"] in ("finished", "skipped", "error", "turn limit")]
    summary = ws / "results" / "SUMMARY.md"
    summary_text = _text(summary) or ""
    # Marked, not mtime-compared: a new attempt can touch kernels the summary already holds.
    built = read_json(ws / "setup" / "framework.json")
    done = {
        "setup": (ws / "framework-install.done").is_file() or bool(built),
        # every patch the capture asked for is in the stack, so it passed its check
        "patch": bool(patch_rounds(ws)) and all(r["stacked"] for r in patch_rounds(ws)),
        "capture": (ws / "capture.json").is_file(),
        "name": (ws / "names.json").is_file() or (ws / "analysis.json").is_file(),
        "rows": (ws / "rows" / "capture.json").is_file(),
        "analyze": (ws / "kernels.yaml").is_file(),
        "inputs": inputs_complete(ws) or ((ws / "kernels.yaml").is_file() and not enabled
                                          and (ws / "analysis.json").is_file()),
        "optimize": bool(enabled) and len(settled) == len(enabled),
        "collect": summary.is_file() and _mtime(summary) >= max(
            [_mtime(ws / f"{r['workspace']}.status.json") for r in settled] or [0.0]),
        "fuse": (ws / "fuse" / "results" / "SUMMARY.md").is_file() or "## Fusions" in summary_text,
        "prove": (ws / "prove" / "compare.md").is_file() or "## In model" in summary_text,
    }
    finished = status == "finished"
    awaiting_review = awaiting(ws, spec, status)
    wanted = [s for s in STEPS if s not in _OPTIONAL or spec.get(s) or (ws / s).is_dir()
              or (s == "patch" and bool(patch_rounds(ws)))
              or (s == "setup" and (ws / _INSTALL_LOG).is_file())]
    out, found_open = [], False
    for s in wanted:
        log = _STEP_LOGS.get(s)
        has_log = bool(log) and (ws / log).is_file()
        row = {"id": s, "label": _LABELS[s], "status": "pending", "detail": "",
               "log": log if has_log else None}
        if done[s]:
            row["status"] = "done"
        elif awaiting_review:
            row["status"] = "pending"
            row["detail"] = "waiting for you to choose kernels" if s == "optimize" else ""
        elif finished:
            row["status"], row["detail"] = "done", "nothing to do"
        elif not found_open:
            found_open = True
            if status == "queued":
                row["status"] = "pending"
            elif live:
                row["status"] = "running"
            else:
                row["status"] = "failed" if status == "failed" else "stopped"
        if s == "rows" and spec.get("rows"):
            got = 1 + len(list(ws.glob("rows/[0-9][0-9]/capture.json")))  # the anchor is the capture
            row["detail"] = (f"{len(spec['rows'])} rows merged" if done[s] else
                             f"{min(got, len(spec['rows']))} of {len(spec['rows'])} rows")
        if s == "setup" and (ws / "setup").is_dir():  # X-Forge's setup agent, not the UI's recipe
            row["label"] = "Set up framework"
            if (ws / "setup" / "session.log").is_file():
                row["log"] = "setup/session.log"
            if built:
                row["detail"] = (f"{built.get('version') or ''} from {built.get('source')}@{built.get('ref')}, "
                                 f"{str(built.get('commit'))[:12]}").strip()
            elif row["status"] == "running":
                row["detail"] = "X-Forge's agent is building the environment; a first build can take an hour"
        if s == "patch":
            rounds = patch_rounds(ws)
            row["log"] = rounds[-1]["log"] if rounds and rounds[-1]["log"] else None
            last = rounds[-1] if rounds else {}
            what = last.get("what") or "what the model needs"
            if last.get("stacked"):
                row["detail"] = (f"added support for {what}" if last.get("unsupported") == "model" else f"added {what}") + \
                    (f"; output check: {last['quality']}" if last.get("quality") else "; output check passed")
            elif row["status"] == "running":
                row["detail"] = f"the framework lacks {what}: X-Forge's agent is adding it"
            else:
                row["detail"] = f"the framework lacks {what}; the patch did not pass its check"
            if len(rounds) > 1:
                row["detail"] = f"{len(rounds)} patches; last: " + row["detail"]
        if s == "optimize" and enabled:
            row["detail"] = f"{len(settled)} of {len(enabled)} kernels"
        out.append(row)
    return out


def _archived(run_dir: Path) -> list[dict]:
    out = []
    for attempt in sorted((run_dir / "attempts").glob("*")):
        keep = attempt / "previous-logs"
        if not keep.is_dir():
            continue
        for p in sorted(keep.rglob("*session.log")):
            label = f"before attempt {int(attempt.name)} · {p.relative_to(keep)}"
            out.append({"path": str(p.relative_to(run_dir)), "label": label, "step": None})
    return out


def sessions(run_dir: Path, ws: Path, step_rows: list[dict], kernel_rows: list[dict]) -> list[dict]:
    out = []
    for s in step_rows:
        if s["log"]:
            out.append({"path": str((ws / s["log"]).relative_to(run_dir)), "label": s["label"],
                        "step": s["id"]})
    for p in sorted(ws.glob("patch-*/session.log")):
        out.append({"path": str(p.relative_to(run_dir)), "label": f"Capture · {p.parent.name}",
                    "step": "capture"})
    for r in kernel_rows:
        if r.get("session"):
            label = f"{'Fusion' if r['phase'] == 'fusions' else 'Kernel'} · {r['name']}"
            out.append({"path": str((ws / r["session"]).relative_to(run_dir)), "label": label,
                        "step": "optimize"})
    return out + _archived(run_dir)


def active_log(run_dir: Path, ws: Path, step_rows: list[dict], kernel_rows: list[dict]) -> str | None:
    """The log of whatever is running now, else the last one written."""
    for r in kernel_rows:
        if r["state"] == "running" and r.get("session"):
            return str((ws / r["session"]).relative_to(run_dir))
    current = next((s for s in step_rows if s["status"] == "running" and s["log"]), None)
    if current:
        return str((ws / current["log"]).relative_to(run_dir))
    logs = [ws / s["log"] for s in step_rows if s["log"]]
    logs += [ws / r["session"] for r in kernel_rows if r.get("session")]
    return str(max(logs, key=_mtime).relative_to(run_dir)) if logs else None


def _tokens(path: Path) -> dict | None:
    """A ``patch score`` record of a prove arm (``prove/tokens-B.json``, ``tokens-A.json``)."""
    rec = read_json(path) if path.is_file() else {}
    if not rec:
        return None
    q = rec.get("quantized") or None
    return {"pass": rec.get("pass"), "worst": rec.get("worst"), "reference": rec.get("reference"),
            "worst_step": (rec.get("steps") or {}).get("worst"), "problems": rec.get("problems") or [],
            "quantized": {k: q.get(k) for k in ("quantization", "gated", "worst", "error")} if q else None}


def in_model(ws: Path, summary_text: str) -> dict | None:
    """What proving the winning patches in the model found: SUMMARY.md's ``## In model``
    section (X-Forge frontend/prove.py), read into a verdict, with the patched arm's output
    scored again when the run patched its framework."""
    m = re.search(r"^## In model\n\n(.*?)(?=^## |\Z)", summary_text, re.M | re.S)
    if not m:
        return None
    body = m.group(1).strip()
    first = body.splitlines()[0] if body else ""
    state = "fail" if first.startswith("FAIL") else "not run" if first.startswith("not run") else "ok"
    total = re.search(r"total ([\d.]+) -> ([\d.]+) us", first)
    speed = re.search(r"\bx([\d.]+)", first.split(";")[0])
    return {"state": state, "text": body,
            "us_a": float(total.group(1)) if total else None, "us_b": float(total.group(2)) if total else None,
            "speedup": float(speed.group(1)) if speed and state == "ok" else None,
            "no_difference": "no difference" in first,
            "tokens_b": _tokens(ws / "prove" / "tokens-B.json"),
            "tokens_a": _tokens(ws / "prove" / "tokens-A.json")}


def knowledge_base(run_dir: Path) -> str | None:
    """What the capture told its agent to read first (``capture: <fw>'s knowledge base: <path|none>``
    in the newest attempt's log): X-Forge's knowledge base of the framework, if it has one."""
    for log in sorted(run_dir.glob("attempts/*/stdout.log"), reverse=True):
        text = _text(log, 4 << 20) or ""
        m = re.findall(r"^capture: .*?'s knowledge base: (.+)$", text, re.M)
        if m:
            return m[-1].strip()
    return None


def patch_rounds(ws: Path) -> list[dict]:
    """The framework patches the capture asked for (X-Forge frontend/cli.py ``capture``): each
    ``patch-N/`` holds what was missing (request.json), the patch agent's session, what the
    patch built (patch.json) and its check's verdict (quality.json for an image or video, the
    tokens for text). A patch that passed its check is listed in ``stack.json``."""
    stacked = {str(Path(p).name) for p in (read_json(ws / "stack.json").get("patches") or [])}
    out = []
    for d in sorted(ws.glob("patch-[0-9]*"), key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0):
        if not d.is_dir():
            continue
        req = read_json(d / "request.json")
        q = read_json(d / "quality.json")
        out.append({
            "name": d.name, "unsupported": req.get("unsupported"), "what": req.get("what"), "reason": req.get("reason"),
            "where": [str(w) for w in req.get("where") or []],  # where the capture found the gap
            "built": (d / "patch.json").is_file(), "stacked": d.name in stacked,
            "quality": q.get("verdict"), "stages": [
                {k: s.get(k) for k in ("stage", "role", "metric", "verdict", "why", "ab_worst")} | {
                    "reference": bool(s.get("reference_file") or s.get("reference"))}
                for s in q.get("stages") or [] if s.get("verdict") != "absent"],
            "log": f"{d.name}/session.log" if (d / "session.log").is_file() else None,
        })
    return out


def review(run_dir: Path) -> dict | None:
    """A person's verdict on what a vision run generated (the UI's own review.json)."""
    r = read_json(run_dir / "review.json")
    return r or None


def detail(run_dir: Path, ws: Path, spec: dict, status: str, trees: dict[str, dict]) -> dict:
    rows = kernels(ws, status in ("running", "queued"), trees)
    if status == "finished" and not awaiting(ws, spec, status):
        for r in rows:  # the run is over, so nothing is still to come
            if r["state"] == "pending":
                r["state"] = "not run"
    for r in rows:  # what the page asks /api/runs/{id}/file and the session picker for
        r["session_path"] = str((ws / r["session"]).relative_to(run_dir)) if r.get("session") else None
        r["log_path"] = str((ws / r["log"]).relative_to(run_dir)) if r.get("log") else None
    step_rows = steps(ws, spec, status, rows)
    kb = knowledge_base(run_dir)
    for s in step_rows:
        if s["id"] != "capture" or s["detail"]:
            continue
        if s["status"] == "running":
            s["detail"] = "running the model and recording which kernels it spends its time in"
        elif kb and kb != "none":  # X-Forge's notes on the framework, given to its capture agent
            s["detail"] = f"with X-Forge's notes for {Path(kb).name}"
    return {
        "steps": step_rows,
        "kernels": rows,
        "sessions": sessions(run_dir, ws, step_rows, rows),
        "active_log": active_log(run_dir, ws, step_rows, rows),
        "summary_md": _text(ws / "results" / "SUMMARY.md"),
        "fuse_summary_md": _text(ws / "fuse" / "results" / "SUMMARY.md"),
        "prove_md": _text(ws / "prove" / "compare.md"),
        "in_model": in_model(ws, _text(ws / "results" / "SUMMARY.md") or ""),
        "patches": patch_rounds(ws),
        "review": review(run_dir),
        "awaiting_review": awaiting(ws, spec, status),
    }
