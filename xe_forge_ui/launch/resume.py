"""Continue a stopped run in its own directory, using only what X-Forge's CLI already offers.

``xe-forge run`` keeps a finished capture and names, and ``xe-forge optimize`` runs the rest of
a manifest, but both overwrite logs, and a kernel that ended without a win is run again. This
module prepares the run directory so a new attempt does only the work that is left: logs are
copied aside, finished kernels are marked, and the command that repeats the least is chosen.
"""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

from .. import e2e
from ..store import SESSION_LOG, read_json, session_result, write_json
from .command import JobSpec

# What each step left behind: moved aside when it is redone.
REDO_PATHS = {
    "capture": ["capture.json", "captured.json", "raw", "launcher", "stack.json", "patch-*", "rows"],
    "name": ["names.json", "name"],
    "rows": ["rows"],  # the other rows' captures and their merge (xe-forge run --rows)
    "analyze": ["analysis.json", "kernels.yaml", "specs", "records"],
    "inputs": ["inputs/inputs.json"],
    "optimize": ["workspaces", "results"],
    "fuse": ["fuse"],
    "prove": ["prove"],
}
_REDOABLE = tuple(REDO_PATHS)


def redo_steps(redo: str | None, from_step: str | None) -> list[str]:
    for s in (redo, from_step):
        if s and s not in _REDOABLE:
            raise ValueError(f"unknown step {s!r}; one of {', '.join(_REDOABLE)}")
    if from_step:
        return list(_REDOABLE[_REDOABLE.index(from_step):])
    return [redo] if redo else []


def plan(job: JobSpec, ws: Path, redo: list[str], only: list[str] | None,
         again: list[str] | None = None) -> dict:
    """Which command continues this run. Reads only; call it before and after preparing."""
    upstream = bool(set(redo) & {"capture", "name", "rows", "analyze", "inputs"})
    inputs_done = e2e.inputs_complete(ws) and not upstream
    fuse_done = "fuse" not in redo and (ws / "fuse" / "results" / "SUMMARY.md").is_file()
    want_fuse = bool(job.fuse) and not fuse_done
    want_prove = bool(job.prove)
    notes = []
    if inputs_done and not (want_fuse or want_prove):
        mode = "optimize"
        notes.append("Runs only the kernels that are left, from the existing manifest.")
    else:
        mode = "run"
        if inputs_done:
            notes.append(
                "Fusion or prove is on, which only `xe-forge run` can do, and it asks the inputs "
                "agent again. If it picks other shapes, finished kernels may be run again."
            )
        else:
            notes.append("Keeps a finished capture and naming; the step that stopped starts over.")
    if again:
        notes.append(f"Runs again from scratch: {', '.join(again)} (their earlier work is moved "
                     "into this attempt's replaced/ folder).")
    return {
        "mode": mode,
        "analyze_only": bool(job.analyze_only or job.review) and not inputs_done,
        "fuse": want_fuse,
        "prove": want_prove,
        "only": list(only or []) or None,
        "redo": redo,
        "notes": notes,
    }


def session_logs(ws: Path) -> list[Path]:
    """Every session log and kernel log a new attempt could overwrite."""
    found: list[Path] = []
    for pattern in ("session.log", "*/session.log", "fuse/*/session.log",
                    SESSION_LOG, "workspaces/*/" + SESSION_LOG, "workspaces/*.log",
                    "fuse/workspaces/*/" + SESSION_LOG, "fuse/workspaces/*.log"):
        found += [Path(p) for p in glob.glob(str(ws / pattern)) if Path(p).is_file()]
    return sorted(set(found))


def keep_logs(ws: Path, attempt: Path) -> None:
    dest = attempt / "previous-logs"
    for log in session_logs(ws):
        target = dest / log.relative_to(ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, target)


def _ended_normally(workspace: Path) -> bool:
    r = session_result(workspace / SESSION_LOG)
    return bool(r) and r.get("subtype") == "success" and not r.get("is_error")


def _has_trials(workspace: Path) -> bool:
    """Whether the session recorded any trial (``trials/<kernel>/state.json``)."""
    for state in workspace.glob("trials*/*/state.json"):
        if (read_json(state).get("trials") or {}):
            return True
    return False


def mark_finished_kernels(ws: Path) -> list[str]:
    """A session that ended normally without a win is done, yet X-Forge records it as a
    failure and would run it again. Record it as finished, keeping the original exit code.

    Only when it tried something: a session that stopped before its first trial (no GPU, a
    build that failed) was blocked, not beaten, and must run again once the cause is fixed --
    so a mark this made on one before is undone (seen in a real run)."""
    marked = []
    for root in (ws / "workspaces", ws / "fuse" / "workspaces"):
        for status_file in sorted(root.glob("*.status.json")):
            status = read_json(status_file)
            code = status.get("exit_code")
            workspace = status_file.with_name(status_file.name[: -len(".status.json")])
            if "ui_original_exit_code" in status and not _has_trials(workspace):
                restored = {k: v for k, v in status.items() if not k.startswith("ui_")}
                write_json(status_file, {**restored, "exit_code": status["ui_original_exit_code"]})
                continue
            if code in (None, 0) or not _ended_normally(workspace) or not _has_trials(workspace):
                continue
            write_json(status_file, {**status, "exit_code": 0, "ui_original_exit_code": code,
                                     "ui_note": "session finished without a win"})
            marked.append(workspace.name)
    return marked


def kernel_paths(ws: Path, keys: list[str]) -> list[Path]:
    """A kernel's workspaces, status sidecars and logs, for each key (``<name>`` of kernels.yaml,
    in the kernel or the fusion manifest)."""
    out: list[Path] = []
    for root in (ws / "workspaces", ws / "fuse" / "workspaces"):
        for key in keys:
            out += [Path(p) for p in glob.glob(str(root / f"{glob.escape(key)}__*"))]
    return sorted(set(out))


def redo_kernels(ws: Path, attempt: Path, keys: list[str]) -> list[str]:
    """Move these kernels' work into the attempt's ``replaced/`` so X-Forge runs them again
    (it keeps every workspace whose status says exit 0)."""
    dest, moved = attempt / "replaced", []
    for src in kernel_paths(ws, keys):
        target = dest / src.relative_to(ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), target)
        moved.append(str(src.relative_to(ws)))
    return moved


def move_aside(ws: Path, attempt: Path, steps: list[str]) -> None:
    dest = attempt / "replaced"
    for step in steps:
        for pattern in REDO_PATHS[step]:
            for src in glob.glob(str(ws / pattern)):
                target = dest / Path(src).relative_to(ws)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, target)
        if step == "optimize":
            for side in glob.glob(str(ws / "workspaces*")):
                if Path(side).exists() and Path(side) != ws / "workspaces":
                    shutil.move(side, dest / Path(side).name)
