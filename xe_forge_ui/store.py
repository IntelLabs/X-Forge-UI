"""The parts of a run directory shared by the launcher and the readers.

A launched run keeps one ``job.json`` and one ``attempts/NN/`` per launch. Runs created before
attempts existed keep those files in the run directory itself and read as a single attempt.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

JOB_FILE = "job.json"
SESSION_LOG = "claude-session.log"


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data: dict) -> None:
    """Atomically, so a reader never sees half a file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def attempt_path(run_dir: Path, n: int) -> Path:
    return run_dir / "attempts" / f"{n:02d}"


def attempt_dir(run_dir: Path, job: dict) -> Path:
    """The latest attempt's directory (the run directory itself for an old-layout run)."""
    attempts = job.get("attempts") or []
    return attempt_path(run_dir, attempts[-1]["n"]) if attempts else run_dir


def session_result(path: Path) -> dict | None:
    """The final ``result`` event of a stream-json log, read from its tail."""
    if not path.is_file():
        return None
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - (512 << 10)))
        tail = f.read()
    for line in reversed(tail.splitlines()):
        if b'"type":"result"' in line or b'"type": "result"' in line:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "result":
                return e
    return None
