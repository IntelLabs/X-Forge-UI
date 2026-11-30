"""Server-sent events for one run: new session entries, stdout lines, trial-tree changes.

Nothing in X-Forge pushes progress, so this polls the files it writes: the session log
and ``stdout.log`` are tailed by byte offset, and a ``state`` event is sent whenever the
run summary (status, trial count, best) changes.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from . import runs
from .config import Settings

POLL_S = 1.0
_LIVE = ("running", "queued")


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _tail_text(path: Path, offset: int, max_bytes: int = 1 << 20) -> tuple[str, int]:
    if not path.is_file():
        return "", offset
    with path.open("rb") as f:
        size = f.seek(0, 2)
        if size < offset:  # truncated or replaced
            offset = 0
        f.seek(offset)
        chunk = f.read(max_bytes)
    return chunk.decode(errors="replace"), offset + len(chunk)


async def stream(
    run_dir: Path, settings: Settings, session_offset: int, stdout_offset: int, log: str | None = None
):
    session_file = runs.session_path(run_dir, log)
    last_key = None
    idle = 0
    while True:
        events, session_offset = runs.read_session(session_file, session_offset)
        if events:
            yield _sse("session", {"events": events, "offset": session_offset})
        text, stdout_offset = _tail_text(runs.stdout_path(run_dir), stdout_offset)
        if text:
            yield _sse("stdout", {"text": text, "offset": stdout_offset})
        summary = runs.summarize(run_dir, settings)
        key = (summary["status"], summary["n_trials"], summary["n_pass"], summary["updated"],
               json.dumps(summary["best"], sort_keys=True))
        if key != last_key:
            last_key = key
            yield _sse("state", runs.detail(run_dir, settings))
        if summary["status"] not in _LIVE and not events and not text:
            idle += 1
            if idle > 3:
                yield _sse("end", {"status": summary["status"]})
                return
        else:
            idle = 0
        yield ": keepalive\n\n"
        await asyncio.sleep(POLL_S)
