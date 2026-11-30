"""How a target's machine is reached: run a command, start a detached script, watch a process.

Schedulers only talk to a machine through this interface, so another transport can be added
without touching them. Run directories are read as local paths: a transport without a shared
filesystem is expected to mirror them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path


class LocalTransport:
    name = "local"

    def which(self, tool: str) -> str | None:
        return shutil.which(tool)

    def run(self, argv: list[str], timeout: float, cwd: Path | None = None):
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd)

    def spawn(self, script: Path, cwd: Path, log: Path) -> int:
        """Start ``bash script`` detached from this process; its pid leads a new group."""
        with log.open("ab") as out:
            proc = subprocess.Popen(
                ["bash", str(script)],
                cwd=cwd,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        threading.Thread(target=proc.wait, daemon=True).start()  # reap; status reads files
        return proc.pid

    def alive(self, pid: int, marker: str) -> bool:
        """True if *pid* is running with *marker* on its command line (guards pid reuse)."""
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        return marker.encode() in cmdline

    def signal_group(self, pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass


LOCAL = LocalTransport()
_TRANSPORTS = {"local": LOCAL}


def get(name: str | None) -> LocalTransport:
    try:
        return _TRANSPORTS[name or "local"]
    except KeyError:
        raise ValueError(f"unsupported transport: {name}") from None


def known(name: str) -> bool:
    return name in _TRANSPORTS
