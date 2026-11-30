"""Run a job with no scheduler: a detached process, one job per card at a time.

The card is held with ``flock`` inside the job script, so the lock lives exactly as long
as the job does -- it survives a restart of the UI, and a second job on the same card
waits (status ``queued``) instead of sharing it.
"""

from __future__ import annotations

import shlex
import signal
import threading
from pathlib import Path

from ..config import Settings, Target, on_host
from .transport import LocalTransport


def available(transport: LocalTransport | None = None) -> bool:
    return True


def check(overrides: dict, target: Target, transport: LocalTransport) -> list[str]:
    return []


def header(job_name: str, attempt_dir: Path, target: Target, overrides: dict) -> str:
    return ""


def lock_block(settings: Settings, target: Target, index: int, device: str | None = None) -> str:
    settings.locks_dir.mkdir(parents=True, exist_ok=True)
    if on_host(device or target.device):
        # Timed on the host's cores: one run at a time per host, or each skews the other's numbers.
        prefix = shlex.quote(str(settings.locks_dir / "cpu"))
        return "\n".join([
            f'exec 9>{prefix}"-$(hostname -s).lock"',
            'echo "[xe-forge-ui] waiting for this host\'s CPUs"',
            "flock 9",
            'echo "[xe-forge-ui] running on this host\'s CPUs"',
        ])
    # Named per host: the locks directory may be on a filesystem several hosts share.
    prefix = shlex.quote(str(settings.locks_dir / f"xpu{index}"))
    return "\n".join([
        f'exec 9>{prefix}"-$(hostname -s).lock"',
        f'echo "[xe-forge-ui] waiting for card {index}"',
        "flock 9",
        f'echo "[xe-forge-ui] running on card {index}"',
        f"export {target.device_env}={index}",
    ])


def submit(transport: LocalTransport, attempt_dir: Path, script_path: Path) -> dict:
    pid = transport.spawn(script_path, attempt_dir, attempt_dir / "stdout.log")
    return {"pid": pid, "pgid": pid}


def status(transport: LocalTransport, attempt_dir: Path, handle: dict) -> str:
    code = attempt_dir / "exit_code"
    if transport.alive(int(handle.get("pid", -1)), str(attempt_dir / "launch.sh")):
        return "running" if (attempt_dir / "started").exists() else "queued"
    if (attempt_dir / "cancelled").exists():
        return "cancelled"
    if code.exists():
        if code.read_text().strip() == "0":
            return "finished"
        return "stopped" if (attempt_dir / "signalled").exists() else "failed"
    return "stopped"


def cancel(transport: LocalTransport, attempt_dir: Path, handle: dict, grace_s: float) -> None:
    pgid = int(handle.get("pgid", handle.get("pid", -1)))
    if not transport.alive(int(handle.get("pid", -1)), str(attempt_dir / "launch.sh")):
        return
    # The whole group, so a job still waiting for its card stops waiting too; what left the
    # group is found by the script's own sweep before it exits.
    transport.signal_group(pgid, signal.SIGTERM)
    timer = threading.Timer(grace_s, transport.signal_group, (pgid, signal.SIGKILL))
    timer.daemon = True
    timer.start()
