"""Run a job through Slurm: ``sbatch --parsable``, ``squeue``/``sacct`` for state, ``scancel``."""

from __future__ import annotations

import getpass
import os
import subprocess
import time
from pathlib import Path

from ..config import Target
from .transport import LOCAL, LocalTransport

_ACTIVE = {"PENDING": "queued", "CONFIGURING": "running", "RUNNING": "running",
           "COMPLETING": "running", "SUSPENDED": "queued", "REQUEUED": "queued"}
_DONE = {"COMPLETED": "finished", "CANCELLED": "cancelled", "FAILED": "failed",
         "TIMEOUT": "timeout", "OUT_OF_MEMORY": "failed", "NODE_FAIL": "failed",
         "PREEMPTED": "failed", "BOOT_FAIL": "failed", "DEADLINE": "timeout"}


def available(transport: LocalTransport = LOCAL) -> bool:
    return transport.which("sbatch") is not None and transport.which("squeue") is not None


def _sinfo_partitions(transport: LocalTransport) -> list[str]:
    if not transport.which("sinfo"):
        return []
    try:
        return transport.run(["sinfo", "-h", "-o", "%P"], timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []


def partitions(transport: LocalTransport = LOCAL) -> list[str]:
    return sorted({p.strip().rstrip("*") for p in _sinfo_partitions(transport) if p.strip()})


def default_partition(transport: LocalTransport = LOCAL) -> str | None:
    """The cluster's default partition (``sinfo`` marks it with ``*``); None if it has none
    or ``sinfo`` cannot say."""
    return next((p.rstrip("*") for p in _sinfo_partitions(transport) if p.endswith("*")), None)


def check(overrides: dict, target: Target, transport: LocalTransport = LOCAL) -> list[str]:
    """Problems sbatch would reject the job for, caught before submitting."""
    if overrides.get("partition") or target.partition:
        return []
    if transport.which("sinfo") and default_partition(transport) is None:
        return ["Slurm: this cluster has no default partition; pick one (or set one on the target)"]
    return []


def header(job_name: str, attempt_dir: Path, target: Target, overrides: dict) -> str:
    s = {**target.__dict__, **{k: v for k, v in overrides.items() if v not in (None, "")}}
    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --nodes={int(s['nodes'])}",
        f"#SBATCH --ntasks={int(s['ntasks'])}",
        f"#SBATCH --cpus-per-task={int(s['cpus_per_task'])}",
        f"#SBATCH --time={s['time']}",
        f"#SBATCH --output={attempt_dir / 'stdout.log'}",
        # To the batch shell only: it runs the job in the background, so it can act at once.
        f"#SBATCH --signal=B:TERM@{int(s['signal_grace_s'])}",
    ]
    if s.get("partition"):
        lines.insert(1, f"#SBATCH --partition={s['partition']}")
    if s.get("exclusive"):
        lines.append("#SBATCH --exclusive")
    lines += [d if d.startswith("#SBATCH") else f"#SBATCH {d}" for d in s.get("extra_directives") or []]
    return "\n".join(lines)


def lock_block(settings, target: Target, index: int, device: str | None = None) -> str:
    return ""  # Slurm owns the node


def submit(transport: LocalTransport, attempt_dir: Path, script_path: Path) -> dict:
    res = transport.run(["sbatch", "--parsable", str(script_path)], timeout=60, cwd=attempt_dir)
    if res.returncode != 0:
        raise RuntimeError(f"sbatch failed: {res.stderr.strip() or res.stdout.strip()}")
    return {"job_id": res.stdout.strip().split(";")[0]}


_active_cache: tuple[float, dict[str, str]] = (0.0, {})


def active_jobs(max_age: float = 5.0, transport: LocalTransport = LOCAL) -> dict[str, str]:
    """``{job_id: STATE}`` for this user's queued and running jobs, cached briefly."""
    global _active_cache
    if time.time() - _active_cache[0] < max_age:
        return _active_cache[1]
    jobs: dict[str, str] = {}
    if transport.which("squeue"):
        try:
            res = transport.run(["squeue", "-h", "-u", _user(), "-o", "%i %T"], timeout=10)
            jobs = dict(line.split(None, 1) for line in res.stdout.splitlines() if " " in line)
            if res.returncode != 0:  # an error is not an empty queue: do not cache it
                return jobs
        except (OSError, subprocess.SubprocessError):
            return jobs
    _active_cache = (time.time(), jobs)
    return jobs


def _user() -> str:
    """This user's name for squeue -u; USER is not set in every service environment."""
    try:
        return os.environ.get("USER") or getpass.getuser()
    except (KeyError, OSError):
        return str(os.getuid())


_one_cache: dict[str, tuple[float, str | None]] = {}


def _queue_state(transport: LocalTransport, job_id: str, max_age: float = 5.0) -> str | None:
    """One job's state from squeue directly, cached briefly: the user's list is cached too and
    may predate the job, or have failed."""
    hit = _one_cache.get(job_id)
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    if not transport.which("squeue"):
        return None
    try:
        res = transport.run(["squeue", "-h", "-j", job_id, "-o", "%T"], timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    first = res.stdout.strip().splitlines()[0] if res.returncode == 0 and res.stdout.strip() else ""
    state = first.split()[0] if first else None
    _one_cache[job_id] = (time.time(), state)
    return state


def _sacct_state(transport: LocalTransport, job_id: str) -> str | None:
    if not transport.which("sacct"):
        return None
    try:
        out = transport.run(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "State"],
                            timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    return first.split()[0] if first else None


def status(transport: LocalTransport, attempt_dir: Path, handle: dict) -> str:
    job_id = str(handle.get("job_id", ""))
    state = active_jobs(transport=transport).get(job_id)
    code = attempt_dir / "exit_code"
    if not state and job_id and not code.exists():
        state = _queue_state(transport, job_id)
    if state in _ACTIVE:
        return _ACTIVE[state]
    if state and state not in _DONE:
        return "running"
    if (attempt_dir / "cancelled").exists():
        return "cancelled"
    if code.exists():
        if code.read_text().strip() == "0":
            return "finished"
        # The job stopped itself on the time-limit signal, so sacct may not say TIMEOUT.
        if (attempt_dir / "signalled").exists():
            return "timeout"
        done = _sacct_state(transport, job_id) if job_id else None
        return "timeout" if done in ("TIMEOUT", "DEADLINE") else "failed"
    done = _sacct_state(transport, job_id) if job_id else None
    if done in _ACTIVE:  # squeue missed it (an error, a timeout), sacct still has it waiting
        return _ACTIVE[done]
    return _DONE.get(done or "", "stopped")


def cancel(transport: LocalTransport, attempt_dir: Path, handle: dict, grace_s: float = 0) -> None:
    job_id = str(handle.get("job_id", ""))
    if job_id:
        transport.run(["scancel", job_id], timeout=30)
        global _active_cache
        _active_cache = (0.0, {})
