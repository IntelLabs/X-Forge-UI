"""Launch X-Forge jobs on a target, continue them, and track them through ``job.json``.

A launched run is a directory under the configured runs directory:

    job.json        the JobSpec, target, and one entry per attempt
    run.lock        held while an attempt is active, so two cannot share the directory
    inputs/         kernel, reference and spec the UI wrote (template / code / edited spec)
    lessons/        the per-run ledger passed as --lessons (shared files linked, plus hints)
    repos/          an end-to-end run's pinned kernel repositories
    workspace/      X-Forge's --workspace, or the -o directory of an end-to-end run
    attempts/NN/    launch.sh, stdout.log, and the markers status is read from:
                    started, exit_code, cancelled, signalled
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import time
from pathlib import Path

from .. import config, detect, inputs, store
from ..config import Settings, Target
from . import command, local, resume as resume_mod, slurm, transport
from .command import JobSpec

__all__ = ["JobSpec", "cancel", "create_run", "job_status", "preflight", "preview", "resume",
           "resume_preview"]

SCHEDULERS = {"none": local, "slurm": slurm}
_LIVE = ("running", "queued")


def _new_run_dir(settings: Settings, name: str) -> Path:
    base = settings.runs_path / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    return d


def _job_name(name: str) -> str:
    return "xf-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:40]


def _target(job: JobSpec, settings: Settings) -> Target:
    try:
        return settings.targets[job.target or ""]
    except KeyError:
        raise ValueError(f"no target named {job.target!r} in the settings") from None


def _sched(record: dict):
    return SCHEDULERS["slurm" if (record.get("scheduler") or record.get("launcher")) == "slurm" else "none"]


def _render(job: JobSpec, run_dir: Path, attempt: Path, settings: Settings, paths: dict,
            plan: dict | None = None) -> str:
    target = _target(job, settings)
    sched = SCHEDULERS[target.scheduler]
    if job.kind == "e2e":
        plan = plan or {"mode": "run", "analyze_only": bool(job.analyze_only or job.review),
                        "fuse": bool(job.fuse), "prove": bool(job.prove)}
        build = command.e2e_optimize_argv if plan["mode"] == "optimize" else command.e2e_run_argv
        cmd = build(job, run_dir, settings, plan)
    else:
        cmd = command.argv(job, run_dir, settings, paths)
    hdr = sched.header(_job_name(job.kernel_name), attempt, target, job.slurm)
    return command.script(
        job, run_dir, attempt, settings, target, cmd, hdr,
        lock=sched.lock_block(settings, target, job.device_index or 0, job.device),
        calibrate=job.kind == "e2e" and (plan or {}).get("mode") == "run",
    )


def _prepared(job: JobSpec, settings: Settings) -> JobSpec:
    """The job with defaults filled in and its framework ready to use or to install."""
    job = command.resolve(job, settings)
    if job.kind == "e2e":
        detect.ensure_framework(settings, job.framework)
    return job


def _check(job: JobSpec, settings: Settings) -> list[str]:
    errors = command.check(job, settings)
    target = settings.targets.get(job.target or "")
    if target is None:
        return [*errors, f"no target named {job.target!r} in the settings"]
    if not transport.known(target.transport):
        return [*errors, f"target {job.target!r}: transport {target.transport!r} is not supported yet"]
    errors += SCHEDULERS[target.scheduler].check(job.slurm, target, transport.get(target.transport))
    return errors


def preview(job: JobSpec, settings: Settings) -> dict:
    """The script a launch would run, without writing or submitting anything."""
    job = _prepared(job, settings)
    errors = _check(job, settings)
    if job.target not in settings.targets or errors and job.kind == "e2e" and not job.model:
        return {"errors": errors, "script": ""}
    run_dir = settings.runs_path / "<new-run>"
    paths = {
        "kernel": str(run_dir / "inputs" / (job.kernel_filename or f"{job.kernel_name}.*"))
        if job.kernel_code else job.kernel_file,
        "reference": str(run_dir / "inputs" / f"{job.kernel_name}_pytorch.py")
        if job.reference_code else job.reference_file,
        "spec": str(run_dir / "inputs" / f"{job.kernel_name}.yaml")
        if (job.spec_yaml or "").strip() else job.spec_file,
        "lessons": str(run_dir / "lessons")
        if (job.use_lessons and settings.lessons_dir) or job.hints.strip() else None,
    }
    return {"errors": errors,
            "script": _render(job, run_dir, store.attempt_path(run_dir, 1), settings, paths)}


def checkout_state(root: Path) -> tuple[bool, str]:
    """Whether ``root`` is an X-Forge checkout the UI can drive, and what it is. A directory
    named after the old package is not enough: an untracked ``src/xe_forge/`` of caches stays
    behind after the rename."""
    if (config.forge_src(root) / "cli.py").is_file():
        return True, str(root)
    if (Path(root) / "src" / config.OLD_FORGE_PKG / "cli.py").is_file():
        return False, f"{root}: this checkout predates X-Forge (src/{config.OLD_FORGE_PKG}); update it"
    return False, f"{root}: no src/{config.FORGE_PKG}/cli.py"


def forge_takes(settings: Settings, flag: str) -> bool:
    """Whether the X-Forge checkout's ``x-forge run`` has ``flag`` (read from its source, so
    no interpreter is needed and nothing of X-Forge is imported)."""
    src = config.forge_src(settings.root) / "frontend" / "cli.py"
    try:
        return f'"{flag}"' in src.read_text()
    except OSError:
        return False


def _precision_check(job: JobSpec, settings: Settings, add) -> None:
    from .. import precision as prec
    from .. import sizing

    chosen = {k: getattr(job, k) for k in prec.FIELDS if not prec.is_auto(getattr(job, k))}
    bad = prec.problems(chosen, sizing.catalog())
    cat = sizing.catalog()
    taken = prec.forge_flags(settings.root)
    missing = [prec.FLAGS[k] for k in chosen if not prec.flag_for(k, taken)]
    known = prec.forge_dtypes(settings.root)
    unknown = sorted({d for d in prec.dtypes_of(chosen, cat).values() if known is not None and d not in known})
    if bad:
        add("Precision", False, "; ".join(bad))
    elif missing:
        add("Precision", False, f"this X-Forge's run does not take {', '.join(missing)} yet; "
            "leave it auto, or update X-Forge")
    elif unknown:
        add("Precision", False, f"this X-Forge does not know {', '.join(unknown)} "
            "(frontend/dtypes.py); leave it auto, or update X-Forge")
    else:
        add("Precision", True, ", ".join(f"{prec.LABELS[k]} {v}" for k, v in chosen.items())
            or "auto: the framework's defaults; the run records what it computed in", "info")


def _text_checks(job: JobSpec, settings: Settings, add) -> None:
    """A text run's workload: its rows and the prompt text they are cut from."""
    prompts = command.prompt_path(job, settings)
    need = (job.batch or 1) * (job.input_len or 1)  # the anchor row's, the largest
    shape = [e for e in command.check(job) if e.split(":")[0] in ("batch", "input_len", "output_len", "rows")]
    if job.rows and not shape and not forge_takes(settings, "--rows"):
        shape = ["rows: this X-Forge's run does not take --rows; keep one row, or update X-Forge"]
    what = (f"{len(job.rows)} rows, weights {', '.join(f'{r['weight']:g}' for r in job.rows)}; "
            f"captured at the largest, batch {job.batch} x {job.input_len} tokens, then rerun per row"
            if job.rows else f"batch {job.batch}, {job.input_len} tokens in, {job.output_len} out")
    add("Workload", not shape, "; ".join(shape) or what, "error" if shape else "info")
    if job.rows and job.prove:
        add("Prove", True, "X-Forge proves the anchor row only: the largest batch x input", "warn")
    if prompts is not None and prompts.is_file():
        # X-Forge cuts batch slices of input_len tokens from the start of the text. Without
        # the model's tokenizer the count is estimated: English text is about 4 bytes a token
        # and hardly ever under 2, so under 2 bytes a token needed is certainly too short.
        size = prompts.stat().st_size
        if size < 2 * need:
            add("Prompts", False, f"{prompts.name}: at most {size // 2} tokens, {need} needed "
                f"(batch x input tokens)", "error")
        elif size < 4 * need:
            add("Prompts", False, f"{prompts.name}: about {size // 4} tokens, {need} needed; "
                "the run stops at capture if the model's tokenizer finds fewer", "warn")
        else:
            add("Prompts", True, f"{prompts.name}: about {size // 4} tokens, {need} needed", "info")
    else:
        add("Prompts", True, f"{prompts.name}: downloaded on the first run" if prompts
            else "synthetic token ids", "info")


def _action_checks(job: JobSpec, settings: Settings, add) -> None:
    """A policy's workload: this X-Forge takes it, and the images and state it acts on load."""
    if not forge_takes(settings, "--calls"):
        add("Workload", False, "this X-Forge's run has no --workload action yet; update X-Forge")
        return
    errs = command.check(job)
    shape = [e for e in errs if e.split(":")[0] in ("workload", "batch", "calls", "steps")]
    steps = f"{job.steps} denoising steps" if job.steps else "the policy's own denoising steps"
    add("Workload", not shape, "; ".join(shape) or
        f"batch {job.batch}, {job.calls} policy calls per measured run, {steps}",
        "error" if shape else "info")
    imgs = [e.split(": ", 1)[1] for e in errs if e.startswith("input_images:")]
    add("Camera images", not imgs, "; ".join(imgs) or
        f"{len(job.input_images)} in this order, copied into the run: "
        + ", ".join(Path(p).name for p in job.input_images), "error" if imgs else "info")
    bad = [e.split(": ", 1)[1] for e in errs if e.startswith("state:")]
    add("Robot state", not bad, "; ".join(bad) or (Path(job.state).name if job.state else
        "none given: zeros of the policy's state size"), "error" if bad else "info")
    add("Instruction", True, job.prompt.strip() if job.prompt and job.prompt.strip()
        else "X-Forge's default instruction", "info")


def vision_line(job: JobSpec) -> str:
    """The workload in words: "1 image of 1024x1024", "121 frames of 1280x704", over N steps."""
    what = (f"{job.frames} frames of {job.width}x{job.height}" if (job.frames or 1) > 1
            else f"{job.batch or 1} image{'s' if (job.batch or 1) > 1 else ''} of {job.width}x{job.height}")
    if (job.frames or 1) > 1 and (job.batch or 1) > 1:
        what = f"{job.batch} videos of " + what
    return f"{what} over {job.steps} denoising steps"


def _vision_checks(job: JobSpec, settings: Settings, add) -> None:
    """An image or video model's workload: this X-Forge takes it, and the inputs it uses load."""
    if not forge_takes(settings, "--frames"):
        add("Workload", False, "this X-Forge's run has no --workload vision; update X-Forge")
        return
    errs = command.check(job)
    shape = [e for e in errs if e.split(":")[0] in ("workload", "batch", "steps", "height", "width", "frames")]
    add("Workload", not shape, "; ".join(shape) or vision_line(job), "error" if shape else "info")
    if note := command.frames_note(job.frames):
        add("Frames", True, note, "warn")
    if job.height and job.width and (job.height % 16 or job.width % 16):
        add("Size", True, f"{job.width}x{job.height}: most diffusion models want multiples of 16; the model "
            "may resize, and the run records what it generated", "warn")
    imgs = [e.split(": ", 1)[1] for e in errs if e.startswith("input_images:")]
    if job.input_images or imgs:
        add("Input image", not imgs, "; ".join(imgs) or
            ", ".join(inputs.shown_name(p) for p in job.input_images) + ": copied into the run; its size sets "
            "the shapes the model runs at", "error" if imgs else "info")
    bad = [e.split(": ", 1)[1] for e in errs if e.startswith("input_video:")]
    if job.input_video:
        at = f" at {job.input_video_time:.2f} s" if job.input_video_time is not None else ""
        add("Source video", not bad, "; ".join(bad) or f"{inputs.shown_name(job.input_video)}{at}: kept with the run; "
            "X-Forge gets the frame taken from it", "error" if bad else "info")
    add("Prompt", True, job.prompt.strip() if job.prompt and job.prompt.strip() else "X-Forge's default prompt", "info")


def _forge_env_check(job: JobSpec, settings: Settings, add) -> None:
    """Which X-Forge environment the run uses, and that its torch is the framework's: a baseline
    that calls torch's own libraries (oneDNN, oneMKL) must run the build the model ran."""
    want = detect.framework_torch(settings, job.framework)
    py = command.forge_python(job, settings)
    have = detect.torch_version(py)
    if job.forge_python and job.forge_python != settings.python_bin():
        ready = (Path(job.forge_python).parent.parent / ".xf-ready").is_file()
        add("X-Forge environment", True, f"torch {job.forge_torch}, the same as {job.framework}'s"
            + ("" if ready else ": built as the run's first step (once; later runs reuse it)"), "info")
    elif want and have and want != have:
        add("X-Forge environment", False, f"X-Forge's torch is {have}, {job.framework} runs {want}: kernels that call "
            "torch's libraries (oneDNN, oneMKL) would be timed on another build than the model ran, and a baseline "
            "may fail its check. Clear Settings > X-Forge > Python to let the UI match it, or install that torch there",
            "warn")
    elif not want and job.framework_source:
        add("X-Forge environment", True, f"torch {have or '?'}: {job.framework} is built on this run, so later runs "
            "will use its torch", "info")
    elif have:
        add("X-Forge environment", True, f"torch {have}" + (f", the same as {job.framework}'s" if want else ""), "info")


def _device_checks(job: JobSpec, target: Target, add) -> None:
    device = job.device or "xpu"
    where = f"from target {job.target}" if target.device and target.device == job.device else "for this job"
    add("Device", bool(config.DEVICE_RE.match(device)),
        f"{device} ({where})" if config.DEVICE_RE.match(device) else
        f"{device!r}: xpu, cpu or cuda, optionally :N", "error" if not config.DEVICE_RE.match(device) else "info")
    if ":" in device and not config.on_host(device) and target.scheduler == "none" and target.device_env:
        # the card variable leaves one card visible, so its index in torch is 0
        add("Device index", device.endswith(":0"),
            f"{device} with {target.device_env} set to one card: X-Forge sees that card as "
            f"{device.split(':')[0]}:0", "warn")


def _host_checks(job: JobSpec, settings: Settings, target: Target | None, add) -> None:
    """A run on the host's CPU: perf in place of unitrace, what it may see, and the placement
    the run will be timed under. X-Forge does not check perf first; a capture would fail."""
    found = detect.probe(settings, target.env_setup if target is not None else "")
    where = " (checked here; checked again on the node when the job starts)" \
        if target is not None and target.scheduler == "slurm" else ""
    off = settings.tools.perf_enabled is False
    add("Profiler (perf)", bool(found["perf"]) or off,
        "turned off in Settings > Tools: trials are timed but not profiled" if off else
        (found["perf"] or "perf not found: install it (linux-tools / perf package) or set its path in "
         "Settings > Tools. On a CPU, X-Forge profiles with perf") + where,
        "info" if off else "error")
    paranoid = found["paranoid"].strip()
    if not off and paranoid.lstrip("-").isdigit():
        add("perf permissions", int(paranoid) <= 1,
            f"perf_event_paranoid {paranoid}: perf may profile your processes" if int(paranoid) <= 1 else
            f"perf_event_paranoid is {paranoid}: perf cannot profile your processes. It needs 1 or lower: "
            "ask the machine's admin (sysctl kernel.perf_event_paranoid=1)" + where)
    if found["kptr"].strip() not in ("", "0"):
        add("Kernel symbols", True, "hidden (kptr_restrict): profiles break down your code by function, "
            "the OS kernel's time as one block", "info")
    add("CPU placement", True, (f"runs on CPUs {found['cpus']}" if found["cpus"] else "not read") + where +
        ". Timing and calibration use these cores; pin them (numactl, taskset, OMP_NUM_THREADS) in the "
        "target's environment setup for steady numbers", "info")


def preflight(job: JobSpec, settings: Settings) -> dict:
    """What a launch needs, checked one by one, so a person can see what to fix."""
    job = _prepared(job, settings)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, level: str = "error") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "level": level})

    def runnable(p: str) -> bool:
        return bool(p and (shutil.which(p) or (Path(p).expanduser().is_file()
                                                and os.access(Path(p).expanduser(), os.X_OK))))

    py = settings.python_bin()
    forge_ok, forge_detail = checkout_state(settings.root)
    add("X-Forge checkout", forge_ok, forge_detail)
    if detect.forge_needs_install(settings):
        add("X-Forge environment", True, "installed as the run's first step", "info")
    else:
        add("X-Forge interpreter", runnable(py), py)
        if runnable(py) and "/" in py and not (Path(py).parent / "x-forge-skill").exists():
            # X-Forge's agents call x-forge-skill; an install from before the rename has xe-forge-skill
            add("X-Forge commands", False, f"no x-forge-skill beside {py}: X-Forge's agents call it. Run "
                f"`{py} -m pip install --no-deps -e {settings.root}` once", "warn")
    claude = settings.tools.claude_bin or "claude"
    add("Claude Code CLI", runnable(claude), shutil.which(claude) or claude)
    if runnable(claude):
        want, have = detect.forge_claude_flags(settings), detect.cli_flags(shutil.which(claude) or claude)
        missing = sorted(want - have) if have else []
        if missing:  # X-Forge starts every agent with these; an older claude stops at once
            add("Claude Code version", False, f"this X-Forge passes {', '.join(missing)}, which {claude} does "
                "not take: update Claude Code (claude update)")
    runs = settings.runs_path
    probe = runs if runs.exists() else next((p for p in runs.parents if p.exists()), runs)
    add("Runs directory", os.access(probe, os.W_OK), str(runs))
    target = settings.targets.get(job.target or "")
    add("Target", target is not None, job.target or "none chosen")
    if target is not None:
        tr = transport.known(target.transport)
        add("Transport", tr, target.transport)
        if tr and target.scheduler == "slurm":
            t = transport.get(target.transport)
            add("Slurm", slurm.available(t), "sbatch and squeue on PATH")
            bad = slurm.check(job.slurm, target, t)
            add("Partition", not bad, bad[0] if bad else (target.partition or "cluster default"))
            add("Runs directory reachable from nodes", not str(runs).startswith(("/tmp", "/dev/shm")),
                str(runs), "warn")
        _device_checks(job, target, add)
    if settings.env_file:
        f = Path(settings.env_file).expanduser()
        if f.is_file():
            loose = stat.S_IMODE(f.stat().st_mode) & 0o077
            add("Credentials file", not loose,
                f"{f}: only you should be able to read it (chmod 600)" if loose else str(f), "warn")
        else:
            add("Credentials file", False, f"{f}: none, the job's inherited environment is used", "info")
    if job.kind == "e2e":
        fw = settings.frameworks.get(job.framework or "")
        add("Model", bool(job.model.strip()), job.model or "none chosen")
        if job.workload == "action":
            _action_checks(job, settings, add)
        elif job.workload == "vision":
            _vision_checks(job, settings, add)
        else:
            _text_checks(job, settings, add)
        if job.framework_source:
            built = detect.forge_built(settings, job.framework or "")
            ok = detect.forge_sets_up(settings)
            add("Framework", ok,
                "this X-Forge's run has no --framework-source yet: update X-Forge" if not ok else
                f"{job.framework} {built.get('version') or ''} built by X-Forge from "
                f"{built.get('source')}@{built.get('ref')} ({str(built.get('commit'))[:12]}), reused"
                if built else f"built by X-Forge's setup agent from {job.framework_source} into "
                f"{job.framework_venv} as the run's first step; reused by later runs. A first build "
                "can take an hour", "error" if not ok else "info")
        else:
            add("Framework", fw is not None, job.framework or "none chosen; add one in Settings")
        bad_kind = [e for e in command.check(job, settings) if " workloads, not " in e or "--framework-source" in e]
        if bad_kind and not job.framework_source:
            add("Framework choice", False, "; ".join(bad_kind))
        _forge_env_check(job, settings, add)
        add("Port-back", True if job.stack_check else False,
            "each patch is built and tested in the framework's own environment (stack check)" if job.stack_check else
            "stack check is off: patches are not built in the framework's environment, so none is marked mergeable",
            "info" if job.stack_check else "warn")
        _precision_check(job, settings, add)
        if config.on_host(job.device):
            # X-Forge frontend/cli.py inmodel_flags: on a host, under an agent CLI, for a kernel
            # of an engine the run built with a build script (native's are)
            agent = job.engine in ("claude", "codex")
            add("Timing in the model", True,
                "each trial is also built into the model and timed there, beside the kernel on its own"
                if agent else f"off with engine {job.engine}: trials are timed on their own only", "info")
        if fw is not None and fw.managed and not (Path(fw.python).parent.parent / ".xf-ready").is_file():
            absent = detect.absent_tools(settings, job.framework or "")
            add("Framework install", not absent,
                f"needs {', '.join(absent)}: add them to the job environment in Settings" if absent
                else "installed as the run's first step", "error" if absent else "info")
        elif fw is not None:
            add("Framework interpreter", runnable(fw.python), fw.python or "not set")
            if fw.reference_python:
                add("Reference interpreter", runnable(fw.reference_python), fw.reference_python)
        entry = detect.catalog().get(job.framework or "") or {}
        missing = [n for n in entry.get("repos") or {}
                   if not (Path(job.kernel_repos_dir or "").expanduser() / n).exists()]
        if missing:
            add("Kernel repositories", True, f"cloned for this run: {', '.join(missing)}", "info")
        else:
            add("Kernel repositories", True, job.kernel_repos_dir or "", "info")
        if config.on_host(job.device):
            _host_checks(job, settings, target, add)
        else:
            found = detect.probe(settings, target.env_setup if target is not None else "")
            where = " (checked here; checked again on the node when the job starts)" \
                if target is not None and target.scheduler == "slurm" else ""
            add("unitrace", bool(found["unitrace"]), (found["unitrace"] or "not found in the job environment") + where,
                "warn")
            checks[-1]["show"] = True
            missing = found["missing"].split()
            add("Metrics Library", bool(found["metrics"]), (found["metrics"] or f"{detect.METRICS_LIB} not found") + where, "warn")
            checks[-1].update(show=True, missing_tools=missing, build_ok=not found["metrics"] and not missing,
                              install_dir=str(settings.tools_path / "metrics-library" / "lib"))
        calib = job.calibration or (fw.calibration if fw else "")
        if calib:
            add("Calibration", Path(calib).expanduser().is_file(), calib)
        else:
            add("Calibration", True, "measured on the device the first time, then reused", "info")
    elif config.on_host(job.device):  # a kernel timed on the host is profiled with perf too
        _host_checks(job, settings, target, add)
    return {"checks": checks, "ok": not any(c["level"] == "error" and not c["ok"] for c in checks)}


def _write_attempt(run_dir: Path, record: dict, n: int, job: JobSpec, settings: Settings,
                   script_text: str, extra: dict) -> None:
    """Write the attempt's script, submit it, and record the outcome in job.json."""
    target = _target(job, settings)
    t = transport.get(target.transport)
    sched = SCHEDULERS[target.scheduler]
    attempt = store.attempt_path(run_dir, n)
    attempt.mkdir(parents=True, exist_ok=True)
    script_path = attempt / "launch.sh"
    script_path.write_text(script_text)
    script_path.chmod(0o755)
    entry = {"n": n, "created": time.time(), "target": job.target, "handle": {}, **extra}
    record.update(
        attempts=[*(record.get("attempts") or []), entry],
        launcher=job.launcher, target=job.target, scheduler=target.scheduler,
        transport=target.transport, cancel_grace_s=target.cancel_grace_s, handle={},
    )
    record.pop("error", None)
    store.write_json(run_dir / store.JOB_FILE, record)
    try:
        handle = sched.submit(t, attempt, script_path)
    except Exception as e:  # noqa: BLE001
        record["error"] = str(e)
        (attempt / "exit_code").write_text("submit-failed\n")
        store.write_json(run_dir / store.JOB_FILE, record)
        raise
    entry.update(handle=handle, submitted=time.time())
    record.update(handle=handle, submitted=entry["submitted"])
    store.write_json(run_dir / store.JOB_FILE, record)


def create_run(job: JobSpec, settings: Settings) -> Path:
    job = _prepared(job, settings)
    errors = _check(job, settings)
    if errors:
        raise ValueError("; ".join(errors))
    target = _target(job, settings)
    fw = settings.frameworks.get(job.framework or "")
    if fw and fw.managed and config.config_path().exists():
        config.save(settings)  # so the next run and the model page know where it went
    if not SCHEDULERS[target.scheduler].available(transport.get(target.transport)):
        raise ValueError(f"target {job.target!r}: its scheduler is not available on this host")
    run_dir = _new_run_dir(settings, job.kernel_name)
    run_dir.mkdir(parents=True)
    paths = command.materialize(job, run_dir, settings)
    record = {"created": time.time(), "kind": job.kind, "spec": job.to_dict(), "paths": paths,
              "attempts": []}
    text = _render(job, run_dir, store.attempt_path(run_dir, 1), settings, paths)
    _write_attempt(run_dir, record, 1, job, settings, text, {"mode": "start"})
    return run_dir


def _resumable(run_dir: Path, settings: Settings) -> tuple[dict, JobSpec]:
    record = store.read_json(run_dir / store.JOB_FILE)
    if not record:
        raise ValueError("only runs launched from this UI can be continued")
    if job_status(run_dir, record) in _LIVE:
        raise ValueError("this run is still active")
    job = _prepared(JobSpec.from_dict(record.get("spec") or {}), settings)
    errors = _check(job, settings)
    if errors:
        raise ValueError("; ".join(errors))
    return record, job


def resume_preview(run_dir: Path, settings: Settings, redo: str | None = None,
                   from_step: str | None = None, only: list[str] | None = None,
                   redo_kernels: list[str] | None = None) -> dict:
    """What Continue would do, without changing anything."""
    _, job = _resumable(run_dir, settings)
    steps = resume_mod.redo_steps(redo, from_step)
    if job.kind != "e2e":
        return {"mode": "kernel", "redo": [], "only": None,
                "notes": ["Starts a new session on the existing trials; earlier logs are kept."]}
    return resume_mod.plan(job, run_dir / "workspace", steps, only, redo_kernels)


def resume(run_dir: Path, settings: Settings, redo: str | None = None,
           from_step: str | None = None, only: list[str] | None = None,
           redo_kernels: list[str] | None = None) -> Path:
    """Start a new attempt in the same directory, on the work the last one left."""
    record, job = _resumable(run_dir, settings)
    steps = resume_mod.redo_steps(redo, from_step)
    n = (record.get("attempts") or [{"n": 0}])[-1]["n"] + 1
    attempt = store.attempt_path(run_dir, n)
    attempt.mkdir(parents=True, exist_ok=True)
    ws = run_dir / "workspace"
    resume_mod.keep_logs(ws, attempt)
    extra: dict = {"mode": "continue"}
    plan = None
    if job.kind == "e2e":
        if redo_kernels:  # before marking: what is redone is not marked finished
            extra["redone_kernels"] = resume_mod.redo_kernels(ws, attempt, redo_kernels)
        extra["marked"] = resume_mod.mark_finished_kernels(ws)
        resume_mod.move_aside(ws, attempt, steps)
        plan = resume_mod.plan(job, ws, steps, only, redo_kernels)
        extra.update(mode=plan["mode"], redo=steps, only=plan["only"], notes=plan["notes"])
    text = _render(job, run_dir, attempt, settings, record.get("paths") or {}, plan)
    _write_attempt(run_dir, record, n, job, settings, text, extra)
    return run_dir


def job_status(run_dir: Path, job: dict) -> str:
    if job.get("error"):
        return "failed"
    return _sched(job).status(transport.get(job.get("transport")), store.attempt_dir(run_dir, job),
                              job.get("handle") or {})


def cancel(run_dir: Path) -> None:
    job = store.read_json(run_dir / store.JOB_FILE)
    attempt = store.attempt_dir(run_dir, job)
    (attempt / "cancelled").write_text(str(time.time()))
    _sched(job).cancel(transport.get(job.get("transport")), attempt, job.get("handle") or {},
                       job.get("cancel_grace_s", 30))
