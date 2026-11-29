"""One X-Forge invocation per attempt, and the shell script around it.

Every scheduler runs the script this module writes, so a job behaves the same wherever it runs;
they differ only in the header (Slurm directives) or the per-card lock that decides when and
where it starts.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .. import detect, inputs, sizing
from .. import precision as prec
from ..config import DEVICE_RE, Framework, Settings, Target, device_kind, on_host

MODES = ("name", "template", "existing", "code")
KINDS = ("kernel", "e2e")
# what one measured run of an e2e job is (xe-forge run --workload)
WORKLOADS = ("text", "vision", "action")
# X-Forge frontend/cli.py's defaults for --workload vision
VISION_DEFAULTS = {"batch": 1, "steps": 28, "height": 1024, "width": 1024, "frames": 1}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
# cpp: a host C++ kernel inside a torch cpp_extension module, so a .py file (examples/cpu/)
_EXT = {"sycl": ".cpp", "cuda": ".cu", "triton": ".py", "gluon": ".py", "cpp": ".py"}
_CALIB = "@@XF_CALIB@@"  # replaced in the script by the array the calibration step fills
# What ``resolve`` fills from the settings' defaults when a job leaves it unset.
_FROM_DEFAULTS = ("engine", "dsl", "device", "max_trials", "batch", "input_len", "output_len",
                  "top", "min_gain", "name_coverage", "fuse", "fuse_top", "prove", "prove_repeat",
                  "stack_check", "review", "pin_repos", "build_metrics", "prompts", "compiler_flags")


@dataclass
class JobSpec:
    kernel_name: str = ""
    kind: str = "kernel"
    mode: str = "name"
    engine: str | None = None
    dsl: str | None = None
    device: str | None = None
    # name mode: repositories the kernel-locator searches for kernel_name
    kernel_repos: list[str] = field(default_factory=list)
    # existing mode: files already on disk
    kernel_file: str | None = None
    reference_file: str | None = None
    spec_file: str | None = None
    # template / code mode: sources the UI writes into the run directory
    kernel_code: str | None = None
    kernel_filename: str | None = None
    reference_code: str | None = None
    # any mode: a spec written by the spec builder overrides spec_file
    spec_yaml: str | None = None
    variant: str | None = None
    max_trials: int | None = None
    max_turns: int | None = None
    unitrace: bool | None = None
    rtol: float | None = None
    atol: float | None = None
    target_dtype: str | None = None
    hints: str = ""
    use_lessons: bool = True
    extra_args: list[str] = field(default_factory=list)
    # where: a target from the settings. `launcher` is the older spelling of its scheduler.
    target: str | None = None
    launcher: str | None = None
    device_index: int | None = None
    slurm: dict = field(default_factory=dict)
    template: dict | None = None  # {name, params}: provenance only
    # end-to-end: one model under one framework
    model: str = ""
    framework: str | None = None
    batch: int | None = None
    input_len: int | None = None
    output_len: int | None = None
    prompt_file: str | None = None
    top: int | None = None
    min_gain: float | None = None
    name_coverage: float | None = None
    calibration: str | None = None
    kernel_repos_dir: str | None = None
    agent_max_turns: int | None = None
    fuse: bool | None = None
    fuse_top: int | None = None
    prove: bool | None = None
    prove_repeat: int | None = None
    stack_check: bool | None = None
    review: bool | None = None  # stop after analysis so the kernels can be chosen
    analyze_only: bool = False
    pin_repos: bool | None = None
    build_metrics: bool | None = None
    prompts: str | None = None  # wikitext | synthetic; prompt_file wins when it is set
    compiler_flags: str | None = None
    # end-to-end precision, each auto (the framework's default) unless set: compute dtype,
    # quantization (a dtype, a scheme, or scheme:dtype) and KV-cache dtype. X-Forge checks what
    # the run computed in against the trace.
    precision: str | None = None
    quantization: str | None = None
    kv_cache: str | None = None
    # several workload rows, {batch, input_len, output_len, weight} each, served by one run
    # (xe-forge run --rows); empty: the one row in batch / input_len / output_len
    rows: list[dict] = field(default_factory=list)
    # what one measured run is: a text decoder's prefill and decode ("text"), or a robot
    # policy's calls on what it sees ("action": xe-forge run --workload action)
    workload: str = "text"
    calls: int | None = None  # action: policy calls per measured run, one per control step
    # denoising steps: per image or video (vision, default 28), per call (action, None leaves
    # the policy's own)
    steps: int | None = None
    # vision: the image or video generated (frames 1: a still image)
    height: int | None = None
    width: int | None = None
    frames: int | None = None
    negative_prompt: str | None = None
    # vision and action: the files the model acts on, as the person gave them. The run passes
    # X-Forge its copies in <run>/inputs/ (inputs.run_images / run_state).
    input_images: list[str] = field(default_factory=list)
    # vision: the video a frame was taken from, and the frame's time in seconds. Kept with the
    # run for the record; X-Forge takes the frame (an input image), not the video.
    input_video: str | None = None
    input_video_time: float | None = None
    state: str | None = None
    # the prompt (vision) or instruction (action); None leaves X-Forge's VISION_PROMPT / ACTION_PROMPT
    prompt: str | None = None
    # constraints the capture agent cannot discover, one --framework-note each
    framework_notes: list[str] = field(default_factory=list)
    # a framework X-Forge's setup agent builds (xe-forge run --framework-source URL@REF, into
    # --framework-venv DIR) instead of an interpreter the UI hands it
    framework_source: str | None = None
    framework_venv: str | None = None
    # The interpreter X-Forge runs under for this job: one whose torch is the framework's, so a
    # baseline that calls torch's own libraries (oneDNN, oneMKL) runs what the model ran. Set by
    # resolve(); empty: Settings' X-Forge interpreter.
    forge_python: str | None = None
    forge_torch: str | None = None  # the torch it holds (or will, once installed)

    @classmethod
    def from_dict(cls, data: dict) -> JobSpec:
        known = set(cls.__dataclass_fields__)
        if isinstance(data.get("weights"), str) and not data.get("quantization"):
            data = {**data, "quantization": data["weights"]}  # a job saved before the rename
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


def target_name(job: JobSpec, settings: Settings) -> str:
    if job.target:
        return job.target
    if job.launcher:
        want = "slurm" if job.launcher == "slurm" else "none"
        for name, t in settings.targets.items():
            if t.scheduler == want:
                return name
    return settings.defaults.target


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", model.replace("/", "--")).strip("-")


ROW_KEYS = ("batch", "input_len", "output_len")
ROWS_FILE = "rows.yaml"


def normalized_rows(rows: list[dict]) -> list[dict]:
    """The rows as ``xe-forge run --rows`` reads them: exactly the four keys, integer sizes,
    weights scaled to sum to 1, the anchor (largest batch x input) first. ValueError when a row
    cannot be read."""
    out = []
    for i, r in enumerate(rows, 1):
        try:
            row = {k: int(r[k]) for k in ROW_KEYS}
            row["weight"] = float(r.get("weight") or 0)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"row {i}: needs batch, input_len, output_len and weight") from None
        out.append(row)
    total = sum(r["weight"] for r in out)
    if total > 0:
        for r in out:
            r["weight"] = round(r["weight"] / total, 6)
        out[0]["weight"] = round(out[0]["weight"] + 1 - sum(r["weight"] for r in out), 6)
    return sorted(out, key=lambda r: -r["batch"] * r["input_len"])


ACTION_CALLS = 8  # X-Forge's own default for --calls


def resolve(job: JobSpec, settings: Settings) -> JobSpec:
    """Fill what the job left unset from the settings; kernel-repo names become paths."""
    if job.kind == "e2e" and job.workload == "action":
        # A policy takes one observation per call unless told otherwise; the text defaults
        # (batch 8, prompts) are not its. Prove is on and fuse off until a policy shows fuse works.
        job = replace(job, batch=job.batch or 1, calls=job.calls or ACTION_CALLS,
                      prove=True if job.prove is None else job.prove,
                      fuse=False if job.fuse is None else job.fuse, prompts=job.prompts or "synthetic")
    if job.kind == "e2e" and job.workload == "vision":
        # One image or video per measured run; prove on, fuse off, as for a policy.
        job = replace(job, **{k: getattr(job, k) or v for k, v in VISION_DEFAULTS.items()},
                      prove=True if job.prove is None else job.prove,
                      fuse=False if job.fuse is None else job.fuse, prompts=job.prompts or "synthetic")
    if job.kind == "e2e" and job.rows and job.workload == "text":  # check() refuses other kinds' rows
        try:
            rows = normalized_rows(job.rows)
        except ValueError:
            rows = job.rows  # check() says why
        else:  # batch / input_len / output_len are the anchor row's: prompts are cut for it
            anchor = rows[0]
            job = replace(job, rows=rows if len(rows) > 1 else [],
                          **{k: anchor[k] for k in ROW_KEYS})
    t = settings.targets.get(target_name(job, settings))
    if job.device is None and t is not None and t.device:
        job = replace(job, device=t.device)  # the target's device before the default
    if job.dsl is None and on_host(job.device or settings.defaults.device):
        job = replace(job, dsl="cpp")  # host C++ (torch cpp_extension): X-Forge's CPU DSL
    filled = {k: getattr(settings.defaults, k) for k in _FROM_DEFAULTS if getattr(job, k) is None}
    job = replace(job, **filled, kernel_repos=[settings.kernel_repos.get(r, r) for r in job.kernel_repos],
                  target=target_name(job, settings))
    if t is not None:
        job = replace(job, launcher="slurm" if t.scheduler == "slurm" else "local")
        if job.device_index is None:
            job = replace(job, device_index=t.devices[0] if t.devices else 0)
    if job.kind == "e2e":
        job = replace(job, framework=job.framework or settings.defaults.framework,
                      kernel_repos_dir=job.kernel_repos_dir or str(settings.repos_path),
                      agent_max_turns=job.agent_max_turns or settings.agent.agent_max_turns,
                      kernel_name=job.kernel_name or model_slug(job.model))
        job = _framework_setup(job, settings)
        job = _forge_for_framework(job, settings)
    return replace(job, max_turns=job.max_turns or settings.agent.max_turns)


def forge_python(job: JobSpec, settings: Settings) -> str:
    """The interpreter this job runs X-Forge with."""
    return job.forge_python or settings.python_bin()


def _forge_for_framework(job: JobSpec, settings: Settings) -> JobSpec:
    """X-Forge's environment follows the framework's torch. With the UI managing X-Forge's
    environment (no interpreter set in Settings), a framework whose torch differs from it gets
    an X-Forge environment of its own with that torch, built once as a run's first step. An
    interpreter set in Settings is used as given (preflight says when the torches differ)."""
    if job.forge_python:  # chosen when the job was made; a resume keeps it
        return job
    want = detect.framework_torch(settings, job.framework)
    default = settings.python_bin()
    have = detect.torch_version(default)
    if not want or settings.python or want == have:
        return replace(job, forge_torch=have or want)
    return replace(job, forge_python=detect.managed_python(settings, detect.forge_key_for_torch(want)), forge_torch=want)


def _framework_setup(job: JobSpec, settings: Settings) -> JobSpec:
    """A catalog framework with a ``source`` and no interpreter of its own here is built by
    X-Forge's setup agent, from the pinned source into one environment per framework that
    every run reuses. Its ``notes`` go first among the job's framework notes."""
    entry = detect.catalog().get(job.framework or "") or {}
    notes = [n for n in entry.get("notes") or [] if n not in job.framework_notes]
    if notes:
        job = replace(job, framework_notes=[*notes, *job.framework_notes])
    fw = settings.frameworks.get(job.framework or "")
    if job.framework_source or not entry.get("source") or (fw and fw.python):
        return job
    if not detect.forge_sets_up(settings):
        return job  # check() says why
    return replace(job, framework_source=entry["source"],
                   framework_venv=job.framework_venv or str(detect.forge_venv(settings, job.framework)))


# `xe-forge patch-check --min-match` (default 32): a framework patch is accepted only when every
# sequence generates at least this many tokens, so a shorter output fails any run that patches.
MIN_OUTPUT_LEN = 32


def check(job: JobSpec, settings: Settings | None = None) -> list[str]:
    """Problems that would make the job fail before X-Forge gets to run."""
    errs = []
    if job.kind not in KINDS:
        errs.append(f"kind: one of {KINDS}")
    if job.device and not DEVICE_RE.match(job.device):
        # x-forge's kernel CLI refuses it; run/optimize take it as given and fail much later
        errs.append(f"device {job.device!r}: xpu, cpu or cuda, optionally :N (xpu:1)")
    if job.kind == "kernel" and job.dsl == "cpp" and job.device and not on_host(job.device):
        errs.append("dsl cpp is host C++: it runs with device cpu")
    if job.kind == "e2e":
        if not job.model.strip():
            errs.append("model: a Hugging Face id or a local path")
        if settings is not None:
            entry = detect.catalog().get(job.framework or "")
            if not job.framework:
                errs.append("framework: add one in Settings, or pick one")
            elif job.framework_source:
                if not detect.forge_sets_up(settings):
                    errs.append(f"framework {job.framework!r} is built by X-Forge's setup agent; this "
                                "X-Forge's run has no --framework-source yet: update X-Forge")
            elif job.framework not in settings.frameworks:
                errs.append(f"framework {job.framework!r} is built by X-Forge's setup agent; this "
                            "X-Forge's run has no --framework-source yet: update X-Forge"
                            if entry and entry.get("source") else
                            f"framework {job.framework!r} is not installed here and has no install recipe")
            if entry and device_kind(job.device) not in detect.devices(entry):
                errs.append(f"framework {entry.get('label', job.framework)} is installed here for "
                            f"{', '.join(detect.devices(entry))}, not {device_kind(job.device)}: pick a "
                            "framework that runs on this target's device")
            if entry is not None and job.workload not in detect.workloads(entry):
                errs.append(f"framework {job.framework!r} serves {', '.join(detect.workloads(entry))} "
                            f"workloads, not {job.workload}")
        for p in [job.prompt_file, job.calibration]:
            if p and not Path(p).expanduser().exists():
                errs.append(f"not found: {p}")
        if job.workload not in WORKLOADS:
            errs.append(f"workload: one of {WORKLOADS}")
        if job.workload == "action":
            return errs + _action_problems(job)
        if job.workload == "vision":
            return errs + _vision_problems(job)
        if job.input_images or job.state or job.prompt or job.calls or job.steps or job.height \
                or job.width or job.frames or job.negative_prompt or job.input_video:
            given = [n for n in ("input_images", "state", "prompt", "calls", "steps", "height", "width",
                                 "frames", "negative_prompt", "input_video") if getattr(job, n)]
            errs.append(f"workload: {', '.join(given)} not for a text run; a text run's "
                        "prompts are its prompt file")
        for name in ("batch", "input_len"):
            v = getattr(job, name)
            if v is not None and v < 1:
                errs.append(f"{name}: at least 1")
        errs += rows_problems(job.rows)
        if job.output_len is not None and job.output_len < MIN_OUTPUT_LEN:
            errs.append(f"output_len: at least {MIN_OUTPUT_LEN}; X-Forge's patch check scores "
                        f"the first {MIN_OUTPUT_LEN} generated tokens of every sequence")
        errs += prec.problems({k: getattr(job, k) for k in prec.FIELDS}, sizing.catalog())
        return errs
    if not _SAFE_NAME.match(job.kernel_name or ""):
        errs.append("kernel_name: letters, digits, '_', '.', '-' only")
    if job.mode not in MODES:
        errs.append(f"mode: one of {MODES}")
    if job.engine not in ("claude", "dspy"):
        errs.append("engine: claude or dspy")
    if job.mode == "name" and not job.kernel_repos:
        errs.append("name mode needs at least one kernel repository to search")
    if job.mode == "existing" and not (job.kernel_file or job.spec_file):
        errs.append("existing mode needs a kernel file or a spec")
    if job.mode in ("template", "code") and not job.kernel_code:
        errs.append(f"{job.mode} mode needs kernel code")
    if job.engine == "dspy" and job.mode == "name":
        errs.append("the dspy engine needs an input kernel; use claude to locate one by name")
    for p in [job.kernel_file, job.reference_file, job.spec_file, *job.kernel_repos]:
        if p and not Path(p).expanduser().exists():
            errs.append(f"not found: {p}")
    return errs


def _action_problems(job: JobSpec) -> list[str]:
    """What ``xe-forge run --workload action`` refuses, and inputs it would fail on later."""
    errs = []
    for name in ("batch", "calls", "steps"):
        v = getattr(job, name)
        if v is not None and v < 1:
            errs.append(f"{name}: at least 1")
    refused = [n for n, given in (("rows", job.rows), ("prompt_file", job.prompt_file),
                                  ("kv_cache", not prec.is_auto(job.kv_cache))) if given]
    if refused:
        errs.append(f"workload: {', '.join(refused)} for a text run only")
    if other := [n for n in ("height", "width", "frames", "negative_prompt", "input_video") if getattr(job, n)]:
        errs.append(f"workload: {', '.join(other)} for an image or video run only")
    if not job.input_images:
        errs.append("input_images: at least one; a policy acts on what it sees")
    errs += [f"input_images: {e}" for e in map(inputs.image_problem, job.input_images) if e]
    if job.state and (e := inputs.state_problem(job.state)):
        errs.append(f"state: {e}")
    errs += prec.problems({k: getattr(job, k) for k in prec.FIELDS}, sizing.catalog())
    return errs


def _vision_problems(job: JobSpec) -> list[str]:
    """What ``x-forge run --workload vision`` refuses (frontend/cli.py), and inputs it would
    fail on later."""
    errs = []
    for name in ("batch", "steps", "height", "width", "frames"):
        v = getattr(job, name)
        if v is not None and v < 1:
            errs.append(f"{name}: at least 1")
    refused = [n for n, given in (("rows", job.rows), ("prompt_file", job.prompt_file),
                                  ("kv_cache", not prec.is_auto(job.kv_cache)), ("state", job.state),
                                  ("calls", job.calls)) if given]
    if refused:
        errs.append(f"workload: {', '.join(refused)} not for an image or video run")
    errs += [f"input_images: {e}" for e in map(inputs.image_problem, job.input_images) if e]
    if job.input_video and (e := inputs.video_problem(job.input_video)):
        errs.append(f"input_video: {e}")
    errs += prec.problems({k: getattr(job, k) for k in prec.FIELDS}, sizing.catalog())
    return errs


def frames_note(frames: int | None) -> str | None:
    """Video models generate 4k+1 frames (Wan) or 8k+1 (LTX): any other count is rounded up by
    the model, and X-Forge records what ran. Said before the run, with the counts that fit."""
    if not frames or frames <= 1 or (frames - 1) % 4 == 0:
        return None
    up4 = frames + (4 - (frames - 1) % 4)
    return (f"{frames} frames: video models usually take 4k+1 (e.g. {up4}) or 8k+1; the model "
            f"may round it up, and the run records what it generated")


def rows_problems(rows: list[dict]) -> list[str]:
    """What ``xe-forge run --rows`` would refuse (frontend/rows.py ``load``), per row."""
    if not rows:
        return []
    try:
        norm = normalized_rows(rows)
    except ValueError as e:
        return [f"rows: {e}"]
    errs = []
    for i, r in enumerate(norm, 1):
        if any(r[k] < 1 for k in ROW_KEYS):
            errs.append(f"rows: row {i}: batch, input and output tokens must be at least 1")
        if r["weight"] <= 0:
            errs.append(f"rows: row {i}: weight must be above 0")
        if r["output_len"] < MIN_OUTPUT_LEN:
            errs.append(f"rows: row {i}: output_len at least {MIN_OUTPUT_LEN}; X-Forge's patch "
                        f"check scores the first {MIN_OUTPUT_LEN} generated tokens")
    if len({tuple(r[k] for k in ROW_KEYS) for r in norm}) < len(norm):
        errs.append("rows: two rows run the same batch and lengths")
    return errs


def materialize(job: JobSpec, run_dir: Path, settings: Settings) -> dict[str, str | None]:
    """Write the job's sources into ``run_dir/inputs`` and return the paths X-Forge gets."""
    if job.kind == "e2e":
        if job.workload in ("action", "vision"):
            inputs.copy_into_run(job.input_images, job.state, run_dir)
        if job.workload == "vision" and job.input_video:
            inputs.copy_video_into_run(job.input_video, run_dir)
        if job.rows:
            import yaml

            (run_dir / ROWS_FILE).write_text(yaml.safe_dump({"rows": job.rows}, sort_keys=False))
        return {"kernel": None, "reference": None, "spec": None, "lessons": None}
    inputs_dir = run_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    kernel, reference, spec = job.kernel_file, job.reference_file, job.spec_file
    if job.kernel_code:
        fname = job.kernel_filename or f"{job.kernel_name}{_EXT.get(job.dsl or '', '.py')}"
        kernel = str(inputs_dir / Path(fname).name)
        Path(kernel).write_text(job.kernel_code)
    if job.reference_code:
        reference = str(inputs_dir / f"{job.kernel_name}_pytorch.py")
        Path(reference).write_text(job.reference_code)
    if job.spec_yaml and job.spec_yaml.strip():
        spec = str(inputs_dir / f"{job.kernel_name}.yaml")
        Path(spec).write_text(job.spec_yaml)
    lessons = _lessons(job, run_dir, settings)
    return {"kernel": kernel, "reference": reference, "spec": spec, "lessons": lessons}


def _lessons(job: JobSpec, run_dir: Path, settings: Settings) -> str | None:
    """A per-run ledger: the shared ledger's files linked in, plus this run's hints.

    X-Forge reads every file in the --lessons directory and appends to the one named
    after the kernel. Linking the shared files (the kernel's own included) keeps that
    append landing in the shared ledger, while the hints stay with this run only.
    """
    shared = settings.lessons_path() if job.use_lessons else None
    if not shared and not job.hints.strip():
        return None
    d = run_dir / "lessons"
    d.mkdir(parents=True, exist_ok=True)
    if shared:
        shared.mkdir(parents=True, exist_ok=True)
        own = shared / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', job.kernel_name).strip('._-')}.md"
        own.touch(exist_ok=True)
        for f in sorted(shared.iterdir()):
            if f.is_file() and not (d / f.name).exists():
                (d / f.name).symlink_to(f)
    if job.hints.strip():
        (d / "zz-ui-hints.md").write_text(
            "# Guidance from the person who launched this run\n\n" + job.hints.strip() + "\n"
        )
    return str(d)


def argv(job: JobSpec, run_dir: Path, settings: Settings, paths: dict) -> list[str]:
    ws = run_dir / "workspace"
    cmd = [settings.python_bin(), "-m", "x_forge.cli",
           "--engine", job.engine, "--dsl", job.dsl, "--device", job.device,
           "--name", job.kernel_name]
    if job.engine == "claude":
        cmd += ["--workspace", str(ws), "--auto-launch"]
        if job.max_turns:
            cmd += ["--max-turns", str(job.max_turns)]
    else:
        ext = Path(paths["kernel"] or "k.py").suffix
        cmd += ["--trials-dir", str(ws / "trials"),
                "--output", str(ws / "output" / f"{job.kernel_name}_optimized{ext}")]
    if paths.get("kernel"):
        cmd += ["--input", paths["kernel"]]
    if paths.get("reference"):
        cmd += ["--reference", paths["reference"]]
    if paths.get("spec"):
        cmd += ["--spec", paths["spec"]]
    if job.variant:
        cmd += ["--variant", job.variant]
    if job.max_trials:
        cmd += ["--max-trials", str(job.max_trials)]
    if job.unitrace is True:
        cmd += ["--unitrace"]
    elif job.unitrace is False:
        cmd += ["--no-unitrace"]
    if job.rtol is not None:
        cmd += ["--rtol", str(job.rtol)]
    if job.atol is not None:
        cmd += ["--atol", str(job.atol)]
    if job.target_dtype:
        cmd += ["--target-dtype", job.target_dtype]
    for repo in job.kernel_repos:
        cmd += ["--kernel-repo", str(Path(repo).expanduser())]
    if paths.get("lessons"):
        cmd += ["--lessons", paths["lessons"]]
    cmd += list(job.extra_args)
    return cmd


def repos_dir(job: JobSpec, run_dir: Path) -> str:
    return str(run_dir / "repos")


def stack_python(job: JobSpec, run_dir: Path, settings: Settings) -> str | None:
    """The interpreter of the framework as this run patched it, else the framework's own."""
    import json

    for f in (run_dir / "workspace" / "stack.json", run_dir / "workspace" / "setup" / "framework.json"):
        try:  # the patched stack, else the environment X-Forge built for this run
            return json.loads(f.read_text())["python"]
        except (OSError, ValueError, KeyError):
            continue
    fw = settings.frameworks.get(job.framework or "")
    return fw.python if fw else None


def prompt_path(job: JobSpec, settings: Settings) -> Path | None:
    """The text a model run's prompts are sliced from; None means synthetic token ids."""
    if job.prompt_file:
        return Path(job.prompt_file).expanduser()
    entry = detect.catalog().get(f"_{job.prompts}") or {}
    return settings.cache_path / "prompts" / entry["file"] if entry.get("file") else None


def _prompt_lines(job: JobSpec, settings: Settings) -> list[str]:
    """Fetch the default prompt text the first time any run needs it."""
    entry = detect.catalog().get(f"_{job.prompts}") or {}
    if job.prompt_file or not entry.get("fetch") or job.workload != "text":
        return []
    path = shlex.quote(str(prompt_path(job, settings)))
    return [
        f"if [ ! -s {path} ]; then",
        f"    mkdir -p {shlex.quote(str(settings.cache_path / 'prompts'))}",
        f"    exec 5>{path}.lock",
        "    flock 5",
        f"    if [ ! -s {path} ]; then",
        f'        echo "[xe-forge-ui] downloading {entry.get("label", job.prompts)} prompts"',
        '        XF_FETCH_DIR=$(mktemp -d)',
        f'        ( set -e; export XF_FETCH_DIR XF_PROMPT_TMP={path}.tmp',
        *[f"        {ln}" for ln in str(entry["fetch"]).rstrip().splitlines()],
        f"          mv {path}.tmp {path} )",
        '        xf_rc=$?; rm -rf "$XF_FETCH_DIR"',
        f'        if [ "$xf_rc" -ne 0 ]; then echo "[xe-forge-ui] could not download the prompts"; rm -f {path}.tmp; exit 1; fi',
        "    fi",
        "    exec 5>&-",
        "fi",
    ]


def e2e_run_argv(job: JobSpec, run_dir: Path, settings: Settings, plan: dict) -> list[str]:
    """``xe-forge run``: every step, reusing what its own gates find finished."""
    fw = settings.frameworks.get(job.framework or "") or Framework()
    action = job.workload == "action"
    vision = job.workload == "vision"
    cmd = [forge_python(job, settings), "-m", "x_forge.cli", "run",
           "-o", str(run_dir / "workspace"),
           "--framework", job.framework, "--model", job.model,
           *(["--framework-source", job.framework_source,
              *(["--framework-venv", job.framework_venv] if job.framework_venv else [])]
             if job.framework_source else ["--framework-python", fw.python]),
           *(_action_args(job, run_dir) if action else _vision_args(job, run_dir) if vision else
             ["--rows", str(run_dir / ROWS_FILE)] if job.rows else
             ["--batch", str(job.batch), "--input-len", str(job.input_len),
              "--output-len", str(job.output_len)]),
           "--top", str(job.top), "--min-gain", str(job.min_gain),
           "--name-coverage", str(job.name_coverage),
           "--kernel-repos", repos_dir(job, run_dir),
           "--engine", job.engine, "--device", job.device]
    if fw.reference_python:
        cmd += ["--reference-python", fw.reference_python]
    taken = prec.forge_flags(settings.root)
    for key in prec.FIELDS:  # auto is never passed: a run without the flags is today's run
        if not prec.is_auto(getattr(job, key)):
            cmd += [prec.flag_for(key, taken) or prec.FLAGS[key], str(getattr(job, key))]
    for note in job.framework_notes:
        if note.strip():
            cmd += ["--framework-note", note.strip()]
    prompts = None if job.workload != "text" else prompt_path(job, settings)
    if prompts:
        cmd += ["--prompt-file", str(prompts)]
    cmd += [_CALIB]
    if job.max_turns:
        cmd += ["--max-turns", str(job.max_turns)]
    if job.agent_max_turns:
        cmd += ["--agent-max-turns", str(job.agent_max_turns)]
    if plan.get("analyze_only"):
        cmd += ["--analyze-only"]
    if plan.get("fuse"):
        cmd += ["--fuse", "--fuse-top", str(job.fuse_top)]
    if plan.get("prove"):
        cmd += ["--prove", "--prove-repeat", str(job.prove_repeat)]
    if job.stack_check:
        cmd += ["--stack-check"]
    if job.compiler_flags:
        cmd += ["--compiler-flags", job.compiler_flags]
    if plan.get("only"):
        cmd += ["--only", *plan["only"]]
    return cmd + (["--", *job.extra_args] if job.extra_args else [])


def _action_args(job: JobSpec, run_dir: Path) -> list[str]:
    """A policy's workload: its copies of the inputs, and only what X-Forge takes for action
    (no --input-len, --output-len, --rows, --prompt-file, --kv-cache or vision sizes)."""
    args = ["--workload", "action", "--batch", str(job.batch), "--calls", str(job.calls)]
    for img in inputs.run_images(job.input_images, run_dir):
        args += ["--input-image", img]
    if job.prompt and job.prompt.strip():
        args += ["--prompt", job.prompt.strip()]
    if job.state:
        args += ["--state", inputs.run_state(job.state, run_dir)]
    if job.steps:
        args += ["--steps", str(job.steps)]
    return args


def _vision_args(job: JobSpec, run_dir: Path) -> list[str]:
    """An image or video model's workload (X-Forge frontend/cli.py WORKLOADS["vision"]): its
    size, steps and frames, its copies of the input images, the prompts only when set (empty
    leaves X-Forge's VISION_PROMPT). Never --input-len/--output-len/--rows/--prompt-file/
    --kv-cache/--state/--calls, which X-Forge refuses with vision."""
    args = ["--workload", "vision", "--batch", str(job.batch), "--steps", str(job.steps),
            "--height", str(job.height), "--width", str(job.width), "--frames", str(job.frames)]
    for img in inputs.run_images(job.input_images, run_dir):
        args += ["--input-image", img]
    if job.prompt and job.prompt.strip():
        args += ["--prompt", job.prompt.strip()]
    if job.negative_prompt and job.negative_prompt.strip():
        args += ["--negative-prompt", job.negative_prompt.strip()]
    return args


def e2e_optimize_argv(job: JobSpec, run_dir: Path, settings: Settings, plan: dict) -> list[str]:
    """``xe-forge optimize``: the rest of a manifest, without redoing what produced it."""
    cmd = [forge_python(job, settings), "-m", "x_forge.cli", "optimize",
           str(run_dir / "workspace" / "kernels.yaml"),
           "--engine", job.engine, "--device", job.device,
           "--kernel-repos", repos_dir(job, run_dir)]
    if job.max_turns:
        cmd += ["--max-turns", str(job.max_turns)]
    if job.compiler_flags:
        cmd += ["--compiler-flags", job.compiler_flags]
    if plan.get("only"):
        cmd += ["--only", *plan["only"]]
    rest = list(job.extra_args)
    py = stack_python(job, run_dir, settings) if job.stack_check else None
    if py:
        rest = ["--stack-python", py, *rest]
    return cmd + (["--", *rest] if rest else [])


def _framework_device_env(job: JobSpec) -> dict[str, str]:
    """What a framework's catalog entry exports on this job's kind of device (env_device)."""
    if job.kind != "e2e":
        return {}
    by_device = (detect.catalog().get(job.framework or "") or {}).get("env_device") or {}
    return {k: str(v) for k, v in (by_device.get(device_kind(job.device)) or {}).items()}


def _env_lines(job: JobSpec, settings: Settings, target: Target) -> list[str]:
    fw = settings.frameworks.get(job.framework or "") if job.kind == "e2e" else None
    lines = []
    if fw and fw.python:
        # A symlinked interpreter is not followed: the environment is the directory above bin/.
        venv = Path(fw.python).expanduser().parent.parent
        lines.append(f"export XF_FRAMEWORK_VENV={shlex.quote(str(venv))}")
    lines += [settings.env_setup.rstrip(), target.env_setup.rstrip()]
    if fw and fw.env_setup.strip():
        lines.append(fw.env_setup.rstrip())
    if settings.env_file:
        f = shlex.quote(str(Path(settings.env_file).expanduser()))
        lines.append(f"if [ -f {f} ]; then set -a; source {f}; set +a; fi")
    bins = [Path(b).parent for b in (forge_python(job, settings), settings.tools.claude_bin) if "/" in b]
    if bins:
        path = ":".join(shlex.quote(str(b)) for b in bins)
        lines.append(f'export PATH={path}:"$PATH"')
    lines.append('export PYTHONPATH="$X_FORGE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"')
    exports = {"X_FORGE_CACHE": settings.cache_dir and str(settings.cache_path),
               "UNITRACE_BIN": settings.tools.unitrace_bin,
               "X_FORGE_AGENT_TIMEOUT": settings.agent.timeout_s,
               "X_FORGE_AGENT_RESUMES": settings.agent.resumes,
               # a hung built-in benchmark ends in VERDICT: TIMEOUT after this many seconds per
               # shape, instead of X-Forge's EXTERNAL_TIMEOUT (30 min) per shape
               "X_FORGE_BENCHMARK_TIMEOUT": settings.agent.benchmark_timeout_s,
               "LLM_FAST_MODEL": settings.agent.fast_model,
               # what every X-Forge step, calibrate included, falls back to without --device
               "X_FORGE_DEVICE": job.device,
               "PERF_BIN": settings.tools.perf_bin,
               "PERF_ENABLED": None if settings.tools.perf_enabled is None
               else str(settings.tools.perf_enabled).lower(),
               **(settings.timing.env() if on_host(job.device) else {}),
               **_framework_device_env(job)}
    lines += [f"export {k}={shlex.quote(str(v))}" for k, v in exports.items() if v not in (None, "")]
    return [ln for ln in lines if ln]


def _gpu_check_lines(job: JobSpec, settings: Settings) -> list[str]:
    """Stop in seconds when X-Forge's torch sees no GPU after the environment setup. Every
    benchmark needs one, and without it each kernel's agent session runs to its baseline gate
    and gives up (seen in a real run: compiler vars.sh without UMF, ~$6 and 12 min a kernel).
    An interpreter without torch is not checked."""
    if device_kind(job.device) != "xpu" or not settings.gpu_check:
        return []
    # xpu:N needs N+1 cards visible (after the target's ZE_AFFINITY_MASK, if any)
    need = int(job.device.split(":")[1]) + 1 if job.device and ":" in job.device else 1
    py = shlex.quote(forge_python(job, settings))
    return [
        f"if {py} -c 'import torch' >/dev/null 2>&1; then",
        f"    xf_gpus=$({py} -c 'import torch; print(torch.xpu.device_count())' 2>/dev/null | tail -n 1)",
        # Only an explicit count stops it: no answer (a stub, an error) is not a verdict.
        f'    if [ -n "$xf_gpus" ] && [ "$xf_gpus" -lt {need} ] 2>/dev/null; then',
        f'        echo "[xe-forge-ui] X-Forge\'s torch sees $xf_gpus XPU device(s), {job.device or "xpu"} needs {need}'
        ' (torch.xpu.device_count()) after the environment setup. Check Settings > Environment setup: oneAPI, UMF,'
        ' LD_LIBRARY_PATH, and the target\'s card variable."',
        "        exit 1",
        "    fi",
        '    [ -n "$xf_gpus" ] && echo "[xe-forge-ui] XPU devices visible to X-Forge: $xf_gpus"',
        "fi",
    ]


def calibration_path(job: JobSpec, settings: Settings, target: Target | None) -> Path:
    """Where the UI keeps the calibration it measured for this job's device. On a GPU, one per
    target. On a CPU, one per target and placement: X-Forge's calibration of a host holds the
    CPUs, memory nodes and threads it was measured on, and timing against another placement's
    roofs would be wrong; the placement is the pin command, the shell setup and Slurm's options."""
    key = job.target or "default"
    if not on_host(job.device):
        return settings.cache_path / "calibration" / f"ui-{key}.json"
    t = target or Target()
    placement = json.dumps([t.pin, t.env_setup, settings.env_setup, t.extra_directives, job.slurm or {},
                            t.partition], sort_keys=True)
    tag = hashlib.sha256(placement.encode()).hexdigest()[:10]
    return settings.cache_path / "calibration" / f"ui-{key}-cpu-{tag}.json"


def _calibration_lines(job: JobSpec, settings: Settings, target: Target | None) -> list[str]:
    """Fill ``XF_CALIB`` with ``--calibration <file>``, measuring the device the first time,
    under the same pinning as the run. The file used is recorded in the attempt."""
    fw = settings.frameworks.get(job.framework or "") or Framework()
    given = job.calibration or fw.calibration
    if given:
        f = shlex.quote(str(Path(given).expanduser()))
        return [f"XF_CALIB=(--calibration {f})", f'echo {f} > "$ATTEMPT_DIR/calibration"']
    path = calibration_path(job, settings, target)
    f = shlex.quote(str(path))
    py = shlex.quote(forge_python(job, settings))
    pin = f"{target.pin.strip()} " if target is not None and on_host(job.device) and target.pin.strip() else ""
    device = f" --device {shlex.quote(job.device)}" if job.device else ""
    what = "this machine's CPUs (this placement)" if on_host(job.device) else "this device"
    return [
        "XF_CALIB=()",
        f"if [ ! -s {f} ]; then",
        f"    mkdir -p {shlex.quote(str(path.parent))}",
        f'    echo "[xe-forge-ui] measuring {what} once: memory bandwidth and matmul peaks ({path.name})"',
        f'    {pin}{py} -m x_forge.cli calibrate -o {f}{device} || echo "[xe-forge-ui] calibration failed"',
        f"    grep -q '\"all\": \"no GPU' {f} 2>/dev/null && rm -f {f}",
        "fi",
        f'[ -s {f} ] && XF_CALIB=(--calibration {f}) && echo {f} > "$ATTEMPT_DIR/calibration"',
    ]


def pinned_pyproject(pinned: dict, venv_dir: Path) -> str:
    """A catalog entry's ``pinned`` block as a pyproject uv installs from (``-r``): exact
    requirements, and each index's packages taken from that index only (``explicit``), so
    no package is chosen by the highest version across indexes (dependency confusion: a name
    squatted on PyPI, or a CUDA build beside the XPU one). ``editable`` maps a package to a
    local source. ``$XF_FRAMEWORK_VENV`` in a requirement or path is the environment."""
    def sub(s) -> str:
        return str(s).replace("$XF_FRAMEWORK_VENV", str(venv_dir))

    editable = {k: sub(p) for k, p in (pinned.get("editable") or {}).items()}
    deps = [sub(r) for r in pinned.get("requires") or []]
    deps += [k for k in editable if k not in deps]
    out = ["[project]", 'name = "xf-pinned"', 'version = "0"', f"dependencies = {json.dumps(deps)}"]
    sources: dict[str, str] = {}
    for name, idx in (pinned.get("indexes") or {}).items():
        out += ["", "[[tool.uv.index]]", f"name = {json.dumps(name)}", f"url = {json.dumps(idx['url'])}",
                "explicit = true"]
        sources.update({p: f"{{ index = {json.dumps(name)} }}" for p in idx.get("packages") or []})
    sources.update({k: f"{{ path = {json.dumps(p)}, editable = true }}" for k, p in editable.items()})
    if sources:
        out += ["", "[tool.uv.sources]", *(f"{json.dumps(k)} = {v}" for k, v in sources.items())]
    return "\n".join(out) + "\n"


def _one_install(key: str, venv_dir: Path, entry: dict, log: str, done: str, required: bool = True) -> list[str]:
    venv = shlex.quote(str(venv_dir))
    name = key.lstrip("_")
    make = f'{shlex.quote(str(entry["python"]))} -m venv "$XF_FRAMEWORK_VENV"' if entry.get("python") \
        else 'mkdir -p "$XF_FRAMEWORK_VENV"'
    pin = []
    if entry.get("pinned"):  # the recipe installs it with: uv pip install -r "$XF_PINNED"
        pin = ['mkdir -p "$XF_FRAMEWORK_VENV/xf-pinned"',
               f"printf '%s' {shlex.quote(pinned_pyproject(entry['pinned'], venv_dir))} "
               '> "$XF_FRAMEWORK_VENV/xf-pinned/pyproject.toml"',
               'export XF_PINNED="$XF_FRAMEWORK_VENV/xf-pinned/pyproject.toml"']
    give_up = ["            exit 1"] if required else \
        [f'            echo "[xe-forge-ui] continuing without {name}"']
    return [
        f"mkdir -p {shlex.quote(str(venv_dir.parent))}",
        f"if [ ! -f {venv}/.xf-ready ]; then",
        f"    exec 7>{venv}.lock",
        "    flock 7  # another run may be installing the same thing",
        f"    if [ ! -f {venv}/.xf-ready ]; then",
        f'        echo "[xe-forge-ui] installing {name}; log: framework-install.log"',
        "        (",
        "            set -e",
        f"            export XF_FRAMEWORK_VENV={venv}",
        f"            rm -rf {venv}",
        f"            {make}",
        *[f"            {ln}" for ln in pin],
        *[f"            {ln}" for ln in str(entry["install"]).rstrip().splitlines()],
        f"        ) >> {log} 2>&1",
        '        if [ "$?" -ne 0 ]; then',
        f'            echo "[xe-forge-ui] could not install {name}:"; tail -20 {log}',
        *give_up,
        "        else",
        f"            touch {venv}/.xf-ready",
        "        fi",
        f"        touch {done}",
        "    fi",
        "    exec 7>&-",
        "fi",
    ]


def _host_lines(job: JobSpec, settings: Settings, target: Target | None = None) -> list[str]:
    """On a CPU: X-Forge profiles with perf (capture under `perf record`, trials with `perf
    stat`), which it does not check first; a perf it cannot use fails the capture an agent
    session in. Stop now instead, and record the placement the run is timed under."""
    stop = settings.gpu_check and settings.tools.perf_enabled is not False
    # what the run gets: the placement read under the target's pin, which wraps only X-Forge
    pin = f"{target.pin.strip()} " if target is not None and target.pin.strip() else ""
    return [
        'xf_perf=$(command -v "${PERF_BIN:-perf}" 2>/dev/null || true)',
        "xf_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo '?')",
        'echo "[xe-forge-ui] host run: perf ${xf_perf:-not found}, perf_event_paranoid $xf_paranoid, '
        f'CPUs $({pin}bash -c \'taskset -pc $$\' 2>/dev/null | sed "s/.*: //"), OMP_NUM_THREADS=${{OMP_NUM_THREADS:-unset}}'
        + (f', pinned with: {shlex.quote(pin.strip())}"' if pin else ', not pinned"'),
        f'command -v numactl >/dev/null 2>&1 && {pin}numactl --show 2>/dev/null | grep -E "^(cpubind|nodebind|membind|policy)" '
        '| sed "s/^/[xe-forge-ui]   /"',
        *([
            'if [ -z "$xf_perf" ]; then echo "[xe-forge-ui] perf is not on PATH (or PERF_BIN) on this node: '
            'X-Forge profiles a host run with it. Install it, set Settings > Tools > perf, or turn perf off."; exit 1; fi',
            'if [ "$xf_paranoid" != "?" ] && [ "$xf_paranoid" -gt 1 ]; then echo "[xe-forge-ui] '
            'perf_event_paranoid is $xf_paranoid here: perf cannot profile this user\'s processes (needs <= 1)."; exit 1; fi',
        ] if stop else []),
    ]


def _metrics_lines(job: JobSpec, settings: Settings, run_dir: Path, target: Target | None = None) -> list[str]:
    """Find the Metrics Library on the machine running the job; build it if asked and able.
    A host run has no use for it: perf, not unitrace, profiles there."""
    if on_host(job.device):
        return _host_lines(job, settings, target)
    search = detect.metrics_search_lines(settings)
    entry = detect.catalog().get(detect.METRICS_KEY) or {}
    lines = list(search)
    if job.build_metrics and entry.get("install"):
        ws = run_dir / "workspace"
        log = shlex.quote(str(ws / "framework-install.log"))
        done = shlex.quote(str(ws / "framework-install.done"))
        tools = " ".join(shlex.quote(t) for t in entry.get("needs") or [])
        block = _one_install(detect.METRICS_KEY, settings.tools_path / "metrics-library", entry, log, done, required=False)
        lines += [
            'if [ -z "$XF_METRICS" ]; then',
            '    xf_no=""',
            f'    for xf_t in {tools}; do command -v "$xf_t" >/dev/null 2>&1 || xf_no="$xf_no $xf_t"; done',
            '    if [ -n "$xf_no" ]; then',
            '        echo "[xe-forge-ui] cannot build the Metrics Library here; missing:$xf_no"',
            "    else",
            f"        mkdir -p {shlex.quote(str(ws))}",
            *[f"        {ln}" for ln in block],
            *[f"        {ln}" for ln in search],
            "    fi",
            "fi",
        ]
    return lines + [
        'if [ -n "$XF_METRICS" ]; then echo "[xe-forge-ui] Metrics Library: $XF_METRICS"; '
        'export LD_LIBRARY_PATH="${XF_METRICS%/*}:${LD_LIBRARY_PATH:-}"; '
        'else echo "[xe-forge-ui] Metrics Library not found: unitrace hardware counters may be unavailable"; fi',
        'echo "${XF_METRICS:-missing}" > "$ATTEMPT_DIR/metrics-library"',
    ]


def _forge_command_lines(settings: Settings, job: JobSpec | None = None) -> list[str]:
    """X-Forge's agents call ``x-forge-skill``. An environment the UI installed before the
    rename from Xe-Forge has only ``xe-forge-skill`` (its install is marked ready, so it is never
    redone): register the checkout again, without touching any dependency."""
    py = forge_python(job, settings) if job is not None else settings.python_bin()
    if py != detect.managed_python(settings, detect.FORGE_KEY):
        return []  # a per-torch environment is installed with today's X-Forge, commands and all
    q = shlex.quote(py)
    skill = shlex.quote(str(Path(py).parent / "x-forge-skill"))
    return [
        f"if [ -x {q} ] && [ ! -x {skill} ]; then",
        '    echo "[xe-forge-ui] registering X-Forge\'s commands (x-forge, x-forge-skill) in its environment"',
        f'    {q} -m pip install -q --no-deps -e "$X_FORGE_ROOT" || echo "[xe-forge-ui] could not register X-Forge\'s commands"',
        "fi",
    ]


def _install_lines(job: JobSpec, settings: Settings, run_dir: Path) -> list[str]:
    """Install, into the UI's own directory, what this run needs and is not there yet."""
    cat = detect.catalog()
    ws = run_dir / "workspace"
    log, done = shlex.quote(str(ws / "framework-install.log")), shlex.quote(str(ws / "framework-install.done"))
    wanted = []
    if job.forge_python and job.forge_python != settings.python_bin():
        if job.kind == "e2e" and not (Path(job.forge_python).parent.parent / ".xf-ready").is_file():
            wanted.append((detect.forge_key_for_torch(job.forge_torch or ""), Path(job.forge_python).parent.parent,
                           detect.forge_entry_for_torch(cat["_xe-forge"], job.forge_torch or "")))
    elif detect.forge_needs_install(settings):
        wanted.append(("_xe-forge", Path(settings.python_bin()).parent.parent, cat["_xe-forge"]))
    fw = settings.frameworks.get(job.framework or "") if job.kind == "e2e" else None
    entry = cat.get(job.framework or "") or {}
    if fw and fw.managed and entry.get("install"):
        wanted.append((job.framework, Path(fw.python).parent.parent, entry))
    if not wanted:
        return []
    lines = [f"mkdir -p {shlex.quote(str(ws))}"]
    for key, venv, e in wanted:
        lines += _one_install(key, venv, e, log, done)
    return lines


def _repo_lines(job: JobSpec, settings: Settings, run_dir: Path) -> list[str]:
    """Give the run one directory of kernel repositories, cloning any the framework lacks.

    With pinning, the run gets its own detached clones: X-Forge's naming agent fast-forwards a
    checkout on a clean branch and leaves detached or modified ones alone, so they keep the run
    on the commits it started with. A checkout that is already detached or modified, or has
    submodules, was set up on purpose and is linked as it is.
    """
    dst = shlex.quote(repos_dir(job, run_dir))
    shared = Path(job.kernel_repos_dir or "").expanduser()
    src = shlex.quote(str(shared))
    pin = "1" if job.pin_repos else ""
    lines = [
        f"mkdir -p {dst} {src}",
        f"XF_PIN={pin}",
        "_xf_add_repo() {",
        f'    local src="$1" d={dst}/"$(basename "$2")"',
        '    [ -e "$d" ] && return 0',
        '    if [ -n "$XF_PIN" ] && [ -d "$src/.git" ] && git -C "$src" symbolic-ref -q HEAD >/dev/null \\',
        '        && [ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ] \\',
        '        && [ -z "$(git -C "$src" submodule status 2>/dev/null)" ]; then',
        '        echo "[xe-forge-ui] pinning $(basename "$2") at $(git -C "$src" rev-parse --short HEAD)"',
        '        git clone --quiet --shared --no-checkout "$src" "$d.tmp" \\',
        '            && git -C "$d.tmp" checkout --quiet --detach "$(git -C "$src" rev-parse HEAD)" \\',
        '            && mv "$d.tmp" "$d" \\',
        '            || { rm -rf "$d.tmp"; echo "[xe-forge-ui] could not pin $2"; exit 1; }',
        "    else",
        '        ln -s "$src" "$d"',
        "    fi",
        "}",
    ]
    entry = detect.catalog().get(job.framework or "") or {}
    for name, url in (entry.get("repos") or {}).items():
        path = shared / name
        p, n, u = shlex.quote(str(path)), shlex.quote(name), shlex.quote(str(url))
        # A clone that was killed leaves a .git with no commit: that does not count as there.
        ok = f"git --git-dir={p}/.git rev-parse -q --verify HEAD >/dev/null 2>&1"
        lines += [
            f"if ! {ok}; then",
            f'    echo "[xe-forge-ui] cloning {name}"',
            f"    mkdir -p {shlex.quote(str(path.parent))}",
            # A transfer that stalls never ends on its own (a real clone sat 15 min at 0% CPU in
            # index-pack): under 1 KB/s for 60 s aborts it, and it is tried three times.
            f"    (flock 6; {ok} || {{ for xf_try in 1 2 3; do rm -rf {p}.tmp {p}; "
            f"git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 clone --quiet --depth 1 {u} {p}.tmp "
            f"&& mv {p}.tmp {p} && break; echo \"[xe-forge-ui] clone of {name} failed or stalled "
            f"(try $xf_try of 3)\"; [ $xf_try -lt 3 ] && sleep 10; done; {ok}; }}) 6>{p}.lock \\",
            f'        || {{ echo "[xe-forge-ui] could not clone {name}"; exit 1; }}',
            "fi",
            f"_xf_add_repo {p} {n}",
        ]
    lines += [
        f"for xf_src in {src}/*; do",
        '    [ -d "$xf_src" ] && _xf_add_repo "$xf_src" "$xf_src"',
        "done",
    ]
    return lines


_SWEEP = r"""_xf_members() {
    local p
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$$" ] && continue
        grep -qaxz "X_FORGE_UI_ATTEMPT=$X_FORGE_UI_ATTEMPT" "$p/environ" 2>/dev/null && echo "${p#/proc/}"
    done
}
# Everything this attempt started carries the marker, even what left its process group.
_xf_sweep() {
    local pids i
    pids=$(_xf_members)
    [ -n "$pids" ] || return 0
    echo "[xe-forge-ui] stopping leftover processes: $(echo $pids)"
    kill -TERM $pids 2>/dev/null
    for ((i = 0; i < XF_SWEEP_GRACE; i++)); do
        sleep 1
        pids=$(_xf_members)
        [ -n "$pids" ] || return 0
    done
    kill -KILL $pids 2>/dev/null
    return 0
}"""


def script(
    job: JobSpec,
    run_dir: Path,
    attempt_dir: Path,
    settings: Settings,
    target: Target,
    cmd: list[str],
    header: str,
    lock: str = "",
    calibrate: bool = False,
) -> str:
    def render(args: list[str]) -> list[str]:
        return ['"${XF_CALIB[@]}"' if a == _CALIB else shlex.quote(a) for a in args]

    quoted = " \\\n    ".join(render(cmd))
    if on_host(job.device) and target.pin.strip():  # the cores and memory the run is timed on
        quoted = f"{target.pin.strip()} {quoted}"
    shown = " ".join(a for a in render(cmd) if a != '"${XF_CALIB[@]}"')
    pre = []
    if job.kind == "kernel" and job.engine != "claude":
        pre.append(f"mkdir -p {shlex.quote(str(run_dir / 'workspace' / 'output'))}")
    pre += _install_lines(job, settings, run_dir)
    pre += _forge_command_lines(settings, job)
    if job.kind == "e2e":
        pre += _repo_lines(job, settings, run_dir)
        pre += _prompt_lines(job, settings)
    pre += _metrics_lines(job, settings, run_dir, target)
    if calibrate:
        pre += _calibration_lines(job, settings, target)
    marker = f"{run_dir.name}/{attempt_dir.name}"
    return "\n".join([
        "#!/bin/bash",
        header.rstrip(),
        "# Written by xe-forge-ui. Re-run by hand with: bash launch.sh",
        "set -uo pipefail",
        f"RUN_DIR={shlex.quote(str(run_dir))}",
        f"ATTEMPT_DIR={shlex.quote(str(attempt_dir))}",
        f"export X_FORGE_ROOT={shlex.quote(str(settings.root))}",
        f"export X_FORGE_DSL={shlex.quote(job.dsl or '')}",
        f"export X_FORGE_UI_ATTEMPT={shlex.quote(marker)}",
        f"XF_SWEEP_GRACE={int(target.sweep_grace_s)}",
        _SWEEP,
        'trap \'xf_code=$?; trap - TERM; _xf_sweep; echo "$xf_code" > "$ATTEMPT_DIR/exit_code"\' EXIT',
        "trap 'exit 143' TERM",
        # One attempt at a time, whatever the UI believes about the previous one.
        'exec 8>>"$RUN_DIR/run.lock"',
        'if ! flock -n 8; then echo "[xe-forge-ui] another attempt of this run is still active"; exit 75; fi',
        *([lock.rstrip()] if lock else []),
        'date +%s > "$ATTEMPT_DIR/started"',
        *_env_lines(job, settings, target),
        # X-Forge exits when any variable still has its old name's prefix; a profile or an
        # env_setup written before the rename may set one (XE_FORGE_UI_HOME, XE_FORGE_ROOT, ...).
        'unset "${!XE_FORGE_@}"',
        *_gpu_check_lines(job, settings),
        'cd "$X_FORGE_ROOT"',
        *pre,
        f"echo {shlex.quote('+ ' + shown)}",
        f"{quoted} &",
        "XF_CHILD=$!",
        'trap \'date +%s > "$ATTEMPT_DIR/signalled"; kill -TERM "$XF_CHILD" 2>/dev/null\' TERM',
        'wait "$XF_CHILD"; xf_rc=$?',
        'while kill -0 "$XF_CHILD" 2>/dev/null; do wait "$XF_CHILD"; xf_rc=$?; done',
        'exit "$xf_rc"',
        "",
    ])
