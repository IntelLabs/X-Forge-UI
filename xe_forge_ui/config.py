"""Settings: where X-Forge lives, where runs go, what frameworks exist, how jobs are launched.

Stored as YAML in ``$X_FORGE_UI_HOME/config.yaml`` (formerly ``$XE_FORGE_UI_HOME``) (default ``~/.xe_forge_ui``). Anything that
applies to more than one run belongs here. Credentials do not: ``env_file`` names a file the job
script sources, and neither the file nor its contents ever enter the config or a run directory.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

# Sourced before every job, local or Slurm, so both run X-Forge in the same environment.
# Site toolchains (oneAPI, GPU driver vars) are added on the Settings page; none is assumed here.
DEFAULT_ENV_SETUP = """\
set +u
[ -f "$X_FORGE_ROOT/.venv/bin/activate" ] && source "$X_FORGE_ROOT/.venv/bin/activate"
set -u
"""

# X-Forge (formerly Xe-Forge): its Python package under <root>/src, and the prefix of its
# environment variables. It exits when a variable still has OLD_ENV_PREFIX.
FORGE_PKG = "x_forge"
OLD_FORGE_PKG = "xe_forge"
OLD_ENV_PREFIX = "XE_FORGE_"
ENV_PREFIX = "X_FORGE_"


def forge_src(root: Path) -> Path:
    """The X-Forge package directory of the checkout at ``root``."""
    return Path(root) / "src" / FORGE_PKG


def _env(name: str, default=None):
    """``X_FORGE_<name>``, or the name it had before the rename."""
    return os.environ.get(ENV_PREFIX + name) or os.environ.get(OLD_ENV_PREFIX + name) or default


def home_dir() -> Path:
    return Path(_env("UI_HOME", Path.home() / ".xe_forge_ui")).expanduser()


# What X-Forge's --device takes: a kind, optionally an index (x_forge/cli.py _device_arg).
DEVICE_RE = re.compile(r"^(xpu|cuda|cpu)(:\d+)?$")


def device_kind(device: str | None) -> str:
    """``xpu``, ``cuda`` or ``cpu`` of a device string (``xpu:1`` -> ``xpu``); xpu when empty."""
    return (device or "xpu").split(":")[0]


def on_host(device: str | None) -> bool:
    """The model runs on the host's CPU: perf, not unitrace; host memory, not a card."""
    return device_kind(device) == "cpu"


@dataclass
class Target:
    """Where a job runs: a transport (how the machine is reached) and a scheduler."""

    transport: str = "local"
    scheduler: str = "none"  # none | slurm
    host: str = ""  # for a future ssh transport
    # What the jobs here run on (X-Forge --device: xpu, cpu, cuda, optionally :N). Empty: the
    # default device. A CPU node or partition is a target like any other; its placement
    # (numactl, taskset, OMP_* threads) goes in env_setup, where calibration runs under it too.
    device: str = ""
    # On a CPU: the command a run is started under, so its cores and memory are pinned, e.g.
    # `numactl --cpunodebind=0 --membind=0` (one socket). It wraps X-Forge and its calibration
    # alike: a calibration is only valid for the placement it was measured under.
    pin: str = ""
    devices: list[int] = field(default_factory=lambda: [0])
    device_env: str = "ZE_AFFINITY_MASK"  # set to the card index on a target with no scheduler
    partition: str = ""
    card: str = ""  # a key of the sizing catalog's cards; empty: found from partition or local GPU
    time: str = "23:59:00"
    nodes: int = 1
    ntasks: int = 1
    cpus_per_task: int = 16
    exclusive: bool = True
    extra_directives: list[str] = field(default_factory=list)
    env_setup: str = ""
    # Seconds a job gets, before the time limit, to stop cleanly (Slurm --signal).
    signal_grace_s: int = 120
    # Seconds leftover processes of a job get between SIGTERM and SIGKILL.
    sweep_grace_s: int = 10
    # Seconds a cancelled job gets before the whole process group is killed.
    cancel_grace_s: int = 30


@dataclass
class Framework:
    """A model-serving stack an end-to-end run can profile."""

    python: str = ""
    reference_python: str = ""
    env_setup: str = ""
    calibration: str = ""  # empty: measured once per target and cached
    managed: bool = False  # installed by the UI from the framework catalog


@dataclass
class Tools:
    claude_bin: str = ""
    unitrace_bin: str = ""
    # On a host X-Forge profiles with perf (PERF_BIN, default `perf` on PATH); PERF_ENABLED
    # false skips it. Empty / None: X-Forge's defaults.
    perf_bin: str = ""
    perf_enabled: bool | None = None


@dataclass
class Timing:
    """X-Forge's in-model timing on a host (frontend/inmodel.py); None: its own defaults."""

    kernel_warmup: int | None = None  # X_FORGE_KERNEL_WARMUP (the executor's 200)
    kernel_iters: int | None = None  # X_FORGE_KERNEL_ITERS (200)
    kernel_rounds: int | None = None  # X_FORGE_KERNEL_ROUNDS (10)
    kernel_profile_seconds: int | None = None  # X_FORGE_KERNEL_PROFILE_SECONDS (10)
    model_events: str = ""  # X_FORGE_MODEL_EVENTS (cycles,instructions,cache-misses,branch-misses)

    def env(self) -> dict[str, str]:
        names = {"kernel_warmup": "KERNEL_WARMUP", "kernel_iters": "KERNEL_ITERS",
                 "kernel_rounds": "KERNEL_ROUNDS", "kernel_profile_seconds": "KERNEL_PROFILE_SECONDS",
                 "model_events": "MODEL_EVENTS"}
        return {ENV_PREFIX + n: str(getattr(self, k)) for k, n in names.items()
                if getattr(self, k) not in (None, "")}


@dataclass
class AgentLimits:
    """Empty values leave X-Forge's own defaults in force."""

    timeout_s: int | None = None
    resumes: int | None = None
    max_turns: int | None = None
    agent_max_turns: int | None = None
    # seconds per shape a kernel's built-in benchmark may take (X_FORGE_BENCHMARK_TIMEOUT)
    benchmark_timeout_s: int | None = 300
    # The model of X-Forge's helper agents (tool-runner, code-explorer), LLM_FAST_MODEL; named
    # as LLM_MODEL is. Empty: they run on the main model.
    fast_model: str = ""


@dataclass
class HuggingFace:
    endpoint: str = "https://huggingface.co"
    search_limit: int = 20
    pipeline_tag: str = "text-generation"  # empty: every kind of model


@dataclass
class Discovery:
    """Where to look for environments, repositories and tools."""

    search_roots: list[str] = field(default_factory=list)  # beyond the UI's own directory
    max_depth: int = 6
    timeout_s: float = 45.0


@dataclass
class Defaults:
    """What a run uses when the person launching it says nothing."""

    target: str = "local"
    framework: str = ""
    engine: str = "claude"
    dsl: str = "sycl"
    device: str = "xpu"
    max_trials: int = 10
    # The workload a model is captured and measured at: decode runs at M = batch, prefill at
    # M = batch x input_len, and output_len sets how many decode steps there are. Kernels are
    # optimized for exactly this shape, so it should look like the production traffic.
    batch: int = 8
    input_len: int = 4096
    output_len: int = 256
    # Targets the model page turns into capture rows with "Generate rows": decode batches
    # (M = batch) and prefill sizes (M = batch x input tokens), until a profile replaces them.
    decode_batches: list[int] = field(default_factory=lambda: [1, 8, 32])
    prefill_tokens: list[int] = field(default_factory=lambda: [4096, 8192, 16384])
    min_input_len: int = 64
    top: int = 3
    min_gain: float = 0.005
    name_coverage: float = 0.99
    fuse: bool = False
    fuse_top: int = 2
    prove: bool = False
    prove_repeat: int = 3
    # each port-back agent builds and tests its patch in the framework's own environment
    # (X-Forge --stack-check): the proof a patch to an external repository works there, and
    # what makes it mergeable. On by default since settings revision 2.
    stack_check: bool = True
    review: bool = False
    pin_repos: bool = True
    build_metrics: bool = True  # build the Metrics Library when a job cannot find it
    prompts: str = "wikitext"  # wikitext | synthetic, unless the run has its own file
    compiler_flags: str = ""


def _default_targets() -> dict[str, Target]:
    return {"local": Target(), "slurm": Target(scheduler="slurm")}


@dataclass
class Settings:
    xe_forge_root: str = ""
    # Which defaults this file has been brought up to (_migrate): a default changed in a later
    # revision is applied once to a file written before it, never over a choice made after.
    settings_rev: int = 2
    # Interpreter that has xe_forge importable; empty means <root>/.venv/bin/python, else python.
    python: str = ""
    # Where every UI-launched run is stored; empty means <ui home>/runs.
    runs_dir: str = ""
    # X-Forge's cache (calibrations, converted models); empty leaves its default.
    cache_dir: str = ""
    # Where frameworks the UI installs live; empty means <ui home>/frameworks.
    frameworks_dir: str = ""
    # Extra places to look for runs not launched from here (globs; imported directories too).
    scan_roots: list[str] = field(default_factory=lambda: ["claude_*_runs", "outputs"])
    # Directory the ledger of lessons lives in (X-Forge --lessons); empty disables it.
    lessons_dir: str = "claude_lessons"
    # One directory holding the kernel repositories (end-to-end runs, and auto-discovery).
    kernel_repos_dir: str = ""
    kernel_repos: dict[str, str] = field(default_factory=dict)
    env_setup: str = DEFAULT_ENV_SETUP
    # Each XPU job first checks X-Forge's torch sees a GPU, and stops if it sees none.
    gpu_check: bool = True
    # Sourced with `set -a` by each job script, when it exists. Keep it mode 0600.
    env_file: str = "~/.xe_forge_ui/secrets.env"
    prompt_upload_mb: int = 200  # largest prompt file the page accepts
    frameworks: dict[str, Framework] = field(default_factory=dict)
    tools: Tools = field(default_factory=Tools)
    timing: Timing = field(default_factory=Timing)
    agent: AgentLimits = field(default_factory=AgentLimits)
    huggingface: HuggingFace = field(default_factory=HuggingFace)
    discovery: Discovery = field(default_factory=Discovery)
    targets: dict[str, Target] = field(default_factory=_default_targets)
    defaults: Defaults = field(default_factory=Defaults)

    # ---- derived paths -------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(self.xe_forge_root).expanduser().resolve()

    @property
    def runs_path(self) -> Path:
        return Path(self.runs_dir).expanduser().resolve() if self.runs_dir else home_dir() / "runs"

    @property
    def frameworks_path(self) -> Path:
        return Path(self.frameworks_dir).expanduser().resolve() if self.frameworks_dir else home_dir() / "frameworks"

    @property
    def prompts_path(self) -> Path:
        return home_dir() / "prompts"

    @property
    def tools_path(self) -> Path:
        return home_dir() / "tools"

    @property
    def repos_path(self) -> Path:
        return Path(self.kernel_repos_dir).expanduser().resolve() if self.kernel_repos_dir else home_dir() / "repos"

    @property
    def cache_path(self) -> Path:
        if self.cache_dir:
            return Path(self.cache_dir).expanduser().resolve()
        return Path.home() / ".cache" / FORGE_PKG  # X-Forge's own default (frontend/__init__.py)

    @property
    def user_templates_dir(self) -> Path:
        return home_dir() / "templates"

    @property
    def locks_dir(self) -> Path:
        return home_dir() / "locks"

    def resolve(self, p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else self.root / path

    def python_bin(self) -> str:
        if self.python:
            return self.python
        venv = self.root / ".venv" / "bin" / "python"
        return str(venv) if venv.exists() else str(self.frameworks_path / "xe-forge" / "venv" / "bin" / "python")

    def lessons_path(self) -> Path | None:
        return self.resolve(self.lessons_dir) if self.lessons_dir else None

    def to_dict(self) -> dict:
        return asdict(self)


def _make(cls, data: dict | None):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in (data or {}).items() if k in known})


# What earlier versions of the UI saved as the model workload before it had a considered default.
_OLD_WORKLOAD = {"batch": 1, "input_len": 512, "output_len": 32}


def renamed(v):
    """Every string in ``v`` with the job variables' pre-X-Forge names (``$XE_FORGE_ROOT``, ...)
    renamed, since X-Forge exits when one is still set."""
    if isinstance(v, str):
        return v.replace(OLD_ENV_PREFIX, ENV_PREFIX)
    if isinstance(v, dict):
        return {k: renamed(x) for k, x in v.items()}
    if isinstance(v, list):
        return [renamed(x) for x in v]
    return v


def _migrate(data: dict) -> dict:
    """Configs written by earlier versions of the UI, brought up to date."""
    data = renamed(data)
    if int(data.get("settings_rev") or 1) < 2:
        # Stack check became the default: a file from before stored the old default, not a choice.
        data = {**data, "settings_rev": 2,
                "defaults": {**(data.get("defaults") or {}), "stack_check": True}}
    d = data.get("defaults")
    if isinstance(d, dict) and all(d.get(k) == v for k, v in _OLD_WORKLOAD.items()):
        data = {**data, "defaults": {k: v for k, v in d.items() if k not in _OLD_WORKLOAD}}
    if "targets" in data or not ({"slurm", "local_devices", "default_launcher"} & set(data)):
        return data
    data = dict(data)
    slurm = data.pop("slurm", None) or {}
    data["targets"] = {
        "local": {"devices": data.pop("local_devices", [0])},
        "slurm": {**slurm, "scheduler": "slurm"},
    }
    launcher = data.pop("default_launcher", None)
    if launcher:
        data["defaults"] = {**(data.get("defaults") or {}), "target": launcher}
    return data


def _from_dict(data: dict) -> Settings:
    data = _migrate(data)
    known = {f.name for f in fields(Settings)}
    kw = {k: v for k, v in data.items() if k in known}
    for name, cls in (("tools", Tools), ("timing", Timing), ("agent", AgentLimits), ("huggingface", HuggingFace),
                      ("discovery", Discovery), ("defaults", Defaults)):
        if isinstance(kw.get(name), dict):
            kw[name] = _make(cls, kw[name])
    if isinstance(kw.get("targets"), dict):
        kw["targets"] = {k: _make(Target, v) for k, v in kw["targets"].items()}
    if isinstance(kw.get("frameworks"), dict):
        kw["frameworks"] = {k: _make(Framework, v) for k, v in kw["frameworks"].items()}
    return Settings(**kw)


def discover_kernel_repos(repos_dir: Path) -> dict[str, str]:
    """Every git repository directly under ``repos_dir``."""
    if not repos_dir.is_dir():
        return {}
    return {p.name: str(p) for p in sorted(repos_dir.iterdir()) if (p / ".git").exists()}


def config_path() -> Path:
    return home_dir() / "config.yaml"


def load(xe_forge_root: str | None = None) -> Settings:
    path = config_path()
    settings = _from_dict(yaml.safe_load(path.read_text()) or {}) if path.exists() else Settings()
    if xe_forge_root:  # absolute: a saved "../X-Forge" must not depend on where the UI starts
        settings.xe_forge_root = str(Path(xe_forge_root).expanduser().resolve())
    if not settings.xe_forge_root:
        settings.xe_forge_root = _env("ROOT", os.getcwd())
    if not settings.kernel_repos and settings.kernel_repos_dir:
        settings.kernel_repos = discover_kernel_repos(Path(settings.kernel_repos_dir).expanduser())
    return settings


def save(settings: Settings) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False))


_MERGED = ("tools", "timing", "agent", "huggingface", "discovery", "defaults")


def update(settings: Settings, data: dict) -> Settings:
    merged = settings.to_dict()
    for k, v in data.items():
        if k in _MERGED and isinstance(v, dict):
            merged[k].update(v)
        elif k in merged:
            merged[k] = v
    return _from_dict(merged)
