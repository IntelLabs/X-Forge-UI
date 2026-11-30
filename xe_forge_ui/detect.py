"""What this UI can use: its own directory, or what the machine provides to everyone.

Nothing outside the UI's directory is searched unless ``discovery.search_roots`` names it. An
environment is recognised from its ``pyvenv.cfg`` and package metadata; nothing found is run.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import yaml

from . import config
from .config import Framework, Settings

_CATALOG = Path(__file__).parent / "framework_catalog.yaml"
_SKIP = {"node_modules", "__pycache__", "site-packages", ".git"}
_PROBE_TTL_S = 30.0
METRICS_LIB = "libigdml.so.1"  # the Metrics Library unitrace needs for hardware counters
_FORGE = "_xe-forge"
FORGE_KEY = _FORGE  # the catalog entry that installs X-Forge itself
METRICS_KEY = "_metrics-library"


def catalog() -> dict[str, dict]:
    """The shipped frameworks, with the person's own file merged over them."""
    data = yaml.safe_load(_CATALOG.read_text()) or {}
    own = config.home_dir() / "frameworks.yaml"
    if own.is_file():
        for key, entry in config.renamed(yaml.safe_load(own.read_text()) or {}).items():
            data[key] = {**data.get(key, {}), **(entry or {})}
    return data


def managed_python(settings: Settings, key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", key.lstrip("_"))
    return str(settings.frameworks_path / safe / "venv" / "bin" / "python")


def forge_venv(settings: Settings, key: str) -> Path:
    """Where X-Forge's setup agent builds ``key``'s environment for every run of the UI."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", key.lstrip("_"))
    return settings.frameworks_path / safe / "xe-forge-venv"


def forge_built(settings: Settings, key: str) -> dict | None:
    """What X-Forge recorded about the environment it built for ``key``, if it did."""
    import json

    for name in ("x-forge-setup.json", "xe-forge-setup.json"):  # X-Forge's record, before the rename too
        try:
            return json.loads((forge_venv(settings, key) / name).read_text())
        except (OSError, ValueError):
            continue
    return None


def forge_sets_up(settings: Settings) -> bool:
    """This checkout's run builds a framework itself (--framework-source)."""
    from . import precision

    return "--framework-source" in precision.forge_flags(settings.root)


def workloads(entry: dict) -> list[str]:
    return list(entry.get("workloads") or ["text"])


DEVICES = ("xpu", "cpu", "cuda")


def devices(entry: dict) -> list[str]:
    """What the environment the UI installs for a framework runs on; all when not said."""
    return list(entry.get("devices") or DEVICES)


def _venv_ready(python: str) -> bool:
    return (Path(python).expanduser().parent.parent / ".xf-ready").is_file()


def torch_version(python: str | None) -> str | None:
    """The torch an interpreter's environment holds (its torch-<v>.dist-info), without running it."""
    if not python:
        return None
    venv = Path(python).expanduser().parent.parent
    for d in venv.glob("lib/python*/site-packages/torch-*.dist-info"):
        return d.name[len("torch-"):-len(".dist-info")]
    return None


def framework_torch(settings: Settings, key: str | None) -> str | None:
    """The torch a framework runs: its interpreter's, or what X-Forge's setup agent recorded
    for one it built; None before it exists (an agent-built framework's first run)."""
    fw = settings.frameworks.get(key or "")
    if fw and fw.python and Path(fw.python).expanduser().exists():
        return torch_version(fw.python)
    built = forge_built(settings, key or "")
    if built and built.get("torch"):
        return str(built["torch"])
    return torch_version(str(Path(str(built["python"])))) if built and built.get("python") else None


def forge_key_for_torch(torch: str) -> str:
    return f"{_FORGE}-torch-{torch}"


def forge_entry_for_torch(entry: dict, torch: str) -> dict:
    """X-Forge's install, with the framework's torch: from the PyTorch index of its build
    (+xpu, +cpu), the matching Triton resolved from the same index; X-Forge itself as before."""
    build = torch.split("+", 1)[1] if "+" in torch else ""
    index = {"xpu": "https://download.pytorch.org/whl/xpu", "cpu": "https://download.pytorch.org/whl/cpu"}.get(build)
    # uv binds a package to an index only when it is asked for by name: torch's Triton is
    # named too, so it comes from the same index (PyPI's triton-xpu is an old beta).
    pinned = {"requires": [f"torch=={torch}", *(["triton-xpu"] if build == "xpu" else [])]}
    if index:
        pinned["indexes"] = {f"pytorch-{build}": {"url": index, "packages": ["torch", "triton-xpu", "pytorch-triton-xpu"]}}
    return {**entry, "pinned": pinned}


def forge_needs_install(settings: Settings) -> bool:
    return settings.python_bin() == managed_python(settings, _FORGE) \
        and not _venv_ready(settings.python_bin())


def _environments(roots: list[Path], max_depth: int, timeout_s: float) -> list[Path]:
    found: list[Path] = []
    deadline = time.monotonic() + timeout_s
    stack = [(r, 0) for r in roots]
    while stack and time.monotonic() < deadline:
        d, depth = stack.pop()
        if (d / "pyvenv.cfg").is_file():
            found.append(d)
        elif depth < max_depth:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            stack += [(Path(e.path), depth + 1) for e in entries
                      if e.name not in _SKIP and e.is_dir(follow_symlinks=False)]
    return found


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def packages(venv: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for site in venv.glob("lib/python*/site-packages"):
        for n in os.listdir(site):
            if n.endswith(".dist-info") and "-" in n:
                name, version = n[: -len(".dist-info")].split("-", 1)
                out[_norm(name)] = version
    return out


def _version_key(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:4])


def detect(settings: Settings) -> dict[str, dict]:
    """{framework: environment found} in the UI's directory and any configured search root."""
    d = settings.discovery
    roots = [settings.frameworks_path, *(Path(r).expanduser() for r in d.search_roots)]
    pkgs = {v: packages(v) for v in _environments([r for r in roots if r.is_dir()], d.max_depth, d.timeout_s)}
    found = {}
    for key, entry in catalog().items():
        need = [_norm(p) for p in entry.get("detect") or []]
        hits = [v for v, p in pkgs.items() if need and all(n in p for n in need)]
        if hits:
            top = max(hits, key=lambda v: _version_key(pkgs[v][need[0]]))
            found[key] = {"python": str(top / "bin" / "python"), "version": pkgs[top][need[0]]}
    return found


def autoconfigure(settings: Settings) -> tuple[bool, dict]:
    """Fill what is empty from the UI's own directory and the machine. Returns (changed, found)."""
    before = settings.to_dict()
    cat = catalog()
    found = detect(settings)
    for key, info in found.items():
        if key not in settings.frameworks:
            settings.frameworks[key] = Framework(python=info["python"],
                                                 env_setup=cat[key].get("env_setup") or "")
    for name, path in config.discover_kernel_repos(settings.repos_path).items():
        settings.kernel_repos.setdefault(name, path)
    settings.tools.claude_bin = settings.tools.claude_bin or shutil.which("claude") or ""
    if not settings.defaults.framework:
        settings.defaults.framework = next((k for k in cat if not k.startswith("_")), "")
    own = Path(settings.env_file).expanduser() if settings.env_file else None
    dotenv = settings.root / ".env"
    if (own is None or not own.is_file()) and dotenv.is_file():
        settings.env_file = str(dotenv)  # the path only; the file is never read here
    return settings.to_dict() != before, found


def ensure_framework(settings: Settings, key: str | None) -> None:
    """A chosen framework that is not set up is to be installed by the run."""
    have = settings.frameworks.get(key or "")
    if not key or (have is not None and have.python):
        return
    entry = catalog().get(key)
    if entry and entry.get("install"):
        settings.frameworks[key] = Framework(python=managed_python(settings, key), managed=True,
                                             env_setup=entry.get("env_setup") or "")


def status(settings: Settings) -> list[dict]:
    """Every framework the model page offers, and whether it is ready."""
    cat = catalog()
    out = []
    for key in [*cat, *[k for k in settings.frameworks if k not in cat]]:
        if key.startswith("_"):
            continue
        entry = cat.get(key, {})
        fw = settings.frameworks.get(key)
        python = fw.python if fw else ""
        ready = bool(python and Path(python).expanduser().exists()
                     and (not fw.managed or _venv_ready(python)))
        built = forge_built(settings, key) if entry.get("source") and not ready else None
        if built and Path(str(built.get("python", ""))).is_file():
            ready, python = True, str(built["python"])
        needs = [] if ready or not entry.get("install") else absent_tools(settings, key)
        if ready:
            state = "installed"
        elif entry.get("source"):
            state = "setup" if forge_sets_up(settings) else "missing"
        else:
            state = "blocked" if needs else "install" if entry.get("install") else "missing"
        out.append({
            "key": key,
            "label": entry.get("label", key),
            "state": state,
            "needs": needs,
            "built_from_source": bool(entry.get("needs")),
            "python": python if ready else None,
            "repos": list(entry.get("repos") or {}),
            # a framework the catalog does not know may serve any kind: X-Forge takes any name
            "workloads": workloads(entry) if key in cat else ["text", "vision", "action"],
            "devices": devices(entry),
            "source": entry.get("source"),
            "build": {k: built.get(k) for k in ("version", "commit", "torch", "ref")} if built else None,
        })
    return out


def metrics_build_tools() -> list[str]:
    return list(catalog().get(METRICS_KEY, {}).get("needs") or [])


def metrics_search_lines(settings: Settings) -> list[str]:
    """Shell that sets ``XF_METRICS`` to the Metrics Library's path, or empty if there is none."""
    own = shlex.quote(str(settings.tools_path / "metrics-library"))
    return [
        'XF_METRICS=""',
        'xf_ut=$(command -v "${UNITRACE_BIN:-unitrace}" 2>/dev/null || true)',
        f'for xf_d in {own}/lib {own}/lib64 "${{xf_ut%/*}}/lib" $(echo "${{LD_LIBRARY_PATH:-}}" | tr : " ") '
        "/usr/lib64 /usr/lib /usr/lib/x86_64-linux-gnu /lib64; do",
        f'    if [ -e "$xf_d/{METRICS_LIB}" ]; then XF_METRICS="$xf_d/{METRICS_LIB}"; break; fi',
        "done",
    ]


_cache: tuple[float, str, dict] = (0.0, "", {})


def probe(settings: Settings, target_env: str = "") -> dict:
    """unitrace and the Metrics Library as a job's environment on this machine would see them."""
    global _cache
    env = "\n".join([settings.env_setup, target_env])
    tools = {t for e in catalog().values() for t in e.get("needs") or []}
    key = env + settings.tools.unitrace_bin + settings.tools.perf_bin + str(settings.tools_path) + " ".join(sorted(tools))
    if time.monotonic() - _cache[0] < _PROBE_TTL_S and _cache[1] == key:
        return _cache[2]
    script = "\n".join([
        "set +u",
        # what a job has set before these lines run; toolchain setup may depend on them
        f"export X_FORGE_ROOT={shlex.quote(str(settings.root))}",
        f"export X_FORGE_DSL={shlex.quote(settings.defaults.dsl)}",
        env,
        f"export UNITRACE_BIN={shlex.quote(settings.tools.unitrace_bin)}" if settings.tools.unitrace_bin else "",
        *metrics_search_lines(settings),
        'echo "XFPROBE unitrace=$xf_ut"',
        'echo "XFPROBE metrics=$XF_METRICS"',
        # a host run's profiler, and what it may see; the placement the run is timed under
        f"export PERF_BIN={shlex.quote(settings.tools.perf_bin)}" if settings.tools.perf_bin else "",
        'echo "XFPROBE perf=$(command -v "${PERF_BIN:-perf}" 2>/dev/null)"',
        'echo "XFPROBE paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"',
        'echo "XFPROBE kptr=$(cat /proc/sys/kernel/kptr_restrict 2>/dev/null)"',
        'echo "XFPROBE cpus=$(taskset -pc $$ 2>/dev/null | sed "s/.*: //") of $(nproc --all 2>/dev/null)'
        '${OMP_NUM_THREADS:+, OMP_NUM_THREADS=$OMP_NUM_THREADS}"',
        f'for xf_t in {" ".join(shlex.quote(t) for t in sorted(tools))}; do '
        'command -v "$xf_t" >/dev/null 2>&1 || xf_no="${xf_no:-} $xf_t"; done',
        'echo "XFPROBE absent=${xf_no:-}"',
    ])
    out = {"unitrace": "", "metrics": "", "absent": "", "perf": "", "paranoid": "", "kptr": "", "cpus": ""}
    try:
        res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=20)
        for line in res.stdout.splitlines():
            m = re.match(r"XFPROBE (unitrace|metrics|absent|perf|paranoid|kptr|cpus)=(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2)
    except (OSError, subprocess.SubprocessError):
        pass
    out["missing"] = " ".join(t for t in metrics_build_tools() if t in out["absent"].split())
    _cache = (time.monotonic(), key, out)
    return out


def absent_tools(settings: Settings, key: str) -> list[str]:
    """The tools installing a framework needs and a job here would not have."""
    absent = probe(settings)["absent"].split()
    return [t for t in catalog().get(key, {}).get("needs") or [] if t in absent]


_cli_flags: dict[str, tuple[float, set[str]]] = {}


def cli_flags(binary: str) -> set[str]:
    """The long options a CLI's --help lists (cached a while); empty when it cannot be run."""
    hit = _cli_flags.get(binary)
    if hit and time.monotonic() - hit[0] < 600:
        return hit[1]
    try:
        res = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20)
        found = set(re.findall(r"(--[a-z][a-z0-9-]+)", res.stdout + res.stderr))
    except (OSError, subprocess.SubprocessError):
        found = set()
    _cli_flags[binary] = (time.monotonic(), found)
    return found


def forge_claude_flags(settings: Settings) -> set[str]:
    """The claude options this X-Forge checkout passes its agents (read from agent_cli.py)."""
    try:
        text = (config.forge_src(settings.root) / "agent_cli.py").read_text()
    except OSError:
        return set()
    known = ("--tools", "--agents", "--strict-mcp-config", "--disable-slash-commands", "--max-turns",
             "--output-format", "--resume", "--dangerously-skip-permissions")
    return {f for f in known if f'"{f}"' in text}
