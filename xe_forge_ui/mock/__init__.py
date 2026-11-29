"""A mocked X-Forge checkout: every stage of a run plays out in the page, with no GPU, no CPU
node, no agent and no network. See ``forge.py`` for what a run writes, and ``__main__.py`` to
serve the UI against it (``python -m xe_forge_ui.mock``).

The checkout's ``src/`` is the real one when there is a real checkout, so the page offers what
that X-Forge takes (it reads the flags from ``src/x_forge/frontend/cli.py``), and every command
line a job runs is parsed by X-Forge's own parser before the mock plays it.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .. import config, detect

HERE = Path(__file__).resolve().parent
FORGE = HERE / "forge.py"
# Shared with the real checkout, so the Kernels and Templates pages have something to list.
_SHARED = ("test_kernels", "examples", "scripts", "knowledge_base", "docs")
# Frameworks the mock offers; each is a key of the frameworks catalog where there is one.
FRAMEWORKS = ("vllm", "vllm-omni", "native", "sglang")


def real_root() -> Path | None:
    """A real X-Forge checkout beside this one, or ``$X_FORGE_ROOT``."""
    cands = [Path(p) for p in (os.environ.get("X_FORGE_ROOT"),) if p]
    up = Path(__file__).resolve().parents[3]
    cands += [up / "X-Forge", up / "Xe-Forge"]
    return next((c for c in cands if (config.forge_src(c) / "cli.py").is_file()), None)


def forge_python(real: Path | None) -> str | None:
    """An interpreter that imports X-Forge's dependencies: the UI-installed one, else the
    checkout's venv. None: the mock skips the check with X-Forge's own parser."""
    cands = [config.home_dir() / "frameworks" / "xe-forge" / "venv" / "bin" / "python",
             Path.home() / ".xe_forge_ui" / "frameworks" / "xe-forge" / "venv" / "bin" / "python"]
    if real:
        cands.insert(0, real / ".venv" / "bin" / "python")
    return next((str(c) for c in cands if c.is_file()), None)


_STUB_FLAGS = ("--workload", "--batch", "--input-len", "--output-len", "--steps", "--height", "--width",
               "--frames", "--input-image", "--prompt", "--negative-prompt", "--calls", "--state",
               "--rows", "--precision", "--quantization", "--kv-cache", "--framework-note",
               "--framework-source", "--prove", "--fuse", "--device")


def _git_repo(path: Path, message: str) -> None:
    if (path / ".git").is_dir():
        return
    path.mkdir(parents=True, exist_ok=True)
    (path / "README.md").write_text(f"# {path.name}\n\nA mock kernel repository.\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "mock", "GIT_AUTHOR_EMAIL": "mock@localhost",
           "GIT_COMMITTER_NAME": "mock", "GIT_COMMITTER_EMAIL": "mock@localhost"}
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"], ["git", "commit", "-qm", message]):
        subprocess.run(cmd, cwd=path, env=env, check=True, capture_output=True)


def make_root(root: Path, real: Path | None = None, validate_with: str | None = None) -> Path:
    """Build (or refresh) the mock checkout at ``root``; returns it."""
    root.mkdir(parents=True, exist_ok=True)
    src = root / "src"
    if real:
        if src.is_symlink() or not src.exists():
            src.unlink(missing_ok=True)
            src.symlink_to(real / "src")
        for name in _SHARED:
            if (real / name).exists() and not (root / name).exists():
                (root / name).symlink_to(real / name)
    else:
        fe = config.forge_src(root) / "frontend"
        fe.mkdir(parents=True, exist_ok=True)
        (config.forge_src(root) / "cli.py").write_text("# mock\n")
        # forge_takes() looks for '"--flag"' in this file
        (fe / "cli.py").write_text("FLAGS = [\n" + "".join(f'    "{f}",\n' for f in _STUB_FLAGS) + "]\n"
                                   'VISION_PROMPT = "A red fox standing in fresh snow"\n'
                                   'ACTION_PROMPT = "Pick up the red cube and put it in the bowl"\n')
    exports = ""
    if real and validate_with:
        exports = (f"export MOCK_FORGE_PYTHON={shlex.quote(validate_with)} "
                   f"MOCK_FORGE_SRC={shlex.quote(str(real / 'src'))}\n")
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py3 = shlex.quote(sys.executable)
    py.write_text(
        "#!/bin/bash\n"
        "# The mocked X-Forge's interpreter: `-m x_forge.cli ...` plays a run, the rest is python3.\n"
        f"{exports}"
        f'if [ "$1" = -m ] && [ "$2" = {config.FORGE_PKG}.cli ]; then shift 2; '
        f'exec {py3} {shlex.quote(str(FORGE))} "$@"; fi\n'
        f'exec {py3} "$@"\n')
    py.chmod(0o755)
    skill = py.parent / "x-forge-skill"  # what an installed X-Forge has beside its interpreter
    skill.write_text("#!/bin/bash\necho mock\n")
    skill.chmod(0o755)
    for tool in ("claude", "unitrace"):  # preflight looks for them; the mock never runs them
        t = root / "bin" / tool
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text("#!/bin/bash\necho mock\n")
        t.chmod(0o755)
    return root


def install_metrics(home: Path, quiet: bool = False) -> Path | None:
    """The Metrics Library (unitrace's hardware counters), installed for real into the mock's
    tools directory: linked from the UI's own build when there is one, else built from the
    frameworks catalog's pinned recipe -- the same install a job runs as its first step. Returns
    the library, or None when it could not be had (no build tools, no network)."""
    from ..launch import command

    dest = home / "tools" / "metrics-library"
    lib = next((p for p in (dest / "lib64" / detect.METRICS_LIB, dest / "lib" / detect.METRICS_LIB) if p.exists()), None)
    if lib:
        return lib
    own = Path.home() / ".xe_forge_ui" / "tools" / "metrics-library"
    if (own / ".xf-ready").is_file() and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(own)
        return install_metrics(home, quiet)
    entry = detect.catalog().get(detect.METRICS_KEY) or {}
    if not entry.get("install") or any(shutil.which(t) is None for t in entry.get("needs") or []):
        return None
    log = home / "metrics-install.log"
    lines = command._one_install(detect.METRICS_KEY, dest, entry, shlex.quote(str(log)),
                                 shlex.quote(str(home / "metrics-install.done")), required=False)
    if not quiet:
        print(f"Installing the Metrics Library into {dest} (log: {log})", flush=True)
    subprocess.run(["bash", "-c", "\n".join(["set -u", *lines])], capture_output=True, text=True, timeout=1800)
    return next((p for p in (dest / "lib64" / detect.METRICS_LIB, dest / "lib" / detect.METRICS_LIB) if p.exists()), None)


def settings_for(root: Path, home: Path, step_seconds: float = 2.0) -> config.Settings:
    """Settings that point every part of the UI at the mock, under ``home``."""
    s = config.Settings()
    s.xe_forge_root = str(root)
    s.runs_dir = str(home / "runs")
    s.cache_dir = str(home / "cache")
    s.kernel_repos_dir = str(home / "repos")
    s.env_setup = f"export MOCK_STEP_SECONDS={step_seconds}\n"
    s.env_file = ""
    s.gpu_check = False
    s.defaults.build_metrics = True  # as on a real machine: a job builds it if it is missing
    s.defaults.prompts = "synthetic"
    s.defaults.pin_repos = False
    s.defaults.prove = True
    s.defaults.batch, s.defaults.input_len, s.defaults.output_len = 1, 512, 32
    s.tools.claude_bin = str(root / "bin" / "claude")
    s.tools.unitrace_bin = str(root / "bin" / "unitrace")
    py = str(root / ".venv" / "bin" / "python")
    s.frameworks = {k: config.Framework(python=py) for k in FRAMEWORKS}
    s.defaults.framework = "vllm"
    s.targets = {"xpu": config.Target(device="xpu", devices=[0, 1], card="arc-pro-b70"),  # the mock's card
                 "cpu": config.Target(device="cpu", pin="taskset -c 0-3",
                                      env_setup="export OMP_NUM_THREADS=4")}
    s.defaults.target = "xpu"
    # every repository a mocked framework's catalog entry clones, as a local repository
    cat = detect.catalog()
    for fw in FRAMEWORKS:
        for name in (cat.get(fw) or {}).get("repos") or {}:
            _git_repo(home / "repos" / name, f"mock {name}")
    return s
