from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import pytest

from xe_forge_ui import config

FIXTURES = Path(__file__).parent / "fixtures"

# A stand-in for ``python -m x_forge.cli``: records its argv, writes the files a claude-engine
# run writes, and sleeps for $FAKE_SLEEP seconds so status and cancel can be observed.
FAKE_PYTHON = r"""#!/bin/bash
ws=""; name=""
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[$i]}" in
    --workspace) ws="${args[$((i+1))]}" ;;
    --name) name="${args[$((i+1))]}" ;;
  esac
done
rd="$(dirname "$ws")"
printf '%s\n' "$@" > "$rd/argv.txt"
env > "$rd/env.txt"
mkdir -p "$ws/trials/$name"
echo '{"type":"system","subtype":"init","model":"fake","cwd":"x","tools":[]}' > "$ws/claude-session.log"
cat > "$ws/trials/$name/state.json" <<EOF
{"kernel_name": "$name", "pytorch_file": "k.py", "baseline_type": "pytorch", "best_trial": "t0",
 "next_id": 1, "baseline_us": 10.0,
 "trials": {"t0": {"parent": null, "file": "t0.py", "strategy": "s", "correctness": "pass",
                   "speedup": 2.0, "baseline_us": 10.0, "triton_us": 5.0, "status": "completed"}}}
EOF
sleep "${FAKE_SLEEP:-0}"
echo '{"type":"result","subtype":"success","is_error":false,"duration_ms":5,"num_turns":1,"result":"ok"}' >> "$ws/claude-session.log"
exit "${FAKE_EXIT:-0}"
"""


@pytest.fixture
def ui_home(tmp_path, monkeypatch):
    home = tmp_path / "ui-home"
    monkeypatch.setenv("X_FORGE_UI_HOME", str(home))
    monkeypatch.delenv("XE_FORGE_UI_HOME", raising=False)
    return home


@pytest.fixture
def fake_root(tmp_path):
    """An Xe-Forge root with one finished run (the deepseek fixture) and a stub CLI."""
    root = tmp_path / "Xe-Forge"
    (root / "src" / "x_forge").mkdir(parents=True)
    (root / "src" / "x_forge" / "cli.py").write_text("")
    shutil.copytree(FIXTURES / "deepseek_run", root / "claude_deepseek_decode_runs" / "123456")
    (root / "test_kernels").mkdir()
    shutil.copy(FIXTURES / "rms_norm.yaml", root / "test_kernels" / "rms_norm.yaml")
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(FAKE_PYTHON)
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    return root


@pytest.fixture
def settings(ui_home, fake_root):
    s = config.load(str(fake_root))
    s.env_setup = ""  # nothing from the host's toolchain in tests
    s.gpu_check = False  # the fake interpreters are not torch
    s.defaults.build_metrics = False  # tests never fetch or build anything real
    s.defaults.prompts = "synthetic"
    s.lessons_dir = "claude_lessons"
    return s


def real_xe_forge_root() -> Path | None:
    """The X-Forge checkout the contract tests read, if there is one."""
    env = os.environ.get("X_FORGE_ROOT")
    cands = [Path(env)] if env else []
    cands += [Path(__file__).resolve().parents[2] / d for d in ("X-Forge", "Xe-Forge")]
    for c in cands:
        if (c / "src" / "x_forge" / "cli.py").is_file():
            return c
    return None
