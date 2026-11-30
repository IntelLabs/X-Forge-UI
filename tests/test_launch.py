import json
import re
import shutil
import subprocess
import time

import pytest

from xe_forge_ui import launch, runs
from xe_forge_ui import store
from xe_forge_ui.launch import JobSpec, command, local, slurm, transport

from .conftest import real_xe_forge_root


def _wait(pred, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def _flags(argv):
    return [a for a in argv if a.startswith("--")]


def test_argv_name_mode(settings, tmp_path):
    repo = tmp_path / "vllm-xpu-kernels"
    repo.mkdir()
    settings.kernel_repos = {"vllm-xpu-kernels": str(repo)}
    job = command.resolve(JobSpec(kernel_name="rms_norm", kernel_repos=["vllm-xpu-kernels"],
                                  max_trials=2, variant="ci"), settings)
    assert command.check(job) == []
    run = tmp_path / "run"
    argv = command.argv(job, run, settings, {"lessons": None})
    assert argv[:3] == [settings.python_bin(), "-m", "x_forge.cli"]
    assert argv[argv.index("--name") + 1] == "rms_norm"
    assert argv[argv.index("--kernel-repo") + 1] == str(repo)
    assert argv[argv.index("--workspace") + 1] == str(run / "workspace")
    assert "--auto-launch" in argv and "--input" not in argv


def test_argv_dspy_writes_into_the_run(settings, tmp_path):
    job = command.resolve(JobSpec(kernel_name="k", mode="code", engine="dspy", dsl="triton",
                                  kernel_code="x = 1\n"), settings)
    paths = {"kernel": str(tmp_path / "inputs" / "k.py"), "lessons": None}
    argv = command.argv(job, tmp_path, settings, paths)
    assert argv[argv.index("--trials-dir") + 1] == str(tmp_path / "workspace" / "trials")
    assert argv[argv.index("--output") + 1].endswith("workspace/output/k_optimized.py")
    assert "--workspace" not in argv


def test_check_catches_mistakes():
    assert command.check(JobSpec(kernel_name="a b", engine="claude"))
    assert command.check(JobSpec(kernel_name="k", mode="name", engine="claude"))  # no repo
    assert command.check(JobSpec(kernel_name="k", mode="name", engine="dspy",
                                 kernel_repos=["/"]))
    assert command.check(JobSpec(kernel_name="k", mode="code", engine="claude"))  # no code


@pytest.mark.skipif(real_xe_forge_root() is None, reason="no Xe-Forge checkout")
def test_every_flag_exists_in_xe_forge_cli(settings, tmp_path):
    """Golden check against the real CLI: a renamed Xe-Forge flag fails here, not at run time."""
    root = real_xe_forge_root()
    src = (root / "src" / "x_forge" / "cli.py").read_text()
    declared = set(re.findall(r'"(--[a-z][a-z0-9-]*)"', src))
    job = command.resolve(
        JobSpec(kernel_name="k", mode="code", kernel_code="x", reference_code="y",
                spec_yaml="inputs: {}\n", variant="ci", max_turns=5, unitrace=False,
                rtol=1e-2, atol=1e-2, target_dtype="bfloat16", kernel_repos=["/"]), settings)
    paths = {"kernel": "k.py", "reference": "r.py", "spec": "s.yaml", "lessons": "L"}
    for engine in ("claude", "dspy"):
        job.engine = engine
        missing = set(_flags(command.argv(job, tmp_path, settings, paths))) - declared
        assert not missing, f"flags the UI passes that Xe-Forge's cli.py does not declare: {missing}"


def test_lessons_link_shared_and_add_hints(settings, tmp_path):
    shared = settings.lessons_path()
    shared.mkdir(parents=True)
    (shared / "other.md").write_text("old lesson\n")
    job = JobSpec(kernel_name="rms_norm", mode="code", kernel_code="x", hints="use SLM")
    paths = command.materialize(job, tmp_path, settings)
    d = tmp_path / "lessons"
    assert paths["lessons"] == str(d)
    assert (d / "other.md").is_symlink() and (d / "rms_norm.md").is_symlink()
    assert (shared / "rms_norm.md").exists()  # Xe-Forge's append lands in the shared ledger
    assert "use SLM" in (d / "zz-ui-hints.md").read_text()
    assert not (shared / "zz-ui-hints.md").exists()


def test_slurm_header_and_submit(settings, tmp_path, monkeypatch):
    settings.targets["slurm"].partition = "gpu-big"
    hdr = slurm.header("xf-k", tmp_path, settings.targets["slurm"],
                       {"time": "01:00:00", "partition": ""})
    assert "#SBATCH --partition=gpu-big" in hdr and "#SBATCH --time=01:00:00" in hdr
    assert f"#SBATCH --output={tmp_path / 'stdout.log'}" in hdr
    assert "#SBATCH --signal=B:TERM@120" in hdr

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "sbatch":
            return subprocess.CompletedProcess(cmd, 0, "4242;cluster\n", "")
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, "4242 PENDING\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(slurm.subprocess, "run", fake_run)
    monkeypatch.setattr(slurm, "available", lambda *a: True)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(slurm, "_active_cache", (0.0, {}))
    job = JobSpec(kernel_name="k", mode="code", kernel_code="x = 1\n", launcher="slurm",
                  use_lessons=False)
    run_dir = launch.create_run(job, settings)
    rec = json.loads((run_dir / "job.json").read_text())
    assert rec["handle"] == {"job_id": "4242"}
    assert calls[0][:2] == ["sbatch", "--parsable"]
    script = store.attempt_path(run_dir, 1) / "launch.sh"
    assert script.read_text().startswith("#!/bin/bash\n#SBATCH --job-name=xf-k")
    assert runs.summarize(run_dir, settings)["status"] == "queued"
    launch.cancel(run_dir)
    assert ["scancel", "4242"] in calls


@pytest.mark.parametrize("sinfo_out, job_part, settings_part, ok", [
    ("gpu-small\ngpu-big\n", None, "", False),     # no default partition, none chosen: sbatch would reject
    ("gpu-small\ngpu-big\n", "gpu-big", "", True),     # chosen in the wizard
    ("gpu-small\ngpu-big\n", None, "gpu-big", True),   # default from Settings
    ("gpu-small*\ngpu-big\n", None, "", True),     # the cluster has a default
])
def test_slurm_partition_is_checked_before_submit(settings, monkeypatch, sinfo_out, job_part,
                                                  settings_part, ok):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(slurm.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, sinfo_out, ""))
    settings.targets["slurm"].partition = settings_part
    job = JobSpec(kernel_name="k", mode="code", kernel_code="x = 1\n", launcher="slurm",
                  use_lessons=False, slurm={"partition": job_part} if job_part else {})
    errors = launch.preview(job, settings)["errors"]
    assert (not any("partition" in e for e in errors)) == ok


def test_local_launch_runs_to_completion(settings):
    job = JobSpec(kernel_name="rms_norm", mode="code", kernel_code="x = 1\n",
                  dsl="triton", hints="be quick")
    run_dir = launch.create_run(job, settings)
    attempt = store.attempt_path(run_dir, 1)
    assert _wait(lambda: (attempt / "exit_code").exists())
    assert (attempt / "exit_code").read_text().strip() == "0"
    argv = (run_dir / "argv.txt").read_text().split("\n")
    assert argv[argv.index("--input") + 1] == str(run_dir / "inputs" / "rms_norm.py")
    assert "ZE_AFFINITY_MASK=0" in (run_dir / "env.txt").read_text()
    _wait(lambda: not transport.LOCAL.alive(json.loads((run_dir / "job.json").read_text())
                                            ["handle"]["pid"], str(attempt / "launch.sh")))
    s = runs.summarize(run_dir, settings)
    assert s["status"] == "finished" and s["ui_launched"]
    assert s["best"]["speedup"] == 2.0 and s["launcher"] == "local"
    assert run_dir in runs.discover(settings)


def test_local_failure_is_reported(settings, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "3")
    run_dir = launch.create_run(JobSpec(kernel_name="k", mode="code", kernel_code="x"),
                                settings)
    assert _wait(lambda: (store.attempt_path(run_dir, 1) / "exit_code").exists())
    assert _wait(lambda: runs.summarize(run_dir, settings)["status"] == "failed")


def test_local_cancel_and_card_lock(settings, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "60")
    first = launch.create_run(JobSpec(kernel_name="a", mode="code", kernel_code="x"), settings)
    assert _wait(lambda: runs.summarize(first, settings)["status"] == "running")
    second = launch.create_run(JobSpec(kernel_name="b", mode="code", kernel_code="x"), settings)
    time.sleep(1.0)
    assert runs.summarize(second, settings)["status"] == "queued"  # waiting for card 0
    launch.cancel(first)
    assert _wait(lambda: runs.summarize(first, settings)["status"] == "cancelled")
    assert _wait(lambda: runs.summarize(second, settings)["status"] == "running")
    launch.cancel(second)
    assert _wait(lambda: runs.summarize(second, settings)["status"] == "cancelled")


def test_job_hands_x_forge_no_old_variable_names(settings, monkeypatch):
    """X-Forge exits when any XE_FORGE_* variable is set: neither the UI's own environment nor
    an env_setup written before the rename may pass one to it."""
    monkeypatch.setenv("XE_FORGE_UI_HOME", "/somewhere/old")
    settings.env_setup = "export XE_FORGE_FROM_SETUP=1"
    run_dir = launch.create_run(JobSpec(kernel_name="k", mode="code", kernel_code="x = 1\n"), settings)
    assert _wait(lambda: (store.attempt_path(run_dir, 1) / "exit_code").exists())
    env = (run_dir / "env.txt").read_text().splitlines()
    assert not [ln for ln in env if ln.startswith("XE_FORGE_")]
    assert f"X_FORGE_ROOT={settings.root}" in env
    script = (store.attempt_path(run_dir, 1) / "launch.sh").read_text()
    assert "xe_forge.cli" not in script and "x_forge.cli" in script


def test_checkout_from_before_the_rename_is_refused(tmp_path):
    (tmp_path / "src" / "xe_forge").mkdir(parents=True)
    (tmp_path / "src" / "xe_forge" / "cli.py").write_text("")
    ok, why = launch.checkout_state(tmp_path)
    assert not ok and "predates X-Forge" in why
    shutil.rmtree(tmp_path / "src" / "xe_forge")
    (tmp_path / "src" / "xe_forge" / "__pycache__").mkdir(parents=True)  # what the rename leaves
    assert not launch.checkout_state(tmp_path)[0]


def test_preview_does_not_write(settings):
    out = launch.preview(JobSpec(kernel_name="k", mode="code", kernel_code="x"), settings)
    assert out["errors"] == [] and "x_forge.cli" in out["script"]
    assert not settings.runs_path.exists() or not any(settings.runs_path.iterdir())


@pytest.mark.parametrize("user_list, one, sacct, want", [
    ("", "PENDING\n", "", "queued"),          # submitted after the user's list was cached
    (None, "PENDING\n", "", "queued"),        # squeue -u failed (USER unset in the service)
    (None, None, "PENDING\n", "queued"),      # squeue missed it entirely; sacct has it waiting
    (None, None, "RUNNING\n", "running"),
    ("", "", "", "stopped"),                   # in no queue and no record: gone
    ("", "", "FAILED\n", "failed"),
])  # fmt: skip
def test_a_pending_slurm_job_is_queued_not_stopped(tmp_path, monkeypatch, user_list, one, sacct, want):
    """A queued job read as stopped showed Continue on the run page."""

    def fake_run(cmd, **kw):
        if cmd[0] == "squeue" and "-u" in cmd:
            return subprocess.CompletedProcess(cmd, 1 if user_list is None else 0, user_list or "", "")
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 1 if one is None else 0, one or "", "")
        if cmd[0] == "sacct":
            return subprocess.CompletedProcess(cmd, 0, sacct, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(slurm.subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(slurm, "_active_cache", (0.0, {}))
    monkeypatch.setattr(slurm, "_one_cache", {})
    assert slurm.status(slurm.LOCAL, tmp_path, {"job_id": "4242"}) == want


def test_install_recipes_pin_and_never_mix_indexes():
    """Every catalog install takes exact versions, and a package of an extra index only from that
    index: `unsafe-best-match` would let the highest version on any index win (a name squatted
    on PyPI, a CUDA build beside the XPU one)."""
    import tomllib
    from pathlib import Path

    from xe_forge_ui import detect

    cat = detect.catalog()
    for key, entry in cat.items():
        install = str(entry.get("install") or "") + str(entry.get("fetch") or "")
        assert "unsafe-best-match" not in install and "--extra-index-url" not in install, key
        assert "--depth 1 http" not in install.replace("fetch -q --depth 1 http", ""), key  # a moving branch
        pinned = entry.get("pinned")
        if not pinned:
            continue
        doc = tomllib.loads(command.pinned_pyproject(pinned, Path("/venv/x")))
        for req in doc["project"]["dependencies"]:
            assert "==" in req or req in (pinned.get("editable") or {}), (key, req)
        for idx in doc["tool"]["uv"]["index"]:
            assert idx["explicit"] is True
        sources = doc["tool"]["uv"]["sources"]
        assert all("index" in s or s.get("editable") for s in sources.values())
    assert command.pinned_pyproject(cat["sglang"]["pinned"], Path("/venv/x")).count('"/venv/x/src/sglang/python"') == 1


def test_a_managed_x_forge_from_before_the_rename_gets_its_commands(settings, tmp_path, monkeypatch):
    """An X-Forge environment the UI installed as Xe-Forge has xe-forge-skill only; X-Forge's
    agents call x-forge-skill. The job registers the checkout again (no dependencies touched)."""
    from xe_forge_ui import detect

    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    py = venv / "python"
    py.write_text(f'#!/bin/bash\n[ "$1 $2 $3" = "-m pip install" ] && touch {venv}/x-forge-skill && chmod +x {venv}/x-forge-skill\n')
    py.chmod(0o755)
    monkeypatch.setattr(type(settings), "python_bin", lambda self: str(py))
    monkeypatch.setattr(detect, "managed_python", lambda s, k: str(py))
    lines = command._forge_command_lines(settings)
    out = subprocess.run(["bash", "-c", "\n".join(lines)], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "X_FORGE_ROOT": str(tmp_path)})
    assert "registering X-Forge's commands" in out.stdout and (venv / "x-forge-skill").exists()
    again = subprocess.run(["bash", "-c", "\n".join(lines)], capture_output=True, text=True)
    assert again.stdout == ""  # once registered, nothing to do


def test_a_helper_agents_steps_are_tagged_with_the_call_that_started_them():
    call = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "toolu_1", "name": "Task", "input": {"subagent_type": "tool-runner", "description": "run the benchmark"}}]}}
    inner = {"type": "assistant", "parent_tool_use_id": "toolu_1", "message": {"content": [
        {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"command": "x-forge-skill benchmark"}}]}}
    [c] = runs.parse_session_event(call)
    [i] = runs.parse_session_event(inner)
    assert c["agent"] == "tool-runner" and "parent" not in c
    assert i["parent"] == "toolu_1" and i["tool"] == "Bash"


def test_preflight_says_when_claude_is_too_old_for_this_x_forge(settings, tmp_path, monkeypatch):
    from xe_forge_ui import detect

    (settings.root / "src" / "x_forge" / "agent_cli.py").write_text('argv = ["--agents", path, "--tools", t]\n')
    old = tmp_path / "claude"
    old.write_text("#!/bin/bash\necho 'Usage: claude [options]  --tools <list>  --max-turns <n>'\n")
    old.chmod(0o755)
    settings.tools.claude_bin = str(old)
    detect._cli_flags.clear()
    checks = {c["name"]: c for c in launch.preflight(JobSpec(kernel_name="k", mode="code", kernel_code="x"), settings)["checks"]}
    assert not checks["Claude Code version"]["ok"] and "--agents" in checks["Claude Code version"]["detail"]
    old.write_text("#!/bin/bash\necho '--tools --agents --max-turns'\n")
    detect._cli_flags.clear()
    checks = {c["name"] for c in launch.preflight(JobSpec(kernel_name="k", mode="code", kernel_code="x"), settings)["checks"]}
    assert "Claude Code version" not in checks


def test_the_helper_agents_model_reaches_x_forge(settings):
    settings.agent.fast_model = "openai/small-model"
    script = launch.preview(JobSpec(kernel_name="k", mode="code", kernel_code="x"), settings)["script"]
    assert "export LLM_FAST_MODEL=openai/small-model" in script
    settings.agent.fast_model = ""
    assert "LLM_FAST_MODEL" not in launch.preview(JobSpec(kernel_name="k", mode="code", kernel_code="x"), settings)["script"]


def test_x_forge_runs_the_framework_s_torch(settings, tmp_path, monkeypatch):
    """A framework on another torch than X-Forge's gets an X-Forge environment with its torch,
    built once as the run's first step; one on the same torch keeps X-Forge's."""
    from xe_forge_ui import config as cfg, detect

    def venv(name, torch):
        site = tmp_path / name / "lib" / "python3.12" / "site-packages" / f"torch-{torch}.dist-info"
        site.mkdir(parents=True)
        (tmp_path / name / "bin").mkdir()
        (tmp_path / name / "bin" / "python").write_text("#!/bin/bash\n")
        return str(tmp_path / name / "bin" / "python")

    settings.python = ""
    forge = venv("forge", "2.14.0+xpu")
    settings.python = forge  # the default interpreter, as the UI would manage it
    settings.frameworks = {"same": cfg.Framework(python=venv("same", "2.14.0+xpu")),
                           "newer": cfg.Framework(python=venv("newer", "2.15.0+xpu"))}
    same = command.resolve(JobSpec(kind="e2e", model="m", framework="same"), settings)
    assert same.forge_python is None and same.forge_torch == "2.14.0+xpu"
    settings.python = ""  # the UI manages X-Forge's environment
    monkeypatch.setattr(type(settings), "python_bin", lambda self: forge)
    newer = command.resolve(JobSpec(kind="e2e", model="m", framework="newer"), settings)
    assert newer.forge_torch == "2.15.0+xpu" and "xe-forge-torch-2.15.0" in newer.forge_python
    argv = command.e2e_run_argv(newer, tmp_path / "run", settings, {})
    assert argv[0] == newer.forge_python
    installs = "\n".join(command._install_lines(newer, settings, tmp_path / "run"))
    assert "installing xe-forge-torch-2.15.0+xpu" in installs and "torch==2.15.0+xpu" in installs
    assert '"triton-xpu"' in installs  # named, so it comes from the XPU index too
