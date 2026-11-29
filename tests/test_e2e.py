"""End-to-end runs against a fake ``xe-forge``: launch, progress, cancel, continue."""

import dataclasses
import importlib
import json
import os
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xe_forge_ui import config, detect, e2e, runs, store
from xe_forge_ui.app import create_app
from xe_forge_ui.launch import JobSpec, command
from xe_forge_ui import launch

from .conftest import real_xe_forge_root

# Stands in for ``python -m xe_forge.cli {run,optimize,calibrate}``, writing what those write.
FAKE = r"""#!/bin/bash
cmd=$3; shift 3
if [ "$cmd" = calibrate ]; then echo '{"bandwidth_gbs": 1}' > "$2"; exit 0; fi
if [ "$cmd" = optimize ]; then ws=$(dirname "$1"); else ws=$2; fi
mkdir -p "$ws/inputs" "$ws/workspaces" "$ws/specs" "$ws/name"
n=$(ls "$ws" | grep -c '^argv-')
printf '%s\n' "$cmd" "$@" > "$ws/argv-$n"
env > "$ws/env-$n"
[ -n "${FAKE_ORPHAN:-}" ] && { setsid sleep 300 & }
if [ "$cmd" = run ]; then
  echo "{\"type\":\"system\",\"subtype\":\"init\",\"model\":\"cap$n\"}" > "$ws/session.log"
  [ -f "$ws/capture.json" ] || echo '{}' > "$ws/capture.json"
  [ -f "$ws/names.json" ] || echo '{}' > "$ws/names.json"
  echo "{\"type\":\"system\",\"subtype\":\"init\",\"model\":\"inp$n\"}" > "$ws/name/session.log"
  echo '{"analysis":1}' > "$ws/analysis.json"
  echo '{}' > "$ws/inputs/inputs.json"
  sleep 0.05
  cat > "$ws/kernels.yaml" <<YAML
kernels:
- {name: a, repo: r, dsl: sycl, enabled: true, reason: top, priority: 0.5, spec: specs/a.yaml, variants: [bench]}
- {name: b, repo: r, dsl: sycl, enabled: true, reason: next, priority: 0.2, spec: specs/b.yaml, variants: [bench]}
- {name: c, repo: r, dsl: sycl, enabled: false, reason: too small}
YAML
  for a in "$@"; do [ "$a" = --analyze-only ] && exit 0; done
fi
for k in a b; do
  w="$ws/workspaces/${k}__bench"
  [ "$(python3 -c "import json;print(json.load(open('$w.status.json')).get('exit_code'))" 2>/dev/null)" = 0 ] && continue
  mkdir -p "$w/trials/$k"
  echo "{\"type\":\"system\",\"subtype\":\"init\",\"model\":\"$k-$n\"}" > "$w/claude-session.log"
  cat > "$w/trials/$k/state.json" <<JSON
{"kernel_name":"$k","pytorch_file":"k.py","baseline_type":"pytorch","best_trial":"t0","next_id":1,"baseline_us":10.0,
 "trials":{"t0":{"parent":null,"file":"t0.py","strategy":"s","correctness":"pass","speedup":2.0,"baseline_us":10.0,"triton_us":5.0,"status":"completed"}}}
JSON
  [ "${FAKE_HANG_ON:-}" = "$k" ] && sleep 300
  if [ "${FAKE_NOWIN_ON:-}" = "$k" ]; then
    echo '{"type":"result","subtype":"success","is_error":false,"result":"no win"}' >> "$w/claude-session.log"
    echo '{"exit_code": 1}' > "$w.status.json"
  else
    echo '{"type":"result","subtype":"success","is_error":false,"result":"ok"}' >> "$w/claude-session.log"
    echo '{"exit_code": 0}' > "$w.status.json"
  fi
done
mkdir -p "$ws/results"; echo '# Results' > "$ws/results/SUMMARY.md"
echo '[{"kernel":"a","variant":"bench","outcome":"win","patches":["output/u.patch"],"mergeable":true}]' > "$ws/results/summary.json"
exit "${FAKE_EXIT:-0}"
"""


def _wait(pred, timeout=25.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _status(d, settings):
    return runs.summarize(d, settings)["status"]


@pytest.fixture
def e2e_settings(settings, tmp_path):
    py = settings.root / ".venv" / "bin" / "python"
    py.write_text(FAKE)
    fw = tmp_path / "fw-python"
    fw.write_text("#!/bin/bash\n")
    fw.chmod(fw.stat().st_mode | stat.S_IXUSR)
    repos = tmp_path / "repos"
    repos.mkdir()
    settings.kernel_repos_dir = str(repos)
    settings.frameworks = {"testfw": config.Framework(python=str(fw))}
    settings.defaults.framework = "testfw"
    settings.defaults.pin_repos = False
    settings.cache_dir = str(tmp_path / "cache")
    settings.env_file = ""
    return settings


def _start(settings, **kw):
    return launch.create_run(JobSpec(kind="e2e", model="Org/Model-1", **kw), settings)


def _finished(d, settings):
    assert _wait(lambda: _status(d, settings) == "finished"), (d / "attempts").glob("*/stdout.log")


def _argv(d, n):
    return (d / "workspace" / f"argv-{n}").read_text().split("\n")


def test_model_only_launch_uses_settings(e2e_settings):
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    argv = _argv(d, 0)
    assert argv[0] == "run" and argv[argv.index("--model") + 1] == "Org/Model-1"
    assert argv[argv.index("--batch") + 1] == "8" and argv[argv.index("--top") + 1] == "3"
    assert argv[argv.index("--input-len") + 1] == "4096" and argv[argv.index("--output-len") + 1] == "256"
    calib = Path(e2e_settings.cache_dir) / "calibration" / "ui-local.json"
    assert argv[argv.index("--calibration") + 1] == str(calib) and calib.is_file()
    rec = runs.detail(d, e2e_settings)
    assert rec["kind"] == "e2e" and rec["name"] == "Org/Model-1"
    assert [s["status"] for s in rec["e2e"]["steps"]] == ["done"] * 6
    names = [(k["name"], k["state"]) for k in rec["e2e"]["kernels"]]
    assert names == [("a", "finished"), ("b", "finished"), ("c", "skipped")]
    assert rec["n_trials"] == 2 and rec["best"]["speedup"] == 2.0
    assert rec["e2e"]["kernels"][0]["patches"] == ["output/u.patch"]
    assert any(s["label"] == "Kernel · a" for s in rec["e2e"]["sessions"])


def test_e2e_missing_settings_are_reported(settings):
    out = launch.preflight(JobSpec(kind="e2e", model=""), settings)
    bad = {c["name"] for c in out["checks"] if not c["ok"] and c["level"] == "error"}
    assert not out["ok"] and {"Model", "Framework"} <= bad
    with pytest.raises(ValueError):
        launch.create_run(JobSpec(kind="e2e", model="m"), settings)


def test_preflight_passes_when_configured(e2e_settings, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: "/x/" + n if n in ("claude", "unitrace") else None)
    out = launch.preflight(JobSpec(kind="e2e", model="m"), e2e_settings)
    assert out["ok"], out


def test_cancel_leaves_no_orphans_then_continue(e2e_settings, monkeypatch):
    monkeypatch.setenv("FAKE_HANG_ON", "b")
    monkeypatch.setenv("FAKE_ORPHAN", "1")
    d = _start(e2e_settings)
    ws = d / "workspace"
    assert _wait(lambda: (ws / "workspaces" / "b__bench").is_dir())
    live = runs.detail(d, e2e_settings)
    assert {s["id"]: s["status"] for s in live["e2e"]["steps"]}["optimize"] == "running"
    assert {k["name"]: k["state"] for k in live["e2e"]["kernels"]}["b"] == "running"
    assert live["e2e"]["active_log"].endswith("b__bench/claude-session.log")
    with pytest.raises(ValueError, match="still active"):
        launch.resume(d, e2e_settings)
    launch.cancel(d)
    assert _wait(lambda: _status(d, e2e_settings) == "cancelled")
    marker = f"X_FORGE_UI_ATTEMPT={d.name}/01".encode()

    def leftovers():
        hit = []
        for p in Path("/proc").glob("[0-9]*"):
            try:
                if marker in (p / "environ").read_bytes().split(b"\0"):
                    hit.append(p.name)
            except OSError:
                pass
        return hit

    assert _wait(lambda: not leftovers(), 20), leftovers()
    stopped = runs.detail(d, e2e_settings)
    assert stopped["can_continue"]
    assert {k["name"]: k["state"] for k in stopped["e2e"]["kernels"]}["b"] == "interrupted"
    assert {s["id"]: s["status"] for s in stopped["e2e"]["steps"]}["optimize"] == "stopped"

    monkeypatch.delenv("FAKE_HANG_ON")
    monkeypatch.delenv("FAKE_ORPHAN")
    plan = launch.resume_preview(d, e2e_settings)
    assert plan["mode"] == "optimize"
    launch.resume(d, e2e_settings)
    _finished(d, e2e_settings)
    assert _argv(d, 1)[0] == "optimize"
    # the kernel that had finished kept its first session; its log was not rewritten
    assert '"a-0"' in (ws / "workspaces" / "a__bench" / "claude-session.log").read_text()
    assert '"b-1"' in (ws / "workspaces" / "b__bench" / "claude-session.log").read_text()
    kept = d / "attempts" / "02" / "previous-logs" / "workspaces" / "b__bench" / "claude-session.log"
    assert '"b-0"' in kept.read_text()
    rec = runs.detail(d, e2e_settings)
    assert rec["attempt"] == 2 and not rec["can_continue"]
    assert any(s["path"].startswith("attempts/02/previous-logs") for s in rec["e2e"]["sessions"])


def test_session_without_win_is_not_rerun(e2e_settings, monkeypatch):
    monkeypatch.setenv("FAKE_NOWIN_ON", "a")
    monkeypatch.setenv("FAKE_EXIT", "1")
    d = _start(e2e_settings)
    assert _wait(lambda: _status(d, e2e_settings) == "failed")
    monkeypatch.delenv("FAKE_EXIT")
    monkeypatch.delenv("FAKE_NOWIN_ON")
    launch.resume(d, e2e_settings)
    _finished(d, e2e_settings)
    ws = d / "workspace"
    status = store.read_json(ws / "workspaces" / "a__bench.status.json")
    assert status["exit_code"] == 0 and status["ui_original_exit_code"] == 1
    assert '"a-0"' in (ws / "workspaces" / "a__bench" / "claude-session.log").read_text()


def test_fuse_or_prove_continue_warns_about_inputs(e2e_settings, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "1")
    d = _start(e2e_settings, prove=True)
    assert _wait(lambda: _status(d, e2e_settings) == "failed")
    plan = launch.resume_preview(d, e2e_settings)
    assert plan["mode"] == "run" and plan["prove"] and "inputs agent" in plan["notes"][0]


def test_review_then_start_chosen_kernels(e2e_settings):
    d = _start(e2e_settings, review=True)
    _finished(d, e2e_settings)
    assert "--analyze-only" in _argv(d, 0)
    rec = runs.detail(d, e2e_settings)
    assert rec["e2e"]["awaiting_review"] and rec["can_continue"]
    assert {s["id"]: s["status"] for s in rec["e2e"]["steps"]}["optimize"] == "pending"
    launch.resume(d, e2e_settings, only=["a"])
    assert _wait(lambda: (d / "workspace" / "argv-1").is_file())
    argv = _argv(d, 1)
    assert argv[0] == "optimize" and argv[argv.index("--only") + 1] == "a"
    assert "--analyze-only" not in argv


def test_redo_moves_outputs_aside(e2e_settings):
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    (d / "attempts" / "01" / "exit_code").write_text("1\n")
    runs._cache.clear()
    launch.resume(d, e2e_settings, from_step="name")
    _finished(d, e2e_settings)
    kept = d / "attempts" / "02" / "replaced"
    assert (kept / "names.json").is_file() and (kept / "workspaces" / "a__bench").is_dir()
    assert _argv(d, 1)[0] == "run"
    with pytest.raises(ValueError, match="unknown step"):
        launch.resume_preview(d, e2e_settings, redo="nope")


def test_term_to_batch_shell_stops_the_job(e2e_settings, monkeypatch):
    """Slurm's time-limit signal reaches only the batch shell."""
    monkeypatch.setenv("FAKE_HANG_ON", "a")
    d = _start(e2e_settings)
    assert _wait(lambda: (d / "workspace" / "workspaces" / "a__bench").is_dir())
    pid = store.read_json(d / "job.json")["handle"]["pid"]
    os.kill(pid, signal.SIGTERM)
    attempt = store.attempt_path(d, 1)
    assert _wait(lambda: (attempt / "exit_code").exists())
    assert (attempt / "signalled").exists() and (attempt / "exit_code").read_text().strip() != "0"
    assert _wait(lambda: _status(d, e2e_settings) == "stopped")


def test_slurm_time_limit_reads_as_timeout(tmp_path, monkeypatch):
    from xe_forge_ui.launch import slurm, transport

    monkeypatch.setattr(slurm, "_active_cache", (time.time() + 99, {}))
    (tmp_path / "exit_code").write_text("143\n")
    (tmp_path / "signalled").write_text("1\n")
    assert slurm.status(transport.LOCAL, tmp_path, {"job_id": "7"}) == "timeout"


def test_one_attempt_at_a_time(e2e_settings, monkeypatch):
    monkeypatch.setenv("FAKE_HANG_ON", "a")
    d = _start(e2e_settings)
    assert _wait(lambda: (d / "workspace" / "workspaces" / "a__bench").is_dir())
    script = store.attempt_path(d, 1) / "launch.sh"
    other = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=30)
    assert other.returncode == 75 and "still active" in other.stdout
    launch.cancel(d)
    assert _wait(lambda: _status(d, e2e_settings) == "cancelled")


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_pinned_repos_are_detached_copies(e2e_settings):
    repos = Path(e2e_settings.kernel_repos_dir)
    clean, dirty = repos / "clean", repos / "dirty"
    for r in (clean, dirty):
        r.mkdir()
        _git(r, "init", "-q", "-b", "main")
        (r / "f").write_text("1\n")
        _git(r, "add", ".")
        _git(r, "commit", "-qm", "x")
    (dirty / "f").write_text("2\n")
    d = _start(e2e_settings, pin_repos=True)
    _finished(d, e2e_settings)
    argv = _argv(d, 0)
    assert argv[argv.index("--kernel-repos") + 1] == str(d / "repos")
    pinned = d / "repos" / "clean"
    assert not pinned.is_symlink() and (pinned / "f").read_text() == "1\n"
    head = subprocess.run(["git", "-C", str(pinned), "symbolic-ref", "-q", "HEAD"], capture_output=True)
    assert head.returncode != 0  # detached, so the naming agent leaves it alone
    assert (d / "repos" / "dirty").is_symlink()


def test_secrets_stay_out_of_the_run(e2e_settings, tmp_path):
    f = tmp_path / "secrets.env"
    f.write_text("XF_TEST_SECRET=hunter2\n")
    f.chmod(0o600)
    e2e_settings.env_file = str(f)
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    assert "XF_TEST_SECRET=hunter2" in (d / "workspace" / "env-0").read_text()
    for p in [store.attempt_path(d, 1) / "launch.sh", d / "job.json",
              store.attempt_path(d, 1) / "stdout.log"]:
        assert "hunter2" not in p.read_text()
    assert "hunter2" not in yaml_dump(e2e_settings)


def yaml_dump(s):
    return json.dumps(s.to_dict())


def test_old_layout_run_reads_and_continues(settings):
    job = JobSpec(kernel_name="k", mode="code", kernel_code="x = 1\n", dsl="triton", use_lessons=False)
    d = launch.create_run(job, settings)
    attempt = store.attempt_path(d, 1)
    assert _wait(lambda: _status(d, settings) == "finished")
    # the layout before attempts existed: everything at the top of the run
    for name in ("launch.sh", "stdout.log", "started", "exit_code", "metrics-library"):
        if (attempt / name).exists():
            (attempt / name).rename(d / name)
    (attempt).rmdir()
    (d / "attempts").rmdir()
    rec = store.read_json(d / "job.json")
    del rec["attempts"], rec["scheduler"], rec["transport"]
    store.write_json(d / "job.json", rec)
    (d / "exit_code").write_text("1\n")
    runs._cache.clear()
    assert _status(d, settings) == "failed"
    launch.resume(d, settings)
    assert _wait(lambda: _status(d, settings) == "finished")
    assert runs.detail(d, settings)["attempt"] == 1


def test_config_migrates_launcher_settings(ui_home):
    ui_home.mkdir()
    (ui_home / "config.yaml").write_text(
        "xe_forge_root: /x\nlocal_devices: [1, 2]\ndefault_launcher: slurm\n"
        "slurm: {partition: gpu-big, time: '01:00:00', cpus_per_task: 8, exclusive: false, extra_directives: []}\n"
    )
    s = config.load()
    assert s.targets["local"].devices == [1, 2] and s.defaults.target == "slurm"
    assert s.targets["slurm"].partition == "gpu-big" and s.targets["slurm"].scheduler == "slurm"


def test_config_renames_old_job_variables(ui_home):
    """A saved env_setup from before X-Forge reads $XE_FORGE_ROOT; jobs now export X_FORGE_ROOT."""
    ui_home.mkdir()
    (ui_home / "config.yaml").write_text(
        "xe_forge_root: /x\n"
        "env_setup: 'source \"$XE_FORGE_ROOT/.venv/bin/activate\"'\n"
        "targets: {gpu-big: {scheduler: slurm, env_setup: '[ \"$XE_FORGE_DSL\" = sycl ]'}}\n"
    )
    s = config.load()
    assert s.env_setup == 'source "$X_FORGE_ROOT/.venv/bin/activate"'
    assert s.targets["gpu-big"].env_setup == '[ "$X_FORGE_DSL" = sycl ]'
    assert s.xe_forge_root == "/x"  # keys keep their names


def test_runs_directory_is_configurable(e2e_settings, tmp_path):
    e2e_settings.runs_dir = str(tmp_path / "all-runs")
    d = _start(e2e_settings)
    assert d.parent == tmp_path / "all-runs"
    assert d in runs.discover(e2e_settings)
    _finished(d, e2e_settings)


def test_a_run_from_the_command_line_is_shown(e2e_settings, tmp_path):
    other = tmp_path / "elsewhere" / "by-hand"
    (other / "name").mkdir(parents=True)
    (other / "capture.json").write_text("{}")
    (other / "session.log").write_text("")
    client = TestClient(create_app(e2e_settings))
    res = client.post("/api/runs/import", json={"path": str(tmp_path / "elsewhere")})
    assert res.status_code == 200 and res.json()["found"] == 1
    rid = [r for r in client.get("/api/runs").json() if r["path"] == str(other)][0]["id"]
    detail = client.get(f"/api/runs/{rid}").json()
    assert detail["kind"] == "e2e" and not detail["can_continue"]
    assert detail["e2e"]["steps"][0]["status"] == "done"


def test_session_log_choice_is_confined(e2e_settings):
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    client = TestClient(create_app(e2e_settings))
    rid = runs.encode_id(d)
    log = "workspace/workspaces/a__bench/claude-session.log"
    ok = client.get(f"/api/runs/{rid}/session", params={"log": log}).json()
    assert ok["events"][0]["kind"] == "init"
    assert client.get(f"/api/runs/{rid}/session", params={"log": "../../x.log"}).status_code == 404
    src = client.get(f"/api/runs/{rid}/source", params={"kernel": "a", "workspace": "../.."})
    assert src.status_code == 404


def test_login_and_host_guard(settings):
    app = create_app(settings, token="s3cret", allowed_hosts={"localhost"}, cookie="c")
    client = TestClient(app, base_url="http://localhost:8765", follow_redirects=False)
    assert client.get("/api/settings").status_code == 401
    assert client.get("/api/login", params={"token": "wrong"}).status_code == 401
    assert client.get("/api/settings").status_code == 401
    assert client.get("/api/login", params={"token": "s3cret"}).status_code == 303
    assert client.get("/api/settings").status_code == 200
    evil = TestClient(app, base_url="http://attacker.example", follow_redirects=False)
    assert evil.get("/api/settings").status_code == 403


def test_hf_search(settings, monkeypatch):
    seen = {}

    class Res:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return json.dumps([
                {"id": "Org/M", "downloads": 5, "likes": 2, "pipeline_tag": "text-generation",
                 "gated": "manual"}, {"nothing": 1}]).encode()

    def fake(req, timeout):
        seen["url"], seen["headers"] = req.full_url, dict(req.header_items())
        return Res()

    monkeypatch.setattr("urllib.request.urlopen", fake)
    settings.huggingface.endpoint = "https://mirror.example/"
    client = TestClient(create_app(settings))
    rows = client.get("/api/hf/models", params={"q": "qwen 2"}).json()
    assert rows == [{"id": "Org/M", "downloads": 5, "likes": 2, "pipeline_tag": "text-generation",
                     "gated": True, "last_modified": None}]
    assert seen["url"].startswith("https://mirror.example/api/models?search=qwen+2&")
    assert "Authorization" not in seen["headers"]
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert client.get("/api/hf/models", params={"q": "x"}).status_code == 502


@pytest.mark.skipif(real_xe_forge_root() is None, reason="no X-Forge checkout")
def test_every_e2e_flag_exists_in_xe_forge(e2e_settings, tmp_path):
    """Golden check: a flag renamed in Xe-Forge's frontend CLI fails here, not on a cluster."""
    src = (real_xe_forge_root() / "src" / "x_forge" / "frontend" / "cli.py").read_text()
    job = command.resolve(JobSpec(kind="e2e", model="m", prompt_file="p", max_turns=1,
                                  agent_max_turns=1, stack_check=True, compiler_flags="-O3"),
                          e2e_settings)
    plan = {"analyze_only": True, "fuse": True, "prove": True, "only": ["a"]}
    e2e_settings.frameworks["testfw"].reference_python = "r"
    for build in (command.e2e_run_argv, command.e2e_optimize_argv):
        flags = {a for a in build(job, tmp_path, e2e_settings, plan) if a.startswith("--") and a != "--"}
        known = {f for f in flags if f'"{f}"' in src}
        # --stack-python goes through to the per-kernel CLI
        assert flags - known <= {"--stack-python"}, flags - known


def test_inputs_complete_needs_a_manifest_after_the_answer(tmp_path):
    (tmp_path / "inputs").mkdir()
    answer = tmp_path / "inputs" / "inputs.json"
    answer.write_text("{}")
    manifest = tmp_path / "kernels.yaml"
    assert not e2e.inputs_complete(tmp_path)
    manifest.write_text("kernels: []\n")
    os.utime(manifest, (answer.stat().st_mtime - 10, answer.stat().st_mtime - 10))
    assert not e2e.inputs_complete(tmp_path)
    os.utime(manifest, None)
    assert e2e.inputs_complete(tmp_path)


def _catalog(ui_home, text):
    ui_home.mkdir(parents=True, exist_ok=True)
    (ui_home / "frameworks.yaml").write_text(text)


def test_absent_framework_and_repo_are_installed_locally(e2e_settings, ui_home, tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    (upstream / "kernel.cpp").write_text("x\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-qm", "x")
    _catalog(ui_home, f"""
newfw:
  label: New
  python: python3
  repos: {{newfw-kernels: {upstream}}}
  install: |
    echo installed-by-recipe
""")
    e2e_settings.kernel_repos_dir = ""
    assert {f["key"]: f["state"] for f in detect.status(e2e_settings)}["newfw"] == "install"
    d = _start(e2e_settings, framework="newfw")
    _finished(d, e2e_settings)
    venv = ui_home / "frameworks" / "newfw" / "venv"
    assert (venv / "bin" / "python").exists() and (venv / ".xf-ready").is_file()
    assert (ui_home / "repos" / "newfw-kernels" / "kernel.cpp").is_file()
    assert (d / "repos" / "newfw-kernels").exists()
    assert "installed-by-recipe" in (d / "workspace" / "framework-install.log").read_text()
    argv = _argv(d, 0)
    assert argv[argv.index("--framework-python") + 1] == str(venv / "bin" / "python")
    rec = runs.detail(d, e2e_settings)
    assert rec["e2e"]["steps"][0] == {**rec["e2e"]["steps"][0], "id": "setup", "status": "done"}
    assert {f["key"]: f["state"] for f in detect.status(e2e_settings)}["newfw"] == "installed"
    # a second run reuses it
    d2 = _start(e2e_settings, framework="newfw")
    _finished(d2, e2e_settings)
    assert not (d2 / "workspace" / "framework-install.log").exists()


def test_failed_install_stops_the_run_and_says_why(e2e_settings, ui_home):
    _catalog(ui_home, "badfw: {python: python3, install: 'echo broken-recipe; false'}\n")
    d = _start(e2e_settings, framework="badfw")
    assert _wait(lambda: _status(d, e2e_settings) == "failed")
    assert "broken-recipe" in (store.attempt_path(d, 1) / "stdout.log").read_text()
    assert not (ui_home / "frameworks" / "badfw" / "venv" / ".xf-ready").exists()
    assert not (d / "workspace" / "argv-0").exists()


def test_only_the_uis_own_directory_is_searched(settings, ui_home, tmp_path, monkeypatch):
    elsewhere = tmp_path / "somewhere-else" / "vllm-env"
    site = elsewhere / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (elsewhere / "pyvenv.cfg").write_text("")
    for p in ("vllm-1.0.dist-info", "vllm_xpu_kernels-1.0.dist-info"):
        (site / p).mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    assert detect.detect(settings) == {}
    settings.discovery.search_roots = [str(tmp_path / "somewhere-else")]
    assert detect.detect(settings)["vllm"]["python"] == str(elsewhere / "bin" / "python")


def test_metrics_library_is_reported(e2e_settings, tmp_path, monkeypatch):
    lib = tmp_path / "md"
    lib.mkdir()
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    assert detect.probe(e2e_settings)["metrics"] == ""
    (lib / detect.METRICS_LIB).write_text("")
    e2e_settings.env_setup = f"export LD_LIBRARY_PATH={lib}\n"
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    assert detect.probe(e2e_settings)["metrics"] == str(lib / detect.METRICS_LIB)
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    checks = {c["name"]: c for c in launch.preflight(JobSpec(kind="e2e", model="m"), e2e_settings)["checks"]}
    assert checks["Metrics Library"]["ok"] and checks["Metrics Library"]["show"]
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    assert runs.detail(d, e2e_settings)["metrics_library"] == str(lib / detect.METRICS_LIB)


def test_missing_metrics_library_is_built_when_tools_exist(e2e_settings, ui_home, monkeypatch):
    _catalog(ui_home, """
_metrics-library:
  needs: [bash]
  install: |
    mkdir -p "$XF_FRAMEWORK_VENV/lib"
    touch "$XF_FRAMEWORK_VENV/lib/libigdml.so.1"
""")
    e2e_settings.defaults.build_metrics = True
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    built = ui_home / "tools" / "metrics-library" / "lib" / detect.METRICS_LIB
    assert built.exists() and runs.detail(d, e2e_settings)["metrics_library"] == str(built)
    assert str(built.parent) in (d / "workspace" / "env-0").read_text()


def test_metrics_library_cannot_be_built_without_tools(e2e_settings, ui_home, monkeypatch):
    _catalog(ui_home, "_metrics-library: {needs: [no-such-build-tool], install: 'false'}\n")
    e2e_settings.defaults.build_metrics = True
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    check = {c["name"]: c for c in launch.preflight(JobSpec(kind="e2e", model="m"), e2e_settings)["checks"]}["Metrics Library"]
    assert not check["ok"] and not check["build_ok"] and check["missing_tools"] == ["no-such-build-tool"]
    d = _start(e2e_settings)
    _finished(d, e2e_settings)  # the run goes on, and says so
    assert "missing: no-such-build-tool" in (store.attempt_path(d, 1) / "stdout.log").read_text()
    assert runs.detail(d, e2e_settings)["metrics_library"] == "missing"


def test_failed_metrics_build_does_not_stop_the_run(e2e_settings, ui_home):
    _catalog(ui_home, "_metrics-library: {needs: [bash], install: 'echo build-broke; false'}\n")
    e2e_settings.defaults.build_metrics = True
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    assert "continuing without metrics-library" in (store.attempt_path(d, 1) / "stdout.log").read_text()
    assert runs.detail(d, e2e_settings)["e2e"]["steps"][0]["status"] == "done"


def test_default_prompts_are_fetched_once(e2e_settings, ui_home):
    _catalog(ui_home, """
_wikitext:
  label: Wiki
  file: wiki.txt
  fetch: |
    echo fetched-text > "$XF_PROMPT_TMP"
""")
    e2e_settings.defaults.prompts = "wikitext"
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    argv = _argv(d, 0)
    path = Path(e2e_settings.cache_dir) / "prompts" / "wiki.txt"
    assert argv[argv.index("--prompt-file") + 1] == str(path) and path.read_text() == "fetched-text\n"
    d2 = _start(e2e_settings)
    _finished(d2, e2e_settings)
    assert "downloading" not in (store.attempt_path(d2, 1) / "stdout.log").read_text()


def test_failed_prompt_download_stops_the_run(e2e_settings, ui_home):
    _catalog(ui_home, "_wikitext: {file: w.txt, fetch: 'false'}\n")
    e2e_settings.defaults.prompts = "wikitext"
    d = _start(e2e_settings)
    assert _wait(lambda: _status(d, e2e_settings) == "failed")
    assert "could not download" in (store.attempt_path(d, 1) / "stdout.log").read_text()
    assert not (d / "workspace" / "argv-0").exists()


def test_uploaded_prompts_replace_the_default(e2e_settings):
    client = TestClient(create_app(e2e_settings))
    res = client.post("/api/prompts", params={"name": "../my prompts.txt"}, content=b"word " * 4000)
    assert res.status_code == 200
    up = res.json()
    assert Path(up["path"]).parent == e2e_settings.prompts_path and up["name"] == "my prompts.txt"
    assert client.post("/api/prompts", content=b"\xff\xfe").status_code == 400
    assert client.post("/api/prompts", content=b"   ").status_code == 400
    e2e_settings.prompt_upload_mb = 0
    assert client.post("/api/prompts", content=b"x").status_code == 413
    e2e_settings.prompt_upload_mb = 200
    d = _start(e2e_settings, prompt_file=up["path"], prompts="wikitext")
    _finished(d, e2e_settings)
    argv = _argv(d, 0)
    assert argv[argv.index("--prompt-file") + 1] == up["path"]
    small = {c["name"]: c for c in launch.preflight(
        JobSpec(kind="e2e", model="m", prompt_file=up["path"], batch=64, input_len=4096), e2e_settings)["checks"]}
    assert not small["Prompts"]["ok"]


def test_partition_chosen_for_the_run_reaches_slurm(e2e_settings, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: "/usr/bin/" + n)
    job = JobSpec(kind="e2e", model="m", target="slurm", slurm={"partition": "gpu-big"})
    out = launch.preview(job, e2e_settings)
    assert "#SBATCH --partition=gpu-big" in out["script"]


def test_framework_that_needs_absent_tools_says_so(e2e_settings, ui_home, monkeypatch):
    _catalog(ui_home, "srcfw: {python: python3, needs: [no-such-compiler, bash], install: 'true'}\n")
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    row = {f["key"]: f for f in detect.status(e2e_settings)}["srcfw"]
    assert row["state"] == "blocked" and row["needs"] == ["no-such-compiler"]
    out = launch.preflight(JobSpec(kind="e2e", model="m", framework="srcfw"), e2e_settings)
    bad = {c["name"]: c for c in out["checks"]}["Framework install"]
    assert not out["ok"] and not bad["ok"] and "no-such-compiler" in bad["detail"]


def test_tool_check_sees_what_the_job_environment_provides(e2e_settings, ui_home, tmp_path, monkeypatch):
    bin_dir = tmp_path / "toolchain"
    bin_dir.mkdir()
    tool = bin_dir / "my-compiler"
    tool.write_text("#!/bin/bash\n")
    tool.chmod(0o755)
    _catalog(ui_home, "srcfw: {python: python3, needs: [my-compiler], install: 'true'}\n")
    e2e_settings.defaults.dsl = "sycl"
    e2e_settings.env_setup = f'[ "$X_FORGE_DSL" = sycl ] && export PATH={bin_dir}:"$PATH"\n'
    monkeypatch.setattr(detect, "_cache", (0.0, "", {}))
    assert {f["key"]: f["state"] for f in detect.status(e2e_settings)}["srcfw"] == "install"


def test_every_shipped_framework_is_offered():
    cat = detect.catalog()
    assert {"vllm", "optimum-intel", "llama.cpp", "sglang"} <= set(cat)
    for key in ("vllm", "optimum-intel", "llama.cpp", "sglang"):
        assert cat[key].get("install") and cat[key].get("repos") and cat[key].get("detect")


def test_half_finished_clone_is_replaced(e2e_settings, ui_home, tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    (upstream / "kernel.cpp").write_text("x\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-qm", "x")
    _catalog(ui_home, f"newfw: {{python: python3, install: 'true', repos: {{kern: 'file://{upstream}'}}}}\n")
    shared = Path(e2e_settings.kernel_repos_dir)
    (shared / "kern").mkdir()
    subprocess.run(["git", "init", "-q", str(shared / "kern")], check=True)  # no commit yet
    d = _start(e2e_settings, framework="newfw", pin_repos=True)
    _finished(d, e2e_settings)
    assert (shared / "kern" / "kernel.cpp").is_file() and (d / "repos" / "kern" / "kernel.cpp").is_file()
    assert not (shared / "kern.tmp").exists()


def test_workload_too_short_output_is_refused(e2e_settings):
    job = JobSpec(kind="e2e", model="m", output_len=16)
    checks = {c["name"]: c for c in launch.preflight(job, e2e_settings)["checks"]}
    assert not checks["Workload"]["ok"] and "32" in checks["Workload"]["detail"]
    with pytest.raises(ValueError, match="output_len"):
        launch.create_run(job, e2e_settings)


def test_default_prompt_text_is_checked_too(e2e_settings):
    path = command.prompt_path(JobSpec(kind="e2e", model="m", prompts="wikitext"), e2e_settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("word " * 1000)  # 5000 bytes
    def prompts(**kw):
        job = JobSpec(kind="e2e", model="m", prompts="wikitext", **kw)
        return {c["name"]: c for c in launch.preflight(job, e2e_settings)["checks"]}["Prompts"]
    assert prompts(batch=8, input_len=4096)["level"] == "error"
    assert prompts(batch=1, input_len=2000)["level"] == "warn"
    assert prompts(batch=1, input_len=1000)["ok"]


def test_old_saved_workload_defaults_are_upgraded():
    old = {"defaults": {"batch": 1, "input_len": 512, "output_len": 32, "top": 5}}
    d = config._from_dict(old).defaults
    assert (d.batch, d.input_len, d.output_len, d.top) == (8, 4096, 256, 5)
    chosen = {"defaults": {"batch": 1, "input_len": 512, "output_len": 64}}
    assert config._from_dict(chosen).defaults.batch == 1


def test_precision_reaches_xe_forge_only_when_set_and_taken(e2e_settings, tmp_path):
    plain = command.resolve(JobSpec(kind="e2e", model="m"), e2e_settings)
    assert not {"--precision", "--quantization", "--weights", "--kv-cache"} & set(command.e2e_run_argv(plain, tmp_path, e2e_settings, {}))
    job = command.resolve(JobSpec(kind="e2e", model="m", precision="bf16", quantization="gptq:int4"), e2e_settings)
    argv = command.e2e_run_argv(job, tmp_path, e2e_settings, {})
    assert argv[argv.index("--precision") + 1] == "bf16" and argv[argv.index("--quantization") + 1] == "gptq:int4"
    assert "--kv-cache" not in argv
    assert command.check(JobSpec(kind="e2e", model="m", kv_cache="bf17"))
    # The fake checkout's run takes none of the flags: auto passes, a set value is refused.
    checks = {c["name"]: c for c in launch.preflight(JobSpec(kind="e2e", model="m"), e2e_settings)["checks"]}
    assert checks["Precision"]["ok"]
    checks = {c["name"]: c for c in launch.preflight(job, e2e_settings)["checks"]}
    assert not checks["Precision"]["ok"] and "--precision" in checks["Precision"]["detail"]


def _fake_cli(root, *flags):
    src = root / "src" / "x_forge" / "frontend"
    src.mkdir(parents=True, exist_ok=True)
    (src / "cli.py").write_text("".join(f'p.add_argument("{f}", default="auto")\n' for f in flags))
    return src


def test_a_dtype_this_xe_forge_does_not_know_is_refused(e2e_settings):
    src = _fake_cli(e2e_settings.root, "--precision", "--quantization", "--kv-cache")
    (src / "dtypes.py").write_text('STORAGE_BYTES = {\n    "bfloat16": 2, "int4": 0.5,\n}\n')
    def check(**kw):
        return {c["name"]: c for c in launch.preflight(JobSpec(kind="e2e", model="m", **kw), e2e_settings)["checks"]}["Precision"]
    assert check(quantization="gptq:int4")["ok"]
    bad = check(quantization="int2", kv_cache="int2")
    assert not bad["ok"] and "does not know int2" in bad["detail"]


ROWS = [{"batch": 1, "input_len": 4096, "output_len": 256, "weight": 2},
        {"batch": 8, "input_len": 1024, "output_len": 256, "weight": 5},
        {"batch": 32, "input_len": 512, "output_len": 256, "weight": 3}]


def test_rows_are_written_as_xe_forge_reads_them(e2e_settings, tmp_path):
    import yaml

    job = command.resolve(JobSpec(kind="e2e", model="m", rows=ROWS), e2e_settings)
    assert [r["batch"] for r in job.rows] == [32, 8, 1]  # anchor (largest batch x input) first
    assert abs(sum(r["weight"] for r in job.rows) - 1) < 1e-6 and job.rows[2]["weight"] == 0.2
    assert (job.batch, job.input_len) == (32, 512)  # the prompts are cut for the anchor
    command.materialize(job, tmp_path, e2e_settings)
    written = yaml.safe_load((tmp_path / command.ROWS_FILE).read_text())["rows"]
    assert written == job.rows and all(set(r) == {"batch", "input_len", "output_len", "weight"} for r in written)
    argv = command.e2e_run_argv(job, tmp_path, e2e_settings, {})
    assert argv[argv.index("--rows") + 1] == str(tmp_path / "rows.yaml")
    assert not {"--batch", "--input-len", "--output-len"} & set(argv)  # --rows replaces them
    # One row is today's run, flags and all.
    one = command.resolve(JobSpec(kind="e2e", model="m", rows=ROWS[:1]), e2e_settings)
    assert one.rows == [] and "--batch" in command.e2e_run_argv(one, tmp_path, e2e_settings, {})


def test_rows_xe_forge_would_refuse_are_refused_first():
    bad = [{**ROWS[0]}, {**ROWS[0]}, {**ROWS[1], "output_len": 8}, {**ROWS[2], "weight": 0}]
    errs = command.rows_problems(bad)
    assert any("same batch" in e for e in errs) and any("output_len" in e for e in errs)
    assert any("weight" in e for e in errs)
    assert command.rows_problems([{"batch": 1}])[0].startswith("rows:")


@pytest.mark.skipif(real_xe_forge_root() is None, reason="no X-Forge checkout")
def test_rows_and_precision_flags_exist_in_xe_forge(e2e_settings, tmp_path):
    src = (real_xe_forge_root() / "src" / "x_forge" / "frontend" / "cli.py").read_text()
    job = command.resolve(JobSpec(kind="e2e", model="m", rows=ROWS, precision="bf16", quantization="int8"), e2e_settings)
    flags = {a for a in command.e2e_run_argv(job, tmp_path, e2e_settings, {}) if a.startswith("--")}
    assert {"--rows", "--precision", "--quantization"} <= flags
    assert {f for f in flags if f'"{f}"' not in src} == set()


def test_rows_step_counts_captured_rows(tmp_path):
    from xe_forge_ui import e2e

    ws = tmp_path
    (ws / "capture.json").write_text("{}")
    (ws / "names.json").write_text("{}")
    (ws / "rows" / "02").mkdir(parents=True)
    (ws / "rows" / "02" / "capture.json").write_text("{}")
    spec = {"rows": ROWS}
    step = next(s for s in e2e.steps(ws, spec, "running", []) if s["id"] == "rows")
    assert step["status"] == "running" and step["detail"] == "2 of 3 rows"
    (ws / "rows" / "capture.json").write_text("{}")
    step = next(s for s in e2e.steps(ws, spec, "running", []) if s["id"] == "rows")
    assert step["status"] == "done" and step["detail"] == "3 rows merged"
    assert "rows" not in [s["id"] for s in e2e.steps(tmp_path / "x", {}, "running", [])]


def test_an_old_job_keeps_its_quantization_and_an_old_xe_forge_is_refused(e2e_settings, tmp_path):
    """A job.json saved before the rename said weights; a checkout from before it took
    --weights, which Xe-Forge has dropped: preflight says to update it."""
    old = JobSpec.from_dict({"kind": "e2e", "model": "m", "weights": "awq:int4"})
    assert old.quantization == "awq:int4"
    _fake_cli(e2e_settings.root, "--precision", "--weights")
    checks = {c["name"]: c for c in launch.preflight(old, e2e_settings)["checks"]}
    assert not checks["Precision"]["ok"] and "--quantization" in checks["Precision"]["detail"]
    _fake_cli(e2e_settings.root, "--precision", "--quantization")
    argv = command.e2e_run_argv(command.resolve(old, e2e_settings), tmp_path, e2e_settings, {})
    assert argv[argv.index("--quantization") + 1] == "awq:int4" and "--weights" not in argv


def test_a_kernel_with_no_trials_opens_with_why_it_stopped(tmp_path):
    """rms_gpu_bfyx_opt (seen in a real run): exit 1 after a clean session, no trial, and a
    row that could not be clicked. It reads as an error, with the agent's last message."""
    from xe_forge_ui import e2e

    run_dir = tmp_path / "run"
    ws = run_dir / "workspace"
    k = ws / "workspaces" / "rms__bench-w0"
    k.mkdir(parents=True)
    (ws / "kernels.yaml").write_text(
        "kernels:\n- name: rms\n  repo: openvino\n  dsl: opencl\n  enabled: true\n  variants: [bench-w0]\n")
    (ws / "workspaces" / "rms__bench-w0.status.json").write_text(json.dumps({"exit_code": 1, "seconds": 754.2}))
    (ws / "workspaces" / "rms__bench-w0.log").write_text("Success: no\n")
    (k / "claude-session.log").write_text(json.dumps(
        {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 6.32,
         "result": "I couldn't optimize the kernel: the GPU can't be used in this environment."}) + "\n")
    row = next(r for r in e2e.detail(run_dir, ws, {}, "running", {})["kernels"] if r["name"] == "rms")
    assert row["state"] == "error" and row["exit_code"] == 1 and row["seconds"] == 754.2
    assert row["message"].startswith("I couldn't optimize") and row["cost_usd"] == 6.32
    assert row["session_path"] == "workspace/workspaces/rms__bench-w0/claude-session.log"
    assert row["log_path"] == "workspace/workspaces/rms__bench-w0.log" and row["tree_id"] is None


@pytest.mark.parametrize("gpus, code", [("0", 1), ("1", 0), (None, 0)])  # None: no torch, not checked
def test_a_job_whose_torch_sees_no_gpu_stops_at_once(e2e_settings, tmp_path, monkeypatch, gpus, code):
    py = tmp_path / "python"
    body = ("exit 1" if gpus is None else
            f'case "$2" in *device_count*) echo {gpus};; esac; exit 0')
    py.write_text(f"#!/bin/bash\n{body}\n")
    py.chmod(0o755)
    monkeypatch.setattr(type(e2e_settings), "python_bin", lambda self: str(py))
    e2e_settings.gpu_check = True
    lines = command._gpu_check_lines(JobSpec(kind="e2e", model="m"), e2e_settings)
    got = subprocess.run(["bash", "-c", "\n".join(lines)], capture_output=True, text=True)
    assert got.returncode == code, got.stdout + got.stderr
    if code:
        assert "sees 0 XPU device(s)" in got.stdout
    assert command._gpu_check_lines(JobSpec(kind="e2e", model="m", device="cpu"), e2e_settings) == []
    # xpu:1 is checked too (it used to be skipped), and needs two cards
    two = "\n".join(command._gpu_check_lines(JobSpec(kind="e2e", model="m", device="xpu:1"), e2e_settings))
    want = 1 if gpus in ("0", "1") else 0
    assert subprocess.run(["bash", "-c", two], capture_output=True).returncode == want


def _kernel_ws(ws, name, code, trials):
    w = ws / "workspaces" / f"{name}__bench"
    (w / "trials" / name).mkdir(parents=True)
    (w / "trials" / name / "state.json").write_text(json.dumps({"trials": {"t0": {}} if trials else {}}))
    (w / "claude-session.log").write_text('{"type":"result","subtype":"success","is_error":false,"result":"x"}\n')
    (ws / "workspaces" / f"{name}__bench.status.json").write_text(json.dumps({"exit_code": code}))
    (ws / "workspaces" / f"{name}__bench.log").write_text("log\n")
    return w


def test_a_session_blocked_before_any_trial_runs_again(tmp_path):
    """rms_gpu_bfyx_opt: no GPU, the agent stopped cleanly before a trial; marking it finished
    made Xe-Forge keep it, so Continue never ran it again. A mark made that way is undone."""
    resume = importlib.import_module("xe_forge_ui.launch.resume")

    ws = tmp_path
    _kernel_ws(ws, "tried", 1, trials=True)
    _kernel_ws(ws, "blocked", 1, trials=False)
    assert resume.mark_finished_kernels(ws) == ["tried__bench"]
    assert store.read_json(ws / "workspaces" / "blocked__bench.status.json")["exit_code"] == 1
    old = ws / "workspaces" / "blocked__bench.status.json"  # marked by the UI before this fix
    old.write_text(json.dumps({"exit_code": 0, "ui_original_exit_code": 1, "ui_note": "x", "seconds": 7}))
    resume.mark_finished_kernels(ws)
    assert store.read_json(old) == {"exit_code": 1, "seconds": 7}


def test_redo_kernels_moves_only_their_work_aside(tmp_path):
    resume = importlib.import_module("xe_forge_ui.launch.resume")

    ws, attempt = tmp_path / "ws", tmp_path / "attempt"
    _kernel_ws(ws, "a", 0, trials=True)
    _kernel_ws(ws, "ab", 0, trials=True)  # a prefix of nothing: "a" must not take "ab" with it
    moved = resume.redo_kernels(ws, attempt, ["a"])
    assert sorted(moved) == ["workspaces/a__bench", "workspaces/a__bench.log", "workspaces/a__bench.status.json"]
    assert (attempt / "replaced" / "workspaces" / "a__bench" / "claude-session.log").is_file()
    assert (ws / "workspaces" / "ab__bench").is_dir() and not (ws / "workspaces" / "a__bench").exists()


def test_continue_can_run_a_finished_kernel_again(e2e_settings):
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    plan = launch.resume_preview(d, e2e_settings, redo_kernels=["a"])
    assert any("Runs again from scratch: a" in n for n in plan["notes"])
    launch.resume(d, e2e_settings, redo_kernels=["a"])
    _finished(d, e2e_settings)
    ws = d / "workspace"
    assert '"a-1"' in (ws / "workspaces" / "a__bench" / "claude-session.log").read_text()  # ran again
    assert '"b-0"' in (ws / "workspaces" / "b__bench" / "claude-session.log").read_text()  # kept
    assert (d / "attempts" / "02" / "replaced" / "workspaces" / "a__bench").is_dir()


def test_kernel_panel_reads_shapes_profiles_baseline_and_progress(tmp_path):
    from xe_forge_ui import kernel_view

    run_dir = tmp_path / "run"
    ws = run_dir / "workspace"
    k = ws / "workspaces" / "attn__bench-t32"
    (k / "test_kernels").mkdir(parents=True)
    (k / "experiments").mkdir()
    (k / "CLAUDE.md").write_text("x")
    (k / "test_kernels" / "attn.cpp").write_text("// baseline\n")
    (k / "test_kernels" / "attn.yaml").write_text(
        "default_variant: bench-t32\nweights: {bench-t32: 0.75, bench-t1: 0.25}\n"
        "bench-t32: [{dtype: bfloat16, rtol: 0.02, atol: 0.01, dims: {ARG0_D0: 32, ARG0_D1: 16}}]\n"
        "bench-t1: [{dtype: bfloat16, rtol: 0.02, atol: 0.01, dims: {ARG0_D0: 1, ARG0_D1: 16}}]\n")
    (k / "experiments" / "kernel_profile.md").write_text("# Kernel profile\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    events = [
        {"type": "assistant", "parent_tool_use_id": None, "message": {"content": [
            {"type": "text", "text": "Checking the baseline.\nmore"},
            {"type": "tool_use", "name": "Bash", "input": {"description": "Run baseline self-benchmark", "command": "x"}}]}},
        {"type": "assistant", "parent_tool_use_id": "sub", "message": {"content": [{"type": "text", "text": "subagent"}]}},
        {"type": "system", "subtype": "task_notification", "status": "stopped",
         "summary": 'Background command "bench" was stopped after reaching its background time limit'},
    ]
    (k / "claude-session.log").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    v = kernel_view.kernel(run_dir, ws, "workspaces/attn__bench-t32")
    assert [(s["name"], s["weight"], s["dims"]["ARG0_D0"]) for s in v["shapes"]["shapes"]] == [
        ("bench-t32", 0.75, 32), ("bench-t1", 0.25, 1)]
    assert v["profiles"][0]["name"] == "kernel profile" and "| 1 | 2 |" in v["profiles"][0]["text"]
    assert [b["name"] for b in v["baseline"]] == ["attn.cpp", "attn.yaml"]
    assert v["baseline"][0]["path"] == "workspace/workspaces/attn__bench-t32/test_kernels/attn.cpp"
    kinds = [(i["kind"], i["text"]) for i in v["progress"]["items"]]
    assert kinds == [("said", "Checking the baseline."), ("tool", "Run baseline self-benchmark"),
                     ("stopped", 'Background command "bench" was stopped after reaching its background time limit')]
    assert v["progress"]["turns"] == 1 and v["result"] is None and v["elapsed_s"] is not None
    with pytest.raises(KeyError):
        kernel_view.kernel(run_dir, ws, "../..")


def test_formula_evaluator_takes_xe_forges_cost_formulas_and_nothing_else():
    from xe_forge_ui.roofline import evaluate

    f = "0 if A > 1 else (B - 1)*(C if D < 0 else min(C, (D + 1)))*2 + E//4"
    assert evaluate(f, {"A": 1, "B": 3, "C": 10, "D": 4, "E": 9}) == 2 * 5 * 2 + 2
    assert evaluate("2*M*N*K", {"M": 2, "N": 3, "K": 4}) == 48
    assert evaluate("M*X", {"M": 2}) is None                      # an unknown dim
    for bad in ("__import__('os')", "M.real", "[M]", "open('x')", "M if True else 1"):
        assert evaluate(bad, {"M": 2}) is None or bad.endswith("1")  # nothing but arithmetic


def test_model_roofline_places_each_size_and_marks_the_chosen(tmp_path):
    from xe_forge_ui import roofline

    ws = tmp_path
    (ws / "capture.json").write_text(json.dumps({"run": {}, "workloads": [
        {"workload_id": "gemm/a", "family": "gemm", "dims": {"INPUT_D0": "var", "K": 2048, "N": 4096, "M": "var"},
         "dtypes": ["bfloat16"], "attrs": {"compute": "bfloat16", "cost": {
             "bytes": "2*(INPUT_D0*K + N*K + INPUT_D0*N)", "flops": "2*INPUT_D0*K*N"}},
         "var_axes": {"M": {"1": {"calls": 10, "device_us": 300.0}, "32": {"calls": 10, "device_us": 320.0}}},
         "naming": {"name": "gemm_kernel"}},
        {"workload_id": "copy/b", "family": "copy", "dims": {}, "attrs": {}, "share": 0.01},
    ]}))
    (ws / "analysis.json").write_text(json.dumps({"total_device_us": 1000.0,
        "entries": [{"name": "gemm_kernel", "enabled": True, "workloads": ["gemm/a"]}],
        "decisions": {"gemm/a": {"eff": 0.97}}}))
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"device": {"name": "Intel Arc Pro B70"}, "bandwidth_gbs": 579.7, "matmul_tflops": {"bfloat16": 160.6}}))
    m = roofline.model(ws, cal)
    assert m["card"]["bandwidth_gbs"] == 579.7 and m["uncosted_ops"] == 1
    by = {p["size"]: p for p in m["points"]}
    one = by["M=1"]
    assert one["bytes"] == 2 * (2048 + 4096 * 2048 + 4096) and one["flops"] == 2 * 2048 * 4096
    assert abs(one["gbs"] - one["bytes"] / 30e-6 / 1e9) < 1e-6 and one["chosen"] and one["eff"] == 0.97
    assert by["M=32"]["intensity"] > one["intensity"] and abs(one["share"] - 0.3) < 1e-9
    assert "opt_tflops" not in one  # no trial yet: nothing to place

    m = roofline.model(ws, cal, {"gemm_kernel": 1.5, "other": 9.0})
    one = {p["size"]: p for p in m["points"]}["M=1"]
    assert one["speedup"] == 1.5 and abs(one["opt_us_per_call"] - 20.0) < 1e-9
    assert abs(one["opt_tflops"] - one["tflops"] * 1.5) < 1e-9 and abs(one["opt_gbs"] - one["gbs"] * 1.5) < 1e-6


def test_trial_unitrace_summaries_are_read_inside_the_workspace_only(tmp_path):
    from xe_forge_ui import roofline

    ws = tmp_path / "k"
    prof = ws / "trials" / "k" / "profiles" / "t0_unitrace_x"
    prof.mkdir(parents=True)
    (prof / "summary.txt").write_text(
        "  Sampled us/launch: 89.99775\n  DRAM read: bytes/launch=36968089.6, GB/s=410.76\n"
        "  DRAM write: bytes/launch=555264.0, GB/s=6.17\n  XVE_ACTIVE[%]: 19.15\n  XVE_STALL[%]: 71.06\n"
        "  Active events: 2231\n  SendStall: 4770 events\n  SbidStall: 3938 events\n"
        "    Spill Memory Per Thread: 0\n    Register File Size Per Thread: 256\n")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "summary.txt").write_text("  XVE_ACTIVE[%]: 99\n")
    (ws / "trials" / "k" / "state.json").write_text(json.dumps({"trials": {
        "t0": {"speedup": 0.66, "correctness": "pass", "profiles": {"ComputeBasic": {"status": "collected", "artifacts_dir": str(prof)}}},
        "t1": {"speedup": 1.2, "profiles": {"ComputeBasic": {"status": "collected", "artifacts_dir": str(outside)}}}}}))
    got = roofline.trials(ws)
    assert [t["trial"] for t in got] == ["t0"]
    t0 = got[0]
    assert t0["dram_read_gbs"] == 410.76 and t0["us_per_launch"] == 89.99775 and t0["grf"] == 256
    assert t0["counters"]["XVE_STALL"] == 71.06 and t0["stalls"] == {"SendStall": 4770, "SbidStall": 3938}


# --- robot policies: xe-forge run --workload action ------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32


def _npy(path, values, dtype="<f4"):
    import struct as st
    header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({len(values)},), }}"
    header = header.ljust(118) + "\n"
    fmt = {"<f4": "f", "<f2": "e", "<i8": "q"}[dtype]
    path.write_bytes(b"\x93NUMPY\x01\x00" + st.pack("<H", len(header)) + header.encode()
                     + st.pack(f"<{len(values)}{fmt}", *values))
    return path


def _policy_job(tmp_path, **kw):
    views = []
    for name in ("exterior.png", "wrist.png"):
        p = tmp_path / "given" / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(PNG)
        views.append(str(p))
    return JobSpec(kind="e2e", model="RLWRLD/RLDX-1-MT-DROID", workload="action",
                   input_images=views, **kw)


def test_an_action_job_passes_only_what_xe_forge_takes_for_a_policy(e2e_settings, tmp_path):
    state = _npy(tmp_path / "given-state.npy", [0.0] * 8)
    job = command.resolve(_policy_job(tmp_path, prompt="stack the cups", state=str(state), steps=4,
                                      framework_notes=["embodiment tag OXE_DROID", " "]), e2e_settings)
    assert (job.batch, job.calls, job.prove, job.fuse) == (1, 8, True, False)
    assert command.check(job, e2e_settings) == []
    run = tmp_path / "run"
    cmd = command.e2e_run_argv(job, run, e2e_settings, {})
    at = cmd.index("--workload")
    assert cmd[at:at + 6] == ["--workload", "action", "--batch", "1", "--calls", "8"]
    imgs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--input-image"]
    assert imgs == [str(run / "inputs/images/01-exterior.png"), str(run / "inputs/images/02-wrist.png")]
    assert cmd[cmd.index("--state") + 1] == str(run / "inputs/state.npy")
    assert cmd[cmd.index("--prompt") + 1] == "stack the cups" and cmd[cmd.index("--steps") + 1] == "4"
    assert cmd.count("--framework-note") == 1
    for refused in ("--rows", "--input-len", "--output-len", "--prompt-file", "--kv-cache",
                    "--negative-prompt", "--height", "--width", "--frames"):
        assert refused not in cmd, refused
    bare = command.e2e_run_argv(command.resolve(_policy_job(tmp_path), e2e_settings), run, e2e_settings, {})
    assert not {"--state", "--steps", "--prompt"} & set(bare)  # unset: Xe-Forge's defaults apply


def test_a_text_job_argv_is_unchanged_by_the_action_fields(e2e_settings, tmp_path):
    from dataclasses import replace

    job = command.resolve(JobSpec(kind="e2e", model="m"), e2e_settings)
    cmd = command.e2e_run_argv(job, tmp_path, e2e_settings, {})
    assert "--workload" not in cmd and "--calls" not in cmd and "--batch" in cmd
    bad = command.check(replace(job, state="s.npy", prompt="x"), e2e_settings)
    assert any(e.startswith("workload: state, prompt not for a text run") for e in bad)


def test_an_action_job_xe_forge_would_refuse_is_refused_first(e2e_settings, tmp_path):
    not_image = tmp_path / "notes.png"
    not_image.write_text("hello")
    bad_state = tmp_path / "s.json"
    bad_state.write_text('{"joints": "seven"}')
    job = command.resolve(JobSpec(kind="e2e", model="m", workload="action",
                                  input_images=[str(not_image), str(tmp_path / "gone.png")],
                                  state=str(bad_state), kv_cache="fp8", calls=-1,
                                  rows=[{"batch": 1, "input_len": 8, "output_len": 32, "weight": 1}]),
                          e2e_settings)
    errs = command.check(job, e2e_settings)
    assert "calls: at least 1" in errs
    assert any(e.startswith("workload: rows, kv_cache for a text run only") for e in errs)
    assert any("notes.png: not an image" in e for e in errs)
    assert any(e.startswith("input_images: not found:") for e in errs)
    assert any(e.startswith("state: s.json: a list of numbers") for e in errs)
    none = command.check(command.resolve(JobSpec(kind="e2e", model="m", workload="action"), e2e_settings))
    assert "input_images: at least one; a policy acts on what it sees" in none


def test_a_policy_run_copies_its_inputs_and_every_attempt_uses_the_copies(e2e_settings, tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"joints": [0.1] * 7, "gripper": [0.0]}))
    job = _policy_job(tmp_path, state=str(state))
    d = launch.create_run(job, e2e_settings)
    assert (d / "inputs/images/01-exterior.png").read_bytes() == PNG
    assert (d / "inputs/state.json").is_file()
    script = next(d.glob("attempts/*/launch.sh")).read_text()
    assert str(d / "inputs/images/02-wrist.png") in script and "--workload action" in script
    assert "X_FORGE_BENCHMARK_TIMEOUT=300" in script


def test_preflight_names_each_policy_input(e2e_settings, monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda n: "/x/" + n if n in ("claude", "unitrace") else None)
    cli = e2e_settings.root / "src" / "x_forge" / "frontend" / "cli.py"
    out = launch.preflight(_policy_job(tmp_path), e2e_settings)
    work = next(c for c in out["checks"] if c["name"] == "Workload")
    assert not out["ok"] and "no --workload action yet" in work["detail"]
    cli.parent.mkdir(parents=True, exist_ok=True)
    cli.write_text('p.add_argument("--calls")\n')
    out = launch.preflight(_policy_job(tmp_path), e2e_settings)
    by = {c["name"]: c for c in out["checks"]}
    assert out["ok"], out
    assert "Prompts" not in by and by["Workload"]["detail"].startswith("batch 1, 8 policy calls")
    assert "exterior.png, wrist.png" in by["Camera images"]["detail"]
    assert "zeros of the policy's state size" in by["Robot state"]["detail"]


def test_npy_reader_reads_what_a_policy_saves(tmp_path):
    from xe_forge_ui import inputs

    got = inputs.read_npy(_npy(tmp_path / "a.npy", [1.5, -2.0, 0.25]))
    assert got == {"dtype": "<f4", "shape": [3], "values": [1.5, -2.0, 0.25], "truncated": False}
    assert inputs.read_npy(_npy(tmp_path / "h.npy", [1.0, 2.0], "<f2"))["values"] == [1.0, 2.0]
    assert inputs.read_npy(tmp_path / "a.npy", limit=2)["truncated"]
    (tmp_path / "x.npy").write_bytes(b"not numpy")
    assert inputs.state_problem(str(tmp_path / "x.npy")) == "x.npy: not a .npy file"
    assert inputs.state_problem(str(_npy(tmp_path / "s.npy", [0.0] * 8))) is None


@pytest.mark.skipif(real_xe_forge_root() is None, reason="no X-Forge checkout")
def test_every_action_flag_exists_in_xe_forge(e2e_settings, tmp_path):
    """Golden check for the policy workload, against the checkout's frontend CLI."""
    src = (real_xe_forge_root() / "src" / "x_forge" / "frontend" / "cli.py").read_text()
    if '"--calls"' not in src:
        pytest.skip("this Xe-Forge checkout has no --workload action")
    state = _npy(tmp_path / "st.npy", [0.0])
    job = command.resolve(_policy_job(tmp_path, prompt="p", state=str(state), steps=2,
                                      framework_notes=["n"], precision="bfloat16"), e2e_settings)
    built = dataclasses.replace(job, framework_source="https://example/x@v1", framework_venv=str(tmp_path / "v"))
    for j in (job, built if '"--framework-source"' in src else job):
        flags = {a for a in command.e2e_run_argv(j, tmp_path, e2e_settings, {"prove": True})
                 if a.startswith("--") and a != "--"}
        assert {f for f in flags if f'"{f}"' not in src} == set()


# --- a framework Xe-Forge's setup agent builds : RLDX-1 from the web page -----

def _forge_cli(settings, *flags):
    cli = settings.root / "src" / "x_forge" / "frontend" / "cli.py"
    cli.parent.mkdir(parents=True, exist_ok=True)
    cli.write_text("".join(f'p.add_argument("{f}")\n' for f in flags)
                   + 'ACTION_PROMPT = "Pick up the red cube and put it in the bowl"\n')


def test_rldx_is_built_by_xe_forges_setup_agent_and_never_given_a_python(e2e_settings, tmp_path):
    _forge_cli(e2e_settings, "--calls", "--framework-source", "--framework-venv")
    job = command.resolve(_policy_job(tmp_path, framework="rldx"), e2e_settings)
    entry = detect.catalog()["rldx"]
    assert job.framework_source == entry["source"] and job.framework_source.endswith("@v1.1.0")
    assert job.framework_venv == str(e2e_settings.frameworks_path / "rldx" / "xe-forge-venv")
    assert job.framework_notes[:len(entry["notes"])] == entry["notes"]
    assert command.check(job, e2e_settings) == []
    cmd = command.e2e_run_argv(job, tmp_path / "run", e2e_settings, {})
    assert "--framework-python" not in cmd
    assert cmd[cmd.index("--framework-source") + 1] == entry["source"]
    assert cmd[cmd.index("--framework-venv") + 1] == job.framework_venv
    assert cmd.count("--framework-note") == len(entry["notes"])
    again = command.resolve(job, e2e_settings)  # a resume resolves the saved job again
    assert again.framework_notes == job.framework_notes


def test_without_setup_by_xe_forge_rldx_says_to_update_it(e2e_settings, tmp_path):
    _forge_cli(e2e_settings, "--calls")
    job = command.resolve(_policy_job(tmp_path, framework="rldx"), e2e_settings)
    assert job.framework_source is None
    assert any("no --framework-source yet" in e for e in command.check(job, e2e_settings))
    st = {f["key"]: f for f in detect.status(e2e_settings)}
    assert st["rldx"]["state"] == "missing" and st["rldx"]["workloads"] == ["action"]


def test_a_text_framework_is_refused_for_a_policy(e2e_settings, tmp_path):
    errs = command.check(command.resolve(_policy_job(tmp_path, framework="vllm"), e2e_settings), e2e_settings)
    assert any("serves text workloads, not action" in e for e in errs)


def test_status_says_rldx_is_set_up_by_xe_forge_then_built(e2e_settings):
    _forge_cli(e2e_settings, "--framework-source")
    assert {f["key"]: f for f in detect.status(e2e_settings)}["rldx"]["state"] == "setup"
    venv = detect.forge_venv(e2e_settings, "rldx")
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    (venv / "xe-forge-setup.json").write_text(json.dumps({
        "python": str(venv / "bin" / "python"), "version": "1.1.0", "commit": "021f77618318b96e",
        "torch": "2.7.0+xpu", "ref": "v1.1.0"}))
    rldx = {f["key"]: f for f in detect.status(e2e_settings)}["rldx"]
    assert rldx["state"] == "installed" and rldx["build"]["torch"] == "2.7.0+xpu"


def test_the_setup_step_shows_xe_forges_build(tmp_path):
    ws = tmp_path / "ws"
    (ws / "setup").mkdir(parents=True)
    (ws / "setup" / "session.log").write_text("")
    row = e2e.steps(ws, {}, "running", [])[0]
    assert (row["id"], row["label"], row["status"], row["log"]) == ("setup", "Set up framework", "running", "setup/session.log")
    assert "can take an hour" in row["detail"]
    (ws / "setup" / "framework.json").write_text(json.dumps({
        "version": "1.1.0", "source": "https://github.com/RLWRLD/RLDX-1", "ref": "v1.1.0", "commit": "021f77618318b96e"}))
    row = e2e.steps(ws, {}, "running", [])[0]
    assert row["status"] == "done" and row["detail"] == "1.1.0 from https://github.com/RLWRLD/RLDX-1@v1.1.0, 021f77618318"


def test_camera_images_and_states_upload_and_are_checked(e2e_settings):
    client = TestClient(create_app(e2e_settings))
    r = client.post("/api/inputs", params={"name": "primary.png", "kind": "image"}, content=PNG)
    assert r.status_code == 200 and Path(r.json()["path"]).read_bytes() == PNG
    bad = client.post("/api/inputs", params={"name": "notes.png", "kind": "image"}, content=b"hello")
    assert bad.status_code == 400 and "notes.png: not an image" in bad.json()["detail"]
    st = client.post("/api/inputs", params={"name": "state.json", "kind": "state"}, content=b"[0.1, 0.2]")
    assert st.status_code == 200
    assert client.post("/api/inputs", params={"name": "s.txt", "kind": "state"}, content=b"1").status_code == 400


def test_the_page_learns_the_action_prompt_and_probe_from_the_checkout(e2e_settings):
    _forge_cli(e2e_settings, "--calls", "--framework-source")
    forge = TestClient(create_app(e2e_settings)).get("/api/system").json()["forge"]
    assert forge["action_prompt"] == "Pick up the red cube and put it in the bowl"
    assert forge["flags"]["--calls"] and forge["flags"]["--framework-source"]


def test_a_robotics_model_is_sized_as_weights_only():
    from xe_forge_ui import sizing

    info = {"config": json.loads((Path(__file__).parent / "fixtures" / "rldx_config.json").read_text()),
            "params": {"BF16": 8065691094}, "pipeline_tag": "robotics", "source": "Hugging Face"}
    f = sizing.facts(info)
    assert f["workload"] == "action" and f["weights_bytes"] == 2 * 8065691094
    assert f["reason"].startswith("a robot policy: weights only") and not f["formula"]


def test_a_clean_exit_whose_kernel_sessions_all_failed_is_a_failed_run(e2e_settings, monkeypatch):
    """A real run: `xe-forge run` exited 0 with a summary, but both kernel sessions died
    importing torch. The page must not show that as finished."""
    d = _start(e2e_settings)
    _finished(d, e2e_settings)
    ws = d / "workspace"
    import shutil
    shutil.rmtree(ws / "workspaces", ignore_errors=True)  # the fake run's own kernels ran fine
    shutil.rmtree(ws / "fuse", ignore_errors=True)
    (ws / "workspaces").mkdir()
    for name in ("micro_sdpa__bench-w0", "nn.Linear__bench-t80-w3"):
        log = ws / "workspaces" / f"{name}.log"
        log.write_text("Traceback ...\nImportError: libur_loader.so.0: version `LIBUR_LOADER_0.12' not found\n")
        (ws / "workspaces" / f"{name}.status.json").write_text(json.dumps({"exit_code": 1, "log": str(log)}))
    runs._cache.clear() if hasattr(runs, "_cache") else None
    r = runs.summarize(d, e2e_settings)
    assert r["status"] == "failed" and r["can_continue"]
    assert r["problem"].startswith("all 2 kernel sessions failed before a trial. micro_sdpa: ImportError")
    assert "(and 1 more the same)" in r["problem"]  # one reason, said once
    (ws / "workspaces" / "nn.Linear__bench-t80-w3.status.json").write_text(json.dumps({"exit_code": 0}))
    runs._cache.clear() if hasattr(runs, "_cache") else None
    assert runs.summarize(d, e2e_settings)["status"] == "finished"  # one session ran: not this case


def test_a_relative_root_is_saved_absolute(ui_home, tmp_path, monkeypatch):
    (tmp_path / "X-Forge").mkdir()
    monkeypatch.chdir(tmp_path / "X-Forge")
    s = config.load("../X-Forge")
    assert s.xe_forge_root == str((tmp_path / "X-Forge").resolve())


def test_stack_check_becomes_the_default_once(ui_home):
    """A settings file from before stored stack_check false as the old default: it is switched on
    once; a choice made after that stays."""
    ui_home.mkdir(parents=True, exist_ok=True)
    (ui_home / "config.yaml").write_text("xe_forge_root: /x\ndefaults: {stack_check: false, top: 5}\n")
    s = config.load()
    assert s.defaults.stack_check is True and s.defaults.top == 5 and s.settings_rev == 2
    s.defaults.stack_check = False
    config.save(s)
    assert config.load().defaults.stack_check is False  # chosen after the change: kept
