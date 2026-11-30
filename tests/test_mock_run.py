"""Whole runs against the mocked X-Forge (``xe_forge_ui.mock``): every stage, from the job the UI
launches to what the run page reads. With a real checkout beside this one, each command line a
job runs is also parsed by X-Forge's own parser first, so a flag it would refuse fails here."""

import json
from pathlib import Path
import time

import pytest

from xe_forge_ui import launch, mock, roofline, runs, store
from xe_forge_ui.launch import JobSpec


def _wait(pred, timeout=90.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def mocked(ui_home, tmp_path):
    real = mock.real_root()
    root = mock.make_root(tmp_path / "x-forge", real, mock.forge_python(real))
    s = mock.settings_for(root, ui_home, step_seconds=0)
    s.defaults.build_metrics = False  # tests never fetch or build anything real
    return s


def _status(d, s):
    return runs.summarize(d, s)["status"]


def _done(d, s, want="finished"):
    ok = _wait(lambda: _status(d, s) not in ("running", "queued"))
    out = "\n".join(p.read_text()[-3000:] for p in sorted((d / "attempts").glob("*/stdout.log")))
    assert ok and _status(d, s) == want, out


def _e2e(s, **kw):
    return launch.create_run(JobSpec(kind="e2e", model="Qwen/Qwen3-8B", **kw), s)


def test_text_run_on_xpu_plays_every_stage(mocked):
    d = _e2e(mocked, framework="vllm", target="xpu", prove=True, fuse=True)
    _done(d, mocked)
    stdout = (store.attempt_path(d, 1) / "stdout.log").read_text()
    if mock.real_root() and mock.forge_python(mock.real_root()):
        assert "passed X-Forge's own parser" in stdout
    rec = runs.detail(d, mocked)
    steps = {s["id"]: s["status"] for s in rec["e2e"]["steps"]}
    assert set(steps) >= {"capture", "name", "analyze", "inputs", "optimize", "collect", "fuse", "prove"}
    assert set(steps.values()) == {"done"}, steps
    kernels = [k for k in rec["e2e"]["kernels"] if k["enabled"]]
    assert len(kernels) == 3 and {k["state"] for k in kernels} == {"finished"}
    assert rec["best"]["speedup"] == 1.47
    assert "## In model" in rec["e2e"]["summary_md"]
    ws = runs.workspace_of(d)
    model = roofline.model(ws, roofline.calibration_of(d, mocked), runs.kernel_speedups(ws))
    assert model["card"]["bandwidth_gbs"] == 556.0 and model["points"]
    prof = roofline.trials(ws / "workspaces" / f"{kernels[0]['workspace'].split('/')[-1]}")
    assert [p["trial"] for p in prof] == ["t0", "t1", "t2", "t3"] and prof[0]["counters"]["XVE_ACTIVE"]


def test_native_run_on_cpu_writes_host_files(mocked):
    d = _e2e(mocked, framework="native", target="cpu", device="cpu")
    _done(d, mocked)
    ws = runs.workspace_of(d)
    cap = json.loads((ws / "capture.json").read_text())
    assert cap["run"]["device"]["type"] == "cpu" and cap["run"]["host"]["placement"]["cpu_count"] == 64
    assert json.loads((ws / "analysis.json").read_text())["roofline"]["of"] == "wall time, hook off"
    assert list(ws.glob("workspaces/*/trials/*/profiles/*/stat.json"))
    from xe_forge_ui import inmodel

    first = next(ws.glob("workspaces/paged_attention_decode__*/"))  # the manifest's first kernel
    got = inmodel.results(first)  # matched to trials by X-Forge's digest of the trial's file
    assert got["t0"]["verdict"] == "SAME_SOURCE" and got["t2"]["verdict"] == "MEASURED"
    assert got["t3"]["verdict"] == "BUILD_FAILED" and "build.sh" in got["t3"]["why"]
    assert got["t2"]["variants"] and got["t2"]["label"] == "measured"
    capture = next(s for s in runs.detail(d, mocked)["e2e"]["steps"] if s["id"] == "capture")
    assert capture["detail"] == "with X-Forge's notes for native"
    im = runs.detail(d, mocked)["e2e"]["in_model"]
    assert im["state"] == "ok" and im["speedup"] == 1.083 and im["tokens_b"]["pass"]
    prof = roofline.trials(first)
    assert prof[2]["groups"] == ["perf stat"] and prof[2]["perf"]["ipc"] > 1 and prof[2]["perf"]["cache_miss_rate"]


def test_kernel_run_plays_trials(mocked):
    d = launch.create_run(JobSpec(kernel_name="rms_norm", mode="code", kernel_code="x = 1\n", target="xpu"),
                          mocked)
    _done(d, mocked)
    s = runs.summarize(d, mocked)
    assert s["n_trials"] == 4 and s["best"]["speedup"] == 1.47


def test_failed_stage_then_continue(mocked, monkeypatch):
    mocked.env_setup += "export MOCK_FAIL_AT=name\n"
    d = _e2e(mocked, framework="vllm", target="xpu")
    _done(d, mocked, want="failed")
    steps = {s["id"]: s["status"] for s in runs.detail(d, mocked)["e2e"]["steps"]}
    assert steps["capture"] == "done" and steps["name"] == "failed" and steps["optimize"] == "pending"
    mocked.env_setup = mocked.env_setup.replace("export MOCK_FAIL_AT=name\n", "")
    launch.resume(d, mocked)
    _done(d, mocked)
    steps = {s["id"]: s["status"] for s in runs.detail(d, mocked)["e2e"]["steps"]}
    assert set(steps.values()) == {"done"}, steps
    log = (store.attempt_path(d, 2) / "stdout.log").read_text()
    assert "capture from an earlier attempt, kept" in log


def test_video_run_on_vllm_omni_keeps_its_inputs_and_outputs(mocked, tmp_path):
    """A video model from a frame of an uploaded video: X-Forge's parser takes the command line,
    the run keeps the frame and the video, and its generated videos land in outputs/."""
    assets = Path(mock.__file__).parent / "assets"
    frame, clip = tmp_path / "0123456789ab-start.png", tmp_path / "0123456789ab-clip.mp4"
    frame.write_bytes((assets / "output.png").read_bytes())
    clip.write_bytes((assets / "output.mp4").read_bytes())
    d = launch.create_run(JobSpec(kind="e2e", model="Wan-AI/Wan2.2-TI2V-5B-Diffusers", framework="vllm-omni",
                                  workload="vision", frames=49, width=832, height=480,
                                  input_images=[str(frame)], input_video=str(clip), input_video_time=0.5,
                                  target="xpu"), mocked)
    _done(d, mocked)
    assert (d / "inputs" / "images" / "01-start.png").is_file() and (d / "inputs" / "videos" / "clip.mp4").is_file()
    script = (store.attempt_path(d, 1) / "launch.sh").read_text()
    assert "--workload vision" in " ".join(script.split()) or "vision" in script
    outs = sorted(p.name for p in (runs.workspace_of(d) / "outputs").iterdir())
    assert outs == ["A-r1-raw-output.mp4", "B-r1-raw-output.mp4", "raw-output.mp4"]
    shown = runs.outputs(d)
    assert [(o["group"], o["kind"]) for o in shown] == [("input", "image"), ("input", "video"), ("capture", "video"),
                                                       ("arm-A", "video"), ("arm-B", "video")]
    assert shown[3]["label"] == "In the model, without the patches (A, capture 1)"
    rec = runs.detail(d, mocked)
    assert {s["status"] for s in rec["e2e"]["steps"]} == {"done"}
    patch = next(s for s in rec["e2e"]["steps"] if s["id"] == "patch")
    assert patch["label"] == "Patch framework" and patch["log"] == "patch-1/session.log"
    assert patch["detail"] == "added fused_rms_norm_3d; output check: pass"
    [p1] = rec["e2e"]["patches"]
    assert [(s["stage"], s["verdict"]) for s in p1["stages"]] == [("prompt", "identical"), ("step1", "pass"),
                                                                  ("latent", "pass"), ("image", "warn")]
    assert runs.summarize(d, mocked)["review"] is None and runs.summarize(d, mocked)["workload"] == "vision"


def test_a_mocked_machine_finds_an_installed_metrics_library(mocked, ui_home):
    """With the Metrics Library installed in the mock's tools (install_metrics links or builds the
    real one), preflight finds it: no warning in the page."""
    lib = ui_home / "tools" / "metrics-library" / "lib64" / "libigdml.so.1"
    lib.parent.mkdir(parents=True, exist_ok=True)
    lib.write_text("")  # where the catalog recipe installs it; the real build is tested by hand
    from xe_forge_ui import detect

    detect._cache = (0.0, "", {})
    checks = {c["name"]: c for c in launch.preflight(
        JobSpec(kind="e2e", model="Qwen/Qwen3-8B", framework="vllm", target="xpu"), mocked)["checks"]}
    assert checks["unitrace"]["ok"] and checks["Metrics Library"]["ok"], checks["Metrics Library"]
    assert mock.install_metrics(ui_home) == lib
