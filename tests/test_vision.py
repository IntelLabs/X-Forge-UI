"""Image and video models (X-Forge --workload vision; vllm-omni): the job, the command line X-Forge
gets, what it would refuse, the inputs a run keeps, and sizing a diffusers model."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from xe_forge_ui import config, inputs, launch, mock, sizing
from xe_forge_ui.launch import JobSpec, command

ASSETS = Path(mock.__file__).parent / "assets"


@pytest.fixture
def vsettings(settings, tmp_path):
    settings.frameworks = {"vllm-omni": config.Framework(python="/bin/true")}
    settings.defaults.framework = "vllm-omni"
    return settings


def _vision(**kw):
    return JobSpec(kind="e2e", model="Wan-AI/Wan2.2-TI2V-5B-Diffusers", framework="vllm-omni",
                   workload="vision", **kw)


def test_defaults_are_x_forge_s(vsettings):
    job = command.resolve(_vision(), vsettings)
    assert (job.batch, job.steps, job.height, job.width, job.frames) == (1, 28, 1024, 1024, 1)
    assert job.prove is True and job.fuse is False


def test_argv_is_vision_only(vsettings, tmp_path):
    img = tmp_path / "first.png"
    img.write_bytes((ASSETS / "output.png").read_bytes())
    job = command.resolve(_vision(frames=121, height=704, width=1280, input_images=[str(img)],
                                  prompt="a fox", negative_prompt="blurry"), vsettings)
    cmd = command.e2e_run_argv(job, tmp_path, vsettings, {})
    at = {f: cmd[cmd.index(f) + 1] for f in ("--workload", "--frames", "--height", "--width", "--steps",
                                              "--prompt", "--negative-prompt", "--input-image")}
    assert at["--workload"] == "vision" and at["--frames"] == "121" and at["--width"] == "1280"
    assert at["--input-image"] == str(tmp_path / "inputs" / "images" / "01-first.png")
    for refused in ("--input-len", "--output-len", "--rows", "--prompt-file", "--kv-cache", "--state", "--calls"):
        assert refused not in cmd
    plain = command.e2e_run_argv(command.resolve(_vision(), vsettings), tmp_path, vsettings, {})
    assert "--prompt" not in plain and "--negative-prompt" not in plain  # X-Forge's VISION_PROMPT


def _forge():
    real = mock.real_root()
    py = mock.forge_python(real)
    return (real, py) if real and py else (None, None)


@pytest.mark.parametrize("extra, ok", [([], True), (["--frames", "121", "--negative-prompt", "x"], True),
                                       (["--kv-cache", "float8_e4m3fn"], False), (["--state", "s.npy"], False)])
def test_x_forge_s_own_parser_takes_what_the_ui_sends(vsettings, tmp_path, extra, ok):
    """The UI's vision command line, then a refused addition, through X-Forge's real parser."""
    real, py = _forge()
    if not real:
        pytest.skip("no X-Forge checkout and interpreter beside this one")
    cmd = command.e2e_run_argv(command.resolve(_vision(), vsettings), tmp_path, vsettings, {})
    argv = [a for a in cmd[cmd.index("run"):] if a != command._CALIB] + extra
    env = {**os.environ, "PYTHONPATH": str(real / "src")}
    env = {k: v for k, v in env.items() if not k.startswith("XE_FORGE_")}
    got = subprocess.run([py, str(Path(mock.__file__).parent / "validate.py"), *argv], env=env,
                         capture_output=True, text=True, timeout=120)
    assert (got.returncode == 0) == ok, got.stderr[-800:]
    if not ok:  # refused for being a text-only or action-only flag, not for something else
        assert "for --workload text only" in got.stderr or "--state is for --workload action" in got.stderr, got.stderr
    if ok:
        parsed = json.loads(got.stdout)
        assert parsed["workload"] == "vision" and parsed["prompt"]  # X-Forge filled its default prompt


@pytest.mark.parametrize("field, value", [("rows", [{"batch": 1, "input_len": 8, "output_len": 32, "weight": 1}]),
                                          ("kv_cache", "float8_e4m3fn"), ("state", "s.npy"), ("calls", 3),
                                          ("prompt_file", "p.txt")])
def test_what_x_forge_refuses_is_refused_first(vsettings, field, value):
    errs = command.check(command.resolve(_vision(**{field: value}), vsettings), vsettings)
    assert any(e.startswith("workload:") and field in e for e in errs), errs


def test_text_and_action_refuse_vision_fields(vsettings):
    text = command.resolve(JobSpec(kind="e2e", model="m", framework="vllm-omni", frames=9), vsettings)
    assert any("frames not for a text run" in e for e in command.check(text, vsettings))
    act = JobSpec(kind="e2e", model="m", framework="vllm-omni", workload="action", negative_prompt="x",
                  input_images=[str(ASSETS / "output.png")])
    assert any("negative_prompt for an image or video run only" in e for e in command.check(act))


def test_the_run_keeps_its_image_and_the_video_it_came_from(vsettings, tmp_path):
    img, vid = tmp_path / "abcdef012345-frame.png", tmp_path / "abcdef012345-clip.mp4"
    img.write_bytes((ASSETS / "output.png").read_bytes())
    vid.write_bytes((ASSETS / "output.mp4").read_bytes())
    job = command.resolve(_vision(input_images=[str(img)], input_video=str(vid), input_video_time=1.25), vsettings)
    run = tmp_path / "run"
    command.materialize(job, run, vsettings)
    assert (run / "inputs" / "images" / "01-frame.png").is_file()
    assert (run / "inputs" / "videos" / "clip.mp4").read_bytes() == vid.read_bytes()


def test_a_video_that_is_not_one_is_refused(vsettings, tmp_path):
    fake = tmp_path / "x.mp4"
    fake.write_text("not a video")
    assert inputs.video_problem(str(fake)).endswith("not a video (MP4, MOV or WebM)")
    assert inputs.video_problem(str(ASSETS / "output.mp4")) is None
    errs = command.check(command.resolve(_vision(input_video=str(fake)), vsettings), vsettings)
    assert any(e.startswith("input_video:") for e in errs)


def test_preflight_says_the_workload_in_words(vsettings, monkeypatch):
    monkeypatch.setattr(launch, "forge_takes", lambda s, f: True)
    checks = {c["name"]: c for c in launch.preflight(_vision(frames=120, height=704, width=1280), vsettings)["checks"]}
    assert checks["Workload"]["detail"] == "120 frames of 1280x704 over 28 denoising steps"
    assert "121" in checks["Frames"]["detail"] and checks["Prompt"]["detail"] == "X-Forge's default prompt"
    still = {c["name"]: c for c in launch.preflight(_vision(), vsettings)["checks"]}
    assert still["Workload"]["detail"] == "1 image of 1024x1024 over 28 denoising steps" and "Frames" not in still


def test_video_upload(vsettings, ui_home):
    from fastapi.testclient import TestClient

    from xe_forge_ui.app import create_app

    c = TestClient(create_app(vsettings))
    ok = c.post("/api/inputs?kind=video&name=clip.mp4", content=(ASSETS / "output.mp4").read_bytes())
    assert ok.status_code == 200 and Path(ok.json()["path"]).name.endswith("-clip.mp4")
    bad = c.post("/api/inputs?kind=video&name=notes.mp4", content=b"hello world, not a video")
    assert bad.status_code == 400 and "not a video" in bad.json()["detail"]


def test_a_local_diffusers_model_is_sized_by_its_components(tmp_path):
    m = tmp_path / "wan"
    (m / "transformer").mkdir(parents=True)
    (m / "vae").mkdir()
    (m / "model_index.json").write_text(json.dumps({"_class_name": "WanImageToVideoPipeline",
                                                    "transformer": ["diffusers", "X"], "vae": ["diffusers", "Y"]}))
    (m / "transformer" / "a.safetensors").write_bytes(b"0" * 3000)
    (m / "vae" / "b.safetensors").write_bytes(b"0" * 1000)
    f = sizing.facts(sizing.fetch(str(m), config.Settings()))
    assert f["workload"] == "vision" and f["kind"] == "video" and f["takes_image"]
    assert f["weights_bytes"] == 4000 and f["components"] == {"transformer": 3000, "vae": 1000}


def test_media_is_served_inline_with_ranges_and_only_inside_the_run(vsettings, ui_home, tmp_path):
    from fastapi.testclient import TestClient

    from xe_forge_ui import runs
    from xe_forge_ui.app import create_app

    run = vsettings.runs_path / "20261127-000000-Wan"
    (run / "workspace" / "outputs").mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"spec": {"kind": "e2e", "model": "Wan"}, "attempts": []}))
    clip = (ASSETS / "output.mp4").read_bytes()
    (run / "workspace" / "outputs" / "raw-output.mp4").write_bytes(clip)
    (run / "workspace" / "outputs" / "notes.txt").write_text("x")
    c = TestClient(create_app(vsettings))
    rid = runs.encode_id(run.resolve())
    got = c.get(f"/api/runs/{rid}/media", params={"path": "workspace/outputs/raw-output.mp4"}, headers={"Range": "bytes=0-99"})
    assert got.status_code == 206 and got.headers["content-type"] == "video/mp4" and len(got.content) == 100
    assert "attachment" not in got.headers.get("content-disposition", "")
    assert c.get(f"/api/runs/{rid}/media", params={"path": "workspace/outputs/notes.txt"}).status_code == 415
    assert c.get(f"/api/runs/{rid}/media", params={"path": "../../../etc/passwd"}).status_code == 404
    assert [o["label"] for o in c.get(f"/api/runs/{rid}/outputs").json()] == ["The capture (the model as it was)"]


def test_a_person_s_review_is_saved_and_shown(vsettings, ui_home):
    from fastapi.testclient import TestClient

    from xe_forge_ui import runs
    from xe_forge_ui.app import create_app

    run = vsettings.runs_path / "20261127-000001-Flux"
    (run / "workspace").mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"spec": {"kind": "e2e", "model": "Flux", "workload": "vision"}, "attempts": []}))
    c = TestClient(create_app(vsettings))
    rid = runs.encode_id(run.resolve())
    assert runs.summarize(run, vsettings)["review"] is None
    got = c.post(f"/api/runs/{rid}/review", json={"verdict": "not acceptable", "note": "faces melt at step 20"})
    assert got.status_code == 200 and got.json()["review"]["note"] == "faces melt at step 20"
    assert runs.summarize(run, vsettings)["review"] == "not acceptable"
    assert c.post(f"/api/runs/{rid}/review", json={"verdict": "great"}).status_code == 400
    assert c.post(f"/api/runs/{rid}/review", json={"verdict": ""}).json()["review"] is None


def test_float32_weights_are_sized_as_the_framework_runs_them(tmp_path):
    """A diffusers repo storing its transformer in float32 runs it in bf16: half those bytes."""
    import struct

    m = tmp_path / "wan"
    (m / "transformer").mkdir(parents=True)
    (m / "model_index.json").write_text(json.dumps({"_class_name": "WanPipeline", "transformer": ["diffusers", "X"]}))
    header = json.dumps({"w": {"dtype": "F32", "shape": [1000, 10], "data_offsets": [0, 40000]}}).encode()
    (m / "transformer" / "a.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 40000)
    f = sizing.facts(sizing.fetch(str(m), config.Settings()))
    assert f["f32_params"] == 10000 and f["weights_bytes"] == f["stored_bytes"] - 20000


def test_a_patch_says_where_the_capture_found_the_gap(tmp_path):
    from xe_forge_ui import e2e

    (tmp_path / "patch-1").mkdir()
    (tmp_path / "patch-1" / "request.json").write_text(json.dumps(
        {"unsupported": "op", "what": "rms_norm_3d", "reason": "plain torch", "where": ["vllm_omni/ops/norm.py:42"]}))
    [r] = e2e.patch_rounds(tmp_path)
    assert r["where"] == ["vllm_omni/ops/norm.py:42"] and not r["stacked"]


def test_the_prove_arms_videos_are_shown_though_x_forge_collected_only_the_capture(tmp_path):
    """X-Forge gathers outputs/ right after the capture; the prove arms' videos are made later,
    so they are read where they were written, under the names X-Forge gives them."""
    from xe_forge_ui import runs

    run = tmp_path / "run"
    ws = run / "workspace"
    clip = (ASSETS / "output.mp4").read_bytes()
    for rel in ("outputs/raw-output.mp4", "prove/A-r1/raw/output.mp4", "prove/B-r1/raw/output.mp4",
                "prove/A-check/raw/output.mp4"):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_bytes(clip)
    (run / "job.json").write_text("{}")
    shown = {o["name"]: (o["group"], o["label"]) for o in runs.outputs(run)}
    assert shown["A-r1-raw-output.mp4"] == ("arm-A", "In the model, without the patches (A, capture 1)")
    assert shown["B-r1-raw-output.mp4"][0] == "arm-B" and shown["A-check-raw-output.mp4"][0] == "check-A"
    assert list(shown)[0] == "raw-output.mp4"
