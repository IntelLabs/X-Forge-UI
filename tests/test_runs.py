import json

import pytest

from xe_forge_ui import catalog, runs


def _run_dir(settings):
    return settings.root / "claude_deepseek_decode_runs" / "123456"


def test_discover_and_summarize(settings):
    found = runs.discover(settings)
    assert found == [_run_dir(settings)]
    s = runs.summarize(found[0], settings)
    assert s["name"] == "deepseek_decode"
    assert s["status"] == "finished"  # the session log ends with a success result
    assert s["launcher"] == "slurm" and s["handle"] == {"job_id": "123456"}
    assert s["n_trials"] == 6 and s["n_pass"] == 6
    # the best is what Xe-Forge recorded (and shipped), not re-ranked by the UI
    assert s["best"]["trial"] == "t3"
    assert s["best"]["speedup"] == 1.16
    assert s["best"]["outcome"] == "win"


def test_id_roundtrip_and_confinement(settings, tmp_path):
    d = _run_dir(settings)
    assert runs.decode_id(runs.encode_id(d), settings) == d
    with pytest.raises(KeyError):
        runs.decode_id(runs.encode_id(tmp_path), settings)
    with pytest.raises(KeyError):
        runs.decode_id("not-base64!!", settings)


def test_kernel_tree_parents(settings):
    state = runs.read_state(_run_dir(settings) / "trials" / "deepseek_decode" / "state.json")
    tree = runs.kernel_tree(state)
    parents = {t["id"]: t["parent"] for t in tree["trials"]}
    assert parents["t0"] is None and parents["t3"] == "t1" and parents["t4"] == "t3"
    assert [t["id"] for t in tree["trials"]] == ["t0", "t1", "t2", "t3", "t4", "t5"]


@pytest.mark.parametrize(
    ("trial", "expected"),
    [
        ({"correctness": "fail"}, None),
        ({"correctness": "pass", "validation": "fail", "speedup": 3.0}, None),
        ({"correctness": "pass", "speedup": 1.5, "triton_us": 2.0}, (1.5, 1, -2.0)),
        ({"correctness": "pass", "baseline_us": 2.0, "triton_us": 2.0}, (1.0, 0, -2.0)),
    ],
)
def test_rank_mirrors_xe_forge(trial, expected):
    assert runs.rank(trial) == expected


@pytest.mark.parametrize(
    ("trial", "expected"),
    [
        ({"status": "failed"}, "failed"),
        ({"correctness": "fail", "status": "completed"}, "incorrect"),
        ({"correctness": "pass", "speedup": 1.2}, "win"),
        ({"correctness": "pass", "speedup": 0.8}, "regression"),
        ({"correctness": "pass", "baseline_us": 1.0, "triton_us": 1.0}, "parity"),
    ],
)
def test_outcome(trial, expected):
    assert runs.outcome(trial) == expected


def test_session_log(settings):
    log = _run_dir(settings) / runs.SESSION_LOG
    events, off = runs.read_session(log, 0)
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "init" and "done" in kinds
    assert {"text", "tool", "result", "task"} <= set(kinds)
    tool = next(e for e in events if e["kind"] == "tool")
    result = next(e for e in events if e["kind"] == "result")
    assert tool["id"] == result["id"] and not result["error"]
    assert off == log.stat().st_size
    assert runs.read_session(log, off) == ([], off)
    # a partial trailing line is not consumed until it is complete
    with log.open("a") as f:
        f.write('{"type":"assistant"')
    again, off2 = runs.read_session(log, off)
    assert again == [] and off2 == off


def test_sources_and_files(settings):
    d = _run_dir(settings)
    best = runs.trial_source(d, "deepseek_decode", "t3")
    assert best["text"].startswith("// t3")
    base = runs.trial_source(d, "deepseek_decode", None)
    assert base["name"] == "deepseek_decode.cpp"
    with pytest.raises(KeyError):
        runs.safe_file(d, "../../../etc/passwd")
    det = runs.detail(d, settings)
    assert {"path": "output/deepseek_decode_optimized.cpp", "size": 8} in det["artifacts"]


def test_catalog_merges_sources(settings):
    rs = [runs.summarize(d, settings) for d in runs.discover(settings)]
    rows = {k["name"]: k for k in catalog.build(settings, rs)}
    assert rows["rms_norm"]["sources"] == ["test_kernels"]
    assert "ci" in rows["rms_norm"]["variants"]
    assert rows["deepseek_decode"]["runs"] == 1
    assert rows["deepseek_decode"]["best"]["speedup"] == 1.16


def test_summary_cache_invalidates(settings):
    d = _run_dir(settings)
    assert runs.summarize(d, settings)["n_trials"] == 6
    sp = d / "trials" / "deepseek_decode" / "state.json"
    state = json.loads(sp.read_text())
    state["trials"]["t6"] = {"parent": "t5", "file": "t6.cpp", "correctness": "pass",
                             "speedup": 1.3, "baseline_us": 10020.93, "triton_us": 7700.0,
                             "status": "completed"}
    state["best_trial"] = "t6"
    sp.write_text(json.dumps(state))
    import os
    os.utime(sp, (1e10, 1e10))
    s = runs.summarize(d, settings)
    assert s["n_trials"] == 7 and s["best"]["trial"] == "t6"


def test_a_kernel_session_s_stop_reason_is_its_verdict_or_its_first_sentence(tmp_path):
    import json

    from xe_forge_ui import runs

    def session(d, text):
        d.mkdir(parents=True)
        (d / "claude-session.log").write_text(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": text}) + "\n")
        return d

    a = session(tmp_path / "a", "I stopped.\n```\nVERDICT: BASELINE_NOT_CAPTURED_KERNEL\nError: the baseline ran 506 us at bench-w1, 5.3x slower\n```")
    assert runs.session_stop_reason(a) == "BASELINE_NOT_CAPTURED_KERNEL: the baseline ran 506 us at bench-w1, 5.3x slower"
    b = session(tmp_path / "b", "## Status\nThe tool-runner has the benchmark running. Nothing else will start.")
    assert runs.session_stop_reason(b) == "The tool-runner has the benchmark running."
    log = tmp_path / "c.log"
    log.write_text("ImportError: no module\n============\n|---|---|\n")
    assert runs.session_stop_reason(tmp_path / "none", log) == "ImportError: no module"


def test_a_failed_run_says_x_forge_s_last_error(tmp_path):
    from xe_forge_ui import runs

    att = tmp_path / "attempts" / "01"
    att.mkdir(parents=True)
    (att / "stdout.log").write_text("+ x-forge run ...\ncapture parse: 80 ops\nrun: /venv/bin/python -m x_forge.skills capture parse x\n"
                                    "arms ran different work: a={'library': '/p/venv-A/libxf.so'}, b={'library': '/p/venv-B/libxf.so'}\n")
    (tmp_path / "job.json").write_text('{"attempts": [{"n": 1}]}')
    assert runs._forge_error(tmp_path).startswith("arms ran different work:")
