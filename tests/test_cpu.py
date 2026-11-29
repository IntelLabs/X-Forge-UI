"""Runs on the host's CPU (X-Forge --device cpu): the device comes from the target, kernels default
to the cpp DSL, preflight checks perf instead of unitrace, and the job script checks perf, records
the placement and holds the host rather than a card."""

import json
import re
import subprocess

import pytest

from xe_forge_ui import config, detect, launch
from xe_forge_ui.launch import JobSpec, command

from .conftest import real_xe_forge_root


@pytest.fixture
def cpu_settings(settings):
    settings.targets["host"] = config.Target(device="cpu")
    settings.defaults.target = "host"
    return settings


def _kernel(**kw):
    return JobSpec(kernel_name="rowsum", mode="code", kernel_code="x = 1\n", **kw)


def test_device_and_dsl_follow_the_target(cpu_settings):
    job = command.resolve(_kernel(), cpu_settings)
    assert job.device == "cpu" and job.dsl == "cpp"
    gpu = command.resolve(_kernel(target="local"), cpu_settings)  # the default target: no device of its own
    assert gpu.device == "xpu" and gpu.dsl == cpu_settings.defaults.dsl
    mine = command.resolve(_kernel(device="xpu:1", dsl="sycl"), cpu_settings)  # the job's own win
    assert mine.device == "xpu:1" and mine.dsl == "sycl"


@pytest.mark.parametrize("device, ok", [("cpu", True), ("xpu:1", True), ("cuda:0", True),
                                        ("gpu", False), ("cpu:", False), ("xpu 1", False)])
def test_device_strings_x_forge_takes(cpu_settings, device, ok):
    errs = command.check(command.resolve(_kernel(device=device, dsl="sycl"), cpu_settings), cpu_settings)
    assert (not any(e.startswith("device") for e in errs)) == ok


def test_cpp_needs_the_host(cpu_settings):
    errs = command.check(command.resolve(_kernel(device="xpu", dsl="cpp"), cpu_settings), cpu_settings)
    assert any("dsl cpp" in e for e in errs)


def test_cpu_flags_exist_in_x_forge(cpu_settings, tmp_path):
    root = real_xe_forge_root()
    if root is None:
        pytest.skip("no X-Forge checkout beside this one")
    src = (root / "src" / "x_forge" / "cli.py").read_text()
    dsl = re.search(r'"--dsl",[^)]*?choices=\[([^\]]*)\]', src, re.S)
    assert dsl and '"cpp"' in dsl.group(1)
    # the UI's device pattern is the one x-forge's _device_arg accepts
    arg = re.search(r"def _device_arg.*?\n\n", src, re.S)
    assert arg and 'kind not in ("xpu", "cuda", "cpu")' in arg.group(0) and "index.isdigit()" in arg.group(0)
    argv = command.argv(command.resolve(_kernel(), cpu_settings), tmp_path, cpu_settings, {"input": "k.py"})
    assert argv[argv.index("--device") + 1] == "cpu" and argv[argv.index("--dsl") + 1] == "cpp"


def _probe(monkeypatch, **got):
    base = {"unitrace": "", "metrics": "", "absent": "", "missing": "", "perf": "/usr/bin/perf",
            "paranoid": "1", "kptr": "1", "cpus": "0-63 of 128"}
    monkeypatch.setattr(detect, "probe", lambda *a, **k: {**base, **got})


def _checks(job, s):
    return {c["name"]: c for c in launch.preflight(job, s)["checks"]}


def test_host_preflight_checks_perf_not_unitrace(cpu_settings, monkeypatch):
    _probe(monkeypatch)
    c = _checks(_kernel(), cpu_settings)
    assert c["Device"]["detail"].startswith("cpu") and c["Profiler (perf)"]["ok"]
    assert c["perf permissions"]["ok"] and "unitrace" not in c and "Metrics Library" not in c
    assert "CPUs 0-63" in c["CPU placement"]["detail"] and "Kernel symbols" in c


@pytest.mark.parametrize("got, name", [({"perf": ""}, "Profiler (perf)"), ({"paranoid": "3"}, "perf permissions")])
def test_host_preflight_refuses_an_unusable_perf(cpu_settings, monkeypatch, got, name):
    _probe(monkeypatch, **got)
    out = launch.preflight(_kernel(), cpu_settings)
    bad = [c for c in out["checks"] if c["name"] == name]
    assert not out["ok"] and bad and not bad[0]["ok"] and bad[0]["level"] == "error"


def test_perf_turned_off_is_not_an_error(cpu_settings, monkeypatch):
    _probe(monkeypatch, perf="")
    cpu_settings.tools.perf_enabled = False
    assert launch.preflight(_kernel(), cpu_settings)["ok"]


def test_host_job_script(cpu_settings):
    cpu_settings.tools.perf_bin = "/opt/perf/bin/perf"
    cpu_settings.timing.kernel_rounds = 20
    cpu_settings.gpu_check = True
    script = launch.preview(_kernel(), cpu_settings)["script"]
    assert "export X_FORGE_DEVICE=cpu" in script and "export PERF_BIN=/opt/perf/bin/perf" in script
    assert "export X_FORGE_KERNEL_ROUNDS=20" in script
    assert "perf_event_paranoid" in script and "Metrics Library" not in script
    assert "torch.xpu.device_count" not in script  # no GPU check on a host
    assert "/cpu\"-$(hostname -s).lock" in script.replace("'", "") and "ZE_AFFINITY_MASK" not in script


def test_host_perf_check_stops_the_job(cpu_settings, tmp_path):
    """What the job script does on a node without perf: stop before X-Forge starts."""
    cpu_settings.gpu_check = True
    lines = command._host_lines(command.resolve(_kernel(), cpu_settings), cpu_settings)
    env = {"PATH": "/usr/bin:/bin", "PERF_BIN": str(tmp_path / "no-perf")}
    got = subprocess.run(["bash", "-c", "\n".join(lines)], capture_output=True, text=True, env=env)
    assert got.returncode == 1 and "perf is not on PATH" in got.stdout


def test_pin_wraps_the_run_and_its_calibration(cpu_settings, monkeypatch):
    _probe(monkeypatch)
    cpu_settings.targets["host"].pin = "numactl --cpunodebind=0 --membind=0"
    job = JobSpec(kind="e2e", model="Org/M", framework="fw")
    cpu_settings.frameworks = {"fw": config.Framework(python="/bin/true")}
    script = launch.preview(job, cpu_settings)["script"]
    assert "numactl --cpunodebind=0 --membind=0 " in script.split("-m x_forge.cli calibrate")[0].splitlines()[-1]
    import shlex

    py = shlex.quote(cpu_settings.python_bin())
    run_line = next(ln for ln in script.splitlines() if ln.rstrip().endswith(f"{py} \\"))
    assert run_line.startswith("numactl --cpunodebind=0 --membind=0 ")  # the run itself, pinned
    assert "--device cpu" in script


def test_a_calibration_per_placement_on_a_host(cpu_settings):
    job = command.resolve(JobSpec(kind="e2e", model="m", framework="fw"), cpu_settings)
    t = cpu_settings.targets["host"]
    one = command.calibration_path(job, cpu_settings, t)
    t.pin = "numactl --cpunodebind=1 --membind=1"
    other = command.calibration_path(job, cpu_settings, t)
    assert one != other and one.name.startswith("ui-host-cpu-") and other.parent == one.parent
    gpu = command.resolve(JobSpec(kind="e2e", model="m", framework="fw", target="local"), cpu_settings)
    assert command.calibration_path(gpu, cpu_settings, cpu_settings.targets["local"]).name == "ui-local.json"


def test_the_page_reads_the_calibration_the_run_used(tmp_path, settings):
    from xe_forge_ui import roofline

    run = tmp_path / "run"
    (run / "attempts" / "01").mkdir(parents=True)
    (run / "attempts" / "02").mkdir(parents=True)
    (run / "attempts" / "01" / "calibration").write_text("/old.json\n")
    (run / "attempts" / "02" / "calibration").write_text("/cal/ui-host-cpu-abc.json\n")
    assert str(roofline.calibration_of(run, settings)) == "/cal/ui-host-cpu-abc.json"


def test_host_memory_sizes_a_cpu_target(monkeypatch):
    from xe_forge_ui import sizing

    monkeypatch.setattr(sizing, "_meminfo_bytes", lambda: 32 * 2**30)
    monkeypatch.setattr(sizing, "_cpu_name", lambda: "Core Ultra 7 258V")
    got = sizing.card(config.Target(device="cpu"))
    assert got["kind"] == "host" and got["memory_bytes"] == 32 * 2**30 and "258V" in got["label"]
    monkeypatch.setattr(sizing, "_partition_memory_bytes", lambda p: 1024 * 2**30)
    node = sizing.card(config.Target(device="cpu", scheduler="slurm", partition="cpu-nodes"))
    assert node["memory_bytes"] == 1024 * 2**30 and "cpu-nodes" in node["label"]


def test_frameworks_say_what_they_run_on(cpu_settings, monkeypatch):
    _probe(monkeypatch)
    status = {f["key"]: f for f in detect.status(cpu_settings)}
    assert status["native"]["devices"] == ["cpu", "xpu"] and status["vllm"]["devices"] == ["xpu"]
    cpu_settings.frameworks = {"vllm": config.Framework(python="/bin/true")}
    errs = command.check(command.resolve(JobSpec(kind="e2e", model="m", framework="vllm"), cpu_settings),
                         cpu_settings)
    assert any("installed here for xpu, not cpu" in e for e in errs)


def test_native_on_a_gpu_traces_every_step(cpu_settings, monkeypatch):
    _probe(monkeypatch)
    cpu_settings.frameworks = {"native": config.Framework(python="/bin/true")}
    on_gpu = launch.preview(JobSpec(kind="e2e", model="m", framework="native", target="local"), cpu_settings)
    on_cpu = launch.preview(JobSpec(kind="e2e", model="m", framework="native"), cpu_settings)
    assert "export X_FORGE_TRACE_STEPS=0" in on_gpu["script"]
    assert "X_FORGE_TRACE_STEPS" not in on_cpu["script"] and "--framework native" in " ".join(on_cpu["script"].split())


def test_perf_stat_and_record_are_read_as_perf_wrote_them(tmp_path):
    from xe_forge_ui import roofline

    d = tmp_path
    lines = [{"counter-value": "1000000", "unit": "", "event": "cycles"},
             {"counter-value": "2500000", "unit": "", "event": "instructions",
              "metric-value": "2.50", "metric-unit": "insn per cycle"},
             {"counter-value": "40", "unit": "", "event": "cache-misses"},
             {"counter-value": "1000", "unit": "", "event": "cache-references"},
             {"counter-value": "<not supported>", "unit": "", "event": "branch-misses"},
             {"counter-value": "0", "unit": "", "event": "topdown-be-bound",
              "metric-value": "31.5", "metric-unit": "%  tma_backend_bound"}]
    (d / "stat.json").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (d / "window.json").write_text('{"iterations": 200, "threads": 8}')
    got = roofline.perf_stat(d)
    assert got["ipc"] == 2.5 and got["cache_miss_rate"] == 0.04 and got["branch_miss_rate"] is None
    assert got["unmeasured"] == {"branch-misses": "<not supported>"}
    assert got["metrics"]["tma_backend_bound"] == {"value": 31.5, "unit": "%", "event": "topdown-be-bound"}
    assert got["metrics"]["insn per cycle"]["value"] == 2.5 and got["window"]["threads"] == 8
    (d / "report.stdout").write_text(
        "# Samples: 12K of event 'cycles:u'\n# Overhead|Samples|Period|Shared Object|Symbol\n"
        "     12.50%|1500|9000|libc.so.6|[.] memcpy\n     61.00%|7300|44000|kernel_mod.so|[.] rms_norm\n")
    assert [h["symbol"] for h in roofline.perf_record(d)] == ["[.] rms_norm", "[.] memcpy"]


@pytest.mark.parametrize("ratios, same, want", [([1.2, 1.25, 1.3], False, "MEASURED"),
                                                ([0.95, 1.01, 1.08], False, "INDISTINGUISHABLE"),
                                                ([1.005, 1.01, 1.012], False, "INDISTINGUISHABLE"),  # inside the band
                                                ([1.0, 1.0, 1.0], True, "SAME_SOURCE")])
def test_inmodel_verdicts_follow_x_forge(ratios, same, want):
    from xe_forge_ui import inmodel

    got = inmodel.summarize({"correctness": True, "same": same,
                             "variants": {"v": {"baseline_us": 10, "trial_us": 8, "ratios": ratios}}})
    assert got["verdict"] == want and got["variants"]["v"]["verdict"] == want
    failed = inmodel.summarize({"correctness": False, "verdict": "NUMERIC_FAILED", "why": "rel err 0.3"})
    assert not failed["ok"] and failed["label"] == "wrong results against its reference"


@pytest.mark.parametrize("line, state, speedup", [
    ("FAIL: with the patches the output fails its check (seq 2); the patches are not mergeable", "fail", None),
    ("not run: no winning patch to prove", "not run", None),
    ("1 patch(es), 3 captures per arm: total 900.0 -> 800.0 us device time, x1.125; per workload: `p`", "ok", 1.125),
    ("2 patch(es), 3 captures per arm: total 900.0 -> 899.0 us device time, no difference beyond the "
     "captures' spread or the noise band (2.0%); per workload: `p`", "ok", None)])
def test_in_model_section(tmp_path, line, state, speedup):
    from xe_forge_ui import e2e

    got = e2e.in_model(tmp_path, f"# Results\n\n## In model\n\n{line}\n\n## Fusions\n\nnone\n")
    assert got["state"] == state and got["speedup"] == speedup
    assert got["no_difference"] == ("no difference" in line) and "Fusions" not in got["text"]


def test_a_host_calibration_says_what_it_measured(tmp_path):
    from xe_forge_ui import roofline

    cal = tmp_path / "c.json"
    cal.write_text(json.dumps({"device": {"type": "cpu", "name": "Xeon", "threads": 64,
                                          "placement": {"cpus": "0-63", "cpu_count": 64, "sockets": [0],
                                                        "numa_nodes": {"0": "0-63"}, "llc_bytes": 1 << 28}},
                               "bandwidth_gbs": 240.0, "bandwidth_gbs_one_writer": 18.0,
                               "matmul_tflops": {"bfloat16": 30.0}, "not_requested": {"float8_e4m3fn": "x"}}))
    host = roofline.card(cal)["host"]
    assert host["threads"] == 64 and host["sockets"] == 1 and host["numa_nodes"] == 1
    assert host["bandwidth_gbs_one_writer"] == 18.0 and host["not_requested"] == ["float8_e4m3fn"]


def test_the_job_log_shows_the_placement_the_pin_gives(cpu_settings):
    """The pin wraps only X-Forge, so the placement is read under it, not from the job's shell."""
    t = config.Target(device="cpu", pin="taskset -c 0")
    lines = command._host_lines(command.resolve(_kernel(), cpu_settings), cpu_settings, t)
    out = subprocess.run(["bash", "-c", "\n".join(lines)], capture_output=True, text=True).stdout
    assert "CPUs 0," in out and "pinned with: 'taskset -c 0'" in out
