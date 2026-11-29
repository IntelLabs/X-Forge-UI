"""A stand-in for ``python -m x_forge.cli``: plays every stage of a run, writing the files X-Forge
writes, in X-Forge's layout, with a pause between stages so a person can watch the page move.

Standard library only, so any ``python3`` runs it. Nothing is measured: every number is made up,
in the shapes X-Forge writes (taken from its source and from real runs).

Environment:

- ``MOCK_STEP_SECONDS``: pause between stages (default 2; 0 in tests).
- ``MOCK_FAIL_AT``: a stage name (setup, capture, name, analyze, inputs, optimize, collect,
  fuse, prove, calibrate, kernel) at which to stop with exit 1, as X-Forge stops there.
- ``MOCK_FORGE_PYTHON`` and ``MOCK_FORGE_SRC``: an X-Forge interpreter and its ``src``. When both
  are set, the command line is first parsed by X-Forge's own parser and checks
  (``validate.py``), and refused exactly as X-Forge refuses it.

The scenario follows the command line, as X-Forge's work does: ``--device cpu`` writes a host
run (perf, placement), ``--workload vision`` a diffusion run (``--frames`` > 1: a video).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"


# --- small helpers --------------------------------------------------------------------------

def pause(scale: float = 1.0) -> None:
    time.sleep(float(os.environ.get("MOCK_STEP_SECONDS", "2")) * scale)


def fail_at(stage: str) -> bool:
    return os.environ.get("MOCK_FAIL_AT") == stage


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)  # readers never see half a file


def write_json(path: Path, data) -> None:
    write(path, json.dumps(data, indent=1) + "\n")


def say(msg: str) -> None:
    print(msg, flush=True)


class Session:
    """A Claude stream-json session log, written as an agent would: init, turns, result."""

    def __init__(self, path: Path, model: str = "mock-agent"):
        self.path, self.turns, self.t0 = path, 0, time.time()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "system", "subtype": "init", "model": model,
                                    "cwd": str(path.parent), "tools": ["Bash", "Read", "Edit"]}) + "\n")

    def _append(self, rec: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def text(self, text: str) -> None:
        self.turns += 1
        self._append({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}})

    def tool(self, command: str, output: str) -> None:
        self.turns += 1
        tid = f"toolu_{self.turns:04d}"
        self._append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": command}}]}})
        self._append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "content": output}]}})

    def end(self, result: str, ok: bool = True) -> None:
        self._append({"type": "result", "subtype": "success" if ok else "error_during_execution",
                      "is_error": not ok, "duration_ms": int((time.time() - self.t0) * 1000),
                      "num_turns": self.turns, "result": result, "total_cost_usd": 0.0})


def sha(text: str, n: int = 10) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


# --- the work a scenario describes ----------------------------------------------------------

def on_host(a) -> bool:
    return str(a.device or "").split(":")[0] == "cpu"


def ops(a) -> list[dict]:
    """The ops a capture finds: (family, name, repo, dsl, share, eff, enabled), with dims and a
    cost the roofline can evaluate."""
    if a.workload == "vision":
        tokens = max(1, (a.height // 16) * (a.width // 16) * max(1, (a.frames + 3) // 4))
        rows = [
            ("gemm", "default_unquantized_gemm", "vllm-omni", "sycl", 0.52, 0.94, False),
            ("attention", "flash_attn_varlen_func", "vllm-xpu-kernels", "sycl", 0.27, 0.31, True),
            ("norm", "layer_norm_kernel", "vllm-xpu-kernels", "sycl", 0.07, 0.22, True),
            ("conv", "conv3d_vae_decode", "vllm-omni", "sycl", 0.06, 0.40, True),
            ("activation", "gelu_tanh_kernel", "vllm-xpu-kernels", "sycl", 0.004, 0.6, False),
        ]
    else:
        tokens = max(1, a.batch or 1)
        native = a.framework == "native"
        repo_k = f"native-{a.model.split('/')[-1]}" if native else "vllm-xpu-kernels"
        dsl = "cpp" if on_host(a) else "sycl"
        rows = [
            ("gemm", "default_unquantized_gemm", repo_k if native else "vllm", dsl, 0.58, 0.95, False),
            ("attention", "paged_attention_decode", repo_k, dsl, 0.19, 0.18, True),
            ("norm", "rms_norm_kernel", repo_k, dsl, 0.08, 0.25, True),
            ("activation", "act_and_mul_kernel", repo_k, dsl, 0.05, 0.33, True),
            ("rope", "rotary_embedding_kernel", repo_k, dsl, 0.004, 0.5, False),
        ]
    out = []
    for i, (family, name, repo, dsl, share, eff, enabled) in enumerate(rows):
        hidden = 3072 if a.workload == "vision" else 4096
        dims = {"M": "var", "N": hidden * (6 if family == "gemm" else 1), "K": hidden}
        cost = {"gemm": ("(M*K + K*N + M*N)*2", "2*M*N*K"),
                "attention": ("(4*M*K)*2", "4*M*K*128"),
                "conv": ("(M*K*2 + K*K*27)*2", "2*M*K*K*27")}.get(family, ("(2*M*K)*2", "M*K*4"))
        out.append({"i": i, "family": family, "name": name, "repo": repo, "dsl": dsl, "share": share,
                    "eff": eff, "enabled": enabled, "dims": dims, "cost": cost, "tokens": tokens,
                    "wid": f"{family}/{sha(name)}"})
    return out


TOTAL_US = 4.2e6  # device (or, on a host, wall) time of one measured run
# X-Forge frontend/cli.py: the prompt a vision run, and the instruction an action run, uses
# when none is given
VISION_PROMPT = "A red fox standing in fresh snow at the edge of a pine forest, morning light"
ACTION_PROMPT = "Pick up the red cube and put it in the bowl"


def capture_json(a) -> dict:
    wls = []
    for o in ops(a):
        us = TOTAL_US * o["share"]
        sizes = {str(o["tokens"]): {"calls": 280.0, "device_us": round(us * 0.8, 3)},
                 str(o["tokens"] * 64): {"calls": 6.0, "device_us": round(us * 0.2, 3)}}
        wls.append({"workload_id": o["wid"], "family": o["family"], "dims": o["dims"],
                    "dtypes": ["bfloat16"], "layout": ["c"],
                    "attrs": {"compute": "bfloat16", "cost": {"bytes": o["cost"][0], "flops": o["cost"][1]}},
                    "var_axes": {"M": sizes}, "calls": 286, "device_us": round(us, 3),
                    "share": o["share"], "ops": [f"op-{o['i']:04d}"],
                    "naming": {"route": "library", "name": o["name"], "repo": o["repo"], "dsl": o["dsl"],
                               "via": "mock: named from the framework's dispatch table",
                               "tolerance": {"rtol": 0.016, "atol": 0.01}}})
    run = {"framework": a.framework, "framework_version": "mock-1.0",
           "model": {"name": a.model}, "device": device_info(a), "total_device_us": TOTAL_US,
           "runtime": runtime(a)}
    if on_host(a):
        run["host"] = {"window_us": TOTAL_US, "node_us": TOTAL_US * 0.97, "plain_us": TOTAL_US * 0.99,
                       "plain_us_why": None, "threads": 64, "placement": placement(), "windows": 5}
    return {"run": run, "ops": [], "workloads": wls, "schema": 1}


def placement() -> dict:
    """X-Forge core/topology.py ``placement``."""
    return {"cpus": "0-63", "cpu_count": 64, "smt_siblings": 0, "sockets": [0], "numa_nodes": {"0": "0-63"},
            "memory_nodes": "0", "memory_policy": "bind:0", "llc_bytes": 335544320,
            "thread_env": {"OMP_NUM_THREADS": "64"}}


def digest(path: Path) -> str:
    """X-Forge frontend/inmodel.py ``_digest``: how a measurement names its trial."""
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        h.update(str(f.relative_to(path) if path.is_dir() else f.name).encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def device_info(a) -> dict:
    if on_host(a):
        return {"type": "cpu", "torch": "2.14.0+cpu", "name": "Mock Xeon Platinum 8592+",
                "flags": ["avx512f", "amx_bf16", "amx_tile"], "placement": placement(), "threads": 64}
    return {"type": "xpu", "torch": "2.14.0+xpu", "name": "Mock Arc Pro B70"}


def runtime(a) -> dict:
    if a.workload == "vision":
        frames = a.frames
        if frames > 1 and (frames - 1) % 4:  # a latent layout that takes 4k+1 frames rounds up
            frames += 4 - (frames - 1) % 4
        return {"batch": a.batch or 1, "steps": a.steps or 28, "height": a.height, "width": a.width,
                "frames": frames, "input_images": sorted(str(Path(p).resolve()) for p in a.input_image) or None,
                "prompt": a.prompt or VISION_PROMPT, "negative_prompt": a.negative_prompt}
    if a.workload == "action":
        return {"batch": a.batch or 1, "steps": a.steps, "calls": a.calls, "prompt": a.prompt or ACTION_PROMPT,
                "input_images": sorted(str(Path(p).resolve()) for p in a.input_image) or None}
    return {"batch": a.batch or 1, "input_len": a.input_len or 512, "output_len": a.output_len or 32}


def calibration(device: str) -> dict:
    if device.split(":")[0] == "cpu":
        return {"device": {"type": "cpu", "name": "Mock Xeon Platinum 8592+", "placement": placement(),
                           "threads": 64, "flags": ["avx512f", "amx_bf16"]},
                "bandwidth_gbs": 241.0, "bandwidth_gbs_one_writer": 18.4, "bandwidth_dtype": "float32",
                "read_bytes": 1 << 30, "matmul_tflops": {"bfloat16": 38.2, "float32": 9.1},
                "unmeasured": {}, "not_requested": {"float8_e4m3fn": "measured on a host only with --dtypes"}}
    return {"device": {"type": "xpu", "name": "Mock Arc Pro B70"}, "bandwidth_gbs": 556.0,
            "bandwidth_dtype": "float32", "read_bytes": 1 << 30,
            "matmul_tflops": {"bfloat16": 98.4, "float16": 99.1, "float32": 12.6}, "unmeasured": {},
            "not_requested": {}}


# --- run stages -----------------------------------------------------------------------------

def stop(stage: str, why: str) -> int:
    print(f"run: stopped at {stage} ({why})", file=sys.stderr, flush=True)
    return 1


def stage_setup(a, rd: Path) -> int | None:
    if a.framework_python:
        return None
    if (rd / "setup" / "framework.json").is_file():
        say("run: framework environment from an earlier run, kept")
        return None
    s = Session(rd / "setup" / "session.log")
    s.text(f"Building {a.framework} for this device from {a.framework_source or 'its latest release'}.")
    pause()
    if fail_at("setup"):
        s.end("could not build the framework: the wheel needs a newer compiler", ok=False)
        return stop("setup", "no framework environment")
    s.tool("pip install -e .", "Successfully installed " + a.framework)
    src, _, ref = (a.framework_source or f"https://example.invalid/{a.framework}@v1.0").partition("@")
    write_json(rd / "setup" / "framework.json", {"version": "1.0.0", "source": src, "ref": ref or "main",
                                                 "commit": sha(src + ref, 40), "python": sys.executable})
    s.end("environment built")
    say(f"setup: {a.framework} built")
    return None


def stage_capture(a, rd: Path) -> int | None:
    if (rd / "capture.json").is_file():
        say("run: capture from an earlier attempt, kept")
        return None
    write_json(rd / "capture-request.json", runtime(a))
    s = Session(rd / "session.log")
    kb = "knowledge_base/frameworks/native" if a.framework == "native" else "none"
    say(f"capture: {a.framework}'s knowledge base: {kb}")
    s.text(f"Writing a launcher for {a.model} on {a.framework} ({a.workload}, device {a.device}).")
    pause()
    if fail_at("capture"):
        s.end("the launcher failed: out of device memory", ok=False)
        return stop("capture", "exit 1")
    s.tool("bash launcher/run.sh", "warm-up done; measured run done")
    raw = rd / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    write_json(raw / "meta.json", {"framework": a.framework, "framework_version": "mock-1.0",
                                   "model": a.model, "runtime": runtime(a), "device": device_info(a),
                                   "repeats": 3, "timing_s": [4.31, 4.22, 4.25]})
    if on_host(a):
        write_json(raw / "host_timeline.json", {"windows": 5, "window_us": TOTAL_US})
        write_json(raw / "host_kernels.json", {o["name"]: TOTAL_US * o["share"] for o in ops(a)})
    if a.workload == "vision":
        shutil.copy(ASSETS / ("output.mp4" if a.frames > 1 else "output.png"), raw)
    pause(0.5)
    write_json(rd / "capture.json", capture_json(a))
    s.end("captured")
    say(f"capture: {len(ops(a))} op workloads, {TOTAL_US / 1e3:.0f} ms of {'wall' if on_host(a) else 'device'} time")
    return None


def stage_patch(a, rd: Path) -> int | None:
    """X-Forge frontend/cli.py ``capture``: the framework lacks something the model needs
    (vLLM-Omni had no pipeline for three of ten models on a B70), so a patch agent adds it and
    ``patch check`` judges its output against the framework's own torch path, stage by stage."""
    work = rd / "patch-1"
    if (rd / "stack.json").is_file() or a.workload != "vision":
        return None
    say(f"capture: {a.framework} lacks op fused_rms_norm_3d (runs in plain torch on this device); a patch first")
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "request.json", {"unsupported": "op", "what": "fused_rms_norm_3d",
                                       "reason": "runs in plain torch on this device", "model": a.model,
                                       "workload": runtime(a)})
    s = Session(work / "session.log")
    s.text("Adding an XPU kernel for fused_rms_norm_3d to the framework's ops.")
    pause()
    if fail_at("patch"):
        s.end("the patch does not build", ok=False)
        return stop("patch", "the patch in patch-1 does not pass its check")
    write_json(work / "patched.json", {"what": "fused_rms_norm_3d", "files": ["vllm_omni/ops/norm.py"]})
    write_json(work / "patch.json", {"python": sys.executable, "repo": "vllm-omni", "build": None})
    write_json(work / "check-args.json", ["--batch", "1"])
    stages = [("prompt", "gate", "rel", "identical", None, "every run of both arms is byte-identical"),
              ("step1", "gate", "rel", "pass", 2.1e-4, "A vs B (0.00021) is within 0.001 (a convention, no float32 reference was given)"),
              ("latent", "guard", "rel", "pass", 3.4e-3, "A vs B (0.0034) is within 0.01 (a convention, no float32 reference was given)"),
              ("image", "report", "psnr", "warn" if a.frames > 1 else "pass", 38.6 if a.frames > 1 else 44.1,
               ("A vs B (38.6) is past 40 but not the hard limit 25 (a convention, no float32 reference was given)"
                if a.frames > 1 else "A vs B (44.1) is within 40 (a convention, no float32 reference was given)"))]
    write_json(work / "quality.json", {"verdict": "pass", "margin": 0.1, "stages": [
        {"stage": n, "role": r, "metric": m, "verdict": v, "why": why, "a": [], "b": [],
         **({"ab_worst": w} if w is not None else {})} for n, r, m, v, w, why in stages]})
    s.end("patched; check passed")
    write_json(rd / "stack.json", {"python": sys.executable, "patches": [str(work)]})
    return None


def stage_name(a, rd: Path) -> int | None:
    if (rd / "names.json").is_file():
        return None
    s = Session(rd / "name" / "session.log")
    s.text("Placing every op in its framework's source.")
    pause()
    if fail_at("name"):
        s.end("could not place the ops", ok=False)
        return stop("name", "exit 1")
    write_json(rd / "names.json", {o["wid"]: {"name": o["name"], "repo": o["repo"], "dsl": o["dsl"]} for o in ops(a)})
    s.end("named")
    return None


def stage_analyze(a, rd: Path) -> int | None:
    pause(0.5)
    if fail_at("analyze"):
        return stop("analyze", "exit 1")
    entries, decisions, kernels = [], {}, []
    chosen = [o for o in ops(a) if o["enabled"]][: a.top or 3]
    for o in ops(a):
        on = o in chosen
        reason = (f"{o['share'] * 100:.2f}% of device time; 286 calls; eff {o['eff']:.2f} of its bound" if on else
                  f"at roofline (eff {o['eff']:.2f} of the card's measured bound)" if o["eff"] > 0.9 else
                  "below --min-gain 0.50%")
        decisions[o["wid"]] = {"workload_id": o["wid"], "enabled": on, "share": o["share"], "eff": o["eff"],
                               "reason": reason, "calls": 286, "small": False}
        entries.append({"name": o["name"], "repo": o["repo"], "dsl": o["dsl"], "enabled": on,
                        "priority": round(o["share"] * (1 - o["eff"]), 6), "reason": reason,
                        "workloads": [o["wid"]], "target": "kernel"})
        entry = {"name": o["name"], "repo": o["repo"], "dsl": o["dsl"], "enabled": on,
                 "workload_ids": [o["wid"]], "priority": round(o["share"] * (1 - o["eff"]), 6),
                 "reason": reason}
        if on:
            entry.update(spec=f"specs/{o['name']}.yaml", variants=[f"bench-t{o['tokens']}"])
            write(rd / "specs" / f"{o['name']}.yaml",
                  f"name: {o['name']}\nvariants:\n  bench-t{o['tokens']}: {{M: {o['tokens']}}}\n")
        kernels.append(entry)
    analysis = {"run_id": "", "total_device_us": TOTAL_US,
                "options": {"top": a.top or 3, "min_gain": 0.005, "bound": "calibrated"},
                "entries": entries, "decisions": decisions}
    bounded = sum(o["share"] for o in ops(a))
    bound_us = sum(TOTAL_US * o["share"] * o["eff"] for o in ops(a))
    analysis["roofline"] = {"us": TOTAL_US, "of": "wall time, hook off" if on_host(a) else "device time",
                            "attributed_us": TOTAL_US * bounded, "bound_us": round(bound_us, 1),
                            "bounded_share": round(bounded, 4), "eff": round(bound_us / TOTAL_US, 3)}
    write_json(rd / "analysis.json", analysis)
    write(rd / "kernels.yaml", "kernels:\n" + "".join(f"- {json.dumps(k)}\n" for k in kernels))
    say(f"analyze: Model roofline: {TOTAL_US / 1e3:.0f} ms, bound {bound_us / 1e3:.0f} ms, "
        f"efficiency {bound_us / TOTAL_US * 100:.0f}%")
    return None


def stage_inputs(a, rd: Path) -> int | None:
    answer = rd / "inputs" / "inputs.json"
    if answer.is_file():
        return None
    s = Session(rd / "inputs" / "session.log")
    s.text("Choosing the inputs each kernel is benchmarked at.")
    pause()
    if fail_at("inputs"):
        s.end("no inputs", ok=False)
        return stop("inputs", "exit 1")
    write_json(answer, {"chosen": [o["name"] for o in ops(a) if o["enabled"]]})
    s.end("inputs chosen")
    manifest = rd / "kernels.yaml"
    manifest.write_text(manifest.read_text())  # rewritten with the answer, so newer than it
    return None


def manifest_kernels(rd: Path) -> list[dict]:
    out = []
    for line in (rd / "kernels.yaml").read_text().splitlines():
        if line.startswith("- "):
            out.append(json.loads(line[2:]))
    return out


SPEEDUPS = [1.0, 1.21, 1.47, 1.38]  # each trial's speedup; the best is kept


def trial_profiles(a, wsk: Path, k: str, tid: str, speedup: float) -> dict:
    d = wsk / "trials" / k / "profiles" / f"{tid}_{'perf' if on_host(a) else 'unitrace'}"
    d.mkdir(parents=True, exist_ok=True)
    if on_host(a):
        cycles = 1.0e9 / speedup
        lines = [{"event": "cycles", "counter-value": f"{cycles:.0f}", "unit": ""},
                 {"event": "instructions", "counter-value": f"{cycles * (1.1 + speedup / 2):.0f}", "unit": "",
                  "metric-value": f"{1.1 + speedup / 2:.2f}", "metric-unit": "insn per cycle"},
                 {"event": "cache-misses", "counter-value": f"{2.0e6 / speedup:.0f}", "unit": ""},
                 {"event": "cache-references", "counter-value": "4.1e7", "unit": ""},
                 {"event": "branch-misses", "counter-value": f"{1.2e6 / speedup:.0f}", "unit": ""},
                 {"event": "branches", "counter-value": "2.4e8", "unit": ""},
                 {"event": "topdown-be-bound", "counter-value": "0", "unit": "",
                  "metric-value": f"{48 / speedup:.1f}", "metric-unit": "%  tma_backend_bound"}]
        write(d / "stat.json", "".join(json.dumps(x) + "\n" for x in lines))
        write_json(d / "window.json", {"iterations": 200, "window_s": 10.0, "threads": 64})
        return {"perf stat": {"status": "collected", "attempts": 1, "artifacts_dir": str(d)}}
    write(d / "summary.txt", "\n".join([
        f"Sampled us/launch: {40.0 / speedup:.2f}",
        f"DRAM read: bytes/launch=2.1e7, GB/s={180 * speedup:.1f}",
        f"DRAM write: bytes/launch=4.0e6, GB/s={36 * speedup:.1f}",
        f"  XVE_ACTIVE[%]: {min(95, 41 * speedup):.1f}",
        f"  XVE_STALL[%]: {max(5, 52 / speedup):.1f}",
        "Active events: 18432",
        f"  SbidStall: {int(9000 / speedup)} events",
        f"  DistStall: {int(3000 / speedup)} events",
        "  InstrFetchStall: 410 events",
        "Spill Memory Per Thread: 0",
        "Register File Size Per Thread: 256", ""]))
    return {"ComputeBasic": {"status": "collected", "attempts": 1, "artifacts_dir": str(d)},
            "EuStallSampling": {"status": "collected", "attempts": 1, "artifacts_dir": str(d)}}


def optimize_kernel(a, rd: Path, entry: dict, index: int) -> dict:
    k, variant = entry["name"], entry["variants"][0]
    rel = f"workspaces/{Path(entry['spec']).stem}__{variant}"
    wsk, status = rd / rel, rd / f"{rel}.status.json"
    if status.is_file() and json.loads(status.read_text()).get("exit_code") == 0:
        say(f"optimize: {k} ran before, kept")
        return {"kernel": k, "variant": variant, "workspace": str(wsk), "outcome": "win", "kept": True}
    t0 = time.time()
    s = Session(wsk / "claude-session.log", model=f"mock-{k}")
    write(rd / f"{rel}.log", f"+ x-forge --name {k} --dsl {entry['dsl']} --device {a.device}\n")
    state_path = wsk / "trials" / k / "state.json"
    state = {"kernel_name": k, "pytorch_file": f"{k}.py", "baseline_type": "pytorch", "best_trial": None,
             "next_id": 0, "baseline_us": 40.0, "trials": {}}
    failing = fail_at("optimize") and index == 1
    for n, sp in enumerate(SPEEDUPS):
        pause(0.5)
        tid = f"t{n}"
        s.text(f"{tid}: {'baseline port' if n == 0 else 'tile the inner loop, vectorize the epilogue'}")
        trial = {"parent": f"t{n - 1}" if n else None, "file": f"{tid}.{'cpp' if entry['dsl'] == 'cpp' else 'py'}",
                 "strategy": f"mock strategy {n}", "correctness": "pass", "speedup": sp,
                 "baseline_us": 40.0, "triton_us": round(40.0 / sp, 3), "status": "completed",
                 "source": "measured", "sha256": sha(k + tid, 64),
                 "verdict": "INDISTINGUISHABLE" if abs(sp - 1) < 0.02 else "MEASURED",
                 "profiles": trial_profiles(a, wsk, k, tid, sp)}
        tfile = wsk / "trials" / k / trial["file"]
        write(tfile, f"// {k} {tid}: mock trial\n")
        state["trials"][tid] = trial
        state["next_id"] = n + 1
        state["best_trial"] = max(state["trials"], key=lambda t: state["trials"][t]["speedup"])
        write_json(state_path, state)
        if on_host(a) and a.framework == "native":
            # X-Forge frontend/inmodel.py ``measure``: built into the engine, timed on its own
            where = wsk / ".inmodel" / sha(k + tid, 16)
            write(where / "trial.digest", digest(tfile))
            if n == 3 and index == 0:
                res = {"correctness": False, "verdict": "BUILD_FAILED", "why": "build.sh exited 2",
                       "log": "src/kernels/cpu/rms_norm.cpp:41: error: 'vld' was not declared in this scope"}
            else:
                ratios = [round(sp * f, 4) for f in (0.97, 0.99, 1.0, 1.01, 1.03)] if n else [0.99, 1.0, 1.01]
                res = {"correctness": True, "same": n == 0, "rounds": 10, "iters": 200, "warmup": 200,
                       "variants": {entry["variants"][0]: {"baseline_us": 40.0, "trial_us": round(40.0 / sp, 3),
                                                           "ratios": ratios}}}
            write_json(where / "result.json", res)
        if failing:
            break
    best = state["trials"][state["best_trial"]]
    ok = not failing
    s.end(f"best {state['best_trial']}: {best['speedup']}x" if ok else "stopped: the benchmark hung", ok=ok)
    write_json(status, {"exit_code": 0 if ok else 1, "seconds": round(time.time() - t0, 1),
                        "command": f"x-forge --name {k}"})
    if ok and entry["repo"]:
        write(wsk / "output" / f"{k}.patch", f"--- a/{k}.cpp\n+++ b/{k}.cpp\n@@ mock @@\n-old\n+new\n")
    return {"kernel": k, "variant": variant, "workspace": str(wsk), "exit_code": 0 if ok else 1,
            "outcome": "win" if ok else "error", "speedup": best["speedup"] if ok else None,
            "trial": state["best_trial"], "patches": [f"output/{k}.patch"] if ok else [],
            "mergeable": ok, "result": f"{best['speedup']}x on {variant}" if ok else None}


def stage_optimize(a, rd: Path) -> list[dict]:
    rows = []
    for i, entry in enumerate(k for k in manifest_kernels(rd) if k.get("enabled")):
        rows.append(optimize_kernel(a, rd, entry, i))
    return rows


def stage_collect(a, rd: Path, rows: list[dict]) -> int | None:
    pause(0.5)
    if fail_at("collect"):
        return stop("collect", "exit 1")
    old = {}
    if (rd / "results" / "summary.json").is_file():
        old = {(r["kernel"], r["variant"]): r for r in json.loads((rd / "results" / "summary.json").read_text())}
    rows = [old.get((r["kernel"], r["variant"]), r) if r.get("kept") else r for r in rows]
    write_json(rd / "results" / "summary.json", rows)
    lines = ["# Results", "",
             f"Model roofline: {TOTAL_US / 1e3:.0f} ms ({'wall time, hook off' if on_host(a) else 'device time'})", "",
             "| kernel | variant | outcome | speedup | trial | mergeable | patches |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['kernel']}` | {r['variant']} | {r['outcome']} | {r.get('speedup') or '-'} | "
                     f"{r.get('trial') or '-'} | {'yes' if r.get('mergeable') else 'no'} | "
                     f"{', '.join(r.get('patches') or []) or '-'} |")
    write(rd / "results" / "SUMMARY.md", "\n".join(lines) + "\n")
    say(f"collect: {sum(1 for r in rows if r['outcome'] == 'win')} of {len(rows)} kernels won")
    return None


def stage_fuse(a, rd: Path) -> int | None:
    s = Session(rd / "fuse" / "session.log")
    s.text("Looking for chains of ops to fuse into one kernel.")
    pause()
    if fail_at("fuse"):
        s.end("no fusion built", ok=False)
        return stop("fuse", "exit 1")
    write(rd / "fuse" / "kernels.yaml", "kernels: []\n")
    write(rd / "fuse" / "results" / "SUMMARY.md", "# Fusions\n\nNo chain worth fusing in this run.\n")
    s.end("no chain worth fusing")
    return None


def stage_prove(a, rd: Path) -> int | None:
    s = Session(rd / "prove" / "session.log")
    s.text("Building the stack with the winning patches; capturing both arms in ABBA order.")
    pause()
    if fail_at("prove"):
        s.end("the patched build failed", ok=False)
        return stop("prove", "exit 1")
    for arm, asset in (("A-r1", "output"), ("B-r1", "output-b")):  # X-Forge prove.py: <arm>-r<capture>, from 1
        raw = rd / "prove" / arm / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        if a.workload == "vision":
            src = ASSETS / (f"{asset}.mp4" if a.frames > 1 else "output.png")
            shutil.copy(src, raw / ("output.mp4" if a.frames > 1 else "output.png"))
    tokens = ""
    if a.workload != "vision" and on_host(a) and a.framework == "native":
        # a patched framework (native is one): its output scored again on arm B
        rec = {"pass": True, "worst": 0.0123, "reference": "the float32 module",
               "steps": {"worst": {"block": "decoder", "layer": 17, "step": 3, "rel_err": 0.00412}}}
        write_json(rd / "prove" / "tokens-B.json", rec)
        tokens = (f"; tokens on arm B pass their check again (worst per sequence {rec['worst']} nat); worst step "
                  "against the reference decoder.17.3 (relative error 0.00412)")
    speed = 1.083
    us_a, us_b = TOTAL_US, round(TOTAL_US / speed, 1)
    write(rd / "prove" / "compare.md", f"# A against B\n\n| workload | A us | B us |\n|---|---|---|\n| all | {us_a} | {us_b} |\n")
    with open(rd / "results" / "SUMMARY.md", "a") as f:
        f.write(f"\n## In model\n\n1 patch(es), 3 captures per arm: total {us_a} -> {us_b} us device time, "
                f"x{speed}; per workload: `prove/compare.md`{tokens}\n")
    s.end(f"in model: {speed:.3f}x")
    return None


def collect_outputs(rd: Path) -> None:
    """X-Forge ``frontend/cli.py`` ``_collect_outputs``: the same places, the same names."""
    out, seen = rd / "outputs", set()
    places = [rd, rd / "raw", *sorted(rd.glob("prove/*")), *sorted(rd.glob("prove/*/raw")),
              *sorted(rd.glob("results/*/output"))]
    for place in places:
        if not place.is_dir():
            continue
        for src in sorted(place.iterdir()):
            if src.suffix.lower() not in {".png", ".jpg", ".jpeg", ".mp4", ".wav"}:
                continue
            if not src.is_file() or src.stat().st_size < 1024:
                continue
            prefix = "" if place == rd else f"{place.parent.name}-{place.name}-"
            name = (prefix + src.name).replace(f"{rd.name}-", "")
            if name in seen:
                continue
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / name)
            seen.add(name)
    if seen:
        say(f"run: {len(seen)} generated output(s) in {out} -- look at these before using any patch from this run")


def cmd_run(a) -> int:
    rd = Path(a.output).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    for stage in (stage_setup, stage_patch, stage_capture, stage_name, stage_analyze):
        if (code := stage(a, rd)) is not None:
            return code
    if a.analyze_only:
        say("run: stopped after the manifest, as asked (--analyze-only)")
        return 0
    if (code := stage_inputs(a, rd)) is not None:
        return code
    rows = stage_optimize(a, rd)
    if (code := stage_collect(a, rd, rows)) is not None:
        return code
    if a.fuse and (code := stage_fuse(a, rd)) is not None:
        return code
    if a.prove and (code := stage_prove(a, rd)) is not None:
        return code
    collect_outputs(rd)
    return 1 if any(r.get("exit_code") for r in rows) and fail_at("optimize") else 0


def cmd_optimize(a) -> int:
    rd = Path(a.manifest).resolve().parent
    rows = stage_optimize(a, rd)
    if (code := stage_collect(a, rd, rows)) is not None:
        return code
    collect_outputs(rd)
    return 1 if fail_at("optimize") else 0


def cmd_calibrate(a) -> int:
    pause(0.5)
    if fail_at("calibrate"):
        print("calibrate: torch sees no device", file=sys.stderr)
        return 1
    rec = calibration(a.device or os.environ.get("X_FORGE_DEVICE") or "xpu")
    if a.output:
        path = Path(a.output)
    else:
        cache = Path(os.environ.get("X_FORGE_CACHE") or Path.home() / ".cache" / "x_forge") / "calibration"
        name = rec["device"]["name"].replace(" ", "_")
        tag = json.dumps(rec["device"].get("placement") or "", sort_keys=True) if "placement" in rec["device"] else ""
        path = cache / (f"{name}_{hashlib.sha256(tag.encode()).hexdigest()[:12]}.json" if tag else f"{name}.json")
    write_json(path, rec)
    say(f"calibrate: {rec['bandwidth_gbs']} GB/s, matmul {rec['matmul_tflops']} TFLOP/s -> {path}")
    return 0


def cmd_kernel(a) -> int:
    """Kernel mode: one kernel's trials, as ``x-forge --name K --workspace W`` writes them."""
    ws = Path(a.workspace).resolve()
    k = a.name or "kernel"
    s = Session(ws / "claude-session.log", model=f"mock-{k}")
    state = {"kernel_name": k, "pytorch_file": a.input or f"{k}.py", "baseline_type": "pytorch",
             "best_trial": None, "next_id": 0, "baseline_us": 40.0, "trials": {}}
    if on_host(a):
        say("TIMER: host_forward_after_untimed_reset")
        say("PLACEMENT: " + json.dumps(placement()))
    for n, sp in enumerate(SPEEDUPS):
        pause(0.5)
        tid = f"t{n}"
        s.text(f"{tid}: mock strategy {n}")
        state["trials"][tid] = {"parent": f"t{n - 1}" if n else None, "file": f"{tid}.py",
                                "strategy": f"mock strategy {n}", "correctness": "pass", "speedup": sp,
                                "baseline_us": 40.0, "triton_us": round(40.0 / sp, 3), "status": "completed",
                                "verdict": "INDISTINGUISHABLE" if abs(sp - 1) < 0.02 else "FASTER",
                                "profiles": trial_profiles(a, ws, k, tid, sp)}
        write(ws / "trials" / k / f"{tid}.py", f"# {k} {tid}: mock trial\n")
        state["next_id"] = n + 1
        state["best_trial"] = max(state["trials"], key=lambda t: state["trials"][t]["speedup"])
        write_json(ws / "trials" / k / "state.json", state)
        if fail_at("kernel"):
            s.end("the benchmark hung", ok=False)
            return 1
    s.end(f"best {state['best_trial']}")
    return 0


# --- the command line -----------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    """Only what the mock needs to decide what to write; X-Forge's parser does the checking."""
    p = argparse.ArgumentParser(prog="mock x-forge", allow_abbrev=False)
    p.add_argument("-o", "--output")
    p.add_argument("--framework", default="vllm")
    p.add_argument("--model", default="mock/model")
    p.add_argument("--framework-python")
    p.add_argument("--framework-source")
    p.add_argument("--workload", default="text")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int)
    p.add_argument("--input-len", type=int)
    p.add_argument("--output-len", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--calls", type=int, default=8)
    p.add_argument("--input-image", action="append", default=[])
    p.add_argument("--prompt")
    p.add_argument("--negative-prompt")
    p.add_argument("--top", type=int)
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--fuse", action="store_true")
    p.add_argument("--prove", action="store_true")
    # kernel mode
    p.add_argument("--workspace")
    p.add_argument("--name")
    p.add_argument("--dsl")
    p.add_argument("--input")
    return p


def validate(argv: list[str]) -> int | None:
    py, src = os.environ.get("MOCK_FORGE_PYTHON"), os.environ.get("MOCK_FORGE_SRC")
    if not (py and src):
        return None
    env = {**os.environ, "PYTHONPATH": src}
    res = subprocess.run([py, str(HERE / "validate.py"), *argv], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        return res.returncode
    say("mock: the command line passed X-Forge's own parser and checks")
    return None


def main(argv: list[str]) -> int:
    if any(k.startswith("XE_FORGE_") for k in os.environ):  # as X-Forge's load_env
        old = sorted(k for k in os.environ if k.startswith("XE_FORGE_"))
        raise SystemExit("x-forge: environment variables were renamed: " +
                         ", ".join(f"{k} -> X_FORGE_{k[9:]}" for k in old))
    if (code := validate(argv)) is not None:
        return code
    command = argv[0] if argv and argv[0] in ("run", "optimize", "calibrate") else "kernel"
    rest = argv[1:] if command != "kernel" else argv
    if command == "optimize":
        a, _ = parser().parse_known_args(rest[1:])
        a.manifest = rest[0]
    else:
        a, _ = parser().parse_known_args(rest)
    a.device = a.device or os.environ.get("X_FORGE_DEVICE") or "xpu"
    say(f"mock x-forge {command}: device {a.device}, workload {a.workload}")
    return {"run": cmd_run, "optimize": cmd_optimize, "calibrate": cmd_calibrate, "kernel": cmd_kernel}[command](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
