"""Where a run's ops sit against the card: a roofline, from what X-Forge already recorded.

- **Model ops** (the run page): every workload of the capture that has a cost model
  (``attrs.cost``: bytes and FLOPs as formulas over its dims), at each size it ran
  (``var_axes``), placed by arithmetic intensity (FLOP/byte) and achieved throughput, against
  the card's measured roofs (the calibration ``xe-forge run`` was given: DRAM GB/s and matmul
  TFLOP/s per dtype). ``analysis.json`` adds each op's efficiency against its bound and
  whether it was chosen for optimization.
- **Trials** (a kernel's panel): the unitrace profiles X-Forge collected per trial
  (``trials/<k>/profiles/*/summary.txt``): ComputeBasic counters (DRAM GB/s, XVE active and
  stall, occupancy, ALU use) and EU stall sampling (where the stalled samples went).

Read only; nothing of X-Forge is imported. The formula evaluator accepts what X-Forge's
own (``frontend/formula.py``) does: numbers, dims, arithmetic, comparisons, ``a if c else b``,
``min`` and ``max``.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from pathlib import Path

from .store import read_json

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow,
        ast.Mod: operator.mod}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.Eq: operator.eq, ast.NotEq: operator.ne}
_FUNCS = {"min": min, "max": max}


def evaluate(expr: str, names: dict[str, float]) -> float | None:
    """``expr`` over ``names``; None when it names something unknown or uses anything else."""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError:
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.Name):
            v = names.get(n.id)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise KeyError(n.id)
            return v
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
            return _CMP[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS
                and n.args and not n.keywords):
            return _FUNCS[n.func.id](*(ev(a) for a in n.args))
        raise ValueError(type(n).__name__)

    try:
        v = ev(tree)
    except (KeyError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _capture(ws: Path) -> dict:
    for p in (ws / "rows" / "capture.json", ws / "capture.json"):  # the merge holds every row
        if p.is_file():
            try:
                return json.loads(p.read_text())
            except (OSError, ValueError):
                return {}
    return {}


def calibration_of(run_dir: Path, settings) -> Path | None:
    """The calibration ``xe-forge run`` was given for this run: the job's own, its framework's,
    else the one the UI measured for its target (``launch.command._calibration_lines``). A job
    records the file it used in its attempt; the newest attempt's record wins."""
    for rec in sorted((run_dir / "attempts").glob("*/calibration"), reverse=True):
        try:
            used = rec.read_text().strip()
        except OSError:
            continue
        if used:
            return Path(used).expanduser()
    job = read_json(run_dir / "job.json")
    spec = job.get("spec") or {}
    fw = settings.frameworks.get(spec.get("framework") or "")
    given = spec.get("calibration") or (fw.calibration if fw else None)
    if given:
        return Path(given).expanduser()
    return settings.cache_path / "calibration" / f"ui-{spec.get('target') or job.get('target') or 'default'}.json"


def card(calibration: Path | None) -> dict | None:
    c = read_json(calibration) if calibration and calibration.is_file() else {}
    if not c.get("bandwidth_gbs"):
        return None
    dev = c.get("device") or {}
    out = {"name": dev.get("name"), "bandwidth_gbs": c["bandwidth_gbs"],
           "matmul_tflops": c.get("matmul_tflops") or {}, "source": str(calibration)}
    if dev.get("type") == "cpu":  # a host: what the roofs were measured on
        p = dev.get("placement") or {}
        out["host"] = {"threads": dev.get("threads"), "cpus": p.get("cpus"), "cpu_count": p.get("cpu_count"),
                       "sockets": len(p.get("sockets") or []) or None,
                       "numa_nodes": len(p.get("numa_nodes") or {}) or None, "llc_bytes": p.get("llc_bytes"),
                       "memory_policy": p.get("memory_policy"),
                       "bandwidth_gbs_one_writer": c.get("bandwidth_gbs_one_writer"),
                       "bandwidth_dtype": c.get("bandwidth_dtype"),
                       "not_requested": sorted(c.get("not_requested") or {})}
    return out


def model(ws: Path, calibration: Path | None, speedups: dict[str, float] | None = None) -> dict:
    """Every costed op of the run, at each size it ran, with the card's roofs.

    ``speedups`` (kernel name: its best correct speedup) places a chosen op where its
    optimized kernel lands: the same bytes and FLOPs, so the same intensity, done in
    ``1/speedup`` of the time. X-Forge scores a kernel over its spec's weighted shapes, not
    per size, so every size of the op moves by that one factor: an estimate, and said so."""
    speedups = speedups or {}
    cap = _capture(ws)
    analysis = read_json(ws / "analysis.json")
    decisions = analysis.get("decisions") or {}
    chosen: dict[str, str] = {}
    for e in analysis.get("entries") or []:
        if e.get("enabled"):
            for w in e.get("workloads") or []:
                chosen[w] = e.get("name")
    total = float(analysis.get("total_device_us") or (cap.get("run") or {}).get("total_device_us") or 0)
    points, uncosted, uncosted_share = [], 0, 0.0
    for wl in cap.get("workloads") or []:
        cost = (wl.get("attrs") or {}).get("cost") or {}
        wid = wl.get("workload_id")
        d = decisions.get(wid) or {}
        name = (wl.get("naming") or {}).get("name") or wid
        if not isinstance(cost.get("bytes"), str):
            uncosted += 1
            uncosted_share += float(wl.get("share") or 0)
            continue
        base = {k: v for k, v in (wl.get("dims") or {}).items() if isinstance(v, (int, float))}
        axes = wl.get("var_axes") or {}
        sizes = [(None, {"calls": wl.get("calls"), "device_us": wl.get("device_us")})] if not axes else [
            ((axis, value), at) for axis, by in axes.items() for value, at in by.items()]
        compute = (wl.get("attrs") or {}).get("compute") or next(iter(wl.get("dtypes") or []), None)
        for size, at in sizes:
            calls, us = float(at.get("calls") or 0), float(at.get("device_us") or 0)
            if calls <= 0 or us <= 0:
                continue
            names = dict(base)
            if size:
                try:
                    names[size[0]] = float(size[1])
                except ValueError:
                    continue
            names.update({k: v for k, v in (at.get("with") or {}).items() if isinstance(v, (int, float))})
            if size:  # the other dims that vary with it and are not given: the same token count
                for k, v in (wl.get("dims") or {}).items():
                    if v == "var" and k not in names:
                        names[k] = names[size[0]]
            nbytes = evaluate(cost["bytes"], names)
            flops = evaluate(cost.get("flops") or "0", names) or 0.0
            if not nbytes or nbytes <= 0:
                continue
            per_call = us / calls * 1e-6
            points.append({
                "workload_id": wid, "name": name, "family": wl.get("family"),
                "size": f"{size[0]}={size[1]}" if size else None, "dtype": compute,
                "calls": round(calls, 2), "us_per_call": round(us / calls, 3),
                "share": round(us / total, 5) if total else None,
                "bytes": nbytes, "flops": flops,
                "intensity": flops / nbytes if flops else None,
                "gbs": nbytes / per_call / 1e9, "tflops": flops / per_call / 1e12 if flops else 0.0,
                "eff": d.get("eff"), "chosen": wid in chosen, "kernel": chosen.get(wid),
                "reason": d.get("reason"),
            })
            sp = speedups.get(chosen.get(wid) or "")
            if isinstance(sp, (int, float)) and sp > 0:
                points[-1].update(speedup=sp, opt_us_per_call=round(us / calls / sp, 3),
                                  opt_gbs=points[-1]["gbs"] * sp, opt_tflops=points[-1]["tflops"] * sp)
    points.sort(key=lambda p: -(p["share"] or 0))
    return {"card": card(calibration), "points": points, "uncosted_ops": uncosted,
            "xforge": analysis.get("roofline") or None,  # X-Forge's own line (SUMMARY.md's first)
            "uncosted_share": round(uncosted_share, 4), "total_device_us": total or None}


_NUM = r"([-+0-9.eE]+)"


def _summary(text: str) -> dict:
    """The counters and stall shares one unitrace ``summary.txt`` reports."""
    out: dict = {"counters": {}, "stalls": {}}
    if m := re.search(r"Sampled us/launch:\s*" + _NUM, text):
        out["us_per_launch"] = float(m.group(1))
    for kind in ("read", "write"):
        if m := re.search(rf"DRAM {kind}: bytes/launch={_NUM}, GB/s={_NUM}", text):
            out[f"dram_{kind}_gbs"] = float(m.group(2))
            out[f"dram_{kind}_bytes"] = float(m.group(1))
    for m in re.finditer(r"^\s*([A-Z0-9_]+)\[%\]:\s*" + _NUM, text, re.M):
        out["counters"][m.group(1)] = float(m.group(2))
    if m := re.search(r"Active events:\s*(\d+)", text):
        out["active_events"] = int(m.group(1))
    for m in re.finditer(r"^\s*([A-Za-z]+Stall):\s*(\d+) events", text, re.M):
        out["stalls"][m.group(1)] = int(m.group(2))
    if m := re.search(r"Spill Memory Per Thread:\s*(\d+)", text):
        out["spill_bytes"] = int(m.group(1))
    if m := re.search(r"Register File Size Per Thread:\s*(\d+)", text):
        out["grf"] = int(m.group(1))
    return out


def _number(v) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def perf_stat(d: Path) -> dict:
    """A ``perf stat -j`` profile (X-Forge's "perf stat" group: ``stat.json``, one JSON record per
    line, and ``window.json``): every counter and metric as perf named it, plus instructions per
    cycle and the cache- and branch-miss rates when perf counted what they need."""
    counters: dict[str, float] = {}
    metrics: dict[str, dict] = {}
    unmeasured: dict[str, str] = {}
    for line in (d / "stat.json").read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or not row.get("event"):
            continue
        name, value = str(row["event"]), row.get("counter-value")
        if isinstance(value, str) and value.startswith("<"):
            unmeasured[name] = value  # perf's own "<not counted>" / "<not supported>"
            continue
        if (n := _number(value)) is not None:
            counters[name.split(":")[0]] = n
        if row.get("metric-unit") and (m := _number(row.get("metric-value"))) is not None:
            # perf writes a derived metric's unit and name together ("%  tma_backend_bound"),
            # or a ratio's description alone ("insn per cycle")
            unit, _, rest = str(row["metric-unit"]).strip().partition(" ")
            label, unit = (rest.strip(), unit) if unit == "%" and rest.strip() else (str(row["metric-unit"]).strip(), "")
            metrics[label if label != "%" else name] = {"value": m, "unit": unit or ("%" if label == "%" else ""),
                                                        "event": name}

    def ratio(a: str, b: str) -> float | None:
        return counters[a] / counters[b] if counters.get(a) is not None and counters.get(b) else None

    window = read_json(d / "window.json") if (d / "window.json").is_file() else {}
    return {"counters": counters, "metrics": metrics, "unmeasured": unmeasured, "window": window or None,
            "ipc": ratio("instructions", "cycles"), "cache_miss_rate": ratio("cache-misses", "cache-references"),
            "branch_miss_rate": ratio("branch-misses", "branches")}


def perf_record(d: Path, top: int = 8) -> list[dict]:
    """The hottest symbols of a ``perf record`` profile (``report.stdout``, X-Forge's
    ``perf report --stdio -t '|'``): overhead, shared object, symbol."""
    try:
        text = (d / "report.stdout").read_text(errors="replace")
    except OSError:
        return []
    header, rows = None, []
    for line in text.splitlines():
        if line.startswith("# Samples:"):
            if rows:
                break  # the first event's section is enough
            header = None
        elif line.startswith("#") and "|" in line:
            header = [c.strip() for c in line.lstrip("#").split("|")]
        elif header and "|" in line and not line.startswith("#"):
            row = {k: v.strip() for k, v in zip(header, line.split("|")) if k}
            if str(row.get("Overhead", "")).endswith("%"):
                rows.append({"overhead": _number(row["Overhead"].rstrip("%")),
                             "dso": row.get("Shared Object"), "symbol": row.get("Symbol")})
    return sorted(rows, key=lambda r: -(r["overhead"] or 0))[:top]


def trials(ws: Path) -> list[dict]:
    """Each trial's profiles, merged, in trial order: on a GPU unitrace's (counters from
    ComputeBasic, stalls from EU stall sampling), on a CPU perf's ("perf stat" counters and
    metrics, "perf record" hot symbols). A profile directory outside the workspace is not read."""
    out, root = [], ws.resolve()
    for state_path in sorted(ws.glob("trials*/*/state.json")):
        state = read_json(state_path)
        for tid, t in (state.get("trials") or {}).items():
            merged: dict = {"trial": tid, "speedup": t.get("speedup"), "correctness": t.get("correctness"),
                            "verdict": t.get("verdict"),
                            "us": t.get("triton_us"), "baseline_us": t.get("baseline_us"),
                            "counters": {}, "stalls": {}, "groups": []}
            for group, prof in (t.get("profiles") or {}).items():
                d = Path(str((prof or {}).get("artifacts_dir") or "")).resolve()
                if (prof or {}).get("status") != "collected" or not d.is_relative_to(root):
                    continue
                if group == "perf stat" and (d / "stat.json").is_file():
                    merged["groups"].append(group)
                    merged["perf"] = perf_stat(d)
                elif group == "perf record" and (d / "report.stdout").is_file():
                    merged["groups"].append(group)
                    merged["hot"] = perf_record(d)
                elif (d / "summary.txt").is_file():
                    s = _summary((d / "summary.txt").read_text(errors="replace"))
                    merged["groups"].append(group)
                    merged["counters"].update(s.pop("counters"))
                    merged["stalls"].update(s.pop("stalls"))
                    merged.update({k: v for k, v in s.items() if v is not None})
            if merged["groups"]:
                out.append(merged)
    order = lambda r: int(re.sub(r"\D", "", r["trial"]) or 0)  # noqa: E731
    return sorted(out, key=order)
