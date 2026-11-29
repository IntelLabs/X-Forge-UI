"""FastAPI app: the JSON API under /api and the built SPA at /."""

from __future__ import annotations

import hashlib
import json
import hmac
import os
import re
import shutil
import subprocess
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import HTTPConnection
from starlette.responses import PlainTextResponse

from . import catalog, config, detect, events, hf, launch, precision, runs, sizing
from . import spec as specmod
from . import templates as tpl
from .launch import JobSpec, slurm

STATIC_DIR = Path(__file__).parent / "static"


class Guard:
    """Refuse other Host headers (DNS rebinding) and API calls without this start's token."""

    def __init__(self, app, token: str | None, allowed_hosts: set[str] | None, cookie: str):
        self.app, self.token, self.allowed_hosts, self.cookie = app, token, allowed_hosts, cookie

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            conn = HTTPConnection(scope)
            host = conn.headers.get("host", "").rsplit(":", 1)[0]
            refused = None
            if self.allowed_hosts is not None and host not in self.allowed_hosts:
                refused = PlainTextResponse("host not allowed", status_code=403)
            elif self.token and conn.url.path.startswith("/api/") and conn.url.path != "/api/login":
                got = conn.cookies.get(self.cookie, "")
                if not hmac.compare_digest(got.encode(), self.token.encode()):
                    refused = PlainTextResponse("not signed in", status_code=401)
            if refused is not None:
                await refused(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _forge_constant(s, name: str) -> str | None:
    """A string constant of X-Forge's frontend CLI (ACTION_PROMPT), read from its source."""
    try:
        text = (config.forge_src(s.root) / "frontend" / "cli.py").read_text()
    except OSError:
        return None
    m = re.search(rf'^{name}\s*=\s*"([^"\n]*)"', text, re.M)
    return m.group(1) if m else None


def create_app(
    settings: config.Settings,
    token: str | None = None,
    allowed_hosts: set[str] | None = None,
    cookie: str = "xf_ui",
) -> FastAPI:
    app = FastAPI(title="X-Forge UI", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.add_middleware(Guard, token=token, allowed_hosts=allowed_hosts, cookie=cookie)

    app_token = token

    def S() -> config.Settings:
        return app.state.settings

    def run_dir(run_id: str) -> Path:
        try:
            return runs.decode_id(run_id, S())
        except KeyError:
            raise HTTPException(404, "no such run") from None

    def all_runs() -> list[dict]:
        active = slurm.active_jobs() if slurm.available() else {}
        out = [runs.summarize(d, S(), active) for d in runs.discover(S())]
        return sorted(out, key=lambda r: r["updated"], reverse=True)

    # ------------------------------------------------------------------ sign-in
    @app.get("/api/login", include_in_schema=False)
    def login(token: str = ""):
        if not app_token or not hmac.compare_digest(token.encode(), app_token.encode()):
            raise HTTPException(401, "this link is not valid for this start of the UI")
        res = RedirectResponse("/", status_code=303)
        res.set_cookie(cookie, app_token, httponly=True, samesite="strict")
        return res

    # ------------------------------------------------------------------ system
    @app.get("/api/system")
    def system():
        s = S()
        py = s.python_bin()
        local = next((t for t in s.targets.values() if t.scheduler == "none"), None)
        return {
            "xe_forge_root": str(s.root),
            "xe_forge_root_ok": launch.checkout_state(s.root)[0],
            "xe_forge_root_detail": launch.checkout_state(s.root)[1],
            "python": py,
            "python_ok": bool(shutil.which(py) or Path(py).is_file()) or detect.forge_needs_install(s),
            "slurm": slurm.available(),
            "partitions": slurm.partitions() if slurm.available() else [],
            "kernel_repos": s.kernel_repos,
            "kernel_repos_dir": s.kernel_repos_dir,
            "local_devices": local.devices if local else [],
            "targets": s.to_dict()["targets"],
            "frameworks": s.to_dict()["frameworks"],
            "framework_status": detect.status(s),
            "defaults": s.to_dict()["defaults"],
            "runs_dir": str(s.runs_path),
            # what this X-Forge checkout's run accepts, read from its source
            "forge": {"flags": {f: launch.forge_takes(s, f) for f in ("--rows", "--precision", "--quantization", "--kv-cache", "--workload",
                                                                  "--prompt", "--negative-prompt", "--calls", "--state", "--frames", "--height", "--input-image",
                                                                  "--framework-note", "--framework-source")},
                      "action_prompt": _forge_constant(s, "ACTION_PROMPT"),
                      "vision_prompt": _forge_constant(s, "VISION_PROMPT"),
                      "dtypes": sorted(precision.forge_dtypes(s.root) or [])},
            "user": os.environ.get("USER", ""),
        }

    @app.get("/api/system/xe-forge-help")
    def xe_forge_help():
        """``x-forge --help`` as the configured interpreter sees it (flag drift check)."""
        try:
            res = subprocess.run([S().python_bin(), "-m", f"{config.FORGE_PKG}.cli", "--help"],
                                 capture_output=True, text=True, timeout=60, cwd=S().root)
        except (OSError, subprocess.SubprocessError) as e:
            raise HTTPException(500, str(e)) from e
        return {"returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr[-4000:]}

    def _session_file(run_id: str, log: str | None) -> Path:
        try:
            return runs.session_path(run_dir(run_id), log)
        except KeyError:
            raise HTTPException(404, "no such log") from None

    # ------------------------------------------------------------------ kernels & runs
    @app.get("/api/kernels")
    def kernels():
        return catalog.build(S(), all_runs())

    @app.get("/api/runs")
    def list_runs(kernel: str | None = None):
        rs = all_runs()
        if kernel:
            rs = [r for r in rs if kernel in (r["kernels"] or [r["name"]])]
        return rs

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        return runs.detail(run_dir(run_id), S())

    @app.get("/api/runs/{run_id}/session")
    def session(run_id: str, offset: int = 0, log: str | None = None):
        evs, off = runs.read_session(_session_file(run_id, log), offset)
        return {"events": evs, "offset": off}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(
        run_id: str, session_offset: int = 0, stdout_offset: int = 0, log: str | None = None
    ):
        d = run_dir(run_id)
        _session_file(run_id, log)  # refuse a bad path now, not inside the stream
        return StreamingResponse(
            events.stream(d, S(), session_offset, stdout_offset, log),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{run_id}/source")
    def source(run_id: str, kernel: str, trial: str | None = None, workspace: str | None = None):
        try:
            return runs.trial_source(run_dir(run_id), kernel, trial, workspace)
        except KeyError as e:
            raise HTTPException(404, f"not found: {e}") from None

    @app.get("/api/runs/{run_id}/kernel")
    def run_kernel(run_id: str, workspace: str = Query(...)):
        from . import kernel_view

        from . import roofline

        d = run_dir(run_id)
        try:
            return kernel_view.kernel(d, runs.workspace_of(d), workspace, roofline.calibration_of(d, S()))
        except KeyError:
            raise HTTPException(404, "no such kernel workspace") from None

    @app.get("/api/runs/{run_id}/roofline")
    def run_roofline(run_id: str):
        from . import roofline

        d = run_dir(run_id)
        ws = runs.workspace_of(d)
        return roofline.model(ws, roofline.calibration_of(d, S()), runs.kernel_speedups(ws))

    @app.get("/api/runs/{run_id}/file")
    def run_file(run_id: str, path: str = Query(...), download: bool = False):
        d = run_dir(run_id)
        try:
            p = runs.safe_file(d, path)
        except KeyError:
            raise HTTPException(404, "no such file") from None
        if download:
            return FileResponse(p, filename=p.name)
        return {"name": p.name, "text": p.read_text(errors="replace")[: 2 << 20]}

    @app.post("/api/runs/{run_id}/review")
    def run_review(run_id: str, body: dict = Body(...)):
        """A person's verdict on what an image or video run generated: acceptable or not, with
        a note. Saved in the run (review.json); it warns, it never blocks anything."""
        d = run_dir(run_id)
        verdict = str(body.get("verdict") or "")
        if verdict not in ("acceptable", "not acceptable", ""):
            raise HTTPException(400, "verdict: acceptable, not acceptable, or empty to clear it")
        f = d / "review.json"
        if not verdict:
            f.unlink(missing_ok=True)
            return {"review": None}
        import time as _time

        rec = {"verdict": verdict, "note": str(body.get("note") or "")[:4000],
               "by": os.environ.get("USER", ""), "at": _time.time()}
        f.write_text(json.dumps(rec, indent=1) + "\n")
        return {"review": rec}

    @app.get("/api/runs/{run_id}/outputs")
    def run_outputs(run_id: str):
        return runs.outputs(run_dir(run_id))

    @app.get("/api/runs/{run_id}/media")
    def run_media(run_id: str, path: str = Query(...)):
        """An image, video or audio file of the run, shown inline; ranges are honoured, so a
        video seeks. Only media files, and only inside the run."""
        d = run_dir(run_id)
        try:
            p = runs.safe_file(d, path)
        except KeyError:
            raise HTTPException(404, "no such file") from None
        kind = runs.MEDIA.get(p.suffix.lower())
        if not kind:
            raise HTTPException(415, "not an image, video or audio file")
        types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                 ".gif": "image/gif", ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
                 ".wav": "audio/wav"}
        return FileResponse(p, media_type=types[p.suffix.lower()], headers={"Cache-Control": "private, max-age=60"})

    @app.post("/api/runs")
    def create_run(body: dict = Body(...)):
        job = JobSpec.from_dict(body)
        try:
            d = launch.create_run(job, S())
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from None
        return runs.detail(d, S())

    @app.post("/api/runs/preview")
    def preview_run(body: dict = Body(...)):
        return launch.preview(JobSpec.from_dict(body), S())

    @app.post("/api/runs/preflight")
    def preflight_run(body: dict = Body(...)):
        return launch.preflight(JobSpec.from_dict(body), S())

    @app.post("/api/runs/import")
    def import_runs(body: dict = Body(...)):
        """Show runs from another directory here; they stay where they are."""
        path = Path(str(body.get("path", ""))).expanduser().resolve()
        if not path.is_dir():
            raise HTTPException(400, f"not a directory: {path}")
        s = S()
        if str(path) not in s.scan_roots:
            new = config.update(s, {"scan_roots": [*s.scan_roots, str(path)]})
            config.save(new)
            app.state.settings = new
        return {"path": str(path),
                "found": sum(1 for d in runs.discover(S()) if runs._is_under(d, path))}

    def _kernel_keys(body: dict) -> list[str] | None:
        keys = body.get("redo_kernels")
        if keys is None:
            return None
        if not isinstance(keys, list) or not all(isinstance(k, str) and k and "/" not in k
                                                 and not k.startswith(".") for k in keys):
            raise HTTPException(400, "redo_kernels: a list of kernel keys")
        return keys

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str, body: dict = Body(default={})):
        d = run_dir(run_id)
        try:
            launch.resume(d, S(), redo=body.get("redo"), from_step=body.get("from_step"),
                          only=body.get("only"), redo_kernels=_kernel_keys(body))
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from None
        return runs.detail(d, S())

    @app.post("/api/runs/{run_id}/resume/preview")
    def resume_preview(run_id: str, body: dict = Body(default={})):
        try:
            return launch.resume_preview(run_dir(run_id), S(), redo=body.get("redo"),
                                         from_step=body.get("from_step"), only=body.get("only"),
                                         redo_kernels=_kernel_keys(body))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/prompts")
    async def upload_prompts(request: Request, name: str = Query("prompts.txt")):
        """Keep an uploaded prompt file in the UI's directory, named by its content."""
        limit = S().prompt_upload_mb << 20
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > limit:
                raise HTTPException(413, f"larger than the {S().prompt_upload_mb} MB limit in Settings")
        try:
            text = data.decode()
        except UnicodeDecodeError:
            raise HTTPException(400, "not a UTF-8 text file") from None
        if not text.strip():
            raise HTTPException(400, "the file is empty")
        digest = hashlib.sha256(data).hexdigest()[:12]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)
        dest = S().prompts_path / f"{digest}-{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return {"path": str(dest), "name": Path(name).name, "size": len(data)}

    @app.post("/api/inputs")
    async def upload_input(request: Request, name: str = Query("input"), kind: str = Query("image")):
        """Keep a camera image or a robot state in the UI's directory, named by its content. A run
        copies it into its own inputs/ at launch."""
        from . import inputs

        if kind not in ("image", "state", "video"):
            raise HTTPException(400, "kind: image, video or state")
        limit = (256 if kind == "video" else 64) << 20
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > limit:
                raise HTTPException(413, f"larger than {limit >> 20} MB")
        if not data:
            raise HTTPException(400, "the file is empty")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name) or "input"
        if kind == "state" and Path(safe).suffix.lower() not in inputs.STATE_SUFFIXES:
            raise HTTPException(400, "a robot state is a .npy or .json file")
        dest = S().cache_path / "inputs" / f"{hashlib.sha256(data).hexdigest()[:12]}-{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        problem = (inputs.image_problem(str(dest)) if kind == "image" else
                   inputs.video_problem(str(dest)) if kind == "video" else inputs.state_problem(str(dest)))
        if problem:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, problem.replace(dest.name, Path(name).name))
        return {"path": str(dest), "name": Path(name).name, "size": len(data)}

    @app.post("/api/detect")
    def detect_now():
        """Look again in the UI's own directory and the machine; fills only what is empty."""
        s = S()
        changed, found = detect.autoconfigure(s)
        if changed:
            config.save(s)
        return {"changed": changed, "found": found, "settings": s.to_dict()}

    @app.get("/api/hf/models")
    def hf_models(q: str = Query(..., min_length=1, max_length=200), tag: str | None = Query(None, max_length=64)):
        """``tag``: a pipeline tag (robotics), ``all`` for every kind; absent, the Settings filter."""
        try:
            return hf.search(q, S(), pipeline_tag=None if tag is None else "" if tag == "all" else tag)
        except hf.SearchError as e:
            raise HTTPException(502, str(e)) from None

    @app.post("/api/sizing")
    def sizing_plan(body: dict = Body(...)):
        if body.get("weights") and not body.get("quantization"):  # a page from before the rename
            body = {**body, "quantization": body["weights"]}
        def ints(key: str) -> list[int] | None:
            v = body.get(key)
            return [int(x) for x in v] if isinstance(v, list) else None
        rows = body.get("rows")
        if rows is not None:
            try:
                rows = [{"batch": int(r["batch"]), "input_len": int(r["input_len"]),
                         "output_len": int(r["output_len"]), "weight": float(r.get("weight") or 0)}
                        for r in rows]
            except (KeyError, TypeError, ValueError):
                raise HTTPException(400, "rows: each needs batch, input_len and output_len") from None
        try:
            mem = float(body["card_memory_gib"]) if body.get("card_memory_gib") else None
            out_len = int(body["output_len"]) if body.get("output_len") else None
            return sizing.plan(S(), model=str(body.get("model") or ""), framework=str(body.get("framework") or ""),
                               target=str(body.get("target") or ""), partition=str(body.get("partition") or ""),
                               device=str(body.get("device") or ""),
                               card_memory_gib=mem, rows=rows, decode=ints("decode"), prefill=ints("prefill"),
                               output_len=out_len,
                               precision={k: str(body[k]) for k in precision.FIELDS if body.get(k)},
                               known_dtypes=precision.forge_dtypes(S().root))
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        d = run_dir(run_id)
        if not (d / runs.JOB_FILE).is_file():
            raise HTTPException(400, "only runs launched from this UI can be cancelled here")
        launch.cancel(d)
        return runs.detail(d, S())

    @app.post("/api/runs/{run_id}/save-template")
    def save_run_as_template(run_id: str, body: dict = Body(...)):
        """Best trial (or the run's input) + its spec, stored as a new user template."""
        d = run_dir(run_id)
        det = runs.detail(d, S())
        name = body.get("name", "")
        kernel_code, kernel_name = None, det["name"]
        for tree in det["trees"]:
            if tree["best_trial"]:
                src = runs.trial_source(d, tree["kernel"], tree["best_trial"])
                kernel_code, kernel_name, fname = src["text"], tree["kernel"], src["name"]
                break
        files: dict[str, str] = {}
        ws = runs.workspace_of(d)
        tk = ws / "test_kernels"
        if kernel_code is None:
            cand = [p for p in sorted(tk.glob(f"{kernel_name}.*")) if p.suffix in (".py", ".cpp")]
            if not cand:
                raise HTTPException(400, "run has no trial or input kernel to save")
            kernel_code, fname = cand[0].read_text(), cand[0].name
        ext = Path(fname).suffix or ".py"
        files[f"kernel{ext}.j2"] = tpl.raw(kernel_code)
        ref = tk / f"{kernel_name}_pytorch.py"
        if ref.is_file():
            files["reference.py.j2"] = tpl.raw(ref.read_text())
        spec_file = tk / f"{kernel_name}.yaml"
        if spec_file.is_file():
            files["spec.yaml.j2"] = tpl.raw(spec_file.read_text())
        meta = {
            "description": body.get("description") or f"Saved from run {det['rel']}",
            "dsl": det.get("dsl") or ("sycl" if ext == ".cpp" else "triton"),
            "tags": ["from-run"],
            "kernel_name": kernel_name,
            "params": [],
        }
        try:
            return tpl.save(name, meta, files, S())
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    # ------------------------------------------------------------------ specs
    @app.post("/api/specs/validate")
    def validate_spec(body: dict = Body(...)):
        if "yaml" in body:
            res = specmod.parse(body["yaml"])
        else:
            res = {**specmod.validate(body.get("data")), "data": body.get("data")}
        return res

    @app.post("/api/specs/render")
    def render_spec(body: dict = Body(...)):
        data = body.get("data") or {}
        return {"yaml": specmod.render(data), **specmod.validate(data)}

    @app.get("/api/specs/read")
    def read_spec(path: str):
        p = Path(path).expanduser().resolve()
        if p.suffix not in (".yaml", ".yml") or not p.is_file():
            raise HTTPException(404, "not a spec file")
        text = p.read_text()
        return {"yaml": text, **specmod.parse(text)}

    @app.get("/api/files/read")
    def read_kernel_file(path: str):
        """Read a kernel/reference the catalog points at, so the wizard can show it."""
        p = Path(path).expanduser().resolve()
        allowed = [S().root, *(Path(r).resolve() for r in S().kernel_repos.values())]
        if not p.is_file() or not any(p.is_relative_to(a) for a in allowed):
            raise HTTPException(404, "not readable from here")
        return {"name": p.name, "text": p.read_text(errors="replace")[: 2 << 20]}

    # ------------------------------------------------------------------ templates
    @app.get("/api/templates")
    def list_templates():
        return tpl.list_all(S())

    @app.get("/api/templates/{name}")
    def get_template(name: str):
        try:
            return tpl.get(name, S())
        except KeyError:
            raise HTTPException(404, "no such template") from None

    @app.post("/api/templates/{name}/render")
    def render_template(name: str, body: dict = Body(default={})):
        try:
            out = tpl.render(name, body.get("params", {}), S())
        except KeyError:
            raise HTTPException(404, "no such template") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if out.get("spec"):
            out["spec_check"] = specmod.parse(out["spec"])
        return out

    @app.post("/api/templates")
    def create_template(body: dict = Body(...)):
        try:
            return tpl.save(body.get("name", ""), body.get("meta", {}), body.get("files", {}), S())
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e)) from None

    @app.put("/api/templates/{name}")
    def update_template(name: str, body: dict = Body(...)):
        try:
            return tpl.save(name, body.get("meta", {}), body.get("files", {}), S(), overwrite=True)
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e)) from None

    @app.delete("/api/templates/{name}")
    def delete_template(name: str):
        try:
            tpl.delete(name, S())
        except KeyError:
            raise HTTPException(404, "no such template") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {"ok": True}

    # ------------------------------------------------------------------ settings
    @app.get("/api/settings")
    def get_settings():
        return S().to_dict()

    @app.put("/api/settings")
    def put_settings(body: dict = Body(...)):
        new = config.update(S(), body)
        config.save(new)
        app.state.settings = new
        return new.to_dict()

    # ------------------------------------------------------------------ SPA
    if (STATIC_DIR / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            f = (STATIC_DIR / path).resolve()
            if path and f.is_file() and f.is_relative_to(STATIC_DIR.resolve()):
                return FileResponse(f)
            return FileResponse(STATIC_DIR / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_frontend():
            return JSONResponse({"message": "frontend not built: cd frontend && npm run build",
                                 "api": "/api/docs"})

    return app
