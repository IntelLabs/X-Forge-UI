"""The kernel list: every kernel the checkout names, merged with what runs measured.

Three sources, merged by kernel name:
  * ``test_kernels/*.yaml``   -- a spec, usually with a sibling kernel file
  * ``scripts/*/kernels.yaml`` -- manifests of (name, repo, dsl, spec, variants)
  * run history              -- any kernel a run directory holds a trial tree for
"""

from __future__ import annotations

from pathlib import Path

import yaml

from . import spec as specmod
from .config import Settings

_KERNEL_EXT = {".py": "triton", ".cpp": "sycl", ".cu": "cuda"}


def _spec_variants(path: Path) -> list[str]:
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return []
    return specmod.variant_keys(data) if isinstance(data, dict) else []


def _entry(name: str) -> dict:
    return {
        "name": name,
        "sources": [],
        "dsl": None,
        "kernel_file": None,
        "reference_file": None,
        "spec_file": None,
        "repo": None,
        "variants": [],
        "runs": 0,
        "best": None,
        "last_run": None,
    }


def _test_kernels(settings: Settings, out: dict) -> None:
    d = settings.root / "test_kernels"
    for spec_path in sorted(d.glob("*.yaml")):
        e = out.setdefault(spec_path.stem, _entry(spec_path.stem))
        e["sources"].append("test_kernels")
        e["spec_file"] = str(spec_path)
        e["variants"] = sorted(set(e["variants"]) | set(_spec_variants(spec_path)))
        for ext, dsl in _KERNEL_EXT.items():
            k = spec_path.with_suffix(ext)
            if k.is_file():
                e["kernel_file"] = str(k)
                e["dsl"] = e["dsl"] or _guess_dsl(k, dsl)
        ref = d / f"{spec_path.stem}_pytorch.py"
        if ref.is_file():
            e["reference_file"] = str(ref)


def _guess_dsl(path: Path, default: str) -> str:
    """A .py under test_kernels/ is often a plain PyTorch reference, not Triton."""
    if path.suffix != ".py":
        return default
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return default
    return "triton" if "triton" in text else "pytorch"


def _manifests(settings: Settings, out: dict) -> None:
    for mpath in sorted((settings.root / "scripts").glob("*/kernels.yaml")):
        try:
            manifest = yaml.safe_load(mpath.read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        for k in manifest.get("kernels", []) or []:
            name = k.get("name")
            if not name:
                continue
            e = out.setdefault(name, _entry(name))
            e["sources"].append(f"manifest:{mpath.parent.name}")
            e["dsl"] = e["dsl"] or k.get("dsl")
            repo = k.get("repo")
            if repo:
                e["repo"] = repo if Path(repo).is_absolute() else str(settings.root.parent / repo)
                e["repo_name"] = Path(repo).name
            if k.get("spec"):
                e["spec_file"] = e["spec_file"] or k["spec"]
                e["variants"] = sorted(set(e["variants"]) | set(_spec_variants(Path(k["spec"]))))
            e["enabled"] = k.get("enabled", True)


def build(settings: Settings, runs: list[dict]) -> list[dict]:
    out: dict[str, dict] = {}
    _test_kernels(settings, out)
    _manifests(settings, out)
    for r in runs:
        for name in r["kernels"] or [r["name"]]:
            e = out.setdefault(name, _entry(name))
            if "runs" not in e["sources"]:
                e["sources"].append("runs")
            e["runs"] += 1
            e["dsl"] = e["dsl"] or r.get("dsl")
            if r.get("variant") and r["variant"] not in e["variants"]:
                e["variants"].append(r["variant"])
            b = r.get("best")
            if b and b.get("kernel") in (None, name):
                cur = e["best"]
                if cur is None or (b.get("speedup") or 0) > (cur.get("speedup") or 0):
                    e["best"] = {**b, "run_id": r["id"]}
            if e["last_run"] is None or r["updated"] > e["last_run"]["updated"]:
                e["last_run"] = {"id": r["id"], "status": r["status"], "updated": r["updated"]}
    return sorted(out.values(), key=lambda e: e["name"].lower())
