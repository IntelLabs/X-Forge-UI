"""Kernel templates: starter kernel, reference, spec and hints, rendered from parameters.

A template is a directory ``<name>/`` holding ``template.yaml`` plus Jinja files:

    template.yaml          name, description, dsl, tags, extends, kernel_name, params
    kernel.<ext>.j2        the kernel X-Forge starts from (--input)
    reference.py.j2        optional PyTorch reference (--reference)
    spec.yaml.j2           optional spec (--spec)
    hints.md               optional guidance, passed to the run's lessons

``extends: <parent>`` inherits every file and parameter the child does not define, and a
child's Jinja file may itself ``{% extends "<parent>/kernel.py.j2" %}`` and override only
the blocks it changes -- that is how "add something to a template" works. Built-in
templates ship with the package; user templates live in ``~/.xe_forge_ui/templates``.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from jinja2 import FileSystemLoader, StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment

from .config import Settings

BUILTIN_DIR = Path(__file__).parent / "builtin_templates"
_SAFE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
PARAM_TYPES = ("int", "float", "str", "bool", "choice")


class TemplateNotFound(KeyError):
    pass


def _dirs(settings: Settings) -> list[tuple[Path, bool]]:
    return [(settings.user_templates_dir, False), (BUILTIN_DIR, True)]


def _find(name: str, settings: Settings) -> tuple[Path, bool]:
    for base, builtin in _dirs(settings):
        d = base / name
        if (d / "template.yaml").is_file():
            return d, builtin
    raise TemplateNotFound(name)


def _meta(d: Path) -> dict:
    data = yaml.safe_load((d / "template.yaml").read_text()) or {}
    data.setdefault("name", d.name)
    data.setdefault("params", [])
    return data


def _own_files(d: Path) -> dict[str, str]:
    return {
        p.name: p.read_text()
        for p in sorted(d.iterdir())
        if p.is_file() and p.name != "template.yaml"
    }


def chain(name: str, settings: Settings) -> list[tuple[Path, dict, bool]]:
    """``[(dir, meta, builtin)]`` from *name* up through its ancestors."""
    out, seen = [], set()
    while name:
        if name in seen:
            raise ValueError(f"template inheritance cycle at '{name}'")
        seen.add(name)
        d, builtin = _find(name, settings)
        meta = _meta(d)
        out.append((d, meta, builtin))
        name = meta.get("extends")
    return out


def resolve(name: str, settings: Settings) -> dict:
    """Metadata with inherited params, and which directory each file comes from."""
    links = chain(name, settings)
    params: dict[str, dict] = {}
    files: dict[str, str] = {}
    meta: dict = {}
    for d, m, _ in reversed(links):  # root ancestor first; children override
        for p in m.get("params", []):
            params[p["name"]] = {**params.get(p["name"], {}), **p}
        for fname in _own_files(d):
            files[_role(fname)] = f"{d.name}/{fname}"
        meta.update({k: v for k, v in m.items() if k != "params"})
    d0, m0, builtin = links[0]
    return {
        **meta,
        "name": m0["name"],
        "extends": m0.get("extends"),
        "builtin": builtin,
        "params": list(params.values()),
        "files": files,
    }


def _role(fname: str) -> str:
    if fname.startswith("kernel."):
        return "kernel"
    if fname.startswith("reference."):
        return "reference"
    if fname.startswith("spec."):
        return "spec"
    if fname == "hints.md":
        return "hints"
    return fname


def list_all(settings: Settings) -> list[dict]:
    names: dict[str, None] = {}
    for base, _ in _dirs(settings):
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if (d / "template.yaml").is_file():
                    names.setdefault(d.name, None)
    out = []
    for n in names:
        try:
            r = resolve(n, settings)
        except (KeyError, ValueError, yaml.YAMLError) as e:
            out.append({"name": n, "error": str(e), "params": [], "files": {}})
            continue
        out.append({k: r[k] for k in ("name", "description", "dsl", "tags", "extends", "builtin",
                                        "params", "files") if k in r})
    return out


def get(name: str, settings: Settings) -> dict:
    d, builtin = _find(name, settings)
    return {**resolve(name, settings), "meta": _meta(d), "own_files": _own_files(d),
            "builtin": builtin}


def _coerce(p: dict, value):
    t = p.get("type", "str")
    if value is None or value == "":
        value = p.get("default")
    if value is None:
        raise ValueError(f"parameter '{p['name']}' needs a value")
    if t == "int":
        return int(value)
    if t == "float":
        return float(value)
    if t == "bool":
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")
    if t == "choice" and p.get("choices") and value not in p["choices"]:
        raise ValueError(f"parameter '{p['name']}': '{value}' not in {p['choices']}")
    return str(value)


def _env(settings: Settings) -> SandboxedEnvironment:
    roots = [str(b) for b, _ in _dirs(settings) if b.is_dir()]
    return SandboxedEnvironment(loader=FileSystemLoader(roots), undefined=StrictUndefined,
                                keep_trailing_newline=True, trim_blocks=True,
                                lstrip_blocks=True)


def render(name: str, params: dict, settings: Settings) -> dict:
    r = resolve(name, settings)
    ctx = {p["name"]: _coerce(p, params.get(p["name"])) for p in r["params"]}
    env = _env(settings)
    try:
        kname_tpl = r.get("kernel_name") or name.replace("-", "_")
        kernel_name = re.sub(r"[^A-Za-z0-9_.-]", "_", env.from_string(kname_tpl).render(**ctx))
        ctx["kernel_name"] = kernel_name
        out = {"kernel_name": kernel_name, "dsl": r.get("dsl"), "params": ctx}
        for role in ("kernel", "reference", "spec"):
            path = r["files"].get(role)
            out[role] = env.get_template(path).render(**ctx) if path else None
        k = r["files"].get("kernel")
        out["kernel_filename"] = (
            kernel_name + Path(k).name.removeprefix("kernel").removesuffix(".j2") if k else None
        )
        hints = r["files"].get("hints")
        out["hints"] = env.get_template(hints).render(**ctx) if hints else ""
    except TemplateError as e:
        raise ValueError(f"template '{name}': {e}") from e
    return out


def save(name: str, meta: dict, files: dict[str, str], settings: Settings,
         overwrite: bool = False) -> dict:
    """Create or replace a user template. Built-in names are reserved."""
    if not _SAFE.match(name):
        raise ValueError("name: lowercase letters, digits, '_', '.', '-'")
    if (BUILTIN_DIR / name).is_dir():
        raise ValueError(f"'{name}' is a built-in template; duplicate it under a new name")
    d = settings.user_templates_dir / name
    if d.exists() and not overwrite:
        raise ValueError(f"template '{name}' already exists")
    parent = meta.get("extends")
    if parent:
        _find(parent, settings)  # must exist
    for p in meta.get("params", []):
        if p.get("type", "str") not in PARAM_TYPES:
            raise ValueError(f"param '{p.get('name')}': type must be one of {PARAM_TYPES}")
    for fname in files:
        if "/" in fname or fname.startswith(".") or fname == "template.yaml":
            raise ValueError(f"bad file name '{fname}'")
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "template.yaml").write_text(yaml.safe_dump({**meta, "name": name}, sort_keys=False))
    for fname, text in files.items():
        (tmp / fname).write_text(text)
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    try:
        chain(name, settings)
    except ValueError:
        shutil.rmtree(d)
        raise
    return get(name, settings)


def delete(name: str, settings: Settings) -> None:
    d, builtin = _find(name, settings)
    if builtin:
        raise ValueError("built-in templates cannot be deleted")
    children = [t["name"] for t in list_all(settings) if t.get("extends") == name]
    if children:
        raise ValueError(f"templates extend '{name}': {children}")
    shutil.rmtree(d)


def raw(text: str) -> str:
    """Wrap source so Jinja passes it through verbatim (C++ is full of ``{{``)."""
    if "{% endraw %}" in text:
        raise ValueError("source contains '{% endraw %}' and cannot be stored as a template")
    return "{% raw %}" + text + "{% endraw %}"
