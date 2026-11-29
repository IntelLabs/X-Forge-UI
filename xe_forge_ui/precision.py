"""A run's precision: compute dtype, quantization and KV-cache dtype, parsed as X-Forge parses them.

Mirrors ``xe_forge.frontend.dtypes`` (``canonical``, ``parse_quantization``) over the dtype table in
``sizing_catalog.yaml``, so the page can refuse a value before a job starts; X-Forge checks
what the run actually computed in against the trace. ``auto`` (or empty) leaves the
framework's default alone.
"""

from __future__ import annotations

from .config import forge_src

FIELDS = ("precision", "quantization", "kv_cache")  # JobSpec field names; precision = compute
LABELS = {"precision": "Compute", "quantization": "Quantization", "kv_cache": "KV cache"}
FLAGS = {"precision": "--precision", "quantization": "--quantization", "kv_cache": "--kv-cache"}


def forge_flags(root) -> set[str]:
    """The long options ``xe-forge run`` of the checkout at ``root`` declares, read from
    frontend/cli.py without importing it; empty when it cannot be read."""
    import re
    from pathlib import Path

    try:
        text = (forge_src(root) / "frontend" / "cli.py").read_text()
    except OSError:
        return set()
    return set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', text))


def flag_for(key: str, taken: set[str]) -> str | None:
    """The flag for ``key`` when this checkout takes it (``taken``: forge_flags), else None.
    A checkout from before --quantization (it took --weights) gets None: update X-Forge."""
    return FLAGS[key] if FLAGS[key] in taken else None


def _table(cat: dict) -> tuple[dict, dict]:
    sizes = cat.get("dtype_bytes") or {}
    # Torch names only (lower case); F32, BF16, I8 are how config files spell sizes.
    return {k: v for k, v in sizes.items() if k.islower()}, cat.get("dtype_aliases") or {}


def is_auto(value: str | None) -> bool:
    return value in (None, "", "auto")


def canonical(name: str, cat: dict) -> str:
    """A dtype by torch's name, short aliases accepted; ValueError otherwise."""
    sizes, aliases = _table(cat)
    dtype = aliases.get(name, name)
    if dtype not in sizes:
        raise ValueError(f"{name!r} is not a dtype ({', '.join([*aliases, *sizes])})")
    return dtype


def parse_quantization(text: str | None, cat: dict) -> tuple[str | None, str | None]:
    """``auto`` | ``<dtype>`` | ``<scheme>`` | ``<scheme>:<dtype>`` -> (scheme, dtype)."""
    if is_auto(text):
        return None, None
    sizes, aliases = _table(cat)
    scheme, _, dtype = str(text).rpartition(":")
    if not scheme and aliases.get(dtype, dtype) not in sizes:
        return dtype, None
    return scheme or None, canonical(dtype, cat)


def bytes_of(dtype: str | None, cat: dict) -> float | None:
    return _table(cat)[0].get(dtype or "")


def packed(dtype: str | None, cat: dict) -> int | None:
    """Values per byte for a sub-byte dtype (int2 -> 4), None for a byte or wider."""
    b = bytes_of(dtype, cat)
    return round(1 / b) if b and b < 1 else None


def dtypes_of(values: dict, cat: dict) -> dict[str, str]:
    """Field -> the dtype it names, for the fields that parse and name one."""
    out = {}
    for key in FIELDS:
        v = values.get(key)
        try:
            d = None if is_auto(v) else (parse_quantization(v, cat)[1] if key == "quantization" else canonical(str(v), cat))
        except ValueError:
            d = None
        if d:
            out[key] = d
    return out


def forge_dtypes(root) -> set[str] | None:
    """The dtype names X-Forge's checkout knows (``STORAGE_BYTES`` in frontend/dtypes.py),
    read from its source without importing it; None when it cannot be read."""
    import re
    from pathlib import Path

    try:
        text = (forge_src(root) / "frontend" / "dtypes.py").read_text()
    except OSError:
        return None
    block = re.search(r"STORAGE_BYTES\s*=\s*\{(.*?)\n\}", text, re.S)
    return set(re.findall(r'"([a-z0-9_]+)"\s*:', block.group(1))) if block else None


def problems(values: dict, cat: dict) -> list[str]:
    """One line per field that does not parse; ``values`` maps FIELDS to the job's values."""
    out = []
    for key in FIELDS:
        v = values.get(key)
        if is_auto(v):
            continue
        try:
            parse_quantization(v, cat) if key == "quantization" else canonical(str(v), cat)
        except ValueError as e:
            out.append(f"{LABELS[key]}: {e}")
    return out


def checkpoint_quantization(config: dict) -> str | None:
    """The checkpoint's own quantization, in ``--quantization`` spelling, from config.json's
    ``quantization_config``; None for an unquantized checkpoint."""
    q = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config")
    if not isinstance(q, dict):
        return None
    method = str(q.get("quant_method") or q.get("quant_type") or "quantized").lower()
    if method == "fp8":
        return "fp8:float8_e5m2" if "e5m2" in str(q.get("fmt") or "") else "fp8:float8_e4m3fn"
    if method in ("awq", "gptq") and int(q.get("bits") or q.get("w_bit") or 4) in (4, 8):
        return f"{method}:int{int(q.get('bits') or q.get('w_bit') or 4)}"
    if method == "mxfp4":
        return "mxfp4:float4_e2m1fn_x2"
    if method == "bitsandbytes":
        if q.get("load_in_4bit"):
            return f"bitsandbytes:{'nf4' if q.get('bnb_4bit_quant_type', 'nf4') == 'nf4' else 'float4_e2m1'}"
        if q.get("load_in_8bit"):
            return "bitsandbytes:int8"
    return method
