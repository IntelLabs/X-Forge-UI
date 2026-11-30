"""The X-Forge spec YAML, validated without importing X-Forge.

Mirrors ``xe_forge.core.spec_loader.parse_spec``: ``inputs``, ``inits`` and
``default_variant`` are reserved; every other list-valued key is a named variant whose
entries carry ``params``, ``dims``, ``dtype``, ``flop``, ``bytes``, ``rtol``, ``atol``.
Scalars under other keys are ignored by X-Forge, so they are warnings here, not errors.
``tests/test_spec_contract.py`` checks this mirror against every spec in the checkout.
"""

from __future__ import annotations

import re

import yaml

RESERVED = {"inputs", "inits", "default_variant"}
VARIANT_KEYS = {"params", "dims", "dtype", "flop", "bytes", "rtol", "atol"}
# Sub-byte integers and their values per byte. Torch allocates these but cannot compute on them,
# so a kernel and its reference take them packed in a uint8 tensor.
SUB_BYTE = {**{f"int{b}": 8 // b for b in (1, 2, 4)}, **{f"uint{b}": 8 // b for b in (1, 2, 4)},
            **{f"{s}int{b}": 0 for s in ("", "u") for b in (3, 5, 6, 7)}}
DTYPES = {
    "float16", "bfloat16", "float32", "float64", "int8", "uint8", "int16", "int32", "int64",
    "bool", "float8_e4m3fn", "float8_e5m2", "fp16", "bf16", "fp32",
    *SUB_BYTE,
}
_EXPR = re.compile(r"^[A-Za-z0-9_+\-*/() .]*$")


def _packed_note(where: str, dtype: str) -> str:
    n = SUB_BYTE[dtype]
    how = f"{n} values per uint8" if n else "bit-packed (its width does not divide a byte)"
    return (f"{where}.dtype: {dtype} is sub-byte: torch cannot compute on it, so the kernel and the "
            f"reference take it packed ({how}) and X-Forge must generate packed inputs")


def variant_keys(data: dict) -> list[str]:
    return [k for k, v in data.items() if k not in RESERVED and isinstance(v, list)]


def validate(data) -> dict:
    """Return ``{ok, errors, warnings, variants, inputs, dims}`` for a parsed spec."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["spec must be a mapping"], "warnings": [], "variants": [],
                "inputs": [], "dims": []}

    inputs = data.get("inputs") or {}
    shape_vars: set[str] = set()
    if not isinstance(inputs, dict):
        errors.append("inputs: must be a mapping of name -> {shape, dtype}")
        inputs = {}
    for name, spec in inputs.items():
        if not isinstance(spec, dict):
            errors.append(f"inputs.{name}: must be a mapping with shape and dtype")
            continue
        shape = spec.get("shape", [])
        if not isinstance(shape, list):
            errors.append(f"inputs.{name}.shape: must be a list of dimension names")
        else:
            shape_vars.update(str(s) for s in shape if isinstance(s, str))
        dtype = spec.get("dtype", "float32")
        if str(dtype) not in DTYPES:
            warnings.append(f"inputs.{name}.dtype: '{dtype}' is not a dtype this UI knows")
        elif str(dtype) in SUB_BYTE:
            warnings.append(_packed_note(f"inputs.{name}", str(dtype)))

    inits = data.get("inits", [])
    if not isinstance(inits, list) or not all(isinstance(i, dict) for i in inits):
        errors.append("inits: must be a list of single-key mappings")

    variants = variant_keys(data)
    for key, value in data.items():
        if key in RESERVED:
            continue
        if not isinstance(value, list):
            warnings.append(f"{key}: not a list, so X-Forge ignores it")
            continue
        if not value:
            errors.append(f"{key}: variant has no entries")
        for i, entry in enumerate(value):
            where = f"{key}[{i}]"
            if not isinstance(entry, dict):
                errors.append(f"{where}: must be a mapping")
                continue
            unknown = set(entry) - VARIANT_KEYS
            if unknown:
                warnings.append(f"{where}: unknown keys {sorted(unknown)}")
            params = entry.get("params", [])
            if not isinstance(params, list):
                errors.append(f"{where}.params: must be a list of input names")
                params = []
            if inputs:
                for p in params:
                    if p not in inputs:
                        errors.append(f"{where}.params: '{p}' is not declared under inputs")
            dims = entry.get("dims", {})
            if not isinstance(dims, dict):
                errors.append(f"{where}.dims: must be a mapping")
                dims = {}
            needed = {
                s for p in params if p in inputs and isinstance(inputs[p], dict)
                for s in inputs[p].get("shape", []) if isinstance(s, str)
            }
            # Dims that size a tensor must be integers; the rest reach the model as
            # init arguments (scales, eps, shapes) and may be any YAML scalar or list.
            for d in sorted(needed & set(dims)):
                v = dims[d]
                if not isinstance(v, int) or isinstance(v, bool):
                    errors.append(f"{where}.dims.{d}: sizes a tensor, must be an integer, "
                                  f"got {v!r}")
            missing = needed - set(dims)
            if missing:
                errors.append(f"{where}.dims: missing {sorted(missing)}")
            for k in ("rtol", "atol"):
                if k in entry:
                    try:
                        float(entry[k])
                    except (TypeError, ValueError):
                        errors.append(f"{where}.{k}: must be a number")
            for k in ("flop", "bytes"):
                if k in entry and not _EXPR.match(str(entry[k])):
                    errors.append(f"{where}.{k}: not an arithmetic expression over dims")
            if "dtype" in entry and str(entry["dtype"]) not in DTYPES:
                warnings.append(f"{where}.dtype: '{entry['dtype']}' is not a dtype this UI knows")
            elif "dtype" in entry and str(entry["dtype"]) in SUB_BYTE:
                warnings.append(_packed_note(where, str(entry["dtype"])))

    default = data.get("default_variant")
    if default is not None and default not in variants:
        errors.append(f"default_variant: '{default}' is not one of {variants}")
    if not variants:
        warnings.append("no variants: X-Forge will fall back to its defaults")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "variants": variants,
        "inputs": list(inputs),
        "dims": sorted(shape_vars),
    }


def parse(text: str) -> dict:
    """Parse YAML text and validate it; a YAML syntax error is reported, not raised."""
    try:
        data = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError as e:
        return {"ok": False, "errors": [f"YAML: {e}"], "warnings": [], "variants": [],
                "inputs": [], "dims": [], "data": None}
    return {**validate(data if data is not None else {}), "data": data}


class _FlowDumper(yaml.SafeDumper):
    pass


def _represent_list(dumper, data):
    flow = all(not isinstance(x, (dict, list)) for x in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


def _represent_dict(dumper, data):
    flow = len(data) <= 8 and all(not isinstance(v, (dict, list)) for v in data.values())
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=flow)


_FlowDumper.add_representer(list, _represent_list)
_FlowDumper.add_representer(dict, _represent_dict)


def render(data: dict) -> str:
    """YAML in the house style of test_kernels/*.yaml: short lists and leaf maps inline."""
    parts = []
    for key, value in data.items():
        parts.append(yaml.dump({key: value}, Dumper=_FlowDumper, sort_keys=False, width=100))
    return "".join(parts)
