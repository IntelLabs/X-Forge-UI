"""Whether a model's workload fits a card, worked out from the model's config and a card table.

Everything here is arithmetic on published facts: no GPU, no agent. Decode runs a model's
linear layers at M = batch, prefill at M = batch x input tokens, so a list of decode batches
and prefill token counts turns into capture rows by pairing them. Whether a row fits needs
the card's memory, the model's weights and, for standard attention, its KV cache per token.
Models the formula does not cover are said to need measuring, never guessed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

from . import config
from . import precision as prec
from .config import Settings, Target, on_host

_CATALOG = Path(__file__).with_name("sizing_catalog.yaml")
_TIMEOUT_S = 15
_TTL_S = 3600
_cache: dict[str, tuple[float, dict]] = {}


class SizingError(RuntimeError):
    pass


def catalog() -> dict:
    """The shipped table, with ~/.xe_forge_ui/sizing.yaml merged over it key by key."""
    data = yaml.safe_load(_CATALOG.read_text()) or {}
    own = config.home_dir() / "sizing.yaml"
    if own.is_file():
        for section, value in (yaml.safe_load(own.read_text()) or {}).items():
            if isinstance(value, dict) and isinstance(data.get(section), dict):
                for k, v in value.items():
                    old = data[section].get(k)
                    data[section][k] = {**old, **v} if isinstance(old, dict) and isinstance(v, dict) else v
            else:
                data[section] = value
    return data


# --- the model ---------------------------------------------------------------------------

def _get(url: str) -> dict:
    headers = {"User-Agent": "xe-forge-ui", "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN")  # the UI's own environment only; the env file stays unread
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=_TIMEOUT_S) as r:  # noqa: S310
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SizingError("gated or private on Hugging Face: its config needs an access token "
                              "(HF_TOKEN in the UI's environment)") from None
        if e.code == 404:
            raise SizingError("not found on Hugging Face") from None
        raise SizingError(f"Hugging Face: HTTP {e.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SizingError(f"Hugging Face: {e}") from None


# Hugging Face pipeline tags of the models X-Forge runs as --workload vision
VISION_TAGS = {"text-to-image": "image", "image-to-image": "image", "text-to-video": "video",
               "image-to-video": "video", "video-to-video": "video"}
TAKES_IMAGE_TAGS = {"image-to-image", "image-to-video"}


def _f32_params(path: Path) -> int:
    """Float32 parameters in a safetensors file, from its header (the first bytes only)."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n < 1 << 26:
                return 0
            header = json.loads(f.read(n))
    except (OSError, ValueError):
        return 0
    total = 0
    for name, t in header.items():
        if name != "__metadata__" and isinstance(t, dict) and t.get("dtype") == "F32":
            count = 1
            for d in t.get("shape") or []:
                count *= int(d)
            total += count
    return total


def _diffusers_local(local: Path) -> dict:
    """A diffusers directory: model_index.json, each component's weight bytes, and how many of
    its parameters are stored in float32 (the safetensors headers say)."""
    index = json.loads((local / "model_index.json").read_text())
    comps, f32 = {}, 0
    for name in index:
        if not name.startswith("_") and (local / name).is_dir():
            files = list((local / name).rglob("*.safetensors"))
            comps[name] = sum(f.stat().st_size for f in files)
            f32 += sum(_f32_params(f) for f in files)
    return {"model_index": index, "components": comps, "source": str(local), "params": {"F32": f32} if f32 else {}}


def _diffusers_hub(base: str, q: str, api: dict) -> dict:
    sha = api.get("sha") or "main"
    try:
        index = _get(f"{base}/{q}/resolve/{sha}/model_index.json")
    except SizingError:
        index = {}
    comps: dict[str, int] = {}
    for s in api.get("siblings") or []:
        name = str(s.get("rfilename") or "")
        if name.endswith(".safetensors") and "/" in name:
            comps[name.split("/")[0]] = comps.get(name.split("/")[0], 0) + int(s.get("size") or 0)
    return {"model_index": index, "components": comps}


def fetch(model: str, settings: Settings) -> dict:
    """config.json and the weights' size (a diffusers model: model_index.json and each
    component's weights), from a local directory or Hugging Face."""
    model = model.strip()
    hit = _cache.get(model)
    if hit and time.monotonic() - hit[0] < _TTL_S:
        return hit[1]
    local = Path(model).expanduser()
    if local.is_dir():
        if (local / "model_index.json").is_file():
            info: dict = {"diffusers": True, **_diffusers_local(local)}
        elif not (local / "config.json").is_file():
            raise SizingError(f"{local} has no config.json (nor model_index.json)")
        else:
            info = {"config": json.loads((local / "config.json").read_text()), "source": str(local)}
            index = local / "model.safetensors.index.json"
            if index.is_file():
                info["weights_bytes"] = (json.loads(index.read_text()).get("metadata") or {}).get("total_size")
            elif files := list(local.glob("*.safetensors")):
                info["weights_bytes"] = sum(f.stat().st_size for f in files)
    else:
        base = settings.huggingface.endpoint.rstrip("/")
        q = urllib.parse.quote(model, safe="/")
        api = _get(f"{base}/api/models/{q}?blobs=true")
        files = {str(s.get("rfilename")) for s in api.get("siblings") or []}
        common = {"source": "Hugging Face", "revision": api.get("sha"),
                  "pipeline_tag": api.get("pipeline_tag"), "library_name": api.get("library_name")}
        if "model_index.json" in files or api.get("library_name") == "diffusers" \
                or api.get("pipeline_tag") in VISION_TAGS:
            info = {"diffusers": True, **common, **_diffusers_hub(base, q, api),
                    "params": (api.get("safetensors") or {}).get("parameters") or {}}
        else:
            info = {"config": _get(f"{base}/{q}/resolve/{api.get('sha') or 'main'}/config.json"), **common,
                    "params": (api.get("safetensors") or {}).get("parameters")}
    _cache[model] = (time.monotonic(), info)
    return info


def vision_facts(info: dict) -> dict:
    """A diffusion model: its pipeline, components and weights. Weights only: activations at a
    resolution, and a video's frames, are not modelled -- they are measured by the capture."""
    index = info.get("model_index") or {}
    pipeline = str(index.get("_class_name") or "")
    tag = info.get("pipeline_tag") or ""
    video = VISION_TAGS.get(tag) == "video" or any(w in pipeline for w in ("Video", "Wan", "LTX", "Hunyuan", "CogVideo"))
    takes_image = tag in TAKES_IMAGE_TAGS or any(w in pipeline for w in ("Img2Img", "ImageToVideo", "I2V", "Edit", "Kontext", "Inpaint"))
    comps = {k: v for k, v in (info.get("components") or {}).items() if v}
    stored = sum(comps.values()) or None
    # Diffusers repos often store the transformer in float32; the framework runs it in bf16
    # (unless told otherwise), so 2 of every 4 bytes of those parameters are not on the card.
    f32 = int((info.get("params") or {}).get("F32") or 0)
    weights = stored - 2 * f32 if stored and f32 and 4 * f32 <= stored * 1.02 else stored
    return {"model_type": pipeline or "diffusers", "workload": "vision", "kind": "video" if video else "image",
            "takes_image": takes_image, "pipeline": pipeline or None, "components": comps,
            "weights_bytes": weights, "dtype": None, "context": None, "quantization": None,
            "params_total": None, "value_bytes": None, "experts": None, "experts_per_token": None,
            "stored_bytes": stored, "f32_params": f32 or None,
            "revision": info.get("revision"), "source": info.get("source"), "pipeline_tag": tag or None,
            "kv_bytes_per_token": None, "formula": False,
            "reason": ("a diffusion model: weights in bf16 as it runs" + (", its float32 parts halved" if weights != stored else "")
                       + "; activations at the chosen size are measured, not modelled")}


def _first(cfg: dict, *keys):
    for k in keys:
        if cfg.get(k) is not None:
            return cfg[k]
    return None


def facts(info: dict, cat: dict | None = None) -> dict:
    """What sizing needs from a model, and whether the KV formula applies to it."""
    cat = cat or catalog()
    if info.get("diffusers"):
        return vision_facts(info)
    top = info.get("config") or {}
    cfg = top.get("text_config") or top
    sizes = cat.get("dtype_bytes") or {}
    model_type = cfg.get("model_type") or top.get("model_type") or ""
    layers = _first(cfg, "num_hidden_layers", "n_layer", "num_layers")
    heads = _first(cfg, "num_attention_heads", "n_head")
    kv_heads = _first(cfg, "num_key_value_heads", "num_kv_heads") or heads
    hidden = _first(cfg, "hidden_size", "n_embd", "d_model")
    head_dim = cfg.get("head_dim") or (hidden // heads if hidden and heads else None)
    dtype = str(_first(cfg, "torch_dtype", "dtype") or _first(top, "torch_dtype", "dtype") or "bfloat16")
    value_bytes = sizes.get(dtype, 2)
    weights = info.get("weights_bytes")
    if weights is None and info.get("params"):
        weights = sum(int(n) * sizes.get(dt, 2) for dt, n in info["params"].items())
    params = info.get("params") or {}
    out = {
        "model_type": model_type,
        "layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "context": _first(cfg, "max_position_embeddings", "n_positions", "max_seq_len"),
        "dtype": dtype, "weights_bytes": weights,
        # The checkpoint's own quantization in --quantization spelling (None: not quantized).
        "quantization": prec.checkpoint_quantization(top),
        "params_total": sum(int(n) for n in params.values()) if params else None,
        "value_bytes": value_bytes,
        "experts": _first(cfg, "num_local_experts", "num_experts", "n_routed_experts"),
        "experts_per_token": cfg.get("num_experts_per_tok"),
        "revision": info.get("revision"), "source": info.get("source"),
        "kv_bytes_per_token": None, "formula": False, "reason": "",
        "pipeline_tag": info.get("pipeline_tag"),
        # what one measured run of it is: a robot policy's calls, or a text decoder's tokens
        "workload": "action" if info.get("pipeline_tag") == "robotics" else "text",
    }
    if out["workload"] == "action":
        out["reason"] = "a robot policy: weights only; activations and the action head are not modelled"
    elif top.get("text_config") is not None and top is not cfg and model_type not in cat.get("standard_attention", []):
        out["reason"] = "a multimodal model: needs measuring"
    elif model_type not in (cat.get("standard_attention") or []):
        out["reason"] = f"architecture {model_type or 'unknown'!r} is not covered by the KV formula: needs measuring"
    elif not (layers and kv_heads and head_dim):
        out["reason"] = "config.json lacks layers, KV heads or head size"
    else:
        out["kv_bytes_per_token"] = 2 * layers * kv_heads * head_dim * value_bytes
        out["formula"] = True
    return out


# --- the card ----------------------------------------------------------------------------

def _local_pci_ids() -> list[str]:
    ids = []
    for dev in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            if (dev / "vendor").read_text().strip() == "0x8086":
                ids.append((dev / "device").read_text().strip().lower())
        except OSError:
            continue
    return ids


def _meminfo_bytes() -> int | None:
    try:
        m = re.search(r"^MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    except OSError:
        return None
    return int(m.group(1)) * 1024 if m else None


def _cpu_name() -> str:
    try:
        m = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    except OSError:
        return ""
    return m.group(1).strip() if m else ""


def _partition_memory_bytes(partition: str) -> int | None:
    """The smallest node memory Slurm reports for a partition: a job may land on any node."""
    try:
        res = subprocess.run(["sinfo", "-h", "-p", partition, "-o", "%m"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    mib = [int(re.sub(r"\D", "", x)) for x in res.stdout.split() if re.sub(r"\D", "", x)]
    return min(mib) * 2**20 if mib else None


def host(target: Target | None, partition: str = "") -> dict | None:
    """A CPU target's memory, in the shape of a card: the model's weights and KV cache live in
    the host's RAM. All of it, not one NUMA node's: a placement bound to one node has less."""
    part = partition or (target.partition if target is not None else "")
    if target is not None and target.scheduler == "slurm":
        mem = _partition_memory_bytes(part) if part else None
        return {"key": "host", "label": f"CPU node{f' ({part})' if part else ''}", "kind": "host",
                "how": f"Slurm partition {part}, smallest node" if mem else "Slurm did not say",
                "memory_bytes": mem}
    return {"key": "host", "label": f"CPU: {_cpu_name() or 'this machine'}", "kind": "host",
            "how": "this machine's memory", "memory_bytes": _meminfo_bytes()}


def card(target: Target | None, partition: str = "", cat: dict | None = None, device: str = "") -> dict | None:
    """The card a target runs on, from its `card` setting, its partition, or the local GPU; on a
    CPU target, the host's memory."""
    if on_host(device or (target.device if target is not None else "") or "xpu"):
        return host(target, partition)
    cards = (cat or catalog()).get("cards") or {}
    def row(key: str, how: str) -> dict:
        return {"key": key, "how": how, **cards[key]}
    if target is not None and target.card:
        return row(target.card, "set on the target") if target.card in cards else None
    part = partition or (target.partition if target is not None else "")
    if part:
        for key, c in cards.items():
            if part in (c.get("partitions") or []):
                return row(key, f"partition {part}")
        return None
    if target is None or target.scheduler == "none":
        for pci in _local_pci_ids():
            for key, c in cards.items():
                if pci in [p.lower() for p in c.get("pci_ids") or []]:
                    return row(key, f"local GPU {pci}")
    return None


def budget(card_bytes: int | None, weights: int | None, framework: str, cat: dict | None = None) -> int | None:
    """Bytes left for the KV cache once the framework has taken its share and the weights,
    divided by the framework's KV overhead so the formula's bytes per token can be used as is."""
    fws = (cat or catalog()).get("frameworks") or {}
    fw = fws.get(framework) or fws.get("_default") or {}
    if not card_bytes or weights is None:
        return None
    left = int(card_bytes * float(fw.get("memory_fraction", 0.9))) - int(weights) - int(fw.get("reserve_bytes", 0))
    return int(left / float(fw.get("kv_overhead", 1.0))) if left > 0 else left


# --- rows ---------------------------------------------------------------------------------

def generate(decode: list[int], prefill: list[int], output_len: int, *, context: int | None = None,
             min_input: int = 1) -> list[dict]:
    """Capture rows covering the decode batches and prefill token counts, one pair per row.

    A row at batch b and input L captures decode at M = b and prefill at M = b x L, so the
    i-th smallest batch is paired with the i-th smallest prefill size and L = prefill / b.
    """
    d = sorted({int(x) for x in decode if int(x) > 0})
    p = sorted({int(x) for x in prefill if int(x) > 0})
    if not d or not p:
        return []
    n = max(len(d), len(p))
    d += [d[-1]] * (n - len(d))
    p += [p[-1]] * (n - len(p))
    rows, seen = [], set()
    for b, tokens in zip(d, p):
        length = max(min_input, round(tokens / b))
        if context:
            length = max(1, min(length, context - output_len))
        if (b, length) not in seen:
            seen.add((b, length))
            rows.append({"batch": b, "input_len": length, "output_len": output_len})
    for r in rows:
        r["weight"] = round(1 / len(rows), 4)
    return rows


def annotate(rows: list[dict], model: dict | None, kv_budget: int | None) -> list[dict]:
    """Each row with the shapes it captures and whether it fits."""
    out = []
    for r in rows:
        b, length, o = int(r["batch"]), int(r["input_len"]), int(r["output_len"])
        row = {**r, "decode_m": b, "prefill_m": b * length}
        ctx = (model or {}).get("context")
        per_token = (model or {}).get("kv_bytes_per_token")
        if ctx and length + o > ctx:
            row.update(fit="over context", detail=f"{length} + {o} tokens exceed the model's {ctx}")
        elif kv_budget is not None and kv_budget <= 0:
            row.update(fit="too big", detail="the weights alone leave no room for the KV cache")
        elif per_token and kv_budget is not None:
            need = b * (length + o) * per_token
            row["max_batch"] = int(kv_budget // ((length + o) * per_token))
            row.update(fit="fits" if need <= kv_budget else "too big",
                       detail=f"KV cache {need / 2**30:.1f} of {kv_budget / 2**30:.1f} GiB at the framework's "
                              "default memory share; prefill activations and the share the capture "
                              "launcher picks are not checked")
        else:
            row.update(fit="unknown", detail="needs the card's memory and a model the formula covers")
        out.append(row)
    return out


def with_precision(model: dict | None, values: dict | None, cat: dict | None = None,
                   known: set[str] | None = None) -> tuple[dict | None, dict]:
    """The model's facts at the chosen quantization and KV-cache dtype, and what the page shows
    about precision: each field's value, its parsed dtype, the checkpoint's own, and notes."""
    cat = cat or catalog()
    values = values or {}
    own = {"precision": (model or {}).get("dtype"),
           "quantization": (model or {}).get("quantization") or (model or {}).get("dtype"),
           "kv_cache": (model or {}).get("dtype")}
    choices = cat.get("precision_choices") or {}
    if known is not None:  # only what this X-Forge accepts (its STORAGE_BYTES)
        def ok(c: str) -> bool:
            d = prec.dtypes_of({"quantization": c}, cat).get("quantization")
            return d is None or d in known
        choices = {k: [c for c in v if ok(c)] for k, v in choices.items()}
    block = {"fields": {}, "problems": prec.problems(values, cat), "notes": [], "choices": choices}
    if known is not None and not block["problems"]:
        for key, dtype in prec.dtypes_of(values, cat).items():
            if dtype not in known:
                block["problems"].append(f"{prec.LABELS[key]}: this X-Forge does not know {dtype} "
                                         "(frontend/dtypes.py)")
    for key in prec.FIELDS:
        v = values.get(key) or "auto"
        block["fields"][key] = {"value": v, "checkpoint": own[key], "label": prec.LABELS[key]}
    if block["problems"]:
        return model, block
    for key, dtype in prec.dtypes_of(values, cat).items():
        if n := prec.packed(dtype, cat):
            block["notes"].append(f"{prec.LABELS[key]} {dtype}: {n} values per byte, stored packed; "
                                  "the framework must run it packed, or the run stops and says so")
    if model is None:
        return model, block
    model = dict(model)
    w = values.get("quantization")
    if not prec.is_auto(w):
        scheme, dtype = prec.parse_quantization(w, cat)
        if dtype is None:
            block["notes"].append(f"Quantization {w}: a scheme without a dtype; sized as the checkpoint is published")
        elif model.get("quantization"):
            block["notes"].append(f"Weights sized as the checkpoint is published ({model['quantization']}); "
                                  f"converting it to {dtype} is not sized")
        elif model.get("params_total"):
            model["weights_bytes"] = int(model["params_total"] * prec.bytes_of(dtype, cat))
            block["notes"].append(f"Weights sized at {dtype}: {model['params_total']:,} parameters "
                                  f"x {prec.bytes_of(dtype, cat)} B")
        else:
            block["notes"].append("Weights sized as the checkpoint is published: its parameter count is not known")
    kv = values.get("kv_cache")
    if not prec.is_auto(kv) and model.get("formula") and model.get("value_bytes"):
        b = prec.bytes_of(prec.canonical(kv, cat), cat)
        model["kv_bytes_per_token"] = int(model["kv_bytes_per_token"] * b / model["value_bytes"])
        block["notes"].append(f"KV cache sized at {prec.canonical(kv, cat)} ({b} B per value)")
    return model, block


def plan(settings: Settings, *, model: str, framework: str = "", target: str = "", partition: str = "", device: str = "",
         card_memory_gib: float | None = None, rows: list[dict] | None = None,
         decode: list[int] | None = None, prefill: list[int] | None = None,
         output_len: int | None = None, precision: dict | None = None,
         known_dtypes: set[str] | None = None) -> dict:
    """The model's facts, the card, and the rows annotated: what the model page shows."""
    cat = catalog()
    d = settings.defaults
    framework = framework or d.framework
    tgt = settings.targets.get(target or d.target)
    model_facts, error = None, ""
    if model.strip():
        try:
            model_facts = facts(fetch(model, settings), cat)
        except SizingError as e:
            error = str(e)
    model_facts, precision_block = with_precision(model_facts, precision, cat, known_dtypes)
    found = card(tgt, partition, cat, device=(tgt.device if tgt is not None and tgt.device else device))
    card_bytes = int(card_memory_gib * 2**30) if card_memory_gib else (found or {}).get("memory_bytes")
    kv_budget = budget(card_bytes, (model_facts or {}).get("weights_bytes"), framework, cat)
    if rows is None:
        o = output_len or d.output_len
        rows = generate(decode or d.decode_batches, prefill or d.prefill_tokens, o,
                        context=(model_facts or {}).get("context"), min_input=d.min_input_len) \
            if (decode or prefill) else [{"batch": d.batch, "input_len": d.input_len, "output_len": o, "weight": 1.0}]
    return {"model": model_facts, "error": error, "precision": precision_block,
            "card": found, "card_bytes": card_bytes,
            "kv_budget_bytes": kv_budget, "rows": annotate(rows, model_facts, kv_budget)}
