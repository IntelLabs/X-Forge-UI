"""Model sizing: formula, card lookup, row pairing and the endpoint, with no network or GPU."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from xe_forge_ui import config, precision, sizing
from xe_forge_ui.app import create_app
from xe_forge_ui.config import Settings, Target

# Qwen2.5-7B-Instruct's config.json and parameter count, as Hugging Face serves them.
QWEN7B = {
    "config": {"model_type": "qwen2", "num_hidden_layers": 28, "num_attention_heads": 28,
               "num_key_value_heads": 4, "hidden_size": 3584, "max_position_embeddings": 32768,
               "torch_dtype": "bfloat16"},
    "params": {"BF16": 7615616512}, "revision": "a09a354", "source": "Hugging Face",
}


def test_standard_model_facts():
    f = sizing.facts(QWEN7B)
    assert f["formula"] and f["kv_bytes_per_token"] == 2 * 28 * 4 * 128 * 2 == 57344
    assert f["weights_bytes"] == 7615616512 * 2 and f["context"] == 32768


def test_other_architectures_need_measuring():
    lfm = {"config": {"model_type": "lfm2", "num_hidden_layers": 16, "num_attention_heads": 32,
                      "num_key_value_heads": 8, "hidden_size": 2048}}
    f = sizing.facts(lfm)
    assert not f["formula"] and f["kv_bytes_per_token"] is None and "measuring" in f["reason"]
    vl = {"config": {"model_type": "qwen2_vl", "text_config": {"model_type": "qwen2_vl_text",
                                                               "num_hidden_layers": 2}}}
    assert not sizing.facts(vl)["formula"]


def test_rows_pair_decode_batches_with_prefill_sizes():
    rows = sizing.generate([32, 1, 8], [4096, 16384, 8192], 256, context=32768, min_input=64)
    assert [(r["batch"], r["input_len"], r["batch"] * r["input_len"]) for r in rows] == \
        [(1, 4096, 4096), (8, 1024, 8192), (32, 512, 16384)]
    assert abs(sum(r["weight"] for r in rows) - 1) < 0.01
    # More batches than sizes: the largest size is reused; inputs stay within context.
    rows = sizing.generate([1, 64], [2048], 256, context=1024, min_input=64)
    assert [(r["batch"], r["input_len"]) for r in rows] == [(1, 768), (64, 64)]


def test_fit_from_budget():
    f = sizing.facts(QWEN7B)
    left = sizing.budget(34242297856, f["weights_bytes"], "vllm")
    rows = sizing.annotate([{"batch": 8, "input_len": 4096, "output_len": 256, "weight": 1},
                            {"batch": 512, "input_len": 4096, "output_len": 256, "weight": 1},
                            {"batch": 1, "input_len": 32768, "output_len": 256, "weight": 1}], f, left)
    assert rows[0]["fit"] == "fits" and rows[0]["decode_m"] == 8 and rows[0]["prefill_m"] == 32768
    assert rows[1]["fit"] == "too big" and rows[0]["max_batch"] == rows[1]["max_batch"] < 512
    assert rows[2]["fit"] == "over context"
    assert sizing.annotate([{"batch": 1, "input_len": 1, "output_len": 32}], f, None)[0]["fit"] == "unknown"
    assert sizing.annotate([{"batch": 1, "input_len": 1, "output_len": 32}], f, -1)[0]["fit"] == "too big"


def _cluster_partitions(ui_home):
    """A cluster's own partition names, in the person's sizing.yaml: the shipped catalog has none."""
    ui_home.mkdir(parents=True, exist_ok=True)
    (config.home_dir() / "sizing.yaml").write_text(
        "cards:\n  arc-pro-b70: {partitions: [gpu-big]}\n  arc-pro-b50: {partitions: [gpu-small]}\n")


def test_card_from_setting_partition_or_unknown(monkeypatch, ui_home):
    _cluster_partitions(ui_home)
    assert sizing.card(Target(card="arc-pro-b50"))["key"] == "arc-pro-b50"
    assert sizing.card(Target(scheduler="slurm", partition="gpu-big"))["memory_bytes"] == 34242297856
    assert sizing.card(Target(scheduler="slurm"), "gpu-small")["key"] == "arc-pro-b50"
    assert sizing.card(Target(scheduler="slurm", partition="other")) is None
    monkeypatch.setattr(sizing, "_local_pci_ids", lambda: ["0xe223"])
    assert sizing.card(Target())["key"] == "arc-pro-b70"
    monkeypatch.setattr(sizing, "_local_pci_ids", lambda: [])
    assert sizing.card(Target()) is None


def test_own_catalog_overrides(ui_home):
    ui_home.mkdir(parents=True, exist_ok=True)
    (config.home_dir() / "sizing.yaml").write_text(
        "cards:\n  mine: {label: Mine, memory_bytes: 1000, partitions: [p1]}\n"
        "  arc-pro-b50: {memory_bytes: 5}\n")
    cat = sizing.catalog()
    assert cat["cards"]["mine"]["label"] == "Mine"
    assert cat["cards"]["arc-pro-b50"] == {**cat["cards"]["arc-pro-b50"], "memory_bytes": 5, "label": "Intel Arc Pro B50"}
    assert sizing.card(Target(scheduler="slurm", partition="p1"))["key"] == "mine"


def test_local_model_directory(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(QWEN7B["config"]))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 123}}))
    sizing._cache.clear()
    assert sizing.facts(sizing.fetch(str(tmp_path), Settings()))["weights_bytes"] == 123


def test_endpoint(ui_home, monkeypatch):
    _cluster_partitions(ui_home)
    monkeypatch.setattr(sizing, "fetch", lambda model, settings: QWEN7B)
    s = Settings()
    s.targets["slurm"] = Target(scheduler="slurm", partition="gpu-big")
    monkeypatch.setattr(sizing, "_local_pci_ids", lambda: [])
    client = TestClient(create_app(s))
    body = {"model": "Qwen/Qwen2.5-7B-Instruct", "framework": "vllm", "target": "slurm"}
    out = client.post("/api/sizing", json={**body, "decode": [1, 8], "prefill": [4096, 8192], "output_len": 64}).json()
    assert out["card"]["key"] == "arc-pro-b70" and [r["fit"] for r in out["rows"]] == ["fits", "fits"]
    out = client.post("/api/sizing", json={**body, "rows": [{"batch": 4, "input_len": 100, "output_len": 32}]}).json()
    assert out["rows"][0]["prefill_m"] == 400
    out = client.post("/api/sizing", json={**body, "target": "local", "card_memory_gib": 8}).json()
    assert out["card_bytes"] == 8 * 2**30 and out["rows"][0]["fit"] == "too big"
    assert client.post("/api/sizing", json={**body, "rows": [{"batch": "x"}]}).status_code == 400


def test_precision_parses_as_xe_forge_does():
    cat = sizing.catalog()
    assert precision.canonical("bf16", cat) == "bfloat16"
    assert precision.parse_quantization("gptq:int4", cat) == ("gptq", "int4")
    assert precision.parse_quantization("awq", cat) == ("awq", None)
    assert precision.parse_quantization("auto", cat) == (None, None)
    bad = precision.problems({"precision": "bf17", "quantization": "gptq:int9", "kv_cache": "auto"}, cat)
    assert len(bad) == 2 and bad[0].startswith("Compute") and bad[1].startswith("Quantization")
    # Config-file spellings are sizes, not names Xe-Forge accepts.
    assert precision.problems({"kv_cache": "BF16"}, cat)


def test_checkpoint_quantization_is_read_from_config():
    fp8 = {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}
    assert precision.checkpoint_quantization(fp8) == "fp8:float8_e4m3fn"
    assert precision.checkpoint_quantization({"quantization_config": {"quant_method": "gptq", "bits": 4}}) == "gptq:int4"
    assert precision.checkpoint_quantization({"torch_dtype": "bfloat16"}) is None
    f = sizing.facts({**QWEN7B, "config": {**QWEN7B["config"], **fp8}})
    assert f["quantization"] == "fp8:float8_e4m3fn"


def test_weights_and_kv_dtypes_change_the_fit():
    f = sizing.facts(QWEN7B)
    at, block = sizing.with_precision(f, {"quantization": "int8", "kv_cache": "fp8"})
    assert block["problems"] and at == f  # fp8 is not a dtype name: nothing resized
    at, block = sizing.with_precision(f, {"quantization": "int8", "kv_cache": "float8_e4m3fn"})
    assert not block["problems"] and at["weights_bytes"] == 7615616512
    assert at["kv_bytes_per_token"] == f["kv_bytes_per_token"] // 2
    assert block["fields"]["quantization"] == {"value": "int8", "checkpoint": "bfloat16", "label": "Quantization"}
    # A quantized checkpoint keeps its published size.
    q = {**f, "quantization": "fp8:float8_e4m3fn", "weights_bytes": 123}
    assert sizing.with_precision(q, {"quantization": "int4"})[0]["weights_bytes"] == 123


def test_sub_byte_dtypes_size_and_say_they_are_packed():
    cat = sizing.catalog()
    assert precision.canonical("int2", cat) == "int2" and precision.packed("int2", cat) == 4
    assert precision.packed("int8", cat) is None and precision.parse_quantization("hqq:int2", cat) == ("hqq", "int2")
    f = sizing.facts(QWEN7B)
    at, block = sizing.with_precision(f, {"precision": "int2", "quantization": "int2", "kv_cache": "int2"})
    assert not block["problems"] and at["weights_bytes"] == 7615616512 // 4
    assert at["kv_bytes_per_token"] == f["kv_bytes_per_token"] // 8
    assert sum("stored packed" in n for n in block["notes"]) == 3


def test_xe_forge_dtype_list_is_read_from_its_source(tmp_path):
    src = tmp_path / "src" / "x_forge" / "frontend"
    src.mkdir(parents=True)
    (src / "dtypes.py").write_text('X = 1\nSTORAGE_BYTES = {\n    "float32": 4, "int4": 0.5,\n}\nY = {"int2": 1}\n')
    assert precision.forge_dtypes(tmp_path) == {"float32", "int4"}
    assert precision.forge_dtypes(tmp_path / "nowhere") is None


def test_spec_editor_accepts_sub_byte_inputs_with_a_packing_note():
    from xe_forge_ui import spec
    res = spec.validate({"inputs": {"x": {"shape": ["M", "K"], "dtype": "int2"}}, "v": [{"params": ["x"], "dims": {"M": 1, "K": 8}}]})
    note = [w for w in res["warnings"] if "sub-byte" in w]
    assert note and "4 values per uint8" in note[0]
    assert not [w for w in res["warnings"] if "not a dtype" in w]
