import pytest
import yaml

from xe_forge_ui import spec, templates

BUILTINS = ["pytorch-model", "triton-gemm", "triton-gemm-gelu", "triton-rmsnorm", "sycl-rmsnorm"]


def test_builtins_listed(settings):
    names = [t["name"] for t in templates.list_all(settings)]
    assert set(BUILTINS) <= set(names)
    assert all(not t.get("error") for t in templates.list_all(settings))


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_renders_with_defaults(settings, name):
    out = templates.render(name, {}, settings)
    assert out["kernel"] and out["kernel_filename"].startswith(out["kernel_name"])
    compile(out["kernel"], out["kernel_filename"], "exec")  # .cpp kernels are Python too
    if out["reference"]:
        compile(out["reference"], "reference.py", "exec")
    if out["spec"]:
        res = spec.parse(out["spec"])
        assert res["ok"], res["errors"]


def test_params_reach_the_files(settings):
    out = templates.render("triton-gemm", {"M": 128, "N": 256, "K": 64}, settings)
    dims = yaml.safe_load(out["spec"])["bench-xpu"][0]["dims"]  # ci is a fixed smoke shape
    assert (dims["M"], dims["N"], dims["K"]) == (128, 256, 64)


def test_extends_overrides_only_the_block(settings):
    base = templates.render("triton-gemm", {}, settings)["kernel"]
    gelu = templates.render("triton-gemm-gelu", {}, settings)
    assert "erf" in gelu["kernel"] and "erf" not in base
    assert gelu["kernel_name"] != "gemm"
    meta = templates.resolve("triton-gemm-gelu", settings)
    assert {p["name"] for p in meta["params"]} >= {"M", "N", "K"}  # inherited


def test_user_template_extending_a_builtin(settings):
    files = {
        "kernel.py.j2": '{% extends "triton-gemm/kernel.py.j2" %}\n'
                        "{% block epilogue %}\n    acc = acc * {{ SCALE }}\n{% endblock %}\n",
    }
    meta = {"description": "scaled", "dsl": "triton", "extends": "triton-gemm",
            "kernel_name": "gemm_scaled",
            "params": [{"name": "SCALE", "type": "float", "default": 0.5}]}
    templates.save("gemm-scaled", meta, files, settings)
    out = templates.render("gemm-scaled", {}, settings)
    assert "acc = acc * 0.5" in out["kernel"]
    assert out["spec"] and out["reference"]  # inherited from the parent
    with pytest.raises(ValueError):
        templates.delete("triton-gemm", settings)  # built-in
    templates.delete("gemm-scaled", settings)


def test_save_rejects_bad_input(settings):
    with pytest.raises(ValueError):
        templates.save("triton-gemm", {}, {}, settings)  # built-in name
    with pytest.raises(ValueError):
        templates.save("Bad Name", {}, {}, settings)
    with pytest.raises(ValueError):
        templates.save("x", {}, {"../evil": ""}, settings)
    with pytest.raises(KeyError):
        templates.save("x", {"extends": "missing"}, {}, settings)


def test_extends_cycle_is_rejected(settings):
    templates.save("a", {"params": []}, {"kernel.py.j2": "x = 1\n"}, settings)
    templates.save("b", {"extends": "a"}, {}, settings)
    with pytest.raises(ValueError):
        templates.save("a", {"extends": "b"}, {"kernel.py.j2": "x = 1\n"}, settings,
                       overwrite=True)


def test_sandbox_blocks_attribute_escape(settings):
    templates.save("evil", {"params": []},
                   {"kernel.py.j2": "{{ ''.__class__.__mro__[1].__subclasses__() }}"}, settings)
    with pytest.raises(ValueError):
        templates.render("evil", {}, settings)


def test_raw_preserves_cpp_braces():
    src = "auto f = [&]{ return x{{1}}; };"
    assert templates.raw(src).startswith("{% raw %}")
    with pytest.raises(ValueError):
        templates.raw("{% endraw %}")


@pytest.mark.parametrize("name", ["triton-rmsnorm", "sycl-rmsnorm"])
def test_rmsnorm_bytes_follow_the_dtype(settings, name):
    """One read of X and one write of the output: 2 bytes an element each in bf16/fp16, 4 in fp32."""
    for dtype, per in (("bfloat16", 4), ("float16", 4), ("float32", 8)):
        spec = yaml.safe_load(templates.render(name, {"dtype": dtype}, settings)["spec"])
        assert spec["bench-xpu"][0]["bytes"] == f"{per}*NUM_TOKENS*HIDDEN", dtype
