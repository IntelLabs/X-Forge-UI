from pathlib import Path

import pytest
import yaml

from xe_forge_ui import spec

from .conftest import FIXTURES, real_xe_forge_root


def test_fixture_spec_is_valid():
    res = spec.parse((FIXTURES / "rms_norm.yaml").read_text())
    assert res["ok"], res["errors"]
    assert "ci" in res["variants"] and "bench-gpu" in res["variants"]


def test_render_roundtrip():
    data = yaml.safe_load((FIXTURES / "rms_norm.yaml").read_text())
    again = yaml.safe_load(spec.render(data))
    assert again == data


def test_errors_are_specific():
    bad = {
        "inputs": {"X": {"shape": ["N", "D"], "dtype": "bfloat16"}},
        "ci": [{"params": ["X", "Y"], "dims": {"N": 4, "D": "wide"}, "flop": "2*N*D;rm"}],
        "default_variant": "nope",
    }
    errs = " | ".join(spec.validate(bad)["errors"])
    assert "'Y' is not declared" in errs
    assert "dims.D: sizes a tensor" in errs
    assert "flop" in errs
    assert "default_variant" in errs


def test_non_shape_dims_may_be_any_scalar():
    ok = {
        "inputs": {"X": {"shape": ["N"], "dtype": "float32"}},
        "ci": [{"params": ["X"], "dims": {"N": 8, "SCALE": 0.5, "SHAPE": [8]}}],
    }
    assert spec.validate(ok)["ok"]


def test_parse_reports_yaml_errors():
    res = spec.parse("inputs: [unclosed")
    assert not res["ok"] and res["errors"]


def _xe_forge_specs():
    root = real_xe_forge_root()
    if root is None:
        return []
    files = sorted(root.glob("test_kernels/*.yaml")) + sorted(root.glob("scripts/**/*.yaml"))
    # only files that are specs: Xe-Forge's loader requires `inputs`
    return [f for f in files if isinstance(yaml.safe_load(f.read_text()), dict)
            and "inputs" in yaml.safe_load(f.read_text())]


@pytest.mark.skipif(real_xe_forge_root() is None, reason="no Xe-Forge checkout to compare with")
@pytest.mark.parametrize("path", _xe_forge_specs(), ids=lambda p: Path(p).name)
def test_contract_every_xe_forge_spec_validates(path):
    """If Xe-Forge's own specs stop validating, the UI's mirror of the format has drifted."""
    res = spec.parse(path.read_text())
    assert res["ok"], res["errors"]
