"""Exercise fixture publication using only synthetic local inputs."""

__docformat__ = "restructuredtext"

from pathlib import Path

import build_test_data as builder
import numpy as np
import onnx
import pytest
from benchmark_utils import get_model_data_path, report_key
from utils import load_test_inputs


def _make_corpus(root: Path) -> list[Path]:
    category = root / "demo"
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 1])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1])],
    )
    models = []
    for name in ("a", "b"):
        path = category / "onnx" / name / "same.onnx"
        path.parent.mkdir(parents=True)
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
            path,
        )
        models.append(path)
    (category / "case.vnnlib").write_text(
        "(declare-const X_0 Real)\n(declare-const Y_0 Real)\n"
        "(assert (>= X_0 -1.0))\n(assert (<= X_0 1.0))\n(assert (<= Y_0 0.0))\n"
    )
    (category / "instances.csv").write_text(
        "onnx/a/same.onnx,case.vnnlib,5\nonnx/b/same.onnx,case.vnnlib,5\n"
    )
    return models


def test_generated_fixtures_preserve_nested_names_and_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "inputs"
    models = _make_corpus(source)
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    output = tmp_path / "fixtures"
    monkeypatch.setenv("VNNCOMP_EXPANDED_ROOT", str(source))
    assert builder.build_test_data(None, output) == 2
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setenv("SLIMONNX_TEST_DATA_ROOT", str(output))
    for folder, model in zip(("a", "b"), models, strict=True):
        fixture = get_model_data_path(model, source)
        assert fixture == output / "demo" / folder / "same.npz"
        assert report_key(model) == Path("demo") / folder / "same.json"
        inputs = load_test_inputs(str(model))
        np.testing.assert_array_equal(np.asarray(inputs).reshape(-1), [-1.0, 1.0])
        with np.load(fixture, allow_pickle=True) as stored:
            case = stored["case"].item()
            assert case["lower"]["outputs"][0].item() == 0
            assert case["upper"]["outputs"][0].item() == 1
    with pytest.raises(FileExistsError):
        builder.build_test_data(source, output)
    monkeypatch.setenv("SLIMONNX_TEST_DATA_ROOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="missing configured"):
        get_model_data_path(models[0], source)


def test_invalid_input_and_interrupted_build_leave_no_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    models = _make_corpus(source)
    output = tmp_path / "fixtures"
    alias = tmp_path / "link"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="protected"):
        builder.build_test_data(source, alias / "bad")
    assert not (source / "bad").exists()
    calls = []

    def incomplete(model, *args):
        calls.append(model)
        if len(calls) == 2:
            raise OSError("interrupted")
        (args[-1] / "same.npz").touch()
        return True

    monkeypatch.setattr(builder, "generate_data_from_vnnlib", incomplete)
    with pytest.raises(OSError, match="interrupted"):
        builder.build_test_data(source, output)
    assert calls == models
    assert not output.exists()
    assert not list(tmp_path.glob(".*-data-*"))
    outside = tmp_path / "unrelated"
    outside.write_bytes(b"protected")
    (source / "demo" / "escape.onnx").symlink_to(outside)
    for name in ("../unrelated", str(outside), "escape.onnx"):
        (source / "demo/instances.csv").write_text(f"{name},case.vnnlib,5\n")
        with pytest.raises(ValueError, match="benchmark member"):
            builder.build_test_data(source, output)
        assert not output.exists()
    assert outside.read_bytes() == b"protected"
