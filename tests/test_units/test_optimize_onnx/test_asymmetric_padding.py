"""Check spatial padding semantics on optimized graphs at the public boundary."""

__docformat__ = "restructuredtext"

import numpy as np
import onnx
import pytest
from _helpers import (
    assert_models_equivalent,
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
)
from onnx import helper

from slimonnx import OptimizationConfig, SlimONNX
from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._onnx_attrs import get_onnx_attrs


@pytest.mark.parametrize("opset", [10, 11, 21])
@pytest.mark.parametrize(
    ("shape", "kernel", "pads", "strides", "out"),
    [
        ((32, 32), (5, 5), (1, 1, 2, 2), (2, 2), (16, 16)),
        ((7, 10), (3, 4), (2, 0, 1, 3), (1, 2), (8, 5)),
    ],
)
def test_conv_uses_one_explicit_pad_and_preserves_boundary_outputs(
    opset, shape, kernel, pads, strides, out
):
    x = create_tensor_value_info("Y_padded", "float32", [1, 3, *shape])
    y = create_tensor_value_info("Y", "float32", [1, 2, *out])
    weight = np.arange(6 * np.prod(kernel), dtype=np.float32).reshape(2, 3, *kernel)
    conv = helper.make_node("Conv", [x.name, "Y_pads"], ["Y"], pads=pads, strides=strides)
    model = create_minimal_onnx_model([conv], [x], [y], [create_initializer("Y_pads", weight)])
    model.opset_import[0].version = opset
    original = model.SerializeToString()
    inputs = np.random.default_rng(0).integers(-8, 9, size=(1, 3, *shape)).astype(np.float32)

    optimized = SlimONNX().slim_model(
        model, OptimizationConfig(remove_redundant_operations=True, constant_folding=True)
    )
    assert model.SerializeToString() == original
    for graph in (optimized, optimize_onnx(optimized, remove_redundant_operations=True)):
        onnx.checker.check_model(graph)
        assert [n.op_type for n in graph.graph.node] == ["Pad", "Conv"]
        pad, conv = graph.graph.node
        assert len(pad.input) == (2 if opset >= 11 else 1)
        assert conv.input[0] == pad.output[0]
        assert (
            get_onnx_attrs(conv, {t.name: t for t in graph.graph.initializer})["pads"] == (0,) * 4
        )
        assert_models_equivalent(model, graph, {x.name: inputs}, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("op", "attrs", "expected"),
    [
        ("ConvTranspose", {}, ["ConvTranspose", "Slice"]),
        ("MaxPool", {}, ["Pad", "MaxPool"]),
        ("AveragePool", {"count_include_pad": 0}, ["AveragePool"]),
        ("AveragePool", {"count_include_pad": 1}, ["Pad", "AveragePool"]),
        ("MaxPool", {"ceil_mode": 1}, ["MaxPool"]),
    ],
)
def test_boundary_values_survive_pooling_and_transpose(op, attrs, expected):
    pads = (1, 0, 0, 1)
    x = create_tensor_value_info("X", "float32", [1, 1, 3, 4])
    y = create_tensor_value_info("Y", "float32", [1, 1, 3, 4])
    weights = [create_initializer("W", [[[[1, 2], [3, 4]]]])] if op == "ConvTranspose" else []
    args = ["X", *(t.name for t in weights)]
    node = helper.make_node(op, args, ["Y"], kernel_shape=[2, 2], pads=pads, **attrs)
    model = create_minimal_onnx_model([node], [x], [y], weights)
    inputs = -np.arange(1, 13, dtype=np.float32).reshape(1, 1, 3, 4)

    optimized = optimize_onnx(model)
    onnx.checker.check_model(optimized)
    assert [n.op_type for n in optimized.graph.node] == expected
    assert_models_equivalent(model, optimized, {"X": inputs}, atol=0, rtol=0)
