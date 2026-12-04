"""Behavioral contracts for BatchNorm and convolution-family fusion."""

__docformat__ = "restructuredtext"

import numpy as np
import pytest
from _helpers import (
    assert_models_equivalent,
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
    graph_payload,
)
from onnx import helper

from slimonnx.optimize_onnx import optimize_onnx


def _make_bn_convolution_model(
    op_type: str,
    *,
    bn_first: bool,
    kernel: int = 2,
    strides: tuple[int, int] = (1, 1),
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    output_padding: tuple[int, int] = (0, 0),
    bn_bias: float = 3.0,
    bn_mean: float = 1.0,
) -> tuple:
    """Build a one-channel BN/Conv-family model with nontrivial parameters."""
    input_size = 3 if op_type == "Conv" else 2
    if op_type == "Conv":
        output_size = (input_size + pads[0] + pads[2] - kernel) // strides[0] + 1
    else:
        output_size = (input_size - 1) * strides[0] - pads[0] - pads[2] + kernel + output_padding[0]

    x = create_tensor_value_info("X", "float32", [1, 1, input_size, input_size])
    y = create_tensor_value_info("Y", "float32", [1, 1, output_size, output_size])
    weight = np.arange(1, kernel * kernel + 1, dtype=np.float32).reshape(1, 1, kernel, kernel)
    initializers = [
        create_initializer("W", weight),
        create_initializer("B", np.array([5.0], dtype=np.float32)),
        create_initializer("scale", np.array([2.0], dtype=np.float32)),
        create_initializer("bn_bias", np.array([bn_bias], dtype=np.float32)),
        create_initializer("mean", np.array([bn_mean], dtype=np.float32)),
        create_initializer("var", np.array([4.0], dtype=np.float32)),
    ]
    op_kwargs = {
        "kernel_shape": [kernel, kernel],
        "pads": list(pads),
        "strides": list(strides),
    }
    if op_type == "ConvTranspose":
        op_kwargs["output_padding"] = list(output_padding)

    bn = helper.make_node(
        "BatchNormalization",
        ["X" if bn_first else "C", "scale", "bn_bias", "mean", "var"],
        ["Z" if bn_first else "Y"],
        epsilon=1e-5,
    )
    convolution = helper.make_node(
        op_type,
        ["Z" if bn_first else "X", "W", "B"],
        ["Y" if bn_first else "C"],
        **op_kwargs,
    )
    nodes = [bn, convolution] if bn_first else [convolution, bn]
    model = create_minimal_onnx_model(nodes, [x], [y], initializers)
    values = np.arange(input_size * input_size, dtype=np.float32).reshape(
        1, 1, input_size, input_size
    )
    return model, {"X": values}


@pytest.mark.parametrize(
    ("op_type", "bn_first", "flag"),
    [
        pytest.param("Conv", False, "fuse_conv_bn", id="conv_then_bn"),
        pytest.param("Conv", True, "fuse_bn_conv", id="bn_then_conv"),
        pytest.param(
            "ConvTranspose",
            False,
            "fuse_conv_transpose_bn",
            id="convtranspose_then_bn",
        ),
    ],
)
def test_exact_fusions_reduce_to_one_equivalent_node(op_type, bn_first, flag):
    """Fuse supported BN/convolution orders without changing outputs."""
    model, inputs = _make_bn_convolution_model(op_type, bn_first=bn_first)

    optimized = optimize_onnx(model, **{flag: True})

    assert [node.op_type for node in optimized.graph.node] == [op_type]
    assert_models_equivalent(model, optimized, inputs)


def test_bn_conv_with_padding_is_an_atomic_noop():
    """Keep padded BN->Conv unchanged because its boundary bias is spatial."""
    model, inputs = _make_bn_convolution_model("Conv", bn_first=True, pads=(1, 1, 1, 1))

    optimized = optimize_onnx(model, fuse_bn_conv=True)

    assert graph_payload(optimized) == graph_payload(model)
    assert_models_equivalent(model, optimized, inputs)


def test_bn_convtranspose_general_intercept_is_an_atomic_noop():
    """Reject the historical unsound general BN->ConvTranspose fusion."""
    model, inputs = _make_bn_convolution_model("ConvTranspose", bn_first=True)

    optimized = optimize_onnx(model, fuse_bn_conv_transpose=True)

    assert graph_payload(optimized) == graph_payload(model)
    assert_models_equivalent(model, optimized, inputs)


def test_bn_convtranspose_fuses_general_geometry_with_zero_intercept():
    """Fuse arbitrary supported geometry when BatchNorm contributes no intercept."""
    model, inputs = _make_bn_convolution_model(
        "ConvTranspose",
        bn_first=True,
        strides=(2, 2),
        output_padding=(1, 1),
        bn_bias=0.0,
        bn_mean=0.0,
    )

    optimized = optimize_onnx(model, fuse_bn_conv_transpose=True)

    assert [node.op_type for node in optimized.graph.node] == ["ConvTranspose"]
    assert_models_equivalent(model, optimized, inputs)


def test_bn_convtranspose_fuses_pointwise_nonzero_intercept():
    """Fuse a nonzero intercept only for a pointwise one-to-one transpose."""
    model, inputs = _make_bn_convolution_model("ConvTranspose", bn_first=True, kernel=1)

    optimized = optimize_onnx(model, fuse_bn_conv_transpose=True)

    assert [node.op_type for node in optimized.graph.node] == ["ConvTranspose"]
    assert_models_equivalent(model, optimized, inputs)


def test_conv_bn_fusion_preserves_shared_initializer_consumer():
    """Copy shared Conv parameters before one branch absorbs BatchNorm."""
    x = create_tensor_value_info("X", "float32", [1, 1, 1, 1])
    outputs = [
        create_tensor_value_info("fused", "float32", [1, 1, 1, 1]),
        create_tensor_value_info("sibling", "float32", [1, 1, 1, 1]),
    ]
    initializers = [
        create_initializer("W", np.array([[[[2.0]]]], dtype=np.float32)),
        create_initializer("B", np.array([0.5], dtype=np.float32)),
        create_initializer("scale", np.array([3.0], dtype=np.float32)),
        create_initializer("bn_bias", np.array([1.0], dtype=np.float32)),
        create_initializer("mean", np.array([0.25], dtype=np.float32)),
        create_initializer("var", np.array([2.0], dtype=np.float32)),
    ]
    nodes = [
        helper.make_node("Conv", ["X", "W", "B"], ["conv_out"]),
        helper.make_node(
            "BatchNormalization",
            ["conv_out", "scale", "bn_bias", "mean", "var"],
            ["fused"],
        ),
        helper.make_node("Conv", ["X", "W", "B"], ["sibling"]),
    ]
    model = create_minimal_onnx_model(nodes, [x], outputs, initializers)

    optimized = optimize_onnx(model, fuse_conv_bn=True, has_batch_dim=False)

    assert [node.op_type for node in optimized.graph.node] == ["Conv", "Conv"]
    assert_models_equivalent(
        model,
        optimized,
        {"X": np.array([[[[4.0]]]], dtype=np.float32)},
    )
