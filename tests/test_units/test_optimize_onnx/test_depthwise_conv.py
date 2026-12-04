"""Behavioral contracts for depthwise Conv and BatchNorm fusion."""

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
from onnx import helper, numpy_helper

from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._depthwise_conv import _is_depthwise_conv


def _make_depthwise_bn_model(
    *,
    bn_first: bool,
    kernel: int = 2,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    with_bias: bool = True,
) -> tuple:
    """Build a two-channel depthwise BN/Conv model with nontrivial parameters."""
    channels = 2
    input_size = 3
    output_size = input_size + pads[0] + pads[2] - kernel + 1
    x = create_tensor_value_info("X", "float32", [1, channels, input_size, input_size])
    y = create_tensor_value_info("Y", "float32", [1, channels, output_size, output_size])
    weight = np.arange(1, channels * kernel * kernel + 1, dtype=np.float32).reshape(
        channels, 1, kernel, kernel
    )
    initializers = [
        create_initializer("W", weight),
        create_initializer("scale", np.array([2.0, 0.5], dtype=np.float32)),
        create_initializer("bn_bias", np.array([3.0, -2.0], dtype=np.float32)),
        create_initializer("mean", np.array([1.0, -1.0], dtype=np.float32)),
        create_initializer("var", np.array([4.0, 1.0], dtype=np.float32)),
    ]
    conv_inputs = ["Z" if bn_first else "X", "W"]
    if with_bias:
        initializers.append(create_initializer("B", np.array([5.0, -3.0], dtype=np.float32)))
        conv_inputs.append("B")
    bn = helper.make_node(
        "BatchNormalization",
        ["X" if bn_first else "C", "scale", "bn_bias", "mean", "var"],
        ["Z" if bn_first else "Y"],
        epsilon=1e-5,
    )
    conv = helper.make_node(
        "Conv",
        conv_inputs,
        ["Y" if bn_first else "C"],
        group=channels,
        kernel_shape=[kernel, kernel],
        pads=list(pads),
    )
    nodes = [bn, conv] if bn_first else [conv, bn]
    model = create_minimal_onnx_model(nodes, [x], [y], initializers)
    values = np.arange(channels * input_size * input_size, dtype=np.float32).reshape(
        1, channels, input_size, input_size
    )
    return model, {"X": values}


@pytest.mark.parametrize(
    ("weight_shape", "group", "expected"),
    [
        pytest.param((2, 1, 2, 2), 2, True, id="depthwise"),
        pytest.param((2, 2, 2, 2), 1, False, id="regular"),
        pytest.param((4, 2, 2, 2), 2, False, id="grouped"),
    ],
)
def test_depthwise_detection_requires_one_input_channel_per_output(weight_shape, group, expected):
    """Classify only the exact depthwise weight/group geometry."""
    node = helper.make_node("Conv", ["X", "W"], ["Y"], group=group)
    weight = create_initializer("W", np.ones(weight_shape, dtype=np.float32))

    assert _is_depthwise_conv(node, {"W": weight}) is expected


@pytest.mark.parametrize(
    ("bn_first", "flag"),
    [
        pytest.param(False, "fuse_depthwise_conv_bn", id="depthwise_then_bn"),
        pytest.param(True, "fuse_bn_depthwise_conv", id="bn_then_depthwise"),
    ],
)
def test_unpadded_depthwise_fusions_are_numerically_exact(bn_first, flag):
    """Fuse both unpadded directions using the complete affine bias formula."""
    model, inputs = _make_depthwise_bn_model(bn_first=bn_first)

    optimized = optimize_onnx(model, **{flag: True})

    assert [node.op_type for node in optimized.graph.node] == ["Conv"]
    assert_models_equivalent(model, optimized, inputs)


def test_bn_depthwise_padding_is_an_atomic_noop():
    """Keep padded BN->depthwise Conv unchanged at spatial boundaries."""
    model, inputs = _make_depthwise_bn_model(bn_first=True, pads=(1, 1, 1, 1))

    optimized = optimize_onnx(model, fuse_bn_depthwise_conv=True)

    assert graph_payload(optimized) == graph_payload(model)
    assert_models_equivalent(model, optimized, inputs)


def test_depthwise_fusion_materializes_missing_bias_with_input_dtype():
    """Create a float32 bias when depthwise Conv has no bias initializer."""
    model, inputs = _make_depthwise_bn_model(bn_first=False, with_bias=False)

    optimized = optimize_onnx(model, fuse_depthwise_conv_bn=True)

    assert [node.op_type for node in optimized.graph.node] == ["Conv"]
    bias_name = optimized.graph.node[0].input[2]
    bias = next(item for item in optimized.graph.initializer if item.name == bias_name)
    assert numpy_helper.to_array(bias).dtype == np.float32
    assert_models_equivalent(model, optimized, inputs)


def test_depthwise_flag_leaves_regular_conv_unchanged():
    """Do not apply the specialized pass to an ordinary grouped geometry."""
    x = create_tensor_value_info("X", "float32", [1, 2, 3, 3])
    y = create_tensor_value_info("Y", "float32", [1, 2, 2, 2])
    initializers = [
        create_initializer("W", np.ones((2, 2, 2, 2), dtype=np.float32)),
        create_initializer("scale", np.array([2.0, 0.5], dtype=np.float32)),
        create_initializer("bn_bias", np.array([1.0, -1.0], dtype=np.float32)),
        create_initializer("mean", np.array([0.0, 0.0], dtype=np.float32)),
        create_initializer("var", np.array([1.0, 1.0], dtype=np.float32)),
    ]
    nodes = [
        helper.make_node("Conv", ["X", "W"], ["C"], kernel_shape=[2, 2]),
        helper.make_node(
            "BatchNormalization",
            ["C", "scale", "bn_bias", "mean", "var"],
            ["Y"],
        ),
    ]
    model = create_minimal_onnx_model(nodes, [x], [y], initializers)

    optimized = optimize_onnx(model, fuse_depthwise_conv_bn=True)

    assert graph_payload(optimized) == graph_payload(model)
