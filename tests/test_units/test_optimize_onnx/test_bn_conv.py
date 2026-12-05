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


def _bn_initializers(channels: int, rng: np.random.Generator) -> list:
    """Return nontrivial BN parameters named scale/bn_bias/mean/var."""
    return [
        create_initializer("scale", rng.uniform(0.5, 2.0, channels).astype(np.float32)),
        create_initializer("bn_bias", rng.normal(size=channels).astype(np.float32)),
        create_initializer("mean", rng.normal(size=channels).astype(np.float32)),
        create_initializer("var", rng.uniform(0.5, 2.0, channels).astype(np.float32)),
    ]


def _make_grouped_conv_bn_model(
    *,
    in_channels: int,
    out_channels: int,
    group: int,
    bn_first: bool,
    conv_inputs: tuple[str, ...] = ("W", "B"),
    weight_rank: int = 4,
    overridable: tuple[str, ...] = (),
) -> tuple:
    """Build a BN/Conv pair with grouped weights and random parameters."""
    rng = np.random.default_rng(0)
    spatial = (6,) * (weight_rank - 2)
    out_spatial = (4,) * (weight_rank - 2)
    weight_shape = (out_channels, in_channels // group, *((3,) * (weight_rank - 2)))
    bn_channels = in_channels if bn_first else out_channels
    initializers = [
        create_initializer("W", rng.normal(size=weight_shape).astype(np.float32)),
        *_bn_initializers(bn_channels, rng),
    ]
    if "B" in conv_inputs:
        initializers.append(
            create_initializer("B", rng.normal(size=out_channels).astype(np.float32))
        )
    bn_in, conv_in = ("X", "Z") if bn_first else ("C", "X")
    bn_out, conv_out = ("Z", "Y") if bn_first else ("Y", "C")
    bn = helper.make_node(
        "BatchNormalization", [bn_in, "scale", "bn_bias", "mean", "var"], [bn_out]
    )
    conv = helper.make_node("Conv", [conv_in, *conv_inputs], [conv_out], group=group)
    nodes = [bn, conv] if bn_first else [conv, bn]
    inputs = [create_tensor_value_info("X", "float32", [1, in_channels, *spatial])]
    inputs += [
        helper.make_tensor_value_info(init.name, init.data_type, list(init.dims))
        for init in initializers
        if init.name in overridable
    ]
    y = create_tensor_value_info("Y", "float32", [1, out_channels, *out_spatial])
    model = create_minimal_onnx_model(nodes, inputs, [y], initializers)
    feeds = {"X": rng.normal(size=(1, in_channels, *spatial)).astype(np.float32)}
    return model, feeds


class TestBnConvFusionEligibility:
    """Pairs outside the fusion formulas stay unfused and numerically intact."""

    @pytest.mark.parametrize(
        ("group", "flags", "expected_ops"),
        [
            pytest.param(2, {"fuse_bn_conv": True}, ["Conv"], id="grouped"),
            pytest.param(
                4,
                {"fuse_bn_conv": True, "fuse_bn_depthwise_conv": True},
                ["Conv"],
                id="depthwise_via_own_pass",
            ),
            pytest.param(1, {"fuse_bn_conv": True}, ["Conv"], id="ungrouped"),
        ],
    )
    def test_bn_to_grouped_conv_preserves_outputs(self, group, flags, expected_ops):
        """BN->Conv scales input channels per group; the fold must gather them."""
        model, feeds = _make_grouped_conv_bn_model(
            in_channels=4, out_channels=4, group=group, bn_first=True
        )

        optimized = optimize_onnx(model, **flags)

        assert [node.op_type for node in optimized.graph.node] == expected_ops
        assert_models_equivalent(model, optimized, feeds, rtol=1e-4, atol=1e-4)

    def test_grouped_conv_to_bn_still_fuses(self):
        """Conv->BN scales output channels, which is valid for any group."""
        model, feeds = _make_grouped_conv_bn_model(
            in_channels=4, out_channels=6, group=2, bn_first=False
        )

        optimized = optimize_onnx(model, fuse_conv_bn=True)

        assert [node.op_type for node in optimized.graph.node] == ["Conv"]
        assert_models_equivalent(model, optimized, feeds, rtol=1e-4, atol=1e-4)

    def test_empty_bias_name_is_treated_as_absent(self):
        """An optional bias spelled ``""`` gets a fresh fused-bias initializer."""
        model, feeds = _make_grouped_conv_bn_model(
            in_channels=4, out_channels=5, group=1, bn_first=False, conv_inputs=("W", "")
        )

        optimized = optimize_onnx(model, fuse_conv_bn=True)

        (conv,) = optimized.graph.node
        assert conv.input[2] != ""
        assert_models_equivalent(model, optimized, feeds, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        ("weight_rank", "overridable"),
        [
            pytest.param(4, ("scale",), id="overridable_bn_scale"),
        ],
    )
    def test_unsupported_pair_is_left_unfused(self, weight_rank, overridable):
        """Runtime-overridable parameters skip fusion."""
        model, feeds = _make_grouped_conv_bn_model(
            in_channels=4,
            out_channels=4,
            group=1,
            bn_first=False,
            weight_rank=weight_rank,
            overridable=overridable,
        )

        optimized = optimize_onnx(model, fuse_conv_bn=True)

        assert [node.op_type for node in optimized.graph.node] == ["Conv", "BatchNormalization"]
        assert_models_equivalent(model, optimized, feeds, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        ("in_channels", "out_channels", "group", "weight_rank", "bn_first", "conv_inputs"),
        [
            pytest.param(8, 12, 4, 4, True, ("W", "B"), id="bn_conv2d_g4"),
            pytest.param(4, 6, 2, 4, True, ("W",), id="bn_conv2d_g2_no_bias"),
            pytest.param(4, 5, 1, 3, True, ("W", "B"), id="bn_conv1d"),
            pytest.param(4, 6, 2, 3, True, ("W", "B"), id="bn_conv1d_g2"),
            pytest.param(2, 3, 1, 5, True, ("W", "B"), id="bn_conv3d"),
            pytest.param(4, 5, 1, 3, False, ("W", "B"), id="conv1d_bn"),
            pytest.param(4, 6, 2, 5, False, ("W", "B"), id="conv3d_g2_bn"),
        ],
    )
    def test_nd_grouped_fold_matches_runtime(
        self, in_channels, out_channels, group, weight_rank, bn_first, conv_inputs
    ):
        """Conv1d/2d/3d, grouped or not, fold BN in either direction exactly."""
        model, feeds = _make_grouped_conv_bn_model(
            in_channels=in_channels,
            out_channels=out_channels,
            group=group,
            bn_first=bn_first,
            conv_inputs=conv_inputs,
            weight_rank=weight_rank,
        )

        optimized = optimize_onnx(model, **{"fuse_bn_conv" if bn_first else "fuse_conv_bn": True})

        assert [node.op_type for node in optimized.graph.node] == ["Conv"]
        assert_models_equivalent(model, optimized, feeds, rtol=1e-4, atol=1e-4)
