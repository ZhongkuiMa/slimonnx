"""Tests for Conv simplification optimizations."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._conv import (
    _can_simplify_conv,
    _create_flatten_gemm_nodes,
    _simplify_conv_to_flatten_gemm,
)

# Add parent directory to sys.path for conftest imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from typing import Any

from _helpers import (
    assert_models_equivalent,
    create_initializer,
)


class TestCanSimplifyConv:
    """Test _can_simplify_conv function."""

    @staticmethod
    def _default_kwargs():
        """Return the canonical 1x1 conv args (the only case that should simplify)."""
        return {
            "weight": np.random.randn(2, 3, 1, 1).astype(np.float32),
            "pre_output_shape": [1, 3, 1, 1],
            "pads": [0, 0, 0, 0],
            "strides": [1, 1],
            "dilations": [1, 1],
            "group": 1,
            "auto_pad": "NOTSET",
        }

    @pytest.mark.parametrize(
        ("override", "expected"),
        [
            pytest.param({}, True, id="basic_1x1_can_simplify"),
            pytest.param(
                {"weight": np.random.randn(2, 3, 3, 3).astype(np.float32)},
                False,
                id="non_1x1_kernel",
            ),
            pytest.param({"pads": [1, 1, 1, 1]}, False, id="with_padding"),
            pytest.param({"strides": [2, 2]}, False, id="with_stride"),
            pytest.param({"dilations": [2, 2]}, False, id="with_dilation"),
            pytest.param({"group": 2}, False, id="with_groups"),
            pytest.param({"auto_pad": "SAME_UPPER"}, False, id="with_auto_pad"),
            pytest.param(
                {"weight": np.random.randn(2, 5, 1, 1).astype(np.float32)},
                False,
                id="mismatched_channels",
            ),
        ],
    )
    def test_only_basic_1x1(self, override, expected):
        """Verify _can_simplify_conv accepts only basic 1x1 conv and rejects every other variant."""
        kwargs = self._default_kwargs()
        kwargs.update(override)
        result = _can_simplify_conv(**kwargs)
        if expected:
            assert result, f"Expected truthy result for override {override}"
        else:
            assert not result, f"Expected falsy result for override {override}"


class TestCreateFlattenGemmNodes:
    """Test _create_flatten_gemm_nodes function."""

    def test_produces_flatten_and_gemm_nodes(self):
        """Test creating Flatten and Gemm nodes."""
        conv_w = np.random.randn(2, 3, 1, 1).astype(np.float32)
        initializers: dict[str, Any] = {}

        # Create a Conv node with bias input
        conv = helper.make_node("Conv", inputs=["X", "W", "B"], outputs=["C"], name="conv1")

        flatten_node, gemm_node = _create_flatten_gemm_nodes(conv, conv_w, initializers)

        # Verify flatten node
        assert flatten_node.op_type == "Flatten"
        assert flatten_node.name == "conv1_flatten"
        assert flatten_node.input == ["X"]
        assert flatten_node.output == ["C_flatten"]

        # Verify gemm node
        assert gemm_node.op_type == "Gemm"
        assert gemm_node.name == "conv1_flatten_gemm"
        assert gemm_node.input[0] == "C_flatten"
        assert gemm_node.input[1] == "W"
        assert gemm_node.input[2] == "B"
        assert gemm_node.output == ["C"]

        # Verify weight was added to initializers
        assert "W" in initializers

    def test_reshapes_weight_correctly(self):
        """Test that weight is properly reshaped."""
        # Weight shape (out_channels, in_channels, kernel_h, kernel_w)
        conv_w = np.random.randn(4, 3, 2, 2).astype(np.float32)
        initializers: dict[str, Any] = {}

        conv = helper.make_node("Conv", inputs=["X", "W", "B"], outputs=["C"], name="test_conv")

        _create_flatten_gemm_nodes(conv, conv_w, initializers)

        # Weight should be reshaped and transposed
        # Original: (4, 3, 2, 2) -> flattened: (4, 12) -> transposed: (12, 4)
        weight_tensor = initializers["W"]
        weight_array = onnx.numpy_helper.to_array(weight_tensor)
        assert weight_array.shape == (12, 4)


def test_conv_simplification_preserves_observable_weight():
    """A public Conv weight is copied before Flatten-Gemm reshapes it."""
    first_weight = np.ones((3, 1, 1, 1), dtype=np.float32)
    observable_weight = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    initializers = {
        "W0": create_initializer("W0", first_weight),
        "W1": create_initializer("W1", observable_weight),
    }
    nodes = [
        helper.make_node("Conv", ["X", "W0"], ["C0"], name="conv0"),
        helper.make_node("Conv", ["C0", "W1"], ["C1"], name="conv1"),
        helper.make_node("Relu", ["C1"], ["Y"], name="relu"),
    ]

    result = _simplify_conv_to_flatten_gemm(
        nodes,
        initializers,
        {"C0": [1, 3, 2, 2]},
        {"W1"},
    )

    assert [node.op_type for node in result] == ["Conv", "Flatten", "Gemm", "Reshape", "Relu"]
    gemm = result[2]
    assert gemm.input[1] != "W1"
    np.testing.assert_array_equal(
        onnx.numpy_helper.to_array(initializers["W1"]),
        observable_weight,
    )
    assert onnx.numpy_helper.to_array(initializers[gemm.input[1]]).shape == (12, 2)


def _conv_gemm_model(nodes, x_shape, out_shapes, initializers, input_names=("X",)):
    """Build an opset-17 model with float inputs ``input_names`` and named outputs."""
    graph = helper.make_graph(
        nodes,
        "conv_gemm",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, x_shape) for name in input_names],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in out_shapes.items()
        ],
        [onnx.numpy_helper.from_array(value, name) for name, value in initializers.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


class TestConvToFlattenGemmRuntime:
    """The rewrite preserves runtime outputs, or leaves the graph unchanged."""

    rng = np.random.default_rng(0)

    def _weights(self, *shape):
        return self.rng.normal(size=shape).astype(np.float32)

    def _check(self, model, expected_ops, feeds):
        optimized = optimize_onnx(model, simplify_conv_to_flatten_gemm=True, has_batch_dim=False)
        assert [node.op_type for node in optimized.graph.node] == expected_ops
        assert_models_equivalent(model, optimized, feeds, rtol=1e-5, atol=1e-5)

    def test_unnamed_conv_keeps_rank_for_non_flatten_consumer(self):
        """Gemm's [N, O] output is reshaped back to [N, O, 1, 1] before Relu."""
        nodes = [
            helper.make_node("Conv", ["X", "W"], ["C"]),
            helper.make_node("Relu", ["C"], ["Y"]),
        ]
        model = _conv_gemm_model(
            nodes, [2, 3, 2, 2], {"Y": [2, 5, 1, 1]}, {"W": self._weights(5, 3, 2, 2)}
        )
        feeds = {"X": self._weights(2, 3, 2, 2)}
        self._check(model, ["Flatten", "Gemm", "Reshape", "Relu"], feeds)

    def test_flatten_consumer_needs_no_reshape(self):
        nodes = [
            helper.make_node("Conv", ["X", "W", "B"], ["C"]),
            helper.make_node("Flatten", ["C"], ["Y"]),
        ]
        model = _conv_gemm_model(
            nodes,
            [1, 3, 2, 2],
            {"Y": [1, 5]},
            {"W": self._weights(5, 3, 2, 2), "B": self._weights(5)},
        )
        self._check(model, ["Flatten", "Gemm", "Flatten"], {"X": self._weights(1, 3, 2, 2)})

    def test_uses_own_input_shape_after_pad(self):
        """Eligibility reads the Conv's own input, not an earlier Conv output."""
        pads = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
        nodes = [
            helper.make_node("Conv", ["X", "W0"], ["C0"]),
            helper.make_node("Pad", ["C0", "P"], ["Q"]),
            helper.make_node("Conv", ["Q", "W1"], ["Y"]),
        ]
        model = _conv_gemm_model(
            nodes,
            [1, 3, 2, 2],
            {"Y": [1, 4, 1, 1]},
            {"W0": self._weights(3, 3, 1, 1), "P": pads, "W1": self._weights(4, 3, 4, 4)},
        )
        self._check(
            model,
            ["Conv", "Pad", "Flatten", "Gemm", "Reshape"],
            {"X": self._weights(1, 3, 2, 2)},
        )

    def test_branching_input_is_rewritten_in_place(self):
        """A Conv input with several consumers no longer aborts the pass."""
        nodes = [
            helper.make_node("Relu", ["X"], ["R"]),
            helper.make_node("Conv", ["R", "W"], ["C"]),
            helper.make_node("Flatten", ["C"], ["Y"]),
            helper.make_node("Sigmoid", ["R"], ["Z"]),
        ]
        model = _conv_gemm_model(
            nodes,
            [1, 3, 2, 2],
            {"Y": [1, 5], "Z": [1, 3, 2, 2]},
            {"W": self._weights(5, 3, 2, 2)},
        )
        self._check(
            model,
            ["Relu", "Flatten", "Gemm", "Flatten", "Sigmoid"],
            {"X": self._weights(1, 3, 2, 2)},
        )

    @pytest.mark.parametrize(
        ("weight_shape", "x_shape", "attrs"),
        [
            pytest.param((5, 3, 2), [1, 3, 2], {}, id="conv1d"),
            pytest.param((5, 3, 1, 1), [1, 3, 2, 2], {}, id="kernel_smaller_than_input"),
            pytest.param((4, 1, 2, 2), [1, 4, 2, 2], {"group": 4}, id="grouped"),
        ],
    )
    def test_ineligible_conv_is_left_unchanged(self, weight_shape, x_shape, attrs):
        nodes = [helper.make_node("Conv", ["X", "W"], ["Y"], **attrs)]
        model = _conv_gemm_model(nodes, x_shape, {"Y": None}, {"W": self._weights(*weight_shape)})
        self._check(model, ["Conv"], {"X": self._weights(*x_shape)})

    def test_runtime_weight_is_left_unchanged(self):
        """A weight overridable as a graph input is not a constant."""
        nodes = [helper.make_node("Conv", ["X", "W"], ["Y"])]
        model = _conv_gemm_model(
            nodes, [1, 3, 2, 2], {"Y": [1, 5, 1, 1]}, {"W": self._weights(5, 3, 2, 2)}
        )
        model.graph.input.append(
            helper.make_tensor_value_info("W", TensorProto.FLOAT, [5, 3, 2, 2])
        )
        optimized = optimize_onnx(model, simplify_conv_to_flatten_gemm=True, has_batch_dim=False)
        assert [node.op_type for node in optimized.graph.node] == ["Conv"]
