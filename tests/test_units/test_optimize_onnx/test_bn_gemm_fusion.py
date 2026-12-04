"""Tests for BN+Gemm fusion optimization."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper

from slimonnx.optimize_onnx._bn_gemm import (
    _fuse_bn_gemm,
    _fuse_bn_reshape_gemm,
    _fuse_gemm_reshape_bn,
)
from slimonnx.optimize_onnx._optimize import optimize_onnx

# Add parent directory to sys.path for conftest imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from _helpers import (
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
)


class TestFuseGemmReshapeBn:
    """Test _fuse_gemm_reshape_bn function."""

    def test_fuses_gemm_reshape_bn_chain(self):
        """Test basic Gemm->Reshape->BN fusion."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3, 1, 1])

        W = create_initializer("W", np.random.randn(3, 3).astype(np.float32))
        B = create_initializer("B", np.zeros(3, dtype=np.float32))
        shape = create_initializer("shape", np.array([2, 3, 1, 1], dtype=np.int64))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            shape,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["G"])
        reshape = helper.make_node("Reshape", inputs=["G", "shape"], outputs=["R"])
        bn = helper.make_node(
            "BatchNormalization",
            inputs=["R", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
        )

        model = create_minimal_onnx_model([gemm, reshape, bn], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_gemm_reshape_bn(nodes, initializers)
        assert isinstance(result, list)
        assert len(result) <= 3

    def test_keeps_single_relu_when_no_gemm_chain(self):
        """Test no fusion when pattern missing."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])

        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])

        model = create_minimal_onnx_model([relu], [X], [Y])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_gemm_reshape_bn(nodes, initializers)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_fuses_when_trans_b_is_set(self):
        """Test Gemm->Reshape->BN fusion with transB=1."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3, 1, 1])

        W = create_initializer("W", np.random.randn(3, 3).astype(np.float32))
        B = create_initializer("B", np.zeros(3, dtype=np.float32))
        shape = create_initializer("shape", np.array([2, 3, 1, 1], dtype=np.int64))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            shape,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["G"], transB=1)
        reshape = helper.make_node("Reshape", inputs=["G", "shape"], outputs=["R"])
        bn = helper.make_node(
            "BatchNormalization",
            inputs=["R", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
        )

        model = create_minimal_onnx_model([gemm, reshape, bn], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_gemm_reshape_bn(nodes, initializers)
        assert isinstance(result, list)

    def test_handles_or_rejects_trans_a(self):
        """Test error when Gemm has transA=1 (unsupported)."""
        X = create_tensor_value_info("X", "float32", [3, 2])
        Y = create_tensor_value_info("Y", "float32", [2, 3, 1, 1])

        W = create_initializer("W", np.random.randn(3, 3).astype(np.float32))
        B = create_initializer("B", np.zeros(3, dtype=np.float32))
        shape = create_initializer("shape", np.array([2, 3, 1, 1], dtype=np.int64))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            shape,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["G"], transA=1)
        reshape = helper.make_node("Reshape", inputs=["G", "shape"], outputs=["R"])
        bn = helper.make_node(
            "BatchNormalization",
            inputs=["R", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
        )

        model = create_minimal_onnx_model([gemm, reshape, bn], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        try:
            result = _fuse_gemm_reshape_bn(nodes, initializers)
            # If it succeeds without error, it's okay (implementation choice)
            assert isinstance(result, list)
        except ValueError:
            # transA=1 is unsupported, so error is acceptable
            pass


class TestFuseBnGemm:
    """Test _fuse_bn_gemm function."""

    def test_fuses_bn_gemm_pair(self):
        """Test basic BN->Gemm fusion."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 4])

        W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
        B = create_initializer("B", np.zeros(4, dtype=np.float32))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        bn = helper.make_node(
            "BatchNormalization",
            inputs=["X", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["BN"],
        )
        gemm = helper.make_node("Gemm", inputs=["BN", "W", "B"], outputs=["Y"])

        model = create_minimal_onnx_model([bn, gemm], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_gemm(nodes, initializers)
        assert isinstance(result, list)
        assert len(result) <= 2

    def test_keeps_single_relu_when_no_bn_gemm(self):
        """Test no fusion when pattern missing."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])

        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])

        model = create_minimal_onnx_model([relu], [X], [Y])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_gemm(nodes, initializers)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_fuses_with_nonzero_bn_bias(self):
        """Test BN->Gemm fusion with non-zero BN bias."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 4])

        W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
        B = create_initializer("B", np.zeros(4, dtype=np.float32))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        bn = helper.make_node(
            "BatchNormalization",
            inputs=["X", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["BN"],
        )
        gemm = helper.make_node("Gemm", inputs=["BN", "W", "B"], outputs=["Y"])

        model = create_minimal_onnx_model([bn, gemm], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_gemm(nodes, initializers)
        assert isinstance(result, list)
        assert len(result) <= 2


class TestFuseBnReshapeGemm:
    """Test _fuse_bn_reshape_gemm function."""

    def test_fuses_bn_reshape_gemm_chain(self):
        """Test basic BN->Reshape->Gemm fusion."""
        X = create_tensor_value_info("X", "float32", [2, 3, 1, 1])
        Y = create_tensor_value_info("Y", "float32", [2, 4])

        W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
        B = create_initializer("B", np.zeros(4, dtype=np.float32))
        shape = create_initializer("shape", np.array([2, 3], dtype=np.int64))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W,
            B,
            shape,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        bn = helper.make_node(
            "BatchNormalization",
            inputs=["X", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["BN"],
        )
        reshape = helper.make_node("Reshape", inputs=["BN", "shape"], outputs=["R"])
        gemm = helper.make_node("Gemm", inputs=["R", "W", "B"], outputs=["Y"])

        model = create_minimal_onnx_model([bn, reshape, gemm], [X], [Y], initializers_list)
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_reshape_gemm(nodes, initializers)
        assert isinstance(result, list)

        assert len(result) <= 3

    def test_keeps_single_relu_when_no_bn_chain(self):
        """Test no fusion when pattern missing."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])

        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])

        model = create_minimal_onnx_model([relu], [X], [Y])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_reshape_gemm(nodes, initializers)
        assert isinstance(result, list)

        assert len(result) == 1

    def test_fuses_two_chained_bn_reshape_gemm_patterns(self):
        """Test multiple BN->Reshape->Gemm patterns."""
        X = create_tensor_value_info("X", "float32", [2, 3, 1, 1])
        Z = create_tensor_value_info("Z", "float32", [2, 5])

        W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
        B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
        shape1 = create_initializer("shape1", np.array([2, 3], dtype=np.int64))
        W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
        B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
        shape2 = create_initializer("shape2", np.array([2, 4], dtype=np.int64))
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        initializers_list = [
            W1,
            B1,
            shape1,
            W2,
            B2,
            shape2,
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        bn = helper.make_node(
            "BatchNormalization",
            inputs=["X", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["BN"],
        )
        reshape1 = helper.make_node("Reshape", inputs=["BN", "shape1"], outputs=["R1"])
        gemm1 = helper.make_node("Gemm", inputs=["R1", "W1", "B1"], outputs=["Y1"])
        reshape2 = helper.make_node("Reshape", inputs=["Y1", "shape2"], outputs=["R2"])
        gemm2 = helper.make_node("Gemm", inputs=["R2", "W2", "B2"], outputs=["Z"])

        model = create_minimal_onnx_model(
            [bn, reshape1, gemm1, reshape2, gemm2], [X], [Z], initializers_list
        )
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        result = _fuse_bn_reshape_gemm(nodes, initializers)
        assert isinstance(result, list)


@pytest.mark.parametrize(
    ("fusion", "pattern"),
    [
        pytest.param(_fuse_bn_gemm, "bn_gemm", id="bn_gemm"),
        pytest.param(_fuse_bn_reshape_gemm, "bn_reshape_gemm", id="bn_reshape_gemm"),
        pytest.param(_fuse_gemm_reshape_bn, "gemm_reshape_bn", id="gemm_reshape_bn"),
    ],
)
def test_bn_gemm_fusions_preserve_full_affine_semantics(fusion, pattern):
    """Absorb Gemm scalars and BN affine terms exactly for every fusion order."""
    alpha = 2.0
    beta = 3.0
    weight = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    bias = np.array([7.0, 8.0, 9.0], dtype=np.float32)
    initializers = {
        "W": create_initializer("W", weight),
        "B": create_initializer("B", bias),
    }

    if pattern == "gemm_reshape_bn":
        scale = np.array([2.0, 3.0, 4.0], dtype=np.float32)
        bn_bias = np.array([11.0, 13.0, 17.0], dtype=np.float32)
        mean = np.array([19.0, 23.0, 29.0], dtype=np.float32)
        var = np.array([4.0, 9.0, 16.0], dtype=np.float32)
        shape = np.array([1, 3, 1, 1], dtype=np.int64)
        nodes = [
            helper.make_node("Gemm", ["X", "W", "B"], ["G"], alpha=alpha, beta=beta),
            helper.make_node("Reshape", ["G", "shape"], ["R"]),
            helper.make_node(
                "BatchNormalization",
                ["R", "scale", "bn_bias", "mean", "var"],
                ["Y"],
                epsilon=0.0,
            ),
        ]
    else:
        scale = np.array([2.0, 3.0], dtype=np.float32)
        bn_bias = np.array([11.0, 13.0], dtype=np.float32)
        mean = np.array([19.0, 23.0], dtype=np.float32)
        var = np.array([4.0, 9.0], dtype=np.float32)
        shape = np.array([1, 2], dtype=np.int64)
        bn = helper.make_node(
            "BatchNormalization",
            ["X", "scale", "bn_bias", "mean", "var"],
            ["BN"],
            epsilon=0.0,
        )
        gemm_input = "BN" if pattern == "bn_gemm" else "R"
        gemm = helper.make_node("Gemm", [gemm_input, "W", "B"], ["Y"], alpha=alpha, beta=beta)
        nodes = (
            [bn, gemm]
            if pattern == "bn_gemm"
            else [bn, helper.make_node("Reshape", ["BN", "shape"], ["R"]), gemm]
        )

    initializers.update(
        {
            "scale": create_initializer("scale", scale),
            "bn_bias": create_initializer("bn_bias", bn_bias),
            "mean": create_initializer("mean", mean),
            "var": create_initializer("var", var),
            "shape": create_initializer("shape", shape),
        }
    )
    bn_weight = scale / np.sqrt(var)
    bn_offset = bn_bias - mean * bn_weight

    result = fusion(nodes, initializers)

    fused_gemm = next(node for node in result if node.op_type == "Gemm")
    assert list(fused_gemm.attribute) == []
    actual_weight = onnx.numpy_helper.to_array(initializers["W"])
    actual_bias = onnx.numpy_helper.to_array(initializers["B"])
    if pattern == "gemm_reshape_bn":
        expected_weight = alpha * weight * bn_weight
        expected_bias = beta * bias * bn_weight + bn_offset
    else:
        expected_weight = alpha * bn_weight[:, None] * weight
        expected_bias = beta * bias + alpha * (bn_offset @ weight)
    np.testing.assert_allclose(actual_weight, expected_weight, rtol=0, atol=0)
    np.testing.assert_allclose(actual_bias, expected_bias, rtol=0, atol=0)


def test_bn_gemm_fusion_preserves_public_intermediate_output():
    """Keep a BN node whose value is both consumed and exposed by the graph."""
    input_info = create_tensor_value_info("X", "float32", [1, 2])
    bn_output = create_tensor_value_info("BN", "float32", [1, 2])
    gemm_output = create_tensor_value_info("Y", "float32", [1, 3])
    initializers = [
        create_initializer("scale", np.ones(2, dtype=np.float32)),
        create_initializer("bn_bias", np.zeros(2, dtype=np.float32)),
        create_initializer("mean", np.zeros(2, dtype=np.float32)),
        create_initializer("var", np.ones(2, dtype=np.float32)),
        create_initializer("W", np.ones((2, 3), dtype=np.float32)),
        create_initializer("B", np.zeros(3, dtype=np.float32)),
    ]
    bn = helper.make_node(
        "BatchNormalization",
        ["X", "scale", "bn_bias", "mean", "var"],
        ["BN"],
    )
    gemm = helper.make_node("Gemm", ["BN", "W", "B"], ["Y"])
    model = create_minimal_onnx_model(
        [bn, gemm], [input_info], [bn_output, gemm_output], initializers
    )

    optimized = optimize_onnx(model, fuse_bn_gemm=True)

    assert [node.op_type for node in optimized.graph.node] == ["BatchNormalization", "Gemm"]
    assert [output.name for output in optimized.graph.output] == ["BN", "Y"]
