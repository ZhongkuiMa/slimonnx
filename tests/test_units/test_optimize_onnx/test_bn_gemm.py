"""Unit tests for Gemm+BN fusion."""

__docformat__ = "restructuredtext"

import numpy as np
import onnxruntime as ort
from _helpers import (
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
)
from onnx import TensorProto, helper, numpy_helper

from slimonnx.optimize_onnx import optimize_onnx


class TestGemmBNFusion:
    """Test Gemm+BN fusion."""

    def test_gemm_basic(self):
        """Basic Gemm operation."""
        X = create_tensor_value_info("X", "float32", [1, 3])
        inputs = [X]

        B = np.eye(3, 2, dtype=np.float32)
        C = np.zeros(2, dtype=np.float32)

        initializers = [
            create_initializer("B", B),
            create_initializer("C", C),
        ]

        gemm_node = helper.make_node(
            "Gemm",
            inputs=["X", "B", "C"],
            outputs=["Y"],
        )

        outputs = [create_tensor_value_info("Y", "float32", [1, 2])]
        model = create_minimal_onnx_model([gemm_node], inputs, outputs, initializers)

        optimized = optimize_onnx(model, has_batch_dim=True)
        assert optimized

    def test_gemm_with_nonzero_bias(self):
        """Gemm with non-zero bias for numerical validation."""
        X = create_tensor_value_info("X", "float32", [1, 3])
        inputs = [X]

        # Gemm: (1, 3) @ (3, 2) -> (1, 2) with bias
        B = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        C = np.array([0.5, 1.5], dtype=np.float32)

        initializers = [
            create_initializer("B", B),
            create_initializer("C", C),
        ]

        gemm_node = helper.make_node("Gemm", inputs=["X", "B", "C"], outputs=["Y"])

        outputs = [create_tensor_value_info("Y", "float32", [1, 2])]
        model = create_minimal_onnx_model([gemm_node], inputs, outputs, initializers)

        optimized = optimize_onnx(model, has_batch_dim=True)

        # Verify numerical correctness
        test_input = np.ones((1, 3), dtype=np.float32)
        original_sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        optimized_sess = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        original_out = np.asarray(original_sess.run(None, {"X": test_input})[0])
        optimized_out = np.asarray(optimized_sess.run(None, {"X": test_input})[0])
        np.testing.assert_allclose(original_out, optimized_out, rtol=1e-4, atol=1e-5)

    def test_bn_gemm_direct_fusion(self):
        """BN -> Gemm -> fused Gemm (2-node pattern)."""
        X = create_tensor_value_info("X", "float32", [1, 3])
        inputs = [X]

        # BN: (1, 3) with 3 channels
        bn_scale = np.ones(3, dtype=np.float32)
        bn_bias = np.zeros(3, dtype=np.float32)
        bn_mean = np.zeros(3, dtype=np.float32)
        bn_var = np.ones(3, dtype=np.float32)

        # Gemm: (1, 3) @ (3, 2) -> (1, 2)
        B = np.eye(3, 2, dtype=np.float32)
        C = np.zeros(2, dtype=np.float32)

        initializers = [
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
            create_initializer("B", B),
            create_initializer("C", C),
        ]

        bn_node = helper.make_node(
            "BatchNormalization",
            inputs=["X", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["bn_out"],
            epsilon=1e-5,
        )
        gemm_node = helper.make_node("Gemm", inputs=["bn_out", "B", "C"], outputs=["Y"])

        outputs = [create_tensor_value_info("Y", "float32", [1, 2])]
        model = create_minimal_onnx_model([bn_node, gemm_node], inputs, outputs, initializers)

        optimized = optimize_onnx(model, fuse_bn_gemm=True, has_batch_dim=True)

        # Verify numerical correctness
        test_input = np.ones((1, 3), dtype=np.float32)
        original_sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        optimized_sess = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        original_out = np.asarray(original_sess.run(None, {"X": test_input})[0])
        optimized_out = np.asarray(optimized_sess.run(None, {"X": test_input})[0])
        np.testing.assert_allclose(original_out, optimized_out, rtol=1e-4, atol=1e-5)

    def test_bn_gemm_fusion_preserves_shared_weight_consumer(self):
        """Fusing one branch cannot rewrite a sibling Gemm's shared weight."""
        x = create_tensor_value_info("X", "float32", [1, 3])
        weight = np.arange(6, dtype=np.float32).reshape(3, 2)
        initializers = [
            create_initializer("scale", np.array([2.0, 3.0, 4.0], dtype=np.float32)),
            create_initializer("bn_bias", np.zeros(3, dtype=np.float32)),
            create_initializer("mean", np.zeros(3, dtype=np.float32)),
            create_initializer("var", np.ones(3, dtype=np.float32)),
            create_initializer("W", weight),
            create_initializer("bias", np.zeros(2, dtype=np.float32)),
        ]
        nodes = [
            helper.make_node(
                "BatchNormalization",
                ["X", "scale", "bn_bias", "mean", "var"],
                ["normalized"],
            ),
            helper.make_node("Gemm", ["normalized", "W", "bias"], ["fused"]),
            helper.make_node("Gemm", ["X", "W", "bias"], ["sibling"]),
        ]
        outputs = [
            create_tensor_value_info("fused", "float32", [1, 2]),
            create_tensor_value_info("sibling", "float32", [1, 2]),
        ]
        model = create_minimal_onnx_model(nodes, [x], outputs, initializers)
        original = model.SerializeToString()

        optimized = optimize_onnx(model, fuse_bn_gemm=True, has_batch_dim=False)

        feed = {"X": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)}
        expected = ort.InferenceSession(original, providers=["CPUExecutionProvider"]).run(
            None, feed
        )
        actual = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, feed)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            np.testing.assert_allclose(actual_value, expected_value, rtol=1e-4, atol=1e-5)

    def test_gemm_with_alpha_beta(self):
        """Gemm with alpha=2.0 and beta=0.5 attributes."""
        X = create_tensor_value_info("X", "float32", [1, 3])
        inputs = [X]

        # Gemm: (1, 3) @ (3, 2) -> (1, 2)
        B = np.eye(3, 2, dtype=np.float32)
        C = np.array([1.0, 2.0], dtype=np.float32)

        initializers = [
            create_initializer("B", B),
            create_initializer("C", C),
        ]

        gemm_node = helper.make_node(
            "Gemm",
            inputs=["X", "B", "C"],
            outputs=["Y"],
            alpha=2.0,
            beta=0.5,
        )

        outputs = [create_tensor_value_info("Y", "float32", [1, 2])]
        model = create_minimal_onnx_model([gemm_node], inputs, outputs, initializers)

        optimized = optimize_onnx(model, has_batch_dim=True)

        # Verify numerical correctness
        test_input = np.ones((1, 3), dtype=np.float32)
        original_sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        optimized_sess = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        original_out = np.asarray(original_sess.run(None, {"X": test_input})[0])
        optimized_out = np.asarray(optimized_sess.run(None, {"X": test_input})[0])
        np.testing.assert_allclose(original_out, optimized_out, rtol=1e-4, atol=1e-5)

    def test_gemm_two_input_mode(self):
        """Gemm with 2 inputs (no bias term C)."""
        X = create_tensor_value_info("X", "float32", [1, 3])
        inputs = [X]

        # Gemm: (1, 3) @ (3, 2) -> (1, 2) - no bias
        B = np.ones((3, 2), dtype=np.float32)

        initializers = [
            create_initializer("B", B),
        ]

        gemm_node = helper.make_node("Gemm", inputs=["X", "B"], outputs=["Y"])

        outputs = [create_tensor_value_info("Y", "float32", [1, 2])]
        model = create_minimal_onnx_model([gemm_node], inputs, outputs, initializers)

        optimized = optimize_onnx(model, has_batch_dim=True)

        # Verify numerical correctness
        test_input = np.ones((1, 3), dtype=np.float32)
        original_sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        optimized_sess = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        )

        original_out = np.asarray(original_sess.run(None, {"X": test_input})[0])
        optimized_out = np.asarray(optimized_sess.run(None, {"X": test_input})[0])
        np.testing.assert_allclose(original_out, optimized_out, rtol=1e-4, atol=1e-5)


class TestBnGemmFusionEligibility:
    """BN/Gemm pairs outside the fusion formula stay unfused and intact."""

    def test_bn_to_trans_a_gemm_is_left_unfused(self):
        """With transA=1 the BN channel axis is not the Gemm reduction axis."""
        rng = np.random.default_rng(0)
        initializers = [
            numpy_helper.from_array(rng.uniform(0.5, 2.0, 3).astype(np.float32), "scale"),
            numpy_helper.from_array(rng.normal(size=3).astype(np.float32), "bn_bias"),
            numpy_helper.from_array(rng.normal(size=3).astype(np.float32), "mean"),
            numpy_helper.from_array(rng.uniform(0.5, 2.0, 3).astype(np.float32), "var"),
            numpy_helper.from_array(rng.normal(size=(3, 2)).astype(np.float32), "W"),
            numpy_helper.from_array(rng.normal(size=2).astype(np.float32), "B"),
        ]
        nodes = [
            helper.make_node("BatchNormalization", ["X", "scale", "bn_bias", "mean", "var"], ["Z"]),
            helper.make_node("Gemm", ["Z", "W", "B"], ["Y"], transA=1),
        ]
        graph = helper.make_graph(
            nodes,
            "bn_gemm_trans_a",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 3])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])],
            initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        x = rng.normal(size=(3, 3)).astype(np.float32)

        optimized = optimize_onnx(model, fuse_bn_gemm=True, has_batch_dim=False)

        assert [node.op_type for node in optimized.graph.node] == ["BatchNormalization", "Gemm"]
        expected = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, {"X": x})
        actual = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, {"X": x})
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-6, atol=1e-6)
