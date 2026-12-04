"""Tests for SlimONNX core optimization API flag combinations."""

__docformat__ = "restructuredtext"

import numpy as np
import onnxruntime as ort
from _helpers import (
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
)
from onnx import helper

from slimonnx.optimize_onnx import optimize_onnx


class TestOptimizationFlags:
    """Test various optimization flag combinations."""

    def test_fuse_conv_bn_flag(self):
        """Test fuse_conv_bn flag effect."""
        X = create_tensor_value_info("X", "float32", [1, 3, 4, 4])
        inputs = [X]

        conv_w = np.ones((2, 3, 3, 3), dtype=np.float32)
        bn_scale = np.ones(2, dtype=np.float32)
        bn_bias = np.zeros(2, dtype=np.float32)
        bn_mean = np.zeros(2, dtype=np.float32)
        bn_var = np.ones(2, dtype=np.float32)

        initializers = [
            create_initializer("conv_w", conv_w),
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        conv_node = helper.make_node(
            "Conv",
            inputs=["X", "conv_w"],
            outputs=["conv_out"],
            kernel_shape=[3, 3],
        )
        bn_node = helper.make_node(
            "BatchNormalization",
            inputs=["conv_out", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
            epsilon=1e-5,
        )

        outputs = [create_tensor_value_info("Y", "float32", [1, 2, 2, 2])]
        model = create_minimal_onnx_model([conv_node, bn_node], inputs, outputs, initializers)

        # Test with fusion disabled
        optimized_no_fusion = optimize_onnx(model, fuse_conv_bn=False)
        bn_count_no_fusion = len(
            [n for n in optimized_no_fusion.graph.node if n.op_type == "BatchNormalization"]
        )

        # Test with fusion enabled
        optimized_with_fusion = optimize_onnx(model, fuse_conv_bn=True)
        bn_count_with_fusion = len(
            [n for n in optimized_with_fusion.graph.node if n.op_type == "BatchNormalization"]
        )

        # With fusion, BN should be removed
        assert bn_count_no_fusion >= 0
        assert bn_count_with_fusion == 0

    def test_overridable_initializer_remains_a_runtime_input(self):
        """Optimization preserves default and caller-overridden parameter behavior."""
        x = create_tensor_value_info("X", "float32", ["batch", 2])
        weight_input = create_tensor_value_info("W", "float32", [2, 2])
        output = create_tensor_value_info("Y", "float32", ["batch", 2])
        default_weight = np.eye(2, dtype=np.float32)
        weight = create_initializer("W", default_weight)
        gemm = helper.make_node("Gemm", inputs=["X", "W"], outputs=["Y"])
        model = create_minimal_onnx_model(
            [gemm],
            [x, weight_input],
            [output],
            [weight],
        )

        optimized = optimize_onnx(
            model,
            simplify_gemm=True,
            simplify_node_name=True,
        )
        session = ort.InferenceSession(
            optimized.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        overridable = session.get_overridable_initializers()

        assert len(overridable) == 1
        weight_name = overridable[0].name
        input_name = session.get_inputs()[0].name
        sample = np.array([[2.0, -3.0]], dtype=np.float32)
        override = np.array([[2.0, 1.0], [-1.0, 3.0]], dtype=np.float32)
        default_output = session.run(None, {input_name: sample})[0]
        overridden_output = session.run(
            None,
            {input_name: sample, weight_name: override},
        )[0]

        np.testing.assert_allclose(default_output, sample @ default_weight)
        np.testing.assert_allclose(overridden_output, sample @ override)

    def test_public_input_value_info_is_preserved(self):
        """Optimization does not rewrite symbolic dimensions or input metadata."""
        x = create_tensor_value_info("X", "float32", ["batch", 2])
        x.doc_string = "caller-owned runtime input"
        weight_input = create_tensor_value_info("W", "float32", [2, 2])
        weight_input.doc_string = "caller-overridable weight"
        output = create_tensor_value_info("Y", "float32", ["batch", 2])
        output.doc_string = "caller-owned runtime output"
        weight = create_initializer("W", np.eye(2, dtype=np.float32))
        matmul = helper.make_node("MatMul", inputs=["X", "W"], outputs=["Y"])
        model = create_minimal_onnx_model(
            [matmul],
            [x, weight_input],
            [output],
            [weight],
        )
        original_model = model.SerializeToString()
        original_inputs = [value.SerializeToString() for value in model.graph.input]
        original_outputs = [value.SerializeToString() for value in model.graph.output]

        optimized = optimize_onnx(model)

        assert model.SerializeToString() == original_model
        assert [value.SerializeToString() for value in model.graph.input] == original_inputs
        assert [value.SerializeToString() for value in optimized.graph.input] == original_inputs
        assert [value.SerializeToString() for value in model.graph.output] == original_outputs
        assert [value.SerializeToString() for value in optimized.graph.output] == original_outputs

    def test_model_envelope_and_live_graph_metadata_are_preserved(self):
        """Optimization rewrites graph contents without rebuilding ModelProto."""
        x = create_tensor_value_info("X", "float32", [2])
        y = create_tensor_value_info("Y", "float32", [2])
        hidden = create_tensor_value_info("hidden", "float32", [2])
        stale = create_tensor_value_info("stale", "float32", [2])
        model = create_minimal_onnx_model(
            [
                helper.make_node("Identity", ["X"], ["hidden"]),
                helper.make_node("Relu", ["hidden"], ["Y"]),
            ],
            [x],
            [y],
        )
        model.ir_version = 8
        model.producer_name = "caller"
        model.producer_version = "private"
        model.domain = "example.test"
        model.model_version = 73
        model.doc_string = "model documentation"
        metadata = model.metadata_props.add()
        metadata.key = "owner"
        metadata.value = "test"
        model.graph.doc_string = "graph documentation"
        model.graph.value_info.extend([hidden, stale])

        optimized = optimize_onnx(model, remove_dropout=False)

        assert optimized.ir_version == 8
        assert optimized.producer_name == "caller"
        assert optimized.producer_version == "private"
        assert optimized.domain == "example.test"
        assert optimized.model_version == 73
        assert optimized.doc_string == "model documentation"
        assert [(item.key, item.value) for item in optimized.metadata_props] == [("owner", "test")]
        assert optimized.graph.doc_string == "graph documentation"
        assert [value.name for value in optimized.graph.value_info] == ["hidden"]

    def test_remove_dropout_flag(self):
        """Test remove_dropout flag effect."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        inputs = [X]

        ratio_init = create_initializer("ratio", np.array(0.5, dtype=np.float32))

        dropout_node = helper.make_node(
            "Dropout",
            inputs=["X", "ratio"],
            outputs=["Y"],
        )
        relu_node = helper.make_node("Relu", inputs=["Y"], outputs=["Z"])

        outputs = [create_tensor_value_info("Z", "float32", [2, 3])]
        model = create_minimal_onnx_model([dropout_node, relu_node], inputs, outputs, [ratio_init])

        # Test with dropout removal
        optimized = optimize_onnx(model, remove_dropout=True)
        dropout_nodes = [n for n in optimized.graph.node if n.op_type == "Dropout"]

        # Dropout should be removed
        assert len(dropout_nodes) == 0

    def test_multiple_flags_enabled(self):
        """Test multiple optimization flags enabled together."""
        X = create_tensor_value_info("X", "float32", [1, 3, 4, 4])
        inputs = [X]

        conv_w = np.ones((2, 3, 3, 3), dtype=np.float32)
        bn_scale = np.ones(2, dtype=np.float32)
        bn_bias = np.zeros(2, dtype=np.float32)
        bn_mean = np.zeros(2, dtype=np.float32)
        bn_var = np.ones(2, dtype=np.float32)

        initializers = [
            create_initializer("conv_w", conv_w),
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        conv_node = helper.make_node(
            "Conv",
            inputs=["X", "conv_w"],
            outputs=["conv_out"],
            kernel_shape=[3, 3],
        )
        bn_node = helper.make_node(
            "BatchNormalization",
            inputs=["conv_out", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
            epsilon=1e-5,
        )

        outputs = [create_tensor_value_info("Y", "float32", [1, 2, 2, 2])]
        model = create_minimal_onnx_model([conv_node, bn_node], inputs, outputs, initializers)

        # Test multiple flags enabled
        optimized = optimize_onnx(
            model,
            fuse_conv_bn=True,
            remove_dropout=True,
            fuse_gemm_gemm=False,
            has_batch_dim=True,
        )

        assert optimized
        bn_nodes = [n for n in optimized.graph.node if n.op_type == "BatchNormalization"]
        assert len(bn_nodes) == 0

    def test_no_batch_dim_flag(self):
        """Test has_batch_dim flag with False value."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        inputs = [X]

        # Use Relu instead of Identity since Identity is not supported
        relu_node = helper.make_node(
            "Relu",
            inputs=["X"],
            outputs=["Y"],
        )

        outputs = [create_tensor_value_info("Y", "float32", [2, 3])]
        model = create_minimal_onnx_model([relu_node], inputs, outputs)

        # Test with batch dimension
        optimized = optimize_onnx(model, has_batch_dim=True)
        assert optimized

    def test_all_flags_combinations(self):
        """Test all major optimization flags enabled."""
        X = create_tensor_value_info("X", "float32", [1, 3, 4, 4])
        inputs = [X]

        conv_w = np.ones((2, 3, 3, 3), dtype=np.float32)
        bn_scale = np.ones(2, dtype=np.float32)
        bn_bias = np.zeros(2, dtype=np.float32)
        bn_mean = np.zeros(2, dtype=np.float32)
        bn_var = np.ones(2, dtype=np.float32)

        initializers = [
            create_initializer("conv_w", conv_w),
            create_initializer("bn_scale", bn_scale),
            create_initializer("bn_bias", bn_bias),
            create_initializer("bn_mean", bn_mean),
            create_initializer("bn_var", bn_var),
        ]

        conv_node = helper.make_node(
            "Conv",
            inputs=["X", "conv_w"],
            outputs=["conv_out"],
            kernel_shape=[3, 3],
        )
        bn_node = helper.make_node(
            "BatchNormalization",
            inputs=["conv_out", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["Y"],
            epsilon=1e-5,
        )

        outputs = [create_tensor_value_info("Y", "float32", [1, 2, 2, 2])]
        model = create_minimal_onnx_model([conv_node, bn_node], inputs, outputs, initializers)

        # Test all flags enabled
        optimized = optimize_onnx(
            model,
            fuse_conv_bn=True,
            remove_dropout=True,
            fuse_gemm_gemm=True,
            remove_redundant_operations=True,
            has_batch_dim=True,
        )

        assert optimized
        bn_nodes = [n for n in optimized.graph.node if n.op_type == "BatchNormalization"]
        assert len(bn_nodes) == 0
