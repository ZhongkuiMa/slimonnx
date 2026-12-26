"""Runtime-equivalence regressions for passes that produced invalid or wrong graphs.

Every case runs the original and optimized model on onnxruntime and compares
output shape, dtype and values; the optimized model must also pass the full
ONNX checker.
"""

__docformat__ = "restructuredtext"

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from slimonnx.optimize_onnx import optimize_onnx

_RNG = np.random.default_rng(0)


def _model(nodes, inputs, outputs, initializers=(), opset=17):
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(*spec) for spec in inputs],
        [helper.make_tensor_value_info(*spec) for spec in outputs],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in initializers],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    return model


def _run(model, feeds):
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


def _check(model, feeds, **flags):
    """Optimize ``model`` and assert identical runtime outputs; return the result."""
    optimized = optimize_onnx(model, has_batch_dim=False, **flags)
    onnx.checker.check_model(optimized, full_check=True)
    for expected, actual in zip(_run(model, feeds), _run(optimized, feeds), strict=True):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    return optimized


def _ops(model):
    return [node.op_type for node in model.graph.node]


def _float(*shape):
    return _RNG.normal(size=shape).astype(np.float32)


class TestSelfMulCanonicalization:
    """``Mul(x, x) -> Pow(x, 2)`` only where Pow accepts the type and exponent."""

    @pytest.mark.parametrize(
        ("elem_type", "dtype", "opset", "expected_op"),
        [
            pytest.param(TensorProto.FLOAT, np.float32, 17, "Pow", id="float_op17"),
            pytest.param(TensorProto.INT32, np.int32, 17, "Pow", id="int32_op17"),
            pytest.param(TensorProto.FLOAT, np.float32, 11, "Mul", id="float_op11"),
            pytest.param(TensorProto.UINT8, np.uint8, 17, "Mul", id="uint8"),
            pytest.param(TensorProto.INT8, np.int8, 17, "Mul", id="int8"),
        ],
    )
    def test_rewrite_is_valid_for_type_and_opset(self, elem_type, dtype, opset, expected_op):
        model = _model(
            [helper.make_node("Mul", ["x", "x"], ["y"])],
            [("x", elem_type, [2, 3])],
            [("y", elem_type, [2, 3])],
            opset=opset,
        )
        x = (_RNG.random((2, 3)) * 10).astype(dtype)
        assert _ops(_check(model, {"x": x})) == [expected_op]


class TestDefaultCanonicalizations:
    """Passes that run on every call, whatever flags are set."""

    def test_legacy_softmax_with_sliced_shape_is_kept(self):
        nodes = [
            helper.make_node("Shape", ["x"], ["sh"], start=1),
            helper.make_node("Flatten", ["x"], ["f"], axis=2),
            helper.make_node("Softmax", ["f"], ["s"], axis=-1),
            helper.make_node("Reshape", ["s", "sh"], ["y"]),
        ]
        model = _model(
            nodes, [("x", TensorProto.FLOAT, [1, 3, 4])], [("y", TensorProto.FLOAT, [3, 4])]
        )
        assert _ops(_check(model, {"x": _float(1, 3, 4)})) == [
            "Shape",
            "Flatten",
            "Softmax",
            "Reshape",
        ]

    @pytest.mark.parametrize(
        ("x_shape", "target", "y_shape"),
        [
            pytest.param(["N", 2, 3], [0, -1], ["N", 6], id="copy_symbolic_dim"),
            pytest.param([2, "L", 3], [1, -1], [1, "M"], id="symbolic_inner_dim"),
        ],
    )
    def test_reshape_minus_one_with_symbolic_dims_is_kept(self, x_shape, target, y_shape):
        model = _model(
            [helper.make_node("Reshape", ["x", "t"], ["y"])],
            [("x", TensorProto.FLOAT, x_shape)],
            [("y", TensorProto.FLOAT, y_shape)],
            [("t", np.array(target, dtype=np.int64))],
        )
        optimized = _check(model, {"x": _float(2, 2, 3)})
        assert numpy_helper.to_array(optimized.graph.initializer[0]).tolist() == target


class TestConstantFolding:
    """Folded values must equal what the runtime computes, dtype included."""

    @pytest.mark.parametrize(
        ("attrs", "expected"),
        [
            pytest.param({"start": 1}, [3], id="start"),
            pytest.param({"start": -1}, [3], id="negative_start"),
            pytest.param({"end": 1}, [2], id="end"),
        ],
    )
    def test_shape_start_end(self, attrs, expected):
        model = _model(
            [helper.make_node("Shape", ["x"], ["sh"], **attrs)],
            [("x", TensorProto.FLOAT, [2, 3])],
            [("sh", TensorProto.INT64, [1])],
        )
        optimized = _check(model, {"x": _float(2, 3)}, constant_folding=True)
        assert numpy_helper.to_array(optimized.graph.initializer[0]).tolist() == expected

    def test_shape_of_symbolic_dim_is_not_folded(self):
        nodes = [helper.make_node("Relu", ["x"], ["r"]), helper.make_node("Shape", ["r"], ["y"])]
        model = _model(
            nodes, [("x", TensorProto.FLOAT, ["N", 2, 3])], [("y", TensorProto.INT64, [3])]
        )
        assert _ops(_check(model, {"x": _float(4, 2, 3)}, constant_folding=True)) == [
            "Relu",
            "Shape",
        ]

    @pytest.mark.parametrize(
        ("node", "initializers", "opset"),
        [
            pytest.param(
                helper.make_node("ReduceSum", ["c", "ax"], ["k"], keepdims=0),
                [("c", np.ones((2, 3), np.float32)), ("ax", np.array([], np.int64))],
                17,
                id="reducesum_empty_axes",
            ),
            pytest.param(
                helper.make_node("ReduceSum", ["c"], ["k"], keepdims=0, axes=[0]),
                [("c", np.ones((2, 3), np.float32))],
                11,
                id="reducesum_axes_attribute",
            ),
            pytest.param(
                helper.make_node("Reshape", ["c", "s"], ["k"]),
                [("c", np.ones((2, 3), np.float32)), ("s", np.array([0, 3], np.int64))],
                17,
                id="reshape_zero_copies_dim",
            ),
            pytest.param(
                helper.make_node("Pow", ["c", "e"], ["k"]),
                [("c", np.array([1.5, 2, 3], np.float32)), ("e", np.array([2, 2, 2], np.int64))],
                17,
                id="pow_keeps_base_dtype",
            ),
        ],
    )
    def test_folded_value_matches_runtime(self, node, initializers, opset):
        nodes = [node, helper.make_node("Add", ["x", "k"], ["y"])]
        model = _model(
            nodes,
            [("x", TensorProto.FLOAT, [2, 3])],
            [("y", TensorProto.FLOAT, [2, 3])],
            initializers,
            opset=opset,
        )
        assert _ops(_check(model, {"x": _float(2, 3)}, constant_folding=True)) == ["Add"]

    @pytest.mark.parametrize("shape", [[2, 3], [0, 2], []])
    def test_default_constant_of_shape_folds_to_float32_zero(self, shape):
        model = _model(
            [helper.make_node("ConstantOfShape", ["shape"], ["y"])],
            [("x", TensorProto.FLOAT, [1])],
            [("y", TensorProto.FLOAT, shape)],
            [("shape", np.asarray(shape, dtype=np.int64))],
        )
        optimized = _check(model, {"x": _float(1)}, constant_folding=True)
        assert not _ops(optimized)
        (output,) = optimized.graph.initializer
        np.testing.assert_array_equal(
            numpy_helper.to_array(output), np.zeros(shape, np.float32), strict=True
        )

    @pytest.mark.parametrize(
        ("start", "limit", "delta", "fold"),
        [(10.0, 11.0, 0.1, False), (1.0, 0.0, -0.1, False), (3.0, 0.0, -0.5, True)],
    )
    def test_float_range_keeps_runtime_rounding(self, start, limit, delta, fold):
        model = _model(
            [helper.make_node("Range", ["s", "l", "d"], ["y"])],
            [("x", TensorProto.FLOAT, [1])],
            [("y", TensorProto.FLOAT, [round((limit - start) / delta)])],
            [("s", np.float32(start)), ("l", np.float32(limit)), ("d", np.float32(delta))],
        )
        feeds = {"x": _float(1)}
        expected = _run(model, feeds)[0]
        optimized = _check(model, feeds, constant_folding=True)
        np.testing.assert_array_equal(_run(optimized, feeds)[0], expected, strict=True)
        assert _ops(optimized) == ([] if fold else ["Range"])

    def test_range_keeps_input_dtype(self):
        model = _model(
            [helper.make_node("Range", ["s", "l", "d"], ["y"])],
            [("x", TensorProto.FLOAT, [1])],
            [("y", TensorProto.INT32, [3])],
            [("s", np.int32(0)), ("l", np.int32(3)), ("d", np.int32(1))],
        )
        optimized = _check(model, {"x": _float(1)}, constant_folding=True)
        (folded,) = optimized.graph.initializer
        assert folded.data_type == TensorProto.INT32


class TestGemmAndMatMul:
    def test_scalar_bias_keeps_float32_after_beta_fold(self):
        nodes = [helper.make_node("Gemm", ["x", "b", "c"], ["y"], alpha=0.5, beta=2.0, transB=1)]
        model = _model(
            nodes,
            [("x", TensorProto.FLOAT, [2, 3])],
            [("y", TensorProto.FLOAT, [2, 4])],
            [("b", _float(4, 3)), ("c", np.float32(3.0))],
        )
        _check(model, {"x": _float(2, 3)}, simplify_gemm=True)

    def test_integer_matmul_add_is_not_fused(self):
        nodes = [
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("Add", ["m", "b"], ["y"]),
        ]
        model = _model(
            nodes,
            [("x", TensorProto.INT32, [2, 3])],
            [("y", TensorProto.INT32, [2, 4])],
            [("w", np.ones((3, 4), np.int32)), ("b", np.ones(4, np.int32))],
        )
        x = np.arange(6, dtype=np.int32).reshape(2, 3)
        assert _ops(_check(model, {"x": x}, fuse_matmul_add=True)) == ["MatMul", "Add"]


class TestRedundantOperations:
    @pytest.mark.parametrize(
        ("node", "constant"),
        [
            pytest.param(
                helper.make_node("Add", ["x", "c"], ["a"]),
                np.zeros((2, 3), np.float32),
                id="add_zero_broadcasts_up",
            ),
            pytest.param(
                helper.make_node("Mul", ["c", "x"], ["a"]),
                np.ones((2, 3), np.float32),
                id="mul_one_broadcasts_up",
            ),
        ],
    )
    def test_identity_constant_that_broadcasts_is_kept(self, node, constant):
        nodes = [node, helper.make_node("Relu", ["a"], ["y"])]
        model = _model(
            nodes,
            [("x", TensorProto.FLOAT, [3])],
            [("y", TensorProto.FLOAT, [2, 3])],
            [("c", constant)],
        )
        assert _ops(_check(model, {"x": _float(3)}, remove_redundant_operations=True)) == [
            node.op_type,
            "Relu",
        ]

    def test_identity_constant_of_same_shape_is_removed(self):
        nodes = [helper.make_node("Add", ["x", "c"], ["a"]), helper.make_node("Relu", ["a"], ["y"])]
        model = _model(
            nodes,
            [("x", TensorProto.FLOAT, [2, 3])],
            [("y", TensorProto.FLOAT, [2, 3])],
            [("c", np.zeros((1, 3), np.float32))],
        )
        assert _ops(_check(model, {"x": _float(2, 3)}, remove_redundant_operations=True)) == [
            "Relu"
        ]

    def test_opset10_pad_attribute_is_supported(self):
        nodes = [
            helper.make_node("Pad", ["x"], ["a"], pads=[0, 0, 0, 0]),
            helper.make_node("Relu", ["a"], ["y"]),
        ]
        model = _model(
            nodes, [("x", TensorProto.FLOAT, [2, 3])], [("y", TensorProto.FLOAT, [2, 3])], opset=10
        )
        _check(model, {"x": _float(2, 3)}, remove_redundant_operations=True)


class TestTopologicalOrder:
    def test_unnamed_node_next_to_synthesized_name_collision(self):
        nodes = [
            helper.make_node("Relu", ["x"], ["a"]),
            helper.make_node("Neg", ["a"], ["b"], name="Relu_0"),
            helper.make_node("Add", ["b", "z"], ["y"]),
        ]
        model = _model(
            nodes,
            [("x", TensorProto.FLOAT, [3])],
            [("y", TensorProto.FLOAT, [3])],
            [("z", np.zeros(3, np.float32))],
        )
        optimized = _check(model, {"x": _float(3)}, reorder_by_strict_topological_order=True)
        assert [node.name for node in optimized.graph.node] == ["", "Relu_0", ""]

    def test_deep_chain_does_not_recurse(self):
        depth = 1500
        nodes = [
            helper.make_node("Relu", ["x" if i == 0 else f"v{i - 1}"], [f"v{i}"])
            for i in range(depth)
        ]
        nodes[-1].output[0] = "y"
        model = _model(nodes, [("x", TensorProto.FLOAT, [3])], [("y", TensorProto.FLOAT, [3])])
        optimized = _check(model, {"x": _float(3)}, reorder_by_strict_topological_order=True)
        assert len(optimized.graph.node) == depth

    def test_out_of_order_nodes_are_sorted(self):
        nodes = [
            helper.make_node("Neg", ["a"], ["y"]),
            helper.make_node("Relu", ["x"], ["a"]),
        ]
        model = _model(nodes, [("x", TensorProto.FLOAT, [3])], [("y", TensorProto.FLOAT, [3])])
        optimized = optimize_onnx(
            model, has_batch_dim=False, reorder_by_strict_topological_order=True
        )
        assert _ops(optimized) == ["Relu", "Neg"]
