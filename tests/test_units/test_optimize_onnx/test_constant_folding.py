"""Tests for constant folding operations."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from slimonnx import evaluate_binary_arithmetic
from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._cst_op import (
    _can_fold_node,
    _execute_aggregation_ops,
    _execute_elementwise_ops,
    _execute_generation_ops,
    _execute_range,
    _execute_reduce_sum,
    _execute_shape_manipulation_ops,
    _execute_type_and_logic_ops,
    _fuse_constant_nodes,
)

# Add parent directory to sys.path for conftest imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from _helpers import (
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
    run_onnx_model,
)


class TestExecuteRange:
    """Test _execute_range function."""

    @pytest.mark.parametrize(
        ("start_val", "limit_val", "delta_val", "dtype", "expected"),
        [
            pytest.param(0, 10, 1, np.int64, np.arange(0, 10, 1), id="basic_int"),
            pytest.param(0, 10, 2, np.int64, np.arange(0, 10, 2), id="custom_step"),
            pytest.param(0.0, 5.0, 0.5, np.float32, np.arange(0.0, 5.0, 0.5), id="float_range"),
        ],
    )
    def test_with_inputs(self, start_val, limit_val, delta_val, dtype, expected):
        """Test range generation with various inputs."""
        start = create_initializer("start", np.array(start_val, dtype=dtype))
        limit = create_initializer("limit", np.array(limit_val, dtype=dtype))
        delta = create_initializer("delta", np.array(delta_val, dtype=dtype))

        node = helper.make_node("Range", inputs=["start", "limit", "delta"], outputs=["Y"])
        initializers = {"start": start, "limit": limit, "delta": delta}

        result = _execute_range(node, initializers)
        if dtype == np.float32:
            assert np.allclose(result, expected)
        else:
            assert np.array_equal(result, expected)

    def test_missing_inputs(self):
        """Test range with missing inputs returns None."""
        start = create_initializer("start", np.array(0, dtype=np.int64))

        node = helper.make_node("Range", inputs=["start", "limit", "delta"], outputs=["Y"])
        initializers = {"start": start}

        result = _execute_range(node, initializers)
        assert result is None

    def test_rejects_non_scalar_input(self):
        """Range cannot fold when an input carries more than one value."""
        initializers = {
            "start": create_initializer("start", np.array([0.0, 1.0], dtype=np.float32)),
            "limit": create_initializer("limit", np.array([10.0], dtype=np.float32)),
            "delta": create_initializer("delta", np.array([2.0], dtype=np.float32)),
        }
        node = helper.make_node("Range", inputs=["start", "limit", "delta"], outputs=["Y"])

        assert _execute_range(node, initializers) is None


class TestExecuteReduceSum:
    """Test _execute_reduce_sum function."""

    @pytest.mark.parametrize(
        ("with_axes", "keepdims", "expected_shape"),
        [
            (True, True, (2, 1)),
            (True, False, (2,)),
            (False, True, ()),
        ],
        ids=["axes_keepdims_true", "axes_keepdims_false", "no_axes"],
    )
    def test_executes_with_axis_options(self, with_axes, keepdims, expected_shape):
        """Test ReduceSum with various axis and keepdims combinations."""
        data = create_initializer(
            "data",
            np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        )

        if with_axes:
            axes_array = np.array([1], dtype=np.int64)
            axes = onnx.numpy_helper.from_array(axes_array, "axes")
            node = helper.make_node(
                "ReduceSum", inputs=["data", "axes"], outputs=["Y"], keepdims=int(keepdims)
            )
            initializers = {"data": data, "axes": axes}
        else:
            node = helper.make_node("ReduceSum", inputs=["data"], outputs=["Y"])
            initializers = {"data": data}

        result = _execute_reduce_sum(node, initializers)
        assert isinstance(result, np.ndarray)
        if expected_shape == ():
            assert np.isclose(result, 21.0)
        else:
            assert result.shape == expected_shape


class TestExecuteBinaryArithmetic:
    """Test evaluate_binary_arithmetic function."""

    @pytest.mark.parametrize(
        ("op", "a_val", "b_val", "expected"),
        [
            pytest.param(
                "Add",
                np.array([1, 2, 3], dtype=np.float32),
                np.array([4, 5, 6], dtype=np.float32),
                np.array([5, 7, 9], dtype=np.float32),
                id="add",
            ),
            pytest.param(
                "Sub",
                np.array([10, 20, 30], dtype=np.float32),
                np.array([1, 2, 3], dtype=np.float32),
                np.array([9, 18, 27], dtype=np.float32),
                id="sub",
            ),
            pytest.param(
                "Mul",
                np.array([2, 3, 4], dtype=np.float32),
                np.array([5, 6, 7], dtype=np.float32),
                np.array([10, 18, 28], dtype=np.float32),
                id="mul",
            ),
        ],
    )
    def test_float_operations(self, op, a_val, b_val, expected):
        """Test binary arithmetic operations with floats."""
        a = create_initializer("a", a_val)
        b = create_initializer("b", b_val)

        node = helper.make_node(op, inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a, "b": b}

        result = evaluate_binary_arithmetic(node, initializers)
        assert np.array_equal(result, expected)

    @pytest.mark.parametrize(
        "dtype_name",
        [
            "float",
            "int",
        ],
        ids=["float_division", "int_division"],
    )
    def test_divides_operands(self, dtype_name):
        """Test Div operation with different numeric types."""
        if dtype_name == "float":
            a = create_initializer("a", np.array([10.0, 20.0, 30.0], dtype=np.float32))
            b = create_initializer("b", np.array([2.0, 4.0, 5.0], dtype=np.float32))
            expected = np.array([5.0, 5.0, 6.0], dtype=np.float32)
        else:
            a = create_initializer("a", np.array([10, 20, 30], dtype=np.int32))
            b = create_initializer("b", np.array([2, 5, 10], dtype=np.int32))
            expected = np.array([5, 4, 3], dtype=np.int32)

        node = helper.make_node("Div", inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a, "b": b}

        result = evaluate_binary_arithmetic(node, initializers)
        if dtype_name == "float":
            assert np.allclose(result, expected)
        else:
            assert np.array_equal(result, expected)

    @pytest.mark.parametrize(("a", "b"), [(1, 0), (-(2**63), -1)])
    def test_invalid_integer_division_cannot_emit_a_folded_initializer(self, a, b):
        operands = {
            name: create_initializer(name, [value], dtype="int64")
            for name, value in (("a", a), ("b", b))
        }
        node = helper.make_node("Div", ["a", "b"], ["quotient"])
        with pytest.raises(ValueError, match="invalid integer division"):
            _fuse_constant_nodes([node], operands, {}, {"quotient"})
        assert "quotient" not in operands

    def test_integer_division_truncates_toward_zero(self):
        """Negative integer quotients follow ONNX, not floor division."""
        a = create_initializer(
            "a",
            np.array([-5, 5, 5, -5, -(2**63) + 1, 2**63 - 1], dtype=np.int64),
            dtype="int64",
        )
        b = create_initializer("b", np.array([2, 2, -2, -2, 3, -3], dtype=np.int64), dtype="int64")
        node = helper.make_node("Div", inputs=["a", "b"], outputs=["Y"])

        result = evaluate_binary_arithmetic(node, {"a": a, "b": b})

        assert result.dtype == np.int64
        assert np.array_equal(
            result,
            np.array(
                [-2, 2, -2, 2, -3074457345618258602, -3074457345618258602],
                dtype=np.int64,
            ),
        )

    @pytest.mark.parametrize(
        ("op_name", "a_val", "b_val", "expected_val"),
        [
            (
                "MatMul",
                np.array([[1, 2], [3, 4]], dtype=np.float32),
                np.array([[5, 6], [7, 8]], dtype=np.float32),
                np.matmul(
                    np.array([[1, 2], [3, 4]]),
                    np.array([[5, 6], [7, 8]]),
                ),
            ),
            (
                "Pow",
                np.array([2, 3, 4], dtype=np.float32),
                np.array([2, 3, 2], dtype=np.float32),
                np.array([4, 27, 16], dtype=np.float32),
            ),
        ],
        ids=["matmul_2d", "elementwise_pow"],
    )
    def test_executes_higher_order_operations(self, op_name, a_val, b_val, expected_val):
        """Test MatMul and Pow operations."""
        a = create_initializer("a", a_val)
        b = create_initializer("b", b_val)

        node = helper.make_node(op_name, inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a, "b": b}

        result = evaluate_binary_arithmetic(node, initializers)
        assert np.allclose(result, expected_val)


class TestCanFoldNode:
    """Test _can_fold_node function."""

    @pytest.mark.parametrize(
        ("all_in_initializers", "some_in_delete_list"),
        [
            (True, False),
            (False, True),
        ],
        ids=["all_constant", "mixed_constant_and_deleted"],
    )
    def test_determines_foldability(self, all_in_initializers, some_in_delete_list):
        """Test node foldability with various input source combinations."""
        a = create_initializer("a", np.array([1, 2], dtype=np.float32))

        if all_in_initializers:
            b = create_initializer("b", np.array([3, 4], dtype=np.float32))
            node = helper.make_node("Add", inputs=["a", "b"], outputs=["Y"])
            initializers = {"a": a, "b": b}
            nodes_to_delete = []
        else:
            node = helper.make_node("Add", inputs=["a", "Y1"], outputs=["Y"])
            initializers = {"a": a}
            nodes_to_delete = ["Y1"]

        result = _can_fold_node(node, initializers, nodes_to_delete)
        assert result is True

    def test_missing_input(self):
        """Test node cannot be folded when inputs are missing."""
        a = create_initializer("a", np.array([1, 2], dtype=np.float32))

        node = helper.make_node("Add", inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a}

        result = _can_fold_node(node, initializers, [])
        assert result is False


class TestExecuteElementwiseOps:
    """Test _execute_elementwise_ops function."""

    @pytest.mark.parametrize(
        ("op_name", "input_val", "expected_val"),
        [
            (
                "Relu",
                np.array([-1, 0, 1, 2], dtype=np.float32),
                np.array([0, 0, 1, 2], dtype=np.float32),
            ),
            (
                "Neg",
                np.array([1, 2, -3], dtype=np.float32),
                np.array([-1, -2, 3], dtype=np.float32),
            ),
            (
                "Sqrt",
                np.array([0, 1, 4, 9], dtype=np.float32),
                np.array([0, 1, 2, 3], dtype=np.float32),
            ),
        ],
        ids=["clips_to_zero", "negate", "square_root"],
    )
    def test_executes_unary_ops(self, op_name, input_val, expected_val):
        """Test unary elementwise operations."""
        data = create_initializer("data", input_val)

        node = helper.make_node(op_name, inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_elementwise_ops(node, initializers)
        assert np.array_equal(result, expected_val)

    def test_elementwise_add(self):
        """Test elementwise Add via _execute_elementwise_ops."""
        a = create_initializer("a", np.array([1, 2], dtype=np.float32))
        b = create_initializer("b", np.array([3, 4], dtype=np.float32))

        node = helper.make_node("Add", inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a, "b": b}

        result = _execute_elementwise_ops(node, initializers)
        assert np.array_equal(result, np.array([4, 6], dtype=np.float32))

    def test_unknown_op(self):
        """Test unknown elementwise operation returns None."""
        data = create_initializer("data", np.array([1, 2], dtype=np.float32))

        node = helper.make_node("UnknownOp", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_elementwise_ops(node, initializers)
        assert result is None


class TestExecuteTypeAndLogicOps:
    """Test _execute_type_and_logic_ops function."""

    def test_cast_to_float(self):
        """Test Cast to float."""
        data = create_initializer("data", np.array([1, 2, 3], dtype=np.int32))

        node = helper.make_node("Cast", inputs=["data"], outputs=["Y"], to=TensorProto.FLOAT)
        initializers = {"data": data}

        result = _execute_type_and_logic_ops(node, initializers, {})
        assert result is not None
        assert result.dtype == np.float32

    def test_rejects_unsupported_cast_dtype(self):
        """An unknown ONNX dtype must not be approximated during folding."""
        data = create_initializer("data", np.array([1.0, 2.0], dtype=np.float32))
        node = helper.make_node("Cast", inputs=["data"], outputs=["Y"], to=9999)

        with pytest.raises(ValueError, match="Unsupported Cast dtype: 9999"):
            _execute_type_and_logic_ops(node, {"data": data}, {})

    def test_produces_elementwise_equality_mask(self):
        """Test Equal operation."""
        a = create_initializer("a", np.array([1, 2, 3], dtype=np.int32))
        b = create_initializer("b", np.array([1, 2, 4], dtype=np.int32))

        node = helper.make_node("Equal", inputs=["a", "b"], outputs=["Y"])
        initializers = {"a": a, "b": b}

        result = _execute_type_and_logic_ops(node, initializers, {})
        assert np.array_equal(result, np.array([True, True, False]))

    @pytest.mark.parametrize(
        ("cond_val", "expected_val"),
        [
            (np.array([True, False, True], dtype=bool), np.array([1, 20, 3], dtype=np.float32)),
            (np.array([False, True, False], dtype=bool), np.array([10, 2, 30], dtype=np.float32)),
        ],
        ids=["standard_where", "inverted_condition"],
    )
    def test_selects_via_condition(self, cond_val, expected_val):
        """Test Where operation with different conditions."""
        cond = create_initializer("cond", cond_val)
        x = create_initializer("x", np.array([1, 2, 3], dtype=np.float32))
        y = create_initializer("y", np.array([10, 20, 30], dtype=np.float32))

        node = helper.make_node("Where", inputs=["cond", "x", "y"], outputs=["Y"])
        initializers = {"cond": cond, "x": x, "y": y}

        result = _execute_type_and_logic_ops(node, initializers, {})
        assert np.array_equal(result, expected_val)

    def test_broadcasts_to_target_shape(self):
        """Test Expand operation."""
        data = create_initializer("data", np.array([1, 2], dtype=np.float32).reshape(2, 1))

        node = helper.make_node("Expand", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}
        shapes = {"Y": (2, 3)}

        result = _execute_type_and_logic_ops(node, initializers, shapes)  # type: ignore[arg-type]  # dict invariance
        assert result is not None
        assert result.shape == (2, 3)

    def test_broadcasts_scalar_to_vector_shape(self):
        """Scalar shape metadata is normalized before Expand broadcasts."""
        data = create_initializer("data", np.array(5.0, dtype=np.float32))
        node = helper.make_node("Expand", inputs=["data"], outputs=["Y"])

        result = _execute_type_and_logic_ops(node, {"data": data}, {"Y": 3})

        assert np.array_equal(result, np.array([5.0, 5.0, 5.0], dtype=np.float32))

    def test_unknown_logic_op(self):
        """Test unknown logic operation returns None."""
        data = create_initializer("data", np.array([1], dtype=np.float32))

        node = helper.make_node("UnknownLogic", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_type_and_logic_ops(node, initializers, {})
        assert result is None


class TestExecuteShapeManipulationOps:
    """Test _execute_shape_manipulation_ops function."""

    def test_produces_reshaped_array(self):
        """Test Reshape operation."""
        data = create_initializer("data", np.array([1, 2, 3, 4, 5, 6], dtype=np.float32))
        shape_array = np.array([2, 3], dtype=np.int64)
        shape_init = onnx.numpy_helper.from_array(shape_array, "shape")

        node = helper.make_node("Reshape", inputs=["data", "shape"], outputs=["Y"])
        initializers = {"data": data, "shape": shape_init}
        nodes_dict: dict[str, Any] = {}

        result = _execute_shape_manipulation_ops(node, initializers, {}, nodes_dict)
        assert result is not None
        assert result.shape == (2, 3)

    def test_unknown_shape_op(self):
        """Test unknown shape manipulation operation returns None."""
        data = create_initializer("data", np.array([1, 2, 3], dtype=np.float32))

        node = helper.make_node("UnknownShape", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_shape_manipulation_ops(node, initializers, {}, {})
        assert result is None

    def test_gathers_indexed_constant_values(self):
        """Gather folds the selected values rather than shape metadata."""
        data = create_initializer("data", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        indices = create_initializer("indices", np.array([0, 2, 3], dtype=np.int64), "int64")
        node = helper.make_node("Gather", ["data", "indices"], ["Y"], axis=0)

        result = _execute_shape_manipulation_ops(
            node,
            {"data": data, "indices": indices},
            {},
            {},
        )

        assert np.array_equal(result, np.array([1.0, 3.0, 4.0], dtype=np.float32))

    @pytest.mark.parametrize(
        ("data", "inputs", "parameters", "expected"),
        [
            pytest.param(
                np.arange(6, dtype=np.float32),
                ["data", "starts", "ends"],
                {"starts": [1], "ends": [4]},
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
                id="default_axis_and_step",
            ),
            pytest.param(
                np.arange(12, dtype=np.float32).reshape(3, 4),
                ["data", "starts", "ends", "axes"],
                {"starts": [1], "ends": [3], "axes": [1]},
                np.arange(12, dtype=np.float32).reshape(3, 4)[:, 1:3],
                id="explicit_axis",
            ),
            pytest.param(
                np.arange(10, dtype=np.float32),
                ["data", "starts", "ends", "axes", "steps"],
                {"starts": [1], "ends": [8], "axes": [0], "steps": [2]},
                np.arange(10, dtype=np.float32)[1:8:2],
                id="explicit_step",
            ),
        ],
    )
    def test_slices_constant_values(self, data, inputs, parameters, expected):
        """Slice honors default and explicit axis/step inputs."""
        initializers = {"data": create_initializer("data", data)}
        initializers.update(
            {
                name: create_initializer(name, np.array(values, dtype=np.int64), "int64")
                for name, values in parameters.items()
            }
        )
        node = helper.make_node("Slice", inputs, ["Y"])

        result = _execute_shape_manipulation_ops(node, initializers, {}, {})

        assert np.array_equal(result, expected)

    @pytest.mark.parametrize(
        ("data", "axes", "expected_shape"),
        [
            pytest.param(np.arange(3, dtype=np.float32), [0], (1, 3), id="single_axis"),
            pytest.param(
                np.arange(4, dtype=np.float32).reshape(2, 2),
                [0, 3],
                (1, 2, 2, 1),
                id="multiple_axes",
            ),
        ],
    )
    def test_unsqueezes_constant_values(self, data, axes, expected_shape):
        """Unsqueeze folds both one-axis and multi-axis input forms."""
        initializers = {
            "data": create_initializer("data", data),
            "axes": create_initializer("axes", np.array(axes, dtype=np.int64), "int64"),
        }
        node = helper.make_node("Unsqueeze", ["data", "axes"], ["Y"])

        result = _execute_shape_manipulation_ops(node, initializers, {}, {})

        assert result is not None
        assert result.shape == expected_shape
        assert np.array_equal(result, np.expand_dims(data, axis=tuple(axes)))


class TestExecuteAggregationOps:
    """Test _execute_aggregation_ops function."""

    def test_concat_with_shape(self):
        """Test Concat when inputs are shape values."""
        a_array = np.array([2, 3], dtype=np.int64)
        b_array = np.array([4, 5], dtype=np.int64)
        a = onnx.numpy_helper.from_array(a_array, "a")
        b = onnx.numpy_helper.from_array(b_array, "b")

        node = helper.make_node("Concat", inputs=["a", "b"], outputs=["Y"], axis=0)
        initializers = {"a": a, "b": b}
        # This simulates concatenating shape values
        shapes = {"Y": [2, 3, 4, 5]}

        result = _execute_aggregation_ops(node, initializers, shapes)  # type: ignore[arg-type]  # dict invariance
        assert isinstance(result, np.ndarray)
        assert np.array_equal(result, np.array([2, 3, 4, 5], dtype=np.int64))

    def test_concat_uses_constant_values_not_output_shape(self):
        """Constant data concatenation must retain values and dtype."""
        a = create_initializer("a", np.array([1.0, 2.0], dtype=np.float32))
        b = create_initializer("b", np.array([3.0, 4.0, 5.0], dtype=np.float32))
        node = helper.make_node("Concat", inputs=["a", "b"], outputs=["Y"], axis=0)

        result = _execute_aggregation_ops(node, {"a": a, "b": b}, {"Y": [5]})

        assert result is not None
        assert result.dtype == np.float32
        assert np.array_equal(result, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))

    def test_unknown_aggregation_op(self):
        """Test unknown aggregation operation returns None."""
        data = create_initializer("data", np.array([1, 2], dtype=np.float32))

        node = helper.make_node("UnknownAgg", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_aggregation_ops(node, initializers, {})
        assert result is None


class TestExecuteGenerationOps:
    """Test _execute_generation_ops function."""

    def test_range_via_generation(self):
        """Test Range via _execute_generation_ops."""
        start = create_initializer("start", np.array(0, dtype=np.int64))
        limit = create_initializer("limit", np.array(5, dtype=np.int64))
        delta = create_initializer("delta", np.array(1, dtype=np.int64))

        node = helper.make_node("Range", inputs=["start", "limit", "delta"], outputs=["Y"])
        initializers = {"start": start, "limit": limit, "delta": delta}

        result = _execute_generation_ops(node, initializers)
        assert np.array_equal(result, np.arange(0, 5, 1))

    def test_unknown_generation_op(self):
        """Test unknown generation operation returns None."""
        data = create_initializer("data", np.array([1], dtype=np.float32))

        node = helper.make_node("UnknownGen", inputs=["data"], outputs=["Y"])
        initializers = {"data": data}

        result = _execute_generation_ops(node, initializers)
        assert result is None


class TestFuseConstantNodes:
    """Test _fuse_constant_nodes function."""

    def test_removes_shape_node_when_foldable(self):
        """Test fusing Shape node to constant."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "int64", [2])

        shape_node = helper.make_node("Shape", inputs=["X"], outputs=["Y"])

        model = create_minimal_onnx_model([shape_node], [X], [Y])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}
        shapes = {"X": [2, 3], "Y": [2]}

        new_nodes, _ = _fuse_constant_nodes(nodes, initializers, shapes)  # type: ignore[arg-type]  # dict invariance
        # Shape node should be removed
        assert all(node.op_type != "Shape" for node in new_nodes)

    def test_removes_arithmetic_node_on_constant_inputs(self):
        """Test fusing arithmetic on constants."""
        a = create_initializer("a", np.array([1, 2, 3], dtype=np.float32))
        b = create_initializer("b", np.array([4, 5, 6], dtype=np.float32))

        X = create_tensor_value_info("X", "float32", [3])
        Y = create_tensor_value_info("Y", "float32", [3])

        add_node = helper.make_node("Add", inputs=["a", "b"], outputs=["Y"])

        model = create_minimal_onnx_model([add_node], [X], [Y], [a, b])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}
        shapes = {"Y": [3]}

        new_nodes, _ = _fuse_constant_nodes(nodes, initializers, shapes)  # type: ignore[arg-type]  # dict invariance
        # Add node should be removed since inputs are constants
        assert all(node.op_type != "Add" for node in new_nodes)

    def test_gather_uses_constant_index_chain_before_shape_inference(self):
        x = create_tensor_value_info("X", "float32", [4])
        y = create_tensor_value_info("Y", "float32", [1])
        a = create_initializer("a", [2**54 - 1], dtype="int64")
        b = create_initializer("b", [2**53], dtype="int64")
        nodes = [
            helper.make_node("Div", ["a", "b"], ["q"]),
            helper.make_node("Add", ["q", "q"], ["index"]),
            helper.make_node("Gather", ["X", "index"], ["Y"], axis=0),
        ]
        model = create_minimal_onnx_model(nodes, [x], [y], [a, b])
        optimized = optimize_onnx(model, constant_folding=True, has_batch_dim=False)

        assert [n.op_type for n in optimized.graph.node] == ["Gather"]
        output = run_onnx_model(optimized, {"X": np.array([3, 5, 7, 11], dtype=np.float32)})[0]
        assert output.tolist() == [7.0]

    def test_removes_sqrt_node_on_constant_input(self):
        """Fold a unary Sqrt while preserving its floating dtype and value."""
        source = create_initializer("source", np.array([0.0, 4.0, 9.0], dtype=np.float32))
        x = create_tensor_value_info("X", "float32", [3])
        y = create_tensor_value_info("Y", "float32", [3])
        sqrt = helper.make_node("Sqrt", inputs=["source"], outputs=["root"])
        add = helper.make_node("Add", inputs=["X", "root"], outputs=["Y"])
        model = create_minimal_onnx_model([sqrt, add], [x], [y], [source])

        optimized = optimize_onnx(
            model,
            constant_folding=True,
            simplify_gemm=True,
            has_batch_dim=False,
        )

        assert [node.op_type for node in optimized.graph.node] == ["Add"]
        root = next(init for init in optimized.graph.initializer if init.name == "root")
        root_value = onnx.numpy_helper.to_array(root)
        assert root_value.dtype == np.float32
        assert np.array_equal(root_value, np.array([0.0, 2.0, 3.0], dtype=np.float32))
        output = run_onnx_model(optimized, {"X": np.ones(3, dtype=np.float32)})[0]
        assert np.array_equal(output, np.array([1.0, 3.0, 4.0], dtype=np.float32))

    def test_no_foldable_nodes(self):
        """Test with no constant operations to fold."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])

        relu_node = helper.make_node("Relu", inputs=["X"], outputs=["Y"])

        model = create_minimal_onnx_model([relu_node], [X], [Y])
        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}
        shapes = {"Y": [2, 3]}

        new_nodes, _ = _fuse_constant_nodes(nodes, initializers, shapes)  # type: ignore[arg-type]  # dict invariance
        # Relu node should remain
        assert len(new_nodes) == 1
        assert new_nodes[0].op_type == "Relu"

    def test_preserves_unsupported_node_with_constant_inputs(self):
        """Foldability alone must not delete an operation the executor cannot run."""
        data = create_initializer("data", np.array([1.0], dtype=np.float32))
        node = helper.make_node("UnsupportedOp", ["data"], ["Y"])

        new_nodes, new_initializers = _fuse_constant_nodes(
            [node],
            {"data": data},
            {},
        )

        assert list(new_nodes) == [node]
        assert new_initializers == {"data": data}

    def test_constant_concat_preserves_values_end_to_end(self):
        """The optimized model executes the folded constant data values."""
        x = create_tensor_value_info("X", "float32", [5])
        y = create_tensor_value_info("Y", "float32", [5])
        a = create_initializer("a", np.array([1.0, 2.0], dtype=np.float32))
        b = create_initializer("b", np.array([3.0, 4.0, 5.0], dtype=np.float32))
        concat = helper.make_node("Concat", inputs=["a", "b"], outputs=["C"], axis=0)
        add = helper.make_node("Add", inputs=["X", "C"], outputs=["Y"])
        model = create_minimal_onnx_model([concat, add], [x], [y], [a, b])

        optimized = optimize_onnx(
            model,
            constant_folding=True,
            simplify_gemm=True,
            has_batch_dim=False,
        )

        assert [node.op_type for node in optimized.graph.node] == ["Add"]
        output = run_onnx_model(optimized, {"X": np.zeros(5, dtype=np.float32)})[0]
        assert output.dtype == np.float32
        assert np.array_equal(output, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))

    def test_shape_chain_folding_preserves_vit_class_token_shape(self):
        """Fold Shape values, not the runtime shapes of shape tensors."""
        x = create_tensor_value_info("X", "float32", [2, 3, 4])
        y = create_tensor_value_info("Y", "float32", [2, 1, 5])
        initializers = [
            create_initializer("batch_index", np.array(0, dtype=np.int64), dtype="int64"),
            create_initializer("one", np.array([1], dtype=np.int64), dtype="int64"),
            create_initializer("width", np.array([5], dtype=np.int64), dtype="int64"),
            create_initializer("cls_token", np.arange(5, dtype=np.float32)),
        ]
        fill = onnx.numpy_helper.from_array(np.array([0], dtype=np.float32), name="fill")
        nodes = [
            helper.make_node("Shape", inputs=["X"], outputs=["input_shape"]),
            helper.make_node(
                "Gather",
                inputs=["input_shape", "batch_index"],
                outputs=["batch"],
                axis=0,
            ),
            helper.make_node("Unsqueeze", inputs=["batch"], outputs=["batch_axis"], axes=[0]),
            helper.make_node(
                "Concat",
                inputs=["batch_axis", "one", "width"],
                outputs=["token_shape"],
                axis=0,
            ),
            helper.make_node(
                "ConstantOfShape", inputs=["token_shape"], outputs=["tokens"], value=fill
            ),
            helper.make_node("Add", inputs=["tokens", "cls_token"], outputs=["Y"]),
        ]
        graph = helper.make_graph(nodes, "vit_shape_chain", [x], [y], initializer=initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
        inputs = {"X": np.zeros((2, 3, 4), dtype=np.float32)}
        expected = run_onnx_model(model, inputs)[0]

        optimized = optimize_onnx(
            model,
            constant_folding=True,
            simplify_gemm=True,
            has_batch_dim=False,
        )

        actual = run_onnx_model(optimized, inputs)[0]
        assert actual.shape == (2, 1, 5)
        assert np.array_equal(actual, expected)

    def test_folded_graph_output_initializer_remains_executable(self):
        """A folded graph output survives both folding and Gemm cleanup."""
        y = create_tensor_value_info("Y", "int32", [2])
        a = create_initializer("a", np.array([-5, 5], dtype=np.int32), dtype="int32")
        b = create_initializer("b", np.array([2, -2], dtype=np.int32), dtype="int32")
        div = helper.make_node("Div", inputs=["a", "b"], outputs=["Y"])
        model = create_minimal_onnx_model([div], [], [y], [a, b])

        optimized = optimize_onnx(
            model,
            constant_folding=True,
            simplify_gemm=True,
            reorder_by_strict_topological_order=True,
            has_batch_dim=False,
        )

        assert len(optimized.graph.node) == 0
        assert [initializer.name for initializer in optimized.graph.initializer] == [
            optimized.graph.output[0].name
        ]
        output = run_onnx_model(optimized, {})[0]
        assert np.array_equal(output, np.array([-2, -2], dtype=np.int32))

    def test_folded_bfloat16_cast_preserves_declared_type_and_rounding(self):
        """A folded Cast emits BFLOAT16 data instead of a FLOAT16 approximation."""
        values = np.array(
            [
                0.0,
                1.0,
                -2.5,
                np.inf,
                -np.inf,
                np.nan,
                1.00390625,
                1.01171875,
            ],
            dtype=np.float32,
        )
        data = create_initializer("data", values)
        output = helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [len(values)])
        cast_node = helper.make_node(
            "Cast",
            inputs=["data"],
            outputs=["Y"],
            to=TensorProto.BFLOAT16,
        )
        model = create_minimal_onnx_model([cast_node], [], [output], [data])
        assert model.graph.node[0].op_type == "Cast"
        assert model.graph.node[0].attribute[0].i == TensorProto.BFLOAT16

        optimized = optimize_onnx(
            model,
            constant_folding=True,
            simplify_gemm=True,
            has_batch_dim=False,
        )

        assert list(optimized.graph.node) == []
        assert optimized.graph.output[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
        assert len(optimized.graph.initializer) == 1
        initializer = optimized.graph.initializer[0]
        assert initializer.name == "Y"
        assert initializer.data_type == TensorProto.BFLOAT16
        assert list(initializer.int32_data) == [
            0x0000,
            0x3F80,
            0xC020,
            0x7F80,
            0xFF80,
            0x7FC0,
            0x3F80,
            0x3F82,
        ]
        decoded = onnx.numpy_helper.to_array(initializer)
        expected = np.array(
            [0.0, 1.0, -2.5, np.inf, -np.inf, np.nan, 1.0, 1.015625],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(decoded, expected)
        onnx.checker.check_model(optimized)
