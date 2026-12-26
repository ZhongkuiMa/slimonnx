"""Fuse constant-input operations by pre-computing results."""

__docformat__ = "restructuredtext"
__all__ = ["_fold_static_arithmetic", "_fuse_constant_nodes", "evaluate_binary_arithmetic"]

from typing import cast

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._constants import ONNX_DTYPE_TO_NUMPY
from slimonnx.optimize_onnx._onnx_attrs import get_onnx_attrs

type _ConstantValue = np.ndarray | TensorProto
_BINARY_OPS = frozenset({"Add", "Sub", "Mul", "Div", "MatMul", "Pow"})


def _ensure_shape_is_list(shape: int | list[int]) -> list[int]:
    """Convert scalar shape to list if needed.

    Some ONNX operations return shape as int (scalar) rather than list.
    This normalizes to always return a list.

    :param shape: Shape as int or list.

    :return: Shape as list
    """
    return [shape] if isinstance(shape, int) else shape


def _execute_gather(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray | None:
    """Execute Gather operation on constant inputs.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if not a Gather operation
    """
    if node.op_type != "Gather":
        return None

    if node.input[0] not in initializers or node.input[1] not in initializers:
        return None

    data = onnx.numpy_helper.to_array(initializers[node.input[0]])
    indices = onnx.numpy_helper.to_array(initializers[node.input[1]])
    axis = get_onnx_attrs(node, initializers)["axis"]

    return cast(np.ndarray, np.take(data, indices, axis=axis))


def _execute_slice(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray | None:
    """Execute Slice operation on constant inputs.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if not a Slice operation
    """
    if node.op_type != "Slice":
        return None

    if node.input[0] not in initializers:
        return None

    data = onnx.numpy_helper.to_array(initializers[node.input[0]])
    starts = onnx.numpy_helper.to_array(initializers[node.input[1]])
    ends = onnx.numpy_helper.to_array(initializers[node.input[2]])

    # Optional axes parameter
    if len(node.input) > 3 and node.input[3] in initializers:
        axes = onnx.numpy_helper.to_array(initializers[node.input[3]])
    else:
        axes = np.arange(len(starts))

    # Optional steps parameter
    if len(node.input) > 4 and node.input[4] in initializers:
        steps = onnx.numpy_helper.to_array(initializers[node.input[4]])
    else:
        steps = np.ones_like(starts)

    # Build slice objects
    slices = [slice(None)] * len(data.shape)
    for i, axis in enumerate(axes):
        slices[axis] = slice(starts[i], ends[i], steps[i])

    return data[tuple(slices)]


def _execute_unsqueeze(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray | None:
    """Execute Unsqueeze operation on constant inputs.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if not an Unsqueeze operation
    """
    if node.op_type != "Unsqueeze":
        return None

    if node.input[0] not in initializers:
        return None

    data = onnx.numpy_helper.to_array(initializers[node.input[0]])
    if len(node.input) == 1:
        axes = get_onnx_attrs(node, initializers)["axes"]
        if axes is None:
            return None
        axes_array = np.asarray(axes, dtype=np.int64)
    else:
        axes_array = onnx.numpy_helper.to_array(initializers[node.input[1]])

    return np.expand_dims(data, axis=tuple(axes_array))


def _execute_gather_slice_unsqueeze(
    node: NodeProto,
    initializers: dict[str, TensorProto],
    shapes: dict[str, int | list[int]],
    nodes_dict: dict[str, NodeProto],
) -> np.ndarray:
    """Execute Gather, Slice, or Unsqueeze operations.

    Dispatcher for shape manipulation operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes.

    :param nodes_dict: Dictionary mapping output names to nodes.

    :return: Computed value
    """
    # Shape nodes are folded to initializers before their consumers. Execute
    # those initializer values directly; the shape map contains tensor geometry,
    # not the integer values carried by shape tensors.
    result = _execute_gather(node, initializers)
    if result is not None:
        return result

    result = _execute_slice(node, initializers)
    if result is not None:
        return result

    result = _execute_unsqueeze(node, initializers)
    if result is not None:
        return result

    raise NotImplementedError(f"Not supported operation in shape manipulation: {node.op_type}.")


def _execute_range(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray | None:
    """Execute Range operation.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if inputs not available
    """
    if (
        node.input[0] not in initializers
        or node.input[1] not in initializers
        or node.input[2] not in initializers
    ):
        return None

    start_array = onnx.numpy_helper.to_array(initializers[node.input[0]])
    limit_array = onnx.numpy_helper.to_array(initializers[node.input[1]])
    delta_array = onnx.numpy_helper.to_array(initializers[node.input[2]])

    start = start_array.item() if start_array.ndim == 0 or start_array.size == 1 else None
    limit = limit_array.item() if limit_array.ndim == 0 or limit_array.size == 1 else None
    delta = delta_array.item() if delta_array.ndim == 0 or delta_array.size == 1 else None

    if not (start is not None and limit is not None and delta is not None):
        return None

    dtype = start_array.dtype
    if delta == 0 or limit_array.dtype != dtype or delta_array.dtype != dtype:
        return None
    if np.issubdtype(dtype, np.floating):
        # Multiplication by the index and successive additions can round differently.
        # Fold only when all terms fit exactly on a common binary grid.
        if not np.isfinite([start, limit, delta]).all():
            return None
        ratios = [value.as_integer_ratio() for value in (start, limit, delta)]
        scale = max(denominator for _, denominator in ratios)
        lo, hi, step = (num * (scale // den) for num, den in ratios)
        if max(abs(lo), abs(hi), abs(step), abs(hi - lo)) > 1 << (np.finfo(dtype).nmant + 1):
            return None
    return np.arange(start, limit, delta, dtype=dtype)


def _execute_reduce_sum(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray:
    """Execute ReduceSum operation.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value
    """
    tensor = onnx.numpy_helper.to_array(initializers[node.input[0]])
    attrs = get_onnx_attrs(node, initializers)

    # Opset >= 13 passes axes as input 1; earlier opsets use the attribute.
    # Absent or empty axes reduce every axis (noop_with_empty_axes=1 is
    # rejected by the attribute extractor).
    if len(node.input) > 1 and node.input[1]:
        axes = onnx.numpy_helper.to_array(initializers[node.input[1]]).reshape(-1)
    else:
        axes = np.asarray(attrs.get("axes") or (), dtype=np.int64)
    axis = tuple(int(a) for a in axes) if axes.size else None
    total = (
        np.sum(tensor, axis=axis, keepdims=True) if attrs["keepdims"] else np.sum(tensor, axis=axis)
    )
    return cast(np.ndarray, np.asarray(total).astype(tensor.dtype, copy=False))


def _execute_concat(
    node: NodeProto, initializers: dict[str, TensorProto], shapes: dict[str, int | list[int]]
) -> np.ndarray:
    """Execute Concat operation.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes retained for dispatcher API
        compatibility. Concat values are computed from their inputs.

    :return: Computed value
    """
    tensor_list = [onnx.numpy_helper.to_array(initializers[name]) for name in node.input]
    axis = get_onnx_attrs(node, initializers)["axis"]
    return cast(np.ndarray, np.concatenate(tensor_list, axis=axis))


def evaluate_binary_arithmetic(node: NodeProto, initializers: dict[str, TensorProto]) -> np.ndarray:
    """Evaluate Add, Sub, Mul, Div, MatMul or Pow on static ONNX operands.

    :param node: Binary arithmetic node with two named inputs.
    :param initializers: Initializers containing both input tensors.
    :return: Result array in the ONNX output dtype.
    :raises ValueError: If the operation, operand types or integer quotient are invalid.
    """
    if len(node.input) != 2 or not all(node.input):
        raise ValueError(f"{node.op_type} requires two named operands")
    tensor1 = onnx.numpy_helper.to_array(initializers[node.input[0]])
    tensor2 = onnx.numpy_helper.to_array(initializers[node.input[1]])
    op_type = node.op_type

    if op_type != "Pow" and tensor1.dtype != tensor2.dtype:
        raise ValueError(f"{op_type} node {node.output[0]!r} requires matching operand types.")
    if op_type == "Add":
        return np.asarray(tensor1 + tensor2)
    if op_type == "Sub":
        return np.asarray(tensor1 - tensor2)
    if op_type == "Mul":
        return np.asarray(tensor1 * tensor2)
    if op_type == "Div":
        if not np.issubdtype(tensor1.dtype, np.integer):
            return np.asarray(tensor1 / tensor2)
        # ONNX truncates toward zero. Correct negative non-integral floor
        # quotients without casting to float or negating the minimum integer.
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                quotient, remainder = np.divmod(tensor1, tensor2)
        except FloatingPointError as exc:
            raise ValueError(
                f"Div node {node.output[0]!r} has invalid integer division: {exc}"
            ) from exc
        return np.asarray(quotient + ((quotient < 0) & (remainder != 0)))
    if op_type == "MatMul":
        return np.asarray(np.matmul(tensor1, tensor2))
    if op_type == "Pow":
        # ONNX Pow returns the base type whatever the exponent type.
        return np.asarray(np.power(tensor1, tensor2), dtype=tensor1.dtype)
    raise ValueError(f"Unsupported binary arithmetic operation: {op_type}")


def _fold_static_arithmetic(
    nodes: list[NodeProto], initializers: dict[str, TensorProto]
) -> list[NodeProto]:
    """Resolve initializer-only arithmetic needed as controls by shape inference."""
    remaining = []
    for node in nodes:
        if (
            node.domain in ("", "ai.onnx")
            and node.op_type in _BINARY_OPS
            and len(node.output) == 1
            and all(name in initializers for name in node.input)
        ):
            value = evaluate_binary_arithmetic(node, initializers)
            initializers[node.output[0]] = onnx.numpy_helper.from_array(value, node.output[0])
        else:
            remaining.append(node)
    return remaining


def _can_fold_node(
    node: NodeProto, initializers: dict[str, TensorProto], nodes_to_delete: list[str]
) -> bool:
    """Check if all node inputs are available for constant folding.

    :param node: Node to check.

    :param initializers: Dictionary of initializers.

    :param nodes_to_delete: List of nodes marked for deletion.

    :return: True if node can be folded
    """
    return all(
        input_name in initializers or input_name in nodes_to_delete for input_name in node.input
    )


def _execute_shape_manipulation_ops(
    node: NodeProto,
    initializers: dict[str, TensorProto],
    shapes: dict[str, int | list[int]],
    nodes_dict: dict[str, NodeProto],
) -> np.ndarray | None:
    """Execute shape manipulation operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes.

    :param nodes_dict: Dictionary mapping output names to nodes.

    :return: Computed value or None if not a shape manipulation op
    """
    op_type = node.op_type

    if op_type in {"Gather", "Slice", "Unsqueeze"}:
        return _execute_gather_slice_unsqueeze(node, initializers, shapes, nodes_dict)

    if op_type == "Reshape":
        data = onnx.numpy_helper.to_array(initializers[node.input[0]])
        shape = [int(d) for d in onnx.numpy_helper.to_array(initializers[node.input[1]])]
        allowzero = get_onnx_attrs(node, initializers)["allowzero"]
        if not allowzero:
            # A 0 entry copies the input dim at the same index.
            shape = [data.shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return data.reshape(shape)

    return None


def _execute_generation_ops(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> np.ndarray | None:
    """Execute generation operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if not a generation op
    """
    op_type = node.op_type

    if op_type == "Range":
        return _execute_range(node, initializers)

    if op_type == "ConstantOfShape":
        shape_tensor = onnx.numpy_helper.to_array(initializers[node.input[0]])
        shape = shape_tensor.tolist() if shape_tensor.ndim > 0 else [int(shape_tensor)]
        value = get_onnx_attrs(node, initializers)["value"]
        return np.full(shape, value.reshape(()), dtype=value.dtype)

    return None


def _execute_aggregation_ops(
    node: NodeProto, initializers: dict[str, TensorProto], shapes: dict[str, int | list[int]]
) -> np.ndarray | None:
    """Execute aggregation operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes.

    :return: Computed value or None if not an aggregation op
    """
    op_type = node.op_type

    if op_type == "ReduceSum":
        return _execute_reduce_sum(node, initializers)

    if op_type == "Concat":
        return _execute_concat(node, initializers, shapes)

    return None


def _execute_elementwise_ops(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> np.ndarray | None:
    """Execute element-wise operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :return: Computed value or None if not an element-wise op
    """
    op_type = node.op_type

    if op_type in {"Relu", "Neg", "Sqrt"}:
        tensor = onnx.numpy_helper.to_array(initializers[node.input[0]])
        if op_type == "Relu":
            return np.asarray(np.maximum(tensor, 0))
        if op_type == "Neg":
            return -tensor
        return cast(np.ndarray, np.sqrt(tensor))

    if op_type in _BINARY_OPS:
        return evaluate_binary_arithmetic(node, initializers)

    return None


def _execute_type_and_logic_ops(
    node: NodeProto, initializers: dict[str, TensorProto], shapes: dict[str, int | list[int]]
) -> _ConstantValue | None:
    """Execute type conversion and logic operations.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes.

    :return: Computed value or None if not a type/logic op
    """
    op_type = node.op_type

    if op_type == "Cast":
        target_dtype = get_onnx_attrs(node, initializers)["to"]
        value = onnx.numpy_helper.to_array(initializers[node.input[0]])
        if target_dtype == TensorProto.BFLOAT16:
            return onnx.helper.make_tensor(
                node.output[0],
                TensorProto.BFLOAT16,
                value.shape,
                value.reshape(-1).tolist(),
            )
        if target_dtype not in ONNX_DTYPE_TO_NUMPY:
            raise ValueError(f"Unsupported Cast dtype: {target_dtype}")
        return value.astype(ONNX_DTYPE_TO_NUMPY[target_dtype])

    if op_type == "Equal":
        tensor1 = onnx.numpy_helper.to_array(initializers[node.input[0]])
        tensor2 = onnx.numpy_helper.to_array(initializers[node.input[1]])
        return np.asarray(np.equal(tensor1, tensor2))

    if op_type == "Where":
        condition = onnx.numpy_helper.to_array(initializers[node.input[0]])
        operand_x = onnx.numpy_helper.to_array(initializers[node.input[1]])
        operand_y = onnx.numpy_helper.to_array(initializers[node.input[2]])
        return np.where(condition, operand_x, operand_y)

    if op_type == "Expand":
        ipt = onnx.numpy_helper.to_array(initializers[node.input[0]])
        shape = shapes[node.output[0]]
        shape = _ensure_shape_is_list(shape)
        return np.broadcast_to(ipt, shape)

    return None


def _execute_constant_operation(
    node: NodeProto,
    initializers: dict[str, TensorProto],
    shapes: dict[str, int | list[int]],
    nodes_dict: dict[str, NodeProto],
) -> _ConstantValue | None:
    """Execute a constant operation and return the result.

    :param node: Node to execute.

    :param initializers: Dictionary of initializers.

    :param shapes: Dictionary of tensor shapes.

    :param nodes_dict: Dictionary mapping output names to nodes.

    :return: Computed value or None if cannot execute
    """
    result = _execute_shape_manipulation_ops(node, initializers, shapes, nodes_dict)
    if result is not None:
        return result

    result = _execute_generation_ops(node, initializers)
    if result is not None:
        return result

    result = _execute_aggregation_ops(node, initializers, shapes)
    if result is not None:
        return result

    result = _execute_elementwise_ops(node, initializers)
    if result is not None:
        return result

    result = _execute_type_and_logic_ops(node, initializers, shapes)
    if result is not None:
        return result

    raise NotImplementedError(f"Not supported node type: {node.op_type}.")


def _fuse_constant_nodes(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    shapes: dict[str, int | list[int]],
    graph_output_names: set[str] | None = None,
) -> tuple[list[NodeProto], dict[str, TensorProto]]:
    """Trace the shape node and make it as a direct constant.

    Currently, there are the following cases:

    (1) We extract the shape to construct a constant tensor. We can make such
        constant tensor as a frozen initializer.
    (2) We extract the shape to reshape a tensor. We can make such shape as a frozen
        initializer.

    :param nodes: Graph nodes in topological order.
    :param initializers: Initializer map, updated with folded values.
    :param shapes: ShapeONNX data/explicit-shape map.
    :param graph_output_names: Graph outputs that must remain live when a
        folded value is represented directly by an initializer.
    :return: Remaining nodes and their live initializer map.
    """
    nodes_dict = {node.output[0]: node for node in nodes}
    nodes_to_delete: list[str] = []

    for node in nodes:
        op_type = node.op_type
        value: _ConstantValue | None = None

        if op_type == "Shape":
            source_shape = shapes.get(node.input[0])
            if source_shape is None:
                continue
            value = np.array(_ensure_shape_is_list(source_shape), dtype=np.int64)
            if len(value) == 1 and value[0] == 0:
                continue
            # Shape-15 start/end select a slice; Python slicing matches the
            # ONNX rule (negative += rank, then clamp to [0, rank]).
            bounds = {attr.name: int(attr.i) for attr in node.attribute}
            value = value[bounds.get("start", 0) : bounds.get("end")]
            if np.any(value < 0):
                # shapeonnx reports symbolic dims as -1: not a constant.
                continue

            initializer = onnx.numpy_helper.from_array(value, node.output[0])
            initializers[node.output[0]] = initializer
            nodes_to_delete.append(node.output[0])
            continue

        if not _can_fold_node(node, initializers, nodes_to_delete):
            continue

        try:
            value = _execute_constant_operation(node, initializers, shapes, nodes_dict)
        except NotImplementedError, KeyError:
            continue

        if value is None:
            continue

        initializer = (
            value
            if isinstance(value, TensorProto)
            else onnx.numpy_helper.from_array(value, node.output[0])
        )
        initializers[node.output[0]] = initializer
        nodes_to_delete.append(node.output[0])

    new_nodes = [
        node for node in nodes if not (len(node.output) == 1 and node.output[0] in nodes_to_delete)
    ]

    live_initializer_names = {input_name for node in new_nodes for input_name in node.input} | (
        graph_output_names or set()
    )
    initializers = {
        name: initializer
        for name, initializer in initializers.items()
        if name in live_initializer_names
    }

    return new_nodes, initializers
