"""Simplify Conv operators to Flatten+Gemm when possible."""

__docformat__ = "restructuredtext"
__all__ = ["_simplify_conv_to_flatten_gemm"]

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._constants import AUTO_PAD_NOTSET
from slimonnx.optimize_onnx._utils import (
    _get_conv_params,
    _is_only_next_node,
    _make_unique_name,
    _privatize_node_initializer_inputs,
)


def _can_simplify_conv(
    weight: np.ndarray,
    pre_output_shape: list[int],
    pads: list[int],
    strides: list[int],
    dilations: list[int],
    group: int,
    auto_pad: str,
) -> bool:
    """Check if a Conv node can be simplified to Flatten+Gemm.

    :param weight: Conv weight tensor
    :param pre_output_shape: Shape of previous conv output
    :param pads: Padding values
    :param strides: Stride values
    :param dilations: Dilation values
    :param group: Group value
    :param auto_pad: Auto padding mode
    :return: True if conv can be simplified
    """
    input_channel = weight.shape[1]
    kernel_height = weight.shape[2]
    kernel_width = weight.shape[3]

    return (
        pre_output_shape[1] == input_channel
        and pre_output_shape[2] == kernel_height
        and pre_output_shape[3] == kernel_width
        and all(p == 0 for p in pads)
        and all(s == 1 for s in strides)
        and all(d == 1 for d in dilations)
        and group == 1
        and auto_pad == AUTO_PAD_NOTSET
    )


def _validate_conv_simplification(
    pre_pre_node: NodeProto | None,
    pre_node: NodeProto,
    node: NodeProto,
    nodes: list[NodeProto],
    graph_output_names: set[str] | None = None,
) -> None:
    """Validate that Conv simplification is safe.

    :param pre_pre_node: Node before pre_node
    :param pre_node: Previous node (Conv to be replaced)
    :param node: Current node
    :param nodes: All nodes
    :raises ValueError: If simplification is invalid
    """
    if pre_pre_node is None:
        raise ValueError(
            f"Conv node {pre_node.name} marked for simplification but has no predecessor."
        )
    if not _is_only_next_node(pre_pre_node, pre_node, nodes, graph_output_names):
        raise ValueError(
            f"Conv simplification invalid: {pre_pre_node.name} has multiple successors."
        )
    if not _is_only_next_node(pre_node, node, nodes, graph_output_names):
        raise ValueError(f"Conv simplification invalid: {pre_node.name} has multiple successors.")


def _create_flatten_gemm_nodes(
    conv_node: NodeProto,
    weight: np.ndarray,
    initializers: dict[str, TensorProto],
    used_names: set[str] | None = None,
) -> tuple[NodeProto, NodeProto]:
    """Create Flatten and Gemm nodes to replace Conv.

    :param conv_node: Original Conv node
    :param weight: Conv weight tensor
    :param initializers: Initializers dictionary
    :return: Tuple of (flatten_node, gemm_node)
    """
    used_names = set(initializers) if used_names is None else used_names

    # Flatten the private weight and store it under the Conv input name.
    weight_reshaped = weight.reshape(weight.shape[0], -1).T
    new_weight_initer = onnx.numpy_helper.from_array(weight_reshaped, conv_node.input[1])
    initializers[conv_node.input[1]] = new_weight_initer

    # Create a flatten node
    middle_output_name = _make_unique_name(conv_node.output[0] + "_flatten", used_names)
    flatten_node = NodeProto(
        name=conv_node.name + "_flatten",
        op_type="Flatten",
        input=[conv_node.input[0]],
        output=[middle_output_name],
    )

    # Create a new Gemm node.  Handle bias-less Conv layers by synthesising
    # a zero bias initializer.
    bias_name = (
        conv_node.input[2]
        if len(conv_node.input) > 2
        else _make_unique_name(conv_node.input[1] + "_bias", used_names)
    )
    if len(conv_node.input) < 3:
        bias_array = np.zeros(weight.shape[0], dtype=weight.dtype)
        initializers[bias_name] = onnx.numpy_helper.from_array(bias_array, bias_name)
    gemm_node = NodeProto(
        name=conv_node.name + "_flatten_gemm",
        op_type="Gemm",
        input=[middle_output_name, conv_node.input[1], bias_name],
        output=[conv_node.output[0]],
    )

    return flatten_node, gemm_node


def _simplify_conv_to_flatten_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    data_shapes: dict[str, int | list[int]],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Simplify Conv to Flatten+Gemm when kernel size matches spatial dims.

    :param nodes: List of ONNX nodes.
    :param initializers: Dictionary of ONNX initializers.
    :param data_shapes: Dictionary of tensor shapes.
    :return: Tuple of (nodes, initializers).
    """
    pre_conv_node = None
    conv_nodes_to_replaced_names = []
    conv_nodes_to_replaced_args = {}
    for node in nodes:
        if node.op_type == "Conv":
            conv_node = node
            if pre_conv_node is not None:
                (weight, _bias, attrs) = _get_conv_params(
                    node, initializers, remove_initializers=False
                )
                if weight.ndim != 4:
                    raise ValueError(
                        f"Conv node {node.name} has unsupported weight dimension {weight.ndim}D. "
                        "Only 4D weight is supported."
                    )

                pre_output_shape_raw = data_shapes[pre_conv_node.output[0]]
                # Convert int to list[int] if needed
                pre_output_shape = (
                    [pre_output_shape_raw]
                    if isinstance(pre_output_shape_raw, int)
                    else pre_output_shape_raw
                )

                if _can_simplify_conv(
                    weight,
                    pre_output_shape,
                    attrs["pads"],
                    attrs["strides"],
                    attrs["dilations"],
                    attrs["group"],
                    attrs.get("auto_pad", AUTO_PAD_NOTSET),
                ):
                    conv_nodes_to_replaced_names.append(conv_node.name)
                    conv_nodes_to_replaced_args[node.name] = weight

            pre_conv_node = conv_node

    # We need the second loop to avoid change the previous node to a non-Conv node.
    new_nodes = []
    pre_pre_node = None
    pre_node = None

    for node in nodes:
        if pre_node is not None and pre_node.name in conv_nodes_to_replaced_names:
            _validate_conv_simplification(pre_pre_node, pre_node, node, nodes, graph_output_names)

            weight = conv_nodes_to_replaced_args[pre_node.name]

            protected_names = graph_output_names or set()
            _privatize_node_initializer_inputs(
                pre_node,
                nodes,
                initializers,
                protected_names,
                {1, 2},
            )
            used_names = (
                {name for graph_node in nodes for name in (*graph_node.input, *graph_node.output)}
                | set(initializers)
                | protected_names
            )

            # Pop the Conv node that is the pre_node
            new_nodes.pop()

            flatten_node, gemm_node = _create_flatten_gemm_nodes(
                pre_node, weight, initializers, used_names
            )
            new_nodes.append(flatten_node)
            new_nodes.append(gemm_node)

        pre_pre_node = pre_node
        pre_node = node
        new_nodes.append(node)

    return new_nodes
