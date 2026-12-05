"""Simplify Conv operators to Flatten+Gemm when possible."""

__docformat__ = "restructuredtext"
__all__ = ["_simplify_conv_to_flatten_gemm"]

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._constants import AUTO_PAD_NOTSET
from slimonnx.optimize_onnx._utils import (
    _get_conv_params,
    _get_int_attr,
    _initializer_inputs_ready,
    _make_unique_name,
    _optional_bias_ready,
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
    :param pre_output_shape: Static ``[N, C, H, W]`` shape of the Conv input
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
        name=conv_node.name + "_flatten" if conv_node.name else "",
        op_type="Flatten",
        input=[conv_node.input[0]],
        output=[middle_output_name],
    )

    # Create a new Gemm node.  Handle bias-less Conv layers by synthesising
    # a zero bias initializer.
    has_bias = len(conv_node.input) > 2 and conv_node.input[2] != ""
    bias_name = (
        conv_node.input[2]
        if has_bias
        else _make_unique_name(conv_node.input[1] + "_bias", used_names)
    )
    if not has_bias:
        bias_array = np.zeros(weight.shape[0], dtype=weight.dtype)
        initializers[bias_name] = onnx.numpy_helper.from_array(bias_array, bias_name)
    gemm_node = NodeProto(
        name=conv_node.name + "_flatten_gemm" if conv_node.name else "",
        op_type="Gemm",
        input=[middle_output_name, conv_node.input[1], bias_name],
        output=[conv_node.output[0]],
    )

    return flatten_node, gemm_node


def _conv_gemm_candidate(
    node: NodeProto,
    initializers: dict[str, TensorProto],
    data_shapes: dict[str, int | list[int]],
) -> np.ndarray | None:
    """Return the Conv weight when ``node`` covers its whole input, else ``None``.

    The Conv must read a static ``[N, C, H, W]`` input whose ``C, H, W``
    equal the 4-D weight's ``in_C, kH, kW``, with constant weight/bias and
    no padding, stride, dilation or grouping. Then every output is one dot
    product over the flattened input, i.e. ``Flatten + Gemm``.
    """
    if not _initializer_inputs_ready(node, (1,), initializers):
        return None
    if not _optional_bias_ready(node, initializers):
        return None
    if len(initializers[node.input[1]].dims) != 4:
        return None
    input_shape = data_shapes.get(node.input[0])
    if not isinstance(input_shape, list) or len(input_shape) != 4:
        return None
    if any(not isinstance(dim, int) or dim <= 0 for dim in input_shape):
        return None
    weight, _bias, attrs = _get_conv_params(node, initializers, remove_initializers=False)
    if not _can_simplify_conv(
        weight,
        input_shape,
        attrs["pads"],
        attrs["strides"],
        attrs["dilations"],
        attrs["group"],
        attrs.get("auto_pad", AUTO_PAD_NOTSET),
    ):
        return None
    return weight


def _simplify_conv_to_flatten_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    data_shapes: dict[str, int | list[int]],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Replace whole-input Conv nodes by ``Flatten + Gemm``.

    The Gemm yields ``[N, O]`` where the Conv yielded ``[N, O, 1, 1]``. When
    every consumer is a ``Flatten(axis=1)`` (and the value is not a graph
    output) that difference is invisible; otherwise a ``Reshape`` to
    ``[0, O, 1, 1]`` restores the Conv output shape.

    :param nodes: List of ONNX nodes.
    :param initializers: Dictionary of ONNX initializers.
    :param data_shapes: Dictionary of tensor shapes.
    :param graph_output_names: Observable graph output value names.
    :return: Rewritten node list.
    """
    protected_names = graph_output_names or set()
    consumers: dict[str, list[NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    new_nodes: list[NodeProto] = []
    for node in nodes:
        weight = (
            _conv_gemm_candidate(node, initializers, data_shapes)
            if node.op_type == "Conv"
            else None
        )
        if weight is None:
            new_nodes.append(node)
            continue

        conv_node = NodeProto()
        conv_node.CopyFrom(node)
        _privatize_node_initializer_inputs(conv_node, nodes, initializers, protected_names, {1, 2})
        used_names = (
            {name for graph_node in nodes for name in (*graph_node.input, *graph_node.output)}
            | set(initializers)
            | protected_names
        )

        conv_output = conv_node.output[0]
        conv_consumers = consumers.get(conv_output, [])
        flatten_only = (
            bool(conv_consumers)
            and conv_output not in protected_names
            and all(
                consumer.op_type == "Flatten" and _get_int_attr(consumer, "axis", 1) == 1
                for consumer in conv_consumers
            )
        )
        if not flatten_only:
            conv_node.output[0] = _make_unique_name(conv_output + "_gemm", used_names)

        flatten_node, gemm_node = _create_flatten_gemm_nodes(
            conv_node, weight, initializers, used_names
        )
        new_nodes.extend((flatten_node, gemm_node))
        if not flatten_only:
            shape_name = _make_unique_name(conv_output + "_shape", used_names)
            initializers[shape_name] = onnx.numpy_helper.from_array(
                np.array([0, weight.shape[0], 1, 1], dtype=np.int64), shape_name
            )
            new_nodes.append(
                NodeProto(
                    name=node.name + "_flatten_gemm_reshape" if node.name else "",
                    op_type="Reshape",
                    input=[conv_node.output[0], shape_name],
                    output=[conv_output],
                )
            )

    return new_nodes
