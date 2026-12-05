"""Fuse consecutive Gemm operators into a single Gemm."""

__docformat__ = "restructuredtext"
__all__ = ["_fuse_gemm_gemm"]

import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._onnx_attrs import get_onnx_attrs
from slimonnx.optimize_onnx._utils import (
    _get_gemm_params,
    _initializer_inputs_ready,
    _privatize_node_initializer_inputs,
)


def _count_node_connections(gemm_node: NodeProto, nodes: list[NodeProto]) -> tuple[int, int]:
    """Count predecessor and successor connections for a Gemm node.

    :param gemm_node: Gemm node to check.

    :param nodes: All nodes in the graph.

    :return: Tuple of (n_predecessors, n_successors)
    """
    n_pre = 0
    n_post = 0
    for node in nodes:
        for output_i in node.output:
            if output_i in gemm_node.input:
                n_pre += 1
        if gemm_node.output[0] in node.input:
            n_post += 1
    return n_pre, n_post


def _gemm_is_foldable(gemm_node: NodeProto, initializers: dict[str, TensorProto]) -> bool:
    """Return whether a Gemm is a plain constant affine map ``x @ W + b``.

    Requires constant weight and bias initializers and
    ``alpha == beta == 1``, ``transA == transB == 0``. Checked before any
    rewrite so an unsupported Gemm stays unfused instead of failing midway.
    """
    if not _initializer_inputs_ready(gemm_node, (1, 2), initializers):
        return False
    attrs = get_onnx_attrs(gemm_node, initializers)
    return bool(
        attrs["alpha"] == 1 and attrs["beta"] == 1 and attrs["transA"] == 0 and attrs["transB"] == 0
    )


def _filter_fusable_gemm_nodes(
    nodes: list[NodeProto], initializers: dict[str, TensorProto]
) -> list[NodeProto]:
    """Filter Gemm nodes that can be fused.

    A fusable Gemm has no multiple pre/post connections and is foldable.

    :param nodes: All nodes in the graph.

    :param initializers: Dictionary of initializers.

    :return: List of fusable Gemm nodes
    """
    gemm_nodes = [node for node in nodes if node.op_type == "Gemm"]
    fusable_nodes = []
    for gemm_node in gemm_nodes:
        n_pre, n_post = _count_node_connections(gemm_node, nodes)
        if not (n_pre > 1 or n_post > 1) and _gemm_is_foldable(gemm_node, initializers):
            fusable_nodes.append(gemm_node)
    return fusable_nodes[::-1]


def _group_adjacent_gemm_nodes(
    gemm_nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[list[NodeProto]]:
    """Group chains of fusable Gemm nodes linked producer -> consumer.

    A group is a maximal chain ``g0 -> g1 -> ...`` where each ``g{k+1}``
    reads ``g{k}``'s output as its data input. Nodes merely adjacent in
    ``gemm_nodes`` but not data-connected are never grouped.

    :param gemm_nodes: Fusable Gemm nodes (in reverse topological order).

    :param initializers: Dictionary of initializers (unused, kept for the
        call signature).

    :param graph_output_names: Graph output names; a group whose
        intermediate output is public is dropped.

    :return: List of Gemm node groups in topological order.
    """
    del initializers
    producers = {node.output[0] for node in gemm_nodes}
    consumer_of = {node.input[0]: node for node in gemm_nodes if node.input[0] in producers}

    fused_groups = []
    for head in reversed(gemm_nodes):
        if head.input[0] in producers:
            continue
        group = [head]
        while group[-1].output[0] in consumer_of:
            group.append(consumer_of[group[-1].output[0]])
        if len(group) > 1:
            fused_groups.append(group)

    public_outputs = graph_output_names or set()
    return [
        group
        for group in fused_groups
        if not any(node.output[0] in public_outputs for node in group[:-1])
    ]


def _fuse_gemm_group(group: list[NodeProto], initializers: dict[str, TensorProto]) -> NodeProto:
    """Fuse a group of Gemm nodes into a single Gemm node.

    :param group: List of Gemm nodes to fuse.

    :param initializers: Dictionary of initializers.

    :return: Fused Gemm node
    """
    all_weights = []
    all_biases = []

    for gemm_node in group:
        if gemm_node.input[2] not in initializers:
            raise ValueError(
                f"Gemm node {gemm_node.name} bias input {gemm_node.input[2]} "
                "not found in initializers."
            )
        alpha, beta, trans_a, trans_b, weight, bias = _get_gemm_params(
            gemm_node, initializers, remove_initializers=True
        )
        if alpha != 1 or beta != 1:
            raise ValueError(
                f"Gemm node {gemm_node.name} has unsupported alpha={alpha} or beta={beta}. "
                "Only alpha=beta=1 is supported for fusion."
            )
        if trans_a != 0 or trans_b != 0:
            raise ValueError(
                f"Gemm node {gemm_node.name} has unsupported transA={trans_a} "
                f"or transB={trans_b}. Only transA=transB=0 is supported for fusion."
            )
        all_weights.append(weight)
        all_biases.append(bias)

    # Merge all weights and biases
    new_weight = all_weights[0]
    new_bias = all_biases[0]
    for i in range(1, len(all_weights)):
        new_weight = new_weight @ all_weights[i]
        new_bias = new_bias @ all_weights[i] + all_biases[i]

    # Create new initializers
    new_weight_name = group[0].input[1]
    new_bias_name = group[0].input[2]
    new_weight_tensor = onnx.numpy_helper.from_array(new_weight, new_weight_name)
    new_bias_tensor = onnx.numpy_helper.from_array(new_bias, new_bias_name)
    initializers[new_weight_name] = new_weight_tensor
    initializers[new_bias_name] = new_bias_tensor

    # Create fused node
    new_gemm_node = onnx.NodeProto()
    new_gemm_node.CopyFrom(group[0])
    new_gemm_node.ClearField("input")
    new_gemm_node.ClearField("output")
    new_gemm_node.input.extend([group[0].input[0], new_weight_name, new_bias_name])
    new_gemm_node.output.extend(group[-1].output)
    new_gemm_node.name = group[-1].name

    return new_gemm_node


def _fuse_gemm_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Fuse adjacent Gemm nodes into single Gemm operations."""
    # Filter and group Gemm nodes
    fusable_gemm_nodes = _filter_fusable_gemm_nodes(nodes, initializers)
    fused_groups = _group_adjacent_gemm_nodes(fusable_gemm_nodes, initializers, graph_output_names)

    # Build lookup structures
    fused_output_names = [node.output[0] for group in fused_groups for node in group]
    group_start_map = {group[0].output[0]: i for i, group in enumerate(fused_groups)}

    # Replace nodes
    new_nodes = []
    for node in nodes:
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue

        if node.output[0] not in fused_output_names:
            new_nodes.append(node)
            continue

        if node.output[0] not in group_start_map:
            continue

        group = fused_groups[group_start_map[node.output[0]]]
        for gemm_node in group:
            _privatize_node_initializer_inputs(
                gemm_node,
                nodes,
                initializers,
                graph_output_names or set(),
                {1, 2},
            )
        fused_node = _fuse_gemm_group(group, initializers)
        new_nodes.append(fused_node)

    return new_nodes
