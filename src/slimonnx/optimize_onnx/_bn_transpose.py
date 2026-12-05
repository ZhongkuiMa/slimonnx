"""Fuse Transpose-BatchNormalization-Transpose sequences."""

__docformat__ = "restructuredtext"
__all__ = ["_fuse_transpose_batchnorm_transpose"]

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._constants import TRANSPOSE_CHW_TO_CWH
from slimonnx.optimize_onnx._onnx_attrs import get_onnx_attrs
from slimonnx.optimize_onnx._utils import (
    _get_batchnorm_params,
    _initializer_inputs_ready,
    _is_only_next_node,
    _make_unique_name,
    _privatize_node_initializer_inputs,
    compute_batchnorm_fusion_params,
)


def _used_value_names(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    protected_names: set[str],
) -> set[str]:
    """Return all occupied graph value names for collision-free rewrites."""
    return (
        {name for node in nodes for name in (*node.input, *node.output) if name}
        | set(initializers)
        | protected_names
    )


def _is_supported_transpose_perm(tp_node: NodeProto, initializers: dict[str, TensorProto]) -> bool:
    """Return whether a Transpose swaps the last two axes of a rank-3 tensor.

    Checked before any rewrite, so another permutation leaves the
    Transpose-BN-Transpose triple unfused instead of aborting the pass.

    :param tp_node: Transpose node.

    :param initializers: Dictionary of initializers.

    :return: ``True`` iff ``perm == TRANSPOSE_CHW_TO_CWH``.
    """
    perm = get_onnx_attrs(tp_node, initializers)["perm"]
    return perm is not None and tuple(perm) == TRANSPOSE_CHW_TO_CWH


def _can_fuse_to_gemm(input_name: str, input_nodes: list | None, data_shapes: dict | None) -> bool:
    """Check if input tensor has rank 2 (required for Gemm fusion).

    :param input_name: Input tensor name.

    :param input_nodes: List of graph input nodes.

    :param data_shapes: Dictionary of tensor shapes.

    :return: True if can fuse to Gemm (rank 2), False otherwise
    """
    if data_shapes is not None and input_name in data_shapes:
        input_shape = data_shapes[input_name]
        return len(input_shape) == 2

    if input_nodes is not None:
        for graph_input in input_nodes:
            if graph_input.name == input_name:
                input_rank = len(graph_input.type.tensor_type.shape.dim)
                return input_rank == 2

    return True


def _create_gemm_fusion(
    bn_node: NodeProto,
    tp_node1: NodeProto,
    tp_node2: NodeProto,
    weight: np.ndarray,
    bias: np.ndarray,
    initializers: dict[str, TensorProto],
    used_names: set[str] | None = None,
) -> NodeProto:
    """Create Gemm node for rank-2 fusion.

    :param bn_node: BatchNormalization node.

    :param tp_node1: First Transpose node.

    :param tp_node2: Second Transpose node.

    :param weight: Fused weight matrix.

    :param bias: Fused bias vector.

    :param initializers: Dictionary of initializers.

    :return: Gemm node
    """
    used_names = set(initializers) if used_names is None else used_names
    weight_name = _make_unique_name(bn_node.input[1] + "_gemm", used_names)
    bias_name = _make_unique_name(bn_node.input[2] + "_gemm", used_names)

    weight_tensor = onnx.numpy_helper.from_array(weight, weight_name)
    bias_tensor = onnx.numpy_helper.from_array(bias, bias_name)

    initializers[weight_name] = weight_tensor
    initializers[bias_name] = bias_tensor

    return onnx.NodeProto(
        op_type="Gemm",
        input=[tp_node1.input[0], weight_name, bias_name],
        output=tp_node2.output,
        name=bn_node.name + "_gemm",
    )


def _create_matmul_add_fusion(
    bn_node: NodeProto,
    tp_node1: NodeProto,
    tp_node2: NodeProto,
    weight: np.ndarray,
    bias: np.ndarray,
    initializers: dict[str, TensorProto],
    used_names: set[str] | None = None,
) -> tuple[NodeProto, NodeProto]:
    """Create MatMul+Add nodes for non-rank-2 fusion.

    :param bn_node: BatchNormalization node.

    :param tp_node1: First Transpose node.

    :param tp_node2: Second Transpose node.

    :param weight: Fused weight matrix.

    :param bias: Fused bias vector.

    :param initializers: Dictionary of initializers.

    :return: Tuple of (MatMul node, Add node)
    """
    used_names = set(initializers) if used_names is None else used_names
    weight_name = _make_unique_name(bn_node.input[1] + "_matmul", used_names)
    bias_name = _make_unique_name(bn_node.input[2] + "_add", used_names)
    matmul_output = _make_unique_name(bn_node.name + "_matmul_output", used_names)

    weight_tensor = onnx.numpy_helper.from_array(weight, weight_name)
    bias_tensor = onnx.numpy_helper.from_array(bias, bias_name)

    initializers[weight_name] = weight_tensor
    initializers[bias_name] = bias_tensor

    matmul_node = onnx.NodeProto(
        op_type="MatMul",
        input=[tp_node1.input[0], weight_name],
        output=[matmul_output],
        name=bn_node.name + "_matmul",
    )

    add_node = onnx.NodeProto(
        op_type="Add",
        input=[matmul_output, bias_name],
        output=tp_node2.output,
        name=bn_node.name + "_add",
    )

    return matmul_node, add_node


def _fuse_transpose_batchnorm_transpose(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    input_nodes: list | None = None,
    data_shapes: dict | None = None,
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Fuse Transpose-BatchNormalization-Transpose pattern to Gemm or MatMul+Add.

    For rank-2 inputs: converts to Gemm
    For non-rank-2 inputs: converts to MatMul+Add

    :param nodes: List of nodes in the graph.

    :param initializers: Dictionary of initializers.

    :param input_nodes: List of graph input nodes (optional).

    :param data_shapes: Dictionary of tensor shapes (optional).

    :return: Optimized list of nodes
    """
    new_nodes = []
    pre_pre_node = None
    pre_node = None
    for node in nodes:
        new_node = node
        if (
            node.op_type == "Transpose"
            and pre_pre_node is not None
            and pre_node is not None
            and pre_pre_node.op_type == "Transpose"
            and pre_node.op_type == "BatchNormalization"
            and _is_only_next_node(pre_pre_node, pre_node, nodes, graph_output_names)
            and _is_only_next_node(pre_node, node, nodes, graph_output_names)
            and _is_supported_transpose_perm(pre_pre_node, initializers)
            and _is_supported_transpose_perm(node, initializers)
            and _initializer_inputs_ready(pre_node, (1, 2, 3, 4), initializers)
        ):
            new_nodes.pop()
            new_nodes.pop()
            tp_node1, bn_node, tp_node2 = pre_pre_node, pre_node, node

            protected_names = graph_output_names or set()
            _privatize_node_initializer_inputs(
                bn_node,
                nodes,
                initializers,
                protected_names,
                {1, 2, 3, 4},
            )
            used_names = _used_value_names(nodes, initializers, protected_names)

            epsilon, scale, bn_param_bias, mean, var = _get_batchnorm_params(
                bn_node, initializers, remove_initializers=True
            )

            input_name = tp_node1.input[0]
            can_fuse = _can_fuse_to_gemm(input_name, input_nodes, data_shapes)

            # Preserve dtype from scale tensor to avoid float32/float64 mismatch
            target_dtype = scale.dtype
            bn_weight, bias = compute_batchnorm_fusion_params(
                epsilon, scale, bn_param_bias, mean, var, target_dtype
            )
            weight = np.diag(bn_weight).astype(target_dtype, copy=False)

            if can_fuse:
                new_node = _create_gemm_fusion(
                    bn_node, tp_node1, tp_node2, weight, bias, initializers, used_names
                )
            else:
                matmul_node, add_node = _create_matmul_add_fusion(
                    bn_node, tp_node1, tp_node2, weight, bias, initializers, used_names
                )
                new_nodes.append(matmul_node)
                new_node = add_node

        new_nodes.append(new_node)
        pre_pre_node = pre_node
        pre_node = node

    return new_nodes
