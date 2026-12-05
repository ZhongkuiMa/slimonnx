"""Fuse BatchNormalization with Gemm operators."""

__docformat__ = "restructuredtext"
__all__ = [
    "_fuse_bn_gemm",
    "_fuse_bn_reshape_gemm",
    "_fuse_gemm_reshape_bn",
]

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._utils import (
    _get_batchnorm_params,
    _get_gemm_params,
    _get_int_attr,
    _initializer_inputs_ready,
    _is_only_next_node,
    _privatize_node_initializer_inputs,
    compute_batchnorm_fusion_params,
)


def _gemm_bn_pair_is_supported(
    gemm_node: NodeProto,
    bn_node: NodeProto,
    initializers: dict[str, TensorProto],
    reshape_node: NodeProto | None = None,
) -> bool:
    """Return whether a Gemm/BN pair can be folded without touching the graph.

    Requires constant Gemm weight and bias, constant BN parameters, a
    constant Reshape target when a Reshape sits between them, and
    ``transA == 0`` (the BN channel axis must be the Gemm reduction axis).
    """
    return (
        _initializer_inputs_ready(gemm_node, (1, 2), initializers)
        and _initializer_inputs_ready(bn_node, (1, 2, 3, 4), initializers)
        and (reshape_node is None or _initializer_inputs_ready(reshape_node, (1,), initializers))
        and _get_int_attr(gemm_node, "transA", 0) == 0
    )


def _fuse_gemm_reshape_bn(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Fuse a Gemm, a Reshape, and a BatchNormalization node into a Gemm and a Reshape node."""
    new_nodes = []
    pre_pre_node = None
    pre_node = None
    for node in nodes:
        if (
            node.op_type == "BatchNormalization"
            and pre_pre_node is not None
            and pre_node is not None
            and pre_pre_node.op_type == "Gemm"
            and pre_node.op_type == "Reshape"
            and _is_only_next_node(pre_pre_node, pre_node, nodes, graph_output_names)
            and _is_only_next_node(pre_node, node, nodes, graph_output_names)
            and _gemm_bn_pair_is_supported(pre_pre_node, node, initializers, pre_node)
        ):
            new_nodes.pop()
            new_nodes.pop()

            bn_node, reshape_node, gemm_node = node, pre_node, pre_pre_node
            _privatize_node_initializer_inputs(
                gemm_node, nodes, initializers, graph_output_names or set()
            )
            _privatize_node_initializer_inputs(
                bn_node, nodes, initializers, graph_output_names or set()
            )
            alpha, beta, _trans_a, trans_b, weight, bias = _get_gemm_params(
                gemm_node, initializers, remove_initializers=True
            )
            epsilon, scale, bn_param_bias, mean, var = _get_batchnorm_params(
                bn_node, initializers, remove_initializers=True
            )
            reshape_shape = (
                onnx.numpy_helper.to_array(initializers[reshape_node.input[1]]).astype(int).tolist()
            )
            num_features = bias.shape[0]
            weight = weight.T if trans_b == 1 else weight

            # Idea (shapes):
            #   Gemm:    (M, K) @ (K, N) + (N,) -> (M, N)
            #   Reshape: (M, N) -> (M, c, h, w)
            #   BN:      bn_weight (c,) = scale / sqrt(var + epsilon)
            #            bn_bias   (c,) = b - mean * bn_weight
            # Reshape the BN affine into broadcasted form, push it back into
            # the Gemm weight and bias:
            #   weight (K, N) -> (K, c, h, w),  bias (N,) -> (c, h, w)
            #   weight <- (K, c, h, w) * (1, c, 1, 1)
            #   bias   <- (c, h, w)   * (c, 1, 1)
            weight = weight.reshape(-1, *reshape_shape[1:])
            bias = bias.reshape(*reshape_shape[1:])

            # Preserve dtype from weight tensor to avoid float32/float64 mismatch
            target_dtype = weight.dtype
            bn_weight, bn_bias = compute_batchnorm_fusion_params(
                epsilon, scale, bn_param_bias, mean, var, target_dtype
            )
            new_weight = (alpha * weight * bn_weight.reshape(1, -1, 1, 1)).astype(
                target_dtype, copy=False
            )
            new_bias = (
                beta * bias * bn_weight.reshape(-1, 1, 1) + bn_bias.reshape(-1, 1, 1)
            ).astype(target_dtype, copy=False)
            new_weight = new_weight.reshape((-1, num_features))
            new_bias = new_bias.reshape((num_features,))

            new_weight_name = gemm_node.input[1]
            new_bias_name = gemm_node.input[2]

            new_weight = onnx.numpy_helper.from_array(new_weight, new_weight_name)
            new_bias = onnx.numpy_helper.from_array(new_bias, new_bias_name)

            initializers[gemm_node.input[1]] = new_weight
            initializers[gemm_node.input[2]] = new_bias

            new_gemm_node = onnx.NodeProto()
            new_gemm_node.CopyFrom(gemm_node)
            new_gemm_node.ClearField("attribute")

            new_reshape_node = onnx.NodeProto()
            new_reshape_node.CopyFrom(reshape_node)
            new_reshape_node.ClearField("output")
            new_reshape_node.output.extend(bn_node.output)

            new_nodes.append(new_gemm_node)
            new_nodes.append(new_reshape_node)

        else:
            new_nodes.append(node)

        pre_pre_node = pre_node
        pre_node = node

    return new_nodes


def _fuse_bn_reshape_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Fuse a BatchNormalization, a Reshape, and a Gemm node into a Reshape and a Gemm node."""
    new_nodes = []
    pre_pre_node = None
    pre_node = None
    for node in nodes:
        if (
            node.op_type == "Gemm"
            and pre_pre_node is not None
            and pre_node is not None
            and pre_pre_node.op_type == "BatchNormalization"
            and pre_node.op_type == "Reshape"
            and _is_only_next_node(pre_pre_node, pre_node, nodes, graph_output_names)
            and _is_only_next_node(pre_node, node, nodes, graph_output_names)
            and _gemm_bn_pair_is_supported(node, pre_pre_node, initializers, pre_node)
        ):
            new_nodes.pop()
            new_nodes.pop()
            bn_node, reshape_node, gemm_node = pre_pre_node, pre_node, node
            _privatize_node_initializer_inputs(
                gemm_node, nodes, initializers, graph_output_names or set()
            )
            _privatize_node_initializer_inputs(
                bn_node, nodes, initializers, graph_output_names or set()
            )
            alpha, beta, _trans_a, trans_b, weight, bias = _get_gemm_params(
                gemm_node, initializers, remove_initializers=True
            )
            epsilon, scale, bn_param_bias, mean, var = _get_batchnorm_params(
                bn_node, initializers, remove_initializers=True
            )
            weight = weight.T if trans_b == 1 else weight

            # Idea (shapes):
            #   BN:      bn_weight (c,) = scale / sqrt(var + epsilon)
            #            bn_bias   (c,) = bias - mean * bn_weight
            #   Reshape: (M, c, h*w) -> (M, K)   ((M, c, h, w) case is analogous)
            #   Gemm:    (M, K) @ (K, N) + (N,) -> (M, N)
            # Push BN through Reshape into Gemm:
            #   weight (K, N) -> (c, h*w, N),   bias (K,) -> (N,)
            #   weight <- (c, 1, 1) * (c, h*w, N)
            #   bias   <- (N,) + ((c, 1, 1) * (c, h*w, N)).sum(axis=(0, 1))
            bn_shape = scale.shape
            gemm_shape = weight.shape
            bn_weight_shape = gemm_shape[0] // bn_shape[0]
            weight = weight.reshape(-1, bn_weight_shape, gemm_shape[1])

            # Preserve dtype from weight tensor to avoid float32/float64 mismatch
            target_dtype = weight.dtype
            bn_weight, bn_bias = compute_batchnorm_fusion_params(
                epsilon, scale, bn_param_bias, mean, var, target_dtype
            )
            new_weight = (alpha * bn_weight.reshape(-1, 1, 1) * weight).astype(
                target_dtype, copy=False
            )
            new_bias = (
                beta * bias + alpha * np.sum(bn_bias.reshape(-1, 1, 1) * weight, axis=(0, 1))
            ).astype(target_dtype, copy=False)
            new_weight = new_weight.reshape(*gemm_shape)

            new_weight_name = gemm_node.input[1]
            new_bias_name = gemm_node.input[2]

            new_weight = onnx.numpy_helper.from_array(new_weight, new_weight_name)
            new_bias = onnx.numpy_helper.from_array(new_bias, new_bias_name)

            initializers[new_weight_name] = new_weight
            initializers[new_bias_name] = new_bias

            new_reshape_node = onnx.NodeProto()
            new_reshape_node.CopyFrom(reshape_node)
            new_reshape_node.ClearField("input")
            new_reshape_node.input.extend([bn_node.input[0], reshape_node.input[1]])

            new_gemm_node = onnx.NodeProto()
            new_gemm_node.CopyFrom(gemm_node)
            new_gemm_node.ClearField("attribute")

            new_nodes.append(new_reshape_node)
            new_nodes.append(new_gemm_node)

        else:
            new_nodes.append(node)

        pre_pre_node = pre_node
        pre_node = node

    return new_nodes


def _fuse_bn_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Fuse a BatchNormalization and a Gemm node into a Gemm node."""
    new_nodes = []
    pre_node = None
    for node in nodes:
        new_node = node
        if (
            node.op_type == "Gemm"
            and pre_node is not None
            and pre_node.op_type == "BatchNormalization"
            and _is_only_next_node(pre_node, node, nodes, graph_output_names)
            and _gemm_bn_pair_is_supported(node, pre_node, initializers)
        ):
            new_nodes.pop()

            gemm_node, bn_node = node, pre_node
            _privatize_node_initializer_inputs(
                gemm_node, nodes, initializers, graph_output_names or set()
            )
            _privatize_node_initializer_inputs(
                bn_node, nodes, initializers, graph_output_names or set()
            )
            alpha, beta, _trans_a, trans_b, weight, bias = _get_gemm_params(
                gemm_node, initializers, remove_initializers=True
            )
            epsilon, scale, bn_param_bias, mean, var = _get_batchnorm_params(
                bn_node, initializers, remove_initializers=True
            )
            weight = weight.T if trans_b == 1 else weight

            # Idea (shapes):
            #   BN:   (K,) per-channel affine
            #   Gemm: (M, K) @ (K, N) + (N,) -> (M, N)
            # Push BN through Gemm:
            #   weight (K, N) <- (K, N) * bn_weight (K, 1)
            #   bias   (N,)   <- (N,) + (bn_bias (K, 1) * weight (K, N)).sum(0)
            # Preserve dtype from weight tensor to avoid float32/float64 mismatch
            target_dtype = weight.dtype
            bn_weight, bn_bias = compute_batchnorm_fusion_params(
                epsilon, scale, bn_param_bias, mean, var, target_dtype
            )
            new_weight = (alpha * bn_weight.reshape(-1, 1) * weight).astype(
                target_dtype, copy=False
            )
            new_bias = (
                beta * bias + alpha * np.sum(bn_bias.reshape(-1, 1) * weight, axis=0)
            ).astype(target_dtype, copy=False)

            new_weight_name = gemm_node.input[1]
            new_bias_name = gemm_node.input[2]

            new_weight = onnx.numpy_helper.from_array(new_weight, new_weight_name)
            new_bias = onnx.numpy_helper.from_array(new_bias, new_bias_name)

            initializers[gemm_node.input[1]] = new_weight
            initializers[gemm_node.input[2]] = new_bias

            new_node = onnx.NodeProto()
            new_node.CopyFrom(gemm_node)
            new_node.ClearField("input")
            new_node.ClearField("attribute")
            new_node.input.extend([bn_node.input[0], gemm_node.input[1], gemm_node.input[2]])

        new_nodes.append(new_node)
        pre_node = node

    return new_nodes
