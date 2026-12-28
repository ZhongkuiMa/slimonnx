"""Main optimization orchestration for ONNX models."""

__docformat__ = "restructuredtext"
__all__ = ["optimize_onnx"]

from typing import Any

import onnx
from onnx import ModelProto, NodeProto, TensorProto, ValueInfoProto
from shapeonnx import (
    convert_constant_to_initializer,
    get_initializers,
    get_input_nodes,
    get_output_nodes,
    infer_onnx_shape,
)

from slimonnx._configs import OptimizationConfig
from slimonnx._utils import clear_onnx_docstring
from slimonnx.optimize_onnx._arith import _canonicalize_self_mul
from slimonnx.optimize_onnx._bn_conv import (
    _fuse_conv_bn_or_bn_conv,
    _fuse_conv_transpose_bn_or_bn_conv_transpose,
)
from slimonnx.optimize_onnx._bn_gemm import (
    _fuse_bn_gemm,
    _fuse_bn_reshape_gemm,
    _fuse_gemm_reshape_bn,
)
from slimonnx.optimize_onnx._bn_transpose import _fuse_transpose_batchnorm_transpose
from slimonnx.optimize_onnx._conv import _simplify_conv_to_flatten_gemm
from slimonnx.optimize_onnx._cst_op import _fold_static_arithmetic, _fuse_constant_nodes
from slimonnx.optimize_onnx._depthwise_conv import (
    _fuse_depthwise_conv_bn_or_bn_depthwise_conv,
)
from slimonnx.optimize_onnx._dropout import remove_dropout as _remove_dropout
from slimonnx.optimize_onnx._gemm import _simplify_gemm, check_gemm_scales
from slimonnx.optimize_onnx._gemm_gemm import _fuse_gemm_gemm
from slimonnx.optimize_onnx._mm_add import _fuse_matmul_add
from slimonnx.optimize_onnx._name import _simplify_names
from slimonnx.optimize_onnx._ordering import _reorder_by_strict_topological_order
from slimonnx.optimize_onnx._padding import expand_spatial_padding
from slimonnx.optimize_onnx._quantize import _canonicalize_quantization
from slimonnx.optimize_onnx._redundant import _remove_redundant_operations
from slimonnx.optimize_onnx._relu_relationship import _collapse_complementary_relu
from slimonnx.optimize_onnx._reshape import _resolve_reshape_negative_one
from slimonnx.optimize_onnx._softmax import _canonicalize_legacy_softmax
from slimonnx.optimize_onnx._transpose_matmul import _fuse_transpose_matmul_transpose
from slimonnx.optimize_onnx._utils import _prune_unreferenced_initializers


def _infer_shapes(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    input_nodes: list[ValueInfoProto],
    output_nodes: list[ValueInfoProto],
) -> Any:
    """Run shapeonnx shape inference on the current graph state.

    Return type is ``Any`` because ``shapeonnx.infer_onnx_shape`` is
    untyped; downstream pass helpers accept whatever shape map shapeonnx
    produces.
    """
    # The public I/O has already been normalized into this private inference
    # view. Applying the batch policy again would corrupt rank-2 overridable
    # parameters such as a dynamic Gemm weight.
    return infer_onnx_shape(
        input_nodes,
        output_nodes,
        nodes,
        initializers,
        has_batch_dim=False,
    )


def _infer_element_types(model: ModelProto) -> dict[str, int]:
    """Infer tensor element types used to prove no-op Cast removal."""
    inferred = onnx.shape_inference.infer_shapes(model)
    data_types = {
        value.name: int(value.type.tensor_type.elem_type)
        for value in (
            *inferred.graph.input,
            *inferred.graph.value_info,
            *inferred.graph.output,
        )
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type != 0
    }
    data_types.update(
        {initializer.name: int(initializer.data_type) for initializer in inferred.graph.initializer}
    )
    return data_types


def _run_shape_based_passes(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    input_nodes: list[ValueInfoProto],
    output_nodes: list[ValueInfoProto],
    config: OptimizationConfig,
    data_types: dict[str, int],
) -> tuple[list[NodeProto], dict[str, TensorProto]]:
    """Run optimizations that consume shape inference output.

    Shape inference is cached between passes via a ``None`` sentinel: after
    any mutation to ``nodes`` or ``initializers`` the sentinel forces a
    recompute before the next shape-dependent pass.  This avoids redundant
    ``O(nodes)`` shape inference when a sub-pass is skipped by config or
    produces no changes.
    """
    data_shapes: Any = None
    graph_output_names = {output.name for output in output_nodes}

    if config.constant_folding:
        nodes = _fold_static_arithmetic(nodes, initializers)
        data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes, initializers = _fuse_constant_nodes(
            nodes,
            initializers,
            data_shapes,
            graph_output_names,
        )
        data_shapes = None  # invalidated by mutation above

    if data_shapes is None:
        data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
    nodes = _canonicalize_legacy_softmax(nodes, initializers, data_shapes, output_nodes)
    nodes = _resolve_reshape_negative_one(
        nodes,
        initializers,
        data_shapes,
        graph_output_names,
    )
    data_shapes = None  # _resolve_reshape may have changed shapes

    if config.fuse_transpose_matmul_transpose:
        if data_shapes is None:
            data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes, initializers = _fuse_transpose_matmul_transpose(
            nodes,
            initializers,
            data_shapes,
            graph_output_names,
        )
        data_shapes = None

    if config.remove_redundant_operations:
        if data_shapes is None:
            data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes = _reorder_by_strict_topological_order(nodes)
        nodes = _remove_redundant_operations(
            nodes,
            initializers,
            data_shapes,
            output_nodes,
            data_types,
        )
        data_shapes = None

    if config.simplify_conv_to_flatten_gemm:
        if data_shapes is None:
            data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes = _simplify_conv_to_flatten_gemm(nodes, initializers, data_shapes, graph_output_names)

    return nodes, initializers


def _run_gemm_bn_passes(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    input_nodes: list[ValueInfoProto],
    output_nodes: list[ValueInfoProto],
    config: OptimizationConfig,
    simplify_gemm: bool,
) -> list[NodeProto]:
    """Run Gemm + BatchNorm fusion passes."""
    data_shapes: Any = None
    graph_output_names = {output.name for output in output_nodes}

    if config.fuse_matmul_add:
        data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes = _fuse_matmul_add(nodes, initializers, input_nodes, data_shapes, graph_output_names)
        data_shapes = None

    if config.fuse_gemm_reshape_bn:
        nodes = _fuse_gemm_reshape_bn(nodes, initializers, graph_output_names)
        data_shapes = None
    if config.fuse_bn_reshape_gemm:
        nodes = _fuse_bn_reshape_gemm(nodes, initializers, graph_output_names)
        data_shapes = None
    if config.fuse_bn_gemm:
        nodes = _fuse_bn_gemm(nodes, initializers, graph_output_names)
        data_shapes = None

    if config.fuse_transpose_bn_transpose:
        if data_shapes is None:
            data_shapes = _infer_shapes(nodes, initializers, input_nodes, output_nodes)
        nodes = _fuse_transpose_batchnorm_transpose(
            nodes,
            initializers,
            input_nodes,
            data_shapes,
            graph_output_names,
        )
        data_shapes = None

    if config.require_exact_gemm:
        check_gemm_scales(nodes, initializers)
    if simplify_gemm:
        nodes = _simplify_gemm(
            nodes,
            initializers,
            {output.name for output in output_nodes},
        )

    if config.collapse_complementary_relu:
        nodes, initializers = _collapse_complementary_relu(
            nodes,
            initializers,
            {output.name for output in output_nodes},
        )

    if config.fuse_gemm_gemm:
        # Iterate to a fixpoint: each pass can expose new Gemm-Gemm chains
        # by folding earlier ones. Bounded by node count to guarantee
        # termination if a pass ever fails to reduce node count.
        max_iters = max(1, len(nodes))
        for _ in range(max_iters):
            before = len(nodes)
            nodes = _fuse_gemm_gemm(
                nodes, initializers, graph_output_names, require_exact=config.require_exact_gemm
            )
            if len(nodes) == before:
                break

    return nodes


def _run_conv_passes(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    output_nodes: list[ValueInfoProto],
    config: OptimizationConfig,
) -> list[NodeProto]:
    """Run Conv + BatchNorm fusion passes."""
    graph_output_names = {output.name for output in output_nodes}
    if config.fuse_conv_bn:
        nodes = _fuse_conv_bn_or_bn_conv(nodes, initializers, graph_output_names=graph_output_names)
    if config.fuse_bn_conv:
        nodes = _fuse_conv_bn_or_bn_conv(
            nodes,
            initializers,
            is_conv_bn=False,
            graph_output_names=graph_output_names,
        )

    if config.fuse_conv_transpose_bn:
        nodes = _fuse_conv_transpose_bn_or_bn_conv_transpose(
            nodes, initializers, graph_output_names=graph_output_names
        )
    if config.fuse_bn_conv_transpose:
        nodes = _fuse_conv_transpose_bn_or_bn_conv_transpose(
            nodes,
            initializers,
            is_conv_transpose_bn=False,
            graph_output_names=graph_output_names,
        )

    if config.fuse_depthwise_conv_bn:
        nodes = _fuse_depthwise_conv_bn_or_bn_depthwise_conv(
            nodes, initializers, graph_output_names=graph_output_names
        )
    if config.fuse_bn_depthwise_conv:
        nodes = _fuse_depthwise_conv_bn_or_bn_depthwise_conv(
            nodes,
            initializers,
            is_conv_bn=False,
            graph_output_names=graph_output_names,
        )

    return nodes


def optimize_onnx(
    model: ModelProto,
    constant_folding: bool = False,
    canonicalize_quantization: bool = False,
    fuse_matmul_add: bool = False,
    fuse_gemm_reshape_bn: bool = False,
    fuse_bn_reshape_gemm: bool = False,
    fuse_bn_gemm: bool = False,
    fuse_transpose_bn_transpose: bool = False,
    fuse_transpose_matmul_transpose: bool = False,
    fuse_gemm_gemm: bool = False,
    collapse_complementary_relu: bool = False,
    fuse_conv_bn: bool = False,
    fuse_bn_conv: bool = False,
    fuse_conv_transpose_bn: bool = False,
    fuse_bn_conv_transpose: bool = False,
    fuse_depthwise_conv_bn: bool = False,
    fuse_bn_depthwise_conv: bool = False,
    simplify_conv_to_flatten_gemm: bool = False,
    simplify_gemm: bool = False,
    remove_dropout: bool = True,
    remove_redundant_operations: bool = False,
    reorder_by_strict_topological_order: bool = False,
    simplify_node_name: bool = False,
    has_batch_dim: bool = True,
) -> ModelProto:
    """Optimize ONNX model with various fusion and simplification passes.

    Constants are always converted to initializers for shape inference.

    :param model: Input ONNX model.

    :param constant_folding: Fold constant operations (renamed from fuse_constant_nodes).

    :param canonicalize_quantization: Lower proven scalar Q-DQ pairs and fold static DQ.

    :param fuse_matmul_add: Fuse MatMul + Add to Gemm.

    :param fuse_gemm_reshape_bn: Fuse Gemm-Reshape-BatchNorm.

    :param fuse_bn_reshape_gemm: Fuse BatchNorm-Reshape-Gemm.

    :param fuse_bn_gemm: Fuse BatchNorm-Gemm.

    :param fuse_transpose_bn_transpose: Fuse Transpose-BN-Transpose.

    :param fuse_transpose_matmul_transpose: Fuse rank-2 Transpose-MatMul-Transpose.

    :param fuse_gemm_gemm: Fuse consecutive Gemm nodes.

    :param collapse_complementary_relu: Collapse exact complementary-ReLU affine blocks.

    :param fuse_conv_bn: Fuse Conv-BatchNorm.

    :param fuse_bn_conv: Fuse BatchNorm-Conv (skips cases with padding).

    :param fuse_conv_transpose_bn: Fuse ConvTranspose-BatchNorm.

    :param fuse_bn_conv_transpose: Fuse BatchNorm-ConvTranspose.

    :param fuse_depthwise_conv_bn: Fuse Depthwise Conv-BatchNorm.

    :param fuse_bn_depthwise_conv: Fuse BatchNorm-Depthwise Conv.

    :param simplify_conv_to_flatten_gemm: Convert Conv to Flatten-Gemm.

    :param simplify_gemm: Normalize Gemm attributes.

    :param remove_dropout: Remove Dropout nodes (default True for inference).

    :param remove_redundant_operations: Remove no-op nodes.

    :param reorder_by_strict_topological_order: Topological sort.

    :param simplify_node_name: Rename nodes sequentially.

    :param has_batch_dim: Whether model has batch dimension.

    :return: Optimized ONNX model
    """
    # Bridge legacy bool kwargs to the internal OptimizationConfig so the pass
    # drivers can take a single, immutable config object.
    config = OptimizationConfig(
        constant_folding=constant_folding,
        canonicalize_quantization=canonicalize_quantization,
        fuse_matmul_add=fuse_matmul_add,
        fuse_gemm_reshape_bn=fuse_gemm_reshape_bn,
        fuse_bn_reshape_gemm=fuse_bn_reshape_gemm,
        fuse_bn_gemm=fuse_bn_gemm,
        fuse_transpose_bn_transpose=fuse_transpose_bn_transpose,
        fuse_transpose_matmul_transpose=fuse_transpose_matmul_transpose,
        fuse_gemm_gemm=fuse_gemm_gemm,
        collapse_complementary_relu=collapse_complementary_relu,
        fuse_conv_bn=fuse_conv_bn,
        fuse_bn_conv=fuse_bn_conv,
        fuse_conv_transpose_bn=fuse_conv_transpose_bn,
        fuse_bn_conv_transpose=fuse_bn_conv_transpose,
        fuse_depthwise_conv_bn=fuse_depthwise_conv_bn,
        fuse_bn_depthwise_conv=fuse_bn_depthwise_conv,
        simplify_conv_to_flatten_gemm=simplify_conv_to_flatten_gemm,
        remove_redundant_operations=remove_redundant_operations,
        remove_dropout=remove_dropout,
        simplify_node_name=simplify_node_name,
        has_batch_dim=has_batch_dim,
    )
    return _optimize_with_config(
        model,
        config,
        simplify_gemm=simplify_gemm,
        reorder_by_strict_topological_order=reorder_by_strict_topological_order,
    )


def _optimize_with_config(
    model: ModelProto,
    config: OptimizationConfig,
    *,
    simplify_gemm: bool,
    reorder_by_strict_topological_order: bool,
) -> ModelProto:
    """Drive the optimization pipeline from an OptimizationConfig.

    Internal entry point used by both ``optimize_onnx`` (legacy kwarg facade)
    and the SlimONNX toolkit. ``simplify_gemm`` and
    ``reorder_by_strict_topological_order`` are kept as separate kwargs because
    they are pipeline invariants at the SlimONNX level but opt-in here so unit
    tests can isolate them.
    """
    caller_model = model
    model = ModelProto()
    model.CopyFrom(caller_model)
    if config.simplify_node_name and model.training_info:
        raise ValueError("simplify_node_name does not support models with training_info")
    has_batch_dim = config.has_batch_dim

    graph_name = model.graph.name + "_slimmed"
    model = clear_onnx_docstring(model)
    data_types = _infer_element_types(model)
    default_opset = next(
        (entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 1
    )

    initializers = get_initializers(model)
    graph_input_names = {value.name for value in model.graph.input}
    overridable_initializers = {
        name: initializers.pop(name) for name in tuple(initializers) if name in graph_input_names
    }
    public_input_nodes = []
    for value in model.graph.input:
        public_value = ValueInfoProto()
        public_value.CopyFrom(value)
        public_input_nodes.append(public_value)

    static_and_default_initializers = initializers | overridable_initializers
    runtime_input_nodes = {
        value.name: value
        for value in get_input_nodes(model, static_and_default_initializers, has_batch_dim)
    }
    inference_input_nodes = []
    for value in model.graph.input:
        if value.name in overridable_initializers:
            inference_value = ValueInfoProto()
            inference_value.CopyFrom(value)
        else:
            inference_value = runtime_input_nodes[value.name]
        inference_input_nodes.append(inference_value)
    public_output_nodes = []
    for value in model.graph.output:
        public_value = ValueInfoProto()
        public_value.CopyFrom(value)
        public_output_nodes.append(public_value)
    inference_output_nodes = get_output_nodes(model, has_batch_dim)

    nodes = list(model.graph.node)
    nodes = convert_constant_to_initializer(nodes, initializers)
    protected_initializer_names = {value.name for value in model.graph.output}
    nodes = _canonicalize_self_mul(nodes, initializers, data_types, default_opset)
    nodes = expand_spatial_padding(
        nodes,
        initializers,
        reserved_names=graph_input_names
        | protected_initializer_names
        | {value.name for value in model.graph.value_info},
        opset=default_opset,
    )
    if config.canonicalize_quantization:
        nodes, initializers = _canonicalize_quantization(
            nodes,
            initializers,
            {output.name for output in model.graph.output},
        )

    # Push the post-folding graph back onto ``model`` before shape inference:
    # shapeonnx reads from input ValueInfoProto, but the Constant->initializer
    # move is required for inference on graphs with Constant-bound shapes.
    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(list(initializers.values()))

    if config.remove_dropout:
        model = _remove_dropout(model)
        nodes = list(model.graph.node)
        inference_output_nodes = get_output_nodes(model, has_batch_dim)

    nodes, initializers = _run_shape_based_passes(
        nodes,
        initializers,
        inference_input_nodes,
        inference_output_nodes,
        config,
        data_types,
    )
    nodes = _run_gemm_bn_passes(
        nodes,
        initializers,
        inference_input_nodes,
        inference_output_nodes,
        config,
        simplify_gemm,
    )
    nodes = _run_conv_passes(nodes, initializers, inference_output_nodes, config)

    if reorder_by_strict_topological_order:
        nodes = _reorder_by_strict_topological_order(nodes)

    conflicting_names = overridable_initializers.keys() & initializers.keys()
    if conflicting_names:
        names = ", ".join(sorted(conflicting_names))
        raise ValueError(f"Optimization created initializers that shadow graph inputs: {names}")
    initializers.update(overridable_initializers)
    if config.simplify_node_name:
        nodes, initializers = _simplify_names(
            public_input_nodes,
            public_output_nodes,
            nodes,
            initializers,
            list(model.graph.value_info),
            list(model.graph.quantization_annotation),
        )

    public_initializer_names = {
        value.name for value in public_input_nodes if value.name in initializers
    }
    live_tensor_names = {
        *(value.name for value in public_input_nodes),
        *(value.name for value in public_output_nodes),
        *(name for node in nodes for name in (*node.input, *node.output) if name),
    }
    live_annotations = [
        annotation
        for annotation in model.graph.quantization_annotation
        if annotation.tensor_name in live_tensor_names
    ]
    annotation_references = {
        parameter.value
        for annotation in live_annotations
        for parameter in annotation.quant_parameter_tensor_names
    }
    _prune_unreferenced_initializers(
        nodes,
        initializers,
        protected_initializer_names
        | public_initializer_names
        | {output.name for output in public_output_nodes}
        | annotation_references,
    )

    new_model = ModelProto()
    new_model.CopyFrom(model)
    new_model.graph.name = graph_name
    new_model.graph.ClearField("node")
    new_model.graph.node.extend(nodes)
    new_model.graph.ClearField("input")
    new_model.graph.input.extend(public_input_nodes)
    new_model.graph.ClearField("output")
    new_model.graph.output.extend(public_output_nodes)
    new_model.graph.ClearField("initializer")
    new_model.graph.initializer.extend(initializers.values())
    new_model.graph.ClearField("quantization_annotation")
    new_model.graph.quantization_annotation.extend(live_annotations)

    live_values = {
        *(value.name for value in public_input_nodes),
        *(value.name for value in public_output_nodes),
        *initializers,
        *(output for node in nodes for output in node.output if output),
    }
    live_value_info = [value for value in new_model.graph.value_info if value.name in live_values]
    new_model.graph.ClearField("value_info")
    new_model.graph.value_info.extend(live_value_info)
    return new_model
