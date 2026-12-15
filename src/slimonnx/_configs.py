"""Configuration dataclasses for SlimONNX."""

__docformat__ = "restructuredtext"
__all__ = ["AnalysisConfig", "OptimizationConfig", "ValidationConfig"]

from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationConfig:
    """Immutable optimization configuration.

    Defines which optimizations to apply during ONNX model slimming.
    All flags default to False except simplify_node_name and has_batch_dim.

    Note: The following optimizations are always applied (hardcoded):
    - constant_to_initializer (converts Constant nodes to initializers)
    - canonicalize_legacy_softmax (removes exact converter-owned scaffolds)
    - simplify_gemm (normalizes Gemm attributes)
    - reorder_by_strict_topological_order (topological sorting)

    :param fuse_matmul_add: Fuse MatMul followed by Add into Gemm when legal.
    :param fuse_conv_bn: Fold a following BatchNormalization into Conv.
    :param fuse_bn_conv: Fold a preceding BatchNormalization into Conv.
    :param fuse_conv_transpose_bn: Fold a following BatchNormalization into ConvTranspose.
    :param fuse_bn_conv_transpose: Fold a preceding BatchNormalization into ConvTranspose.
    :param fuse_depthwise_conv_bn: Fold a following BatchNormalization into depthwise Conv.
    :param fuse_bn_depthwise_conv: Fold a preceding BatchNormalization into depthwise Conv.
    :param fuse_gemm_reshape_bn: Fuse a Gemm-Reshape-BatchNormalization sequence.
    :param fuse_bn_reshape_gemm: Fuse a BatchNormalization-Reshape-Gemm sequence.
    :param fuse_bn_gemm: Fold a preceding BatchNormalization into Gemm.
    :param fuse_transpose_bn_transpose: Collapse a Transpose-BatchNormalization-Transpose chain.
    :param fuse_transpose_matmul_transpose: Collapse a Transpose-MatMul-Transpose chain.
    :param require_exact_gemm: Require exact initializer scaling and Gemm chain fusion.
    :param fuse_gemm_gemm: Compose adjacent compatible Gemm operators.
    :param collapse_complementary_relu: Collapse a recognized complementary-ReLU construction.
    :param simplify_conv_to_flatten_gemm: Rewrite eligible convolution patterns as Flatten-Gemm.
    :param remove_redundant_operations: Remove operations proven redundant by the selected passes.
    :param remove_dropout: Remove inference-time Dropout operators.
    :param constant_folding: Evaluate supported constant-only subgraphs.
    :param canonicalize_quantization: Normalize supported quantized operator patterns.
    :param simplify_node_name: Replace verbose node names with deterministic short names.
    :param has_batch_dim: Treat the leading model dimension as a batch dimension.
    """

    # Fusion optimizations
    fuse_matmul_add: bool = False
    fuse_conv_bn: bool = False
    fuse_bn_conv: bool = False
    fuse_conv_transpose_bn: bool = False
    fuse_bn_conv_transpose: bool = False
    fuse_depthwise_conv_bn: bool = False
    fuse_bn_depthwise_conv: bool = False
    fuse_gemm_reshape_bn: bool = False
    fuse_bn_reshape_gemm: bool = False
    fuse_bn_gemm: bool = False
    fuse_transpose_bn_transpose: bool = False
    fuse_transpose_matmul_transpose: bool = False
    fuse_gemm_gemm: bool = False
    collapse_complementary_relu: bool = False

    # Simplification optimizations
    simplify_conv_to_flatten_gemm: bool = False
    remove_redundant_operations: bool = False

    # Inference optimizations
    remove_dropout: bool = True

    # Preprocessing
    constant_folding: bool = False
    canonicalize_quantization: bool = False

    # Postprocessing
    simplify_node_name: bool = False

    # Model properties
    has_batch_dim: bool = True
    require_exact_gemm: bool = False


@dataclass(frozen=True)
class ValidationConfig:
    """Immutable validation configuration.

    Controls numerical output validation between original and optimized models.

    :param validate_outputs: Compare finite outputs after structural validation.
    :param input_bounds: Optional lower and upper bounds used to sample validation inputs.
    :param test_data_path: Optional path containing fixed validation inputs.
    :param num_samples: Number of generated validation inputs when no fixed data are supplied.
    :param seed: Seed for deterministic generated inputs. ``None`` requests entropy.
    :param rtol: Relative tolerance passed to numerical comparison.
    :param atol: Absolute tolerance passed to numerical comparison.
    """

    validate_outputs: bool = False
    input_bounds: tuple[list[float], list[float]] | None = None
    test_data_path: str | None = None
    num_samples: int = 5
    seed: int | None = 0
    rtol: float = 1e-5
    atol: float = 1e-6


@dataclass(frozen=True)
class AnalysisConfig:
    """Immutable analysis configuration.

    Controls model analysis and export options.

    :param export_json: Write the analysis summary as JSON.
    :param json_path: Destination for JSON output, or ``None`` for the default path.
    :param export_topology: Write a human-readable topology report.
    :param topology_path: Destination for topology output, or ``None`` for the default path.
    """

    export_json: bool = False
    json_path: str | None = None
    export_topology: bool = False
    topology_path: str | None = None
