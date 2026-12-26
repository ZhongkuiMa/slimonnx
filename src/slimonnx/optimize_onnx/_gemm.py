"""Gemm node simplification and normalization."""

__docformat__ = "restructuredtext"
__all__ = ["_simplify_gemm"]

import math

import numpy as np
import onnx.numpy_helper
from onnx import NodeProto, TensorProto

from slimonnx._constants import DEFAULT_GEMM_ALPHA, DEFAULT_GEMM_BETA
from slimonnx.optimize_onnx._onnx_attrs import get_onnx_attrs
from slimonnx.optimize_onnx._utils import _make_unique_name


class InexactGemmError(ValueError):
    """An initializer would change the real affine map after scaling."""


def _scale_initializer(array: np.ndarray, scale: float) -> np.ndarray:
    """Multiply before rounding back to the initializer dtype."""
    # NumPy can narrow a Python scalar to float16 before multiplying.
    # An ONNX FLOAT attribute needs at least float32 even for a half tensor.
    if array.dtype == np.float16:
        scaled = np.multiply(array, scale, dtype=np.float64)
    else:
        scaled = array * scale
    return np.asarray(scaled, dtype=array.dtype)


def _has_exact_product(array: np.ndarray, scale: float) -> bool:
    """Compare the normalized tensor with the exact dyadic product."""
    if array.dtype not in (np.float16, np.float32, np.float64) or not math.isfinite(scale):
        return False
    stored = _scale_initializer(array, scale)
    if not np.isfinite(stored).all():
        return False
    if array.dtype != np.float64:
        # Two binary32 significands and their exponent range fit in binary64.
        return np.array_equal(array.astype(np.float64) * scale, stored)
    if scale == 0:
        return True
    if math.frexp(abs(scale))[0] == 0.5:
        # Powers of two only shift the exponent. Check subnormal loss by inversion.
        return np.array_equal(stored / scale, array)

    # A rounded product divided back by a non-power of two can round to the
    # original operand. Compare integer ratios instead, stopping at the first loss.
    numerator, denominator = scale.as_integer_ratio()
    for before, after in zip(array.flat, stored.flat, strict=True):
        a, b = float(before).as_integer_ratio()
        c, d = float(after).as_integer_ratio()
        if a * numerator * d != c * denominator * b:
            return False
    return True


def check_gemm_scales(nodes: list[NodeProto], initializers: dict[str, TensorProto]) -> None:
    """Check that folding Gemm scales into initializers preserves their values exactly.

    :param nodes: Original ONNX nodes before normalization. Non-Gemm nodes are ignored.
    :param initializers: Static operands indexed by ONNX tensor name.
    :raises InexactGemmError: If an active scale cannot be certified in the operand dtype.
    """
    for node in nodes:
        if node.op_type != "Gemm":
            continue
        attrs = get_onnx_attrs(node, initializers)
        # Normalization visits A first and resets alpha once it is absorbed.
        alpha_index = 0 if node.input and node.input[0] in initializers else 1
        for index, key in ((alpha_index, "alpha"), (2, "beta")):
            scale = attrs.get(key, 1.0)
            if scale == 1 or index >= len(node.input) or not node.input[index]:
                continue
            tensor = initializers.get(node.input[index])
            error = f"Cannot certify Gemm {node.name or node.output[0]!r} {key} scaling"
            if tensor is None:
                raise InexactGemmError(error)
            try:
                with np.errstate(over="raise", under="raise", invalid="raise"):
                    if not _has_exact_product(onnx.numpy_helper.to_array(tensor), scale):
                        raise InexactGemmError(error)
            except FloatingPointError as exc:
                raise InexactGemmError(error) from exc


def _normalize_gemm_matrix_input(
    input_name: str,
    scale: float,
    should_transpose: bool,
    initializers: dict[str, TensorProto],
    unique_suffix: str,
    used_names: set[str] | None = None,
) -> tuple[str, float, int]:
    """Normalize a single Gemm matrix input (weight or variable).

    Apply transpose and scaling to create a new initializer if needed.

    :param input_name: Name of the input tensor.

    :param scale: Scaling factor (alpha for weight, beta for bias).

    :param should_transpose: Whether to transpose the matrix.

    :param initializers: Dictionary of initializers (modified in-place).

    :param unique_suffix: Unique suffix for new initializer name.

    :return: Tuple of (new_input_name, new_scale, new_transpose_flag)
    """
    if input_name not in initializers:
        return input_name, scale, 1 if should_transpose else 0

    initializer = initializers[input_name]
    array = onnx.numpy_helper.to_array(initializer)

    if should_transpose:
        array = array.copy().T

    if scale != 1.0:
        array = _scale_initializer(array, scale)
        scale = 1.0

    used_names = set(initializers) if used_names is None else used_names
    new_name = _make_unique_name(f"{input_name}_{unique_suffix}", used_names)
    new_initializer = onnx.numpy_helper.from_array(array, new_name)
    initializers[new_name] = new_initializer

    return new_name, scale, 0


def _normalize_gemm_bias_input(
    input_name: str,
    beta: float,
    initializers: dict[str, TensorProto],
    unique_suffix: str,
    used_names: set[str] | None = None,
) -> tuple[str, float]:
    """Normalize Gemm bias input.

    :param input_name: Name of the bias tensor.

    :param beta: Beta scaling factor.

    :param initializers: Dictionary of initializers (modified in-place).

    :param unique_suffix: Unique suffix for new initializer name.

    :return: Tuple of (new_input_name, new_beta)
    """
    if input_name not in initializers:
        return input_name, beta

    initializer = initializers[input_name]
    array = onnx.numpy_helper.to_array(initializer)

    if beta != 1.0:
        array = _scale_initializer(array, beta)
        beta = 1.0

    used_names = set(initializers) if used_names is None else used_names
    new_name = _make_unique_name(f"{input_name}_{unique_suffix}", used_names)
    new_initializer = onnx.numpy_helper.from_array(array, new_name)
    initializers[new_name] = new_initializer

    return new_name, beta


def _simplify_gemm(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    graph_output_names: set[str] | None = None,
) -> list[NodeProto]:
    """Simplify Gemm nodes by normalizing attributes and creating copies of shared initializers.

    This function:
    1. Absorbs alpha/beta/transA/transB into initializer values
    2. Creates unique copies of initializers for each Gemm (avoids shared state)
    3. Preserves every attribute that cannot be absorbed
    4. Removes only normalized default attributes
    5. Cleans up unused initializers

    :param nodes: List of nodes.

    :param initializers: Dictionary of initializers (modified in-place).

    :param graph_output_names: Graph outputs backed directly by initializers
        and therefore live even when no node consumes them.

    :return: Simplified list of nodes
    """
    new_nodes = []
    gemm_count = 0
    used_names = (
        {name for node in nodes for name in (*node.input, *node.output) if name}
        | set(initializers)
        | (graph_output_names or set())
    )

    for node in nodes:
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue

        attrs = get_onnx_attrs(node, initializers)
        alpha = attrs.get("alpha", DEFAULT_GEMM_ALPHA)
        beta = attrs.get("beta", DEFAULT_GEMM_BETA)
        trans_a = attrs.get("transA", 0)
        trans_b = attrs.get("transB", 0)

        unique_suffix = str(gemm_count)

        # Normalize each input
        input_0, alpha, trans_a = _normalize_gemm_matrix_input(
            node.input[0], alpha, trans_a == 1, initializers, unique_suffix, used_names
        )

        input_1, alpha, trans_b = _normalize_gemm_matrix_input(
            node.input[1], alpha, trans_b == 1, initializers, unique_suffix, used_names
        )

        input_2, beta = (
            _normalize_gemm_bias_input(node.input[2], beta, initializers, unique_suffix, used_names)
            if len(node.input) > 2
            else (None, beta)
        )

        # Build new input list
        input_names = [input_0, input_1]
        if input_2 is not None:
            input_names.append(input_2)

        # Preserve protobuf metadata and every residual semantic attribute.
        # Matrix multiplication is not commutative, so input order is never
        # changed merely to put a runtime tensor first.
        new_node = NodeProto()
        new_node.CopyFrom(node)
        del new_node.input[:]
        new_node.input.extend(input_names)
        del new_node.attribute[:]
        residual_attrs = {
            "alpha": alpha,
            "beta": beta if input_2 is not None else 1.0,
            "transA": trans_a,
            "transB": trans_b,
        }
        for name, value in residual_attrs.items():
            if value != (1.0 if name in {"alpha", "beta"} else 0):
                new_node.attribute.append(onnx.helper.make_attribute(name, value))

        new_nodes.append(new_node)
        gemm_count += 1

    # Cleanup: Remove unused initializers
    live_initializer_names = {input_name for node in new_nodes for input_name in node.input} | (
        graph_output_names or set()
    )
    for name in list(initializers.keys()):
        if name not in live_initializer_names:
            del initializers[name]

    return new_nodes
