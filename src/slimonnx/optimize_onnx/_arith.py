"""Exact canonicalization of arithmetic graph structure."""

from __future__ import annotations

__docformat__ = "restructuredtext"
__all__: list[str] = []

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

from slimonnx.optimize_onnx._utils import _make_unique_name

_POW2_EXPONENT_NAME = "slimonnx_pow2_exp"

# Pow with an int64 exponent needs opset 12 (T1 split from T); its base type
# constraint T covers these element types (bfloat16 from opset 13).
_POW_MIN_OPSET = 12
_POW_BASE_TYPES = frozenset(
    {
        TensorProto.FLOAT16,
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.INT32,
        TensorProto.INT64,
    }
)
_POW_BASE_TYPES_OPSET13 = _POW_BASE_TYPES | {TensorProto.BFLOAT16}


def _pow_accepts(elem_type: int | None, opset: int) -> bool:
    """Return whether ``Pow(x, int64 2)`` is valid for ``x`` of ``elem_type``."""
    if opset < _POW_MIN_OPSET or elem_type is None:
        return False
    allowed = _POW_BASE_TYPES_OPSET13 if opset >= 13 else _POW_BASE_TYPES
    return elem_type in allowed


def _canonicalize_self_mul(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    elem_types: dict[str, int],
    opset: int,
) -> list[NodeProto]:
    """Rewrite exact ``Mul(x, x)`` nodes as unary square expressions.

    ONNX represents square through ``Pow`` with a constant exponent. Keeping
    self-multiplication as a generic binary operation hides operand identity
    from downstream consumers and forces them onto a weaker bilinear surface.
    One shared scalar exponent is materialized only when the graph contains at
    least one eligible node.

    Custom-domain operators, malformed arity, genuinely distinct operands,
    and operands whose element type ``Pow`` rejects at this opset (or whose
    type is unknown) are preserved unchanged.

    :param nodes: Graph nodes in topological order.
    :param initializers: Initializer map, mutated with the shared exponent.
    :param elem_types: Inferred element type per tensor name.
    :param opset: Default-domain opset version of the model.
    :return: Nodes with every standard-domain self-Mul represented as Pow(2).
    """
    eligible = [
        node
        for node in nodes
        if node.op_type == "Mul"
        and not node.domain
        and len(node.input) == 2
        and bool(node.input[0])
        and node.input[0] == node.input[1]
        and _pow_accepts(elem_types.get(node.input[0]), opset)
    ]
    if not eligible:
        return nodes

    used_names = {name for node in nodes for name in (*node.input, *node.output)} | set(
        initializers
    )
    exponent_name = _make_unique_name(_POW2_EXPONENT_NAME, used_names)
    initializers[exponent_name] = onnx.numpy_helper.from_array(
        np.asarray(2, dtype=np.int64),
        exponent_name,
    )

    eligible_ids = {id(node) for node in eligible}
    rewritten: list[NodeProto] = []
    for node in nodes:
        if id(node) not in eligible_ids:
            rewritten.append(node)
            continue

        square = NodeProto()
        square.CopyFrom(node)
        square.op_type = "Pow"
        del square.input[:]
        square.input.extend((node.input[0], exponent_name))
        del square.attribute[:]
        rewritten.append(square)

    return rewritten
