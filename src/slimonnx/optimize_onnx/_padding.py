"""Expand explicit spatial pads for consumers with symmetric kernels."""

__docformat__ = "restructuredtext"
__all__ = ["expand_spatial_padding"]

import numpy as np
from onnx import NodeProto, TensorProto, helper, numpy_helper

from slimonnx.optimize_onnx._onnx_attrs import scan_attrs
from slimonnx.optimize_onnx._utils import _make_unique_name


def expand_spatial_padding(
    nodes: list[NodeProto],
    initializers: dict[str, TensorProto],
    *,
    reserved_names: set[str],
    opset: int,
) -> list[NodeProto]:
    """Lower asymmetric spatial pads without changing caller-owned nodes.

    Conv pads the input. ConvTranspose crops the output after output_padding.
    In a full, undilated max window meeting the data, repeating an edge
    repeats only values already in that window. AveragePool can admit explicit
    zeros only when it includes them in its divisor. Other pool contracts
    retain their native attributes for consumers to handle or reject.

    :param nodes: Topologically ordered source nodes.
    :param initializers: Static tensors, extended with generated integer controls.
    :param reserved_names: Additional names, including unused graph inputs.
    :param opset: Default-domain operator set.
    :return: Expanded nodes, sharing unchanged entries with the source.
    :raises ValueError: If explicit pads contain negative entries or lack a pair.
    """
    if opset < 2:
        return nodes
    used: set[str] = set()
    result: list[NodeProto] = []

    def control(base: str, values: list[int]) -> str:
        name = _make_unique_name(base, used)
        initializers[name] = numpy_helper.from_array(np.asarray(values, np.int64), name)
        return name

    for node in nodes:
        op = node.op_type
        if node.domain not in ("", "ai.onnx") or op not in {
            "Conv",
            "ConvTranspose",
            "AveragePool",
            "MaxPool",
        }:
            result.append(node)
            continue

        attrs = scan_attrs({}, node.attribute)
        pads = attrs.get("pads", ())
        rank = len(pads) // 2
        if len(pads) % 2 or any(p < 0 for p in pads):
            raise ValueError(f"Invalid {op} pads: {pads}")
        begin, end = pads[:rank], pads[rank:]
        if (
            begin == end
            or attrs.get("auto_pad", "NOTSET") != "NOTSET"
            or "output_shape" in attrs
            or len(node.output) != 1
            or attrs.get("ceil_mode", 0)
            or (op == "AveragePool" and attrs.get("count_include_pad", 0) != 1)
        ):
            result.append(node)
            continue
        if op == "MaxPool":
            kernel = attrs.get("kernel_shape", ())
            if (
                len(kernel) != rank
                or any(d != 1 for d in attrs.get("dilations", ()))
                or any(max(a, b) >= k for a, b, k in zip(begin, end, kernel, strict=True))
            ):
                result.append(node)
                continue

        if not used:
            used.update(reserved_names)
            used.update(initializers)
            used.update(name for n in nodes for name in (*n.input, *n.output))
        lowered = NodeProto()
        lowered.CopyFrom(node)
        next(a for a in lowered.attribute if a.name == "pads").ints[:] = [0] * len(pads)
        output = node.output[0]
        if op == "ConvTranspose":
            raw = _make_unique_name(output + "_uncropped", used)
            lowered.output[0] = raw
            indices = {
                "starts": list(begin),
                "ends": [-p if p else 2**63 - 1 for p in end],
                "axes": list(range(2, 2 + rank)),
            }
            if opset >= 10:
                args = [control(output + "_" + k, v) for k, v in indices.items()]
                crop = helper.make_node("Slice", [raw, *args], [output])
            else:
                crop = helper.make_node(
                    "Slice",
                    [raw],
                    [output],
                    starts=indices["starts"],
                    ends=indices["ends"],
                    axes=indices["axes"],
                )
            result.extend((lowered, crop))
            continue

        # ONNX Pad includes batch and channel in both halves.
        extents = [0, 0, *begin, 0, 0, *end]
        padded = _make_unique_name(output + "_padded", used)
        mode = "edge" if op == "MaxPool" else "constant"
        data = node.input[0]
        if opset >= 11:
            tensor = control(output + "_pads", extents)
            pad = helper.make_node("Pad", [data, tensor], [padded], mode=mode)
        else:
            pad = helper.make_node("Pad", [data], [padded], mode=mode, pads=extents)
        lowered.input[0] = padded
        result.extend((pad, lowered))

    return result
