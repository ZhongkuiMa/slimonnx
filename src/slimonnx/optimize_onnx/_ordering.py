"""Reorder ONNX graph nodes in strict topological order."""

__docformat__ = "restructuredtext"
__all__ = ["_reorder_by_strict_topological_order"]

import heapq

from onnx import NodeProto


def _reorder_by_strict_topological_order(nodes: list[NodeProto]) -> list[NodeProto]:
    """Reorder nodes by strict topological order.

    Kahn's algorithm over node positions, so unnamed or duplicate-named nodes
    are handled, deep chains do not recurse, and node names are not touched.
    Among ready nodes the one earliest in ``nodes`` goes first, so an already
    sorted list is returned unchanged.

    :param nodes: List of ONNX nodes.
    :return: Reordered list of nodes.
    :raises RuntimeError: If the data edges form a cycle.
    """
    producer = {name: index for index, node in enumerate(nodes) for name in node.output if name}
    consumers: list[list[int]] = [[] for _ in nodes]
    in_degree = [0] * len(nodes)
    for index, node in enumerate(nodes):
        for source in {producer[name] for name in node.input if name in producer}:
            if source != index:
                consumers[source].append(index)
                in_degree[index] += 1

    ready = [index for index, degree in enumerate(in_degree) if degree == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        index = heapq.heappop(ready)
        order.append(index)
        for consumer in consumers[index]:
            in_degree[consumer] -= 1
            if in_degree[consumer] == 0:
                heapq.heappush(ready, consumer)

    if len(order) != len(nodes):
        raise RuntimeError(
            f"Node count mismatch after topological ordering: "
            f"original={len(nodes)}, reordered={len(order)} (cycle in the graph)."
        )
    return [nodes[index] for index in order]
