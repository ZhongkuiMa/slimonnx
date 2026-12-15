"""Tests for Gemm+Gemm fusion optimization."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import numpy as np
import pytest
from onnx import helper, numpy_helper

from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._gemm_gemm import (
    _count_node_connections,
    _filter_fusable_gemm_nodes,
    _fuse_gemm_gemm,
    _group_adjacent_gemm_nodes,
)

# Add parent directory to sys.path for conftest imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from _helpers import (
    assert_models_equivalent,
    create_initializer,
    create_minimal_onnx_model,
    create_tensor_value_info,
)


def _gemm_chain(length: int, *, relu_after_first: bool = False):
    """Build ``X -> Gemm -> ... -> Gemm`` (optionally with a Relu after the first Gemm)."""
    rng = np.random.default_rng(length)
    widths = [3, 4, 5, 6][: length + 1]
    nodes = []
    initializers = []
    data = "X"
    for index in range(length):
        weight, bias = f"W{index + 1}", f"B{index + 1}"
        initializers.append(
            create_initializer(weight, rng.standard_normal(widths[index : index + 2]))
        )
        initializers.append(create_initializer(bias, rng.standard_normal(widths[index + 1])))
        output = f"Y{index + 1}"
        nodes.append(helper.make_node("Gemm", [data, weight, bias], [output]))
        data = output
        if index == 0 and relu_after_first:
            nodes.append(helper.make_node("Relu", [data], ["R"]))
            data = "R"
    model = create_minimal_onnx_model(
        nodes,
        [create_tensor_value_info("X", "float32", [2, widths[0]])],
        [create_tensor_value_info(data, "float32", [2, widths[length]])],
        initializers,
    )
    return model, list(model.graph.node), {init.name: init for init in model.graph.initializer}


class TestCountNodeConnections:
    """Test _count_node_connections function."""

    @pytest.mark.parametrize(
        ("length", "index", "expected"),
        [
            pytest.param(1, 0, (0, 0), id="single"),
            pytest.param(2, 0, (0, 1), id="chain_head"),
            pytest.param(2, 1, (1, 0), id="chain_tail"),
        ],
    )
    def test_counts_gemm_producers_and_consumers(self, length, index, expected):
        """Count node producers of the Gemm inputs and consumers of its output."""
        _, nodes, _ = _gemm_chain(length)

        assert _count_node_connections(nodes[index], nodes) == expected


class TestFilterFusableGemmNodes:
    """Test _filter_fusable_gemm_nodes function."""

    @pytest.mark.parametrize(
        ("length", "relu", "expected"),
        [
            pytest.param(0, False, [], id="no_gemms"),
            pytest.param(1, False, ["Y1"], id="single"),
            pytest.param(2, False, ["Y2", "Y1"], id="multiple_reversed"),
            pytest.param(2, True, ["Y2", "Y1"], id="relu_between"),
        ],
    )
    def test_returns_fusable_gemms_in_reverse_order(self, length, relu, expected):
        """Constant affine Gemms with single connections are fusable."""
        if length == 0:
            relu_node = helper.make_node("Relu", ["X"], ["Y"])
            nodes, initializers = [relu_node], {}
        else:
            _, nodes, initializers = _gemm_chain(length, relu_after_first=relu)

        result = _filter_fusable_gemm_nodes(nodes, initializers)

        assert [node.output[0] for node in result] == expected

    def test_transposed_gemm_is_not_fusable(self):
        """A Gemm with transB is not a plain affine map and stays out."""
        _, nodes, initializers = _gemm_chain(2)
        nodes[1].attribute.append(helper.make_attribute("transB", 1))

        result = _filter_fusable_gemm_nodes(nodes, initializers)

        assert [node.output[0] for node in result] == ["Y1"]


class TestGroupAdjacentGemmNodes:
    """Test _group_adjacent_gemm_nodes function."""

    @pytest.mark.parametrize(
        ("length", "relu", "expected"),
        [
            pytest.param(2, False, [["Y1", "Y2"]], id="consecutive"),
            pytest.param(3, False, [["Y1", "Y2", "Y3"]], id="three"),
            pytest.param(2, True, [], id="relu_between"),
            pytest.param(1, False, [], id="single"),
        ],
    )
    def test_groups_data_connected_chains(self, length, relu, expected):
        """Only producer -> consumer chains are grouped, in topological order."""
        _, nodes, initializers = _gemm_chain(length, relu_after_first=relu)
        fusable = _filter_fusable_gemm_nodes(nodes, initializers)

        groups = _group_adjacent_gemm_nodes(fusable, initializers)

        assert [[node.output[0] for node in group] for group in groups] == expected

    def test_public_intermediate_output_blocks_grouping(self):
        """A chain whose intermediate output is a graph output is not fused."""
        _, nodes, initializers = _gemm_chain(2)
        fusable = _filter_fusable_gemm_nodes(nodes, initializers)

        assert _group_adjacent_gemm_nodes(fusable, initializers, {"Y1"}) == []


class TestFuseGemmGemm:
    """Test _fuse_gemm_gemm function."""

    @pytest.mark.parametrize(
        ("length", "relu", "expected_ops"),
        [
            pytest.param(1, False, ["Gemm"], id="single"),
            pytest.param(2, False, ["Gemm"], id="two_consecutive"),
            pytest.param(3, False, ["Gemm"], id="three_consecutive"),
            pytest.param(2, True, ["Gemm", "Relu", "Gemm"], id="with_other_nodes"),
        ],
    )
    def test_fuses_chains_and_preserves_outputs(self, length, relu, expected_ops):
        """Fused chains collapse to one Gemm that computes the same function."""
        model, nodes, initializers = _gemm_chain(length, relu_after_first=relu)

        result = _fuse_gemm_gemm(nodes, initializers)

        assert [node.op_type for node in result] == expected_ops
        assert result[-1].output[0] == model.graph.output[0].name
        fused = create_minimal_onnx_model(
            result,
            list(model.graph.input),
            list(model.graph.output),
            list(initializers.values()),
        )
        inputs = {"X": np.random.default_rng(7).standard_normal((2, 3)).astype(np.float32)}
        assert_models_equivalent(model, fused, inputs, rtol=1e-4, atol=1e-5)

    def test_preserves_observable_initializer(self):
        """Fusion privatizes a weight that is also a graph output."""
        original_weight = np.arange(12, dtype=np.float32).reshape(3, 4)
        initializers_list = [
            create_initializer("W1", original_weight),
            create_initializer("B1", np.zeros(4, dtype=np.float32)),
            create_initializer("W2", np.ones((4, 2), dtype=np.float32)),
            create_initializer("B2", np.zeros(2, dtype=np.float32)),
        ]
        gemm1 = helper.make_node("Gemm", ["X", "W1", "B1"], ["Y"])
        gemm2 = helper.make_node("Gemm", ["Y", "W2", "B2"], ["Z"])
        initializers = {value.name: value for value in initializers_list}

        result = _fuse_gemm_gemm([gemm1, gemm2], initializers, {"W1"})

        assert len(result) == 1
        assert result[0].input[1] != "W1"
        np.testing.assert_array_equal(
            numpy_helper.to_array(initializers["W1"]),
            original_weight,
        )


def _gemm_initializers(rng: np.random.Generator, names: tuple[str, ...]) -> list:
    """Return a 3x3 weight ``W<n>`` and a length-3 bias ``B<n>`` per name."""
    initializers = []
    for name in names:
        initializers.append(
            create_initializer(f"W{name}", rng.normal(size=(3, 3)).astype(np.float32))
        )
        initializers.append(create_initializer(f"B{name}", rng.normal(size=3).astype(np.float32)))
    return initializers


class TestGemmGemmFusionGraphs:
    """End-to-end Gemm chain fusion on graphs that must not be over-fused."""

    def test_interleaved_independent_chains_fuse_only_along_data_edges(self):
        """A Gemm between two linked Gemms in node order is not their producer."""
        rng = np.random.default_rng(0)
        nodes = [
            helper.make_node("Gemm", ["X", "W1", "B1"], ["A"], name="g1"),
            helper.make_node("Gemm", ["U", "W3", "B3"], ["C"], name="g3"),
            helper.make_node("Gemm", ["A", "W2", "B2"], ["Y"], name="g2"),
            helper.make_node("Relu", ["C"], ["R"], name="relu"),
        ]
        model = create_minimal_onnx_model(
            nodes,
            [
                create_tensor_value_info("X", "float32", [1, 3]),
                create_tensor_value_info("U", "float32", [1, 3]),
            ],
            [
                create_tensor_value_info("Y", "float32", [1, 3]),
                create_tensor_value_info("R", "float32", [1, 3]),
            ],
            _gemm_initializers(rng, ("1", "2", "3")),
        )
        feeds = {
            "X": rng.normal(size=(1, 3)).astype(np.float32),
            "U": rng.normal(size=(1, 3)).astype(np.float32),
        }

        optimized = optimize_onnx(model, fuse_gemm_gemm=True)

        assert [node.op_type for node in optimized.graph.node] == ["Gemm", "Gemm", "Relu"]
        assert_models_equivalent(model, optimized, feeds, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        ("middle_attrs", "overridable"),
        [
            pytest.param({"transB": 1}, (), id="trans_b"),
            pytest.param({"alpha": 2.0}, (), id="alpha"),
            pytest.param({}, ("W2",), id="overridable_weight"),
        ],
    )
    def test_non_foldable_gemm_breaks_the_chain(self, middle_attrs, overridable):
        """A Gemm that is not a constant ``x @ W + b`` is never folded."""
        rng = np.random.default_rng(1)
        initializers = _gemm_initializers(rng, ("1", "2", "3"))
        nodes = [
            helper.make_node("Gemm", ["X", "W1", "B1"], ["A"]),
            helper.make_node("Gemm", ["A", "W2", "B2"], ["C"], **middle_attrs),
            helper.make_node("Gemm", ["C", "W3", "B3"], ["Y"]),
        ]
        inputs = [create_tensor_value_info("X", "float32", [1, 3])]
        inputs += [create_tensor_value_info(name, "float32", [3, 3]) for name in overridable]
        model = create_minimal_onnx_model(
            nodes, inputs, [create_tensor_value_info("Y", "float32", [1, 3])], initializers
        )
        feeds = {"X": rng.normal(size=(1, 3)).astype(np.float32)}

        optimized = optimize_onnx(model, fuse_gemm_gemm=True)

        assert [node.op_type for node in optimized.graph.node] == ["Gemm", "Gemm", "Gemm"]
        assert_models_equivalent(model, optimized, feeds, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("n", "expected"), [(2, 1), (4096, 2)])
def test_exact_fusion_preserves_cancelling_products(n, expected):
    nodes = [
        helper.make_node("Gemm", ["X", "W", "b"], ["T"]),
        helper.make_node("Gemm", ["T", "P", "q"], ["Y"]),
    ]
    data = {"W": [[-n - 1, n + 2]], "b": [0, 0], "P": [[n + 1], [n]], "q": [0]}
    tensors = {
        k: numpy_helper.from_array(np.array(v, dtype=np.float32), k) for k, v in data.items()
    }
    result = _fuse_gemm_gemm(nodes, tensors, require_exact=True)
    assert len(result) == expected
    if expected == 1:
        assert numpy_helper.to_array(tensors[result[0].input[1]]).item() == -1
    else:
        assert set(tensors) == set(data)
        assert result == nodes


@pytest.mark.parametrize("key", ["alpha", "beta"])
def test_inexact_gemm_scale_is_rejected_before_rewrite(key):
    from slimonnx import InexactGemmError
    from slimonnx.optimize_onnx._gemm import check_gemm_scales

    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], **{key: 4097.0})
    tensors = {
        k: numpy_helper.from_array(np.array([4097], dtype=np.float32), k) for k in ["W", "B"]
    }
    with pytest.raises(InexactGemmError, match=key):
        check_gemm_scales([node], tensors)
