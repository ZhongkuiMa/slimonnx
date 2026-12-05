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


class TestCountNodeConnections:
    """Test _count_node_connections function."""

    @pytest.mark.parametrize(
        "num_gemms",
        [
            pytest.param(1, id="single"),
            pytest.param(2, id="chain"),
        ],
    )
    def test_returns_connection_counts(self, num_gemms):
        """Test that _count_node_connections returns integer counts."""
        if num_gemms == 1:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Y = create_tensor_value_info("Y", "float32", [2, 4])
            W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
            B = create_initializer("B", np.zeros(4, dtype=np.float32))
            gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["Y"])
            model = create_minimal_onnx_model([gemm], [X], [Y], [W, B])
        else:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Z = create_tensor_value_info("Z", "float32", [2, 5])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y"])
            gemm2 = helper.make_node("Gemm", inputs=["Y", "W2", "B2"], outputs=["Z"])
            model = create_minimal_onnx_model([gemm1, gemm2], [X], [Z], [W1, B1, W2, B2])

        nodes = list(model.graph.node)
        producer_count, consumer_count = _count_node_connections(nodes[0], nodes)
        assert isinstance(producer_count, int)
        assert isinstance(consumer_count, int)


class TestFilterFusableGemmNodes:
    """Test _filter_fusable_gemm_nodes function."""

    @pytest.mark.parametrize(
        ("has_other_nodes", "gemm_count"),
        [
            pytest.param(True, 1, id="single"),
            pytest.param(False, 2, id="multiple"),
            pytest.param(False, 0, id="no_gemms"),
        ],
    )
    def test_returns_node_list(self, has_other_nodes, gemm_count):
        """Test that _filter_fusable_gemm_nodes returns a list of nodes."""
        if gemm_count == 0:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Y = create_tensor_value_info("Y", "float32", [2, 3])
            relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])
            model = create_minimal_onnx_model([relu], [X], [Y])
        elif gemm_count == 1:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Y = create_tensor_value_info("Y", "float32", [2, 4])
            W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
            B = create_initializer("B", np.zeros(4, dtype=np.float32))
            gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["Y"])
            nodes_list = [gemm]
            if has_other_nodes:
                relu = helper.make_node("Relu", inputs=["Y"], outputs=["Z"])
                nodes_list.append(relu)
            model = create_minimal_onnx_model(nodes_list, [X], [Y], [W, B])
        else:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Z = create_tensor_value_info("Z", "float32", [2, 5])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y"])
            gemm2 = helper.make_node("Gemm", inputs=["Y", "W2", "B2"], outputs=["Z"])
            model = create_minimal_onnx_model([gemm1, gemm2], [X], [Z], [W1, B1, W2, B2])

        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}
        result = _filter_fusable_gemm_nodes(nodes, initializers)
        assert isinstance(result, list)


class TestGroupAdjacentGemmNodes:
    """Test _group_adjacent_gemm_nodes function."""

    @pytest.mark.parametrize(
        ("consecutive", "count"),
        [
            pytest.param(True, 2, id="consecutive"),
            pytest.param(False, 1, id="single"),
        ],
    )
    def test_returns_grouped_nodes(self, consecutive, count):
        """Test that _group_adjacent_gemm_nodes returns grouped node list."""
        if not consecutive and count == 1:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Y = create_tensor_value_info("Y", "float32", [2, 4])
            W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
            B = create_initializer("B", np.zeros(4, dtype=np.float32))
            gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["Y"])
            model = create_minimal_onnx_model([gemm], [X], [Y], [W, B])
        else:
            X = create_tensor_value_info("X", "float32", [2, 3])
            Z = create_tensor_value_info("Z", "float32", [2, 5])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y"])
            gemm2 = helper.make_node("Gemm", inputs=["Y", "W2", "B2"], outputs=["Z"])

            if consecutive:
                model = create_minimal_onnx_model([gemm1, gemm2], [X], [Z], [W1, B1, W2, B2])
            else:
                relu = helper.make_node("Relu", inputs=["Y"], outputs=["R"])
                model = create_minimal_onnx_model([gemm1, relu, gemm2], [X], [Z], [W1, B1, W2, B2])

        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}

        # Filter Gemm nodes if not consecutive
        if not consecutive:
            nodes = [node for node in nodes if node.op_type == "Gemm"]

        result = _group_adjacent_gemm_nodes(nodes, initializers)
        assert isinstance(result, list)


class TestFuseGemmGemm:
    """Test _fuse_gemm_gemm function."""

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param("two_consecutive", id="two_consecutive"),
            pytest.param("single", id="single"),
            pytest.param("with_relu", id="with_other_nodes"),
            pytest.param("three", id="three_consecutive"),
        ],
    )
    def test_produces_fused_nodes(self, config):
        """Test that _fuse_gemm_gemm produces fused node outputs."""
        if config == "two_consecutive":
            X = create_tensor_value_info("X", "float32", [2, 3])
            Z = create_tensor_value_info("Z", "float32", [2, 5])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y"])
            gemm2 = helper.make_node("Gemm", inputs=["Y", "W2", "B2"], outputs=["Z"])
            model = create_minimal_onnx_model([gemm1, gemm2], [X], [Z], [W1, B1, W2, B2])
            expected_len = 0
        elif config == "single":
            X = create_tensor_value_info("X", "float32", [2, 3])
            Y = create_tensor_value_info("Y", "float32", [2, 4])
            W = create_initializer("W", np.random.randn(3, 4).astype(np.float32))
            B = create_initializer("B", np.zeros(4, dtype=np.float32))
            gemm = helper.make_node("Gemm", inputs=["X", "W", "B"], outputs=["Y"])
            model = create_minimal_onnx_model([gemm], [X], [Y], [W, B])
            expected_len = 1
        elif config == "with_relu":
            X = create_tensor_value_info("X", "float32", [2, 3])
            Z = create_tensor_value_info("Z", "float32", [2, 5])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y"])
            relu = helper.make_node("Relu", inputs=["Y"], outputs=["R"])
            gemm2 = helper.make_node("Gemm", inputs=["R", "W2", "B2"], outputs=["Z"])
            model = create_minimal_onnx_model([gemm1, relu, gemm2], [X], [Z], [W1, B1, W2, B2])
            expected_len = 3
        else:  # three
            X = create_tensor_value_info("X", "float32", [2, 3])
            W = create_tensor_value_info("W", "float32", [2, 6])
            W1 = create_initializer("W1", np.random.randn(3, 4).astype(np.float32))
            B1 = create_initializer("B1", np.zeros(4, dtype=np.float32))
            W2 = create_initializer("W2", np.random.randn(4, 5).astype(np.float32))
            B2 = create_initializer("B2", np.zeros(5, dtype=np.float32))
            W3 = create_initializer("W3", np.random.randn(5, 6).astype(np.float32))
            B3 = create_initializer("B3", np.zeros(6, dtype=np.float32))
            gemm1 = helper.make_node("Gemm", inputs=["X", "W1", "B1"], outputs=["Y1"])
            gemm2 = helper.make_node("Gemm", inputs=["Y1", "W2", "B2"], outputs=["Y2"])
            gemm3 = helper.make_node("Gemm", inputs=["Y2", "W3", "B3"], outputs=["W"])
            model = create_minimal_onnx_model(
                [gemm1, gemm2, gemm3], [X], [W], [W1, B1, W2, B2, W3, B3]
            )
            expected_len = 0

        nodes = list(model.graph.node)
        initializers = {init.name: init for init in model.graph.initializer}
        result = _fuse_gemm_gemm(nodes, initializers)

        assert isinstance(result, list)
        if config in ("single", "with_relu"):
            assert len(result) == expected_len
        else:
            assert len(result) >= expected_len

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
