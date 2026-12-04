"""Unit tests for slimonnx.optimize_onnx._name name-simplification helpers."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper

from slimonnx.optimize_onnx import optimize_onnx
from slimonnx.optimize_onnx._name import (
    _rename_initializers,
    _rename_io_nodes,
    _simplify_names,
    _update_node_input_names,
    _update_node_output_names,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from _helpers import create_initializer, create_tensor_value_info


class TestRenameIoNodes:
    """_rename_io_nodes assigns input_<n>/output_<n> and returns mappings."""

    def test_inputs_and_outputs_get_sequential_names(self):
        inputs = [create_tensor_value_info("orig_in", "float32", [1])]
        outputs = [create_tensor_value_info("orig_out", "float32", [1])]

        in_map, out_map, counter = _rename_io_nodes(inputs, outputs, start_counter=0)

        assert inputs[0].name == "input_0"
        assert outputs[0].name == "output_1"
        assert in_map == {"orig_in": "input_0"}
        assert out_map == {"orig_out": "output_1"}
        assert counter == 2

    def test_counter_advances_from_start(self):
        inputs = [create_tensor_value_info("a", "float32", [1])]
        outputs: list[str] = []
        _, _, counter = _rename_io_nodes(inputs, outputs, start_counter=10)

        assert inputs[0].name == "input_10"
        assert counter == 11

    def test_input_output_alias_keeps_one_value_name(self):
        """An identity graph must not invent a disconnected output value."""
        inputs = [create_tensor_value_info("value", "float32", [1])]
        outputs = [create_tensor_value_info("value", "float32", [1])]

        in_map, out_map, counter = _rename_io_nodes(inputs, outputs, start_counter=0)

        assert inputs[0].name == "input_0"
        assert outputs[0].name == "input_0"
        assert in_map == {"value": "input_0"}
        assert out_map == {"value": "input_0"}
        assert counter == 1


class TestUpdateNodeOutputNames:
    """_update_node_output_names renames node + outputs and updates mapping."""

    def test_single_output_uses_node_name(self):
        n = helper.make_node("Relu", inputs=["x"], outputs=["y"], name="orig")
        node_output_map: dict[str, str] = {}

        counter = _update_node_output_names(
            [n],
            output_old_new_mapping={},
            node_output_names_mapping=node_output_map,
            start_counter=5,
        )

        assert n.name == "Relu_5"
        assert list(n.output) == ["Relu_5"]
        assert node_output_map == {"y": "Relu_5"}
        assert counter == 6

    def test_multi_output_uses_indexed_suffix(self):
        n = helper.make_node("Split", inputs=["x"], outputs=["a", "b"], name="orig")
        node_output_map: dict[str, str] = {}

        _update_node_output_names(
            [n],
            output_old_new_mapping={},
            node_output_names_mapping=node_output_map,
            start_counter=0,
        )

        assert list(n.output) == ["Split_0_0", "Split_0_1"]
        assert node_output_map == {"a": "Split_0_0", "b": "Split_0_1"}

    def test_graph_output_keeps_renamed_external_name(self):
        """When a node feeds a graph output, the renamed graph-output name wins."""
        n = helper.make_node("Relu", inputs=["x"], outputs=["original_Y"], name="r")
        out_map = {"original_Y": "output_0"}
        node_output_map: dict[str, str] = {}

        _update_node_output_names([n], out_map, node_output_map, start_counter=1)

        assert list(n.output) == ["output_0"]
        assert node_output_map["original_Y"] == "output_0"

    def test_optional_output_slot_stays_empty(self):
        """An omitted optional output is a sentinel, not a tensor name."""
        node = helper.make_node("Dropout", inputs=["x"], outputs=["y", ""])
        node_output_map: dict[str, str] = {}

        _update_node_output_names([node], {}, node_output_map, start_counter=0)

        assert list(node.output) == ["Dropout_0_0", ""]
        assert node_output_map == {"y": "Dropout_0_0"}


class TestUpdateNodeInputNames:
    """_update_node_input_names rewrites node inputs from a mapping."""

    @pytest.mark.parametrize(
        ("inputs", "mapping", "expected"),
        [
            pytest.param(
                ["old_a", "old_b"],
                {"old_a": "input_0", "old_b": "Relu_2"},
                ["input_0", "Relu_2"],
                id="known_inputs_remapped",
            ),
            pytest.param(
                ["old_a", "stray"],
                {"old_a": "input_0"},
                ["input_0", "stray"],
                id="unknown_input_left_unchanged",
            ),
        ],
    )
    def test_node_input_remapping(self, inputs, mapping, expected):
        """Test _update_node_input_names rewriting node inputs from a mapping."""
        n = helper.make_node("Add", inputs=inputs, outputs=["y"], name="n")
        _update_node_input_names([n], mapping)

        assert list(n.input) == expected


class TestRenameInitializers:
    """_rename_initializers maps initializers to Initializer_<n> and rewires."""

    def test_initializers_renamed_and_node_inputs_updated(self):
        init_w = create_initializer("W", np.ones(1, dtype=np.float32))
        init_b = create_initializer("B", np.ones(1, dtype=np.float32))
        node = helper.make_node("Add", inputs=["x", "W", "B"], outputs=["y"], name="n")

        new_inits = _rename_initializers([node], {"W": init_w, "B": init_b})

        assert list(new_inits.keys()) == ["Initializer_0", "Initializer_1"]
        assert init_w.name == "Initializer_0"
        assert init_b.name == "Initializer_1"
        assert list(node.input) == ["x", "Initializer_0", "Initializer_1"]

    def test_graph_output_initializer_uses_renamed_output_value(self):
        """Initializer-backed outputs remain connected after renaming."""
        output = create_initializer("Y", np.ones(1, dtype=np.float32))

        new_inits = _rename_initializers([], {"Y": output}, {"Y": "output_0"})

        assert list(new_inits) == ["output_0"]
        assert output.name == "output_0"


class TestSimplifyNames:
    """_simplify_names end-to-end: rename inputs, outputs, nodes, initializers."""

    def test_full_pipeline_produces_canonical_names(self):
        in_node = create_tensor_value_info("orig_X", "float32", [1, 1])
        out_node = create_tensor_value_info("orig_Y", "float32", [1, 1])
        weight = create_initializer("orig_W", np.ones((1, 1), dtype=np.float32))
        node = helper.make_node(
            "Gemm", inputs=["orig_X", "orig_W"], outputs=["orig_Y"], name="orig_gemm"
        )

        new_nodes, new_inits = _simplify_names([in_node], [out_node], [node], {"orig_W": weight})

        assert in_node.name == "input_0"
        assert out_node.name == "output_1"
        assert new_nodes[0].name == "Gemm_2"
        assert list(new_nodes[0].input) == ["input_0", "Initializer_0"]
        assert list(new_nodes[0].output) == ["output_1"]
        assert "Initializer_0" in new_inits

    def test_value_info_and_quantization_annotations_follow_tensor_names(self):
        """Metadata references stay attached to renamed graph values."""
        input_info = create_tensor_value_info("X", "float32", [1])
        output_info = create_tensor_value_info("Y", "float32", [1])
        value_info = create_tensor_value_info("hidden", "float32", [1])
        scale = create_initializer("scale", np.array([0.5], dtype=np.float32))
        zero = create_initializer("zero", np.array([0], dtype=np.uint8))
        nodes = [
            helper.make_node("QuantizeLinear", ["X", "scale", "zero"], ["hidden"], name="quantize"),
            helper.make_node("Identity", ["hidden"], ["Y"], name="identity"),
        ]
        annotation = onnx.TensorAnnotation(tensor_name="hidden")
        annotation.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="scale")

        new_nodes, new_initializers = _simplify_names(
            [input_info],
            [output_info],
            nodes,
            {"scale": scale, "zero": zero},
            [value_info],
            [annotation],
        )

        assert value_info.name == "QuantizeLinear_2"
        assert annotation.tensor_name == "QuantizeLinear_2"
        assert annotation.quant_parameter_tensor_names[0].value == "Initializer_0"
        assert list(new_nodes[0].input) == ["input_0", "Initializer_0", "Initializer_1"]
        assert set(new_initializers) == {"Initializer_0", "Initializer_1"}

    def test_optimized_model_keeps_renamed_metadata_references(self):
        """The public optimizer emits self-consistent renamed metadata."""
        input_info = create_tensor_value_info("X", "float32", [1])
        output_info = create_tensor_value_info("Y", "float32", [1])
        value_info = create_tensor_value_info("hidden", "float32", [1])
        bias = create_initializer("bias", np.array([0.5], dtype=np.float32))
        scale = create_initializer("scale", np.array([0.25], dtype=np.float32))
        nodes = [
            helper.make_node("Add", ["X", "bias"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["Y"]),
        ]
        graph = helper.make_graph(
            nodes,
            "metadata_rename",
            [input_info],
            [output_info],
            [bias, scale],
            value_info=[value_info],
        )
        annotation = graph.quantization_annotation.add(tensor_name="hidden")
        annotation.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="scale")
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])

        optimized = optimize_onnx(
            model,
            simplify_node_name=True,
            remove_dropout=False,
            has_batch_dim=False,
        )
        onnx.checker.check_model(optimized)

        assert [value.name for value in optimized.graph.value_info] == ["Add_2"]
        renamed_annotation = optimized.graph.quantization_annotation[0]
        assert renamed_annotation.tensor_name == "Add_2"
        assert renamed_annotation.quant_parameter_tensor_names[0].value == "Initializer_1"
        assert [initializer.name for initializer in optimized.graph.initializer] == [
            "Initializer_0",
            "Initializer_1",
        ]

    def test_name_simplification_rejects_training_info(self):
        """Renaming fails closed rather than leaving stale training bindings."""
        input_info = create_tensor_value_info("X", "float32", [1])
        output_info = create_tensor_value_info("Y", "float32", [1])
        node = helper.make_node("Identity", ["X"], ["Y"])
        graph = helper.make_graph([node], "training_model", [input_info], [output_info])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        model.training_info.add()

        with pytest.raises(ValueError, match="does not support models with training_info"):
            optimize_onnx(model, simplify_node_name=True)
