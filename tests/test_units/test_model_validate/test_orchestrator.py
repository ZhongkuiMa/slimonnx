"""Tests for model validation orchestration."""

__docformat__ = "restructuredtext"

from _helpers import (
    create_minimal_onnx_model,
    create_tensor_value_info,
)
from onnx import helper

from slimonnx.model_validate._orchestrator import validate_model


class TestValidateModel:
    """Tests for validate_model."""

    def test_returns_dict_with_expected_keys(self):
        """validate_model returns a dict with expected validation keys."""
        inputs = [create_tensor_value_info("X", "float32", [2, 3])]
        outputs = [create_tensor_value_info("Y", "float32", [2, 3])]
        node = helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([node], inputs, outputs)

        result = validate_model(model)

        assert isinstance(result, dict)
        assert "onnx_checker" in result
        assert "runtime" in result
        assert "dead_nodes" in result
        assert "broken_connections" in result
        assert "orphan_initializers" in result
        assert "type_errors" in result
        assert "shape_errors" in result
        assert "is_valid" in result

    def test_reports_broken_model_without_raising(self):
        """validate_model reports each failed validator for a disconnected model."""
        inputs = [create_tensor_value_info("X", "float32", [2, 3])]
        outputs = [create_tensor_value_info("Y", "float32", [2, 3])]
        node = helper.make_node("Add", inputs=["A", "B"], outputs=["Y"])
        model = create_minimal_onnx_model([node], inputs, outputs)

        result = validate_model(model)

        assert result["is_valid"] is False
        assert result["onnx_checker"]["valid"] is False
        assert result["runtime"]["can_load"] is False
        assert {error["missing_input"] for error in result["broken_connections"]} == {"A", "B"}

    def test_accepts_data_shapes(self):
        """validate_model accepts optional data_shapes parameter."""
        inputs = [create_tensor_value_info("X", "float32", [2, 3])]
        outputs = [create_tensor_value_info("Y", "float32", [2, 3])]
        node = helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([node], inputs, outputs)

        result = validate_model(model, data_shapes={"X": [2, 3]})

        assert isinstance(result, dict)
        assert "shape_errors" in result
