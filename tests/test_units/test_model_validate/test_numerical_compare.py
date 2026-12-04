"""Tests for numerical comparison utilities."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from onnx import TensorProto, helper, save

# Add parent directory to sys.path for conftest imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from _helpers import (
    create_minimal_onnx_model,
    create_tensor_value_info,
)

from slimonnx.model_validate._numerical_compare import (
    _compare_outputs,
    _generate_test_inputs,
    _load_test_inputs_from_file,
    _map_inputs_for_model2,
    compare_model_outputs,
    generate_inputs_from_bounds,
    run_onnx_inference,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"test_inputs": []}, id="explicit_empty_inputs"),
        pytest.param({"num_samples": 0}, id="zero_generated_samples"),
    ],
)
def test_compare_model_outputs_rejects_zero_sample_validation(kwargs):
    """A zero-sample comparison cannot report successful validation."""
    with pytest.raises(ValueError, match=r"at least one sample|must be positive"):
        compare_model_outputs("unused-original.onnx", "unused-optimized.onnx", **kwargs)


def test_comparison_report_records_sampling_and_tolerance_provenance():
    """A successful report remains reproducible without caller-side context."""
    session = mock.Mock()
    input_metadata = mock.Mock()
    input_metadata.name = "input"
    output_metadata = mock.Mock()
    output_metadata.name = "output"
    session.get_inputs.return_value = [input_metadata]
    session.get_outputs.return_value = [output_metadata]
    sample = {"input": np.array([1.0], dtype=np.float32)}
    output = {"output": np.array([2.0], dtype=np.float32)}

    with (
        mock.patch(
            "slimonnx.model_validate._numerical_compare.ort.InferenceSession",
            return_value=session,
        ),
        mock.patch(
            "slimonnx.model_validate._numerical_compare.run_onnx_inference",
            return_value=output,
        ),
    ):
        report = compare_model_outputs(
            "original.onnx",
            "optimized.onnx",
            test_inputs=[sample],
            num_samples=7,
            seed=41,
            rtol=1e-4,
            atol=1e-7,
        )

    assert report["sampling"] == {
        "source": "provided",
        "seed": None,
        "requested_samples": 7,
        "actual_samples": 1,
    }
    assert report["tolerances"] == {"rtol": 1e-4, "atol": 1e-7}


class TestGenerateInputsFromBounds:
    """Test generate_inputs_from_bounds function."""

    def test_single_sample(self):
        """Test generating single input from bounds."""
        bounds = ([0.0], [1.0])
        shape = (2, 3)
        result = generate_inputs_from_bounds(bounds, shape, num_samples=1)
        assert len(result) == 1
        assert "input" in result[0]
        assert result[0]["input"].shape == (2, 3)
        assert result[0]["input"].dtype == np.float32

    def test_multiple_samples(self):
        """Test generating multiple inputs from bounds."""
        bounds = ([0.0, 0.0], [1.0, 1.0])
        shape = (2,)
        result = generate_inputs_from_bounds(bounds, shape, num_samples=5)
        assert len(result) == 5
        for inputs in result:
            assert inputs["input"].shape == (2,)
            assert np.all(inputs["input"] >= 0.0)
            assert np.all(inputs["input"] <= 1.0)

    def test_values_in_range(self):
        """Test that generated inputs are within bounds."""
        bounds = ([-10.0, -5.0, 0.0], [10.0, 5.0, 1.0])
        shape = (3,)
        result = generate_inputs_from_bounds(bounds, shape, num_samples=10)
        for inputs in result:
            values = inputs["input"]
            assert values.shape == (3,)
            assert np.all(values >= np.array([-10.0, -5.0, 0.0]))
            assert np.all(values <= np.array([10.0, 5.0, 1.0]))

    def test_seed_reproduces_bound_samples(self):
        """The same seed produces byte-identical validation samples."""
        bounds = ([-1.0, -1.0], [1.0, 1.0])

        first = generate_inputs_from_bounds(bounds, (2,), num_samples=3, seed=17)
        second = generate_inputs_from_bounds(bounds, (2,), num_samples=3, seed=17)

        assert all(
            np.array_equal(left["input"], right["input"])
            for left, right in zip(first, second, strict=True)
        )

    def test_preserves_requested_floating_dtype(self):
        """Bounded samples use the model's floating-point dtype."""
        samples = generate_inputs_from_bounds(
            ([0.0], [1.0]),
            (2, 3),
            num_samples=1,
            dtype=np.float64,
        )

        assert samples[0]["input"].dtype == np.float64

    def test_rejects_non_floating_dtype(self):
        """Continuous bounds do not silently create invalid integer feeds."""
        with pytest.raises(ValueError, match="floating-point input"):
            generate_inputs_from_bounds(
                ([0.0], [1.0]),
                (2,),
                num_samples=1,
                dtype=np.int64,
            )

    def test_mismatched_bounds(self):
        """Test error when bounds have different lengths."""
        bounds = ([0.0], [1.0, 2.0])
        shape = (2,)
        with pytest.raises(ValueError, match="same length"):
            generate_inputs_from_bounds(bounds, shape)


class TestMapInputsForModel2:
    """Test _map_inputs_for_model2 function."""

    def test_same_names(self):
        """Test mapping when input names are same."""
        inputs = {"input1": np.array([1.0, 2.0]), "input2": np.array([3.0, 4.0])}
        input_names1 = ["input1", "input2"]
        input_names2 = ["input1", "input2"]
        result = _map_inputs_for_model2(inputs, input_names1, input_names2)
        assert result == inputs

    def test_different_names(self):
        """Test mapping when input names differ."""
        inputs = {"X": np.array([1.0, 2.0])}
        input_names1 = ["X"]
        input_names2 = ["data"]
        result = _map_inputs_for_model2(inputs, input_names1, input_names2)
        assert "data" in result
        assert np.array_equal(result["data"], inputs["X"])
        assert "X" not in result

    def test_generic_input_name(self):
        """Test mapping with generic 'input' name."""
        inputs = {"input": np.array([1.0, 2.0])}
        input_names1 = ["input"]
        input_names2 = ["data"]
        result = _map_inputs_for_model2(inputs, input_names1, input_names2)
        assert "data" in result
        assert np.array_equal(result["data"], inputs["input"])

    def test_multiple_inputs(self):
        """Test mapping multiple inputs."""
        inputs = {"in1": np.array([1.0]), "in2": np.array([2.0])}
        input_names1 = ["in1", "in2"]
        input_names2 = ["x", "y"]
        result = _map_inputs_for_model2(inputs, input_names1, input_names2)
        assert "x" in result
        assert "y" in result
        assert np.array_equal(result["x"], inputs["in1"])
        assert np.array_equal(result["y"], inputs["in2"])

    def test_rejects_different_input_counts(self):
        """Reject positional input mapping when one model has fewer inputs."""
        inputs = {"in1": np.array([1.0]), "in2": np.array([2.0])}

        with pytest.raises(ValueError, match="input counts differ"):
            _map_inputs_for_model2(inputs, ["in1", "in2"], ["x"])


class TestCompareOutputs:
    """Test _compare_outputs function."""

    @pytest.mark.parametrize(
        ("outputs1", "outputs2", "output_names1", "output_names2", "should_match"),
        [
            pytest.param(
                {"output": np.array([1.0, 2.0, 3.0])},
                {"output": np.array([1.0, 2.0, 3.0])},
                ["output"],
                ["output"],
                True,
                id="matching_outputs",
            ),
            pytest.param(
                {"output": np.array([1.0, 2.0, 3.0])},
                {"output": np.array([1.0 + 1e-7, 2.0 + 1e-7, 3.0 + 1e-7])},
                ["output"],
                ["output"],
                True,
                id="within_tolerance",
            ),
            pytest.param(
                {"output": np.array([1.0, 2.0, 3.0])},
                {"output": np.array([1.0 + 1e-3, 2.0, 3.0])},
                ["output"],
                ["output"],
                False,
                id="exceeds_tolerance",
            ),
            pytest.param(
                {"out1": np.array([1.0]), "out2": np.array([2.0])},
                {"out1": np.array([1.0]), "out2": np.array([2.0])},
                ["out1", "out2"],
                ["out1", "out2"],
                True,
                id="multiple_outputs",
            ),
        ],
    )
    def test_returns_match_status_and_mismatches(
        self, outputs1, outputs2, output_names1, output_names2, should_match
    ):
        """Test comparing outputs with various scenarios."""
        match, max_diff, mismatches = _compare_outputs(
            0,
            outputs1,
            outputs2,
            output_names1,
            output_names2,
            rtol=1e-5,
            atol=1e-6,
        )
        assert match is should_match
        if should_match:
            assert len(mismatches) == 0
        else:
            assert len(mismatches) > 0 or max_diff > 0.0

    def test_missing_output(self):
        """Test error when output is missing from one model."""
        outputs1 = {"output1": np.array([1.0, 2.0])}
        outputs2: dict[str, Any] = {}  # Missing output2
        output_names1 = ["output1"]
        output_names2 = ["output2"]
        match, _, mismatches = _compare_outputs(
            0, outputs1, outputs2, output_names1, output_names2, rtol=1e-5, atol=1e-6
        )
        assert match is False
        assert len(mismatches) > 0

    @pytest.mark.parametrize(
        ("output_names1", "output_names2"),
        [
            pytest.param(["out1", "out2"], ["out1"], id="second_model_missing_output"),
            pytest.param(["out1"], ["out1", "out2"], id="first_model_missing_output"),
        ],
    )
    def test_rejects_different_output_counts(self, output_names1, output_names2):
        """Treat a missing declared output as a validation failure."""
        outputs = {"out1": np.array([1.0]), "out2": np.array([2.0])}

        match, max_diff, mismatches = _compare_outputs(
            0,
            outputs,
            outputs,
            output_names1,
            output_names2,
            rtol=1e-5,
            atol=1e-6,
        )

        assert match is False
        assert max_diff == 0.0
        assert mismatches == [
            f"Test 0: Output counts differ ({len(output_names1)} vs {len(output_names2)})"
        ]

    def test_one_output_differs(self):
        """Test when one output differs among multiple."""
        outputs1 = {"out1": np.array([1.0]), "out2": np.array([2.0])}
        outputs2 = {"out1": np.array([1.0]), "out2": np.array([2.5])}
        output_names1 = ["out1", "out2"]
        output_names2 = ["out1", "out2"]
        match, max_diff, mismatches = _compare_outputs(
            0, outputs1, outputs2, output_names1, output_names2, rtol=1e-5, atol=1e-6
        )
        assert match is False
        assert max_diff > 0.0
        assert len(mismatches) == 1


class TestGenerateTestInputs:
    """Test _generate_test_inputs function."""

    def test_with_bounds(self, tmp_path):
        """Test generating inputs with bounds."""
        # Create a simple model with 1D input
        X = create_tensor_value_info("X", "float32", [3])
        Y = create_tensor_value_info("Y", "float32", [3])
        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([relu], [X], [Y])
        model_path = tmp_path / "model.onnx"
        save(model, str(model_path))

        bounds = ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        result = _generate_test_inputs(str(model_path), bounds, num_samples=2, seed=0)
        assert len(result) == 2
        assert all("X" in r for r in result)

    def test_without_bounds(self, tmp_path):
        """Test generating random inputs without bounds."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])
        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([relu], [X], [Y])
        model_path = tmp_path / "model.onnx"
        save(model, str(model_path))

        result = _generate_test_inputs(str(model_path), None, num_samples=2, seed=0)
        assert len(result) == 2
        assert all("input" in r or len(r) > 0 for r in result)

    def test_bounds_reject_multiple_runtime_inputs(self, tmp_path):
        """A single bounds pair cannot be guessed across multiple inputs."""
        x = create_tensor_value_info("X", "float32", [2])
        z = create_tensor_value_info("Z", "float32", [2])
        y = create_tensor_value_info("Y", "float32", [2])
        add = helper.make_node("Add", inputs=["X", "Z"], outputs=["Y"])
        model = create_minimal_onnx_model([add], [x, z], [y])
        model_path = tmp_path / "multi_input.onnx"
        save(model, str(model_path))

        with pytest.raises(ValueError, match="exactly one runtime input"):
            _generate_test_inputs(
                str(model_path),
                ([0.0, 0.0], [1.0, 1.0]),
                num_samples=1,
                seed=0,
            )

    def test_bounds_reject_inexact_onnx_dtype(self, tmp_path):
        """Bounds cannot turn BF16 into an invalid float32 runtime feed."""
        x = helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [2])
        y = helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [2])
        identity = helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([identity], [x], [y])
        model_path = tmp_path / "bfloat16.onnx"
        save(model, str(model_path))

        with pytest.raises(ValueError, match="unsupported ONNX tensor type 16"):
            _generate_test_inputs(
                str(model_path),
                ([0.0, 0.0], [1.0, 1.0]),
                num_samples=1,
                seed=0,
            )


class TestLoadTestInputsFromFile:
    """Test _load_test_inputs_from_file function."""

    @pytest.mark.parametrize(
        ("data", "num_samples", "expected_len"),
        [
            (np.array([1.0, 2.0, 3.0], dtype=np.float32), 5, 1),
            (
                np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
                2,
                2,
            ),
        ],
    )
    def test_from_npy_nd(self, tmp_path, data, num_samples, expected_len):
        """Test loading arrays from .npy files."""
        npy_path = tmp_path / "test.npy"
        np.save(npy_path, data)

        result = _load_test_inputs_from_file(str(npy_path), num_samples=num_samples)

        assert result is not None
        assert len(result) == expected_len
        assert "input" in result[0]
        if data.ndim == 1:
            assert np.array_equal(result[0]["input"], data)
        else:
            for i in range(expected_len):
                assert np.array_equal(result[i]["input"], data[i])
        # [REVIEW] Merged into test_from_npy_nd via parametrize — original: test_from_npy_1d, test_from_npy_2d

    @pytest.mark.parametrize(
        "npz_key",
        [
            pytest.param("inputs", id="with_inputs_key"),
            pytest.param("X", id="with_X_key"),
        ],
    )
    def test_from_npz_with_key(self, tmp_path, npz_key):
        """Test loading from .npz file with different key names."""
        data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        npz_path = tmp_path / "test.npz"
        np.savez(npz_path, **{npz_key: data})

        result = _load_test_inputs_from_file(str(npz_path), num_samples=2)

        assert result is not None
        assert len(result) == 2

    def test_from_npz_no_inputs(self, tmp_path):
        """Test loading from .npz file without expected keys."""
        npz_path = tmp_path / "test.npz"
        np.savez(npz_path, unknown=np.array([1.0, 2.0]))

        with pytest.raises(ValueError, match="must contain an 'inputs' or 'X'"):
            _load_test_inputs_from_file(str(npz_path), num_samples=5)

    def test_unsupported_format(self, tmp_path):
        """Test error with unsupported file format."""
        txt_path = tmp_path / "test.txt"
        txt_path.write_text("test")

        with pytest.raises(ValueError, match="Unsupported test data format"):
            _load_test_inputs_from_file(str(txt_path), num_samples=5)

    def test_nonexistent_file(self):
        """Test error with non-existent file."""
        with pytest.raises(ValueError, match="Failed to load test data"):
            _load_test_inputs_from_file("/nonexistent/path/test.npy", num_samples=5)

    def test_num_samples_limit(self, tmp_path):
        """Test limiting number of loaded samples."""
        data = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32)
        npy_path = tmp_path / "test.npy"
        np.save(npy_path, data)

        result = _load_test_inputs_from_file(str(npy_path), num_samples=2)

        assert result is not None
        assert len(result) == 2


class TestRunOnnxInference:
    """Test run_onnx_inference function."""

    def test_simple_model(self, tmp_path):
        """Test running inference on simple model."""
        X = create_tensor_value_info("X", "float32", [2, 3])
        Y = create_tensor_value_info("Y", "float32", [2, 3])
        relu = helper.make_node("Relu", inputs=["X"], outputs=["Y"])
        model = create_minimal_onnx_model([relu], [X], [Y])
        model_path = tmp_path / "model.onnx"
        save(model, str(model_path))

        inputs = {"input": np.array([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]], dtype=np.float32)}
        result = run_onnx_inference(str(model_path), inputs)
        assert "Y" in result
        assert result["Y"].shape == (2, 3)

    def test_with_explicit_input_name(self, tmp_path):
        """Test inference with explicit input name."""
        X = create_tensor_value_info("data", "float32", [2, 3])
        Y = create_tensor_value_info("output", "float32", [2, 3])
        relu = helper.make_node("Relu", inputs=["data"], outputs=["output"])
        model = create_minimal_onnx_model([relu], [X], [Y])
        model_path = tmp_path / "model.onnx"
        save(model, str(model_path))

        inputs = {"data": np.array([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]], dtype=np.float32)}
        result = run_onnx_inference(str(model_path), inputs)
        assert "output" in result
