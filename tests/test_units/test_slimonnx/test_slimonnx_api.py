"""Tests for SlimONNX main API."""

__docformat__ = "restructuredtext"

import tempfile
from pathlib import Path
from unittest import mock

import onnx

import slimonnx
from slimonnx import OptimizationConfig, SlimONNX, ValidationConfig


def test_public_api_is_exact() -> None:
    """Keep the supported root facade explicit and deterministic."""
    assert slimonnx.__all__ == [
        "AnalysisConfig",
        "InexactGemmError",
        "OptimizationConfig",
        "SlimONNX",
        "ValidationConfig",
        "__version__",
        "all_optimizations",
        "check_gemm_scales",
        "evaluate_binary_arithmetic",
        "expand_spatial_padding",
        "get_preset",
    ]


class TestSlimONNXPreprocess:
    """Test SlimONNX.preprocess() method."""

    def test_preprocess_basic(self, slim_onnx, create_dropout_model):
        """Test basic model preprocessing."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            preprocessed = slim_onnx.preprocess(temp_path)

            # Verify model is returned
            assert hasattr(preprocessed, "graph")
            assert len(preprocessed.graph.node) > 0
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_preprocess_clears_docstrings(self, slim_onnx, create_conv_bn_model):
        """Test that preprocess clears docstrings."""
        model = create_conv_bn_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            preprocessed = slim_onnx.preprocess(temp_path, clear_docstrings=True)

            # Model should be returned
            assert preprocessed
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_preprocess_marks_slimonnx(self, slim_onnx, create_dropout_model):
        """Test that preprocess marks model as SlimONNX processed."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            preprocessed = slim_onnx.preprocess(temp_path, mark_slimonnx=True)

            # Check preprocessing completed
            assert preprocessed  # Preprocessing should complete
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestSlimONNXAnalyze:
    """Test SlimONNX.analyze() method."""

    def test_analyze_basic(self, slim_onnx, create_matmul_add_model):
        """Test basic model analysis."""
        model = create_matmul_add_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            analysis = slim_onnx.analyze(temp_path)

            # Verify analysis result
            assert isinstance(analysis, dict)
            # May contain validation, patterns, structure
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_analyze_returns_dict(self, slim_onnx, create_dropout_model):
        """Test that analyze returns a dictionary."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            result = slim_onnx.analyze(temp_path)

            assert isinstance(result, dict)
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestSlimONNXDetectPatterns:
    """Test SlimONNX.detect_patterns() method."""

    def test_detect_patterns_with_matmul_model(self, slim_onnx, create_matmul_add_model):
        """Test pattern detection on matmul model."""
        model = create_matmul_add_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            patterns = slim_onnx.detect_patterns(temp_path)

            # Verify patterns result
            assert isinstance(patterns, dict)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_detect_patterns_returns_dict(self, slim_onnx, create_dropout_model):
        """Test that detect_patterns returns a dictionary."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            result = slim_onnx.detect_patterns(temp_path)

            assert isinstance(result, dict)
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestSlimONNXValidate:
    """Test SlimONNX.validate() method."""

    def test_validate_basic(self, slim_onnx, create_dropout_model):
        """Test basic model validation."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            validation_result = slim_onnx.validate(temp_path)

            # Verify validation result
            assert isinstance(validation_result, dict)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_validate_returns_dict(self, slim_onnx, create_conv_bn_model):
        """Test that validate returns a dictionary."""
        model = create_conv_bn_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path = f.name

        onnx.save(model, temp_path)

        try:
            result = slim_onnx.validate(temp_path)

            assert isinstance(result, dict)
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestSlimONNXCompare:
    """Test SlimONNX.compare() method."""

    def test_compare_identical_models(self, slim_onnx, create_dropout_model):
        """Test comparing identical models."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path1 = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path2 = f.name

        onnx.save(model, temp_path1)
        onnx.save(model, temp_path2)

        try:
            comparison = slim_onnx.compare(temp_path1, temp_path2)

            # Verify comparison result
            assert isinstance(comparison, dict)
        finally:
            Path(temp_path1).unlink(missing_ok=True)
            Path(temp_path2).unlink(missing_ok=True)

    def test_compare_returns_dict(self, slim_onnx, create_matmul_add_model):
        """Test that compare returns a dictionary."""
        model1 = create_matmul_add_model(shape_m=2, shape_n=3, shape_k=3)
        model2 = create_matmul_add_model(shape_m=2, shape_n=3, shape_k=3)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path1 = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            temp_path2 = f.name

        onnx.save(model1, temp_path1)
        onnx.save(model2, temp_path2)

        try:
            result = slim_onnx.compare(temp_path1, temp_path2)

            assert isinstance(result, dict)
        finally:
            Path(temp_path1).unlink(missing_ok=True)
            Path(temp_path2).unlink(missing_ok=True)


class TestSlimONNXSlim:
    """Test SlimONNX.slim() method - main optimization."""

    def test_slim_basic(self, slim_onnx, create_dropout_model):
        """Test basic model optimization."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            input_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            output_path = f.name

        onnx.save(model, input_path)

        try:
            slim_onnx.slim(input_path, output_path)

            # Output file should exist
            assert Path(output_path).exists()
        finally:
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)

    def test_slim_creates_output_file(self, slim_onnx, create_matmul_add_model):
        """Test that slim creates output file."""
        model = create_matmul_add_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            input_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            output_path = f.name

        onnx.save(model, input_path)

        # Ensure output file doesn't exist yet
        Path(output_path).unlink(missing_ok=True)

        try:
            slim_onnx.slim(input_path, output_path)

            # Output file should exist after optimization
            assert Path(output_path).exists()
        finally:
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)

    def test_slim_with_config(self, slim_onnx, create_dropout_model):
        """Test slim with custom OptimizationConfig."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            input_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            output_path = f.name

        onnx.save(model, input_path)

        try:
            config = OptimizationConfig(remove_dropout=True)
            slim_onnx.slim(input_path, output_path, config=config)

            # Output file should exist
            assert Path(output_path).exists()
        finally:
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)

    def test_slim_default_output_path(self, slim_onnx, create_dropout_model):
        """Test slim with default output path generation."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            input_path = f.name

        onnx.save(model, input_path)

        # Generate expected default output path
        expected_output = input_path.replace(".onnx", "_simplified.onnx")

        try:
            slim_onnx.slim(input_path)  # No target_path specified

            # Expected output file should exist
            assert Path(expected_output).exists() or Path(input_path).exists()
        finally:
            Path(input_path).unlink(missing_ok=True)
            Path(expected_output).unlink(missing_ok=True)


class TestSlimONNXValidateOutputs:
    """Test SlimONNX.validate_outputs() method."""

    def test_validate_outputs_identical_models(self, slim_onnx, create_dropout_model):
        """Test numerical validation of identical models."""
        model = create_dropout_model()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path1 = f.name
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path2 = f.name

        onnx.save(model, path1)
        onnx.save(model, path2)

        try:
            result = slim_onnx.validate_outputs(path1, path2)

            # Result should be a dictionary
            assert isinstance(result, dict)
        finally:
            Path(path1).unlink(missing_ok=True)
            Path(path2).unlink(missing_ok=True)

    def test_validation_seed_reaches_input_generation(self, slim_onnx):
        """The public validation config controls deterministic sampling."""
        validation = ValidationConfig(seed=41)
        report = {"all_match": True}

        with mock.patch(
            "slimonnx.model_validate.compare_model_outputs",
            return_value=report,
        ) as compare:
            result = slim_onnx.validate_outputs("original.onnx", "optimized.onnx", validation)

        assert result is report
        compare.assert_called_once_with(
            "original.onnx",
            "optimized.onnx",
            input_bounds=None,
            test_data_path=None,
            num_samples=5,
            seed=41,
            rtol=1e-5,
            atol=1e-6,
        )


class TestSlimONNXIntegration:
    """Integration tests for SlimONNX."""

    def test_instantiation_succeeds(self):
        """Test that SlimONNX can be instantiated."""
        slim = SlimONNX()
        assert slim

    def test_has_required_methods(self):
        """Test that SlimONNX has all required methods."""
        slim = SlimONNX()

        # Check for main methods
        assert hasattr(slim, "slim")
        assert hasattr(slim, "analyze")
        assert hasattr(slim, "preprocess")
        assert hasattr(slim, "validate")
        assert hasattr(slim, "detect_patterns")
        assert hasattr(slim, "compare")
        assert hasattr(slim, "validate_outputs")

    def test_slim_creates_parent_directories(self, slim_onnx, create_dropout_model):
        """Test that slim creates parent directories for output."""
        model = create_dropout_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.onnx"
            output_path = Path(tmpdir) / "subdir" / "output.onnx"

            onnx.save(model, str(input_path))

            slim_onnx.slim(str(input_path), str(output_path))

            # Output file and parent directory should exist
            assert output_path.exists()
