"""ONNX version conversion utilities."""

__docformat__ = "restructuredtext"
__all__ = ["convert_model_version", "load_and_preprocess"]

import warnings
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

import onnx
from onnx import ModelProto, version_converter

from slimonnx import _utils as utils
from slimonnx._constants import OPSET_RUNTIME, OPSET_SHAPEONNX

# Recommended opset range based on shapeonnx compatibility testing
RECOMMENDED_OPSET = 20
MIN_TESTED_OPSET = OPSET_RUNTIME
MAX_TESTED_OPSET = OPSET_SHAPEONNX

# Producer-tag version embedded in optimized ModelProto.producer_name /
# doc_string. Pulled from package metadata so it stays in sync with the
# pyproject version automatically. Falls back to a static tag for source-tree
# imports without an installed distribution.
try:
    _SLIMONNX_VERSION = _pkg_version("slimonnx")
except PackageNotFoundError:  # pragma: no cover - source-tree fallback
    _SLIMONNX_VERSION = "0.0.0+unknown"


def convert_model_version(
    model: ModelProto,
    target_opset: int = RECOMMENDED_OPSET,
    warn_on_diff: bool = True,
) -> ModelProto:
    """Convert ONNX model to specified opset version.

    :param model: Input ONNX model.

    :param target_opset: Target opset version.

    :param warn_on_diff: Warn if target differs from recommended.

    :return: Converted model (IR version set automatically by ONNX).

    :raises ValueError: If the model has no default-domain opset import.
    :raises onnx.version_converter.ConvertError: If ONNX cannot perform the conversion.
    """
    default_opsets = [
        opset for opset in model.opset_import if opset.domain == onnx.defs.ONNX_DOMAIN
    ]
    if len(default_opsets) != 1:
        raise ValueError(
            f"Model must have exactly one default-domain ONNX opset import, "
            f"got {len(default_opsets)}"
        )
    default_opset = default_opsets[0]
    current_opset = default_opset.version

    # Warn if target_opset is outside recommended range
    if warn_on_diff and not (MIN_TESTED_OPSET <= target_opset <= MAX_TESTED_OPSET):
        warnings.warn(
            f"Target opset {target_opset} is outside tested range "
            f"[{MIN_TESTED_OPSET}, {MAX_TESTED_OPSET}]. "
            f"Recommended opset is {RECOMMENDED_OPSET} for maximum compatibility.",
            UserWarning,
            stacklevel=2,
        )

    # Convert if different
    if current_opset != target_opset:
        conversion_model = ModelProto()
        conversion_model.CopyFrom(model)
        imports = list(conversion_model.opset_import)
        conversion_model.ClearField("opset_import")
        conversion_model.opset_import.extend(
            [default_opset, *(opset for opset in imports if opset.domain != onnx.defs.ONNX_DOMAIN)]
        )
        custom_imports = [
            (opset.domain, opset.version)
            for opset in imports
            if opset.domain != onnx.defs.ONNX_DOMAIN
        ]
        model = version_converter.convert_version(conversion_model, target_opset)
        converted_default = next(
            (opset for opset in model.opset_import if opset.domain == onnx.defs.ONNX_DOMAIN),
            None,
        )
        converted_custom = [
            (opset.domain, opset.version)
            for opset in model.opset_import
            if opset.domain != onnx.defs.ONNX_DOMAIN
        ]
        if converted_default is None or converted_default.version != target_opset:
            raise RuntimeError(f"ONNX conversion did not produce target opset {target_opset}")
        if converted_custom != custom_imports:
            raise RuntimeError("ONNX conversion changed custom-domain opset imports")

    return model


def load_and_preprocess(
    onnx_path: str,
    target_opset: int | None = None,
    infer_shapes: bool = True,
    check_model: bool = True,
    clear_docstrings: bool = True,
    mark_slimonnx: bool = True,
) -> ModelProto:
    """Load ONNX model and preprocess for SlimONNX.

    Preprocessing steps:
    1. Load model from file
    2. Validate with ONNX checker (if enabled)
    3. Convert to target opset version (if specified)
    4. Run shape inference (if enabled)
    5. Clear node docstrings (if enabled)
    6. Mark as processed by SlimONNX (if enabled)

    :param onnx_path: Path to ONNX file.

    :param target_opset: Target opset version (None = keep original).

    :param infer_shapes: Whether to run shape inference.

    :param check_model: Whether to validate model with onnx.checker.

    :param clear_docstrings: Whether to clear node docstrings.

    :param mark_slimonnx: Whether to mark model as processed by SlimONNX.

    :return: Preprocessed model
    """
    model = onnx.load(onnx_path)

    # Check model validity
    if check_model:
        try:
            onnx.checker.check_model(model)
        except (onnx.checker.ValidationError, ValueError, AttributeError, TypeError) as error:
            raise ValueError(f"Invalid ONNX model: {error}") from error

    # Convert opset version if requested
    if target_opset is not None:
        model = convert_model_version(model, target_opset=target_opset)

    # Infer shapes if requested
    if infer_shapes:
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except (
            onnx.shape_inference.InferenceError,
            ValueError,
            RuntimeError,
            AttributeError,
        ) as error:
            warnings.warn(f"Shape inference failed: {error}", UserWarning, stacklevel=2)

    # Clear docstrings
    if clear_docstrings:
        model = utils.clear_onnx_docstring(model)

    # Mark as SlimONNX processed
    if mark_slimonnx:
        model.producer_name = f"SlimONNX-{_SLIMONNX_VERSION}"
        model.doc_string = f"Processed by SlimONNX v{_SLIMONNX_VERSION}"

    return model
