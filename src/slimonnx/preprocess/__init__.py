"""ONNX model preprocessing utilities."""

__docformat__ = "restructuredtext"
__all__ = [
    "MAX_TESTED_OPSET",
    "RECOMMENDED_OPSET",
    "convert_model_version",
    "load_and_preprocess",
]

from slimonnx.preprocess._version_converter import (
    MAX_TESTED_OPSET,
    RECOMMENDED_OPSET,
    convert_model_version,
    load_and_preprocess,
)
