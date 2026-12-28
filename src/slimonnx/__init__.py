"""SlimONNX: ONNX model optimization and simplification.

.. seealso:: ``slimonnx/CONVENTIONS.md`` for code conventions.
"""

__docformat__ = "restructuredtext"

__all__ = [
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

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from slimonnx._configs import AnalysisConfig, OptimizationConfig, ValidationConfig
from slimonnx._presets import all_optimizations, get_preset
from slimonnx._slimonnx import SlimONNX
from slimonnx.optimize_onnx._cst_op import evaluate_binary_arithmetic
from slimonnx.optimize_onnx._gemm import InexactGemmError, check_gemm_scales
from slimonnx.optimize_onnx._padding import expand_spatial_padding
from slimonnx.preprocess._version_converter import _SLIMONNX_VERSION

# Single source of truth: package metadata from pyproject.toml. Fall back to
# the producer-tag version embedded by version_converter when the package is
# imported from a source tree without an installed distribution (e.g. editable
# install via sys.path manipulation without setuptools metadata).
try:
    __version__ = _pkg_version("slimonnx")
except PackageNotFoundError:  # pragma: no cover - source-tree fallback
    __version__ = _SLIMONNX_VERSION
