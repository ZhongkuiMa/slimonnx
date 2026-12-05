"""Extended Conv-simplification tests.

Covers scenarios not in ``test_conv_simplification.py``: multi-conv chains,
list/5D shapes, batch edge cases. Duplicates of tests in the canonical file
were removed.
"""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import numpy as np
import pytest

from slimonnx.optimize_onnx._conv import (
    _can_simplify_conv,
)

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCanSimplifyConvAdditional:
    """Edge cases for _can_simplify_conv not covered in test_conv_simplification."""

    def test_can_simplify_large_batch(self):
        """Conv with a large batch dimension is still simplifiable."""
        weight = np.ones((32, 16, 1, 1), dtype=np.float32)
        result = _can_simplify_conv(
            weight,
            pre_output_shape=[128, 16, 1, 1],
            pads=[0, 0, 0, 0],
            strides=[1, 1],
            dilations=[1, 1],
            group=1,
            auto_pad="NOTSET",
        )
        assert result is True

    @pytest.mark.parametrize(("h", "w"), [(1, 1), (2, 2), (5, 10), (10, 5)])
    def test_can_simplify_various_input_shapes(self, h, w):
        """Simplifiable across various spatial shapes when kernel matches."""
        weight = np.ones((16, 3, h, w), dtype=np.float32)
        result = _can_simplify_conv(
            weight,
            pre_output_shape=[1, 3, h, w],
            pads=[0, 0, 0, 0],
            strides=[1, 1],
            dilations=[1, 1],
            group=1,
            auto_pad="NOTSET",
        )
        assert result is True
