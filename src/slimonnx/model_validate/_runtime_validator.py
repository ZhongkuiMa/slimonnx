"""ONNX Runtime validation."""

__docformat__ = "restructuredtext"
__all__ = ["validate_with_onnxruntime"]

import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto


def validate_with_onnxruntime(
    model: ModelProto,
    test_inputs: dict[str, np.ndarray] | None = None,
) -> dict:
    """Validate model with ONNX Runtime.

    :param model: ONNX model.

    :param test_inputs: Optional test inputs for inference.

    :return: Validation result dictionary
    """
    try:
        import onnxruntime as ort
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_state
    except ImportError:
        return {
            "can_load": False,
            "can_infer": False,
            "error": "onnxruntime not installed",
        }

    ort_errors = (
        ort_state.Fail,
        ort_state.InvalidArgument,
        ort_state.NoSuchFile,
        ort_state.NoModel,
        ort_state.EngineError,
        ort_state.RuntimeException,
        ort_state.InvalidProtobuf,
        ort_state.ModelLoaded,
        ort_state.NotImplemented,
        ort_state.InvalidGraph,
        ort_state.EPFail,
    )

    # Try to load model
    tmp_path = None
    try:
        repo = Path(__file__).resolve().parents[3]
        root = os.environ.get("POVA_WORK_ROOT")
        if not root and (repo / ".git").exists() and (repo.parent / ".gitmodules").is_file():
            home = Path(os.environ.get("POVA_SCRATCH_ROOT") or repo.parent.parent / ".pova")
            root = str(home / "work")
        directory = Path(root).expanduser() / "slimonnx" if root else None
        if directory is not None:
            if (
                not directory.is_absolute()
                or directory.resolve() != directory
                or directory.is_relative_to(repo)
            ):
                raise ValueError(f"invalid validation scratch: {directory}")
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name
        onnx.save(model, tmp_path)
        session = ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])

        result: dict[str, Any] = {
            "can_load": True,
            "can_infer": False,
            "error": None,
        }

        # Try inference if test inputs provided
        if test_inputs is not None:
            try:
                outputs = session.run(None, test_inputs)
                result["can_infer"] = True
                result["output_shapes"] = [list(out.shape) for out in outputs]  # pyright: ignore[reportAttributeAccessIssue]
            except (*ort_errors, RuntimeError, ValueError, TypeError) as error:
                result["error"] = f"Inference failed: {error}"

        return result

    except (*ort_errors, OSError, RuntimeError, ValueError) as error:
        return {
            "can_load": False,
            "can_infer": False,
            "error": str(error),
        }
    finally:
        # Clean up temp file
        if tmp_path and Path(tmp_path).exists():
            try:
                Path(tmp_path).unlink()
            except OSError as error:
                warnings.warn(
                    f"Failed to remove temp file {tmp_path}: {error}", UserWarning, stacklevel=2
                )
