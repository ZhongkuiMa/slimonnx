"""Build reference data in a new external directory from a read-only expanded corpus."""

__docformat__ = "restructuredtext"

import argparse
import shlex
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
from benchmark_utils import (
    check_destination,
    find_benchmarks,
    get_model_data_path,
    read_instances_csv,
)
from build_benchmarks import corpus_member, get_benchmarks_root


def get_models_and_vnnlibs(benchmark_dir: Path, max_models: int = 20) -> list[tuple[Path, Path]]:
    """Select the first declared property for each model."""
    first = {}
    for model, prop, _ in read_instances_csv(benchmark_dir):
        first.setdefault(model, prop)
    return [
        (corpus_member(benchmark_dir, model), corpus_member(benchmark_dir, first[model]))
        for model in list(first)[:max_models]
    ]


def _get_model_input_info(onnx_path: Path) -> tuple[str, list[int]] | None:
    """Get model input name and expected shape.

    :param onnx_path: Path to ONNX model.

    :return: Tuple of (input_name, expected_shape) or None if invalid
    """
    model = onnx.load(str(onnx_path))
    input_names = [
        inp.name
        for inp in model.graph.input
        if not any(init.name == inp.name for init in model.graph.initializer)
    ]

    if not input_names:
        return None

    input_name = input_names[0]
    input_tensor = next((inp for inp in model.graph.input if inp.name == input_name), None)

    if not input_tensor:
        return None

    expected_shape = [
        dim.dim_value if dim.dim_value > 0 else 1 for dim in input_tensor.type.tensor_type.shape.dim
    ]

    return input_name, expected_shape


def _process_bounds(
    npz_files: list[Path],
    session: ort.InferenceSession,
    input_name: str,
    expected_shape: list[int],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Process VNNLib bounds and generate inputs/outputs.

    :param npz_files: List of npz files to process.

    :param session: ONNX Runtime session.

    :param input_name: Model input name.

    :param expected_shape: Expected input shape.

    :return: Tuple of (lower_inputs, lower_outputs, upper_inputs, upper_outputs)
    """
    lower_inputs = []
    lower_outputs = []
    upper_inputs = []
    upper_outputs = []

    for npz_file in npz_files[:2]:  # Limit to 2 sub-properties
        data = np.load(npz_file)
        if "input" not in data:
            continue

        input_bounds = data["input"]
        if input_bounds.ndim != 2 or input_bounds.shape[1] != 2:
            continue

        # Lower bounds
        try:
            input_array = input_bounds[:, 0].astype(np.float32).reshape(expected_shape)
            output = session.run(None, {input_name: input_array})
            lower_inputs.append(input_array)
            lower_outputs.append(output[0])
        except ValueError, RuntimeError, KeyError:
            pass

        # Upper bounds
        try:
            input_array = input_bounds[:, 1].astype(np.float32).reshape(expected_shape)
            output = session.run(None, {input_name: input_array})
            upper_inputs.append(input_array)
            upper_outputs.append(output[0])
        except ValueError, RuntimeError, KeyError:
            pass

    return lower_inputs, lower_outputs, upper_inputs, upper_outputs


def generate_data_from_vnnlib(
    onnx_path: Path,
    vnnlib_path: Path,
    output_dir: Path,
) -> bool:
    """Generate test data from ONNX model and VNNLib file.

    :param onnx_path: Path to ONNX model.

    :param vnnlib_path: Path to VNNLib file.

    :param output_dir: Output directory for .npz file.

    :return: True if successful, False otherwise
    """
    try:
        # Load model and get input info
        input_info = _get_model_input_info(onnx_path)
        if not input_info:
            return False

        input_name, expected_shape = input_info

        # Convert VNNLib to numpy using torchvnnlib
        from torchvnnlib import TorchVNNLIB

        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".properties-") as tmpdir:
            converter = TorchVNNLIB(verbose=False, detect_fast_type=True, output_format="numpy")
            properties = Path(tmpdir) / "properties"
            converter.convert(str(vnnlib_path), str(properties))

            npz_files = sorted(properties.rglob("*.npz"))
            if not npz_files:
                return False

            # Create ONNX Runtime session
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            # Process VNNLib bounds
            lower_inputs, lower_outputs, upper_inputs, upper_outputs = _process_bounds(
                npz_files, session, input_name, expected_shape
            )

            if not lower_inputs and not upper_inputs:
                return False

            # Save results
            vnnlib_name = vnnlib_path.stem
            results: dict[str, dict[str, dict[str, list]]] = {vnnlib_name: {}}

            if lower_inputs:
                results[vnnlib_name]["lower"] = {
                    "inputs": lower_inputs,
                    "outputs": lower_outputs,
                }

            if upper_inputs:
                results[vnnlib_name]["upper"] = {
                    "inputs": upper_inputs,
                    "outputs": upper_outputs,
                }

            output_file = output_dir / f"{onnx_path.stem}.npz"
            with output_file.open("xb") as stream:
                np.savez_compressed(stream, **cast(dict[str, Any], results))

            return True

    except (OSError, ValueError, RuntimeError, AttributeError, KeyError) as e:
        print(f"  Error processing {onnx_path.name}: {e}")
        return False


def build_test_data(
    benchmarks_root: Path | None, output_dir: Path, max_per_benchmark: int = 20
) -> int:
    """Publish only a complete fixture set, retaining the first property per model."""
    if max_per_benchmark < 1:
        raise ValueError("max-per-benchmark must be positive")
    corpus = get_benchmarks_root(benchmarks_root, required=True)
    output = check_destination(output_dir, corpus)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".slimonnx-data-") as temp:
        stage = Path(temp) / "generated"
        stage.mkdir(mode=0o700)
        for category in find_benchmarks(str(corpus)):
            for model, prop in get_models_and_vnnlibs(category, max_per_benchmark):
                dest = get_model_data_path(model, corpus, data_root=stage)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists(follow_symlinks=False):
                    raise ValueError(f"duplicate fixture output for {model}")
                if not generate_data_from_vnnlib(model, prop, dest.parent) or not dest.is_file():
                    raise ValueError(f"could not generate test data for {model}")
                count += 1
        if not count:
            raise ValueError(f"no models found in {corpus}")
        if output.exists(follow_symlinks=False):
            raise FileExistsError(output)
        stage.rename(output)
    return count


def main() -> None:
    """Generate optional test data and print the corresponding reader setting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-per-benchmark", type=int, default=20)
    args = parser.parse_args()
    try:
        count = build_test_data(args.benchmarks_root, args.output_dir, args.max_per_benchmark)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Generated {count} model fixtures")
    print(
        f"export SLIMONNX_TEST_DATA_ROOT={shlex.quote(str(args.output_dir.expanduser().resolve()))}"
    )


if __name__ == "__main__":
    main()
