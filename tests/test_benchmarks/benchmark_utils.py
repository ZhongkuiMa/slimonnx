"""Benchmark file discovery and path manipulation utilities."""

__docformat__ = "restructuredtext"

import csv
import os
from pathlib import Path

from build_benchmarks import corpus_member


def read_instances_csv(benchmark_path: Path) -> list[tuple[str, str, str]]:
    """Read a single-model corpus, retaining the first physical row without a header."""
    instances_csv = corpus_member(benchmark_path, "instances.csv")
    if not instances_csv.is_file():
        return []
    instances = []
    with instances_csv.open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.reader(stream)):
            if not row or not any(part.strip() for part in row):
                continue
            model = row[0].strip()
            if not number and model.lower() in {
                "model",
                "model_path",
                "onnx",
                "onnx_path",
                "network",
            }:
                continue
            if len(row) < 2:
                raise ValueError(f"missing property in {instances_csv} row {number}")
            prop = row[1].strip()
            corpus_member(benchmark_path, model)
            corpus_member(benchmark_path, prop)
            instances.append((model, prop, row[2].strip() if len(row) >= 3 else "300"))
    return instances


def find_benchmarks(base_dir: str) -> list[Path]:
    """Find all benchmark directories containing instances.csv.

    :param base_dir: Root directory containing benchmark subdirectories.

    :return: List of benchmark directory paths
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        return []

    return [
        entry
        for entry in sorted(base_path.iterdir())
        if entry.is_dir() and not entry.name.startswith(".") and (entry / "instances.csv").exists()
    ]


def find_models(benchmarks: list[Path], max_per_benchmark: int = 20) -> list[Path]:
    """Find ONNX model files from benchmark directories.

    :param benchmarks: List of benchmark directory paths.

    :param max_per_benchmark: Maximum models per benchmark.

    :return: List of ONNX model file paths
    """
    models = []
    for benchmark in benchmarks:
        instances = read_instances_csv(benchmark)
        seen = set()

        for model_path, _, _ in instances:
            if model_path in seen:
                continue

            full_path = benchmark / model_path
            if full_path.exists():
                models.append(full_path)
                seen.add(model_path)

                if len(seen) >= max_per_benchmark:
                    break

    return sorted(models)


def find_vnnlib_files(benchmarks: list[Path]) -> list[Path]:
    """Find VNNLib property files from benchmark directories.

    :param benchmarks: List of benchmark directory paths.

    :return: List of VNNLib file paths
    """
    vnnlib_files = []
    seen = set()

    for benchmark in benchmarks:
        instances = read_instances_csv(benchmark)

        for _, vnnlib_path, _ in instances:
            if vnnlib_path in seen:
                continue

            full_path = benchmark / vnnlib_path
            if full_path.exists():
                vnnlib_files.append(full_path)
                seen.add(vnnlib_path)

    return sorted(vnnlib_files)


def get_model_benchmark_name(model_path: Path, benchmarks_root: str = "vnncomp_benchmarks") -> str:
    """Extract benchmark name from model path.

    :param model_path: Path to model file.

    :param benchmarks_root: Name of benchmarks root directory.

    :return: Benchmark name
    """
    for category in model_path.parents:
        if (category / "instances.csv").is_file():
            return category.name
    parts = model_path.parts
    try:
        bench_idx = parts.index(benchmarks_root)
        if bench_idx + 1 < len(parts):
            return parts[bench_idx + 1]
    except ValueError:
        pass

    return model_path.parent.name


def get_model_relative_path(model_path: Path, benchmarks_root: Path) -> Path:
    """Keep generated paths inside their destination even for untrusted CSV rows."""
    relative = model_path.relative_to(benchmarks_root)
    if len(relative.parts) < 2 or ".." in relative.parts:
        raise ValueError(f"invalid relative model path: {relative}")
    category = benchmarks_root / relative.parts[0]
    corpus_member(category, str(Path(*relative.parts[1:])))
    return relative


def model_key(model_path: Path, benchmarks_root: Path) -> Path:
    """Keep the category and nested directories below an optional onnx folder."""
    relative = get_model_relative_path(model_path, benchmarks_root)
    category, *parts = relative.parts
    if len(parts) > 1 and parts[0] == "onnx":
        parts.pop(0)
    return Path(category, *parts)


def report_key(model_path: Path) -> Path:
    """Use the same category and nested directories for candidates and reviewed reports."""
    category = get_benchmark_dir(model_path)
    return model_key(model_path, category.parent).with_suffix(".json")


def get_model_data_path(
    model_path: Path, benchmarks_root: Path, *, data_root: Path | None = None
) -> Path:
    """Resolve a generated fixture or a read-only legacy input."""
    key = model_key(model_path, benchmarks_root).with_suffix(".npz")
    configured = os.environ.get("SLIMONNX_TEST_DATA_ROOT")
    if data_root is None and not configured:
        return Path(__file__).parents[1] / "data" / key.parts[0] / key.name
    root = (data_root or Path(str(configured))).expanduser().resolve()
    candidate = root / key
    if not candidate.resolve().is_relative_to(root):
        raise ValueError(f"test input escapes its root: {candidate}")
    if data_root is None and not candidate.is_file():
        raise FileNotFoundError(f"missing configured fixture: {candidate}")
    return candidate


def check_destination(path: Path, corpus: Path) -> Path:
    """Require a new location outside all input and source directories."""
    chosen = path.expanduser()
    if chosen.exists(follow_symlinks=False):
        raise FileExistsError(chosen)
    output = chosen.resolve()
    checkout = Path(__file__).resolve().parents[2]
    if any((parent / ".git").exists() for parent in output.parents):
        raise ValueError(f"output overlaps a checkout: {output}")
    for protected in (checkout, corpus.resolve()):
        if output.is_relative_to(protected) or any(
            protected.exists() and part.exists() and part.samefile(protected)
            for part in output.parents
        ):
            raise ValueError(f"output overlaps a protected directory: {protected}")
    return output


def get_benchmark_dir(onnx_path: str | Path, benchmarks_dir: str = "vnncomp_benchmarks") -> Path:
    """Find the benchmark root directory for a given ONNX file.

    Searches upward from the ONNX file path to find the benchmark directory
    that contains instances.csv.

    :param onnx_path: Path to ONNX model file.

    :param benchmarks_dir: Root benchmarks directory name.

    :return: Path to benchmark directory
    :raises FileNotFoundError: If benchmark directory cannot be found.

    """
    current = Path(onnx_path).parent

    max_depth = 5
    for _ in range(max_depth):
        if (current / "instances.csv").exists():
            return current
        if current.parent == current:
            break
        current = current.parent

    current = Path(onnx_path)
    for parent in current.parents:
        if parent.name == benchmarks_dir and parent.parent.name != benchmarks_dir:
            rel = Path(onnx_path).relative_to(parent)
            if rel.parts:
                benchmark_subdir = parent / rel.parts[0]
                if (benchmark_subdir / "instances.csv").exists():
                    return benchmark_subdir

    raise FileNotFoundError(
        f"Could not find benchmark directory with instances.csv for {onnx_path}"
    )


def find_benchmark_folders(base_dir: str) -> list[str]:
    """Find all benchmark directories (backward compatibility alias).

    :param base_dir: Root directory containing benchmark subdirectories.

    :return: List of benchmark directory paths as strings
    """
    return [str(b) for b in find_benchmarks(base_dir)]


def find_onnx_files_from_instances(benchmark_dirs: list[str], num_limit: int = 20) -> list[str]:
    """Find ONNX files from instances.csv (backward compatibility alias).

    :param benchmark_dirs: List of benchmark directory paths as strings.

    :param num_limit: Maximum ONNX files per benchmark directory.

    :return: List of ONNX file paths as strings
    """
    benchmarks = [Path(d) for d in benchmark_dirs]
    models = find_models(benchmarks, num_limit)
    return [str(m) for m in models]


def find_vnnlib_files_from_instances(benchmark_dirs: list[str]) -> list[str]:
    """Find VNNLib files from instances.csv (backward compatibility alias).

    :param benchmark_dirs: List of benchmark directory paths as strings.

    :return: List of VNNLib file paths as strings
    """
    benchmarks = [Path(d) for d in benchmark_dirs]
    vnnlib_files = find_vnnlib_files(benchmarks)
    return [str(v) for v in vnnlib_files]


def get_benchmark_name(onnx_path: str, benchmarks_dir: str = "vnncomp_benchmarks") -> str:
    """Extract benchmark name from ONNX file path (backward compatibility alias).

    :param onnx_path: Path to ONNX model file.

    :param benchmarks_dir: Root benchmarks directory name.

    :return: Benchmark name (subdirectory name)
    """
    return get_model_benchmark_name(Path(onnx_path), benchmarks_dir)
