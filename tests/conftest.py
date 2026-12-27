"""Pytest configuration and fixtures for slimonnx tests."""

__docformat__ = "restructuredtext"

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def pytest_addoption(parser: pytest.Parser) -> None:
    """Export statistics only on request, leaving generated models private."""
    parser.addoption("--slimonnx-report-dir", type=Path, help="Fresh external stats directory")


@pytest.fixture(scope="session")
def baselines_dir() -> Path:
    """Look up committed goldens without modifying the repository."""
    return Path(__file__).parent / "test_benchmarks/baselines"


@pytest.fixture(scope="session")
def results_dir(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Collect review candidates separately from the optimized networks."""
    chosen = request.config.getoption("--slimonnx-report-dir")
    if chosen is None:
        return tmp_path_factory.mktemp("slimonnx-stats")
    from benchmark_utils import check_destination
    from build_benchmarks import get_benchmarks_root

    output = check_destination(chosen, get_benchmarks_root())
    output.mkdir(mode=0o700, parents=True)
    return output
