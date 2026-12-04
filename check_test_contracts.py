"""Check deterministic contracts for portable unit tests."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UNIT_TESTS = ROOT / "tests" / "test_units"
FORBIDDEN_PYTEST_CALLS = frozenset(
    {
        "pytest.skip",
        "pytest.xfail",
        "pytest.mark.skip",
        "pytest.mark.skipif",
        "pytest.mark.xfail",
    }
)


def _qualified_name(node: ast.AST) -> str | None:
    """Return a dotted attribute name when one is statically available."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


class _ContractVisitor(ast.NodeVisitor):
    """Collect silent-pass constructs from one unit-test module."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.in_test = 0
        self.errors: list[str] = []

    def _record(self, node: ast.AST, message: str) -> None:
        relative = self.path.relative_to(ROOT)
        self.errors.append(f"{relative}:{node.lineno}: {message}")

    def visit_Call(self, node: ast.Call) -> None:
        name = _qualified_name(node.func)
        if name in FORBIDDEN_PYTEST_CALLS:
            self._record(node, f"portable unit tests must not call {name}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        is_test = node.name.startswith("test_")
        self.in_test += int(is_test)
        self.generic_visit(node)
        self.in_test -= int(is_test)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Apply the same test-function contract to asynchronous tests."""
        is_test = node.name.startswith("test_")
        self.in_test += int(is_test)
        self.generic_visit(node)
        self.in_test -= int(is_test)

    def visit_Return(self, node: ast.Return) -> None:
        if self.in_test and (
            node.value is None
            or (isinstance(node.value, ast.Constant) and node.value.value is None)
        ):
            self._record(node, "test functions must not return early without a result")
        self.generic_visit(node)


def main() -> int:
    """Check every portable unit-test module and report all violations."""
    errors: list[str] = []
    for path in sorted(UNIT_TESTS.rglob("test_*.py")):
        visitor = _ContractVisitor(path)
        visitor.visit(ast.parse(path.read_text(), filename=str(path)))
        errors.extend(visitor.errors)
    if errors:
        print("Unit-test contract violations:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("unit-test contracts passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
