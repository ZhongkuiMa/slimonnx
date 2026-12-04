---
type: DESCRIPTION
note: "Descriptive. Mirrors current code; update to follow code changes. < functional code."
---

> **This file IS**: the package tree, module relationships, and design decisions for slimonnx. **It is NOT**: conventions or runtime behavior documentation.

# SlimONNX Architecture

ONNX model optimizer using flag-driven optimization passes, pattern detection, and numerical validation.

## Package Tree

```
src/slimonnx/
├── _slimonnx.py           SlimONNX implementation (modify when: changing pipeline orchestration)
├── _configs.py            Frozen dataclasses: OptimizationConfig, ValidationConfig, AnalysisConfig
├── _presets.py            Pre-tuned OptimizationConfig policies
├── _utils.py              Shared ONNX graph helpers (NOT domain logic)
├── preprocess/            Opset version conversion + load pipeline (modify when: supporting new opsets)
│   └── _version_converter.py  Convert between ONNX opset versions + load_and_preprocess()
├── optimize_onnx/         Optimization passes (modify when: adding/changing fusions)
│   ├── _optimize.py       Pipeline orchestrator — dispatches to passes based on config flags
│   ├── _conv.py           Conv-BN fusion variants
│   ├── _bn_conv.py        BN-Conv fusion (reversed order)
│   ├── _depthwise_conv.py Depthwise conv fusion
│   ├── _gemm.py           MatMul+Add -> Gemm fusion
│   ├── _gemm_gemm.py      Consecutive Gemm fusion
│   ├── _relu_relationship.py Exact complementary-ReLU canonicalization
│   ├── _bn_gemm.py        BN-Gemm fusion variants
│   ├── _bn_transpose.py   Transpose-BN-Transpose fusion
│   ├── _mm_add.py         MatMul+Add pattern
│   ├── _reshape.py        Conv-to-Flatten-Gemm simplification
│   ├── _softmax.py        Exact legacy Softmax scaffold canonicalization
│   ├── _cst_op.py         Constant folding
│   ├── _cst2initer.py     Constant nodes to initializers
│   ├── _redundant.py      Remove identity ops (add 0, mul 1, etc.)
│   ├── _dropout.py        Remove dropout nodes
│   ├── _ordering.py       Topological sort
│   ├── _name.py           Node name simplification
│   ├── _constants.py      Op type string constants
│   ├── _onnx_attrs.py     Attribute extraction helpers
│   └── _utils.py          Internal graph manipulation helpers
├── pattern_detect/        Pattern detection (modify when: detecting new fusible patterns)
│   ├── _registry.py       Private pattern registry + public detect_all_patterns implementation
│   ├── _conv_bn.py        Detect Conv-BN / BN-Conv patterns
│   ├── _depthwise_conv.py Detect depthwise conv patterns
│   ├── _gemm_bn.py        Detect Gemm-BN variants
│   ├── _gemm_chains.py    Detect consecutive Gemm
│   ├── _matmul_add.py     Detect MatMul+Add
│   ├── _redundant_ops.py  Detect identity operations
│   ├── _reshape_chains.py Detect consecutive reshapes
│   ├── _reshape_negative_one.py Detect problematic reshape dims
│   ├── _constant_ops.py   Detect constant-foldable subgraphs
│   ├── _dropout.py        Detect dropout nodes
│   ├── _transpose_bn.py   Detect Transpose-BN-Transpose
│   └── _utils.py          Detection helpers
├── model_validate/        Validation (modify when: adding validation checks)
│   ├── _onnx_checker.py   ONNX spec compliance
│   ├── _graph_validator.py Graph structural checks
│   ├── _runtime_validator.py OnnxRuntime inference checks
│   └── _numerical_compare.py Before/after output comparison
└── structure_analysis/    Analysis and reporting
    ├── _analyzer.py       Model structure analysis
    ├── _topology.py       Topology extraction
    └── _reporter.py       JSON report generation
```

## Modification Map

| Intent | Primary Modify | Follow-ups | Avoid | Constraints | Failure Signal |
|--------|---------------|------------|-------|-------------|----------------|
| Add optimization pass | `optimize_onnx/_new.py` | `_configs.py` (add flag), `_optimize.py` (wire flag), `pattern_detect/` (detection), tests | `_slimonnx.py` (orchestration only) | Flag defaults to `False` (enforced) | `pytest tests/test_units/` fails |
| Add preset | `_presets.py` | `tests/test_benchmarks/` | `_configs.py` (presets compose existing flags) | Alphabetical in `PRESET_NAMES` (observed) | Preset test fails |
| Add pattern detector | `pattern_detect/_new.py` | `pattern_detect/_registry.py`, `pattern_detect/__init__.py` | `optimize_onnx/` (detection is separate from execution) | Register privately; export only callable detectors | `detect_all_patterns` misses pattern |
| Add validation check | `model_validate/` | `_slimonnx.py` (wire into pipeline) | `optimize_onnx/` (validation is post-optimization) | - | `pytest tests/test_units/test_validation/` |
| Support new opset | `preprocess/_version_converter.py` | n/a (no separate cleanup module) | `optimize_onnx/` (opset-agnostic passes) | Internal target is enforced | Shape inference fails |

## Dependency Rules

| Rule | Source | Failure |
|------|--------|---------|
| No relative imports | `ruff TID` (enforced) | `ruff check` error |
| `optimize_onnx/` must not import from `pattern_detect/` | (observed) | Circular concern mixing |
| `pattern_detect/` must not import from `optimize_onnx/` | (observed) | Circular concern mixing |
| `model_validate/` runs after optimization only | (enforced in `_slimonnx.py`) | Validates wrong model |
| Internal opset is always 21 | (enforced in pipeline) | shapeonnx shape inference fails |

## Common Mistakes

| Mistake | Detection Signal | Fix |
|---------|-----------------|-----|
| Adding optimization flag but not wiring in `_optimize.py` | Flag has no effect; tests pass but optimization does nothing | Add dispatch in `_optimize.py` |
| Forgetting to re-export from `pattern_detect/__init__.py` | `from slimonnx.pattern_detect import detect_xxx` fails at import | Add to `__init__.py` and `__all__` |
| Mutating model in pattern detection | Detection changes graph state for later passes | Pattern detectors must be read-only; return match info only |

## Conventions

- Every implementation module uses an `_` prefix; public access is through the root or one of the five named capability facades.
- Pattern detectors return lists of matched node groups (not modified graphs)
- All configs are frozen dataclasses (`@dataclass(frozen=True)`)
- `__docformat__ = "restructuredtext"` and `__all__` in every module

## Related Documents

- [README.md](README.md) -- usage and API
- [../ARCHITECTURE.md](../ARCHITECTURE.md) -- POVA system architecture
