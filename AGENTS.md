# AGENTS.md — onnx_egglog

## Project Overview

**onnx_egglog** enhances the ONNX graph optimizer with [egglog](https://github.com/egraphs-good/egglog) v2.0.0, an equality saturation engine written in Rust. Instead of applying fusion and simplification passes sequentially with heuristic ordering (which suffers from the phase ordering problem), onnx_egglog explores all valid rewrites simultaneously and extracts the globally optimal graph via a cost model.

The approach is inspired by [TENSAT](https://github.com/uwplse/tensat), which demonstrated that equality saturation can match or outperform hand-tuned compiler passes for tensor graph optimization.

## Architecture

```
Original ONNX Model
    |
    v
Stage 1: Standard onnx-optimizer (safe elimination passes only)
    |
    v
Stage 2: onnx_egglog (equality saturation via egglog)
    |   1. Encode ONNX graph -> egglog program (full attribute encoding)
    |   2. Load rules.egg (datatypes + rewrite rules + cost model)
    |   3. Run equality saturation
    |   4. Extract cost-optimal graph
    |   5. Post-extraction CSE (restore DAG sharing)
    |   6. Decode egglog output -> ONNX graph (with weight fusion arithmetic)
    |
    v
Optimized ONNX Model -> onnxruntime inference
```

### FFI Path

```
Python (onnx_egglog) -> egglog Python package (PyO3) -> egglog Rust library (v2.0.0)
```

The `egglog` pip package wraps the Rust egglog library via PyO3/maturin. All equality saturation runs natively in Rust with optional parallelism via rayon.

## Directory Structure

```
onnx_eqsat/
├── AGENTS.md              # This file
├── pixi.toml              # Package manager configuration
├── onnx_egglog/           # Python package
│   ├── __init__.py        # Public API: optimize()
│   ├── optimizer.py       # EgglogOptimizer orchestrator
│   ├── graph_encoder.py   # ONNX -> egglog program string
│   ├── graph_decoder.py   # egglog extraction -> ONNX + weight fusion
│   ├── cse.py             # Post-extraction common subexpression elimination
│   ├── sexpr_parser.py    # S-expression parser for egglog output
│   └── rules.egg          # Self-contained rules (datatypes + rewrites + costs)
├── tests/                 # Test suite
├── benchmark/             # MLPerf benchmark harness
└── third_party/           # Git submodules
    ├── onnxruntime/       # microsoft/onnxruntime (reference)
    ├── inference/         # mlcommons/inference (MLPerf models/loadgen)
    └── optimizer/         # onnx/optimizer (standard optimizer)
```

## Key Design Decisions

1. **Full attribute encoding**: ONNX node attributes (kernel_shape, strides, pads, etc.) are encoded as explicit egglog parameters, not opaque IDs. This enables rules that perform arithmetic on attributes (e.g., merging pad amounts in Pad+Conv fusion).

2. **Self-contained rules.egg**: All optimization knowledge (datatype definitions, rewrite rules, cost model) lives in a single `rules.egg` file. No heuristics in Python code — the rewrite rules define the search space and the extraction engine selects the optimal program.

3. **Post-extraction CSE**: egglog's extractor produces trees. A CSE pass deduplicates common subexpressions to restore DAG sharing (critical for models with skip connections like ResNet).

4. **Chain pipeline**: Standard optimizer handles safe structural cleanup (identity elimination, dead code removal). egglog handles fusion optimization (Conv+BN, MatMul+Add->Gemm, etc.) where global search outperforms sequential heuristics.

## Development

```bash
# Install dependencies
pixi install

# Run tests
pixi run test

# Download MLPerf models
pixi run download-models

# Run benchmarks
pixi run benchmark
```

## Benchmark

3-way comparison on MLPerf Inference v6.0 small models (ResNet50, BERT, YOLO v11):

1. **Baseline**: Original model -> ORT (CPU, no optimizations)
2. **Standard**: All onnx-optimizer passes -> ORT (CPU, no optimizations)
3. **Egglog-enhanced**: Stage 1 elimination + egglog fusion -> ORT (CPU, no optimizations)

Target hardware: MacBook M4 Pro 48GB, CPUExecutionProvider only.
