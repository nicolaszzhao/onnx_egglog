# AGENTS.md — onnx_egglog

## Project Overview

**onnx_egglog** enhances the ONNX graph optimizer with [egglog](https://github.com/egraphs-good/egglog) v2.0.0, an equality saturation engine written in Rust. Instead of applying fusion and simplification passes sequentially with heuristic ordering (which suffers from the phase ordering problem), onnx_egglog explores all valid rewrites simultaneously and extracts the globally optimal graph via a cost model.

The approach is inspired by [TENSAT](https://github.com/uwplse/tensat), which demonstrated that equality saturation can match or outperform hand-tuned compiler passes for tensor graph optimization.

## Architecture

```
Original ONNX Model
    |
    v
Stage 1: Standard onnx-optimizer (safe elimination + shape-aware passes)
    |
    v
Stage 1b: ONNX shape inference (annotates tensor shapes for cost model)
    |
    v
Stage 2: onnx_egglog (equality saturation via egglog)
    |   1. Encode ONNX graph -> egglog program (full attribute encoding)
    |   2. Load rules.egg (datatypes + rewrite rules + cost model)
    |   3. Run equality saturation (Rust FFI)
    |   4. Serialize e-graph -> JSON -> ILP-based cost-optimal extraction
    |      (with dimension-aware costs from shape metadata)
    |   5. Build SExprNode trees (DAG-shared via e-class caching)
    |   6. Decode SExprNode trees -> ONNX graph (with weight fusion arithmetic)
    |   7. Post-extraction CSE (restore DAG sharing)
    |
    v
Optimized ONNX Model -> onnxruntime inference
```

### FFI Path

```
Python (onnx_egglog) -> egglog Python package (PyO3) -> egglog Rust library (v2.0.0)
```

The `egglog` pip package wraps the Rust egglog library via PyO3/maturin. All equality saturation runs natively in Rust with optional parallelism via rayon.

### Extraction

Extraction uses ILP (Integer Linear Programming) via PuLP/CBC for globally optimal selection. The ILP formulation correctly handles DAG sharing (each e-class cost counted once) and fusion pruning (intermediate e-classes can be eliminated when fused ops are selected). For very large e-graphs (>10K non-primitive e-classes), the graph is partitioned for scalability. Falls back to greedy extraction if PuLP is unavailable.

## Directory Structure

```
onnx_eqsat/
├── AGENTS.md              # This file
├── pixi.toml              # Package manager config (default + cuda environments)
├── onnx_egglog/           # Python package
│   ├── __init__.py        # Public API: optimize()
│   ├── optimizer.py       # EgglogOptimizer orchestrator
│   ├── graph_encoder.py   # ONNX -> egglog program string
│   ├── graph_decoder.py   # egglog extraction -> ONNX + weight fusion
│   ├── ilp_extractor.py   # ILP-based optimal extraction from serialized e-graph
│   ├── cse.py             # Post-extraction common subexpression elimination
│   ├── sexpr_parser.py    # S-expression parser for egglog output
│   └── rules.egg          # Self-contained rules (datatypes + rewrites + costs)
├── tests/                 # Test suite
│   ├── fixtures/          # Test data (small ONNX models)
│   ├── test_optimizer.py  # Integration tests (Conv+BN fusion, MatMul+Add, etc.)
│   ├── test_rules.py      # Rule-level tests (all fusion patterns)
│   ├── test_encoder.py    # Encoder unit tests
│   ├── test_decoder.py    # Decoder unit tests
│   ├── test_cse.py        # CSE unit tests
│   └── ...
├── benchmark/             # MLPerf benchmark harness
│   ├── run_benchmark.py   # 3-way comparison (baseline/standard/egglog)
│   ├── download_models.py # Download MLPerf models
│   ├── models/            # Downloaded models (git-ignored)
│   └── results/           # Benchmark results JSON (git-ignored)
└── third_party/           # Git submodules
    ├── onnxruntime/       # microsoft/onnxruntime (reference)
    ├── inference/         # mlcommons/inference (MLPerf models/loadgen)
    └── optimizer/         # onnx/optimizer (standard optimizer)
```

## Key Design Decisions

1. **Full attribute encoding**: ONNX node attributes (kernel_shape, strides, pads, etc.) are encoded as explicit egglog parameters, not opaque IDs. This enables rules that perform arithmetic on attributes (e.g., merging pad amounts in Pad+Conv fusion).

2. **Self-contained rules.egg**: All optimization knowledge (datatype definitions, rewrite rules, cost model) lives in a single `rules.egg` file. No heuristics in Python code -- the rewrite rules define the search space and the extraction engine selects the optimal program. Commutativity helpers (`comm-add`, `comm-mul`) handle operand ordering without rule duplication.

3. **Post-extraction CSE**: egglog's extractor produces trees. A CSE pass deduplicates common subexpressions to restore DAG sharing (critical for models with skip connections like ResNet).

4. **ILP extraction**: Integer Linear Programming correctly handles DAG sharing and fusion pruning for globally optimal extraction, unlike greedy DP which double-counts shared subexpressions.

5. **Chain pipeline**: Standard optimizer handles safe structural cleanup (identity elimination, dead code removal) and shape-aware fusions (MatMul+Add->Gemm, Transpose into Gemm). egglog handles pattern fusions where global search outperforms sequential heuristics:
   - Conv+BatchNorm fusion (weight folding)
   - Pad+Conv fusion (padding merge)
   - LayerNorm fusion (9-op decomposition -> single op)
   - GELU fusion (5-op decomposition -> single op)
   - Log+Softmax -> LogSoftmax
   - Add bias into Conv

6. **Opaque fallback**: Unsupported ops are encoded as `Opaque1-5`/`OpaqueN` with high cost. All attributes are preserved in a side-table for faithful round-trip decoding. Ops with >5 inputs have the first 5 tracked by egglog; remaining inputs use original names from the side-table.

## Known Limitations

- **Opaque input cap**: Ops with 6+ inputs only track the first 5 in egglog. Additional inputs use original ONNX names from the attribute table, which may be stale if upstream ops are rewritten.
- **Pad encoding**: Pad ops always fall back to opaque encoding because opset 11+ moved pad values from attributes to inputs (dynamic values).
- **2D only**: Conv, MaxPool, AvgPool operators assume 2D spatial dimensions.
- **No dynamic shape rules**: Rules operate on static attribute values; dynamic tensor dimensions cannot be reasoned about in egglog.

## Development

```bash
# Install dependencies (default environment, macOS ARM / Linux x64)
pixi install

# Run tests (68 tests covering all modules)
pixi run test

# Download MLPerf models (ResNet50, BERT-Large, YOLO v11n)
pixi run download-models

# Run benchmarks (CPU, all ORT optimization levels)
pixi run benchmark

# Run benchmarks with specific provider
pixi run benchmark -- --provider coreml       # Apple Silicon GPU/ANE
pixi run benchmark -- --provider cuda         # NVIDIA GPU
pixi run benchmark -- --provider tensorrt     # NVIDIA TensorRT
pixi run benchmark -- --provider all          # All available providers

# NVIDIA GPU environment (Linux only)
pixi install -e cuda
pixi run -e cuda benchmark -- --provider cuda
pixi run -e cuda benchmark-cuda               # Shortcut
pixi run -e cuda benchmark-tensorrt           # Shortcut
```

### Dependencies

- **egglog** (>=13.0): Equality saturation engine (PyO3 wrapper around Rust library)
- **onnx** (>=1.16): ONNX model format
- **onnxoptimizer** (>=0.3): Standard graph optimizer (Stage 1)
- **onnxruntime** (>=1.23): Inference runtime for benchmarking
- **pulp** (>=2.7): ILP solver for optimal extraction
- **numpy** (>=1.26): Tensor operations for weight fusion
- **onnxruntime-gpu** (>=1.23): GPU inference runtime (cuda environment only)

## Benchmark

3-way comparison on MLPerf Inference v6.0 small models (ResNet50, BERT-Large, YOLO v11n):

1. **Baseline**: Original model -> ORT (no graph optimization)
2. **Standard**: All onnx-optimizer passes -> ORT
3. **Egglog-enhanced**: Stage 1 elimination + egglog fusion -> ORT

Each configuration is tested at three ORT optimization levels (DISABLE_ALL, ENABLE_BASIC, ENABLE_ALL) to isolate graph-level vs runtime-level optimization effects.

### Supported platforms

| Platform | Providers | Environment |
|----------|-----------|-------------|
| macOS ARM (Apple Silicon) | CPU, CoreML | `default` |
| Linux x64 | CPU | `default` |
| Linux x64 + NVIDIA GPU | CPU, CUDA, TensorRT | `cuda` |
