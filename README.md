# onnx_egglog

ONNX graph optimization via [egglog](https://github.com/egraphs-good/egglog) equality saturation.

**Repository:** https://github.com/nicolaszzhao/onnx_egglog

## Overview

onnx_egglog replaces sequential optimization passes with equality saturation:
all valid rewrites are explored simultaneously in an e-graph, and the globally
cost-optimal graph is extracted via Integer Linear Programming (ILP). This
eliminates the phase ordering problem that affects production inference
compilers.

The system operates as a post-processing stage after the standard ONNX
optimizer and produces optimized ONNX models that run in any ONNX Runtime
execution provider (CPU, CUDA, TensorRT, CoreML).

## Hardware Requirements

### Minimum (tests + CPU benchmarks)

- **CPU**: Any x86-64 or Apple Silicon (ARM64) processor
- **RAM**: 8 GB
- **Disk**: 5 GB free (dependencies + model downloads)
- **OS**: Linux (x86-64) or macOS (ARM64)

### Recommended (GPU benchmarks)

- **GPU**: NVIDIA GPU with CUDA compute capability >= 7.0 (RTX 2060 or newer)
- **VRAM**: 6 GB minimum (some large models like Qwen2.5-0.5B need more)
- **CUDA**: 12.0+
- **cuDNN**: 9.0+
- **Driver**: NVIDIA driver compatible with CUDA 12.0+
- **OS**: Linux x86-64

## Prerequisites

Install [pixi](https://pixi.sh), a fast conda/pip package manager:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

No other system dependencies are required. Pixi manages Python, all Python
packages, and (for the CUDA environment) the CUDA toolkit and cuDNN.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/PLACEHOLDER/onnx_egglog.git
cd onnx_egglog
git submodule update --init --recursive

# Install dependencies (creates isolated environment)
pixi install

# Run the test suite (73 tests)
pixi run test

# Use as a library
pixi shell
python -c "
import onnx
from onnx_egglog import optimize

model = onnx.load('path/to/model.onnx')
optimized = optimize(model)
onnx.save(optimized, 'path/to/optimized.onnx')
"
```

## Reproducing Results

### Step 1: Install dependencies

```bash
pixi install
```

For NVIDIA GPU benchmarks (Linux only):

```bash
pixi install -e cuda
```

### Step 2: Run the test suite

```bash
pixi run test
```

This runs 73 tests covering:
- Encoder correctness (ONNX to egglog encoding)
- Decoder round-trip fidelity (egglog extraction to ONNX)
- All fusion rule patterns (Conv+BN, LayerNorm, GELU, Attention, etc.)
- ILP extraction with DAG sharing and fusion pruning
- CSE deduplication
- End-to-end integration with numerical correctness verification

All tests should pass. No external network access or GPU is required.

### Step 3: Download benchmark models

```bash
pixi run download-models
```

This downloads/exports six models:
1. ResNet50 v1.5 (CNN, image classification)
2. BERT-Large (encoder transformer, SQuAD QA)
3. GPT-2 Small (decoder transformer, causal LM)
4. YOLO v11n (object detection)
5. SmolLM2-135M (Llama architecture, 2024)
6. Qwen2.5-0.5B (Qwen architecture, 2024)

Models are saved to `benchmark/models/` (git-ignored).

### Step 4: Run benchmarks

**CPU only:**

```bash
pixi run benchmark
```

**Specific model:**

```bash
pixi run benchmark -- --model bert
pixi run benchmark -- --model gpt2
pixi run benchmark -- --model resnet50
```

**NVIDIA GPU (CUDA):**

```bash
pixi run -e cuda benchmark -- --provider cuda
```

**NVIDIA GPU (TensorRT):**

```bash
pixi run -e cuda benchmark -- --provider tensorrt
```

**All available providers:**

```bash
pixi run benchmark -- --provider all
```

Results are saved as JSON to `benchmark/results/` (git-ignored).

### Expected Results (NVIDIA RTX 2060, CUDA, ORT ENABLE_BASIC)

| Model | Nodes | Egglog Nodes | Baseline (ms) | Egglog (ms) | Speedup |
|-------|-------|--------------|---------------|-------------|---------|
| BERT-Large | 2780 | 1611 | 57.88 | 50.68 | +12.4% |
| GPT-2 Small | 301 | 70 | 5.08 | 4.78 | +5.8% |
| YOLO v11n | 355 | 326 | 5.43 | 5.44 | -0.3% |
| ResNet50 | 125 | 125 | 3.82 | 4.18 | * |
| SmolLM2-135M | 1516 | 1516 | 11.68 | 11.64 | +0.3% |

\* ResNet50 shows no node reduction because Conv+BN fusion is already applied
by the standard optimizer in Stage 1.

## Project Structure

```
onnx_eqsat/
├── onnx_egglog/           # Python package
│   ├── __init__.py        # Public API: optimize()
│   ├── optimizer.py       # EgglogOptimizer orchestrator
│   ├── graph_encoder.py   # ONNX -> egglog program string
│   ├── graph_decoder.py   # egglog extraction -> ONNX + weight fusion
│   ├── ilp_extractor.py   # ILP-based optimal extraction
│   ├── cse.py             # Post-extraction common subexpression elimination
│   ├── sexpr_parser.py    # S-expression parser for egglog output
│   └── rules.egg          # Datatypes + rewrite rules + cost model
├── tests/                 # 73 automated tests
├── benchmark/             # MLPerf benchmark harness
│   ├── run_benchmark.py   # 3-way comparison script
│   └── download_models.py # Model download/export script
├── third_party/           # Git submodules (reference only)
├── APPLICATION.md         # Research application document
├── AGENTS.md              # Developer guide
└── pixi.toml              # Package manager config
```

## Dependencies

All dependencies are managed by pixi. Key packages:

| Package | Version | Purpose |
|---------|---------|---------|
| egglog | >= 13.0 | Equality saturation engine (Rust via PyO3) |
| onnx | >= 1.16 | ONNX model format |
| onnxoptimizer | >= 0.3 | Standard graph optimizer (Stage 1) |
| onnxruntime | >= 1.23 | Inference runtime |
| pulp | >= 2.7 | ILP solver for extraction |
| numpy | >= 1.26 | Tensor operations for weight fusion |

## Supported Platforms

| Platform | Providers | Pixi Environment |
|----------|-----------|------------------|
| macOS ARM (Apple Silicon) | CPU, CoreML | `default` |
| Linux x86-64 | CPU | `default` |
| Linux x86-64 + NVIDIA GPU | CPU, CUDA, TensorRT | `cuda` |

## License

See repository for license details.
