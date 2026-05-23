"""3-way benchmark harness for MLPerf Inference v6.0 small models.

Compares three graph-level optimizer configs at multiple ORT optimization
levels and execution providers:

  Graph configs:
    1. Baseline:        Original model (no graph optimization)
    2. Standard:        All onnx-optimizer passes
    3. Egglog-enhanced: Stage 1 + egglog fusion

  ORT levels:
    - ORT_DISABLE_ALL:  Isolate graph-level optimization effect
    - ORT_ENABLE_BASIC: ORT basic optimizations (constant folding, etc.)
    - ORT_ENABLE_ALL:   ORT extended optimizations (operator fusion, etc.)

  Execution providers:
    - cpu:      CPUExecutionProvider only
    - coreml:   CoreMLExecutionProvider + CPU fallback (Apple Silicon GPU/ANE)
    - cuda:     CUDAExecutionProvider + CPU fallback (NVIDIA GPU)
    - tensorrt: TensorrtExecutionProvider + CUDA + CPU fallback (NVIDIA TensorRT)

Usage::

    pixi run benchmark                              # CPU, all levels
    pixi run benchmark -- --provider coreml         # CoreML, all levels
    pixi run benchmark -- --provider cuda           # CUDA, all levels
    pixi run benchmark -- --provider tensorrt       # TensorRT, all levels
    pixi run benchmark -- --provider all            # All available providers
    pixi run benchmark -- --level ORT_ENABLE_ALL --provider all
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxoptimizer
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from onnx_egglog import optimize as egglog_optimize

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_DIR = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"

# Standard optimizer passes -- try all, fall back to fuse+elimination subset
_ALL_STD_PASSES = onnxoptimizer.get_available_passes()
_SAFE_STD_PASSES = onnxoptimizer.get_fuse_and_elimination_passes()

# Number of inference runs (GPU providers get extra warmup for context init)
WARMUP_RUNS = 10
WARMUP_RUNS_GPU = 30
TIMED_RUNS = 50

# ORT optimization levels to benchmark
ORT_LEVELS: dict[str, ort.GraphOptimizationLevel] = {
    "ORT_DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "ORT_ENABLE_BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "ORT_ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

# Execution providers
PROVIDERS: dict[str, list[str]] = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
}

# Providers that use GPU (need extra warmup, unrestricted threads)
_GPU_PROVIDERS = frozenset({"cuda", "tensorrt", "coreml"})

# Provider name -> ORT EP name (for availability check)
_PROVIDER_EP_MAP: dict[str, str] = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
}


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------

def _platform_info() -> str:
    """Return a human-readable platform description."""
    parts = [platform.system(), platform.machine()]
    try:
        # Try to get processor name (macOS/Linux)
        import subprocess
        if platform.system() == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                parts.append(result.stdout.strip())
        elif platform.system() == "Linux":
            # Check for NVIDIA GPU
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                gpus = result.stdout.strip().split("\n")
                parts.append(f"GPU: {gpus[0]}")
                if len(gpus) > 1:
                    parts.append(f"({len(gpus)} GPUs)")
    except Exception:
        pass
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    name: str
    path: Path
    input_fn: Any  # callable returning dict[str, np.ndarray]


@dataclass
class BenchmarkResult:
    model: str
    provider: str  # "cpu" | "coreml" | "cuda" | "tensorrt"
    ort_level: str
    config: str  # "baseline" | "standard" | "egglog"
    node_count: int
    opt_time_s: float
    latency_mean_ms: float
    latency_std_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    max_error: float
    throughput_qps: float


# ---------------------------------------------------------------------------
# Input generators
# ---------------------------------------------------------------------------

def _resnet_inputs() -> dict[str, np.ndarray]:
    model = onnx.load(str(MODEL_DIR / "resnet50_v1.onnx"))
    inputs = {}
    for inp in model.graph.input:
        shape = []
        for d in inp.type.tensor_type.shape.dim:
            shape.append(d.dim_value if d.dim_value > 0 else 1)
        inputs[inp.name] = np.random.randn(*shape).astype(np.float32)
    return inputs


def _yolo_inputs() -> dict[str, np.ndarray]:
    return {"images": np.random.randn(1, 3, 640, 640).astype(np.float32)}


def _bert_inputs() -> dict[str, np.ndarray]:
    return {
        "input_ids": np.ones((1, 384), dtype=np.int64),
        "input_mask": np.ones((1, 384), dtype=np.int64),
        "segment_ids": np.zeros((1, 384), dtype=np.int64),
    }


def _gpt2_inputs() -> dict[str, np.ndarray]:
    return {"input_ids": np.random.randint(0, 50257, (1, 64)).astype(np.int64)}


def _smollm2_inputs() -> dict[str, np.ndarray]:
    """SmolLM2-135M: Llama architecture (30 layers, 3 KV heads, 64 head dim).

    For initial inference without KV cache, past_sequence_length=0.
    """
    seq_len = 64
    batch = 1
    n_layers = 30
    n_kv_heads = 3
    head_dim = 64

    inputs = {
        "input_ids": np.random.randint(0, 49152, (batch, seq_len)).astype(np.int64),
        "attention_mask": np.ones((batch, seq_len), dtype=np.int64),
        "position_ids": np.arange(seq_len, dtype=np.int64).reshape(1, -1),
    }
    # Empty past KV cache (past_sequence_length=0)
    for i in range(n_layers):
        inputs[f"past_key_values.{i}.key"] = np.zeros(
            (batch, n_kv_heads, 0, head_dim), dtype=np.float32
        )
        inputs[f"past_key_values.{i}.value"] = np.zeros(
            (batch, n_kv_heads, 0, head_dim), dtype=np.float32
        )
    return inputs


def _qwen25_inputs() -> dict[str, np.ndarray]:
    """Qwen2.5-0.5B: Qwen architecture (24 layers, 2 KV heads, 64 head dim).

    For initial inference without KV cache, past_sequence_length=0.
    """
    seq_len = 64
    batch = 1
    n_layers = 24
    n_kv_heads = 2
    head_dim = 64

    inputs = {
        "input_ids": np.random.randint(0, 151936, (batch, seq_len)).astype(np.int64),
        "attention_mask": np.ones((batch, seq_len), dtype=np.int64),
        "position_ids": np.arange(seq_len, dtype=np.int64).reshape(1, -1),
    }
    # Empty past KV cache (past_sequence_length=0)
    for i in range(n_layers):
        inputs[f"past_key_values.{i}.key"] = np.zeros(
            (batch, n_kv_heads, 0, head_dim), dtype=np.float32
        )
        inputs[f"past_key_values.{i}.value"] = np.zeros(
            (batch, n_kv_heads, 0, head_dim), dtype=np.float32
        )
    return inputs


MODELS = [
    ModelConfig("ResNet50", MODEL_DIR / "resnet50_v1.onnx", _resnet_inputs),
    ModelConfig("YOLO_v11n", MODEL_DIR / "yolo11n.onnx", _yolo_inputs),
    ModelConfig("BERT-Large", MODEL_DIR / "bert_large_squad.onnx", _bert_inputs),
    ModelConfig("GPT2-Small", MODEL_DIR / "gpt2_small.onnx", _gpt2_inputs),
    ModelConfig("SmolLM2-135M", MODEL_DIR / "smollm2_135m.onnx", _smollm2_inputs),
    ModelConfig("Qwen2.5-0.5B", MODEL_DIR / "qwen25_05b.onnx", _qwen25_inputs),
]


# ---------------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------------

def _make_session_options(
    level: ort.GraphOptimizationLevel,
    is_gpu: bool = False,
) -> ort.SessionOptions:
    """Create ORT session options with the given optimization level.

    GPU providers use default thread counts (let ORT manage parallelism).
    CPU-only restricts to 1 thread for reproducible single-core measurement.
    """
    opts = ort.SessionOptions()
    opts.graph_optimization_level = level
    if not is_gpu:
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
    return opts


def _measure_latency(
    sess: ort.InferenceSession,
    inputs: dict[str, np.ndarray],
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> np.ndarray:
    """Return array of per-run latencies in milliseconds."""
    print(f"        [warmup] Running {warmup} warmup iterations...", flush=True)
    for i in range(warmup):
        sess.run(None, inputs)
    print(f"        [warmup] Done.", flush=True)

    print(f"        [timing] Running {runs} timed iterations...", flush=True)
    latencies = np.zeros(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, inputs)
        latencies[i] = (time.perf_counter() - t0) * 1000.0
        if (i + 1) % 10 == 0:
            print(f"        [timing] {i+1}/{runs} done (last: {latencies[i]:.2f} ms)", flush=True)

    return latencies


def _make_session(
    model: onnx.ModelProto,
    level: ort.GraphOptimizationLevel,
    providers: list[str] | None = None,
    is_gpu: bool = False,
) -> ort.InferenceSession:
    """Create an ORT session from a model proto."""
    if providers is None:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(
        model.SerializeToString(),
        providers=providers,
        sess_options=_make_session_options(level, is_gpu=is_gpu),
    )


def _max_error(
    baseline_outputs: list[np.ndarray],
    test_outputs: list[np.ndarray],
) -> float:
    """Compute maximum absolute error across all outputs."""
    max_err = 0.0
    for b, t in zip(baseline_outputs, test_outputs):
        err = np.max(np.abs(b.astype(np.float64) - t.astype(np.float64)))
        max_err = max(max_err, err)
    return max_err


def _std_optimize(original: onnx.ModelProto) -> tuple[onnx.ModelProto, str]:
    """Run standard optimizer with fallback."""
    try:
        return onnxoptimizer.optimize(original, _ALL_STD_PASSES), "all"
    except RuntimeError:
        return onnxoptimizer.optimize(original, _SAFE_STD_PASSES), "fuse+elim"


def benchmark_model(
    cfg: ModelConfig,
    ort_level_name: str,
    ort_level: ort.GraphOptimizationLevel,
    provider_name: str = "cpu",
    providers: list[str] | None = None,
    cpu_baseline_out: list[np.ndarray] | None = None,
) -> tuple[list[BenchmarkResult], list[np.ndarray]]:
    """Run the 3-way benchmark for a single model at one ORT level.

    Returns (results, cpu_baseline_outputs) so CPU baseline can be reused
    as ground truth for non-CPU providers.
    """
    if providers is None:
        providers = ["CPUExecutionProvider"]
    prov_label = provider_name.upper()
    is_gpu = provider_name in _GPU_PROVIDERS
    warmup = WARMUP_RUNS_GPU if is_gpu else WARMUP_RUNS

    print(f"\n{'='*70}")
    print(f"  {cfg.name}  |  {ort_level_name}  |  {prov_label}")
    print(f"{'='*70}")

    print(f"    Loading model: {cfg.path.name}...", flush=True)
    original = onnx.load(str(cfg.path))
    inputs = cfg.input_fn()
    results: list[BenchmarkResult] = []
    n_nodes = len(original.graph.node)
    print(f"    Model loaded: {n_nodes} nodes", flush=True)

    # For non-CPU providers, use CPU ground truth for error computation
    # This avoids conflating provider precision with optimization correctness
    is_cpu = provider_name == "cpu"

    def _record(config: str, model_proto: onnx.ModelProto, opt_time: float,
                ref_out: list[np.ndarray] | None = None) -> list[np.ndarray]:
        nc = len(model_proto.graph.node)
        print(f"        [session] Creating ORT session ({config})...", flush=True)
        sess = _make_session(model_proto, ort_level, providers, is_gpu=is_gpu)
        print(f"        [session] Running initial inference...", flush=True)
        outputs = sess.run(None, inputs)
        latencies = _measure_latency(sess, inputs, warmup=warmup)

        err = 0.0 if ref_out is None else _max_error(ref_out, outputs)
        delta = f" ({n_nodes - nc:+d})" if config != "baseline" else ""
        print(f"        Nodes: {n_nodes} -> {nc}{delta}")
        print(f"        Opt time: {opt_time:.2f}s")
        print(f"        Latency: {np.mean(latencies):.2f} +/- {np.std(latencies):.2f} ms")
        if ref_out is not None:
            err_label = "Max error vs CPU" if not is_cpu else "Max error"
            print(f"        {err_label}: {err:.6e}")

        results.append(BenchmarkResult(
            model=cfg.name,
            provider=provider_name,
            ort_level=ort_level_name,
            config=config,
            node_count=nc,
            opt_time_s=opt_time,
            latency_mean_ms=float(np.mean(latencies)),
            latency_std_ms=float(np.std(latencies)),
            latency_p50_ms=float(np.percentile(latencies, 50)),
            latency_p95_ms=float(np.percentile(latencies, 95)),
            latency_p99_ms=float(np.percentile(latencies, 99)),
            max_error=err,
            throughput_qps=1000.0 / float(np.mean(latencies)),
        ))
        return outputs

    # --- 1. Baseline ---
    print(f"\n  [1/3] Baseline", flush=True)
    if is_cpu:
        baseline_out = _record("baseline", original, 0.0)
        cpu_ref = baseline_out
    else:
        # For non-CPU: compute CPU ground truth if not provided
        if cpu_baseline_out is None:
            print("        (computing CPU ground truth for error reference)", flush=True)
            cpu_sess = _make_session(original, ort_level, ["CPUExecutionProvider"])
            cpu_baseline_out = cpu_sess.run(None, inputs)
        # Report baseline error vs CPU ground truth
        baseline_out = _record("baseline", original, 0.0, cpu_baseline_out)
        cpu_ref = cpu_baseline_out

    # --- 2. Standard ---
    print(f"\n  [2/3] Standard (onnx-optimizer)", flush=True)
    t0 = time.time()
    std_model, passes_used = _std_optimize(original)
    std_time = time.time() - t0
    print(f"        Passes: {passes_used} (took {std_time:.2f}s)", flush=True)
    _record("standard", std_model, std_time, cpu_ref)

    # --- 3. Egglog-enhanced ---
    print(f"\n  [3/3] Egglog-enhanced", flush=True)
    print(f"        [egglog] Starting equality saturation...", flush=True)
    t0 = time.time()
    try:
        egg_model = egglog_optimize(original, max_iterations=10, extraction="ilp")
        egg_time = time.time() - t0
        print(f"        [egglog] Optimization complete ({egg_time:.2f}s)", flush=True)
        try:
            _record("egglog", egg_model, egg_time, cpu_ref)
        except Exception as e:
            # Model may have custom ops that cause ORT session creation to fail
            egg_time = time.time() - t0
            nc = len(egg_model.graph.node)
            print(f"        [egglog] Session creation failed: {e}", flush=True)
            print(f"        [egglog] Recording optimization stats only (nodes: {nc})", flush=True)
            results.append(BenchmarkResult(
                model=cfg.name,
                provider=provider_name,
                ort_level=ort_level_name,
                config="egglog",
                node_count=nc,
                opt_time_s=egg_time,
                latency_mean_ms=float("nan"),
                latency_std_ms=float("nan"),
                latency_p50_ms=float("nan"),
                latency_p95_ms=float("nan"),
                latency_p99_ms=float("nan"),
                max_error=float("nan"),
                throughput_qps=float("nan"),
            ))
    except Exception as e:
        egg_time = time.time() - t0
        print(f"        [egglog] Optimization failed ({egg_time:.2f}s): {e}", flush=True)
        results.append(BenchmarkResult(
            model=cfg.name,
            provider=provider_name,
            ort_level=ort_level_name,
            config="egglog",
            node_count=n_nodes,
            opt_time_s=egg_time,
            latency_mean_ms=float("nan"),
            latency_std_ms=float("nan"),
            latency_p50_ms=float("nan"),
            latency_p95_ms=float("nan"),
            latency_p99_ms=float("nan"),
            max_error=float("nan"),
            throughput_qps=float("nan"),
        ))

    return results, baseline_out


# ---------------------------------------------------------------------------
# Summary and output
# ---------------------------------------------------------------------------

def _print_summary(all_results: list[BenchmarkResult]) -> None:
    """Print a formatted summary table."""
    print(f"\n{'='*110}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*110}")

    # Collect unique dimensions in order
    prov_list = list(dict.fromkeys(r.provider for r in all_results))
    ort_levels = list(dict.fromkeys(r.ort_level for r in all_results))
    models = list(dict.fromkeys(r.model for r in all_results))

    header = (
        f"{'Provider':<9} {'ORT Level':<20} {'Model':<14} {'Config':<10} {'Nodes':>6} "
        f"{'OptTime':>8} {'Lat(ms)':>10} {'P50':>8} {'P95':>8} "
        f"{'MaxErr':>10} {'QPS':>8}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    for prov in prov_list:
        for level in ort_levels:
            for model in models:
                subset = [r for r in all_results
                          if r.provider == prov and r.ort_level == level and r.model == model]
                for r in subset:
                    print(
                        f"{r.provider:<9} {r.ort_level:<20} {r.model:<14} {r.config:<10} "
                        f"{r.node_count:>6} {r.opt_time_s:>7.2f}s "
                        f"{r.latency_mean_ms:>7.2f}ms "
                        f"{r.latency_p50_ms:>7.2f} {r.latency_p95_ms:>7.2f} "
                        f"{r.max_error:>10.2e} {r.throughput_qps:>7.1f}"
                    )
                print()

    # --- Speedup summary ---
    print(f"\n{'='*110}")
    print(f"  SPEEDUP vs BASELINE  (positive = faster)")
    print(f"{'='*110}")
    header2 = (
        f"{'Provider':<9} {'ORT Level':<20} {'Model':<14} "
        f"{'Std %':>8} {'Egglog %':>8} {'Std Nodes':>10} {'Egg Nodes':>10}"
    )
    print(f"\n{header2}")
    print("-" * len(header2))

    for prov in prov_list:
        for level in ort_levels:
            for model in models:
                subset = {r.config: r for r in all_results
                          if r.provider == prov and r.ort_level == level and r.model == model}
                if "baseline" not in subset:
                    continue
                bl = subset["baseline"].latency_mean_ms
                if "standard" not in subset or "egglog" not in subset:
                    continue
                std_pct = (bl - subset["standard"].latency_mean_ms) / bl * 100
                egg_pct = (bl - subset["egglog"].latency_mean_ms) / bl * 100
                std_nd = f"{subset['standard'].node_count - subset['baseline'].node_count:+d}"
                egg_nd = f"{subset['egglog'].node_count - subset['baseline'].node_count:+d}"
                print(
                    f"{prov:<9} {level:<20} {model:<14} {std_pct:>+7.1f}% {egg_pct:>+7.1f}% "
                    f"{std_nd:>10} {egg_nd:>10}"
                )
            print()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX Egglog Benchmark")
    parser.add_argument(
        "--level",
        choices=list(ORT_LEVELS.keys()) + ["all"],
        default="all",
        help="ORT optimization level to benchmark (default: all)",
    )
    parser.add_argument(
        "--provider",
        choices=list(PROVIDERS.keys()) + ["all"],
        default="cpu",
        help="Execution provider: cpu, coreml, cuda, tensorrt, or all (default: cpu)",
    )
    model_names = [m.name for m in MODELS]
    parser.add_argument(
        "--model",
        choices=model_names + ["all"],
        default="all",
        help=f"Model to benchmark: {', '.join(model_names)}, or all (default: all)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    levels = ORT_LEVELS if args.level == "all" else {args.level: ORT_LEVELS[args.level]}
    provs = dict(PROVIDERS) if args.provider == "all" else {args.provider: PROVIDERS[args.provider]}
    models = MODELS if args.model == "all" else [m for m in MODELS if m.name == args.model]

    # Check provider availability and remove unavailable ones
    available = ort.get_available_providers()
    unavailable: list[str] = []
    for prov_name in list(provs.keys()):
        ep_name = _PROVIDER_EP_MAP.get(prov_name, "")
        if ep_name and ep_name not in available:
            unavailable.append(prov_name)
            provs.pop(prov_name)

    if unavailable:
        print(
            f"WARNING: Skipping unavailable providers: {', '.join(p.upper() for p in unavailable)}"
        )
        print(f"  Available ORT providers: {available}")

    if not provs:
        print("ERROR: No execution providers available")
        sys.exit(1)

    prov_names = ", ".join(p.upper() for p in provs)
    model_names_str = ", ".join(m.name for m in models)
    plat = _platform_info()
    print("=" * 70)
    print("  ONNX Egglog Benchmark -- 3-Way Comparison")
    print(f"  Platform: {plat}")
    print(f"  Providers: {prov_names}")
    print(f"  Models: {model_names_str}")
    print(f"  ORT levels: {', '.join(levels)}")
    print(f"  Warmup: {WARMUP_RUNS} (CPU) / {WARMUP_RUNS_GPU} (GPU) runs, Timed: {TIMED_RUNS} runs")
    print("=" * 70)

    # Verify models exist
    for cfg in models:
        if not cfg.path.exists():
            print(f"\nERROR: Model not found: {cfg.path}")
            print("Run: pixi run download-models")
            sys.exit(1)

    all_results: list[BenchmarkResult] = []

    # Run CPU first to get ground truth outputs for error computation
    # cpu_baselines[level_name][model_name] = baseline outputs
    cpu_baselines: dict[str, dict[str, list[np.ndarray]]] = {}

    # Ensure CPU runs first so we have ground truth
    prov_order = list(provs.items())
    if "cpu" in provs:
        prov_order = [("cpu", provs["cpu"])] + [(k, v) for k, v in provs.items() if k != "cpu"]

    for prov_name, prov_eps in prov_order:
        print(f"\n\n{'#'*70}")
        print(f"  Execution Provider: {prov_name.upper()}")
        print(f"{'#'*70}")
        for level_name, level in levels.items():
            print(f"\n\n{'#'*70}")
            print(f"  ORT Level: {level_name}  |  Provider: {prov_name.upper()}")
            print(f"{'#'*70}")
            for cfg in models:
                # Get CPU baseline for error reference (if available)
                cpu_ref = None
                if prov_name != "cpu":
                    cpu_ref = cpu_baselines.get(level_name, {}).get(cfg.name)

                results, baseline_out = benchmark_model(
                    cfg, level_name, level,
                    provider_name=prov_name, providers=prov_eps,
                    cpu_baseline_out=cpu_ref,
                )
                all_results.extend(results)

                # Store CPU baseline for later use
                if prov_name == "cpu":
                    cpu_baselines.setdefault(level_name, {})[cfg.name] = baseline_out

    _print_summary(all_results)

    # Save results to JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    prov_suffix = "_".join(provs.keys())
    out_path = RESULTS_DIR / f"benchmark_{prov_suffix}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
