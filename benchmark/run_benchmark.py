"""3-way benchmark harness for MLPerf Inference v6.0 small models.

Compares three graph-level optimizer configs at multiple ORT optimization
levels:

  Graph configs:
    1. Baseline:        Original model (no graph optimization)
    2. Standard:        All onnx-optimizer passes
    3. Egglog-enhanced: Stage 1 + egglog fusion

  ORT levels:
    - ORT_DISABLE_ALL:  Isolate graph-level optimization effect
    - ORT_ENABLE_BASIC: ORT basic optimizations (constant folding, etc.)
    - ORT_ENABLE_ALL:   ORT extended optimizations (operator fusion, etc.)

Usage::

    pixi run benchmark                 # all levels (default)
    pixi run benchmark -- --level all  # specific level
"""

from __future__ import annotations

import argparse
import json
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

# Standard optimizer passes — try all, fall back to fuse+elimination subset
_ALL_STD_PASSES = onnxoptimizer.get_available_passes()
_SAFE_STD_PASSES = onnxoptimizer.get_fuse_and_elimination_passes()

# Number of inference runs
WARMUP_RUNS = 5
TIMED_RUNS = 50

# ORT optimization levels to benchmark
ORT_LEVELS: dict[str, ort.GraphOptimizationLevel] = {
    "ORT_DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "ORT_ENABLE_BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "ORT_ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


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


MODELS = [
    ModelConfig("ResNet50", MODEL_DIR / "resnet50_v1.onnx", _resnet_inputs),
    ModelConfig("YOLO_v11n", MODEL_DIR / "yolo11n.onnx", _yolo_inputs),
    ModelConfig("BERT-Large", MODEL_DIR / "bert_large_squad.onnx", _bert_inputs),
]


# ---------------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------------

def _make_session_options(level: ort.GraphOptimizationLevel) -> ort.SessionOptions:
    """Create ORT session options with the given optimization level."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = level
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
    for _ in range(warmup):
        sess.run(None, inputs)

    latencies = np.zeros(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, inputs)
        latencies[i] = (time.perf_counter() - t0) * 1000.0

    return latencies


def _make_session(
    model: onnx.ModelProto,
    level: ort.GraphOptimizationLevel,
) -> ort.InferenceSession:
    """Create an ORT session from a model proto."""
    return ort.InferenceSession(
        model.SerializeToString(),
        providers=["CPUExecutionProvider"],
        sess_options=_make_session_options(level),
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
) -> list[BenchmarkResult]:
    """Run the 3-way benchmark for a single model at one ORT level."""
    print(f"\n{'='*70}")
    print(f"  {cfg.name}  |  {ort_level_name}")
    print(f"{'='*70}")

    original = onnx.load(str(cfg.path))
    inputs = cfg.input_fn()
    results: list[BenchmarkResult] = []
    n_nodes = len(original.graph.node)

    def _record(config: str, model_proto: onnx.ModelProto, opt_time: float,
                baseline_out: list[np.ndarray] | None = None) -> list[np.ndarray]:
        nc = len(model_proto.graph.node)
        sess = _make_session(model_proto, ort_level)
        outputs = sess.run(None, inputs)
        latencies = _measure_latency(sess, inputs)

        err = 0.0 if baseline_out is None else _max_error(baseline_out, outputs)
        delta = f" ({n_nodes - nc:+d})" if config != "baseline" else ""
        print(f"        Nodes: {n_nodes} -> {nc}{delta}")
        print(f"        Opt time: {opt_time:.2f}s")
        print(f"        Latency: {np.mean(latencies):.2f} +/- {np.std(latencies):.2f} ms")
        if config != "baseline":
            print(f"        Max error: {err:.6e}")

        results.append(BenchmarkResult(
            model=cfg.name,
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
    print(f"\n  [1/3] Baseline")
    baseline_out = _record("baseline", original, 0.0)

    # --- 2. Standard ---
    print(f"\n  [2/3] Standard (onnx-optimizer)")
    t0 = time.time()
    std_model, passes_used = _std_optimize(original)
    std_time = time.time() - t0
    print(f"        Passes: {passes_used}")
    _record("standard", std_model, std_time, baseline_out)

    # --- 3. Egglog-enhanced ---
    print(f"\n  [3/3] Egglog-enhanced")
    t0 = time.time()
    egg_model = egglog_optimize(original, max_iterations=10)
    egg_time = time.time() - t0
    _record("egglog", egg_model, egg_time, baseline_out)

    return results


# ---------------------------------------------------------------------------
# Summary and output
# ---------------------------------------------------------------------------

def _print_summary(all_results: list[BenchmarkResult]) -> None:
    """Print a formatted summary table."""
    print(f"\n{'='*100}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*100}")

    # Collect unique ORT levels and models in order
    ort_levels = list(dict.fromkeys(r.ort_level for r in all_results))
    models = list(dict.fromkeys(r.model for r in all_results))

    header = (
        f"{'ORT Level':<20} {'Model':<14} {'Config':<10} {'Nodes':>6} "
        f"{'OptTime':>8} {'Lat(ms)':>10} {'P50':>8} {'P95':>8} "
        f"{'MaxErr':>10} {'QPS':>8}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    for level in ort_levels:
        for model in models:
            subset = [r for r in all_results
                      if r.ort_level == level and r.model == model]
            for r in subset:
                print(
                    f"{r.ort_level:<20} {r.model:<14} {r.config:<10} "
                    f"{r.node_count:>6} {r.opt_time_s:>7.2f}s "
                    f"{r.latency_mean_ms:>7.2f}ms "
                    f"{r.latency_p50_ms:>7.2f} {r.latency_p95_ms:>7.2f} "
                    f"{r.max_error:>10.2e} {r.throughput_qps:>7.1f}"
                )
            print()

    # --- Speedup summary ---
    print(f"\n{'='*100}")
    print(f"  SPEEDUP vs BASELINE  (positive = faster)")
    print(f"{'='*100}")
    header2 = f"{'ORT Level':<20} {'Model':<14} {'Std %':>8} {'Egglog %':>8} {'Std Nodes':>10} {'Egg Nodes':>10}"
    print(f"\n{header2}")
    print("-" * len(header2))

    for level in ort_levels:
        for model in models:
            subset = {r.config: r for r in all_results
                      if r.ort_level == level and r.model == model}
            if "baseline" not in subset:
                continue
            bl = subset["baseline"].latency_mean_ms
            for cfg_name in ("standard", "egglog"):
                if cfg_name not in subset:
                    continue
            std_pct = (bl - subset["standard"].latency_mean_ms) / bl * 100
            egg_pct = (bl - subset["egglog"].latency_mean_ms) / bl * 100
            std_nd = f"{subset['standard'].node_count - subset['baseline'].node_count:+d}"
            egg_nd = f"{subset['egglog'].node_count - subset['baseline'].node_count:+d}"
            print(
                f"{level:<20} {model:<14} {std_pct:>+7.1f}% {egg_pct:>+7.1f}% "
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
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    levels = ORT_LEVELS if args.level == "all" else {args.level: ORT_LEVELS[args.level]}

    print("=" * 70)
    print("  ONNX Egglog Benchmark -- 3-Way Comparison")
    print("  Target: MacBook M4 Pro 48GB, CPUExecutionProvider")
    print(f"  ORT levels: {', '.join(levels)}")
    print(f"  Warmup: {WARMUP_RUNS} runs, Timed: {TIMED_RUNS} runs")
    print("=" * 70)

    # Verify models exist
    for cfg in MODELS:
        if not cfg.path.exists():
            print(f"\nERROR: Model not found: {cfg.path}")
            print("Run: pixi run download-models")
            sys.exit(1)

    all_results: list[BenchmarkResult] = []

    for level_name, level in levels.items():
        print(f"\n\n{'#'*70}")
        print(f"  ORT Level: {level_name}")
        print(f"{'#'*70}")
        for cfg in MODELS:
            results = benchmark_model(cfg, level_name, level)
            all_results.extend(results)

    _print_summary(all_results)

    # Save results to JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"benchmark_{ts}.json"
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
