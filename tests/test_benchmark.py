"""Tests for benchmark summary printing."""

import sys
from pathlib import Path

# Add benchmark dir to path so we can import from it
sys.path.insert(0, str(Path(__file__).parent.parent / "benchmark"))

from run_benchmark import BenchmarkResult, _print_summary


def _make_result(model="resnet", provider="cpu", level="none", config="baseline",
                 latency=10.0, nodes=100) -> BenchmarkResult:
    return BenchmarkResult(
        model=model, provider=provider, ort_level=level, config=config,
        node_count=nodes, opt_time_s=0.1, latency_mean_ms=latency,
        latency_std_ms=0.1, latency_p50_ms=latency, latency_p95_ms=latency * 1.1,
        latency_p99_ms=latency * 1.2, max_error=1e-6, throughput_qps=1000 / latency,
    )


def test_print_summary_complete():
    """Summary prints without error when all configs are present."""
    results = [
        _make_result(config="baseline", latency=10.0),
        _make_result(config="standard", latency=9.0, nodes=90),
        _make_result(config="egglog", latency=8.0, nodes=80),
    ]
    # Should not raise
    _print_summary(results)


def test_print_summary_missing_standard():
    """Summary must not crash when 'standard' config is missing."""
    results = [
        _make_result(config="baseline", latency=10.0),
        _make_result(config="egglog", latency=8.0, nodes=80),
    ]
    # Before the fix, this would raise KeyError on subset["standard"]
    _print_summary(results)


def test_print_summary_missing_egglog():
    """Summary must not crash when 'egglog' config is missing."""
    results = [
        _make_result(config="baseline", latency=10.0),
        _make_result(config="standard", latency=9.0, nodes=90),
    ]
    # Before the fix, this would raise KeyError on subset["egglog"]
    _print_summary(results)


def test_print_summary_only_baseline():
    """Summary must not crash when only baseline is present."""
    results = [
        _make_result(config="baseline", latency=10.0),
    ]
    _print_summary(results)
