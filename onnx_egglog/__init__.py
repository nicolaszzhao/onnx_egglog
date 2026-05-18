"""onnx_egglog — ONNX graph optimization via egglog equality saturation.

Public API::

    from onnx_egglog import optimize

    optimized_model = optimize(original_model)
    optimized_model = optimize(original_model, max_iterations=20)
    optimized_model = optimize(original_model, extraction="native")
"""

from __future__ import annotations

from onnx import ModelProto

from .optimizer import EgglogOptimizer

__version__ = "0.1.0"


def optimize(
    model: ModelProto,
    *,
    max_iterations: int = 10,
    extraction: str = "native",
) -> ModelProto:
    """Optimise an ONNX model using equality saturation.

    This is a convenience wrapper around :class:`EgglogOptimizer`.

    Args:
        model: Input ONNX model.
        max_iterations: Maximum equality saturation iterations.
        extraction: Extraction method - "native" (egglog built-in, fast)
                    or "ilp" (ILP-based, optimal but slow).

    Returns:
        Optimised ONNX model.
    """
    opt = EgglogOptimizer(max_iterations=max_iterations, extraction=extraction)
    return opt.optimize(model)
