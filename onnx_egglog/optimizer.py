"""EgglogOptimizer — orchestrates the equality saturation pipeline.

Usage::

    from onnx_egglog import optimize
    optimized_model = optimize(model)

Pipeline:
    Stage 1: Standard onnx-optimizer (safe elimination + shape-aware fusion)
    Stage 1b: Shape inference (annotates tensor shapes for cost model)
    Stage 2: Egglog equality saturation
        1. Encode ONNX graph → egglog program string (full attribute encoding)
        2. Load ``rules.egg`` (datatypes + rewrite rules + cost model)
        3. Combine rules + graph facts + ``(run N)``
        4. Execute via ``egglog.bindings.EGraph`` (Rust FFI)
        5. Serialize e-graph → JSON → ILP-based cost-optimal extraction
           (with dimension-aware costs from shape metadata)
        6. Decode SExprNode trees → ONNX ModelProto
        7. Post-extraction CSE (restore DAG sharing)
        8. Weight fusion arithmetic (done in decoder for fused ops)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import onnx
from onnx import ModelProto, ValueInfoProto

from .graph_encoder import GraphEncoder, EncoderResult
from .graph_decoder import GraphDecoder
from .ilp_extractor import ILPExtractor
from .cse import eliminate_common_subexpressions

logger = logging.getLogger(__name__)

# Path to the self-contained rules file
_RULES_PATH = Path(__file__).parent / "rules.egg"

# Standard onnx-optimizer passes run as Phase 1.
# These are safe structural passes (no graph-level rewriting) plus
# shape-aware fusion passes that require rank information (like Gemm).
_STD_PASSES = [
    # --- Elimination passes ---
    "eliminate_identity",
    "eliminate_deadend",
    "eliminate_nop_dropout",
    "eliminate_nop_flatten",
    "eliminate_nop_monotone_argmax",
    "eliminate_nop_pad",
    "eliminate_nop_transpose",
    "eliminate_unused_initializer",
    "extract_constant_to_initializer",
    "fuse_consecutive_squeezes",
    "fuse_consecutive_transposes",
    # --- Shape-aware fusions (need rank info not available in egglog) ---
    "fuse_matmul_add_bias_into_gemm",
    "fuse_transpose_into_gemm",
]


class EgglogOptimizer:
    """Equality saturation optimizer for ONNX graphs.

    All optimization knowledge is in ``rules.egg``.  This class only
    handles encoding, execution, and decoding — no heuristics.

    Extraction uses ILP (Integer Linear Programming) for globally optimal
    selection with correct DAG sharing and fusion pruning.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 10,
        rules_path: Optional[Path] = None,
        cost_multipliers: dict[str, float] | None = None,
    ):
        self.max_iterations = max_iterations
        self.rules_path = rules_path or _RULES_PATH
        self._rules_text: Optional[str] = None
        self._cost_multipliers = cost_multipliers

    @property
    def rules_text(self) -> str:
        if self._rules_text is None:
            self._rules_text = self.rules_path.read_text()
        return self._rules_text

    def optimize(self, model: ModelProto) -> ModelProto:
        """Run the full optimization pipeline and return the optimised model.

        Stage 1: Standard onnx-optimizer (safe passes + shape-aware Gemm fusion)
        Stage 1b: Shape inference (annotates tensor shapes for cost model)
        Stage 2: Egglog equality saturation with ILP extraction

        Args:
            model: Input ONNX model (not modified).

        Returns:
            New ONNX ModelProto with the cost-optimal graph.
        """
        import onnxoptimizer

        # --- Stage 1: Standard onnx-optimizer ---
        model = onnxoptimizer.optimize(model, _STD_PASSES)
        logger.info(
            "Stage 1 (std optimizer): %d nodes after %d passes",
            len(model.graph.node),
            len(_STD_PASSES),
        )

        # --- Stage 1b: Shape inference ---
        model = _run_shape_inference(model)
        shape_info = _collect_shape_info(model)
        logger.info(
            "Shape inference: %d values with known shapes",
            len(shape_info),
        )

        # --- Stage 2: Egglog equality saturation ---
        import egglog.bindings as eb

        # 1. Encode
        encoder = GraphEncoder()
        enc = encoder.encode(model.graph)
        logger.info(
            "Encoded %d graph values (%d lines of egglog)",
            len(enc.value_map),
            enc.program.count("\n") + 1,
        )

        # 2. Build egglog program: rules + graph facts + run (no extract)
        program = self._build_program(enc)
        logger.debug("Full egglog program:\n%s", program)

        # 3. Run egglog (saturation only)
        eg = eb.EGraph()
        cmds = eg.parse_program(program)
        eg.run_program(*cmds)

        # 4. Serialize e-graph → JSON
        serialized = eg.serialize([])
        data = json.loads(serialized.to_json())

        # 5. ILP-based optimal extraction (with dimension-aware costs)
        # Build egglog-var → shape mapping for the extractor
        var_shapes: dict[str, list[int]] = {}
        for onnx_name, egglog_var in enc.value_map.items():
            if onnx_name in shape_info:
                var_shapes[egglog_var] = shape_info[onnx_name]

        extractor = ILPExtractor(
            data,
            cost_multipliers=self._cost_multipliers,
            var_shapes=var_shapes,
        )

        # Map output ONNX names to their egglog variable names
        output_var_to_name: dict[str, str] = {}
        for onnx_name, egglog_var in enc.value_map.items():
            if egglog_var in set(enc.output_vars):
                output_var_to_name[egglog_var] = onnx_name

        extracted_trees = extractor.extract(enc.output_vars)
        logger.info(
            "Extracted %d graph outputs via ILP", len(extracted_trees)
        )

        if not extracted_trees:
            logger.warning("No extraction results — returning original model")
            return model

        # 6. Decode SExprNode trees → ONNX ModelProto
        named_trees = {
            output_var_to_name.get(var, var): tree
            for var, tree in extracted_trees.items()
        }
        decoder = GraphDecoder(
            original_model=model,
            attr_table=enc.attr_table,
        )
        optimized = decoder.decode_sexprs(named_trees)

        # 7. Post-extraction CSE
        optimized = eliminate_common_subexpressions(optimized)

        # 8. Validate
        try:
            onnx.checker.check_model(optimized)
        except onnx.checker.ValidationError as e:
            logger.warning("Optimized model validation warning: %s", e)

        logger.info(
            "Optimization complete: %d nodes → %d nodes",
            len(model.graph.node),
            len(optimized.graph.node),
        )
        return optimized

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_program(self, enc: EncoderResult) -> str:
        """Assemble the egglog program: rules + facts + run."""
        parts = [
            self.rules_text,
            "",
            ";; --- Graph facts (generated by encoder) ---",
            enc.program,
            "",
            f";; --- Run equality saturation ---",
            f"(run {self.max_iterations})",
        ]
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Shape inference helpers
# ---------------------------------------------------------------------------


def _run_shape_inference(model: ModelProto) -> ModelProto:
    """Run ONNX shape inference, returning the annotated model.

    Falls back to the original model if inference fails (e.g., custom ops
    or unsupported opsets).
    """
    try:
        return onnx.shape_inference.infer_shapes(model)
    except Exception as e:
        logger.warning("Shape inference failed (continuing without): %s", e)
        return model


def _extract_shape(vi: ValueInfoProto) -> list[int] | None:
    """Extract shape from a ValueInfoProto.

    Returns ``None`` if the tensor type has no shape field.
    Dynamic dimensions are represented as ``-1``.
    """
    if not vi.type.HasField("tensor_type"):
        return None
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    shape: list[int] = []
    for dim in tt.shape.dim:
        if dim.dim_value > 0:
            shape.append(dim.dim_value)
        else:
            shape.append(-1)  # dynamic or symbolic dim
    return shape if shape else None


def _collect_shape_info(model: ModelProto) -> dict[str, list[int]]:
    """Collect output shapes for all values in a shape-inferred model.

    Returns a dict mapping ONNX value names to their shapes.
    Only includes values with fully or partially known shapes.
    """
    shapes: dict[str, list[int]] = {}

    # Intermediate values (populated by shape inference)
    for vi in model.graph.value_info:
        shape = _extract_shape(vi)
        if shape:
            shapes[vi.name] = shape

    # Graph inputs
    for inp in model.graph.input:
        if inp.name not in shapes:
            shape = _extract_shape(inp)
            if shape:
                shapes[inp.name] = shape

    # Graph outputs
    for out in model.graph.output:
        if out.name not in shapes:
            shape = _extract_shape(out)
            if shape:
                shapes[out.name] = shape

    return shapes
