"""EgglogOptimizer — orchestrates the equality saturation pipeline.

Usage::

    from onnx_egglog import optimize
    optimized_model = optimize(model)

Pipeline:
    Stage 1: Standard onnx-optimizer (safe elimination + shape-aware fusion)
    Stage 2: Egglog equality saturation
        1. Encode ONNX graph → egglog program string (full attribute encoding)
        2. Load ``rules.egg`` (datatypes + rewrite rules + cost model)
        3. Combine rules + graph facts + ``(run N)``
        4. Execute via ``egglog.bindings.EGraph`` (Rust FFI)
        5. Serialize e-graph → JSON → Python-based cost extraction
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
from onnx import ModelProto

from .graph_encoder import GraphEncoder, EncoderResult
from .graph_decoder import GraphDecoder
from .egraph_extractor import EGraphExtractor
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
    """

    def __init__(
        self,
        *,
        max_iterations: int = 10,
        rules_path: Optional[Path] = None,
    ):
        self.max_iterations = max_iterations
        self.rules_path = rules_path or _RULES_PATH
        self._rules_text: Optional[str] = None

    @property
    def rules_text(self) -> str:
        if self._rules_text is None:
            self._rules_text = self.rules_path.read_text()
        return self._rules_text

    def optimize(self, model: ModelProto) -> ModelProto:
        """Run the full optimization pipeline and return the optimised model.

        Stage 1: Standard onnx-optimizer (safe passes + shape-aware Gemm fusion)
        Stage 2: Egglog equality saturation (structural fusion, no shape info)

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

        # --- Stage 2: Egglog equality saturation ---
        # Lazy import so egglog loading doesn't slow module import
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

        # 4. Serialize e-graph and extract via Python (fast path)
        serialized = eg.serialize([])
        data = json.loads(serialized.to_json())
        extractor = EGraphExtractor(data)

        # Map output ONNX names to their egglog variable names
        output_var_to_name: dict[str, str] = {}
        for onnx_name, egglog_var in enc.value_map.items():
            if egglog_var in set(enc.output_vars):
                output_var_to_name[egglog_var] = onnx_name

        extracted_trees = extractor.extract(enc.output_vars)
        logger.info("Extracted %d graph outputs via serialized e-graph",
                     len(extracted_trees))

        if not extracted_trees:
            logger.warning("No extraction results — returning original model")
            return model

        # 5. Decode SExprNode trees directly (no termdag needed)
        # Remap from egglog var names to ONNX output names
        named_trees = {
            output_var_to_name.get(var, var): tree
            for var, tree in extracted_trees.items()
        }
        decoder = GraphDecoder(
            original_model=model,
            attr_table=enc.attr_table,
        )
        optimized = decoder.decode_sexprs(named_trees)

        # 6. Post-extraction CSE
        optimized = eliminate_common_subexpressions(optimized)

        # 7. Validate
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
        """Assemble the egglog program: rules + facts + run (no extract).

        Extraction is handled by Python-based serialized e-graph extraction
        instead of egglog's ``(extract ...)`` command, which is prohibitively
        slow on large graphs.
        """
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
