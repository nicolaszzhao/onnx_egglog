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
import time as _time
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
        extraction: str = "native",
    ):
        self.max_iterations = max_iterations
        self.rules_path = rules_path or _RULES_PATH
        self._rules_text: Optional[str] = None
        self._cost_multipliers = cost_multipliers
        self._extraction = extraction  # "native" or "ilp"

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

        pipeline_start = _time.perf_counter()

        # --- Stage 1: Standard onnx-optimizer ---
        t0 = _time.perf_counter()
        model = onnxoptimizer.optimize(model, _STD_PASSES)
        t1 = _time.perf_counter()
        logger.info(
            "Stage 1 (std optimizer): %d nodes after %d passes [%.3fs]",
            len(model.graph.node),
            len(_STD_PASSES),
            t1 - t0,
        )
        print(f"        [egglog] Stage 1 (std optimizer): {len(model.graph.node)} nodes [{t1-t0:.3f}s]", flush=True)

        # --- Stage 1b: Shape inference ---
        t0 = _time.perf_counter()
        model = _run_shape_inference(model)
        shape_info = _collect_shape_info(model)
        t1 = _time.perf_counter()
        logger.info(
            "Shape inference: %d values with known shapes [%.3fs]",
            len(shape_info),
            t1 - t0,
        )
        print(f"        [egglog] Stage 1b (shape inference): {len(shape_info)} shapes [{t1-t0:.3f}s]", flush=True)

        # --- Stage 2: Egglog equality saturation ---
        import egglog.bindings as eb

        # 1. Encode
        t0 = _time.perf_counter()
        encoder = GraphEncoder()
        enc = encoder.encode(model.graph)
        t1 = _time.perf_counter()
        n_lines = enc.program.count("\n") + 1
        logger.info(
            "Encoded %d graph values (%d lines of egglog) [%.3fs]",
            len(enc.value_map),
            n_lines,
            t1 - t0,
        )
        print(f"        [egglog] Encode: {len(enc.value_map)} values, {n_lines} lines [{t1-t0:.3f}s]", flush=True)

        # 2. Build egglog program: rules + graph facts + run (no extract)
        t0 = _time.perf_counter()
        program = self._build_program(enc)
        t1 = _time.perf_counter()
        logger.debug("Full egglog program:\n%s", program)
        print(f"        [egglog] Build program [{t1-t0:.3f}s]", flush=True)

        # 3. Run egglog (saturation only — extraction handled separately)
        t0 = _time.perf_counter()
        eg = eb.EGraph()
        if self._extraction == "native":
            # For native extraction, append extract commands to the program
            program_with_extract = self._build_program_with_extract(enc)
            cmds = eg.parse_program(program_with_extract)
        else:
            cmds = eg.parse_program(program)
        t_parse = _time.perf_counter() - t0
        print(f"        [egglog] Parse program [{t_parse:.3f}s]", flush=True)

        t0 = _time.perf_counter()
        run_results = eg.run_program(*cmds)
        t_sat = _time.perf_counter() - t0
        print(f"        [egglog] Run saturation ({self.max_iterations} iters) [{t_sat:.3f}s]", flush=True)

        # 4-5. Extraction (native or ILP)
        if self._extraction == "native":
            t0 = _time.perf_counter()
            extracted_trees = self._native_extract(run_results, enc)
            t1 = _time.perf_counter()
            print(f"        [egglog] Native extraction: {len(extracted_trees)} outputs [{t1-t0:.3f}s]", flush=True)
        else:
            # 4. Serialize e-graph → JSON
            t0 = _time.perf_counter()
            serialized = eg.serialize([])
            data = json.loads(serialized.to_json())
            t1 = _time.perf_counter()
            n_nodes_egraph = len(data.get("nodes", []))
            print(f"        [egglog] Serialize e-graph: {n_nodes_egraph} e-nodes [{t1-t0:.3f}s]", flush=True)

            # 5. ILP-based optimal extraction (with dimension-aware costs)
            t0 = _time.perf_counter()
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
            t1 = _time.perf_counter()
            logger.info(
                "Extracted %d graph outputs via ILP [%.3fs]", len(extracted_trees), t1 - t0
            )
            print(f"        [egglog] ILP extraction: {len(extracted_trees)} outputs [{t1-t0:.3f}s]", flush=True)

        if not extracted_trees:
            logger.warning("No extraction results — returning original model")
            print("        [egglog] WARNING: No extraction results, returning original", flush=True)
            return model

        # 6. Decode SExprNode trees → ONNX ModelProto
        t0 = _time.perf_counter()
        # For native extraction, trees are already keyed by ONNX output name
        # For ILP extraction, map from egglog var names to ONNX names
        if self._extraction == "native":
            named_trees = extracted_trees
        else:
            output_var_to_name_final: dict[str, str] = {}
            for onnx_name, egglog_var in enc.value_map.items():
                if egglog_var in set(enc.output_vars):
                    output_var_to_name_final[egglog_var] = onnx_name
            named_trees = {
                output_var_to_name_final.get(var, var): tree
                for var, tree in extracted_trees.items()
            }
        decoder = GraphDecoder(
            original_model=model,
            attr_table=enc.attr_table,
        )
        optimized = decoder.decode_sexprs(named_trees)
        t1 = _time.perf_counter()
        print(f"        [egglog] Decode to ONNX: {len(optimized.graph.node)} nodes [{t1-t0:.3f}s]", flush=True)

        # 7. Post-extraction CSE
        t0 = _time.perf_counter()
        optimized = eliminate_common_subexpressions(optimized)
        t1 = _time.perf_counter()
        print(f"        [egglog] CSE: {len(optimized.graph.node)} nodes [{t1-t0:.3f}s]", flush=True)

        # 7b. Remove unused initializers (after all fusions)
        used_inputs = set()
        for node in optimized.graph.node:
            used_inputs.update(node.input)
        unused_inits = [init for init in optimized.graph.initializer
                        if init.name not in used_inputs]
        for init in unused_inits:
            optimized.graph.initializer.remove(init)
        if unused_inits:
            print(f"        [egglog] Removed {len(unused_inits)} unused initializers", flush=True)

        # 8. Validate
        t0 = _time.perf_counter()
        try:
            onnx.checker.check_model(optimized)
        except onnx.checker.ValidationError as e:
            logger.warning("Optimized model validation warning: %s", e)
            print(f"        [egglog] WARNING: validation issue: {e}", flush=True)
        t1 = _time.perf_counter()

        total = _time.perf_counter() - pipeline_start
        logger.info(
            "Optimization complete: %d nodes → %d nodes [%.3fs total]",
            len(model.graph.node),
            len(optimized.graph.node),
            total,
        )
        print(f"        [egglog] TOTAL: {len(model.graph.node)} → {len(optimized.graph.node)} nodes [{total:.3f}s]", flush=True)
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

    def _build_program_with_extract(self, enc: EncoderResult) -> str:
        """Assemble egglog program with native extract commands for outputs."""
        parts = [
            self.rules_text,
            "",
            ";; --- Graph facts (generated by encoder) ---",
            enc.program,
            "",
            f";; --- Run equality saturation ---",
            f"(run {self.max_iterations})",
            "",
            ";; --- Extract outputs ---",
        ]
        for var in enc.output_vars:
            parts.append(f"(extract {var})")
        return "\n".join(parts)

    def _native_extract(
        self,
        run_results: list,
        enc: EncoderResult,
    ) -> dict[str, Any]:
        """Convert native egglog extraction results to SExprNode trees.

        Maps each output variable to its extracted s-expression tree,
        keyed by ONNX output name.
        """
        from .sexpr_parser import SExprNode, SExprAtom

        # run_results contains various result types; we want ExtractBest ones
        extract_results = [r for r in run_results if type(r).__name__ == "ExtractBest"]

        if len(extract_results) != len(enc.output_vars):
            logger.warning(
                "Expected %d extraction results, got %d",
                len(enc.output_vars),
                len(extract_results),
            )

        # Build output_var → ONNX name mapping
        var_to_onnx: dict[str, str] = {}
        for onnx_name, egglog_var in enc.value_map.items():
            if egglog_var in set(enc.output_vars):
                var_to_onnx[egglog_var] = onnx_name

        result: dict[str, SExprAtom] = {}
        for i, var in enumerate(enc.output_vars):
            if i >= len(extract_results):
                break
            ext = extract_results[i]
            onnx_name = var_to_onnx.get(var, var)
            # Convert TermDag to SExprNode tree
            tree = self._termdag_to_sexpr(ext.termdag, ext.term)
            result[onnx_name] = tree
            logger.debug("Extracted %s (cost=%d): %s", onnx_name, ext.cost, str(ext)[:100])

        return result

    def _termdag_to_sexpr(self, termdag, term_id: int) -> Any:
        """Convert a TermDag node to an SExprNode tree (iterative)."""
        from .sexpr_parser import SExprNode

        # Build iteratively with a stack to avoid recursion limits
        cache: dict[int, Any] = {}
        stack: list[tuple[int, bool]] = [(term_id, False)]

        while stack:
            tid, building = stack[-1]

            if tid in cache:
                stack.pop()
                continue

            node = termdag.get(tid)
            node_type = type(node).__name__

            if node_type == "TermLit":
                # Literal value (int, float, string)
                val = node.value
                val_type = type(val).__name__
                if val_type == "Int":
                    cache[tid] = int(str(val))
                elif val_type == "F64":
                    cache[tid] = float(str(val))
                elif val_type == "String":
                    s = str(val)
                    # Strip quotes if present
                    if s.startswith('"') and s.endswith('"'):
                        s = s[1:-1]
                    cache[tid] = s
                else:
                    # Fallback: try to parse
                    s = str(val)
                    try:
                        cache[tid] = int(s)
                    except ValueError:
                        try:
                            cache[tid] = float(s)
                        except ValueError:
                            cache[tid] = s
                stack.pop()
                continue

            elif node_type == "TermApp":
                if not building:
                    # First visit: check if all children cached
                    all_ready = all(c in cache for c in node.args)
                    if all_ready:
                        children = [cache[c] for c in node.args]
                        cache[tid] = SExprNode(head=node.name, children=children)
                        stack.pop()
                    else:
                        stack[-1] = (tid, True)
                        for c in reversed(node.args):
                            if c not in cache:
                                stack.append((c, False))
                else:
                    # Second visit: all children ready
                    children = [cache[c] for c in node.args]
                    cache[tid] = SExprNode(head=node.name, children=children)
                    stack.pop()
            else:
                # Unknown node type, try string repr
                cache[tid] = str(node)
                stack.pop()

        return cache[term_id]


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
    return shape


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
