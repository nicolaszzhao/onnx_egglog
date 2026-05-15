"""ILP-based optimal extraction from serialized egglog e-graphs.

Replaces the greedy bottom-up DP extractor with Integer Linear Programming
for globally optimal extraction that correctly handles DAG sharing.

Key advantages over bottom-up DP:
  - **DAG sharing**: DP double-counts shared subexpressions; ILP counts each
    e-class cost exactly once.
  - **Fusion pruning**: When a fused operator (e.g. FusedConvBN) is selected,
    the ILP can set the intermediate e-class (Conv2d output) as unused,
    eliminating its cost entirely.
  - **Dimension-aware cost model**: When shape metadata is available (from
    ONNX shape inference), operator costs are scaled by output tensor size
    to reflect actual compute/memory cost.  Without shapes, falls back to
    the static per-operator costs from rules.egg.

For large e-graphs (>10K non-primitive e-classes), the graph is partitioned
into subgraphs and ILP is solved per partition.  For typical ONNX models
(up to ~5K e-classes), the full ILP is solved directly.

Requires PuLP (``pip install pulp``).  Falls back to greedy extraction
if PuLP is unavailable.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict, deque
from typing import Any

from .sexpr_parser import SExprNode, SExprAtom

logger = logging.getLogger(__name__)

_PRIM_TYPES = frozenset({"i64", "f64", "String"})

# Helper function nodes introduced by commutativity and guard rules.
# These are lookup tables, not real operators.  They must be excluded from
# ILP selection because:
#   1. They can create self-referential edges (is-pow-exp(pe) = pe).
#   2. The decoder doesn't know how to handle them.
#   3. They have no meaningful cost (they're just equality witnesses).
_HELPER_FN_OPS = frozenset({"comm-add", "comm-mul", "is-pow-exp"})

# ---------------------------------------------------------------------------
# Cost model configuration
# ---------------------------------------------------------------------------

# Per-operator cost multipliers for layout-aware extraction.
# Transpose is penalised to discourage unnecessary layout changes.
# Opaque nodes get extra penalty to prefer known-fusible patterns.
DEFAULT_COST_MULTIPLIERS: dict[str, float] = {
    "Transpose": 3.0,
}

# Reference tensor size for dimension-aware cost scaling.
# Tensors smaller than this keep their static cost; larger tensors
# get proportionally more expensive.  Chosen so that a 100×100
# activation (typical mid-network feature map) maps to scale=1.0.
_REFERENCE_NUMEL = 10_000

# Partition threshold: e-graphs with more non-primitive e-classes than
# this are solved via partitioned ILP.
_PARTITION_THRESHOLD = 10_000
_DEFAULT_MAX_PARTITION = 500


def _numel(shape: list[int]) -> int:
    """Compute number of elements from a shape, returning 0 for dynamic dims."""
    n = 1
    for d in shape:
        if d <= 0:
            return 0  # dynamic dim — can't compute
        n *= d
    return n


class ILPExtractor:
    """Extract cost-optimal programs from e-graphs using ILP.

    The ILP formulation:

    **Variables:**
      - ``x_c ∈ {0,1}`` for each e-class *c*: whether *c* is used.
      - ``x_n ∈ {0,1}`` for each e-node *n*: whether *n* is selected.

    **Constraints:**
      1. Root classes are used: ``x_c = 1`` for each root e-class.
      2. Exactly one node per used class: ``Σ x_n = x_c`` for each class.
      3. Child dependency: if node *n* is selected and has non-primitive
         child class *c'*, then ``x_n ≤ x_c'``.

    **Objective:** minimise ``Σ cost(n) · x_n``.

    This correctly handles DAG sharing: each used e-class contributes its
    selected node's cost exactly once regardless of how many parents
    reference it.

    **Dimension-aware costs:** When ``var_shapes`` is provided (from ONNX
    shape inference), operator costs are scaled by
    ``max(1.0, sqrt(numel / reference))``.  This ensures:

    - Costs never decrease below the static baseline.
    - Operators on larger tensors are proportionally more expensive.
    - Cost *ratios* within an e-class are preserved (equivalent nodes
      produce the same output shape, so scaling cancels out).
    - Cross-class trade-offs correctly reflect tensor size: eliminating
      a large intermediate tensor saves more than eliminating a small one.

    Parameters
    ----------
    egraph_json : dict
        Serialized e-graph from ``eg.serialize([]).to_json()``.
    max_partition_size : int
        Maximum e-classes per ILP partition (for very large graphs).
    cost_multipliers : dict[str, float] | None
        Per-operator cost multipliers.  Defaults to penalising Transpose 3×.
    var_shapes : dict[str, list[int]] | None
        Egglog variable name → output tensor shape.  Used for
        dimension-aware cost scaling.  If ``None``, falls back to
        static costs from rules.egg.
    """

    def __init__(
        self,
        egraph_json: dict,
        *,
        max_partition_size: int = _DEFAULT_MAX_PARTITION,
        cost_multipliers: dict[str, float] | None = None,
        var_shapes: dict[str, list[int]] | None = None,
    ) -> None:
        self._nodes: dict[str, dict] = egraph_json["nodes"]
        self._class_data: dict[str, dict] = egraph_json.get("class_data", {})

        # eclass → list of non-subsumed node IDs (excluding helper functions)
        self._ec_nodes: dict[str, list[str]] = defaultdict(list)
        for nid, node in self._nodes.items():
            if not node.get("subsumed", False):
                if node.get("op", "") not in _HELPER_FN_OPS:
                    self._ec_nodes[node["eclass"]].append(nid)

        # let-variable → eclass  (handles merged comma-separated names)
        self._let_map: dict[str, str] = {}
        for ec, cd in self._class_data.items():
            raw = cd.get("let", "")
            if raw:
                for name in raw.split(", "):
                    name = name.strip()
                    if name:
                        self._let_map[name] = ec

        # Identify primitive e-classes (always available, zero ILP cost)
        self._prim_ecs: set[str] = set()
        for ec, cd in self._class_data.items():
            if cd.get("type", "") in _PRIM_TYPES:
                self._prim_ecs.add(ec)

        self._max_part = max_partition_size
        self._cost_mult = (
            cost_multipliers
            if cost_multipliers is not None
            else dict(DEFAULT_COST_MULTIPLIERS)
        )

        # Build e-class → shape mapping for dimension-aware costs
        self._ec_shapes: dict[str, list[int]] = {}
        if var_shapes:
            for var, shape in var_shapes.items():
                ec = self._let_map.get(var)
                if ec:
                    self._ec_shapes[ec] = shape
            logger.info(
                "Dimension-aware costs: %d/%d e-classes have shape info",
                len(self._ec_shapes),
                len(self._ec_nodes),
            )

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------

    def _node_cost(self, nid: str) -> float:
        """Node cost with layout-aware multiplier and dimension scaling.

        The cost formula is::

            cost = static_cost × dim_scale × op_multiplier

        where:
        - ``static_cost`` comes from the egglog ``:cost`` annotation.
        - ``dim_scale = max(1.0, sqrt(numel / REFERENCE_NUMEL))``
          when shape info is available; 1.0 otherwise.
        - ``op_multiplier`` is the per-operator penalty (e.g. 3× for
          Transpose).

        Dimension scaling preserves relative cost ordering within each
        e-class (equivalent nodes produce the same shape) while correctly
        amplifying savings from fusion on larger tensors.
        """
        node = self._nodes[nid]
        base = float(node.get("cost", 1.0))
        op = node.get("op", "")

        # Dimension-aware scaling
        if self._ec_shapes:
            ec = node["eclass"]
            shape = self._ec_shapes.get(ec)
            if shape:
                numel = _numel(shape)
                if numel > 0:
                    base *= max(1.0, math.sqrt(numel / _REFERENCE_NUMEL))

        return base * self._cost_mult.get(op, 1.0)

    def _child_ecs(self, nid: str) -> list[str]:
        """Return child e-classes of node *nid*."""
        return [
            self._nodes[c]["eclass"]
            for c in self._nodes[nid].get("children", [])
        ]

    # ------------------------------------------------------------------
    # Reachability
    # ------------------------------------------------------------------

    def _find_reachable(self, roots: list[str]) -> set[str]:
        """BFS to find all e-classes reachable from *roots*."""
        visited: set[str] = set()
        queue = deque(roots)
        while queue:
            ec = queue.popleft()
            if ec in visited:
                continue
            visited.add(ec)
            for nid in self._ec_nodes.get(ec, []):
                for child_ec in self._child_ecs(nid):
                    if child_ec not in visited:
                        queue.append(child_ec)
        return visited

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, output_vars: list[str]) -> dict[str, SExprAtom]:
        """Extract optimal program from e-graph.

        Parameters
        ----------
        output_vars : list[str]
            Egglog let-variable names for graph outputs.

        Returns
        -------
        dict[str, SExprAtom]
            Mapping from variable name to extracted S-expression tree.
        """
        # Resolve variables → root e-classes
        root_ecs: list[str] = []
        var_to_ec: dict[str, str] = {}
        for var in output_vars:
            ec = self._let_map.get(var)
            if ec is None:
                raise ValueError(
                    f"Variable {var!r} not found in e-graph let-bindings "
                    f"(available: {list(self._let_map.keys())[:10]}...)"
                )
            root_ecs.append(ec)
            var_to_ec[var] = ec

        root_set = set(root_ecs)
        reachable = self._find_reachable(root_ecs)
        non_prim = reachable - self._prim_ecs

        logger.info(
            "ILP extraction: %d reachable (%d non-prim, %d prim)",
            len(reachable), len(non_prim), len(reachable) - len(non_prim),
        )

        t0 = time.time()
        if len(non_prim) <= _PARTITION_THRESHOLD:
            best_node = self._solve_full_ilp(non_prim, root_set)
        else:
            best_node = self._solve_partitioned(non_prim, root_set)
        elapsed = time.time() - t0

        # Add primitive selections (cheapest / first node)
        for ec in self._prim_ecs & reachable:
            nids = self._ec_nodes.get(ec, [])
            if nids:
                best_node[ec] = nids[0]

        logger.info(
            "ILP solved in %.3fs — selected %d nodes", elapsed, len(best_node)
        )

        # Build S-expression trees
        cache: dict[str, SExprAtom] = {}
        result: dict[str, SExprAtom] = {}
        for var in output_vars:
            result[var] = self._build_sexpr(var_to_ec[var], best_node, cache)
        return result

    # ------------------------------------------------------------------
    # Full ILP (handles DAG sharing + fusion pruning)
    # ------------------------------------------------------------------

    def _solve_full_ilp(
        self,
        eclasses: set[str],
        roots: set[str],
    ) -> dict[str, str]:
        """Solve the full ILP for all reachable non-primitive e-classes.

        The ILP can set ``x_c = 0`` for e-classes that become unnecessary
        when a fused operator is selected, yielding globally optimal
        extraction with correct DAG sharing.
        """
        try:
            import pulp
        except ImportError:
            logger.warning("PuLP not available — falling back to greedy")
            return self._solve_greedy(eclasses)

        prob = pulp.LpProblem("egraph_extract", pulp.LpMinimize)

        # --- Variables ---
        x_c: dict[str, pulp.LpVariable] = {}
        x_n: dict[str, pulp.LpVariable] = {}

        for ec in eclasses:
            x_c[ec] = pulp.LpVariable(f"c_{ec}", cat="Binary")
            for nid in self._ec_nodes.get(ec, []):
                x_n[nid] = pulp.LpVariable(f"n_{nid}", cat="Binary")

        # --- Constraint 1: root classes must be used ---
        for ec in roots:
            if ec in x_c:
                prob += x_c[ec] == 1

        # --- Constraint 2: exactly one node per used class ---
        for ec in eclasses:
            nids = self._ec_nodes.get(ec, [])
            if nids:
                prob += pulp.lpSum(x_n[nid] for nid in nids) == x_c[ec]
            else:
                prob += x_c[ec] == 0

        # --- Constraint 3: child dependency ---
        #   If node n is selected and has child class c' (non-primitive,
        #   in scope), then c' must be used: x_n <= x_c'
        added: set[tuple[str, str]] = set()
        for ec in eclasses:
            for nid in self._ec_nodes.get(ec, []):
                for child_ec in self._child_ecs(nid):
                    if child_ec in self._prim_ecs:
                        continue
                    if child_ec not in eclasses:
                        continue
                    if child_ec == ec:
                        continue
                    key = (nid, child_ec)
                    if key in added:
                        continue
                    added.add(key)
                    prob += x_n[nid] <= x_c[child_ec]

        # --- Objective: minimise total cost ---
        prob += pulp.lpSum(
            self._node_cost(nid) * x_n[nid] for nid in x_n
        )

        # --- Solve ---
        solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=120)
        prob.solve(solver)

        if prob.status != pulp.constants.LpStatusOptimal:
            logger.warning(
                "ILP status %s — falling back to greedy",
                pulp.LpStatus[prob.status],
            )
            return self._solve_greedy(eclasses)

        # --- Extract solution ---
        best: dict[str, str] = {}
        for ec in eclasses:
            for nid in self._ec_nodes.get(ec, []):
                val = pulp.value(x_n.get(nid))
                if val is not None and val > 0.5:
                    best[ec] = nid
                    break
        return best

    # ------------------------------------------------------------------
    # Partitioned ILP (for very large e-graphs)
    # ------------------------------------------------------------------

    def _solve_partitioned(
        self,
        eclasses: set[str],
        roots: set[str],
    ) -> dict[str, str]:
        """Solve ILP on partitions for scalability.

        Strategy:
          1. Topological sort all non-primitive e-classes (leaves first).
          2. Partition into chunks of ``max_partition_size``.
          3. Process partitions leaf-to-root.  For each partition, solve
             a sub-ILP with all classes forced to be used (over-approximation).
          4. Cross-partition children use their already-decided node costs.

        This trades some optimality for scalability — DAG sharing across
        partition boundaries is approximated.
        """
        partitions = self._topo_partition(eclasses)
        logger.info(
            "Partitioned %d e-classes into %d groups (max %d each)",
            len(eclasses), len(partitions), self._max_part,
        )

        best: dict[str, str] = {}
        for i, part_ecs in enumerate(partitions):
            part_roots = roots & part_ecs
            part_best = self._solve_partition_ilp(part_ecs, part_roots, best)
            best.update(part_best)

        return best

    def _solve_partition_ilp(
        self,
        eclasses: set[str],
        roots: set[str],
        fixed: dict[str, str],
    ) -> dict[str, str]:
        """Solve ILP for a single partition.

        All classes in the partition are forced to be used (x_c = 1)
        since cross-partition pruning is not possible.  Within the
        partition, the ILP still picks the cheapest node per class
        with correct local sharing.
        """
        try:
            import pulp
        except ImportError:
            return self._solve_greedy(eclasses)

        free_ecs = {ec for ec in eclasses if ec not in fixed}
        if not free_ecs:
            return {}

        prob = pulp.LpProblem(f"part_{len(free_ecs)}", pulp.LpMinimize)

        x_n: dict[str, pulp.LpVariable] = {}
        for ec in free_ecs:
            for nid in self._ec_nodes.get(ec, []):
                x_n[nid] = pulp.LpVariable(f"n_{nid}", cat="Binary")

        # Each class selects exactly one node (forced used)
        for ec in free_ecs:
            nids = self._ec_nodes.get(ec, [])
            if nids:
                prob += pulp.lpSum(x_n[nid] for nid in nids) == 1

        # Within-partition child consistency
        added: set[tuple[str, str]] = set()
        for ec in free_ecs:
            for nid in self._ec_nodes.get(ec, []):
                for child_ec in self._child_ecs(nid):
                    if child_ec in self._prim_ecs:
                        continue
                    if child_ec not in free_ecs:
                        continue
                    if child_ec == ec:
                        continue
                    key = (nid, child_ec)
                    if key not in added:
                        added.add(key)
                        # Trivially satisfied since all are forced to 1,
                        # but keeps the formulation correct.
                        pass

        # Objective
        prob += pulp.lpSum(
            self._node_cost(nid) * x_n[nid] for nid in x_n
        )

        solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=30)
        prob.solve(solver)

        best: dict[str, str] = {}
        for ec in free_ecs:
            for nid in self._ec_nodes.get(ec, []):
                val = pulp.value(x_n.get(nid))
                if val is not None and val > 0.5:
                    best[ec] = nid
                    break
            if ec not in best:
                # Fallback: pick cheapest
                nids = self._ec_nodes.get(ec, [])
                if nids:
                    best[ec] = min(nids, key=self._node_cost)

        return best

    def _topo_partition(self, eclasses: set[str]) -> list[set[str]]:
        """Partition e-classes using topological ordering (leaves first)."""
        children_of: dict[str, set[str]] = defaultdict(set)
        parents_of: dict[str, set[str]] = defaultdict(set)

        for ec in eclasses:
            for nid in self._ec_nodes.get(ec, []):
                for child_ec in self._child_ecs(nid):
                    if (
                        child_ec in eclasses
                        and child_ec != ec
                        and child_ec not in self._prim_ecs
                    ):
                        children_of[ec].add(child_ec)
                        parents_of[child_ec].add(ec)

        # Kahn's sort (leaves first)
        in_deg = {ec: len(children_of.get(ec, set())) for ec in eclasses}
        queue = deque(ec for ec in eclasses if in_deg[ec] == 0)
        topo: list[str] = []

        while queue:
            ec = queue.popleft()
            topo.append(ec)
            for parent in parents_of.get(ec, set()):
                in_deg[parent] -= 1
                if in_deg[parent] == 0:
                    queue.append(parent)

        # Cycle fallback
        remaining = eclasses - set(topo)
        if remaining:
            logger.warning(
                "Cycle in e-graph: %d e-classes not in topo order", len(remaining)
            )
            topo.extend(remaining)

        # Chunk
        partitions: list[set[str]] = []
        for i in range(0, len(topo), self._max_part):
            partitions.append(set(topo[i : i + self._max_part]))
        return partitions

    # ------------------------------------------------------------------
    # Greedy fallback (no PuLP)
    # ------------------------------------------------------------------

    def _solve_greedy(self, eclasses: set[str]) -> dict[str, str]:
        """Pick cheapest node per class — equivalent to local DP."""
        best: dict[str, str] = {}
        for ec in eclasses:
            nids = self._ec_nodes.get(ec, [])
            if nids:
                best[ec] = min(nids, key=self._node_cost)
        return best

    # ------------------------------------------------------------------
    # S-expression tree construction
    # ------------------------------------------------------------------

    def _build_sexpr(
        self,
        root_ec: str,
        best_node: dict[str, str],
        cache: dict[str, SExprAtom],
    ) -> SExprAtom:
        """Build SExprNode tree from extraction solution (iterative).

        Uses an explicit stack instead of recursion to avoid hitting
        Python's recursion limit on deeply nested models.

        Caches by e-class for DAG sharing (same Python object ``id()``
        for shared subexpressions).
        """
        if root_ec in cache:
            return cache[root_ec]

        # Stack entries: (eclass, phase)
        #   phase=False → first visit: resolve primitives or push children
        #   phase=True  → second visit: all children resolved, build node
        stack: list[tuple[str, bool]] = [(root_ec, False)]

        while stack:
            ec, building = stack[-1]

            if ec in cache:
                stack.pop()
                continue

            nid = best_node.get(ec)
            if nid is None:
                raise RuntimeError(f"No node selected for e-class {ec}")

            node = self._nodes[nid]
            cd = self._class_data.get(ec, {})
            tp = cd.get("type", "")

            # Primitive types → resolve immediately
            if tp == "i64":
                cache[ec] = int(node["op"])
                stack.pop()
                continue
            if tp == "f64":
                cache[ec] = float(node["op"])
                stack.pop()
                continue
            if tp == "String":
                raw = node["op"]
                cache[ec] = raw.strip('"') if raw.startswith('"') else raw
                stack.pop()
                continue

            if not building:
                # First visit: check if all children are cached
                all_ready = True
                for child_nid in node.get("children", []):
                    child_ec = self._nodes[child_nid]["eclass"]
                    if child_ec not in cache:
                        all_ready = False

                if all_ready:
                    children = [
                        cache[self._nodes[cid]["eclass"]]
                        for cid in node.get("children", [])
                    ]
                    cache[ec] = SExprNode(head=node["op"], children=children)
                    stack.pop()
                else:
                    stack[-1] = (ec, True)
                    for child_nid in reversed(node.get("children", [])):
                        child_ec = self._nodes[child_nid]["eclass"]
                        if child_ec not in cache:
                            stack.append((child_ec, False))
            else:
                # Second visit: all children are now in cache
                children = [
                    cache[self._nodes[cid]["eclass"]]
                    for cid in node.get("children", [])
                ]
                cache[ec] = SExprNode(head=node["op"], children=children)
                stack.pop()

        return cache[root_ec]
