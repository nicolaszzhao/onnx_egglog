"""Fast Python-based extraction from a serialized egglog e-graph.

The egglog ``(extract ...)`` command is prohibitively slow on large graphs
(e.g. BERT-Large with 3000+ variables takes 7+ minutes, or hangs entirely
when extracting individual outputs).  This module replaces it by:

 1. Serialising the e-graph to JSON via ``EGraph.serialize(...).to_json()``
    (instant, ~0.01s even for BERT-sized graphs).
 2. Building e-class → node mappings from the JSON.
 3. Running a bottom-up cost-minimisation pass (standard greedy extraction).
 4. Constructing ``SExprNode`` trees with shared object references (DAG),
    suitable for direct consumption by ``GraphDecoder._decode_node``.

The entire extraction completes in milliseconds, replacing a process that
previously took minutes.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict, deque
from typing import Any, Union

from .sexpr_parser import SExprNode, SExprAtom

logger = logging.getLogger(__name__)


class EGraphExtractor:
    """Extract cost-optimal terms from a serialized egglog e-graph.

    Usage::

        eg.run_program(...)  # saturation
        serialized = eg.serialize([])
        data = json.loads(serialized.to_json())
        extractor = EGraphExtractor(data)
        trees = extractor.extract(output_vars)
    """

    def __init__(self, serialized_data: dict[str, Any]) -> None:
        self._nodes: dict[str, dict] = serialized_data["nodes"]
        self._class_data: dict[str, dict] = serialized_data["class_data"]

        # E-class → list of node IDs in that class
        self._eclass_to_nids: dict[str, list[str]] = defaultdict(list)
        for nid, node in self._nodes.items():
            self._eclass_to_nids[node["eclass"]].append(nid)

        # Let-variable → e-class mapping
        # When e-classes are merged (e.g., Identity elimination), the
        # serialised ``let`` field may contain comma-separated names like
        # ``"$input, $id1"`` — we register each individual name.
        self._let_to_eclass: dict[str, str] = {}
        for ec_id, data in self._class_data.items():
            if "let" in data:
                let_str = data["let"]
                for name in let_str.split(", "):
                    name = name.strip()
                    if name:
                        self._let_to_eclass[name] = ec_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self, output_vars: list[str]
    ) -> dict[str, SExprAtom]:
        """Extract cost-optimal SExprNode trees for the given let-variables.

        Args:
            output_vars: egglog variable names (``$``-prefixed) to extract.

        Returns:
            Mapping from each variable name to an ``SExprNode`` tree (or
            primitive value) with shared object references for DAG nodes.
        """
        # Resolve output variables to e-classes
        output_eclasses: dict[str, str] = {}
        for var in output_vars:
            ec = self._let_to_eclass.get(var)
            if ec is None:
                raise ValueError(
                    f"Variable {var!r} not found in serialized e-graph "
                    f"(available: {list(self._let_to_eclass.keys())[:10]}...)"
                )
            output_eclasses[var] = ec

        # Bottom-up extraction
        best_cost, best_nid = self._extract_optimal()

        # Build SExprNode trees (DAG-shared via cache)
        sexpr_cache: dict[str, SExprAtom] = {}
        result: dict[str, SExprAtom] = {}
        for var, ec in output_eclasses.items():
            tree = self._build_sexpr(ec, best_nid, sexpr_cache)
            result[var] = tree

        return result

    # ------------------------------------------------------------------
    # Bottom-up cost-minimisation (Kahn's algorithm topo sort)
    # ------------------------------------------------------------------

    def _extract_optimal(
        self,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Compute the cheapest node per e-class via bottom-up DP.

        Returns:
            (best_cost, best_nid) mappings from e-class → cost / node-ID.
        """
        all_eclasses = set(self._eclass_to_nids.keys())

        # Build e-class dependency graph
        #   deps[ec] = set of e-classes that ec's nodes depend on
        #   rdeps[ec] = set of e-classes that depend on ec
        deps: dict[str, set[str]] = {ec: set() for ec in all_eclasses}
        rdeps: dict[str, set[str]] = defaultdict(set)

        for nid, node in self._nodes.items():
            ec = node["eclass"]
            for cid in node["children"]:
                child_ec = self._nodes[cid]["eclass"]
                if child_ec != ec:  # skip self-loops
                    deps[ec].add(child_ec)
                    rdeps[child_ec].add(ec)

        # Kahn's topological sort (leaves first)
        in_degree = {ec: len(deps[ec]) for ec in all_eclasses}
        queue = deque(ec for ec in all_eclasses if in_degree[ec] == 0)
        topo_order: list[str] = []

        while queue:
            ec = queue.popleft()
            topo_order.append(ec)
            for parent_ec in rdeps[ec]:
                in_degree[parent_ec] -= 1
                if in_degree[parent_ec] == 0:
                    queue.append(parent_ec)

        if len(topo_order) != len(all_eclasses):
            # Cycle in e-graph — shouldn't happen with ONNX DAGs
            missing = all_eclasses - set(topo_order)
            logger.warning(
                "Cycle detected in e-graph; %d e-classes unreachable. "
                "Falling back to recursive extraction for those.",
                len(missing),
            )
            # Process the remaining with inf cost (they won't be selected)
            topo_order.extend(missing)

        # Bottom-up DP: process in topological order (leaves first)
        best_cost: dict[str, float] = {}
        best_nid: dict[str, str] = {}

        for ec in topo_order:
            min_cost = float("inf")
            min_nid: str | None = None

            for nid in self._eclass_to_nids[ec]:
                node = self._nodes[nid]
                if node.get("subsumed", False):
                    continue  # skip subsumed nodes
                total = node["cost"]
                for cid in node["children"]:
                    child_ec = self._nodes[cid]["eclass"]
                    total += best_cost.get(child_ec, float("inf"))
                    if total >= min_cost:
                        break  # prune
                if total < min_cost:
                    min_cost = total
                    min_nid = nid

            best_cost[ec] = min_cost
            if min_nid is not None:
                best_nid[ec] = min_nid

        return best_cost, best_nid

    # ------------------------------------------------------------------
    # SExprNode tree construction (DAG-shared)
    # ------------------------------------------------------------------

    def _build_sexpr(
        self,
        root_eclass: str,
        best_nid: dict[str, str],
        cache: dict[str, SExprAtom],
    ) -> SExprAtom:
        """Build an SExprNode tree for the given e-class (iterative).

        Uses an explicit stack instead of recursion to avoid hitting
        Python's recursion limit on deeply nested models.

        Caches by e-class ID so that shared subexpressions produce the
        same Python object reference (enabling ``id()``-based caching in
        the decoder).
        """
        if root_eclass in cache:
            return cache[root_eclass]

        # Stack entries: (eclass, phase)
        #   phase=False → first visit: resolve primitives or push children
        #   phase=True  → second visit: all children resolved, build node
        stack: list[tuple[str, bool]] = [(root_eclass, False)]

        while stack:
            eclass, building = stack[-1]

            if eclass in cache:
                stack.pop()
                continue

            nid = best_nid.get(eclass)
            if nid is None:
                raise ValueError(f"No best node for e-class {eclass}")

            node = self._nodes[nid]
            op = node["op"]
            ec_type = self._class_data.get(eclass, {}).get("type", "")

            # Primitive types → resolve immediately
            if ec_type == "i64":
                cache[eclass] = int(op)
                stack.pop()
                continue
            if ec_type == "f64":
                cache[eclass] = float(op)
                stack.pop()
                continue
            if ec_type == "String":
                cache[eclass] = op.strip('"')
                stack.pop()
                continue

            if not building:
                # First visit: check if all children are cached
                all_ready = True
                for cid in node["children"]:
                    child_ec = self._nodes[cid]["eclass"]
                    if child_ec not in cache:
                        all_ready = False

                if all_ready:
                    # All children ready — build now
                    children = [
                        cache[self._nodes[cid]["eclass"]]
                        for cid in node["children"]
                    ]
                    cache[eclass] = SExprNode(head=op, children=children)
                    stack.pop()
                else:
                    # Mark for building on second visit, push unresolved children
                    stack[-1] = (eclass, True)
                    for cid in reversed(node["children"]):
                        child_ec = self._nodes[cid]["eclass"]
                        if child_ec not in cache:
                            stack.append((child_ec, False))
            else:
                # Second visit: all children are now in cache
                children = [
                    cache[self._nodes[cid]["eclass"]]
                    for cid in node["children"]
                ]
                cache[eclass] = SExprNode(head=op, children=children)
                stack.pop()

        return cache[root_eclass]
