"""Post-extraction Common Subexpression Elimination (CSE).

Egglog's extractor produces trees — shared subexpressions may be
duplicated.  This pass deduplicates identical nodes to restore DAG
sharing, which is critical for models with skip connections (ResNet)
and attention patterns (BERT).

The algorithm:
  1. Topologically traverse the ONNX graph.
  2. Hash each node by (op_type, sorted_attributes, input_names).
  3. If a node matches an already-seen hash, redirect all consumers
     to the canonical node's output and remove the duplicate.
"""

from __future__ import annotations

import hashlib
from typing import Any

import onnx
from onnx import GraphProto, ModelProto, NodeProto, helper


def _hash_node(node: NodeProto) -> str:
    """Compute a deterministic hash for a node based on its structure."""
    parts = [node.op_type]
    parts.extend(node.input)
    for attr in sorted(node.attribute, key=lambda a: a.name):
        parts.append(f"{attr.name}={_attr_value(attr)}")
    key = "|".join(parts)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _attr_value(attr: onnx.AttributeProto) -> str:
    """Stringify an attribute value for hashing."""
    if attr.type == onnx.AttributeProto.INT:
        return str(attr.i)
    if attr.type == onnx.AttributeProto.FLOAT:
        return f"{attr.f:.10g}"
    if attr.type == onnx.AttributeProto.INTS:
        return str(list(attr.ints))
    if attr.type == onnx.AttributeProto.FLOATS:
        return str(list(attr.floats))
    if attr.type == onnx.AttributeProto.STRING:
        s = attr.s
        return s.decode("utf-8") if isinstance(s, bytes) else s
    return str(attr)


def eliminate_common_subexpressions(model: ModelProto) -> ModelProto:
    """Remove duplicate nodes from the graph, redirecting consumers.

    Args:
        model: ONNX model (may be modified in place).

    Returns:
        The model with duplicates removed.
    """
    graph = model.graph

    # Map: hash → canonical output name
    seen: dict[str, str] = {}

    # Map: old output name → canonical output name (for redirecting)
    redirect: dict[str, str] = {}

    nodes_to_keep: list[NodeProto] = []

    for node in graph.node:
        # Apply redirections to this node's inputs
        new_inputs = [redirect.get(inp, inp) for inp in node.input]
        for i, new_inp in enumerate(new_inputs):
            if node.input[i] != new_inp:
                node.input[i] = new_inp

        h = _hash_node(node)

        if h in seen and len(node.output) == 1:
            # Duplicate — redirect this node's output to the canonical one
            redirect[node.output[0]] = seen[h]
        else:
            nodes_to_keep.append(node)
            if len(node.output) == 1:
                seen[h] = node.output[0]

    # Apply redirections to graph outputs
    for out in graph.output:
        if out.name in redirect:
            out.name = redirect[out.name]

    # Replace nodes
    del graph.node[:]
    graph.node.extend(nodes_to_keep)

    return model
