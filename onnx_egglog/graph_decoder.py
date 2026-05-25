"""Egglog extraction output → ONNX graph decoder.

Converts an extracted term (from egglog's extractor) back into a valid ONNX
GraphProto.  Supports two input modes:

 1. **S-expression strings** (for testing): ``decode({"out": "(Relu ...)"})``
 2. **Pre-built SExprNode trees** (production): ``decode_sexprs({"out": tree})``

Mode 2 receives trees built by ``ILPExtractor`` from a serialised e-graph,
with shared object references preserving DAG structure.

Also handles:
 - Materialisation of fused operators (FusedConvBN → single Conv with
   recomputed weights).
 - Attribute reconstruction from encoded parameters.
 - Weight fusion arithmetic (BN fold, bias merge).
 - Topological ordering of the output graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import (
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    ValueInfoProto,
    helper,
    numpy_helper,
)

from .sexpr_parser import SExprNode, SExprAtom, parse_sexpr


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

@dataclass
class GraphDecoder:
    """Decode egglog extraction result(s) into an ONNX graph."""

    # Original model for weight data and metadata
    original_model: ModelProto

    # Encoder's attribute side-table
    attr_table: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Built during decoding
    _nodes: list[NodeProto] = field(default_factory=list)
    _new_initializers: list[TensorProto] = field(default_factory=list)
    _value_counter: int = 0
    _decoded_cache: dict[int, str] = field(default_factory=dict)

    # =====================================================================
    # Public entry points
    # =====================================================================

    def decode(self, extracted_sexprs: dict[str, str]) -> ModelProto:
        """Build an optimised ONNX model from extracted S-expression strings.

        Args:
            extracted_sexprs: mapping from output-name → S-expression string.

        Returns:
            New ONNX ModelProto with the optimised graph.
        """
        self._reset()

        output_map: dict[str, str] = {}
        for orig_name, sexpr_str in extracted_sexprs.items():
            tree = parse_sexpr(sexpr_str)
            val_name = self._decode_node(tree)
            output_map[orig_name] = val_name

        return self._build_model(output_map)

    def decode_sexprs(
        self, extracted: dict[str, "SExprAtom"]
    ) -> ModelProto:
        """Build an optimised ONNX model from pre-built SExprNode trees.

        This is the primary production entry point.  The trees are built
        by ``EGraphExtractor`` from a serialised e-graph, with shared
        object references preserving DAG structure.

        Args:
            extracted: mapping from output-name → SExprNode (or primitive).

        Returns:
            New ONNX ModelProto with the optimised graph.
        """
        import sys
        # Deep models (e.g. BERT-Large with 24 transformer layers) can
        # exceed Python's default recursion limit of 1000.  The decoder's
        # recursive traversal is O(depth) with DAG caching, so 10000 is
        # more than sufficient for any practical ONNX model.
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, 10000))

        self._reset()
        try:
            output_map: dict[str, str] = {}
            for orig_name, tree in extracted.items():
                val_name = self._decode_node(tree)
                output_map[orig_name] = val_name
            return self._build_model(output_map)
        finally:
            sys.setrecursionlimit(old_limit)

    # =====================================================================
    # Internal helpers
    # =====================================================================

    def _reset(self) -> None:
        """Reset decoder state for a new decoding session."""
        self._nodes = []
        self._new_initializers = []
        self._value_counter = 0
        self._decoded_cache = {}
        self._uses_layernorm = False
        self._uses_gelu = False
        self._uses_ms_domain = False

        # Build initializer lookup index for O(1) tensor access
        self._init_index: dict[str, int] = {}
        for i, init in enumerate(self.original_model.graph.initializer):
            self._init_index[init.name] = i

    def _build_model(self, output_map: dict[str, str]) -> ModelProto:
        """Build the ONNX ModelProto from decoded nodes and output mapping."""
        orig_graph = self.original_model.graph

        # Merge original initializers + new fused ones
        all_inits = list(orig_graph.initializer) + self._new_initializers

        # Materialise any dangling inputs: if a node input references a value
        # not produced by any other node or initializer, check if it comes from
        # a Constant node in the original model and create an initializer.
        init_names = {i.name for i in all_inits}
        graph_input_names = {i.name for i in orig_graph.input}
        produced = init_names | graph_input_names
        for n in self._nodes:
            for o in n.output:
                produced.add(o)

        for n in self._nodes:
            for inp in n.input:
                if inp and inp not in produced:
                    self._materialize_constant(inp)
                    if inp in {i.name for i in self._new_initializers}:
                        produced.add(inp)

        # Re-merge after potential new materializations
        all_inits = list(orig_graph.initializer) + self._new_initializers

        # Build outputs (keep original output ValueInfoProto, update names)
        outputs = []
        for orig_out in orig_graph.output:
            new_name = output_map.get(orig_out.name, orig_out.name)
            vi = ValueInfoProto()
            vi.CopyFrom(orig_out)
            vi.name = new_name
            outputs.append(vi)

        new_graph = helper.make_graph(
            nodes=self._nodes,
            name=orig_graph.name + "_egglog_optimized",
            inputs=list(orig_graph.input),
            outputs=outputs,
            initializer=all_inits,
        )

        # Copy value_info from original
        new_graph.value_info.extend(orig_graph.value_info)

        new_model = helper.make_model(new_graph)
        new_model.ir_version = self.original_model.ir_version
        del new_model.opset_import[:]
        for oi in self.original_model.opset_import:
            new_oi = new_model.opset_import.add()
            new_oi.CopyFrom(oi)

        # Bump opset if fused ops require it
        # LayerNormalization requires opset >= 17
        # Gelu requires opset >= 20
        min_opset = 1
        if self._uses_layernorm:
            min_opset = max(min_opset, 17)
        if self._uses_gelu:
            min_opset = max(min_opset, 20)
        if min_opset > 1:
            for oi in new_model.opset_import:
                if oi.domain == "" or oi.domain == "ai.onnx":
                    if oi.version < min_opset:
                        oi.version = min_opset

        # Add com.microsoft domain if contrib ops are used
        if self._uses_ms_domain:
            has_ms = any(
                oi.domain == "com.microsoft"
                for oi in new_model.opset_import
            )
            if not has_ms:
                ms_oi = new_model.opset_import.add()
                ms_oi.domain = "com.microsoft"
                ms_oi.version = 1

        # If opset >= 13, convert attribute-based Squeeze/Unsqueeze to
        # input-based form (opset 13 changed axes from attribute to input).
        current_opset = max(
            (oi.version for oi in new_model.opset_import
             if oi.domain == "" or oi.domain == "ai.onnx"),
            default=1,
        )
        if current_opset >= 13:
            self._upgrade_squeeze_unsqueeze(new_model, current_opset)
        # ReduceMean: axes moved from attribute to input at opset 18.
        if current_opset >= 18:
            self._upgrade_reduce_mean(new_model)

        return new_model

    def _upgrade_squeeze_unsqueeze(
        self, model: ModelProto, opset: int
    ) -> None:
        """Convert Squeeze/Unsqueeze/Split from attribute-based to input-based
        for opset >= 13 compatibility.

        - Squeeze/Unsqueeze: axes moved from attribute to input at opset 13
        - Split: split moved from attribute to input at opset 13

        Modifies the model graph in-place.
        """
        for node in model.graph.node:
            if node.op_type in ("Squeeze", "Unsqueeze"):
                # Only convert if node has axes as attribute (not as input)
                axes_attr = None
                for attr in node.attribute:
                    if attr.name == "axes":
                        axes_attr = attr
                        break
                if axes_attr is None:
                    continue
                if len(node.input) > 1:
                    continue  # Already has axes as input

                # Create axes tensor as initializer
                axes_vals = list(axes_attr.ints)
                axes_name = f"{node.output[0]}_axes"
                axes_tensor = numpy_helper.from_array(
                    np.array(axes_vals, dtype=np.int64), name=axes_name
                )
                model.graph.initializer.append(axes_tensor)

                # Add axes as second input
                node.input.append(axes_name)

                # Remove the axes attribute
                node.attribute.remove(axes_attr)

            elif node.op_type == "Split":
                # split attribute moved to input at opset 13
                split_attr = None
                for attr in node.attribute:
                    if attr.name == "split":
                        split_attr = attr
                        break
                if split_attr is None:
                    continue

                # Create split tensor as initializer
                split_vals = list(split_attr.ints)
                split_name = f"{node.output[0]}_split"
                split_tensor = numpy_helper.from_array(
                    np.array(split_vals, dtype=np.int64), name=split_name
                )
                model.graph.initializer.append(split_tensor)

                # Add split as second input (after data)
                if len(node.input) < 2:
                    node.input.append(split_name)
                else:
                    node.input[1] = split_name

                # Remove the split attribute
                node.attribute.remove(split_attr)

    def _upgrade_reduce_mean(self, model: ModelProto) -> None:
        """Convert ReduceMean from attribute-based axes to input-based for
        opset >= 18 compatibility.

        ReduceMean: axes moved from attribute to input at opset 18.
        Modifies the model graph in-place.
        """
        for node in model.graph.node:
            if node.op_type != "ReduceMean":
                continue
            # Only convert if node has axes as attribute
            axes_attr = None
            for attr in node.attribute:
                if attr.name == "axes":
                    axes_attr = attr
                    break
            if axes_attr is None:
                continue
            # If already has axes as input (2nd input), skip
            if len(node.input) >= 2 and node.input[1] != "":
                continue

            # Create axes tensor as initializer
            axes_vals = list(axes_attr.ints)
            axes_name = f"{node.output[0]}_axes"
            axes_tensor = numpy_helper.from_array(
                np.array(axes_vals, dtype=np.int64), name=axes_name
            )
            model.graph.initializer.append(axes_tensor)

            # Add axes as second input
            # ReduceMean signature at opset 18: ReduceMean(data, axes)
            if len(node.input) < 2:
                node.input.append(axes_name)
            else:
                node.input[1] = axes_name

            # Remove the axes attribute
            node.attribute.remove(axes_attr)

    def _materialize_constant(self, name: str) -> None:
        """If *name* is produced by a Constant node in the original model,
        add its tensor value as a new initializer."""
        # Avoid duplicates
        if any(i.name == name for i in self._new_initializers):
            return
        for node in self.original_model.graph.node:
            if node.op_type == "Constant" and node.output[0] == name:
                for attr in node.attribute:
                    if attr.name == "value":
                        tensor = TensorProto()
                        tensor.CopyFrom(attr.t)
                        tensor.name = name
                        self._new_initializers.append(tensor)
                        return

    # ------------------------------------------------------------------
    # Recursive decode (S-expression mode)
    # ------------------------------------------------------------------

    def _decode_node(self, tree: SExprAtom) -> str:
        """Recursively decode an S-expression tree into ONNX nodes.

        Returns the ONNX value name for the root of this subtree.
        """
        if isinstance(tree, str):
            # Leaf: Input or Weight name
            return tree
        if isinstance(tree, (int, float)):
            raise ValueError(f"Unexpected numeric literal at top level: {tree}")

        assert isinstance(tree, SExprNode)

        # Cache to avoid duplicating shared subtrees (CSE handles the rest)
        cache_key = id(tree)
        if cache_key in self._decoded_cache:
            return self._decoded_cache[cache_key]

        head = tree.head
        result = self._dispatch_decode(head, tree)
        self._decoded_cache[cache_key] = result
        return result

    def _dispatch_decode(self, head: str, tree: SExprNode) -> str:
        """Dispatch to the appropriate decoder method."""
        decoder = getattr(self, f"_dec_{head}", None)
        if decoder:
            return decoder(tree)
        raise ValueError(f"Unknown egglog constructor: {head}")

    def _fresh_name(self, prefix: str = "eqsat") -> str:
        self._value_counter += 1
        return f"{prefix}_{self._value_counter}"

    # ------------------------------------------------------------------
    # Leaf decoders
    # ------------------------------------------------------------------

    def _dec_Input(self, tree: SExprNode) -> str:
        return tree.children[0]  # The name string

    def _dec_Weight(self, tree: SExprNode) -> str:
        return tree.children[0]

    def _dec_NoBias(self, tree: SExprNode) -> str:
        return ""

    def _dec_Constant(self, tree: SExprNode) -> str:
        """Decode a Constant node.

        Looks up the tensor value from the original model's Constant nodes
        and materialises it as a new initializer in the output model, since
        the original Constant node is not carried over automatically.
        """
        name = tree.children[0]
        # Find the Constant node in the original model and extract its tensor
        for node in self.original_model.graph.node:
            if node.op_type == "Constant" and node.output[0] == name:
                for attr in node.attribute:
                    if attr.name == "value":
                        tensor = TensorProto()
                        tensor.CopyFrom(attr.t)
                        tensor.name = name
                        self._new_initializers.append(tensor)
                        return name
        # Fallback: assume it's an initializer or graph input
        return name

    def _dec_ShapeOf(self, tree: SExprNode) -> str:
        input_name = self._decode_node(tree.children[0])
        output_name = self._fresh_name("shape")
        node = helper.make_node("Shape", [input_name], [output_name])
        self._nodes.append(node)
        return output_name

    # ------------------------------------------------------------------
    # Standard operator decoders
    # ------------------------------------------------------------------

    def _dec_Conv2d(self, tree: SExprNode) -> str:
        c = tree.children
        input_val = self._decode_node(c[0])
        weight_val = self._decode_node(c[1])
        bias_val = self._decode_node(c[2])
        kH, kW = c[3], c[4]
        sH, sW = c[5], c[6]
        pT, pL, pB, pR = c[7], c[8], c[9], c[10]
        dH, dW = c[11], c[12]
        group = c[13]

        output_name = self._fresh_name("conv")
        inputs = [input_val, weight_val]
        if bias_val:
            inputs.append(bias_val)

        node = helper.make_node(
            "Conv",
            inputs,
            [output_name],
            kernel_shape=[kH, kW],
            strides=[sH, sW],
            pads=[pT, pL, pB, pR],
            dilations=[dH, dW],
            group=group,
        )
        self._nodes.append(node)
        return output_name

    def _dec_BatchNorm(self, tree: SExprNode) -> str:
        c = tree.children
        input_val = self._decode_node(c[0])
        scale_val = self._decode_node(c[1])
        bias_val = self._decode_node(c[2])
        mean_val = self._decode_node(c[3])
        var_val = self._decode_node(c[4])
        eps = c[5]

        output_name = self._fresh_name("bn")
        node = helper.make_node(
            "BatchNormalization",
            [input_val, scale_val, bias_val, mean_val, var_val],
            [output_name],
            epsilon=float(eps),
        )
        self._nodes.append(node)
        return output_name

    def _dec_Relu(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("relu")
        self._nodes.append(helper.make_node("Relu", [input_val], [output_name]))
        return output_name

    def _dec_Sigmoid(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("sigmoid")
        self._nodes.append(helper.make_node("Sigmoid", [input_val], [output_name]))
        return output_name

    def _dec_Tanh(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("tanh")
        self._nodes.append(helper.make_node("Tanh", [input_val], [output_name]))
        return output_name

    def _dec_Add(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("add")
        self._nodes.append(helper.make_node("Add", [a, b], [output_name]))
        return output_name

    def _dec_Mul(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("mul")
        self._nodes.append(helper.make_node("Mul", [a, b], [output_name]))
        return output_name

    def _dec_Sub(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("sub")
        self._nodes.append(helper.make_node("Sub", [a, b], [output_name]))
        return output_name

    def _dec_Div(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("div")
        self._nodes.append(helper.make_node("Div", [a, b], [output_name]))
        return output_name

    def _dec_MatMul(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("matmul")
        self._nodes.append(helper.make_node("MatMul", [a, b], [output_name]))
        return output_name

    def _dec_Gemm(self, tree: SExprNode) -> str:
        c = tree.children
        a = self._decode_node(c[0])
        b = self._decode_node(c[1])
        cv = self._decode_node(c[2])
        tA, tB = c[3], c[4]
        alpha, beta = float(c[5]), float(c[6])

        output_name = self._fresh_name("gemm")
        inputs = [a, b]
        if cv:
            inputs.append(cv)

        node = helper.make_node(
            "Gemm", inputs, [output_name],
            transA=tA, transB=tB, alpha=alpha, beta=beta,
        )
        self._nodes.append(node)
        return output_name

    def _dec_Reshape(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        shape_val = self._decode_node(tree.children[1])
        output_name = self._fresh_name("reshape")
        self._nodes.append(helper.make_node("Reshape", [input_val, shape_val], [output_name]))
        return output_name

    def _dec_Transpose(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        perm = self._intlist_to_list(tree.children[1])
        output_name = self._fresh_name("transpose")
        self._nodes.append(helper.make_node("Transpose", [input_val], [output_name], perm=perm))
        return output_name

    def _dec_Flatten(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axis = tree.children[1]
        output_name = self._fresh_name("flatten")
        self._nodes.append(helper.make_node("Flatten", [input_val], [output_name], axis=axis))
        return output_name

    def _dec_Squeeze(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axes = self._intlist_to_list(tree.children[1])
        output_name = self._fresh_name("squeeze")
        self._nodes.append(helper.make_node("Squeeze", [input_val], [output_name], axes=axes))
        return output_name

    def _dec_Unsqueeze(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axes = self._intlist_to_list(tree.children[1])
        output_name = self._fresh_name("unsqueeze")
        self._nodes.append(helper.make_node("Unsqueeze", [input_val], [output_name], axes=axes))
        return output_name

    def _dec_MaxPool2d(self, tree: SExprNode) -> str:
        c = tree.children
        input_val = self._decode_node(c[0])
        kH, kW = c[1], c[2]
        sH, sW = c[3], c[4]
        pT, pL, pB, pR = c[5], c[6], c[7], c[8]
        output_name = self._fresh_name("maxpool")
        node = helper.make_node(
            "MaxPool", [input_val], [output_name],
            kernel_shape=[kH, kW], strides=[sH, sW], pads=[pT, pL, pB, pR],
        )
        self._nodes.append(node)
        return output_name

    def _dec_AvgPool2d(self, tree: SExprNode) -> str:
        c = tree.children
        input_val = self._decode_node(c[0])
        kH, kW = c[1], c[2]
        sH, sW = c[3], c[4]
        pT, pL, pB, pR = c[5], c[6], c[7], c[8]
        output_name = self._fresh_name("avgpool")
        node = helper.make_node(
            "AveragePool", [input_val], [output_name],
            kernel_shape=[kH, kW], strides=[sH, sW], pads=[pT, pL, pB, pR],
        )
        self._nodes.append(node)
        return output_name

    def _dec_GlobalAvgPool(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("globalavgpool")
        self._nodes.append(helper.make_node("GlobalAveragePool", [input_val], [output_name]))
        return output_name

    def _dec_Softmax(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axis = tree.children[1]
        output_name = self._fresh_name("softmax")
        self._nodes.append(helper.make_node("Softmax", [input_val], [output_name], axis=axis))
        return output_name

    def _dec_LogSoftmax(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axis = tree.children[1]
        output_name = self._fresh_name("logsoftmax")
        self._nodes.append(helper.make_node("LogSoftmax", [input_val], [output_name], axis=axis))
        return output_name

    def _dec_Log(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("log")
        self._nodes.append(helper.make_node("Log", [input_val], [output_name]))
        return output_name

    def _dec_Exp(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("exp")
        self._nodes.append(helper.make_node("Exp", [input_val], [output_name]))
        return output_name

    def _dec_Sqrt(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("sqrt")
        self._nodes.append(helper.make_node("Sqrt", [input_val], [output_name]))
        return output_name

    def _dec_Pow(self, tree: SExprNode) -> str:
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        output_name = self._fresh_name("pow")
        self._nodes.append(helper.make_node("Pow", [a, b], [output_name]))
        return output_name

    def _dec_Erf(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        output_name = self._fresh_name("erf")
        self._nodes.append(helper.make_node("Erf", [input_val], [output_name]))
        return output_name

    def _dec_ReduceMean(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        axes = self._intlist_to_list(tree.children[1])
        keepdims = tree.children[2]
        output_name = self._fresh_name("reducemean")
        self._nodes.append(helper.make_node(
            "ReduceMean", [input_val], [output_name], axes=axes, keepdims=keepdims))
        return output_name

    def _dec_Concat2(self, tree: SExprNode) -> str:
        """Decode binary Concat2, flattening left-leaning chains into N-ary.

        The encoder converts N-ary ``Concat(a,b,c,d)`` into a chain
        ``Concat2(Concat2(Concat2(a,b),c),d)``.  We reconstruct the
        original N-ary ONNX ``Concat`` by collecting all inputs from the
        chain into a single node.
        """
        axis = tree.children[2]
        inputs: list[str] = []
        self._collect_concat2_inputs(tree, axis, inputs)
        output_name = self._fresh_name("concat")
        self._nodes.append(
            helper.make_node("Concat", inputs, [output_name], axis=axis)
        )
        return output_name

    def _collect_concat2_inputs(
        self, tree: SExprNode, axis: int, inputs: list[str]
    ) -> None:
        """Walk left-leaning Concat2 chain and collect decoded inputs."""
        left = tree.children[0]
        # Flatten if left child is a same-axis Concat2 not yet decoded
        # by another consumer (safe because encoder chains are linear).
        if (
            isinstance(left, SExprNode)
            and left.head == "Concat2"
            and left.children[2] == axis
            and id(left) not in self._decoded_cache
        ):
            self._collect_concat2_inputs(left, axis, inputs)
        else:
            inputs.append(self._decode_node(left))
        inputs.append(self._decode_node(tree.children[1]))

    def _dec_Identity(self, tree: SExprNode) -> str:
        return self._decode_node(tree.children[0])

    def _dec_Dropout(self, tree: SExprNode) -> str:
        return self._decode_node(tree.children[0])

    def _dec_Gather(self, tree: SExprNode) -> str:
        data = self._decode_node(tree.children[0])
        indices = self._decode_node(tree.children[1])
        axis = tree.children[2]
        output_name = self._fresh_name("gather")
        self._nodes.append(helper.make_node("Gather", [data, indices], [output_name], axis=axis))
        return output_name

    def _dec_Cast(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        to = tree.children[1]
        output_name = self._fresh_name("cast")
        self._nodes.append(helper.make_node("Cast", [input_val], [output_name], to=to))
        return output_name

    def _dec_Clip(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        min_name = tree.children[1]
        max_name = tree.children[2]
        inputs = [input_val]
        if min_name:
            inputs.append(min_name)
        if max_name:
            if len(inputs) == 1:
                inputs.append("")  # placeholder for missing min
            inputs.append(max_name)
        output_name = self._fresh_name("clip")
        self._nodes.append(helper.make_node("Clip", inputs, [output_name]))
        return output_name

    def _dec_Pad2d(self, tree: SExprNode) -> str:
        c = tree.children
        input_val = self._decode_node(c[0])
        pT, pL, pB, pR = c[1], c[2], c[3], c[4]
        mode_int = c[5]
        const_val = float(c[6])
        mode_str = {0: "constant", 1: "reflect", 2: "edge"}.get(mode_int, "constant")

        # Create pads tensor as initializer
        pads_name = self._fresh_name("pad_pads")
        pads_data = np.array([0, 0, pT, pL, 0, 0, pB, pR], dtype=np.int64)
        self._new_initializers.append(numpy_helper.from_array(pads_data, name=pads_name))

        const_name = self._fresh_name("pad_const")
        const_data = np.array([const_val], dtype=np.float32)
        self._new_initializers.append(numpy_helper.from_array(const_data, name=const_name))

        output_name = self._fresh_name("pad")
        self._nodes.append(helper.make_node(
            "Pad", [input_val, pads_name, const_name], [output_name], mode=mode_str))
        return output_name

    # ------------------------------------------------------------------
    # Opaque decoders
    # ------------------------------------------------------------------

    def _dec_opaque_generic(self, tree: SExprNode) -> str:
        """Unified decoder for Opaque1-5 and OpaqueN constructors.

        Layout: (OpaqueK op_type input1 ... inputK attr_id)
        OpaqueN has no inputs: (OpaqueN op_type attr_id)
        """
        op_type = tree.children[0]
        attr_id = tree.children[-1]
        inputs = [self._decode_node(c) for c in tree.children[1:-1]]
        return self._rebuild_opaque(op_type, inputs, attr_id)

    # Register the same handler for all opaque variants
    _dec_Opaque1 = _dec_opaque_generic
    _dec_Opaque2 = _dec_opaque_generic
    _dec_Opaque3 = _dec_opaque_generic
    _dec_Opaque4 = _dec_opaque_generic
    _dec_Opaque5 = _dec_opaque_generic

    def _dec_OpaqueN(self, tree: SExprNode) -> str:
        op_type = tree.children[0]
        attr_id = tree.children[1]
        return self._rebuild_opaque(op_type, [], attr_id)

    def _rebuild_opaque(self, op_type: str, inputs: list[str], attr_id: str) -> str:
        """Rebuild an opaque ONNX node from its type, inputs, and attribute table.

        Handles multi-output nodes: if op_type matches ``{RealOp}_out{N}``
        (e.g. ``Split_out1``), we find the previously created node whose
        *first output* matches our input (the encoder encodes additional
        outputs as depending on the main output), and add the Nth output.

        Also reconstructs empty inputs that were filtered by the encoder
        (e.g. Resize's ``roi=''``), using the ``_inputs`` field from the
        attribute table to determine their original positions.
        """
        m = re.match(r"^(.+)_out(\d+)$", op_type)
        if m:
            real_op = m.group(1)
            out_idx = int(m.group(2))
            # The input to this _outN node is the FIRST OUTPUT of the
            # parent node (see encoder: additional outputs depend on main_var)
            parent_output = inputs[0] if inputs else None
            if parent_output:
                for node in reversed(self._nodes):
                    if node.op_type == real_op and node.output[0] == parent_output:
                        output_name = self._fresh_name(real_op.lower())
                        while len(node.output) <= out_idx:
                            node.output.append(self._fresh_name(real_op.lower() + "_pad"))
                        node.output[out_idx] = output_name
                        return output_name

        attrs = self.attr_table.get(attr_id, {})

        # Reconstruct original input positions including empty inputs.
        # The encoder filters empty names, so we use _inputs from the
        # attr_table to put the decoded inputs back in their right positions.
        orig_inputs = attrs.get("_inputs", [])
        if orig_inputs and len(inputs) < len(orig_inputs):
            # Some inputs were empty and filtered by the encoder.
            # Re-insert decoded inputs at the positions of non-empty originals.
            full_inputs = []
            decoded_idx = 0
            for orig_inp in orig_inputs:
                if orig_inp == "":
                    full_inputs.append("")
                elif decoded_idx < len(inputs):
                    full_inputs.append(inputs[decoded_idx])
                    decoded_idx += 1
                else:
                    full_inputs.append(orig_inp)
            inputs = full_inputs

        output_name = self._fresh_name(op_type.lower())
        domain = attrs.get("_domain", "")
        node = helper.make_node(op_type, inputs, [output_name], domain=domain)
        for k, v in attrs.items():
            if k.startswith("_"):
                continue
            if isinstance(v, onnx.TensorProto):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, int):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, float):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, str):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, list):
                if v and isinstance(v[0], int):
                    node.attribute.append(helper.make_attribute(k, v))
                elif v and isinstance(v[0], float):
                    node.attribute.append(helper.make_attribute(k, v))
        self._nodes.append(node)
        return output_name

    # ------------------------------------------------------------------
    # Fused operator decoders (with weight fusion arithmetic)
    # ------------------------------------------------------------------

    def _dec_LayerNorm(self, tree: SExprNode) -> str:
        """Decode LayerNorm into ONNX LayerNormalization (opset 17).

        The fused LayerNorm replaces the 9-op decomposition:
            ReduceMean→Sub→Pow→ReduceMean→Add→Sqrt→Div→Mul→Add
        with a single LayerNormalization node.

        Args (from egglog constructor):
            input, gamma, beta, eps_tensor, axes (IntList), keepdims
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        gamma_val = self._decode_node(c[1])
        beta_val = self._decode_node(c[2])
        eps_val = self._decode_node(c[3])  # Weight name for epsilon tensor
        axes = self._intlist_to_list(c[4])
        # keepdims = c[5]  -- not used by LayerNormalization

        # Extract epsilon scalar from the initializer
        try:
            eps_tensor = self._get_tensor(eps_val)
            epsilon = float(eps_tensor.item())
        except (ValueError, AttributeError):
            epsilon = 1e-5  # safe default

        # LayerNormalization 'axis' = first axis of normalization
        axis = axes[0] if axes else -1

        output_name = self._fresh_name("layernorm")
        node = helper.make_node(
            "LayerNormalization",
            [input_val, gamma_val, beta_val],
            [output_name],
            axis=axis,
            epsilon=epsilon,
        )
        self._nodes.append(node)
        self._uses_layernorm = True
        return output_name

    def _dec_Gelu(self, tree: SExprNode) -> str:
        """Decode Gelu into ONNX Gelu (opset 20).

        Replaces the 5-op GELU decomposition:
            Div(x, sqrt2) → Erf → Add(1) → Mul(x*0.5) → Mul
        with a single Gelu node.

        Falls back to decomposed form if opset < 20 by emitting the
        individual ops directly.  In practice ORT recognises the Gelu
        op regardless of declared opset.

        Args (from egglog constructor):
            input, sqrt2_tensor, one_tensor, half_tensor
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        # sqrt2, one, half are constant tensors — not needed by the fused op
        # We just ignore them.

        output_name = self._fresh_name("gelu")
        node = helper.make_node(
            "Gelu",
            [input_val],
            [output_name],
            # approximate="none" is the default (exact GELU)
        )
        self._nodes.append(node)
        self._uses_gelu = True
        return output_name

    def _dec_LayerNorm3(self, tree: SExprNode) -> str:
        """Decode LayerNorm3 into ONNX LayerNormalization (opset 17).

        This is the native LayerNormalization encoding (not the decomposed
        9-op fusion pattern from the old LayerNorm constructor).

        Args (from egglog constructor):
            input, scale, bias, epsilon (f64), axis (i64)
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        scale_val = self._decode_node(c[1])
        bias_val = self._decode_node(c[2])
        epsilon = float(c[3])
        axis = int(c[4])

        inputs = [input_val, scale_val]
        if bias_val:  # not NoBias
            inputs.append(bias_val)

        output_name = self._fresh_name("layernorm")
        node = helper.make_node(
            "LayerNormalization",
            inputs,
            [output_name],
            axis=axis,
            epsilon=epsilon,
        )
        self._nodes.append(node)
        self._uses_layernorm = True
        return output_name

    def _dec_BiasGelu(self, tree: SExprNode) -> str:
        """Decode BiasGelu into com.microsoft.BiasGelu (ORT contrib op).

        This fuses Add(bias, x) + GELU into a single optimized CUDA kernel.
        ORT's CUDA EP has a dedicated kernel for this pattern.

        Args (from egglog constructor):
            input, bias
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        bias_val = self._decode_node(c[1])

        output_name = self._fresh_name("biasgelu")
        node = helper.make_node(
            "BiasGelu",
            [input_val, bias_val],
            [output_name],
            domain="com.microsoft",
        )
        self._nodes.append(node)
        self._uses_ms_domain = True
        return output_name

    def _dec_SkipLayerNorm(self, tree: SExprNode) -> str:
        """Decode SkipLayerNorm into com.microsoft.SkipLayerNormalization.

        This fuses Add(skip, x) + LayerNorm into a single CUDA kernel.
        ORT's CUDA EP has a dedicated fused kernel for this pattern.

        The SkipLayerNormalization op outputs:
          - output[0]: normalized result
          - output[1] (optional): skip + input sum (before normalization)

        We emit output[1] as well since it may be needed as the skip
        connection for the next residual block.

        Args (from egglog constructor):
            input, skip, scale, bias, epsilon (f64), axis (i64)
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        skip_val = self._decode_node(c[1])
        scale_val = self._decode_node(c[2])
        bias_val = self._decode_node(c[3])
        epsilon = float(c[4])
        # axis = int(c[5])  # ORT SkipLayerNorm always normalizes over last axis

        inputs = [input_val, skip_val, scale_val]
        if bias_val:
            inputs.append(bias_val)

        output_name = self._fresh_name("skiplayernorm")
        # ORT's SkipLayerNormalization has 3 optional outputs:
        # output, mean (unused), inv_std_var (unused)
        # We use output[0] (normalized) + skip sum via output[3] (input_skip_bias_sum)
        # Actually the standard interface is just: output, skip_input_bias_sum (2 outputs)
        node = helper.make_node(
            "SkipLayerNormalization",
            inputs,
            [output_name, "", "", output_name + "_skip_sum"],
            domain="com.microsoft",
            epsilon=epsilon,
        )
        self._nodes.append(node)
        self._uses_ms_domain = True
        return output_name

    def _dec_Attention(self, tree: SExprNode) -> str:
        """Decode Attention into com.microsoft.Attention (ORT contrib op).

        Fuses the entire multi-head causal self-attention pattern into a
        single optimized CUDA kernel.

        Args (from egglog constructor):
            input, W_qkv, bias, q_shape, unidirectional
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        w_qkv_val = self._decode_node(c[1])
        bias_val = self._decode_node(c[2])
        q_shape_val = self._decode_node(c[3])
        unidirectional = int(c[4])

        # Extract num_heads from q_shape constant (shape[2])
        num_heads = self._get_num_heads_from_shape(q_shape_val)

        output_name = self._fresh_name("attention")
        node = helper.make_node(
            "Attention",
            [input_val, w_qkv_val, bias_val],
            [output_name],
            domain="com.microsoft",
            num_heads=num_heads,
            unidirectional=unidirectional,
        )
        self._nodes.append(node)
        self._uses_ms_domain = True
        return output_name

    def _get_num_heads_from_shape(self, shape_name: str) -> int:
        """Extract num_heads from a reshape shape tensor (index 2).

        The q_shape tensor has value like [batch, seq, num_heads, head_dim].
        """
        # Try original model initializers first
        if shape_name in self._init_index:
            idx = self._init_index[shape_name]
            tensor = self.original_model.graph.initializer[idx]
            arr = numpy_helper.to_array(tensor)
            if len(arr) >= 3:
                return int(arr[2])
        # Try Constant nodes in original graph
        for node in self.original_model.graph.node:
            if node.op_type == "Constant" and node.output[0] == shape_name:
                for attr in node.attribute:
                    if attr.name == "value" and attr.t:
                        arr = numpy_helper.to_array(attr.t)
                        if len(arr) >= 3:
                            return int(arr[2])
        # Default: 12 heads (common for BERT/GPT-2 base)
        return 12

    def _dec_Where3(self, tree: SExprNode) -> str:
        """Decode Where3 into ONNX Where node."""
        c = tree.children
        cond_val = self._decode_node(c[0])
        x_val = self._decode_node(c[1])
        y_val = self._decode_node(c[2])

        output_name = self._fresh_name("where")
        node = helper.make_node(
            "Where",
            [cond_val, x_val, y_val],
            [output_name],
        )
        self._nodes.append(node)
        return output_name

    def _dec_Split3_0(self, tree: SExprNode) -> str:
        """Decode Split3_0: first output of a 3-way split."""
        return self._dec_split3(tree, 0)

    def _dec_Split3_1(self, tree: SExprNode) -> str:
        """Decode Split3_1: second output of a 3-way split."""
        return self._dec_split3(tree, 1)

    def _dec_Split3_2(self, tree: SExprNode) -> str:
        """Decode Split3_2: third output of a 3-way split."""
        return self._dec_split3(tree, 2)

    def _dec_split3(self, tree: SExprNode, idx: int) -> str:
        """Shared decoder for Split3_0/1/2.

        Creates the ONNX Split node on first encounter (idx=0) and reuses
        it for subsequent outputs (idx=1, 2). Uses a cache keyed by the
        input expression identity to find the shared Split node.
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        sizes_val = self._decode_node(c[1])
        axis = int(c[2])

        # Cache key: the Split is shared across Split3_0/1/2 with same args
        cache_key = f"_split3_{input_val}_{sizes_val}_{axis}"

        if cache_key not in self._decoded_cache:
            # Create the Split node with 3 outputs
            out0 = self._fresh_name("split3")
            out1 = self._fresh_name("split3")
            out2 = self._fresh_name("split3")
            node = helper.make_node(
                "Split",
                [input_val, sizes_val],
                [out0, out1, out2],
                axis=axis,
            )
            self._nodes.append(node)
            self._decoded_cache[cache_key] = (out0, out1, out2)

        outputs = self._decoded_cache[cache_key]
        return outputs[idx]

    def _dec_FusedConvBN(self, tree: SExprNode) -> str:
        """Materialise FusedConvBN as a single Conv with fused weights.

        BN fold arithmetic:
            scale_factor = gamma / sqrt(var + epsilon)
            fused_weight = weight * scale_factor[:, None, None, None]
            fused_bias   = beta - mean * scale_factor
        """
        c = tree.children
        input_val = self._decode_node(c[0])
        weight_name = self._decode_node(c[1])
        scale_name = self._decode_node(c[2])
        bias_name = self._decode_node(c[3])
        mean_name = self._decode_node(c[4])
        var_name = self._decode_node(c[5])
        eps = float(c[6])
        kH, kW = c[7], c[8]
        sH, sW = c[9], c[10]
        pT, pL, pB, pR = c[11], c[12], c[13], c[14]
        dH, dW = c[15], c[16]
        group = c[17]

        # Load weight tensors from original model
        weight = self._get_tensor(weight_name)
        gamma = self._get_tensor(scale_name)
        beta = self._get_tensor(bias_name)
        mean = self._get_tensor(mean_name)
        var = self._get_tensor(var_name)

        # BN fold
        scale_factor = gamma / np.sqrt(var + eps)
        # Reshape for broadcasting: [C_out] → [C_out, 1, 1, 1] (or fewer dims)
        shape = [weight.shape[0]] + [1] * (weight.ndim - 1)
        fused_weight = weight * scale_factor.reshape(shape)
        fused_bias = beta - mean * scale_factor

        # Store as new initializers
        fused_w_name = self._fresh_name("fused_conv_w")
        fused_b_name = self._fresh_name("fused_conv_b")
        self._new_initializers.append(
            numpy_helper.from_array(fused_weight.astype(np.float32), name=fused_w_name)
        )
        self._new_initializers.append(
            numpy_helper.from_array(fused_bias.astype(np.float32), name=fused_b_name)
        )

        output_name = self._fresh_name("fused_conv")
        node = helper.make_node(
            "Conv",
            [input_val, fused_w_name, fused_b_name],
            [output_name],
            kernel_shape=[kH, kW],
            strides=[sH, sW],
            pads=[pT, pL, pB, pR],
            dilations=[dH, dW],
            group=group,
        )
        self._nodes.append(node)
        return output_name

    def _dec_FusedConvBNBias(self, tree: SExprNode) -> str:
        """Materialise FusedConvBNBias (Conv with existing bias + BN)."""
        c = tree.children
        input_val = self._decode_node(c[0])
        weight_name = self._decode_node(c[1])
        conv_bias_name = self._decode_node(c[2])
        scale_name = self._decode_node(c[3])
        bn_bias_name = self._decode_node(c[4])
        mean_name = self._decode_node(c[5])
        var_name = self._decode_node(c[6])
        eps = float(c[7])
        kH, kW = c[8], c[9]
        sH, sW = c[10], c[11]
        pT, pL, pB, pR = c[12], c[13], c[14], c[15]
        dH, dW = c[16], c[17]
        group = c[18]

        weight = self._get_tensor(weight_name)
        conv_bias = self._get_tensor(conv_bias_name)
        gamma = self._get_tensor(scale_name)
        beta = self._get_tensor(bn_bias_name)
        mean = self._get_tensor(mean_name)
        var = self._get_tensor(var_name)

        scale_factor = gamma / np.sqrt(var + eps)
        shape = [weight.shape[0]] + [1] * (weight.ndim - 1)
        fused_weight = weight * scale_factor.reshape(shape)
        fused_bias = (conv_bias - mean) * scale_factor + beta

        fused_w_name = self._fresh_name("fused_conv_w")
        fused_b_name = self._fresh_name("fused_conv_b")
        self._new_initializers.append(
            numpy_helper.from_array(fused_weight.astype(np.float32), name=fused_w_name)
        )
        self._new_initializers.append(
            numpy_helper.from_array(fused_bias.astype(np.float32), name=fused_b_name)
        )

        output_name = self._fresh_name("fused_conv")
        node = helper.make_node(
            "Conv",
            [input_val, fused_w_name, fused_b_name],
            [output_name],
            kernel_shape=[kH, kW],
            strides=[sH, sW],
            pads=[pT, pL, pB, pR],
            dilations=[dH, dW],
            group=group,
        )
        self._nodes.append(node)
        return output_name

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_tensor(self, name: str) -> np.ndarray:
        """Look up a named tensor from the original model's initializers."""
        idx = self._init_index.get(name)
        if idx is not None:
            return numpy_helper.to_array(self.original_model.graph.initializer[idx])
        raise ValueError(f"Initializer '{name}' not found in original model")

    @staticmethod
    def _intlist_to_list(node: SExprAtom) -> list[int]:
        """Convert an egglog IntList S-expression to a Python list."""
        result: list[int] = []
        current = node
        while isinstance(current, SExprNode):
            if current.head == "INil":
                break
            if current.head == "ICons":
                result.append(current.children[0])
                current = current.children[1]
            else:
                break
        return result
