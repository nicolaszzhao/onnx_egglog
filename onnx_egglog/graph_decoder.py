"""Egglog extraction output → ONNX graph decoder.

Converts an extracted S-expression (from egglog's extractor) back into a
valid ONNX GraphProto.  Handles:

 - Materialisation of fused operators (FusedConvBN → single Conv with
   recomputed weights).
 - Attribute reconstruction from encoded parameters.
 - Weight fusion arithmetic (BN fold, bias merge).
 - Topological ordering of the output graph.
"""

from __future__ import annotations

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
    """Decode egglog extraction S-expression(s) into an ONNX graph."""

    # Original model for weight data and metadata
    original_model: ModelProto

    # Encoder's attribute side-table
    attr_table: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Built during decoding
    _nodes: list[NodeProto] = field(default_factory=list)
    _new_initializers: list[TensorProto] = field(default_factory=list)
    _value_counter: int = 0
    _decoded_cache: dict[int, str] = field(default_factory=dict)

    def decode(self, extracted_sexprs: dict[str, str]) -> ModelProto:
        """Build an optimised ONNX model from extracted S-expressions.

        Args:
            extracted_sexprs: mapping from output-name → S-expression string.

        Returns:
            New ONNX ModelProto with the optimised graph.
        """
        self._nodes = []
        self._new_initializers = []
        self._value_counter = 0
        self._decoded_cache = {}

        output_map: dict[str, str] = {}  # original output name → decoded value name

        for orig_name, sexpr_str in extracted_sexprs.items():
            tree = parse_sexpr(sexpr_str)
            val_name = self._decode_node(tree)
            output_map[orig_name] = val_name

        # Build new graph
        orig_graph = self.original_model.graph
        init_map = {t.name: t for t in orig_graph.initializer}

        # Merge original initializers + new fused ones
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

        return new_model

    # ------------------------------------------------------------------
    # Recursive decode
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
        return tree.children[0]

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
        a = self._decode_node(tree.children[0])
        b = self._decode_node(tree.children[1])
        axis = tree.children[2]
        output_name = self._fresh_name("concat")
        self._nodes.append(helper.make_node("Concat", [a, b], [output_name], axis=axis))
        return output_name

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

    def _dec_Slice(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        attr_id = tree.children[1]
        attrs = self.attr_table.get(attr_id, {})
        inputs_list = attrs.get("_inputs", [])
        output_name = self._fresh_name("slice")
        all_inputs = [input_val] + inputs_list[1:]  # Replace first input with decoded
        self._nodes.append(helper.make_node("Slice", all_inputs, [output_name]))
        return output_name

    def _dec_Resize(self, tree: SExprNode) -> str:
        input_val = self._decode_node(tree.children[0])
        attr_id = tree.children[1]
        attrs = self.attr_table.get(attr_id, {})
        inputs_list = attrs.get("_inputs", [])
        output_name = self._fresh_name("resize")
        all_inputs = [input_val] + inputs_list[1:]
        node = helper.make_node("Resize", all_inputs, [output_name])
        # Reconstruct attributes
        for k, v in attrs.items():
            if k.startswith("_"):
                continue
            if isinstance(v, int):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, float):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, str):
                node.attribute.append(helper.make_attribute(k, v))
        self._nodes.append(node)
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

    def _dec_Opaque1(self, tree: SExprNode) -> str:
        op_type = tree.children[0]
        input_val = self._decode_node(tree.children[1])
        attr_id = tree.children[2]
        return self._rebuild_opaque(op_type, [input_val], attr_id)

    def _dec_Opaque2(self, tree: SExprNode) -> str:
        op_type = tree.children[0]
        in1 = self._decode_node(tree.children[1])
        in2 = self._decode_node(tree.children[2])
        attr_id = tree.children[3]
        return self._rebuild_opaque(op_type, [in1, in2], attr_id)

    def _dec_Opaque3(self, tree: SExprNode) -> str:
        op_type = tree.children[0]
        in1 = self._decode_node(tree.children[1])
        in2 = self._decode_node(tree.children[2])
        in3 = self._decode_node(tree.children[3])
        attr_id = tree.children[4]
        return self._rebuild_opaque(op_type, [in1, in2, in3], attr_id)

    def _dec_OpaqueN(self, tree: SExprNode) -> str:
        op_type = tree.children[0]
        attr_id = tree.children[1]
        return self._rebuild_opaque(op_type, [], attr_id)

    def _rebuild_opaque(self, op_type: str, inputs: list[str], attr_id: str) -> str:
        attrs = self.attr_table.get(attr_id, {})
        output_name = self._fresh_name(op_type.lower())
        node = helper.make_node(op_type, inputs, [output_name])
        for k, v in attrs.items():
            if k.startswith("_"):
                continue
            if isinstance(v, int):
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
        for init in self.original_model.graph.initializer:
            if init.name == name:
                return numpy_helper.to_array(init)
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
