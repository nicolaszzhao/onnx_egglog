"""ONNX graph → egglog program string encoder.

Converts an ONNX GraphProto into a sequence of egglog ``(let ...)``
statements with full attribute encoding.  Each ONNX value name becomes an
egglog global variable (``$``-prefixed, sanitised).

A side-table (``attr_table``) maps opaque attribute IDs back to their
original ONNX attribute dictionaries so the decoder can reconstruct
attributes for operators that use opaque encoding (Slice, Resize, etc.).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import NodeProto, GraphProto, TensorProto

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]")


def _sanitize(name: str) -> str:
    """Turn an ONNX value name into a valid egglog global variable.

    Egglog v2.0.0 globals must start with ``$``.
    """
    safe = _SANITIZE_RE.sub("_", name)
    if not safe or safe[0].isdigit():
        safe = "v_" + safe
    return f"${safe}"


def _get_attr(node: NodeProto, name: str, default: Any = None) -> Any:
    """Get an attribute value from an ONNX node by name."""
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.INT:
                return attr.i
            if attr.type == onnx.AttributeProto.FLOAT:
                return attr.f
            if attr.type == onnx.AttributeProto.INTS:
                return list(attr.ints)
            if attr.type == onnx.AttributeProto.FLOATS:
                return list(attr.floats)
            if attr.type == onnx.AttributeProto.STRING:
                return attr.s.decode("utf-8") if isinstance(attr.s, bytes) else attr.s
            if attr.type == onnx.AttributeProto.STRINGS:
                return [s.decode("utf-8") if isinstance(s, bytes) else s for s in attr.strings]
    return default


def _ints_to_intlist(vals: list[int]) -> str:
    """Encode a Python int list as egglog IntList.

    ``[0, 2, 3, 1]`` → ``(ICons 0 (ICons 2 (ICons 3 (ICons 1 (INil)))))``
    """
    s = "(INil)"
    for v in reversed(vals):
        s = f"(ICons {v} {s})"
    return s


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

@dataclass
class EncoderResult:
    """Result of encoding an ONNX graph."""

    program: str
    """Egglog program text (``let`` statements for every value)."""

    output_vars: list[str]
    """Egglog variable names for the graph outputs."""

    attr_table: dict[str, dict[str, Any]]
    """Opaque attr-id → original ONNX attributes (for Slice, Resize, etc.)."""

    weight_names: set[str]
    """Set of initializer names referenced by the graph."""

    value_map: dict[str, str]
    """ONNX value name → egglog variable name."""


@dataclass
class GraphEncoder:
    """Encodes an ONNX GraphProto into an egglog program string."""

    attr_table: dict[str, dict[str, Any]] = field(default_factory=dict)
    _attr_counter: int = 0
    _pending_split3: tuple | None = None

    def encode(self, graph: GraphProto) -> EncoderResult:
        lines: list[str] = []
        value_map: dict[str, str] = {}  # ONNX name → egglog var
        init_names: set[str] = set()

        # --- Collect initializer names ---
        for init in graph.initializer:
            init_names.add(init.name)

        # --- Graph inputs (non-initializer) ---
        for inp in graph.input:
            name = inp.name
            var = _sanitize(name)
            if name in init_names:
                lines.append(f"(let {var} (Weight \"{name}\"))")
            else:
                lines.append(f"(let {var} (Input \"{name}\"))")
            value_map[name] = var

        # --- Initializers not in graph.input ---
        for init in graph.initializer:
            if init.name not in value_map:
                var = _sanitize(init.name)
                lines.append(f"(let {var} (Weight \"{init.name}\"))")
                value_map[init.name] = var

        # --- Nodes (topological order assumed by ONNX spec) ---
        for node in graph.node:
            self._pending_split3 = None
            expr = self._encode_node(node, value_map)

            # Handle Split3 special case (3-output split encoded natively)
            if expr is None and self._pending_split3 is not None:
                data, sizes, axis = self._pending_split3
                for i, output_name in enumerate(node.output):
                    if not output_name:
                        continue
                    var = _sanitize(output_name)
                    lines.append(
                        f"(let {var} (Split3_{i} {data} {sizes} {axis}))"
                    )
                    value_map[output_name] = var
                continue

            # Assign each output to a variable
            for i, output_name in enumerate(node.output):
                if not output_name:
                    continue
                var = _sanitize(output_name)
                if i == 0:
                    lines.append(f"(let {var} {expr})")
                else:
                    # Multi-output: additional outputs depend on the MAIN
                    # output (first output) so the decoder always creates the
                    # primary node before encountering the extra outputs.
                    main_var = value_map[node.output[0]]
                    lines.append(
                        f"(let {var} (Opaque1 \"{node.op_type}_out{i}\" "
                        f"{main_var} \"{output_name}\"))"
                    )
                value_map[output_name] = var

        # --- Graph outputs ---
        output_vars = []
        for out in graph.output:
            var = value_map.get(out.name)
            if var is None:
                raise ValueError(f"Graph output '{out.name}' not found in value map")
            output_vars.append(var)

        return EncoderResult(
            program="\n".join(lines),
            output_vars=output_vars,
            attr_table=dict(self.attr_table),
            weight_names=init_names,
            value_map=dict(value_map),
        )

    # ------------------------------------------------------------------
    # Per-op encoding
    # ------------------------------------------------------------------

    def _encode_node(self, node: NodeProto, vm: dict[str, str]) -> str:
        """Encode a single ONNX node as an egglog constructor application."""
        op = node.op_type
        inputs = [vm.get(name, f"(Weight \"{name}\")") for name in node.input if name]

        # Dispatch by op type
        encoder = getattr(self, f"_enc_{op}", None)
        if encoder is not None:
            return encoder(node, inputs)

        # Fallback: opaque encoding
        return self._enc_opaque(node, inputs)

    # --- Convolution ---
    def _enc_Conv(self, node: NodeProto, inputs: list[str]) -> str:
        kernel = _get_attr(node, "kernel_shape", [1, 1])
        strides = _get_attr(node, "strides", [1, 1])
        pads = _get_attr(node, "pads", [0, 0, 0, 0])
        dilations = _get_attr(node, "dilations", [1, 1])
        group = _get_attr(node, "group", 1)

        # Ensure 2D (take first 2 for higher dims)
        kH, kW = kernel[0], kernel[1] if len(kernel) > 1 else kernel[0]
        sH, sW = strides[0], strides[1] if len(strides) > 1 else strides[0]
        dH, dW = dilations[0], dilations[1] if len(dilations) > 1 else dilations[0]

        if len(pads) >= 4:
            pT, pL, pB, pR = pads[0], pads[1], pads[2], pads[3]
        elif len(pads) == 2:
            pT, pL, pB, pR = pads[0], pads[1], pads[0], pads[1]
        else:
            pT = pL = pB = pR = 0

        bias = inputs[2] if len(inputs) > 2 else "(NoBias)"

        return (
            f"(Conv2d {inputs[0]} {inputs[1]} {bias} "
            f"{kH} {kW} {sH} {sW} {pT} {pL} {pB} {pR} {dH} {dW} {group})"
        )

    # --- BatchNormalization ---
    def _enc_BatchNormalization(self, node: NodeProto, inputs: list[str]) -> str:
        eps = _get_attr(node, "epsilon", 1e-5)
        # inputs: X, scale, B, input_mean, input_var
        return (
            f"(BatchNorm {inputs[0]} {inputs[1]} {inputs[2]} "
            f"{inputs[3]} {inputs[4]} {eps})"
        )

    # --- Activations ---
    def _enc_Relu(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Relu {inputs[0]})"

    def _enc_Sigmoid(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Sigmoid {inputs[0]})"

    def _enc_Tanh(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Tanh {inputs[0]})"

    # --- Arithmetic ---
    def _enc_Add(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Add {inputs[0]} {inputs[1]})"

    def _enc_Mul(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Mul {inputs[0]} {inputs[1]})"

    def _enc_Sub(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Sub {inputs[0]} {inputs[1]})"

    def _enc_Div(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Div {inputs[0]} {inputs[1]})"

    # --- Linear algebra ---
    def _enc_MatMul(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(MatMul {inputs[0]} {inputs[1]})"

    def _enc_Gemm(self, node: NodeProto, inputs: list[str]) -> str:
        tA = _get_attr(node, "transA", 0)
        tB = _get_attr(node, "transB", 0)
        alpha = _get_attr(node, "alpha", 1.0)
        beta = _get_attr(node, "beta", 1.0)
        c_input = inputs[2] if len(inputs) > 2 else "(NoBias)"
        return f"(Gemm {inputs[0]} {inputs[1]} {c_input} {tA} {tB} {alpha} {beta})"

    # --- Shape manipulation ---
    def _enc_Reshape(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Reshape {inputs[0]} {inputs[1]})"

    def _enc_Transpose(self, node: NodeProto, inputs: list[str]) -> str:
        perm = _get_attr(node, "perm")
        if perm is None:
            # Default: reverse all axes — encode as opaque
            return self._enc_opaque(node, inputs)
        return f"(Transpose {inputs[0]} {_ints_to_intlist(perm)})"

    def _enc_Flatten(self, node: NodeProto, inputs: list[str]) -> str:
        axis = _get_attr(node, "axis", 1)
        return f"(Flatten {inputs[0]} {axis})"

    def _enc_Squeeze(self, node: NodeProto, inputs: list[str]) -> str:
        # Opset 13+: axes is a second input; opset <13: axes is attribute
        if len(inputs) > 1:
            # Can't encode dynamic axes in IntList, use opaque
            return self._enc_opaque(node, inputs)
        axes = _get_attr(node, "axes", [])
        return f"(Squeeze {inputs[0]} {_ints_to_intlist(axes)})"

    def _enc_Unsqueeze(self, node: NodeProto, inputs: list[str]) -> str:
        if len(inputs) > 1:
            return self._enc_opaque(node, inputs)
        axes = _get_attr(node, "axes", [])
        return f"(Unsqueeze {inputs[0]} {_ints_to_intlist(axes)})"

    # --- Pooling ---
    def _enc_MaxPool(self, node: NodeProto, inputs: list[str]) -> str:
        kernel = _get_attr(node, "kernel_shape", [1, 1])
        strides = _get_attr(node, "strides", [1, 1])
        pads = _get_attr(node, "pads", [0, 0, 0, 0])
        kH, kW = kernel[0], kernel[1] if len(kernel) > 1 else kernel[0]
        sH, sW = strides[0], strides[1] if len(strides) > 1 else strides[0]
        if len(pads) >= 4:
            pT, pL, pB, pR = pads[0], pads[1], pads[2], pads[3]
        elif len(pads) == 2:
            pT, pL, pB, pR = pads[0], pads[1], pads[0], pads[1]
        else:
            pT = pL = pB = pR = 0
        return f"(MaxPool2d {inputs[0]} {kH} {kW} {sH} {sW} {pT} {pL} {pB} {pR})"

    def _enc_AveragePool(self, node: NodeProto, inputs: list[str]) -> str:
        kernel = _get_attr(node, "kernel_shape", [1, 1])
        strides = _get_attr(node, "strides", [1, 1])
        pads = _get_attr(node, "pads", [0, 0, 0, 0])
        kH, kW = kernel[0], kernel[1] if len(kernel) > 1 else kernel[0]
        sH, sW = strides[0], strides[1] if len(strides) > 1 else strides[0]
        if len(pads) >= 4:
            pT, pL, pB, pR = pads[0], pads[1], pads[2], pads[3]
        elif len(pads) == 2:
            pT, pL, pB, pR = pads[0], pads[1], pads[0], pads[1]
        else:
            pT = pL = pB = pR = 0
        return f"(AvgPool2d {inputs[0]} {kH} {kW} {sH} {sW} {pT} {pL} {pB} {pR})"

    def _enc_GlobalAveragePool(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(GlobalAvgPool {inputs[0]})"

    # --- Normalization ---
    def _enc_Softmax(self, node: NodeProto, inputs: list[str]) -> str:
        axis = _get_attr(node, "axis", -1)
        return f"(Softmax {inputs[0]} {axis})"

    def _enc_LogSoftmax(self, node: NodeProto, inputs: list[str]) -> str:
        axis = _get_attr(node, "axis", -1)
        return f"(LogSoftmax {inputs[0]} {axis})"

    def _enc_Log(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Log {inputs[0]})"

    def _enc_Exp(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Exp {inputs[0]})"

    def _enc_Sqrt(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Sqrt {inputs[0]})"

    def _enc_Pow(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Pow {inputs[0]} {inputs[1]})"

    def _enc_Erf(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Erf {inputs[0]})"

    # --- Reduction ---
    def _enc_ReduceMean(self, node: NodeProto, inputs: list[str]) -> str:
        axes = _get_attr(node, "axes", [])
        keepdims = _get_attr(node, "keepdims", 1)
        if not axes and len(inputs) > 1:
            return self._enc_opaque(node, inputs)
        return f"(ReduceMean {inputs[0]} {_ints_to_intlist(axes)} {keepdims})"

    # --- Concat ---
    def _enc_Concat(self, node: NodeProto, inputs: list[str]) -> str:
        axis = _get_attr(node, "axis", 0)
        if len(inputs) == 1:
            return inputs[0]
        # Build binary tree: Concat2(Concat2(a, b), c)
        result = f"(Concat2 {inputs[0]} {inputs[1]} {axis})"
        for i in range(2, len(inputs)):
            result = f"(Concat2 {result} {inputs[i]} {axis})"
        return result

    # --- No-ops ---
    def _enc_Identity(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Identity {inputs[0]})"

    def _enc_Dropout(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Dropout {inputs[0]})"

    # --- Pad ---
    def _enc_Pad(self, node: NodeProto, inputs: list[str]) -> str:
        # Opset 11+: pads and constant_value are inputs (not attributes).
        # Always encode as opaque since pad values are dynamic inputs.
        return self._enc_opaque(node, inputs)

    # --- Gather ---
    def _enc_Gather(self, node: NodeProto, inputs: list[str]) -> str:
        axis = _get_attr(node, "axis", 0)
        return f"(Gather {inputs[0]} {inputs[1]} {axis})"

    # --- Cast ---
    def _enc_Cast(self, node: NodeProto, inputs: list[str]) -> str:
        to = _get_attr(node, "to", 1)
        return f"(Cast {inputs[0]} {to})"

    # --- Clip ---
    def _enc_Clip(self, node: NodeProto, inputs: list[str]) -> str:
        min_name = node.input[1] if len(node.input) > 1 and node.input[1] else ""
        max_name = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        return f"(Clip {inputs[0]} \"{min_name}\" \"{max_name}\")"

    # --- Shape ---
    def _enc_Shape(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(ShapeOf {inputs[0]})"

    # --- LayerNormalization ---
    def _enc_LayerNormalization(self, node: NodeProto, inputs: list[str]) -> str:
        eps = _get_attr(node, "epsilon", 1e-5)
        axis = _get_attr(node, "axis", -1)
        # inputs: X, Scale, Bias (optional)
        x = inputs[0]
        scale = inputs[1] if len(inputs) > 1 else "(NoBias)"
        bias = inputs[2] if len(inputs) > 2 else "(NoBias)"
        return f"(LayerNorm3 {x} {scale} {bias} {eps} {axis})"

    # --- Constant ---
    def _enc_Constant(self, node: NodeProto, inputs: list[str]) -> str:
        # Use the output name as identifier
        name = node.output[0] if node.output else "const"
        return f'(Constant "{name}")'

    # --- Where (conditional select) ---
    def _enc_Where(self, _node: NodeProto, inputs: list[str]) -> str:
        return f"(Where3 {inputs[0]} {inputs[1]} {inputs[2]})"

    # --- Split (3 outputs on fixed axis) ---
    def _enc_Split(self, node: NodeProto, inputs: list[str]) -> str | None:
        """Encode Split with 3 outputs as Split3_0/1/2 constructors.

        Returns None to signal the caller to use custom multi-output handling.
        For splits with != 3 outputs, falls back to opaque encoding.
        """
        if len(node.output) != 3:
            return self._enc_opaque(node, inputs)
        axis = _get_attr(node, "axis", 0)
        # inputs[0] = data, inputs[1] = split sizes (optional in older opsets)
        data = inputs[0]
        sizes = inputs[1] if len(inputs) > 1 else '(Constant "no_split_sizes")'
        # Return a special marker that the caller will handle
        # We need to produce 3 expressions, one per output.
        # Use _SPLIT3_MARKER to communicate this to _encode_node caller.
        self._pending_split3 = (data, sizes, axis)
        return None  # Signal: caller handles multi-output

    # ------------------------------------------------------------------
    # Opaque fallback
    # ------------------------------------------------------------------

    def _enc_opaque(self, node: NodeProto, inputs: list[str]) -> str:
        attr_id = self._register_attrs(node)
        n = len(inputs)

        if n == 0:
            return f'(OpaqueN "{node.op_type}" "{attr_id}")'

        if n > 5:
            # For ops with 6+ inputs, encode first 5 and drop the rest.
            # The decoder reconstructs dropped inputs from attr_table["_inputs"],
            # but those use original ONNX names which may be stale if egglog
            # rewrites upstream ops.  Emit a warning so this is not silent.
            logger.warning(
                "Op '%s' (%s) has %d inputs; only the first 5 are tracked by "
                "egglog. Inputs %s will use original names in the decoded graph.",
                node.name or node.op_type,
                node.op_type,
                n,
                list(node.input[5:]),
            )
            n = 5

        constructor = f"Opaque{n}"
        args = [f'"{node.op_type}"'] + inputs[:n] + [f'"{attr_id}"']
        return f"({constructor} {' '.join(args)})"

    def _register_attrs(self, node: NodeProto) -> str:
        """Store all attributes for a node under a unique ID."""
        attr_id = f"attrs_{self._attr_counter}"
        self._attr_counter += 1
        attrs: dict[str, Any] = {"_op_type": node.op_type, "_domain": node.domain}
        # Store all input names for decoder reconstruction
        attrs["_inputs"] = list(node.input)
        attrs["_outputs"] = list(node.output)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.INT:
                attrs[attr.name] = attr.i
            elif attr.type == onnx.AttributeProto.FLOAT:
                attrs[attr.name] = attr.f
            elif attr.type == onnx.AttributeProto.INTS:
                attrs[attr.name] = list(attr.ints)
            elif attr.type == onnx.AttributeProto.FLOATS:
                attrs[attr.name] = list(attr.floats)
            elif attr.type == onnx.AttributeProto.STRING:
                attrs[attr.name] = (
                    attr.s.decode("utf-8") if isinstance(attr.s, bytes) else attr.s
                )
            elif attr.type == onnx.AttributeProto.STRINGS:
                attrs[attr.name] = [
                    s.decode("utf-8") if isinstance(s, bytes) else s
                    for s in attr.strings
                ]
            elif attr.type == onnx.AttributeProto.TENSOR:
                # Store TensorProto directly; the decoder will restore it.
                attrs[attr.name] = onnx.TensorProto()
                attrs[attr.name].CopyFrom(attr.t)
        self.attr_table[attr_id] = attrs
        return attr_id
