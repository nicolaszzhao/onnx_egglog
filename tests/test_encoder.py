"""Tests for the ONNX → egglog graph encoder."""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

from onnx_egglog.graph_encoder import GraphEncoder, _sanitize, _ints_to_intlist


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_conv_bn_model():
    """Create a minimal Conv -> BN -> Relu model."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 8, 8])

    conv_w = numpy_helper.from_array(
        np.random.randn(16, 3, 3, 3).astype(np.float32), name="conv.weight"
    )
    bn_s = numpy_helper.from_array(np.ones(16, dtype=np.float32), name="bn.scale")
    bn_b = numpy_helper.from_array(np.zeros(16, dtype=np.float32), name="bn.bias")
    bn_m = numpy_helper.from_array(np.zeros(16, dtype=np.float32), name="bn.mean")
    bn_v = numpy_helper.from_array(np.ones(16, dtype=np.float32), name="bn.var")

    conv = helper.make_node("Conv", ["input", "conv.weight"], ["conv_out"],
                            kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    bn = helper.make_node("BatchNormalization",
                          ["conv_out", "bn.scale", "bn.bias", "bn.mean", "bn.var"],
                          ["bn_out"], epsilon=1e-5)
    relu = helper.make_node("Relu", ["bn_out"], ["output"])

    graph = helper.make_graph(
        [conv, bn, relu], "test", [X], [Y],
        initializer=[conv_w, bn_s, bn_b, bn_m, bn_v],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_matmul_add_model():
    """Create MatMul -> Add model (should become Gemm)."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])

    w = numpy_helper.from_array(np.random.randn(10, 5).astype(np.float32), name="w")
    b = numpy_helper.from_array(np.random.randn(5).astype(np.float32), name="b")

    mm = helper.make_node("MatMul", ["x", "w"], ["mm_out"])
    add = helper.make_node("Add", ["mm_out", "b"], ["y"])

    graph = helper.make_graph([mm, add], "test", [X], [Y], initializer=[w, b])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sanitize():
    assert _sanitize("input") == "$input"
    assert _sanitize("conv.weight") == "$conv_weight"
    assert _sanitize("123abc") == "$v_123abc"
    assert _sanitize("a/b:c") == "$a_b_c"


def test_ints_to_intlist():
    assert _ints_to_intlist([]) == "(INil)"
    assert _ints_to_intlist([1]) == "(ICons 1 (INil))"
    assert _ints_to_intlist([0, 2, 3, 1]) == "(ICons 0 (ICons 2 (ICons 3 (ICons 1 (INil)))))"


def test_encode_conv_node():
    model = _make_conv_bn_model()
    enc = GraphEncoder()
    result = enc.encode(model.graph)

    assert "$input" in result.value_map.values()
    assert "$conv_weight" in result.value_map.values()
    assert "Conv2d" in result.program
    assert "3 3 1 1 1 1 1 1 1 1 1" in result.program  # kH kW sH sW pads dil group


def test_encode_bn_node():
    model = _make_conv_bn_model()
    enc = GraphEncoder()
    result = enc.encode(model.graph)

    assert "BatchNorm" in result.program
    # float32(1e-5) may round to 9.999999747378752e-06
    assert "1e-05" in result.program or "0.00001" in result.program or "1e-5" in result.program or "9.999999747378752e-06" in result.program


def test_encode_matmul_add():
    model = _make_matmul_add_model()
    enc = GraphEncoder()
    result = enc.encode(model.graph)

    assert "MatMul" in result.program
    assert "Add" in result.program


def test_encode_output_vars():
    model = _make_conv_bn_model()
    enc = GraphEncoder()
    result = enc.encode(model.graph)

    assert len(result.output_vars) == 1
    assert result.output_vars[0] == "$output"


def test_encode_weight_names():
    model = _make_conv_bn_model()
    enc = GraphEncoder()
    result = enc.encode(model.graph)

    assert "conv.weight" in result.weight_names
    assert "bn.scale" in result.weight_names


def test_encode_identity():
    """Identity nodes should be encoded (then eliminated by rules)."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])
    id_node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph([id_node], "test", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    enc = GraphEncoder()
    result = enc.encode(model.graph)
    assert "Identity" in result.program


def test_encode_concat():
    """Concat with 3 inputs should produce nested Concat2."""
    X1 = helper.make_tensor_value_info("x1", TensorProto.FLOAT, [1, 3])
    X2 = helper.make_tensor_value_info("x2", TensorProto.FLOAT, [1, 3])
    X3 = helper.make_tensor_value_info("x3", TensorProto.FLOAT, [1, 3])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 9])
    cat = helper.make_node("Concat", ["x1", "x2", "x3"], ["y"], axis=1)
    graph = helper.make_graph([cat], "test", [X1, X2, X3], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    enc = GraphEncoder()
    result = enc.encode(model.graph)
    # Should contain nested Concat2
    assert result.program.count("Concat2") == 2


def test_encode_transpose():
    """Transpose with explicit perm should use IntList encoding."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 5])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 5, 3])
    t = helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 3, 1])
    graph = helper.make_graph([t], "test", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    enc = GraphEncoder()
    result = enc.encode(model.graph)
    assert "ICons" in result.program
    assert "INil" in result.program


def test_encode_6plus_inputs_warns(caplog):
    """Ops with 6+ inputs should emit a warning about dropped inputs."""
    import logging

    # Create a fake op with 7 inputs using opaque encoding
    inputs_info = [
        helper.make_tensor_value_info(f"x{i}", TensorProto.FLOAT, [1, 10])
        for i in range(7)
    ]
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])

    inits = [
        numpy_helper.from_array(
            np.random.randn(1, 10).astype(np.float32), name=f"x{i}"
        )
        for i in range(7)
    ]

    # Use a custom/unknown op type to force opaque encoding
    node = helper.make_node(
        "CustomOp7Inputs",
        [f"x{i}" for i in range(7)],
        ["y"],
    )
    graph = helper.make_graph(
        [node], "test", inputs_info, [Y], initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    enc = GraphEncoder()
    with caplog.at_level(logging.WARNING, logger="onnx_egglog.graph_encoder"):
        result = enc.encode(model.graph)

    # Should have logged a warning about dropped inputs
    assert any("6" in msg or "7 inputs" in msg or "dropped" in msg.lower()
               for msg in caplog.messages), (
        f"Expected warning about dropped inputs, got: {caplog.messages}"
    )
    # Should still produce valid Opaque5 encoding
    assert "Opaque5" in result.program


def test_encode_custom_domain_preserved():
    """Opaque encoding must store the node's domain in the attr_table."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 8])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8])

    # Simulate a com.microsoft custom op (e.g. RotaryEmbedding)
    custom = helper.make_node(
        "RotaryEmbedding", ["input"], ["output"],
        domain="com.microsoft", num_heads=4, interleaved=0,
    )
    graph = helper.make_graph(
        [custom], "test", [X], [Y],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )

    enc = GraphEncoder()
    result = enc.encode(model.graph)

    # Should be encoded as Opaque1 (single input)
    assert "Opaque1" in result.program

    # The attr_table must contain the domain
    assert len(result.attr_table) == 1
    attrs = list(result.attr_table.values())[0]
    assert attrs["_domain"] == "com.microsoft"
    assert attrs["_op_type"] == "RotaryEmbedding"
    assert attrs["num_heads"] == 4


def test_encode_tensor_attribute_preserved():
    """Opaque encoding must store TENSOR-type attributes (e.g. ConstantOfShape.value)."""
    shape_input = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, None)

    val_tensor = numpy_helper.from_array(
        np.array([-3.4028235e38], dtype=np.float32), name="value"
    )
    cos_node = helper.make_node(
        "ConstantOfShape", ["shape"], ["output"], value=val_tensor
    )

    graph = helper.make_graph([cos_node], "test", [shape_input], [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    enc = GraphEncoder()
    result = enc.encode(model.graph)

    # The attr_table must contain the TENSOR attribute
    assert len(result.attr_table) == 1
    attrs = list(result.attr_table.values())[0]
    assert "value" in attrs, "TENSOR attribute 'value' missing from attr_table"
    assert isinstance(attrs["value"], onnx.TensorProto), (
        f"Expected TensorProto, got {type(attrs['value'])}"
    )
    restored = numpy_helper.to_array(attrs["value"])
    np.testing.assert_allclose(restored, [-3.4028235e38], rtol=1e-6)
