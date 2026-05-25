"""Tests for the egglog → ONNX graph decoder."""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

from onnx_egglog.graph_decoder import GraphDecoder
from onnx_egglog.sexpr_parser import parse_sexpr


def _make_base_model():
    """Create a base model with initializers for decoder tests."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 8, 8])

    np.random.seed(42)
    conv_w = numpy_helper.from_array(
        np.random.randn(16, 3, 3, 3).astype(np.float32), name="conv.weight"
    )
    bn_s = numpy_helper.from_array(
        np.ones(16, dtype=np.float32) * 2.0, name="bn.scale"
    )
    bn_b = numpy_helper.from_array(
        np.ones(16, dtype=np.float32) * 0.5, name="bn.bias"
    )
    bn_m = numpy_helper.from_array(
        np.random.randn(16).astype(np.float32), name="bn.mean"
    )
    bn_v = numpy_helper.from_array(
        np.abs(np.random.randn(16)).astype(np.float32) + 0.1, name="bn.var"
    )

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


def test_decode_simple_relu():
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)
    result = decoder.decode({"output": '(Relu (Input "input"))'})
    assert len(result.graph.node) == 1
    assert result.graph.node[0].op_type == "Relu"


def test_decode_conv2d():
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)
    sexpr = '(Conv2d (Input "input") (Weight "conv.weight") (NoBias) 3 3 1 1 1 1 1 1 1 1 1)'
    result = decoder.decode({"output": sexpr})
    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "Conv"
    # Check attributes
    ks = [a for a in node.attribute if a.name == "kernel_shape"][0]
    assert list(ks.ints) == [3, 3]


def test_decode_fused_conv_bn():
    """FusedConvBN should produce a single Conv with fused weights."""
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)

    sexpr = (
        '(FusedConvBN (Input "input") (Weight "conv.weight") '
        '(Weight "bn.scale") (Weight "bn.bias") (Weight "bn.mean") '
        '(Weight "bn.var") 1e-05 3 3 1 1 1 1 1 1 1 1 1)'
    )
    result = decoder.decode({"output": sexpr})

    # Should be a single Conv node
    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "Conv"
    assert len(node.input) == 3  # input, fused_weight, fused_bias


def test_decode_fused_conv_bn_numerics():
    """Verify the BN folding arithmetic produces correct results."""
    np.random.seed(42)
    model = _make_base_model()

    # Compute expected fused weights manually
    w = numpy_helper.to_array(model.graph.initializer[0])   # conv.weight
    gamma = numpy_helper.to_array(model.graph.initializer[1])  # bn.scale
    beta = numpy_helper.to_array(model.graph.initializer[2])   # bn.bias
    mean = numpy_helper.to_array(model.graph.initializer[3])   # bn.mean
    var = numpy_helper.to_array(model.graph.initializer[4])    # bn.var
    eps = 1e-5

    scale_factor = gamma / np.sqrt(var + eps)
    expected_weight = w * scale_factor.reshape(-1, 1, 1, 1)
    expected_bias = beta - mean * scale_factor

    decoder = GraphDecoder(original_model=model)
    sexpr = (
        '(FusedConvBN (Input "input") (Weight "conv.weight") '
        '(Weight "bn.scale") (Weight "bn.bias") (Weight "bn.mean") '
        '(Weight "bn.var") 1e-05 3 3 1 1 1 1 1 1 1 1 1)'
    )
    result = decoder.decode({"output": sexpr})

    # Find fused initializers
    fused_w = None
    fused_b = None
    for init in result.graph.initializer:
        if "fused_conv_w" in init.name:
            fused_w = numpy_helper.to_array(init)
        if "fused_conv_b" in init.name:
            fused_b = numpy_helper.to_array(init)

    assert fused_w is not None, "Fused weight not found"
    assert fused_b is not None, "Fused bias not found"
    np.testing.assert_allclose(fused_w, expected_weight, atol=1e-6)
    np.testing.assert_allclose(fused_b, expected_bias, atol=1e-6)


def test_decode_gemm():
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)
    sexpr = '(Gemm (Input "input") (Weight "conv.weight") (Weight "bn.bias") 0 1 1.0 1.0)'
    result = decoder.decode({"output": sexpr})

    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "Gemm"
    tA = [a for a in node.attribute if a.name == "transA"][0]
    tB = [a for a in node.attribute if a.name == "transB"][0]
    assert tA.i == 0
    assert tB.i == 1


def test_decode_identity_eliminated():
    """Identity nodes should decode as pass-through."""
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)
    # Identity wrapping a Relu — should produce just Relu
    sexpr = '(Relu (Input "input"))'
    result = decoder.decode({"output": sexpr})
    assert len(result.graph.node) == 1
    assert result.graph.node[0].op_type == "Relu"


def test_decode_intlist_transpose():
    model = _make_base_model()
    decoder = GraphDecoder(original_model=model)
    sexpr = '(Transpose (Input "input") (ICons 0 (ICons 2 (ICons 3 (ICons 1 (INil))))))'
    result = decoder.decode({"output": sexpr})

    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "Transpose"
    perm_attr = [a for a in node.attribute if a.name == "perm"][0]
    assert list(perm_attr.ints) == [0, 2, 3, 1]


def test_upgrade_reduce_mean_opset18():
    """ReduceMean axes attribute must be converted to input at opset >= 18."""
    # Create a model at opset 11 with ReduceMean (axes as attribute)
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 10, 768])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10, 1])

    rm_node = helper.make_node("ReduceMean", ["X"], ["Y"], axes=[-1], keepdims=1)
    graph = helper.make_graph([rm_node], "test_rm", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])

    # Decode with a Gelu S-expression to force opset bump to 20
    decoder = GraphDecoder(original_model=model)
    # Use a simple Gelu decode to trigger _uses_gelu flag
    sexpr = '(Gelu (Input "X"))'
    result = decoder.decode({"Y": sexpr})

    # The opset should be bumped to 20
    opset = max(
        oi.version for oi in result.opset_import
        if oi.domain == "" or oi.domain == "ai.onnx"
    )
    assert opset >= 20

    # The ReduceMean from original model won't be in the decoded graph
    # (it was replaced by Gelu). But let's test _upgrade_reduce_mean directly.
    # Create a model at opset 20 with attribute-style ReduceMean
    rm_node2 = helper.make_node("ReduceMean", ["X"], ["Y"], axes=[-1], keepdims=1)
    graph2 = helper.make_graph([rm_node2], "test_rm2", [X], [Y])
    model2 = helper.make_model(graph2, opset_imports=[helper.make_opsetid("", 20)])

    # Apply upgrade directly
    decoder2 = GraphDecoder(original_model=model2)
    decoder2._upgrade_reduce_mean(model2)

    node = model2.graph.node[0]
    # axes attribute should be removed
    assert not any(a.name == "axes" for a in node.attribute)
    # axes should now be a second input
    assert len(node.input) == 2
    assert node.input[1] != ""
    # The initializer should contain the axes values
    axes_init = [i for i in model2.graph.initializer if i.name == node.input[1]]
    assert len(axes_init) == 1
    axes_vals = numpy_helper.to_array(axes_init[0])
    assert list(axes_vals) == [-1]


def test_decode_custom_domain_preserved():
    """Opaque nodes with a custom domain must round-trip the domain correctly."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 8])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8])

    custom = helper.make_node(
        "RotaryEmbedding", ["input"], ["output"],
        domain="com.microsoft", num_heads=4, interleaved=0,
    )
    graph = helper.make_graph([custom], "test", [X], [Y])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )

    # Build attr_table as the encoder would
    attr_table = {
        "attrs_0": {
            "_op_type": "RotaryEmbedding",
            "_domain": "com.microsoft",
            "_inputs": ["input"],
            "_outputs": ["output"],
            "num_heads": 4,
            "interleaved": 0,
        }
    }

    decoder = GraphDecoder(original_model=model, attr_table=attr_table)
    sexpr = '(Opaque1 "RotaryEmbedding" (Input "input") "attrs_0")'
    result = decoder.decode({"output": sexpr})

    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "RotaryEmbedding"
    assert node.domain == "com.microsoft"
    # Attributes should be restored
    attr_names = {a.name for a in node.attribute}
    assert "num_heads" in attr_names
    assert "interleaved" in attr_names


def test_decode_tensor_attribute_preserved():
    """Opaque nodes must round-trip TENSOR-type attributes (e.g. ConstantOfShape.value)."""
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

    # Build attr_table with TensorProto value (as the encoder now produces)
    stored_tensor = onnx.TensorProto()
    stored_tensor.CopyFrom(val_tensor)
    attr_table = {
        "attrs_0": {
            "_op_type": "ConstantOfShape",
            "_domain": "",
            "_inputs": ["shape"],
            "_outputs": ["output"],
            "value": stored_tensor,
        }
    }

    decoder = GraphDecoder(original_model=model, attr_table=attr_table)
    sexpr = '(Opaque1 "ConstantOfShape" (Input "shape") "attrs_0")'
    result = decoder.decode({"output": sexpr})

    assert len(result.graph.node) == 1
    node = result.graph.node[0]
    assert node.op_type == "ConstantOfShape"

    # The TENSOR attribute must be restored
    found_value = False
    for attr in node.attribute:
        if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
            restored = numpy_helper.to_array(attr.t)
            np.testing.assert_allclose(restored, [-3.4028235e38], rtol=1e-6)
            found_value = True
    assert found_value, "TENSOR attribute 'value' not restored in decoded node"
