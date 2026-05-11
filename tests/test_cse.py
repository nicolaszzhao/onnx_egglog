"""Tests for the CSE pass."""

import onnx
from onnx import helper, TensorProto

from onnx_egglog.cse import eliminate_common_subexpressions


def test_cse_removes_duplicate_relu():
    """Two identical Relu nodes with same input → one kept."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])

    relu1 = helper.make_node("Relu", ["x"], ["r1"])
    relu2 = helper.make_node("Relu", ["x"], ["r2"])
    add = helper.make_node("Add", ["r1", "r2"], ["y"])

    graph = helper.make_graph([relu1, relu2, add], "test", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    result = eliminate_common_subexpressions(model)
    # relu2 should be eliminated, add should use r1 for both inputs
    assert len(result.graph.node) == 2  # relu1 + add
    add_node = [n for n in result.graph.node if n.op_type == "Add"][0]
    assert add_node.input[0] == add_node.input[1]  # both point to r1


def test_cse_keeps_different_ops():
    """Different ops with same inputs are not deduplicated."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])

    relu = helper.make_node("Relu", ["x"], ["r1"])
    sigmoid = helper.make_node("Sigmoid", ["x"], ["s1"])
    add = helper.make_node("Add", ["r1", "s1"], ["y"])

    graph = helper.make_graph([relu, sigmoid, add], "test", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    result = eliminate_common_subexpressions(model)
    assert len(result.graph.node) == 3  # all kept


def test_cse_no_duplicates():
    """If there are no duplicates, nothing is removed."""
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])
    relu = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph([relu], "test", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    result = eliminate_common_subexpressions(model)
    assert len(result.graph.node) == 1
