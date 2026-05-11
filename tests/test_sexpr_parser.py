"""Tests for the S-expression parser."""

from onnx_egglog.sexpr_parser import parse_sexpr, SExprNode


def test_parse_simple_atom():
    assert parse_sexpr("42") == 42
    assert parse_sexpr("3.14") == 3.14
    assert parse_sexpr('"hello"') == "hello"


def test_parse_simple_node():
    result = parse_sexpr('(Relu (Input "x"))')
    assert isinstance(result, SExprNode)
    assert result.head == "Relu"
    assert len(result.children) == 1
    inner = result.children[0]
    assert isinstance(inner, SExprNode)
    assert inner.head == "Input"
    assert inner.children == ["x"]


def test_parse_nested():
    result = parse_sexpr('(Add (MatMul (Input "a") (Weight "b")) (Weight "c"))')
    assert result.head == "Add"
    assert len(result.children) == 2
    matmul = result.children[0]
    assert matmul.head == "MatMul"
    assert matmul.children[0].head == "Input"
    assert result.children[1].head == "Weight"


def test_parse_with_ints_and_floats():
    result = parse_sexpr("(Conv2d (Input \"x\") (Weight \"w\") (NoBias) 3 3 1 1 0 0 0 0 1 1 1)")
    assert result.head == "Conv2d"
    assert result.children[3] == 3  # kH
    assert result.children[4] == 3  # kW
    assert result.children[13] == 1  # group


def test_parse_intlist():
    result = parse_sexpr("(ICons 0 (ICons 2 (ICons 3 (ICons 1 (INil)))))")
    assert result.head == "ICons"
    assert result.children[0] == 0
    inner = result.children[1]
    assert inner.head == "ICons"
    assert inner.children[0] == 2


def test_parse_fused_conv_bn():
    s = ('(FusedConvBN (Input "data") (Weight "w") (Weight "s") '
         '(Weight "b") (Weight "m") (Weight "v") 0.00001 '
         '3 3 1 1 1 1 1 1 1 1 1)')
    result = parse_sexpr(s)
    assert result.head == "FusedConvBN"
    assert len(result.children) == 18
    assert result.children[6] == 1e-5  # epsilon
    assert result.children[7] == 3     # kH


def test_parse_empty_string():
    result = parse_sexpr('(Input "")')
    assert result.children[0] == ""


def test_parse_escaped_string():
    result = parse_sexpr('(Weight "conv1\\\\.weight")')
    assert isinstance(result, SExprNode)
    assert result.head == "Weight"
