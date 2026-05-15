"""Tests for the ILPExtractor iterative _build_sexpr and DAG sharing."""

from onnx_egglog.ilp_extractor import ILPExtractor
from onnx_egglog.sexpr_parser import SExprNode


def _make_chain_egraph(depth: int) -> dict:
    """Build a synthetic serialized e-graph with a linear chain of `depth` nodes.

    Creates: Input("x") -> Relu -> Relu -> ... -> Relu (depth times)
    Each node is in its own e-class.
    """
    nodes = {}
    class_data = {}

    # E-class 0: the string "x" (primitive)
    nodes["n_str"] = {
        "op": '"x"',
        "eclass": "ec_str",
        "children": [],
        "cost": 1,
    }
    class_data["ec_str"] = {"type": "String"}

    # E-class 1: Input("x")
    nodes["n_input"] = {
        "op": "Input",
        "eclass": "ec_0",
        "children": ["n_str"],
        "cost": 1,
    }
    class_data["ec_0"] = {"type": "OnnxOp", "let": "$x"}

    # Chain of Relu nodes
    prev_nid = "n_input"
    for i in range(1, depth + 1):
        nid = f"n_relu_{i}"
        ec = f"ec_{i}"
        nodes[nid] = {
            "op": "Relu",
            "eclass": ec,
            "children": [prev_nid],
            "cost": 1,
        }
        class_data[ec] = {"type": "OnnxOp"}
        if i == depth:
            class_data[ec]["let"] = "$out"
        prev_nid = nid

    return {"nodes": nodes, "class_data": class_data}


def test_build_sexpr_iterative_simple():
    """Basic extraction produces correct SExprNode tree."""
    data = _make_chain_egraph(3)
    ext = ILPExtractor(data)
    result = ext.extract(["$out"])

    tree = result["$out"]
    assert isinstance(tree, SExprNode)
    assert tree.head == "Relu"
    # Relu(Relu(Relu(Input("x"))))
    inner = tree.children[0]
    assert isinstance(inner, SExprNode) and inner.head == "Relu"
    inner2 = inner.children[0]
    assert isinstance(inner2, SExprNode) and inner2.head == "Relu"
    inner3 = inner2.children[0]
    assert isinstance(inner3, SExprNode) and inner3.head == "Input"
    assert inner3.children[0] == "x"


def test_build_sexpr_deep_chain_no_recursion_error():
    """A chain deeper than Python's default recursion limit must not crash.

    The iterative implementation should handle arbitrary depths without
    hitting RecursionError (which the old recursive version would hit at
    ~1000 depth with default sys.getrecursionlimit).
    """
    depth = 2000  # well beyond default recursion limit of 1000
    data = _make_chain_egraph(depth)
    ext = ILPExtractor(data)

    # Should NOT raise RecursionError
    result = ext.extract(["$out"])

    # Verify the result is a valid tree of correct depth
    tree = result["$out"]
    actual_depth = 0
    node = tree
    while isinstance(node, SExprNode) and node.head == "Relu":
        actual_depth += 1
        node = node.children[0]
    assert actual_depth == depth
    assert isinstance(node, SExprNode) and node.head == "Input"


def test_build_sexpr_dag_sharing():
    """Shared subexpressions should produce the same Python object."""
    # Two Relu nodes sharing the same Input e-class
    nodes = {
        "n_str": {"op": '"x"', "eclass": "ec_str", "children": [], "cost": 1},
        "n_input": {"op": "Input", "eclass": "ec_in", "children": ["n_str"], "cost": 1},
        "n_relu1": {"op": "Relu", "eclass": "ec_r1", "children": ["n_input"], "cost": 1},
        "n_relu2": {"op": "Relu", "eclass": "ec_r2", "children": ["n_input"], "cost": 1},
        "n_add": {"op": "Add", "eclass": "ec_add", "children": ["n_relu1", "n_relu2"], "cost": 1},
    }
    class_data = {
        "ec_str": {"type": "String"},
        "ec_in": {"type": "OnnxOp", "let": "$x"},
        "ec_r1": {"type": "OnnxOp"},
        "ec_r2": {"type": "OnnxOp"},
        "ec_add": {"type": "OnnxOp", "let": "$out"},
    }
    data = {"nodes": nodes, "class_data": class_data}
    ext = ILPExtractor(data)
    result = ext.extract(["$out"])

    tree = result["$out"]
    assert tree.head == "Add"
    # Both children's Input subtrees should be the same object (DAG sharing)
    input1 = tree.children[0].children[0]  # Add -> Relu -> Input
    input2 = tree.children[1].children[0]  # Add -> Relu -> Input
    assert input1 is input2, "Shared subexpressions should be the same Python object"
