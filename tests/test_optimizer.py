"""End-to-end optimizer tests with real ONNX models and ORT inference."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper

from onnx_egglog import optimize


def _run_inference(model, input_data, input_name="input"):
    """Run inference on a model and return the output."""
    # Clamp IR version for ORT compatibility (PyPI ORT 1.23 supports up to 11)
    m = model
    if m.ir_version > 10:
        m = onnx.ModelProto()
        m.CopyFrom(model)
        m.ir_version = 10
    sess = ort.InferenceSession(
        m.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    return sess.run(None, {input_name: input_data})[0]


def _make_conv_bn_relu():
    """Conv -> BN -> Relu model."""
    np.random.seed(42)
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 8, 8])

    inits = [
        numpy_helper.from_array(np.random.randn(16, 3, 3, 3).astype(np.float32), "conv.weight"),
        numpy_helper.from_array(np.ones(16, dtype=np.float32) * 1.5, "bn.scale"),
        numpy_helper.from_array(np.ones(16, dtype=np.float32) * 0.3, "bn.bias"),
        numpy_helper.from_array(np.random.randn(16).astype(np.float32), "bn.mean"),
        numpy_helper.from_array(np.abs(np.random.randn(16).astype(np.float32)) + 0.1, "bn.var"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "conv.weight"], ["conv_out"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization",
                         ["conv_out", "bn.scale", "bn.bias", "bn.mean", "bn.var"],
                         ["bn_out"], epsilon=1e-5),
        helper.make_node("Relu", ["bn_out"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "test", [X], [Y], initializer=inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_matmul_add():
    """MatMul -> Add model."""
    np.random.seed(42)
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 5])

    inits = [
        numpy_helper.from_array(np.random.randn(10, 5).astype(np.float32), "w"),
        numpy_helper.from_array(np.random.randn(5).astype(np.float32), "b"),
    ]
    nodes = [
        helper.make_node("MatMul", ["input", "w"], ["mm_out"]),
        helper.make_node("Add", ["mm_out", "b"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "test", [X], [Y], initializer=inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_identity_chain():
    """Identity -> Relu -> Identity model."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])
    nodes = [
        helper.make_node("Identity", ["input"], ["id1"]),
        helper.make_node("Relu", ["id1"], ["relu_out"]),
        helper.make_node("Identity", ["relu_out"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "test", [X], [Y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestConvBNFusion:
    def test_node_count_reduced(self):
        model = _make_conv_bn_relu()
        optimized = optimize(model)
        assert len(optimized.graph.node) < len(model.graph.node)
        # Conv+BN fused into single Conv, Relu remains → 2 nodes
        assert len(optimized.graph.node) == 2

    def test_bn_removed(self):
        model = _make_conv_bn_relu()
        optimized = optimize(model)
        op_types = [n.op_type for n in optimized.graph.node]
        assert "BatchNormalization" not in op_types
        assert "Conv" in op_types
        assert "Relu" in op_types

    def test_numerical_correctness(self):
        model = _make_conv_bn_relu()
        optimized = optimize(model)
        dummy = np.random.randn(1, 3, 8, 8).astype(np.float32)
        out_orig = _run_inference(model, dummy)
        out_opt = _run_inference(optimized, dummy)
        np.testing.assert_allclose(out_orig, out_opt, atol=1e-5)


class TestMatMulAddToGemm:
    def test_fused_to_gemm(self):
        model = _make_matmul_add()
        optimized = optimize(model)
        op_types = [n.op_type for n in optimized.graph.node]
        assert "Gemm" in op_types
        assert "MatMul" not in op_types
        assert "Add" not in op_types

    def test_numerical_correctness(self):
        model = _make_matmul_add()
        optimized = optimize(model)
        dummy = np.random.randn(1, 10).astype(np.float32)
        out_orig = _run_inference(model, dummy)
        out_opt = _run_inference(optimized, dummy)
        np.testing.assert_allclose(out_orig, out_opt, atol=1e-5)


class TestIdentityElimination:
    def test_identities_removed(self):
        model = _make_identity_chain()
        optimized = optimize(model)
        op_types = [n.op_type for n in optimized.graph.node]
        assert "Identity" not in op_types
        assert "Relu" in op_types

    def test_numerical_correctness(self):
        model = _make_identity_chain()
        optimized = optimize(model)
        dummy = np.random.randn(1, 10).astype(np.float32)
        out_orig = _run_inference(model, dummy)
        out_opt = _run_inference(optimized, dummy)
        np.testing.assert_allclose(out_orig, out_opt, atol=1e-5)


# ---------------------------------------------------------------------------
# _extract_shape tests
# ---------------------------------------------------------------------------

from onnx_egglog.optimizer import _extract_shape


class TestExtractShape:
    def test_scalar_shape_returns_empty_list(self):
        """Rank-0 scalar tensors must return [] not None."""
        vi = helper.make_tensor_value_info("scalar", TensorProto.FLOAT, [])
        result = _extract_shape(vi)
        assert result is not None, "Scalar shape should return [] not None"
        assert result == []

    def test_regular_shape(self):
        vi = helper.make_tensor_value_info("t", TensorProto.FLOAT, [1, 3, 224, 224])
        result = _extract_shape(vi)
        assert result == [1, 3, 224, 224]

    def test_no_tensor_type_returns_none(self):
        """Non-tensor types should return None."""
        from onnx import TypeProto
        vi = onnx.helper.make_value_info("seq", TypeProto())
        result = _extract_shape(vi)
        assert result is None
