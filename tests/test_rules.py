"""Tests for egglog rules firing correctly."""

import egglog.bindings as eb
from pathlib import Path

RULES_TEXT = (Path(__file__).parent.parent / "onnx_egglog" / "rules.egg").read_text()


def _run_egglog(graph_facts: str, extract_var: str, iterations: int = 10) -> str:
    """Load rules, add graph facts, run, extract, return S-expression string."""
    program = f"{RULES_TEXT}\n{graph_facts}\n(run {iterations})\n(extract {extract_var})\n"
    eg = eb.EGraph()
    cmds = eg.parse_program(program)
    outputs = eg.run_program(*cmds)
    for o in outputs:
        if type(o).__name__ == "ExtractBest":
            return o.termdag.to_string(o.term)
    raise RuntimeError("No extraction result")


def test_conv_bn_fusion():
    """Conv + BN → FusedConvBN."""
    facts = """
    (let $inp (Input "x"))
    (let $w (Weight "w"))
    (let $s (Weight "s"))
    (let $b (Weight "b"))
    (let $m (Weight "m"))
    (let $v (Weight "v"))
    (let $conv (Conv2d $inp $w (NoBias) 3 3 1 1 1 1 1 1 1 1 1))
    (let $bn (BatchNorm $conv $s $b $m $v 0.00001))
    (let $out (Relu $bn))
    """
    result = _run_egglog(facts, "$out")
    assert "FusedConvBN" in result
    assert "BatchNorm" not in result


def test_matmul_add_to_gemm():
    """MatMul + Add → Gemm is DISABLED in egglog (needs shape info).

    The fusion is handled by the standard optimizer's shape-aware pass
    ``fuse_matmul_add_bias_into_gemm`` instead.  Verify that the egglog
    rule does NOT fire.
    """
    facts = """
    (let $x (Input "x"))
    (let $w (Weight "w"))
    (let $b (Weight "b"))
    (let $mm (MatMul $x $w))
    (let $out (Add $mm $b))
    """
    result = _run_egglog(facts, "$out")
    # MatMul+Add should remain as-is (no Gemm fusion)
    assert "MatMul" in result
    assert "Add" in result


def test_identity_elimination():
    """Identity(x) → x."""
    facts = """
    (let $x (Input "x"))
    (let $out (Identity $x))
    """
    result = _run_egglog(facts, "$out")
    assert "Identity" not in result
    assert "Input" in result


def test_dropout_elimination():
    """Dropout(x) → x."""
    facts = """
    (let $x (Input "x"))
    (let $out (Dropout $x))
    """
    result = _run_egglog(facts, "$out")
    assert "Dropout" not in result


def test_reshape_reshape_fusion():
    """Reshape(Reshape(x, s1), s2) → Reshape(x, s2)."""
    facts = """
    (let $x (Input "x"))
    (let $s1 (Weight "shape1"))
    (let $s2 (Weight "shape2"))
    (let $r1 (Reshape $x $s1))
    (let $out (Reshape $r1 $s2))
    """
    result = _run_egglog(facts, "$out")
    # Should contain only one Reshape with shape2
    assert result.count("Reshape") == 1
    assert '"shape2"' in result


def test_transpose_inverse_2d():
    """Transpose([1,0]) applied twice = identity."""
    facts = """
    (let $x (Input "x"))
    (let $t1 (Transpose $x (ICons 1 (ICons 0 (INil)))))
    (let $out (Transpose $t1 (ICons 1 (ICons 0 (INil)))))
    """
    result = _run_egglog(facts, "$out")
    assert "Transpose" not in result
    assert "Input" in result


def test_log_softmax_fusion():
    """Log(Softmax(x, axis)) → LogSoftmax(x, axis)."""
    facts = """
    (let $x (Input "x"))
    (let $sm (Softmax $x -1))
    (let $out (Log $sm))
    """
    result = _run_egglog(facts, "$out")
    assert "LogSoftmax" in result
    assert "(Log " not in result      # standalone Log op, not part of LogSoftmax
    assert "(Softmax " not in result  # standalone Softmax op, not part of LogSoftmax


def test_transpose_into_gemm():
    """Transpose folding into Gemm is DISABLED in egglog (needs shape info).

    Handled by the standard optimizer's ``fuse_transpose_into_gemm`` pass.
    Verify that the rule does NOT fire: Gemm with transposed input remains.
    """
    facts = """
    (let $a (Input "a"))
    (let $b (Weight "b"))
    (let $c (Weight "c"))
    (let $ta (Transpose $a (ICons 1 (ICons 0 (INil)))))
    (let $out (Gemm $ta $b $c 0 0 1.0 1.0))
    """
    result = _run_egglog(facts, "$out")
    # Gemm should remain with Transpose as input (rule disabled)
    assert "Transpose" in result
    assert "Gemm" in result


def test_add_bias_into_conv():
    """Add(Conv(NoBias), bias) → Conv(bias)."""
    facts = """
    (let $x (Input "x"))
    (let $w (Weight "w"))
    (let $b (Weight "b"))
    (let $conv (Conv2d $x $w (NoBias) 3 3 1 1 0 0 0 0 1 1 1))
    (let $out (Add $conv $b))
    """
    result = _run_egglog(facts, "$out")
    assert "Conv2d" in result
    assert "Add" not in result
    assert '"b"' in result  # bias should be in the Conv


def test_add_bias_into_conv_constant():
    """Add(Conv(NoBias), Constant) → Conv(Constant) should also fuse."""
    facts = """
    (let $x (Input "x"))
    (let $w (Weight "w"))
    (let $b (Constant "bias_const"))
    (let $conv (Conv2d $x $w (NoBias) 3 3 1 1 0 0 0 0 1 1 1))
    (let $out (Add $conv $b))
    """
    result = _run_egglog(facts, "$out")
    assert "Conv2d" in result
    assert "Add" not in result
    assert '"bias_const"' in result


def test_add_skip_connection_not_fused_as_bias():
    """Add(Conv(NoBias), <computation>) must NOT fuse into Conv bias.

    A skip connection (e.g. Relu output) is not a valid Conv bias tensor.
    The rule should only match Weight or Constant operands.
    """
    facts = """
    (let $x (Input "x"))
    (let $w (Weight "w"))
    (let $skip (Relu $x))
    (let $conv (Conv2d $x $w (NoBias) 3 3 1 1 0 0 0 0 1 1 1))
    (let $out (Add $conv $skip))
    """
    result = _run_egglog(facts, "$out")
    # The Add should remain — skip connection is not a valid bias
    assert "Add" in result
    # Conv should still have NoBias
    assert "NoBias" in result


def test_pad_conv_fusion():
    """Pad + Conv → Conv with merged padding."""
    facts = """
    (let $x (Input "x"))
    (let $w (Weight "w"))
    (let $padded (Pad2d $x 1 1 1 1 0 0.0))
    (let $out (Conv2d $padded $w (NoBias) 3 3 1 1 0 0 0 0 1 1 1))
    """
    result = _run_egglog(facts, "$out")
    assert "Pad2d" not in result
    assert "Conv2d" in result
    # Pads should be merged: 0+1=1 for all sides
    # The result should contain 1 1 1 1 for pads (positions 7-10 in Conv2d)


def test_pad_maxpool_not_fused():
    """Pad(0.0) + MaxPool must NOT fuse — semantics differ.

    MaxPool pads with -infinity, but Pad(mode=constant, value=0.0) pads
    with zeros. Fusing would change results when input values are negative.
    """
    facts = """
    (let $x (Input "x"))
    (let $padded (Pad2d $x 1 1 1 1 0 0.0))
    (let $out (MaxPool2d $padded 3 3 1 1 0 0 0 0))
    """
    result = _run_egglog(facts, "$out")
    # Pad2d should remain — fusion is disabled
    assert "Pad2d" in result
    assert "MaxPool2d" in result


def test_no_rules_passthrough():
    """Ops without rules should remain unchanged."""
    facts = """
    (let $x (Input "x"))
    (let $out (GlobalAvgPool $x))
    """
    result = _run_egglog(facts, "$out")
    assert "GlobalAvgPool" in result


# ------------------------------------------------------------------
# LayerNorm fusion tests
# ------------------------------------------------------------------


def test_layernorm_fusion():
    """Full 9-op LayerNorm decomposition → single LayerNorm.

    Pattern: ReduceMean → Sub → Pow → ReduceMean → Add → Sqrt → Div → Mul → Add
    """
    facts = """
    (let $x (Input "x"))
    (let $gamma (Weight "gamma"))
    (let $beta (Weight "beta"))
    (let $pow_exp (Weight "pow_exp"))
    (let $eps (Weight "eps"))

    ;; mean = ReduceMean(x, axes=[-1], keepdims=1)
    (let $mean (ReduceMean $x (ICons -1 (INil)) 1))
    ;; sub = Sub(x, mean)
    (let $sub (Sub $x $mean))
    ;; sq = Pow(sub, 2)
    (let $sq (Pow $sub $pow_exp))
    ;; var = ReduceMean(sq, axes=[-1], keepdims=1)
    (let $var (ReduceMean $sq (ICons -1 (INil)) 1))
    ;; var_eps = Add(var, eps)
    (let $var_eps (Add $var $eps))
    ;; std = Sqrt(var_eps)
    (let $std (Sqrt $var_eps))
    ;; norm = Div(sub, std)
    (let $norm (Div $sub $std))
    ;; scaled = Mul(norm, gamma)
    (let $scaled (Mul $norm $gamma))
    ;; out = Add(scaled, beta)
    (let $out (Add $scaled $beta))
    """
    result = _run_egglog(facts, "$out")
    assert "LayerNorm" in result
    assert "ReduceMean" not in result
    assert "Pow" not in result
    assert "Sqrt" not in result


def test_layernorm_reversed_mul():
    """LayerNorm with Mul(gamma, norm) instead of Mul(norm, gamma)."""
    facts = """
    (let $x (Input "x"))
    (let $gamma (Weight "gamma"))
    (let $beta (Weight "beta"))
    (let $pow_exp (Weight "pow_exp"))
    (let $eps (Weight "eps"))
    (let $mean (ReduceMean $x (ICons -1 (INil)) 1))
    (let $sub (Sub $x $mean))
    (let $sq (Pow $sub $pow_exp))
    (let $var (ReduceMean $sq (ICons -1 (INil)) 1))
    (let $var_eps (Add $var $eps))
    (let $std (Sqrt $var_eps))
    (let $norm (Div $sub $std))
    (let $scaled (Mul $gamma $norm))
    (let $out (Add $scaled $beta))
    """
    result = _run_egglog(facts, "$out")
    assert "LayerNorm" in result


def test_layernorm_reversed_add_eps():
    """LayerNorm with Add(eps, var) instead of Add(var, eps)."""
    facts = """
    (let $x (Input "x"))
    (let $gamma (Weight "gamma"))
    (let $beta (Weight "beta"))
    (let $pow_exp (Weight "pow_exp"))
    (let $eps (Weight "eps"))
    (let $mean (ReduceMean $x (ICons -1 (INil)) 1))
    (let $sub (Sub $x $mean))
    (let $sq (Pow $sub $pow_exp))
    (let $var (ReduceMean $sq (ICons -1 (INil)) 1))
    (let $var_eps (Add $eps $var))
    (let $std (Sqrt $var_eps))
    (let $norm (Div $sub $std))
    (let $scaled (Mul $norm $gamma))
    (let $out (Add $scaled $beta))
    """
    result = _run_egglog(facts, "$out")
    assert "LayerNorm" in result


def test_layernorm_pow_exp_must_be_data():
    """LayerNorm fusion must NOT fire when pow_exp is a computed value.

    The Pow exponent must be a Weight or Constant (expected value=2).
    A computed OnnxOp (e.g. Relu output) should not match.
    """
    facts = """
    (let $x (Input "x"))
    (let $gamma (Weight "gamma"))
    (let $beta (Weight "beta"))
    (let $pow_exp (Relu (Input "some_input")))
    (let $eps (Weight "eps"))
    (let $mean (ReduceMean $x (ICons -1 (INil)) 1))
    (let $sub (Sub $x $mean))
    (let $sq (Pow $sub $pow_exp))
    (let $var (ReduceMean $sq (ICons -1 (INil)) 1))
    (let $var_eps (Add $var $eps))
    (let $std (Sqrt $var_eps))
    (let $norm (Div $sub $std))
    (let $scaled (Mul $norm $gamma))
    (let $out (Add $scaled $beta))
    """
    result = _run_egglog(facts, "$out")
    # Should NOT fuse into LayerNorm when pow_exp is a computed value
    assert "LayerNorm" not in result
    assert "Pow" in result


def test_layernorm_pow_exp_constant():
    """LayerNorm fusion should fire when pow_exp is a Constant."""
    facts = """
    (let $x (Input "x"))
    (let $gamma (Weight "gamma"))
    (let $beta (Weight "beta"))
    (let $pow_exp (Constant "two"))
    (let $eps (Weight "eps"))
    (let $mean (ReduceMean $x (ICons -1 (INil)) 1))
    (let $sub (Sub $x $mean))
    (let $sq (Pow $sub $pow_exp))
    (let $var (ReduceMean $sq (ICons -1 (INil)) 1))
    (let $var_eps (Add $var $eps))
    (let $std (Sqrt $var_eps))
    (let $norm (Div $sub $std))
    (let $scaled (Mul $norm $gamma))
    (let $out (Add $scaled $beta))
    """
    result = _run_egglog(facts, "$out")
    assert "LayerNorm" in result


def test_gelu_fusion():
    """GELU(x) = x * 0.5 * (1 + erf(x / sqrt(2))).

    Layout: Mul(Mul(x, half), Add(Erf(Div(x, sqrt2)), one))
    """
    facts = """
    (let $x (Input "x"))
    (let $sqrt2 (Weight "sqrt2"))
    (let $one (Weight "one"))
    (let $half (Weight "half"))

    ;; x_scaled = Div(x, sqrt2)
    (let $x_scaled (Div $x $sqrt2))
    ;; erf_out = Erf(x_scaled)
    (let $erf_out (Erf $x_scaled))
    ;; erf_add = Add(erf_out, one)
    (let $erf_add (Add $erf_out $one))
    ;; xhalf = Mul(x, half)
    (let $xhalf (Mul $x $half))
    ;; out = Mul(xhalf, erf_add)
    (let $out (Mul $xhalf $erf_add))
    """
    result = _run_egglog(facts, "$out")
    assert "Gelu" in result
    assert "Erf" not in result


def test_gelu_reversed_add():
    """GELU with Add(one, erf) instead of Add(erf, one)."""
    facts = """
    (let $x (Input "x"))
    (let $sqrt2 (Weight "sqrt2"))
    (let $one (Weight "one"))
    (let $half (Weight "half"))
    (let $x_scaled (Div $x $sqrt2))
    (let $erf_out (Erf $x_scaled))
    (let $erf_add (Add $one $erf_out))
    (let $xhalf (Mul $x $half))
    (let $out (Mul $xhalf $erf_add))
    """
    result = _run_egglog(facts, "$out")
    assert "Gelu" in result


def test_gelu_reversed_outer_mul():
    """GELU with Mul(erf_add, xhalf) instead of Mul(xhalf, erf_add)."""
    facts = """
    (let $x (Input "x"))
    (let $sqrt2 (Weight "sqrt2"))
    (let $one (Weight "one"))
    (let $half (Weight "half"))
    (let $x_scaled (Div $x $sqrt2))
    (let $erf_out (Erf $x_scaled))
    (let $erf_add (Add $erf_out $one))
    (let $xhalf (Mul $x $half))
    (let $out (Mul $erf_add $xhalf))
    """
    result = _run_egglog(facts, "$out")
    assert "Gelu" in result
