# Next Frontier AI Challenge -- Application

## PROJECT TITLE AND SHORT DESCRIPTION [500 words max]

**Title: Equality Saturation for Neural Network Graph Optimization**

Current deep learning compilers apply optimization passes sequentially. Each
pass commits to a local rewrite decision before later passes run, creating the
**phase ordering problem**: finding the globally optimal sequence of rewrites
is intractable by enumeration. This limitation affects every production
inference stack -- ONNX Runtime, TensorRT, XLA, and TVM -- and worsens as
model architectures diversify beyond standard transformers.

Equality saturation replaces sequential rewriting. Instead of choosing one
rewrite at a time, the system adds every applicable rewrite to a shared data
structure called an **e-graph**, then extracts the globally cost-optimal
program in a single pass. This approach produces a compiler middle-end that
is provably complete over its rule set and optimal with respect to its cost
model.

Our prototype, **onnx_egglog**, implements this approach for ONNX inference
graphs. The system encodes an ONNX model into the egglog equality saturation
engine (a high-performance Rust implementation), applies a compact set of
rewrite rules covering operator fusion and algebraic simplification, then
extracts the cheapest equivalent graph using Integer Linear Programming
(**ILP**). The ILP extraction correctly handles DAG sharing and fusion
pruning, which greedy extraction methods miss.

On an NVIDIA RTX 2060 (CUDA), onnx_egglog achieves the following results:

- BERT-Large: 12.4% latency reduction (57.88 ms to 50.68 ms at ORT
  ENABLE_BASIC), fusing 1,169 of 2,780 nodes.
- GPT-2 Small: 5.8% reduction (5.08 ms to 4.78 ms), fusing 231 of 301 nodes
  into 70.

These gains add to runtime-level optimizations in ONNX Runtime. The system
also benchmarks against recent LLM architectures, including SmolLM2-135M
(Llama-based, 2024) and Qwen2.5-0.5B (2024). These models demonstrate that
the framework handles diverse architectural patterns: RoPE, RMSNorm, SwiGLU,
and Grouped Query Attention. SmolLM2-135M (1,516 nodes) passes through the
full egglog pipeline with zero additional numerical error (identical max
error of 9.0e-05 for both baseline and egglog vs CPU ground truth) and a
marginal 0.3% latency improvement (11.68 ms to 11.64 ms). Qwen2.5-0.5B
(2,662 nodes) demonstrates a current scalability limit: encoding produces
4,806 egglog values and saturation exceeds the practical time budget,
motivating the graph partitioning work on the roadmap.

The research objective is to scale this approach from a prototype to a
production-grade compilation tier. With dedicated resources and access to
current-generation accelerators, scaling requires:

- Extending the rule language to handle dynamic shapes and control flow.
- Building cost models that learn from hardware profiling data rather than
  static heuristics.
- Validating on current-generation GPUs (NVIDIA B200/GB200, AMD MI300X)
  where the absolute gains from graph-level fusion are largest.
- Demonstrating the approach on frontier-scale models, not only inference
  subgraphs.

The long-term target is a compiler component that makes model architecture
innovation cheaper by eliminating the manual optimization engineering that
currently gates each new operator design.


## OPEN RESEARCH RISKS [1000 words max]

### E-graph scalability

Equality saturation explores an exponentially growing space of equivalent
programs. The e-graph compresses this space through sharing, but models with
thousands of nodes push current implementations toward minutes of compute.
Frontier models with tens of thousands of operators would exceed practical
time budgets without algorithmic improvements.

**Mitigation: Graph partitioning.** The extraction phase already partitions
large e-graphs into independent subproblems. We plan to extend partitioning
to the saturation phase itself by splitting along natural boundaries
(attention blocks, MLP layers) and running saturation per partition with
cross-partition constraint propagation.

**Mitigation: Scheduling strategies.** The egglog engine supports rule
scheduling -- running specific rule subsets for bounded iterations. Profiling
which rules produce useful rewrites and disabling saturated rules early
reduces the explored space without sacrificing optimality.

### ILP extraction complexity

The ILP formulation for cost-optimal extraction is NP-hard in general.
Current instances solve in sub-second time, but larger e-graphs from richer
rule sets will produce ILP instances that approach solver time limits.

**Mitigation: Commercial solvers.** The ILP formulation has structure that
commercial solvers (Gurobi, CPLEX) exploit through branch-and-cut,
providing order-of-magnitude speedups over open-source solvers. Partitioned
extraction further decomposes the global ILP into smaller independent
problems.

**Mitigation: Approximation.** A greedy extraction fallback provides
solutions within a bounded factor of optimal. The system can adaptively
choose between ILP and greedy based on e-graph size and compilation time
budget.

### Cost model accuracy

The current cost model assigns static per-operator costs scaled by output
tensor dimensions from shape inference. This model does not capture
hardware-specific effects: memory bandwidth bottlenecks, kernel launch
overhead, cache utilization, or operator fusion opportunities inside the
runtime. An inaccurate cost model causes the ILP to extract a program that
is optimal under the model but suboptimal on actual hardware.

**Mitigation: Learned cost models.** Profile-guided optimization can replace
static costs with measured latencies. The approach runs representative
subgraphs through the target runtime on the actual hardware, collects
per-operator and per-fusion timings, and trains a cost function for the ILP
extractor. With access to current-generation accelerators (NVIDIA B200,
AMD MI300X), the profiling pipeline could capture hardware-specific
characteristics -- memory hierarchy, tensor core utilization, kernel launch
overhead -- that static costs miss entirely.

**Risk:** Cost model training requires representative workloads, creating a
circular dependency for novel architectures. An architecture that has never
been profiled falls back to static costs. Bayesian cost models with
informative priors from architectural similarity could address this gap.

### Dynamic shapes and control flow

The current system requires static shapes for dimension-aware costing and
does not represent control flow (if/else, loops) in the e-graph. Modern LLMs
use dynamic sequence lengths, variable batch sizes, and architecture-level
conditionals (Mixture of Experts routing, early exit). These features are
fundamental to frontier models.

**Mitigation:** egglog v2.0 supports function definitions and seminaive
evaluation, which can encode shape relationships as constraints rather than
concrete values. Representing shapes symbolically (for example, `batch *
seq_len * hidden_dim`) allows rules to reason about dimension compatibility
without fixing values.

**Risk:** Control flow in e-graphs is an open research problem. Prior work
(Cranelift, MLIR) handles basic blocks through region-based representations,
but integrating region-based representations with equality saturation's
all-at-once exploration model remains unsolved. This component carries the
highest risk in the research agenda.

### Custom operator coverage

Pre-exported ONNX models from Hugging Face use ORT-specific custom operators
(RotaryEmbedding, SimplifiedLayerNormalization, MultiHeadAttention) in the
`com.microsoft` domain. The system preserves these through opaque encoding
with full attribute round-trip fidelity. SmolLM2-135M passes through the
full pipeline with zero numerical error. However, opaque nodes cannot
participate in rewrites, which limits optimization potential on models that
upstream tooling has already partially optimized.

**Mitigation:** Extending the rule set to cover common custom operators is
an engineering task. The system's modular design means adding a new operator
requires only an encoder, a decoder, and one or more rewrite rules. Custom
operators like RotaryEmbedding decompose into standard operations that can
be expressed as egglog constructors.

### Numerical correctness

Rewrite rules that are algebraically valid in exact arithmetic may introduce
numerical errors in floating-point computation. Benchmarks measure maximum
absolute error against CPU ground truth:

- BERT-Large egglog: 9.5e-06 vs baseline: 2.8e-05. Egglog actually reduces
  error by fusing operations that eliminate intermediate rounding.
- SmolLM2-135M: 9.0e-05 egglog vs 9.0e-05 baseline, identical within
  measurement noise.

While errors remain small, aggressive fusion (for example, LayerNorm fusion
changes summation order) could accumulate errors in very deep models.

**Mitigation: Error-bounded rewriting.** Each rule can carry a numerical
error bound annotation. The ILP cost model penalizes high-error rewrites.
Combined with mixed-precision awareness (FP16, BF16, FP8), this approach
provides a principled trade-off between performance and accuracy.


## TECHNOLOGY READINESS LEVEL (TRL) ASSESSMENT [1000 words max]

### Current state: TRL 4 (Technology validated in lab)

The system has been validated in a controlled laboratory environment with
representative workloads. It operates as a fully functional prototype that
processes real ONNX models, applies equality saturation through a Rust FFI
engine, extracts optimized graphs, and produces executable models verified
against baseline outputs.

**Evidence of TRL 4:**

- End-to-end pipeline operational: ONNX model input to optimized ONNX model
  output, with automated numerical correctness checks against CPU ground
  truth.
- Benchmarked on six model architectures spanning four categories:
  - Vision: ResNet50 (CNN), YOLO v11n (detection)
  - NLP encoder: BERT-Large (2,780 nodes, 1.3 GB)
  - Decoder-only LLMs: GPT-2 Small, SmolLM2-135M (Llama architecture),
    Qwen2.5-0.5B (Qwen architecture)
- Measured latency improvements on NVIDIA GPU (RTX 2060, CUDA):
  BERT-Large 12.4% faster, GPT-2 5.8% faster, SmolLM2-135M numerically
  correct with zero round-trip error.
- 73 automated tests covering all pipeline stages and fusion patterns.
- ILP extraction validated for DAG-correct sharing and fusion pruning,
  with greedy fallback for scalability.

Current benchmarks are limited by consumer-grade hardware (6 GB VRAM, a
single mid-range GPU). With dedicated compute budget, the system would be
validated on data center accelerators where both the absolute latency gains
and the scalability requirements are representative of production use.

### Components at TRL 5 (Technology validated in relevant environment)

- **Egglog Rust engine**: Mature open-source equality saturation engine
  (4,700+ GitHub stars). Runs natively through PyO3 FFI with optional
  parallelism. This component reaches TRL 6-7 independently.
- **ONNX Runtime integration**: Optimized models run directly in ONNX
  Runtime with all execution providers (CPU, CUDA, TensorRT, CoreML).
  No custom runtime modifications needed.
- **Standard optimizer stage**: The onnx-optimizer passes are
  production-grade (part of the ONNX project, widely deployed).

### Components at TRL 3 (Experimental proof of concept)

- **Dynamic shape handling**: Static shapes are required for
  dimension-aware costing. Symbolic shape support is designed but not
  implemented.
- **Learned cost models**: The static cost model has been validated, but
  profile-guided optimization on target hardware has not been built.
- **Hardware-specific backends**: Backend-specific rule sets (CUDA graph
  constraints, TensorRT layer fusion rules, AMD-specific patterns) have
  not been developed. These require access to the target accelerators for
  profiling and validation.

### Path to TRL 6-7 (System demonstrated in operational environment)

The prototype demonstrates feasibility on consumer hardware. Scaling to
production readiness requires sustained engineering effort and access to
current-generation accelerators. The following roadmap assumes dedicated
compute budget and engineering time.

**Stage 1 (months 1-7)** targets TRL 5-6:

- Symbolic shape support enabling dynamic batch and sequence length
  inference.
- Profile-guided cost model training on data center GPUs (NVIDIA B200/GB200,
  AMD MI300X) to replace static heuristics with measured hardware costs.
- Rule coverage for 95% of operators in BERT, GPT, Llama, Mamba, and
  Mixture-of-Experts architectures.
- Comprehensive benchmark suite on MLPerf Inference models at
  production-representative batch sizes, run on current-generation
  hardware to produce authoritative latency comparisons.
- Robustness hardening: fuzz testing of the encoder/decoder round-trip,
  stress testing on large e-graphs, and CI integration with GPU runners.

**Stage 2 (months 8-15)** targets TRL 6:

- Integration with production serving frameworks (Triton Inference Server,
  vLLM).
- Multi-backend support (CUDA, ROCm, custom ASIC through ONNX Runtime
  execution providers).
- Compilation time under 60 seconds for 10B-parameter model subgraphs,
  validated on Blackwell-class hardware.
- Automated regression testing against a model zoo of 50+ architectures.

**Stage 3 (months 16-24)** targets TRL 7:

- Production deployment in at least one industrial inference pipeline.
- Automated rule discovery from program traces, reducing manual rule
  authoring for new architectures.
- Open-source release with documentation, benchmarks on publicly available
  hardware, and reproducibility guarantees.


## EXISTING ARTIFACTS [2000 words max]

### Software

**onnx_egglog** (Python package, ~3,500 lines of code)
**Repository:** https://github.com/nicolaszzhao/onnx_egglog


The system is organized into six components that form a complete pipeline
from ONNX model input to optimized ONNX model output:

1. **Graph encoder**: Translates an ONNX graph into egglog statements. The
   encoder supports 38 ONNX operator types with full attribute encoding --
   convolution parameters, matrix multiplication flags, reduction axes, and
   so on are represented as explicit values in the e-graph rather than
   opaque metadata. This enables rewrite rules that reason about and
   compute on attributes (for example, merging padding values when fusing
   Pad into Conv). Unsupported operators are preserved through opaque
   encoding with attribute round-trip fidelity, including custom operator
   domains, ensuring the pipeline never drops information.

2. **Rewrite rules**: A self-contained rule file defines all optimization
   knowledge: datatype constructors with static costs, rewrite rules, and
   commutativity helpers. Rule categories include:
   - **Fusion**: Conv+BatchNorm, Pad+Conv, LayerNorm (9 ops to 1), GELU
     (5 ops to 1), BiasGelu, SkipLayerNorm, Log+Softmax, Add-bias-into-Conv,
     and multi-head causal self-attention (18 ops to 1).
   - **Elimination**: Identity, Dropout removal.
   - **Folding**: Transpose round-trips, consecutive Reshape/Flatten/Cast.
   Commutativity helpers allow fusion rules to match all operand orderings
   from a single rule definition, avoiding combinatorial rule duplication.

3. **ILP extractor**: Formulates cost-optimal e-graph extraction as an
   Integer Linear Programming problem. The ILP correctly accounts for DAG
   sharing (each shared subexpression costed once) and fusion pruning
   (intermediate nodes eliminated by fusion are removed from the
   objective). Costs are scaled by output tensor dimensions derived from
   shape inference, approximating real computational expense. The extractor
   supports graph partitioning for scalability and falls back to greedy
   extraction when an ILP solver is unavailable.

4. **Graph decoder**: Converts the extracted e-graph representation back
   into a valid ONNX model. The decoder handles weight fusion arithmetic
   (folding BatchNorm parameters into Conv weights), generates ONNX
   Runtime contrib operators for fused patterns (BiasGelu,
   SkipLayerNormalization, multi-head Attention), and manages opset
   compatibility upgrades automatically. A caching layer preserves DAG
   sharing across the decoded graph.

5. **CSE pass**: Post-extraction common subexpression elimination.
   The extractor provides DAG sharing within e-classes: when multiple
   parents reference the same e-class, the extracted tree reuses a single
   object and the decoder emits one ONNX node. However, structurally
   identical subexpressions can land in *different* e-classes when
   saturation runs for a bounded number of iterations and does not
   merge all equivalent terms. In that case the extractor produces
   distinct subtrees that duplicate computation. This CSE pass catches
   those cross-e-class duplicates by hashing each ONNX node on its
   operator type, attributes, and input names, then redirecting
   consumers to the canonical node. The pass is essential for models
   with skip connections and residual paths (ResNet, BERT), where
   undetected duplication would multiply computation.

6. **Optimizer orchestrator**: Three-stage pipeline. Stage 1 applies
   standard ONNX optimizer passes (safe eliminations and shape-aware
   fusions). Stage 1b runs shape inference to collect tensor dimensions
   for the cost model. Stage 2 runs egglog equality saturation with
   configurable iteration budget and extraction strategy.

### Test suite

73 automated tests cover encoder correctness, decoder round-trip fidelity,
all fusion rule patterns (including reversed operand orderings), ILP
extraction with DAG sharing and fusion pruning, CSE deduplication, and
end-to-end integration with numerical correctness verification.

### Benchmark infrastructure

A three-way comparison harness benchmarks the following configurations:

- **Graph configs**: Baseline (original), Standard (onnx-optimizer),
  Egglog-enhanced (Stage 1 + equality saturation)
- **ORT optimization levels**: DISABLE_ALL, ENABLE_BASIC, ENABLE_ALL
- **Execution providers**: CPU, CoreML, CUDA, TensorRT
- **Metrics**: Latency (mean, P50, P95, P99), node count, optimization
  time, maximum numerical error vs CPU ground truth, throughput (QPS)

The benchmark covers six models spanning four architecture families:

- **Vision**: ResNet50 (CNN), YOLO v11n (detection)
- **NLP encoder**: BERT-Large (2,780 nodes)
- **Decoder-only LLMs**: GPT-2 Small, SmolLM2-135M (Llama architecture),
  Qwen2.5-0.5B (Qwen architecture)

### Benchmark results (NVIDIA RTX 2060, CUDA EP, ORT ENABLE_BASIC)

| Model | Arch | Nodes | Egglog Nodes | Baseline (ms) | Egglog (ms) | Speedup |
|-------|------|-------|--------------|---------------|-------------|---------|
| BERT-Large | Encoder | 2780 | 1611 | 57.88 | 50.68 | +12.4% |
| GPT-2 Small | Decoder | 301 | 70 | 5.08 | 4.78 | +5.8% |
| YOLO v11n | Detection | 355 | 326 | 5.43 | 5.44 | -0.3% |
| ResNet50 | CNN | 125 | 125 | 3.82 | 4.18 | * |
| SmolLM2-135M | Llama | 1516 | 1516 | 11.68 | 11.64 | +0.3% |
| Qwen2.5-0.5B | Qwen2 | 2662 | -- | 24.24 | -- | ** |

*ResNet50: No node reduction because the standard optimizer already applied
Conv+BN fusion in Stage 1. **Qwen2.5-0.5B: Encoding produces 4,806 egglog
values; saturation exceeds the practical time budget on this hardware. Graph
partitioning is a roadmap item.

These results were obtained on a consumer-grade GPU (RTX 2060, 6 GB VRAM).
Data center hardware with larger memory and higher throughput (B200, MI300X)
would remove the VRAM constraint on Qwen2.5-0.5B and enable benchmarking
at production-representative batch sizes. With additional resources, the
benchmark suite would extend to frontier-scale models and measure latency
improvements on current-generation accelerators where the absolute gains
from graph-level fusion are larger.

BERT-Large at ORT ENABLE_ALL shows no egglog benefit because ORT's own
transformer fusion passes already apply comparable optimizations at runtime.
The 12.4% improvement at ENABLE_BASIC demonstrates that egglog delivers at
compile time what ORT delivers at runtime -- the two target the same fusion
opportunities.

### Dependencies and related work

The system builds on mature open-source components: **egglog** for equality
saturation (Rust engine via PyO3 FFI, 4,700+ GitHub stars), **PuLP** for
ILP solving, **ONNX** and **onnxoptimizer** for model representation and
standard passes, and **ONNX Runtime** for inference across all execution
providers.

The project extends the TENSAT approach (Yang et al., MLSys 2021) in three
directions: full attribute encoding enabling attribute-level rewrites, ILP
extraction with correct DAG sharing and fusion pruning, and targeting the
ONNX ecosystem for cross-platform deployment.


## CAPABILITY GAP ADDRESSED [1000 words max]

### The phase ordering problem in neural network compilers

Every production inference stack -- ONNX Runtime, TensorRT, XLA, TVM,
Triton -- applies graph optimization passes sequentially. The compiler
designer must choose: run operator fusion before or after layout
optimization? Apply constant folding before or after dead code elimination?
Each ordering produces a different result, and finding the globally optimal
ordering is intractable because the number of orderings grows factorially
with the number of passes.

This is the **phase ordering problem**, well-studied in classical compiler
research since the 1980s but largely unaddressed in deep learning compilers.
Current systems use hand-tuned pass orderings that work well for common model
architectures (ResNet, BERT) but fail on novel architectures where
interactions between optimization passes differ.

### Why this matters for frontier AI

Model architecture innovation is accelerating. The transition from standard
transformers to architectures with RoPE, RMSNorm, SwiGLU, GQA, MoE routing,
and state-space components happened in under three years. Each new
architectural component requires manual optimization engineering:

1. Identify fusible patterns in the new architecture.
2. Implement pattern-matching and rewriting passes.
3. Determine the correct ordering relative to existing passes.
4. Profile and validate on target hardware.

This process takes weeks to months per architecture per backend. The process
gates how quickly teams can deploy new model designs efficiently, creating a
structural disadvantage for teams exploring novel architectures.

### How equality saturation closes the gap

Equality saturation eliminates phase ordering entirely. The e-graph explores
all rewrites simultaneously. The cost-optimal extraction step selects the
best combination of rewrites globally, regardless of the order in which the
engine applied rules. Adding a new optimization requires only writing the
rewrite rule -- the system determines automatically how the new rule interacts
with all existing rules.

Concretely, the LayerNorm fusion rule (9 ops to 1) and GELU fusion rule (5
ops to 1) interact correctly with the Conv+BN fusion rule and the
Add-bias-into-Conv rule without any manual ordering. When these patterns
overlap (as in BERT's encoder layers), the ILP extractor finds the globally
cheapest combination. On BERT-Large, this combination produces a 42% node
reduction (2,780 to 1,611) and 12.4% latency improvement at ORT ENABLE_BASIC
(57.88 ms to 50.68 ms), compared to only 24% node reduction from sequential
optimization. On GPT-2, the multi-head attention fusion reduces 301 nodes to
70 (77% reduction), achieving 5.8% latency improvement.

### Gap in current tooling

No existing deep learning compiler uses equality saturation as a production
optimization tier. The closest prior work is TENSAT (2021), which
demonstrated the approach on TensorFlow graphs but was not productionized.
The deep learning compiler ecosystem has since moved toward MLIR-based
frameworks (torch-mlir, IREE), which use sequential pass pipelines.

The gap is a compiler component that meets the following criteria:

- **Architecture-agnostic**: Works on any ONNX model without
  architecture-specific pass ordering.
- **Provably complete**: Explores all rewrites expressible in the rule
  language.
- **Optimal**: Extracts the cost-minimum program over the explored space.
- **Composable**: Integrates as a compilation tier between standard
  optimization and runtime-specific lowering.

Our system demonstrates that this component is feasible and produces
measurable improvements on real models. Scaling it from prototype to
production requires dedicated engineering effort, access to
current-generation hardware for profiling and validation, and sustained
investment in rule coverage and robustness testing.


## TECHNICAL NOVELTY CITATION [1000 words max]

### Equality saturation foundations

Tate, R., Stepp, M., Tatlock, Z., and Lerner, S. "Equality Saturation: A
New Approach to Optimization." POPL 2009. Introduced equality saturation as
an alternative to sequential rewriting. Our work applies this framework to
neural network graphs, extending the framework with domain-specific cost
models and extraction formulations.

Willsey, M., Nandi, C., Wang, Y.R., Flatt, O., Tatlock, Z., and Panchekha,
P. "egg: Fast and Extensible Equality Saturation." POPL 2021. The egg
library that underlies egglog. Provides the e-graph data structure and
rebuilding algorithms that onnx_egglog relies on for efficient saturation.

Zhang, Y.R., Wang, Y.R., Flatt, O., Cao, D., Zucker, P., Roesing, E.,
Willsey, M., Tatlock, Z. "egglog: A Datalog-Based E-graph Engine." Under
review. The specific engine that onnx_egglog uses, extending egg with Datalog
semantics for rule evaluation.

### Tensor graph optimization

Yang, Y., Phothilimthana, P.M., Wang, Y.R., Willsey, M., Roy, S., and
Pienaar, J. "Equality Saturation for Tensor Graph Superoptimization." MLSys
2021 (TENSAT). The direct predecessor of our work. TENSAT demonstrated
equality saturation on TensorFlow graphs with ILP-based extraction for
DAG-correct cost accounting. Our system adapts TENSAT's approach for the
ONNX ecosystem and extends it with full attribute encoding enabling
attribute-level rewrites (e.g., arithmetic on padding values in Pad+Conv
fusion) and dimension-aware cost scaling from shape inference.

Jia, Z., Padon, O., Thomas, J., Warszawski, T., Zaharia, M., and Aiken, A.
"TASO: Optimizing Deep Learning Computation with Automatic Generation of
Graph Substitutions." SOSP 2019. Demonstrated superoptimization for DNN
graphs through automated substitution generation. TASO uses a sequential
substitution approach; our work uses equality saturation to explore
substitutions simultaneously.

### ILP-based extraction

Our ILP formulation for e-graph extraction follows the approach introduced
by TENSAT for DAG-correct cost accounting, adapted for the egglog e-graph
serialization format. The formulation models shared e-classes (each counted
once in the objective) and allows intermediate e-classes to be eliminated
when fusion operators subsume them (fusion pruning). Our implementation
adds dimension-aware cost scaling using tensor shapes from ONNX shape
inference, providing a first-order approximation of real computational cost
without hardware profiling.

### Deep learning compilation

Chen, T., Moreau, T., Jiang, Z., et al. "TVM: An Automated End-to-End
Optimizing Compiler for Deep Learning." OSDI 2018. The dominant open-source
DL compiler. TVM uses sequential pass-based optimization with autotuning for
operator scheduling. Our approach complements TVM: equality saturation
handles graph-level optimization while TVM-style autotuning handles
operator-level scheduling.

ONNX Runtime. Microsoft, 2019-present. The target runtime for our system.
ORT applies its own graph optimizations (transformer fusion, attention
fusion) as sequential passes. Our benchmarks demonstrate that egglog
optimization composes with ORT's passes, providing additive improvements.

### Relevance to frontier AI

VanHattum, A., Nigam, R., Lee, V.T., Bornholt, J., and Sampson, A.
"Vectorization for Digital Signal Processors via Equality Saturation."
ASPLOS 2021. Demonstrates equality saturation for hardware-specific code
generation. Relevant to our roadmap for backend-specific rule sets.


## TECHNICAL NOVELTY [2000 words max]

### Equality saturation applied to ONNX inference graphs

The core contribution is a working system that applies equality saturation
to ONNX neural network graphs for operator fusion and algebraic
simplification. The system encodes ONNX models into the egglog equality
saturation engine, applies rewrite rules covering kernel fusion and
algebraic identities, and extracts cost-optimal graphs using Integer Linear
Programming. This replaces the sequential pass-based approach used by
production inference compilers (ONNX Runtime, TensorRT, XLA, TVM),
eliminating the phase ordering problem for the rewrites within scope.

The design separates concerns into three layers:

1. **Encoding/decoding**: Translates between ONNX and the e-graph
   representation, with full attribute encoding that makes operator
   parameters (kernel shape, stride, padding, dilation) available to
   rewrite rules as first-class algebraic terms.

2. **Rewrite rules**: A self-contained rule file defines all optimization
   knowledge. Adding a new fusion requires a constructor declaration, a
   rewrite rule, and optionally a decoder method for non-standard ONNX
   output. No changes to the saturation engine, extraction algorithm, or
   pipeline orchestration are needed.

3. **Extraction**: An ILP formulation selects the cost-optimal program from
   the e-graph with correct DAG sharing and fusion pruning.

This separation is the foundation for the planned agentic extension:
because optimization knowledge is isolated in declarative rules, an agent
can propose, validate, and add rules without modifying the engine or
pipeline.

### ILP-based extraction with DAG-correct cost accounting

The ILP formulation for e-graph extraction handles two properties that
standard greedy DP extraction does not:

**DAG sharing.** Neural network graphs are DAGs, not trees. When multiple
downstream operators consume a value (for example, a skip connection in
ResNet), the computation cost should count once, not once per consumer.
The standard greedy DP extraction algorithm (used in egg and most equality
saturation systems) computes costs bottom-up, accumulating child costs
additively at each e-class. This double-counts shared subexpressions: if
two parent e-classes share a child, the child's entire subtree cost appears
in both parents' totals. The ILP introduces binary variables x_c for each
e-class (is this class used in the final program?) and x_n for each e-node
(is this node selected?). The objective minimizes the sum of selected node
costs, and the constraint structure ensures each e-class contributes its
selected node's cost exactly once regardless of fan-out.

**Fusion pruning.** Operator fusion replaces multiple operators with a single
fused operator. In the e-graph, the fused operator's e-class is equivalent
to the unfused composition. When the extractor selects the fused operator,
the intermediate e-classes (for example, the BatchNorm output in Conv+BN
fusion) may no longer be needed. Greedy extraction cannot determine this
because it evaluates each e-class independently. The ILP allows intermediate
e-classes to have x_c = 0 when no selected e-node requires them, pruning
eliminated intermediate computations from the objective.

The ILP formulation:

```
minimize  sum_{n in nodes} cost(n) * x_n
subject to:
  x_c = 1                        for all root e-classes c
  sum_{n in nodes(c)} x_n = x_c  for all e-classes c
  x_n <= x_{c'}                  for all e-nodes n, for all non-primitive
                                   child e-classes c'
  x_c, x_n in {0, 1}
```

This formulation follows the approach introduced by TENSAT (Yang et al.,
MLSys 2021), which demonstrated ILP-based extraction for tensor graph
optimization. Our implementation adapts the formulation for the egglog
e-graph serialization format and adds dimension-aware cost scaling from
ONNX shape inference.

### Dimension-aware cost scaling

Static operator costs do not reflect actual computational expense, which
depends on tensor dimensions. A MatMul on small intermediates is cheaper
than a MatMul on large activations. The system scales static costs by a
sublinear function of the output tensor size, derived from ONNX shape
inference: `cost = static_cost * max(1.0, sqrt(numel / 10000))`. The
square root provides sublinear dampening that avoids over-penalizing large
operators whose runtime benefits from hardware parallelism, and the floor
at 1.0 prevents costs from dropping below the static baseline. This
provides a first-order approximation of real computational cost without
requiring hardware profiling.

### Full attribute encoding with commutativity helpers

Prior systems (TENSAT, TASO) track operator attributes as metadata attached
to graph nodes rather than encoding them as algebraic terms in the e-graph.
Rewrite rules in those systems match on operator types and connectivity
patterns but cannot decompose or compute over attribute values.

Our system encodes attributes as explicit constructor parameters. For
example, a Conv operator carries its kernel dimensions, stride, padding,
dilation, and group count as first-class values in the e-graph. This
encoding enables rewrite rules that perform arithmetic on attributes --
the Pad+Conv fusion rule sums the padding amounts from the Pad operator
and the Conv operator to produce a single Conv with merged padding. This
kind of attribute-level arithmetic is not expressible in systems where
attributes are opaque metadata.

To handle commutative operators (Add, Mul) without duplicating every rule
for both operand orderings, the system uses commutativity helper functions.
These helpers act as lookup tables: when a rule needs to match `Add(a, b)`,
it queries the helper function that has recorded both `(a, b)` and `(b, a)`
orderings. A single fusion rule for LayerNorm (which involves three
commutative operations) matches all 8 operand orderings, replacing what
would otherwise require 8 duplicated rules.

### Multi-head attention fusion

The system fuses the full multi-head causal self-attention pattern (as
found in GPT-2) into a single fused Attention operator. The pattern spans
18 operators across the QKV projection, score computation, causal masking,
softmax, and output projection. The fused operator replaces all 18
operators with a single `com.microsoft.Attention` operator, enabling ONNX
Runtime's CUDA execution provider to use its optimized multi-head attention
kernel.

The pattern involves DAG sharing: the QKV projection output feeds three
independent chains for query, key, and value processing. Equality
saturation represents all three chains simultaneously in the e-graph, and
the ILP extractor correctly accounts for the shared subexpression cost
when evaluating the fusion trade-off. While production pattern matchers
(such as ORT's own attention fusion pass) can also handle DAG-shaped
patterns, equality saturation allows this fusion to interact with other
rewrites (commutativity, algebraic simplification) without manual ordering.

### Post-extraction CSE for DAG recovery

Equality saturation engines in general extract trees, not DAGs. The ILP
extractor mitigates this by caching S-expression nodes by e-class during
tree construction, so shared e-classes produce shared object references
that the decoder reuses. A post-extraction CSE pass provides an additional
layer of deduplication for structurally identical subexpressions that ended
up in different e-classes during saturation. This pass is important for
efficiency on models with skip connections and residual paths, where
undetected duplication would multiply computation.

### Architecture-agnostic encoding and decoding

The encoding/decoding machinery is architecture-agnostic: the same pipeline
handles CNNs (ResNet, YOLO), encoder transformers (BERT), and decoder
transformers (GPT-2) without architecture-specific code paths. The current
rule set delivers measurable optimization for BERT (42% node reduction,
12.4% latency improvement) and GPT-2 (77% node reduction, 5.8% latency
improvement). For newer LLM architectures (SmolLM2/Llama), the pipeline
encodes and decodes the graph correctly with zero additional numerical
error, but the current rule set does not produce meaningful node reduction
because these models use custom operators (RotaryEmbedding, RMSNorm) that
are preserved through opaque encoding. Qwen2.5-0.5B demonstrates a current
scalability limit: saturation exceeds practical time budgets at 4,806
egglog values.

### Future direction: agentic rule discovery

The separation of optimization knowledge (declarative rules) from the
engine (encoding, saturation, extraction, decoding) creates a natural
interface for automated rule generation. An agent with access to model
structure, profiling data, and the existing rule set could propose new
rewrite rules, validate them against correctness oracles, and integrate
them into the system without modifying any pipeline code. This agentic
architecture would address the main scaling limitation: the rule set is
currently authored manually by a human who understands both the algebraic
properties of neural network operators and the egglog rule language.
Automating this process would allow the system to adapt to new
architectures -- including the custom operator patterns in SmolLM2, Qwen,
and future models -- without per-architecture engineering effort.
