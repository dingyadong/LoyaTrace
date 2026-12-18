# From model code to a research claim

**v0.05 · In testing**　·　[Home](../README.en.md) · [简体中文](research.zh-CN.md) · [Reviewing evidence](claims.en.md)

**Can one more correct answer tell us why a model improved?** Run this in the repository root with Python 3.10 or later.

```sh
python loyatrace.py challenge examples/challenge.json
```

The [hypothetical data](../examples/challenge.json) show an increase from 8 to 9 correct answers out of 10. The submitted claim says reduced interference was the only reason. Expect exit **1**. Section 10 of `claim-001.md` gives two models that reproduce every observed answer. One would predict 8 correct answers and the other 9 under the proposed ideal intervention. Blocking six paths together would separate 4,032 candidate pairs. This intervention has not been run.

## Check a model

Install PyTorch and NumPy for your machine. For `--lean` or an independent specification, also [prepare Lean, Mathlib and TorchLean](guide.en.md#optional-dependencies-and-full-checks). Replace uppercase placeholders with your own values.

```sh
python loyatrace.py init --demo
python loyatrace.py model examples/model_block.py --lock work/block.json
```

Review the [model](../examples/model_block.py) and `work/block.json` against your question. This example uses two rows of width four, fixed sinusoidal positions, shared Q and K weights, a frozen V, a scale of 0.5, causal attention, ReLU, a residual and LayerNorm. Save the printed digest separately. Locking creates a new file and refuses to overwrite one. An error already present in the first version still requires independent review.

```sh
python loyatrace.py model examples/model_block.py --against work/block.json --sha256 LOCK_SHA256 --lean
```

Find the report in the printed directory under `runs/research/`. To exercise the failure case, copy the factory and change `scale=0.5` to `scale=1.0`, then check the copy against the same original contract and digest. Omitting the argument would select the same default scale in this example.

| Question | Where to look |
| --- | --- |
| What changed? | `graph.json` records FX nodes, source locations, order, arguments, shapes and parameter roles. `contract.json` is the expected graph. See `changes` in `result.json` for individual differences. |
| What needs another check? | Re-run `--against` after edits. On a mismatch, `rerun` describes the scope and `affected` lists local reports, generated goals or receipts explicitly linked to that contract. Historical records stay intact. External references are outside this search. |
| Where did a value differ? | `tests`, `steps` and `counterexamples` record nodes, indices, measured and reference values and absolute differences. Read `gaps` and `lean.scope` for incomplete checks. |
| What did Lean verify? | Supported graphs produce `mapping.json` and `Spec.lean`. Using `--lean` or a contract with a separate specification emits `Proof.lean` and runs `Audit.lean`. See `lean.log` for statements, axioms and kernel replay. |

Read `level` for the implementation check, `numerical` for the finite comparisons and `lean.levels` for each formal goal. Output labels are in Chinese.

| Level | Scope |
| --- | --- |
| 严格等价性已证明 | Strict equivalence of the two generated fixed-shape real definitions in `Goal.graph`. This example distributes the scale over the dot product. Other terms share the same translation rules. Both sides could share a translation error. |
| 给定条件下等价性已证明 | In `Goal.mask8` a future key has zero weight under TorchLean's causal mask. Replacing its value leaves that contribution unchanged. The proof includes indices satisfying the premise. |
| 有限测试暂未发现差异 | No difference found on the finite samples within the specified tolerances. |
| 已发现不一致 | Contract change or numerical mismatch. Freezing a parameter can change the contract without changing a prediction. |
| 暂时无法验证 | Trace failure, unsupported rule or check unavailable. Read the recorded reason. |

The Lean definitions quantify over real inputs, weights and position tables. Shared weights use one symbolic variable. Softmax and causal masking use TorchLean. Other operations such as row normalization have explicit definitions. These generated goals are separate from registered research statements. The proofs do not certify FX extraction, Python execution, floating-point kernels, weight provenance or training.

### Custom attention

Suppose you use `tril(sigmoid(0.75 × QKᵀ))` as the weights. Does the code compute this expression? Can you still describe the weighted sum as a convex combination of past and current values? That description requires nonnegative weights with each row summing to one.

Run these commands at the repository root. The second needs Lean and TorchLean. Expect exit **1** from the third.

```sh
python loyatrace.py model inspect examples/model_gated.py
python loyatrace.py model verify examples/model_gated.py --spec examples/gated.spec.json
python loyatrace.py model verify examples/model_gated.py --requires examples/unit-sum.requires.json
```

1. **Inspect the graph.** Read `graph.json` and look in `coverage.json` for observable matrices, unused parameters and gaps. The generic `spec-template.json` lists inputs and parameters. Write the question, operations and output independently. Inspection executes local code. Exit 0 here means the inventory completed.
2. **Check the implementation.** The [model](../examples/model_gated.py) has a frozen V, a trainable Q, a SiLU gate and a residual. Its [independent specification](../examples/gated.spec.json) also supplies the reference for two numerical AdamW steps. A one-off `verify` uses the current graph without a historical baseline. To track later changes use `--lock` and then `--against` with the separately saved digest as shown below.
3. **Try to falsify the claim.** The [requirements](../examples/unit-sum.requires.json) register `nonnegative`, `unit_sum` and `causal` at `tril`. For zero input the third row contains three 0.5s. Its sum is 1.5 even if the implementation matches the formula. Read `blocked_claims` in `result.json`. This tests the weights before multiplying by V. It does not establish that every output lies outside the convex hull.

Choose another observable matrix or a decoder site such as `weights/15`. The optional `at_most_one` property bounds each entry by one. Row sums use the last axis and the recorded `sum_atol`. The causal check requires exact zeros above the main diagonal and assumes this alignment. Automatic observations are diagnostic. Register the properties a claim relies on explicitly. Hidden weights inside a fused operator cannot be verified from its output alone.

**Bring a new architecture.** Start with the [factory interface](#extend-the-model) and compose supported operations. For a new primitive, supply a separate numerical reference as in this [CUDA example](../examples/model_fused.py) and inspect again. Extraction failures leave a gap or an error. These commands require CUDA with Jiterator. Expect **4** with `--lean` even when the numerical checks agree. No Lean translation or proof for this kernel is available.

```sh
python loyatrace.py model verify examples/model_fused.py
python loyatrace.py model verify examples/model_fused.py --lean
```

**Change one decoder layer.** [Prepare local weights](#check-a-pretrained-decoder) first. The [example](../examples/model_llama_variant.py) changes layer 15 in memory, switching its scale from 0.125 to 0.1875 and using Sigmoid. The [separate specification](../examples/llama.attention.json) uses zero-based indices. Unlisted layers retain standard attention. Select `softmax`, `sigmoid` or `relu_square`. The checker compares the actual scale and weight function at each layer. Omit the specification to see the conflict with standard attention. Custom attention cannot reuse a standard three-arm experiment.

```sh
python loyatrace.py model verify examples/model_llama_variant.py --attention examples/llama.attention.json --lean --threads 4
```

The same-precision and double-precision comparisons are separate. Either can expose a mismatch. The four decoder goals cover [specific properties](#check-a-pretrained-decoder) only. They leave full model and hardware semantics open.

### Replay on another computer

Copy the entire model report and get the printed digest through an independent channel. Check for private information before sharing factory source, experiment identifiers, inputs or measurements. Substitute the new path for `REPORT_DIR` and the digest of `manifest.json` for `REPORT_SHA256`.

```sh
python -S -B -X utf8 loyatrace.py model replay REPORT_DIR --sha256 REPORT_SHA256
```

Replay checks the manifest, recorded errors against thresholds, failure lists and blocked claims. No GPU, PyTorch or Lean is needed. Exit 0 retains the finite-test result. Exit 1 indicates a broken record or an observed mismatch. Read the message to distinguish them. Exit 4 preserves an incomplete result. Replay cannot regenerate every tensor or authenticate the source of the digest.

If tracing or experiment binding stopped early, the archive may contain no graph. Replay checks the manifest, source copy and failure record, displays the original reason and exits 4. Such records contain no measurements to recompute and cannot support a joint review.

To test relocation and tamper detection, choose a fresh destination. Use `RUN_DIR` and the receipt from `run --predict same`. Repeat `--model` for more reports. Add `--linked REPORT_DIR REPORT_SHA256` for a model tied to that same run.

```sh
python -m unittest discover -s tests -p test_v004.py -v
python -I -S -B -X utf8 examples/check_portable.py work/portable RUN_DIR --receipt-sha256 RECEIPT_SHA256 --model REPORT_DIR REPORT_SHA256
```

### Independent math specification

A decoder can omit a scale on day one and still match its own saved graph. Write the formula from the research question first. In [this example](../examples/block.spec.json), `["z", "attention", "q", "k", "v", true, 0.5]` sets the mask and scale explicitly.

```sh
python loyatrace.py model examples/model_block.py --lock work/independent.json --spec examples/block.spec.json
python loyatrace.py model examples/model_block.py --against work/independent.json --sha256 LOCK_SHA256
```

The first command locks the specification with the implementation. Review the question, assumptions and formula, then use the printed digest in the second command. A contract with a specification automatically requires a Lean check. To try both cases, run `python examples/check_spec.py work/first-spec-check` with a fresh directory. It keeps the model unchanged, sets the scale to 1 in a second specification and also checks the gated example. Success requires the original to pass and the altered version to produce both a numerical counterexample and an unsolved Lean goal.

| Field | Check |
| --- | --- |
| `question` and `assumptions` | Record the original question. Assumptions must match the factory declaration. Text adds no Lean axioms. The wording still needs independent review. |
| `bindings` and `aliases` | Give the role and shape of each input, trainable parameter, fixed parameter and buffer. Shared names point to one variable, as for the query and key weights. |
| `nodes` and `output` | List each step's name, operation, operands and constants in order. Name one output. Unused branches, missing parameters, duplicate names and dimension mismatches are rejected. |

Use fixed shapes with matrices and vector parameters. Core operations include `mm(x,y)`, `add(x,y)`, `relu(x)`, `linear(x,w,b)`, `layer_norm(x,w,b,eps)`, `softmax(x,causal)` and `attention(q,k,v,causal,scale)`. Also available are `transpose(x)`, `scale(x,s)`, `mul(x,y)`, `sub(x,y)`, `square(x)`, `tril(x,diagonal)`, `sigmoid(x)`, `silu(x)`. Supply each flag and constant explicitly. A JSON float becomes the exact rational value of its parsed binary representation. To add an operation, extend the [specification and evaluator](../tools/model_spec.py), [graph translator](../tools/model_lean.py) and [operator proofs](../tools/operators/Proof.lean).

Inspect both sets of steps in `mapping.json`. The ordinary `Goal.graph` compares functions generated from two graphs. `Goal.independent` also uses relevant results from [15 operator identities and three properties](../tools/operators/Spec.lean) to relate the extracted real-valued function to the separately specified definition. For example, one attention definition uses TorchLean and the other uses explicit exponential weights. NumPy independently evaluates the written steps for each sample. The proof covers real inputs and weights of the specified shapes. It does not verify the Python translator, floating-point execution, automatic differentiation or decoder templates.

To check the operator theorems on their own, use a fresh workspace with TorchLean ready. Keep an earlier `OperatorSemantics` registration intact. Use the new name for the 18 goals. If the v0.04 study already exists and matches these files, use just the last command.

```sh
python -c "import shutil; shutil.copytree('tools/operators', 'studies/OperatorSemanticsV004')"
python loyatrace.py pin OperatorSemanticsV004
python loyatrace.py prove OperatorSemanticsV004
```

### Extend the model

`model` executes local Python. Use only trusted files exposing a no-argument `build()` that returns `dict(model=net, inputs=(x,), assumptions=["…"])`. Use floating tensors of one dtype and fix the seed. FX placeholders represent dynamic inputs. Use `nn.Parameter`, `requires_grad=False`, `register_buffer` and object reuse for trainable, fixed, buffered and shared state. Inspect `unused`. Source files, declarations, graph, input and state digests, training mode and checker versions are pinned. Even comment changes may trigger a new check.

- **Forward pass.** Compare eager PyTorch, FX and a NumPy float64 interpreter on the supplied inputs, zeros, ones and four seeded random cases. Eager and FX outputs must match exactly. Absolute tolerances against NumPy are `1e-9` for fp64, `5e-5` for fp32, `0.02` for fp16 and `0.12` for bf16. These are screening thresholds. They give no global rounding guarantee. New generic model contracts record input and output digests for all seven cases. `history` checks bitwise output agreement on identical inputs. It stays unknown when historical observations are missing. Current weights cannot stand in for earlier outputs.
- **Training.** Supply both `optimizer` and `target` as in the example. Choose SGD, Adam or AdamW. See [two-step checks](#check-multiple-training-steps) for the state variables and tolerances.
- **Extensions.** Decorate a function with `@torch.fx.wrap` and pass `extensions={operation: independent_numpy_function}`. See the [cube example and regression tests](../tests/test_research.py). Adding a numerical rule does not grant a proof. To add Lean support, handle the arguments, dimensions and premises in the [translator](../tools/model_lean.py) and supply proofs and positive and negative tests.
- **Limits.** See the [general operations](../tools/model_graph.py) and the [decoder implementation](../tools/model_decoder.py). General Lean translation mainly covers matrices and vector parameters. The decoder handles integer tokens and multi-head layers separately. Other mask types, active dropout, data-dependent branches and other unsupported operations need separate checks.

### Check multiple training steps

```sh
python loyatrace.py model examples/model_adamw.py --lock work/adamw.json
python loyatrace.py model examples/model_adamw.py --against work/adamw.json --sha256 LOCK_SHA256
```

Set `training_steps` to a positive integer in the return value of `build()`. The default is two steps. This example checks four. Results cover the measured steps only.

The [example](../examples/model_adamw.py) uses FP16 on CUDA or BF16 on CPU with FP32 master weights. Inspect `steps` for the observed output type, gradients, new weights, step counters, first and second moments, AMSGrad maxima and gradient scaler state. The scaler increases the loss before backpropagation and unscales the gradients. A nonfinite gradient stops verification and leaves a gap.

- Use one parameter group, empty initial state, a single output matching the target shape, mean squared error and at most 256 trainable scalars. SGD supports momentum. Adam can couple weight decay to the gradient. AdamW decouples weight decay.
- With FP64, the checker compares slopes on both sides at step `1e-5` and half that step. Unstable derivatives, including detected kinks, leave a gap. The gradient tolerance is `2e-6`. A separate update check uses the measured gradients with tolerance `1e-12`. Frozen values must stay unchanged. Checks also cover parameter identity, sharing, optimizer configuration and the forward pass after the last update. Detected unmodeled hooks prevent a pass.
- For mixed precision set `amp="fp16"` or `amp="bf16"`. The checker approximates the gradient in FP64 at the current master weights before each step. The loss and gradient thresholds are `0.003` for FP16 and `0.02` for BF16. Master weight updates and moments use `2e-7`. These checks do not establish derivatives of quantized functions, behavior at nonsmooth points, checkpoint resumption or long-term trajectories.

### Check a pretrained decoder

[Prepare the SmolLM2 weights and dependencies](guide.en.md#try-a-pretrained-language-model). The [factory](../examples/model_llama.py) and [experiment](../examples/llama.json) read the same local inputs. `--predict same` registers a prediction of unchanged counts before running the model.

```sh
python loyatrace.py run examples/llama.json --predict same
python loyatrace.py model examples/model_llama.py --lock work/decoder.json
python loyatrace.py model examples/model_llama.py --against work/decoder.json --sha256 LOCK_SHA256 --bridge RUN_DIR --receipt-sha256 RECEIPT_SHA256 --lean
python loyatrace.py review --from-run RUN_DIR --receipt-sha256 RECEIPT_SHA256 --model-report MODEL_DIR --model-sha256 REPORT_SHA256
```

Review the contract and digests independently. Use the first command's experiment folder for `RUN_DIR` and the third command's report folder for `MODEL_DIR`. A complete linked report with exit 1 can still be passed to `review` to see which claims the differences block. Offline review works on a different machine. Running the actual model requires the relevant local environment.

| Comparison | What the checker does |
| --- | --- |
| Execution graph | Trace low-level PyTorch operations for each input length. `graphs` records operations, order, shapes and parameter identities. `scores` traces each weight function back to its axis, mask, scale and dot product. All positions must match exactly when replaying the graph. |
| Formulas | Reconstruct embeddings, RMSNorm, grouped-query attention, rotary positions, causal masking, residuals, gated feed-forward layers and the output projection from weights. Compare every layer's attention weights and hidden states and all vocabulary logits at every position. Test zero, maximum-token and seeded random inputs as well. |
| Precision | The FP32 reference shares basic PyTorch operators. FP64 uses separately written normalization, exponentials and position formulas. Both use elementwise `absolute error ≤ 5e-5 + 5e-5 × absolute reference`. `breakdown` separates the results. A shared tensor library can introduce common errors. The final predicted token must also agree. A different top token fails even within tolerance. A matching token cannot excuse an out-of-tolerance value. |
| Three experimental arms | Check the receipt, source, weights, actual tokens, labels and order. Replay baseline, promotion and erasure on the same model. Final-position vocabulary logits must exactly match archived values per sample. Both references also evaluate the interventions. |
| Lean | The [template](../tools/model_decoder_lean.py) instantiates a real-valued forward pass. `Goal.graph` proves that moving the scale inside the finite sum preserves its output. `Goal.group` checks group indices and `Goal.mask` checks that future tokens receive zero weight. `Goal.scoreError` bounds score error given bounds on accumulation and multiplication. |

Neither the graph-to-template translation nor the hardware error assumptions have been proved. Any threshold violation remains in the report even when all Lean goals pass.

Supported decoders use FP32, a single unpadded sequence, no cache, default full-width rotary positions, full causal masking, SiLU and eager Llama or Qwen2 attention. The pretrained example and three-arm linkage use SmolLM2. [Qwen2 tests](../tests/test_decoder_training.py) instantiate a small randomly initialized architecture. Pretrained Qwen weights, sliding windows, quantization, fused attention and large-model training remain outside this check.

## Test a causal explanation

`challenge` compares model, parameters, seeds, training budget, distribution, controls and sample size. It counts paired gains, losses and ties. The two-sided sign test assumes independent paired units and equiprobable directions under the null. Reusing the same questions across dtypes adds no independent training replicates. `paired_p_exact` preserves the exact fraction. `paired_p` is null on underflow. Both fields are null above 4,096 discordant pairs.

For multiple seeds or additional strata, supply `pairs` with `id`, `seed`, `stratum`, `baseline` and `promote` in observation order. The checker compares the two binary outcomes, tests seed coverage and pair uniqueness, and reconstructs counts. Conflicting tables are rejected. Multi-seed adjusted differences are withheld without a per-pair basis. A self-reported table cannot establish that the experiment ran.

Supply a directed acyclic `graph` and grouped counts in `cells`, or use `null` and an empty array. The checker tests for descendants, open confounding paths and overlap. It computes a standardized difference only if the proposed graph satisfies the [back-door criterion](https://bayes.cs.ucla.edu/R218-B.pdf#page=6) and both groups occur in each stratum. The graph, sampling assumptions and absence of additional confounding still need justification. An estimate of a total effect does not establish mediation.

In `result.json`, `competition` enumerates 127 nonempty combinations of gradient magnitude, effective learning rate, convergence, regularization, interference, compensation and variation or bias. The optional top-level `rule` defaults to `"any"`, where a single active path can transmit the effect. With `"all"`, every selected path must remain active. Check these assumptions separately. Presence across candidates, sufficiency, necessity and uniqueness are distinct questions within each specified family.

`witness` gives two fits to all observations with different predictions. `experiments` lists outstanding single-path controls on the promotion arm. `next` considers previously untested individual and combined blocks across treatment arms. It maximizes the number of candidate pairs separated and breaks ties by blocking fewer paths. It stays null when no pair can be distinguished. Rejecting the entire family calls for revisiting its assumptions.

For extra ideal blocking observations, append an `arm`, a `blocked` list of path names and a binary `observed` array to `interventions`. All candidates are checked again. Real interventions need independent evidence of selectivity. Hand-entered data remain unverified.

### Run a controlled training example

```sh
python loyatrace.py controls examples/controls.json
```

Recompute the training record using a separately retained digest. Standard Python checks the plan, repeated run, per-seed observations and seven predictions without retraining.

```sh
python loyatrace.py controls replay CONTROL_DIR --sha256 CONTROL_SHA256
```

The [experiment](../tools/controls.py) saves a plan before training a two-token classifier in double precision on CPU. Eleven training arms share initialization and data per seed. Four cross V scaling with gradient norm matching. One matches the relative update norm. Three additional pairs double the budget, apply weight decay to V, or freeze the readout. The baseline and scaled models are also tested with distractor contributions removed and on fresh held-out data.

Read `raw.json`, `repeat.json` and `comparisons` in `result.json`. Seven falsifiable predictions each have their own `claim-*.md`. The checker separates per-item correctness, counts and effects across seeds. Fresh data are compared by seed only. The experiment rebuilds and repeats in the same process and has no independent external receipt. Rejecting a particular prediction does not rule out the entire mechanism.

## Link a model, a run and a proof

Prepare [Demo](../README.en.md#quick-start) and Lean. Use a separate contract for this model.

```sh
python loyatrace.py prove Demo
python loyatrace.py model examples/model_demo.py --lock work/demo-contract.json
python loyatrace.py run --questions examples/joint-questions.json
python loyatrace.py model examples/model_demo.py --against work/demo-contract.json --sha256 DEMO_SHA256 --bridge RUN_DIR
python loyatrace.py review --from-run RUN_DIR --answers examples/joint-answers.json --model-report MODEL_DIR --model-sha256 REPORT_SHA256
```

Use the run folder from `run` and the report folder and `manifest.json` digest from `model`. Automatic linkage covers Demo's FP64 baseline and the three FP32 arms in the pretrained Llama example. It checks source, weights, input tensors, sample order, labels and individual outputs, then binds the run receipt and plan. The intervention implementation has no formal proof. On another machine add `--receipt-sha256 RECEIPT_SHA256`. Obtain both digests through trusted independent channels. Pass the same model evidence when reviewing an opinion. A hash alone cannot authenticate the author or runtime.

**Bind model properties to individual claims.** Find matrix names with `model inspect`. Pass the following array as a `--requires` file when locking the contract. Enter its contract digest in `model_contract_sha256` on both claims in `--questions`, with IDs `counts` and `masked`. Use just `--dtypes fp64` for Demo. Check the same contract with `--against`, `--bridge` and the joint review above. If only preregistered properties fail, the report identifies the affected claims. Changes, gaps and other numerical errors still block the overall comparison. Other claims still need independent review.

```json
[
  {"claim":"counts","site":"softmax","properties":["unit_sum","nonnegative"]},
  {"claim":"masked","site":"softmax","properties":["causal"]}
]
```

**Test freezing.** Copy [the Demo factory](../examples/model_demo.py) to `work/frozen_demo.py`. Insert `model.block.qkv.weight.requires_grad_(False)` before the return statement. Run `python loyatrace.py model work/frozen_demo.py --against work/demo-contract.json --sha256 DEMO_SHA256`. Look for `state.block.qkv.weight.role` in `changes` and for the linked claims in `affected`.

Under `runs/claims/`, `review` writes `claim-001.md` and matching JSON per claim and conjecture. Fourteen sections cover the question, statement, premises, model, proof, experiment, reproducibility, identification, alternatives, counterexamples, scope, open issues, next experiment and strongest supportable conclusion. For inference runs the search fits only per-item correctness in three arms, considering attention routing and downstream readout. It does not infer training mechanisms.

A preregistered claim can specify `inference` as `math`, `fact`, `association`, `causal`, `mechanism` or `conjecture` alongside the original evidence `kind`. Keywords in the quote and steps can add restrictions. They cannot fully interpret arbitrary prose. Current evidence cannot upgrade causal explanations, statistical inferences or conjectures to verified facts. Independent review of the original question and written argument is still required.

Exit `0` means the requested operation completed, including locking a contract or finishing `controls` with a falsified hypothesis. Exit `1` indicates conflict or failure, `2` invalid arguments and `4` pending review or unavailable verification. Existing counterexample commands retain exit `3`. Check the individual `citable` field before citing a claim.

```sh
python -m unittest discover -s tests -p test_v003.py -v
python -m unittest discover -s tests -p test_research.py -v
python -m unittest discover -s tests -p test_decoder_training.py -v
python loyatrace.py check --workers 3 --torchlean --experiment examples/llama.json
```

Prepare [pretrained weights](guide.en.md#try-a-pretrained-language-model) and dependencies before the full check. When both TorchLean and experiment checks are enabled, the suite runs `examples/check_spec.py` and saves `formulas.log`. Run the decoder and `controls` commands separately for the high-precision layer comparisons and training study. A passing software suite can coexist with out-of-tolerance model observations.
