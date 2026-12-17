# LoyaTrace

**v0.01 · In testing**　|　[简体中文](README.md) · English　|　[Quick start](#quick-start) · [Claim review guide](docs/claims.en.md)

LoyaTrace is a local command-line tool for checking mathematical proofs and reviewing machine learning experiments. Researchers can use it to check their own work or review a collaborator’s results.

Once a proposition is registered, its proof can be revised freely. LoyaTrace checks the proof with Lean 4 and flags any changes to the registered statement or its assumptions.

For PyTorch experiments run through LoyaTrace, the tool saves fingerprints of the model and input files, process logs and per-sample outputs. A reviewer can recompute accuracy from those outputs and compare it with the reported figure.

The two workflows are independent. If a finding relies on both a proof and an experiment, the review report links to the specific proof and run. Researchers still need to assess whether the formula captures the original question and whether the finding generalizes to other conditions.

The command-line messages and generated reports currently use Simplified Chinese. The examples below include the original filenames and status labels.

## Quick start

Run the commands from the repository root. You need Git, Python and Lean 4. A dedicated Python 3.10 environment is a good starting point. Use Lean **4.36.0**, as specified in [lean-toolchain](lean-toolchain). The basic proof example needs only the Python standard library and the libraries bundled with Lean. PyTorch and NumPy are optional for the math workflow.

```sh
git clone https://github.com/dingyadong/LoyaTrace.git
cd LoyaTrace
elan toolchain install leanprover/lean4:v4.36.0
lean --version
python -X utf8 init.py --demo
python -X utf8 verify.py check Demo
python -X utf8 verify.py status Demo
```

`elan` manages Lean toolchains. Skip the installation step if the pinned toolchain is already available. On Windows, run `$env:PYTHONUTF8 = "1"` in PowerShell first to enable UTF-8 for child processes as well.

Run `init.py --demo` once. It creates local registries, `studies/Demo/` and `work/demo/`, and refuses to overwrite existing demo directories. For an empty workspace, use `python init.py` and register your own study.

Open `runs/check/Demo/<run-id>/报告.md` in the directory printed by the command. Look for `通过` (passed) and one proposition, `∀ (n : Nat), n + (0 : Nat) = n`. Three files let you inspect the evidence.

- `check.log` records the compiler, commands and kernel output.
- `result.json` contains a machine-readable verdict, the goals, their statements and the axioms they use.
- `SHA256SUMS` lists fingerprints for the input snapshots and report files.

### Run and review a PyTorch experiment

The [example script](examples/claims_demo.py) runs an untrained model on two synthetic samples on CPU. The model gets both predictions right initially. After the script sets one attention head’s weight on a particular key to 80%, both predictions are wrong. The script checks two sample reports against the same run. One reports 2 correct predictions after the change. The other reports the observed count of 0.

<details>
<summary>Inspect the counts at four precisions and the review record</summary>

The prediction registered before the experiment was that the change would increase the number of correct predictions. Each cell shows the number correct out of the total sample count. The last column shows a control with the weight set to zero.

| Precision | Baseline | Target set to 80% | Target set to zero |
| --- | ---: | ---: | ---: |
| fp64 | 2 / 2 | 0 / 2 | 2 / 2 |
| fp32 | 2 / 2 | 0 / 2 | 2 / 2 |
| fp16 | 2 / 2 | 0 / 2 | 2 / 2 |
| bf16 | 2 / 2 | 0 / 2 | 2 / 2 |

The first sample has label 1. Its double-precision classification score changes from `+1.48518` to `−0.45379`, flipping the prediction. The checker records the discrepancy in the first report.

> fp64 promote.correct 报 2，复算 0，差 2，容差 0。

The reported count was 2, the recomputed count was 0, the difference was 2 and the tolerance was 0. The second report’s numbers match the records. Its wording still awaits independent review. These results apply only to this model and these two samples.

</details>

The example uses Python 3.10, PyTorch 2.9.1 and NumPy 2.2.6. If the dependencies are already available, go straight to the second command.

```sh
python -m pip install torch==2.9.1 numpy==2.2.6
python -X utf8 examples/claims_demo.py
```

The script prints the experiment directory and paths to two reports. The table lists the expected exit code for each report.

| Output | Claim checker exit code | Interpretation |
| --- | ---: | --- |
| `runs/examples/<run-id>/pending/报告.md` | 2 | Measurements match. Independent review is still pending. |
| `runs/examples/<run-id>/wrong/报告.md` | 1 | The reported fp64 count conflicts with the raw observations. |

To run just the probe and interventions, choose a layer, head, query and key. The indices are zero-based.

```sh
python -X utf8 pytorch_bridge/check.py --layer block --head 0 --query 0 --target 1 --required 0.8 --dtypes fp64 fp32 fp16 bf16
```

Replace `RUN_DIR` with the path printed after `本轮目录`. Keep the interpreter, source files, environment and input paths unchanged. The audit checks the archive and recomputes the metrics without running another model forward pass.

```sh
python -X utf8 pytorch_bridge/check.py --audit "RUN_DIR"
```

The arithmetic proof and the default PyTorch example are independent. The default experiment has an empty `bindings` object in [question.json](pytorch_bridge/question.json), so the report explicitly says it has no associated Lean proof. See the [claim review guide](docs/claims.en.md) to associate relevant theorems and criteria with a run in advance.

## Find a command by task

| Task | Entry point | Output |
| --- | --- | --- |
| Check a proof against its registered proposition | [verify.py](verify.py) and [Audit.lean](Audit.lean) | Rendered propositions, goal coverage, axiom dependencies and kernel logs |
| Check uniqueness in a finite candidate set | [table_model.py](table_model.py) | Consistent rows, unique answers, disagreements or counterexamples within the table |
| Review a model run | [pytorch_bridge/check.py](pytorch_bridge/check.py) | Plan, model and input fingerprints, per-sample observations, interventions and exit status |
| Compare the question and its formalization | [tools/review.py](tools/review.py) | A review packet with the question, quantifiers, assumptions, definitions and exact formulas |
| Review individual research claims | [tools/claims.py](tools/claims.py) | Sentence-level coverage, references, numerical differences, reviewer decisions and citation status |
| Run the full suite | [check_all.py](check_all.py) | A report covering registered studies, tests and optional PyTorch checks for that invocation |

## Check a mathematical argument

Write down the object of study, domain, quantifiers, assumptions and intended conclusion. Then create a study.

```sh
python -X utf8 verify.py new MyStudy
```

Edit the three files in `studies/MyStudy/`. The template deliberately leaves the proof unfinished with `done`. Expect a failed check until you supply the proof.

| File | What it contains |
| --- | --- |
| `study.json` | A title, scope and plain-language description for each goal ID |
| `Spec.lean` | An import of `Framework` and the precise proposition, such as `def Goal.main : Prop := …` |
| `Proof.lean` | An import of `Spec` and a proof declared as `theorem Answer.main : Goal.main := …` |

For example, to claim that every positive natural number is less than twice itself, [Under](Framework.lean) asks for a witness satisfying the assumptions and a proof for every admissible input. To disprove a universal claim, `Refute` asks for an object satisfying all the assumptions and violating the conclusion.

```sh
python -X utf8 verify.py draft MyStudy
python -X utf8 verify.py pin MyStudy
python -X utf8 verify.py check MyStudy
```

1. `draft` is for iteration. Ask a reviewer to compare the formula with the question. In particular, look for a universal quantifier replaced by an existential one, or an extra assumption that already implies the conclusion.
2. `pin` freezes the statement, scope, base definitions and relevant versions. The proof can still change. For a different research question, use a new study so the two versions can be compared. An in-place change requires `--replaces` and the previous fingerprint.
3. `check` compiles from source and replays local declarations through the Lean kernel in a separate process. Each `Answer.<id>` must have exactly the type `Goal.<id>`. Local axioms are rejected. The allowed axiom dependencies are `propext`, `Quot.sound` and `Classical.choice`.
4. `status` compares the most recent formal record with the current files. Rerun `check` after editing a proof.

For example, “All natural numbers are positive” is false at zero. The formula `∀ n : Nat, 0 < n → 0 < n` admits a correct proof because it adds a premise. Pinning detects subsequent changes. It cannot establish that the initial translation was faithful.

### Check a finite candidate table

```sh
python -X utf8 verify.py table examples/table.json
```

Both rows of the [example table](examples/table.json) satisfy the known condition. They disagree on column `乙` and both give 1 for column `丙`. The report separates ambiguity from uniqueness. If a proposed answer has a counterexample in the table, exit code 2 here means that the reason for rejection was verified. The claim checker assigns a different meaning to code 2.

## Connect your own PyTorch model

Start with [adapter.py](pytorch_bridge/adapter.py). The bundled adapter implements an untrained model and reads JSON inputs. To use a different architecture, adapt the model interface as well as the weight loader.

| Adapter function | Responsibility |
| --- | --- |
| `sources(plan)` | List checkpoint, data, model code, vocabulary and any files that affect preprocessing. |
| `configure(plan)` | Record model metadata, ordered sample IDs, labels, scoring rule, gain, head count and submodule names. |
| `prepared(plan, dtype)` | Return a model in `eval()` mode and batches of `(sample IDs, tuple of positional inputs, binary labels)`. |
| `measure` and `expected_tensors` | Capture the actual run with the probe. Rebuild the expected tensor fingerprints independently from the input files. |

The [probe](pytorch_bridge/probe.py) reads packed queries, keys and values, scores, attention weights, the residual input and the output projection. It checks that multiplying the weights by V reproduces the projection input. The default interface expects one binary classification score per sample, one call to the selected block and access to its scores and weights. Fused operators and other output formats may need additional work.

The [intervention](pytorch_bridge/intervene.py) replaces the weighted value for one query in one head immediately before the output projection. Other keys retain their relative proportions. The baseline must reproduce exactly after removing the probe and each set of interventions. A forced replacement can exceed the natural scoring limit. Its effect is specific to this network and intervention.

### Interpret the numerical bounds

Let $n$ count the other visible keys, and let $d$ be the target score minus the highest competing score. After factoring out the target’s exponential in Softmax, each competing term is at most $e^{-d}$. The target weight therefore satisfies

$$
w_{t} \ge \frac{1}{1+n e^{-d}}.
$$

For bias-free cosine scores with a positive gain $g$ and nonzero query and key vectors, every score lies in $[-g,g]$. The target can lead another key by at most $2g$, so

$$
w_{t} \le \frac{1}{1+n e^{-2g}}.
$$

In the demo, $n=2$ and $g=1$, giving a ceiling of approximately 0.786986. Forcing a weight of 0.8 lets us measure how the output changes. In bf16, the difference between that ceiling and 0.8 falls within the configured absolute tolerance of 0.035. The report flags this case as borderline. The [numerical tolerances](pytorch_bridge/diagnose.py) are experiment settings. They do not establish a floating-point error bound for the whole network.

## Optional dependencies and full checks

Only studies importing Mathlib or TorchLean need the extra dependencies. Keep the mathematics libraries at the revisions in [lake-manifest.json](lake-manifest.json). If you have already built those versions, set `RESEARCH_PACKAGES` to their `.lake/packages` directory. `RESEARCH_LEAN` can select the Lean executable.

```sh
lake exe cache get
python -X utf8 torchlean_deps.py
```

The [build script](torchlean_deps.py) fetches pinned versions of TorchLean and FloatLib from the [lock file](torchlean.lock.json) and records the build artifacts required for eight approved modules. These cover attention, sum reduction, Softmax, causal masking, LayerNorm, transformer blocks, nearest rounding and mixed-precision error analysis. Approval permits imports. Each proposition still needs its own proof.

```sh
python -X utf8 check_all.py --freeze
python -X utf8 check_all.py --freeze --pytorch python
```

Choose one command. The first runs registered studies, fingerprint checks and tests. The second adds a new PyTorch run and an audit of its archive. Replace the final `python` with the path to an interpreter containing PyTorch if necessary. `--freeze` makes new registrations wait. Editors can still modify files.

See `最新复核.md` and `runs/full/<run-id>/summary.md`. **`全套复核通过` means that the checks listed in that invocation passed.** Submit the exact wording you wish to cite to the [claim checker](tools/claims.py) separately.

## Limits and troubleshooting

| Symptom or goal | Next step |
| --- | --- |
| Missing compiler or wrong version | Check `lean --version`, `lean-toolchain` and `RESEARCH_LEAN`. |
| Pin mismatch or stale record | Identify the change by comparing the registered and current files. For a proof-only change, rerun `check`. |
| Archive audit failed | Preserve the original directory. Inspect `failure.json`, `model.exit.json`, `model.log` or `check.log` before starting a new run. |
| Only a summary or screenshot is available | Obtain the execution receipt and per-sample records. A summary alone cannot confirm successful execution. |
| Extending a result to new data, training or GPU execution | Register a new plan and test the wider scope. The included CPU run covers none of those extensions. |

- SHA-256 fingerprints detect differences from a known record. If one party can replace both files and fingerprints, the archive alone cannot authenticate the operator, the reviewer or the execution time.
- Compiling Lean files and loading model adapters can execute code. Isolate untrusted inputs. The tool supplies no operating-system sandbox.
- Git ignores `studies/`, `runs/`, `work/`, local registries, build directories and common checkpoint formats by default. Reports may contain local paths, samples and model details. Inspect every file you intend to share.

[Claim review guide](docs/claims.en.md) · [Tests](tests/) · [中文说明](README.md)
