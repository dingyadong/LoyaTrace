# LoyaTrace

**v0.02.2 · In testing**　|　[简体中文](README.md) · English　|　[Quick start](#quick-start) · [Claim review guide](docs/claims.en.md)

LoyaTrace is a local command-line tool for checking mathematical proofs and reviewing machine learning experiments. Researchers can use it to check their own work or review a collaborator’s results.

Once a proposition is registered, its proof can be revised freely. LoyaTrace checks the proof with Lean 4 and flags any changes to the registered statement or its assumptions.

For PyTorch experiments run through LoyaTrace, the tool saves fingerprints of the model and input files, process logs and per-sample outputs. A reviewer can recompute accuracy from those outputs and compare it with the reported figure.

The two workflows are independent. If a finding relies on both a proof and an experiment, the review report links to the specific proof and run. Researchers still need to assess whether the formula captures the original question and whether the finding generalizes to other conditions.

The command-line messages and generated reports currently use Simplified Chinese. The examples below include the original filenames and status labels.

## Quick start

From the repository root, use Python 3.10 or later. On Windows, `.\loyatrace.cmd` prefers `work/.venv` and otherwise uses the active Python. On Linux and macOS, use `sh loyatrace`. The `doctor` command lists available tools. Reading an archived experiment only requires the Python standard library.

```sh
python loyatrace.py --version
python loyatrace.py doctor
python loyatrace.py init --demo --config experiment.json
```

Run initialization once. It creates local registries, `studies/Demo/`, synthetic inputs in `work/demo/` and an editable config. It refuses to overwrite existing examples. Existing users can use [demo.json](examples/demo.json) directly. To start with an empty workspace, run `python loyatrace.py init`.

### Check a proof

Install the version in [lean-toolchain](lean-toolchain) using the Lean version manager `elan`.

```sh
elan toolchain install leanprover/lean4:v4.36.0
python loyatrace.py prove Demo
python loyatrace.py status Demo
```

Open `报告.md` in the directory printed by the command and check the formula `∀ (n : Nat), n + (0 : Nat) = n`. The same directory contains the compiler and kernel log in `check.log`, the verdict in `result.json` and file fingerprints in `SHA256SUMS`.

### Check a measurement

Use an environment with PyTorch and NumPy. Local tests used Python 3.10, PyTorch 2.9.1 and NumPy 2.2.6. The optional [YAML example](examples/demo.yaml) also needs PyYAML.

```sh
python loyatrace.py run examples/demo.json
python loyatrace.py audit "RUN_DIR"
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0
```

Replace `RUN_DIR` with the experiment directory printed by the first command. The example registers a predicted drop in the number of correct answers before measuring the baseline, the assigned weight and the zero weight. The untrained model gets 2, 0 and 2 of the two examples right. The review command fills in the evidence references, counts and draft sentence. Omit both numbers for an observed summary. Try `--after 2` to see an incorrect count rejected.

Matching counts give **exit code 4, independent review pending**. You can use the measurement report immediately. To approve specific wording for citation, an independent reviewer must still check the question, quantifiers, reasoning and scope. The reviewer saves a separate copy of `blank.json`, provides reasons and communicates its digest independently.

Use `--quote` on its own or together with `--before` and `--after`. Here the submitted counts are correct, but the sentence reports 2 correct answers after intervention. The check rejects that sentence with exit code 1.

```sh
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0 --quote "Correct answers changed from 2 to 2."
```

The report lists the sentence, submitted numbers and recomputed measurements separately. In “After intervention, 0 of 2 questions were correct”, it checks both the sample size and the number correct. “GPU was not tested” applies to this run alone. A contradiction returns 1. If the checker cannot connect a number to a measurement, it highlights that passage and returns 4. Even a favorable review cannot clear that gap.

See [how to check an experimental statement](docs/claims.en.md#how-to-check-an-experimental-statement) or [the joint example](docs/claims.en.md#review-several-claims-together) for claims that also cite Lean.

```sh
python loyatrace.py hash "opinion.json"
python loyatrace.py review --packet "REVIEW_DIR" --opinion "opinion.json" --trusted-sha256 "SHA256"
```

Use the relevant directory under `runs/claims/` for `REVIEW_DIR`. Obtain `SHA256` through a trusted independent channel. See the [claim review guide](docs/claims.en.md) for multi-claim reviews.

### Try a pretrained language model

The [sample config](examples/llama.json) selects SmolLM2-135M. The download script fetches a pinned configuration, tokenizer and single weight file, verifying all three SHA256 values. Existing files are verified in place. Inference uses only local files under `work/SmolLM2-135M/`.

Use a dedicated Python environment with PyTorch already installed for the device. `deps` checks the [tested Llama dependencies](requirements-llama.txt). Only run `deps --install` if needed. It may change package versions in that interpreter. The probe depends on internal interfaces in `transformers==4.57.3`. Other versions need numerical validation. Historical review needs none of these packages.

```sh
python loyatrace.py deps
python loyatrace.py deps --install
python examples/fetch_model.py
python loyatrace.py run examples/llama.json
python loyatrace.py reproduce "RUN_DIR" examples/llama.json --device cpu
```

The last token of each of the [six texts](examples/next_token.json) is held out as the label. The report compares vocabulary scores, first choices and correct counts for three conditions. The zero-based layer is `model.layers.15`, the head is 5 and `query=-1` selects the last input token. The interventions assign key 1 a share of 0.8 or 0. The default precision is fp32. Both model examples are standalone experiments with no Lean theorem attached.

To compare counts, add `--predict same`, `--predict increase` or `--predict decrease` before running the experiment. Use `review --from-run "RUN_DIR"` on that new run. The review checks the predicted direction and reported counts separately. Predictions cannot be added retroactively.

## Moving and reproducing runs

Share the complete `RUN_DIR` and send the 64-character digest saved at execution in `runs/receipts/<id>.sha256` through a separate trusted channel. It identifies the exact bytes of the experiment’s `SHA256SUMS` file. Check for private inputs, code and local paths before sharing. On the receiving machine, replace `RECEIPT` with that digest and use a trusted copy of LoyaTrace.

```sh
python loyatrace.py audit "RUN_DIR" --trusted-sha256 "RECEIPT"
python loyatrace.py review --from-run "RUN_DIR" --receipt-sha256 "RECEIPT"
```

`audit` reads the record in place. `review` checks external records before copying them into `runs/bridge/` and rejects a conflicting run ID. New preregistered runs carry the question and, for joint claims, the proof records used in that run. The recipient only needs the Python standard library. Review requires no GPU, weights, local registry or Lean. It checks archived evidence without executing snapshots, rechecking proofs in Lean or running inference. Older records need preregistered criteria for this workflow and may require the original matching proof records.

You can recompute counts with just the directory. A missing local execution receipt and missing independent digest block citation. A mismatch fails review. The opinion file, ZIP and experiment have separate digests. Supply `--receipt-sha256 "RECEIPT"` again when using `review --packet` with an opinion on an imported run.

| Goal | Append to `python loyatrace.py` | Evidence |
| --- | --- | --- |
| Read an archive | `audit RUN_DIR` or `report RUN_DIR` | Check inventory, plan, process receipts, rows and recomputed results without the original device. Optionally supply an independent digest of `SHA256SUMS` with `--trusted-sha256`. |
| Check current inputs | `audit RUN_DIR --current` | Additionally check the current code, model, data and environment. Rebuild tensor fingerprints without running inference. Use `--checkpoint PATH --data PATH` to relocate inputs. |
| Run again | `reproduce RUN_DIR CONFIG --device cuda` | Run a trusted local config and compare every sample. Archived programs are never executed by this command. |
| Compare two runs | `compare FIRST SECOND` | Require matching model, data, tensor fingerprints, conditions, seed, source and precision groups. Report environment changes. Reusing a run is rejected. |
| Export one run | `archive RUN_DIR --level light` | Export only that run. The `full` option adds the checked model and data. Check your sharing rights first. |
| Inspect a package | `inspect PACKAGE.zip --trusted-sha256 SHA256` | Verify the package and its members without extracting or executing any files. |

`auto` selects CUDA when available and otherwise CPU. You can require `--device cpu` or `--device cuda`, and set `--threads 4 --seed 0 --dtypes fp32 fp16 bf16 fp64`. Failure to satisfy an explicit device, precision, driver metadata or determinism requirement stops the run. CUDA uses the current default visible device, records the GPU, capability, driver, CUDA, cuDNN and PyTorch versions, and disables TF32. Each new device needs testing.

The predeclared absolute comparison thresholds are `1e-12` for fp64, `2e-5` for fp32, `0.004` for fp16 and `0.035` for bf16. A changed prediction, correctness flag or key decision on any sample, or a numerical discrepancy exceeding its limit, fails comparison. Matching total counts alone are insufficient. The Llama example uses fp32 Softmax, which affects the within-run probability check. Paired interventions still require exact baseline equality.

Complete v0.01 experiment directories can be audited historically. They lack the source snapshots and comparison criteria of v0.02, so strict comparison needs new runs. Paths within the project are relative. Original locations are retained as provenance. Historical audits do not visit those paths.

## Managing Lean versions

Pinning creates `studies/NAME/environment.lock.json` with the Lean toolchain and dependency locks. For a legacy study, run `lock` **before changing global defaults**. Only an environment matching the original registration can be locked. If necessary, recover the original files from a trusted archive first.

```sh
python loyatrace.py lock Demo
python loyatrace.py prove Demo --original-env
elan toolchain install leanprover/lean4:v4.37.0
python loyatrace.py prove Demo --lean 4.37.0
python loyatrace.py migrate Demo --lean 4.37.0
python loyatrace.py archive Demo --level offline
```

`prove Demo` uses the pinned version by default. `--lean` checks both versions in isolated directories. See `runs/migration/` for each log, goal and axiom list. `migrate` requires both checks to pass and displayed goals and axioms to match. It registers and checks a new copy, `Demo_v4_37_0`, preserving the original. Definition semantics still require review. A pinned compiler may stop working on future operating systems.

For a new version with external dependencies, prepare `environments/X.Y.Z/lake-manifest.json`, the matching `.lake/packages/` and, if needed, `torchlean.lock.json`. Then run `python torchlean_deps.py --lean X.Y.Z`. Version 4.36.0 uses the original cache at the project root. Missing versions, wrong commits, modified source or a mismatch in the TorchLean artifact inventory block verification.

A `light` study archive contains the formal run, sources and locks. `full` adds tracked dependency sources. `offline` includes built libraries and the platform-specific Lean toolchain and can occupy several GB. It excludes the operating system, Python environment and full Git history. External dependencies still need revision checks after restoration. Restore executables only from trusted sources.

For a **trusted archive from the same platform with no external Lean libraries**, you can recompile without installing the original Lean version. Obtain the ZIP digest independently. This command runs the archived compiler and Lean code.

```sh
python loyatrace.py recheck-offline PACKAGE.zip --trusted-sha256 SHA256
```

It verifies the original statement, compiler digest and complete kernel result in a temporary directory. Reports go to `runs/offline/` without changing the registry. For Mathlib and TorchLean, restore the pinned Git dependencies and use `prove NAME --original-env`.

## Find a command by task

Use `python loyatrace.py --help`. Exit codes are `0` for the requested operation completed, `1` for failure or rejection, `2` for command-line usage errors, `3` for a verified finite-table counterexample and `4` for pending review. Older scripts retain their own codes. The table links to the implementations.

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
python loyatrace.py new MyStudy
```

Edit the three files in `studies/MyStudy/`. The template deliberately leaves the proof unfinished with `done`. Expect a failed check until you supply the proof.

| File | What it contains |
| --- | --- |
| `study.json` | A title, scope and plain-language description for each goal ID |
| `Spec.lean` | An import of `Framework` and the precise proposition, such as `def Goal.main : Prop := …` |
| `Proof.lean` | An import of `Spec` and a proof declared as `theorem Answer.main : Goal.main := …` |

For example, to claim that every positive natural number is less than twice itself, [Under](Framework.lean) asks for a witness satisfying the assumptions and a proof for every admissible input. To disprove a universal claim, `Refute` asks for an object satisfying all the assumptions and violating the conclusion.

```sh
python loyatrace.py draft MyStudy
python loyatrace.py pin MyStudy
python loyatrace.py prove MyStudy
```

1. `draft` is for iteration. Ask a reviewer to compare the formula with the question. In particular, look for a universal quantifier replaced by an existential one, or an extra assumption that already implies the conclusion.
2. `pin` freezes the statement, scope, base definitions and relevant versions. The proof can still change. For a different research question, use a new study so the two versions can be compared. An in-place change requires `--replaces` and the previous fingerprint.
3. `prove` compiles from source and replays local declarations through the Lean kernel in a separate process. Each `Answer.<id>` must have exactly the type `Goal.<id>`. Local axioms are rejected. The allowed axiom dependencies are `propext`, `Quot.sound` and `Classical.choice`.
4. `status` compares the most recent formal record with the current files. Rerun `prove` after editing a proof.

For example, “All natural numbers are positive” is false at zero. The formula `∀ n : Nat, 0 < n → 0 < n` admits a correct proof because it adds a premise. Pinning detects subsequent changes. It cannot establish that the initial translation was faithful.

### Check a finite candidate table

```sh
python loyatrace.py table examples/table.json
```

Both rows of the [example table](examples/table.json) satisfy the known condition. They disagree on column `乙` and both give 1 for column `丙`. The report separates ambiguity from uniqueness. If a proposed answer has a counterexample in the table, the unified CLI returns 3. The legacy `verify.py table` command returns 2 for the same case.

## Connect your own PyTorch model

Use a configuration file to switch compatible weights. For other architectures, add a separate `pytorch_bridge/adapters/NAME.py` and select `--adapter NAME`. Keep existing adapters intact. See [demo](pytorch_bridge/adapter.py) and [llama](pytorch_bridge/adapters/llama.py). Each run fingerprints the chosen adapter, shared probe, inputs and question. Modifying an unrelated adapter leaves the run valid.

| Adapter function | Responsibility |
| --- | --- |
| `sources(plan)` | List the checkpoint and data first, then vocabulary or other external assets. Adapter source is recorded automatically. |
| `configure(plan)` | Record model metadata, ordered sample IDs, labels, scoring rule, gain, head count and submodule names. |
| `prepared(plan, dtype)` | Return a model in `eval()` mode and batches of `(sample IDs, tuple of positional inputs, integer class labels)`. |
| `measure` and `expected_tensors` | Capture the actual run with the probe. Rebuild the expected tensor fingerprints independently from the input files. |

The [probe](pytorch_bridge/probe.py) supports the packed binary example and Llama with separate Q/K/V projections, grouped-query attention, rotary position embeddings and a causal mask. The `extract` hook reconstructs scores from observed tensors. `logits` selects classification or next-token scores. The probe compares weights times V with the actual projection input using predeclared limits. The Llama adapter supports one device, one weight file, individual texts and eager attention with visible weights. Sharding, quantization, fused operators and other architectures require dedicated support and tests.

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

Keep the `.ir.sig` files when moving Lean dependencies. Missing files can trigger an `unknown declaration` error in the interpreter. Restore the complete math library cache from a trusted, pinned version. When upgrading from v0.01, rerun the build command above to include these files in the TorchLean inventory.

The [build script](torchlean_deps.py) fetches pinned versions of TorchLean and FloatLib from the [lock file](torchlean.lock.json) and records the build artifacts required for eight approved modules. These cover attention, sum reduction, Softmax, causal masking, LayerNorm, transformer blocks, nearest rounding and mixed-precision error analysis. Approval permits imports. Each proposition still needs its own proof.

```sh
python loyatrace.py check
python loyatrace.py check --pytorch
python loyatrace.py check --workers 2 --torchlean --experiment examples/llama.json
```

The first checks registered studies and runs tests. When PyTorch and NumPy are installed, tests include synthetic model runs in isolated projects. The second also archives and strictly checks a new demo experiment. The third adds positive and negative TorchLean causal mask tests and the pretrained experiment. Prepare those dependencies and weights first. Registration waits during a full run and input fingerprints are compared before and after. Set `--workers` on `check` or `check_all.py` to limit concurrency (default 4, minimum 1). Standard output and diagnostics go to separate `.log` and `.stderr` files.

See `最新复核.md` and `runs/full/<run-id>/summary.md`. **`全套复核通过` means that the checks listed in that invocation passed.** Submit the exact wording you wish to cite to the [claim checker](tools/claims.py) separately.

## Limits and troubleshooting

| Symptom or goal | Next step |
| --- | --- |
| Missing compiler or wrong version | Check `lean --version`, `lean-toolchain` and `RESEARCH_LEAN`. |
| Pin mismatch or stale record | Identify the change by comparing the registered and current files. For a proof-only change, rerun `prove`. |
| Archive audit failed | Preserve the original directory. Inspect `failure.json`, `model.exit.json`, `model.log` or `check.log` before starting a new run. |
| Only a summary or screenshot is available | Obtain the execution receipt and per-sample records. A summary alone cannot confirm successful execution. |
| Extending a result to new data, training or GPU execution | Register a new plan and test the wider scope. A run only covers its observed inputs, devices and conditions. |

- SHA-256 fingerprints detect differences from a known record. If one party can replace both files and fingerprints, the archive alone cannot authenticate the operator, the reviewer or the execution time.
- Compiling Lean files and loading model adapters can execute code. Isolate untrusted inputs. The tool supplies no operating-system sandbox.
- Git ignores `studies/`, `runs/`, `work/`, local registries, build directories and common checkpoint formats by default. Reports may contain local paths, samples and model details. Inspect every file you intend to share.

[Claim review guide](docs/claims.en.md) · [Tests](tests/) · [中文说明](README.md)
