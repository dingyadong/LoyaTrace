# LoyaTrace user guide

**v0.05 · In testing**　·　[Back to overview](../README.en.md) · [简体中文](guide.zh-CN.md) · [Claim review guide](claims.en.md) · [Commands and exit codes](#find-a-command-by-task)

| Task | Start here |
| --- | --- |
| Check a proof | [Write a complete proof](#check-a-mathematical-argument) · [Check a candidate table](#check-a-finite-candidate-table) · [Manage Lean versions](#managing-lean-versions) |
| Check a result | [Check a sentence](#check-a-measurement) · [Try a pretrained model](#try-a-pretrained-language-model) · [Connect your model](#connect-your-own-pytorch-model) |
| Check a modified network | [Custom attention](research.en.md#custom-attention) · [Gradients and updates](research.en.md#check-multiple-training-steps) · [Causal explanations](research.en.md#test-a-causal-explanation) |
| Work with a colleague | [Move or reproduce a run](#moving-and-reproducing-runs) · [Review several claims](claims.en.md#review-several-claims-together) · [Get an independent review](claims.en.md#independent-review-and-citation-decisions) |
| Maintain the project | [Optional dependencies and full checks](#optional-dependencies-and-full-checks) · [Troubleshooting](#limits-and-troubleshooting) |

Run these commands from the repository root. See the [quick start](../README.en.md#quick-start) for setup. Use `python loyatrace.py init` for an empty workspace or `python loyatrace.py init --demo` to include the `Demo` study and synthetic inputs. Add `--config experiment.json` if you want an editable copy of the experiment settings. Initialization refuses to overwrite existing examples or configurations.

## Check a mathematical argument

The claim “every natural number is smaller than twice itself” fails at `n = 0`. We'll study **positive natural numbers** separately and call the new study `Double` so that the added assumption is explicit. Install [Lean 4.36.0](../README.en.md#check-a-proof) first.

```sh
python loyatrace.py new Double
```

### 1. State the question

Replace the contents of `studies/Double/study.json` with the following. The goal ID is `main`.

```json
{
  "title": "A positive natural number and its double",
  "scope": "Positive natural numbers",
  "goals": {"main": "For every positive natural number n, n < n + n"}
}
```

Open `Spec.lean` in the same directory. The generated template already contains the formula for this example.

```lean
import Framework

def Goal.main : Prop := Under (fun n : Nat => 0 < n) (fun n => n < n + n)
```

[`Under`](../Framework.lean) asks for one object that satisfies the assumptions and a proof for all qualifying objects. The first part rules out impossible assumptions. To disprove a universal claim, use `Refute` from the same file to supply an object satisfying every assumption and violating the conclusion.

### 2. Pin the statement and supply a proof

Compare the written question and the formula. In this case `0 < n` corresponds to the word *positive*. Once you've checked that, register the statement.

```sh
python loyatrace.py pin Double
```

`pin` records the question, scope, formula, base definitions and versions. The proof can still be incomplete. Checking the template with `done` in it will produce `unsolved goals`.

Only `studies/Double/Proof.lean` needs to change. If you're asking an AI assistant to help, you could give it this instruction.

> Keep the definitions in `Spec.lean` unchanged. Complete `Answer.main` in `Proof.lean`. Show one example satisfying the assumption and prove the general case.

Here is a complete `Proof.lean`. The first part uses `1` as the example. The second uses `n > 0` to show that adding `n` to itself increases it.

```lean
import Spec

theorem Answer.main : Goal.main := by
  constructor
  · exact ⟨1, by decide⟩
  · intro n hn
    exact Nat.lt_add_of_pos_right hn
```

### 3. Read the result

```sh
python loyatrace.py prove Double
python loyatrace.py status Double
```

- `prove` recompiles the source and uses the Lean kernel to replay the proof. Check the actual proposition under `实际证明的命题` in `runs/check/Double/…/报告.md`. The same directory contains the raw log in `check.log`, the verdict in `result.json` and file fingerprints in `SHA256SUMS`.
- `status` compares the current files with the last formal check. Rerun `prove` after changing the proof. Replacing `0 < n` with `1 < n` excludes `n = 1` and produces `命题指纹不符` (statement fingerprint mismatch). A separate study makes it easier to compare different assumptions. An in-place change requires `--replaces` and the previous fingerprint.
- `draft Double` lets you try a proof before or after registration. It only records a draft result. Formal checks also compare the registered version. Each `Answer.<id>` must have exactly the type `Goal.<id>`. Local axioms are rejected. The allowed axiom dependencies are `propext`, `Quot.sound` and `Classical.choice`.

To review the steps of an argument and its wording, see [how to prepare a Lean result for review](claims.en.md#example-1-prepare-a-lean-result-for-review).

### Check a finite candidate table

```sh
python loyatrace.py table examples/table.json
```

Both rows of the [example table](../examples/table.json) satisfy the known condition. They disagree on column `乙` and both give 1 for column `丙`. The report separates ambiguity from uniqueness. If a proposed answer has a counterexample in the table, the unified CLI returns 3. The legacy `verify.py table` command returns 2 for the same case.

## Check a measurement

**Skip the next command if you ran the demo script in the quick start.** To start a new run, [initialize the examples](../README.en.md#quick-start) and use a Python environment with PyTorch and NumPy. Local tests used Python 3.10, PyTorch 2.9.1 and NumPy 2.2.6. The optional [YAML example](../examples/demo.yaml) also needs PyYAML.

```sh
python loyatrace.py run examples/demo.json
```

Copy the path after `本轮目录` in the output and replace both occurrences of `RUN_DIR` below. Keep the quotes. `audit` recomputes the counts. `review` checks the counts you supply. Here `--before 2` refers to the baseline and `--after 0` to the assigned attention weight.

```sh
python loyatrace.py audit "RUN_DIR"
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0
```

The example registers a predicted drop in the number of correct answers before measuring the baseline, the assigned weight and the zero weight. The untrained model gets 2, 0 and 2 of the two examples right. The review command fills in the evidence references, counts and draft sentence. Omit both numbers for an observed summary. Try `--after 2` to see an incorrect count rejected.

In this example, the counts match and `review` returns **exit code 4, independent review pending**. Open `报告.md` to see what still needs attention.

Use `--quote` on its own or together with `--before` and `--after`. Here the submitted counts are correct, but the sentence reports 2 correct answers after intervention. The check rejects that sentence with exit code 1.

```sh
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0 --quote "Correct answers changed from 2 to 2."
```

The report lists the sentence, submitted numbers and recomputed measurements separately. In “After intervention, 0 of 2 questions were correct”, it checks both the sample size and the number correct. “GPU was not tested” applies to this run alone. A contradiction returns 1. If the checker cannot connect a number to a measurement, it highlights that passage and returns 4. Even a favorable review cannot clear that gap.

See [how to check an experimental statement](claims.en.md#how-to-check-an-experimental-statement) or [the joint example](claims.en.md#review-several-claims-together) for claims that also cite Lean.

### Submit an independent review

Before citing the sentence, ask a reviewer to check the question, quantifiers, reasoning and scope. The reviewer fills out a copy of `blank.json` with reasons for each decision, saves it as `opinion.json` and runs the first command to compute its digest. Run the second command after receiving the file and obtaining its digest separately.

```sh
python loyatrace.py hash "opinion.json"
python loyatrace.py review --packet "REVIEW_DIR" --opinion "opinion.json" --trusted-sha256 "SHA256"
```

Use the relevant directory under `runs/claims/` for `REVIEW_DIR`. Obtain `SHA256` through a trusted independent channel. See the [claim review guide](claims.en.md) for multi-claim reviews.

## Try a pretrained language model

The [sample config](../examples/llama.json) selects SmolLM2-135M. The download script fetches a pinned configuration, tokenizer and single weight file, verifying all three SHA256 values. Existing files are verified in place. Inference uses only local files under `work/SmolLM2-135M/`.

Use a dedicated Python environment with PyTorch already installed for the device. `deps` checks the [tested Llama dependencies](../requirements-llama.txt). Only run `deps --install` if needed. It may change package versions in that interpreter. The probe accepts `transformers` 4.57.1 and 4.57.3. The installer pins 4.57.3. Other versions need numerical validation. Historical review needs none of these packages.

```sh
python loyatrace.py deps
python loyatrace.py deps --install
python examples/fetch_model.py
python loyatrace.py run examples/llama.json
python loyatrace.py reproduce "RUN_DIR" examples/llama.json --device cpu
```

The last token of each of the [six texts](../examples/next_token.json) is held out as the label. The report compares vocabulary scores, first choices and correct counts for three conditions. The zero-based layer is `model.layers.15`, the head is 5 and `query=-1` selects the last input token. The interventions assign key 1 a share of 0.8 or 0. The default precision is fp32. Both model examples are standalone experiments with no Lean theorem attached.

To compare counts, add `--predict same`, `--predict increase` or `--predict decrease` before running the experiment. Use `review --from-run "RUN_DIR"` on that new run. The review checks the predicted direction and reported counts separately. Predictions cannot be added retroactively.

## Connect your own PyTorch model

Runs track project Python files imported statically by the adapter and check local modules loaded at runtime. Use normal imports and declare other assets in `sources`. Custom loaders, third-party packages and hostile code with the same user privileges need separate review. Schema 3 checks the actual projection inputs and archives visible V vectors and weights per arm for offline recomputation. Schema 2 supports historical reads. Rerun to supply the missing evidence for new claims.

Use a configuration file to switch compatible weights. For other architectures, add a separate `pytorch_bridge/adapters/NAME.py` and select `--adapter NAME`. Keep existing adapters intact. See [demo](../pytorch_bridge/adapter.py) and [llama](../pytorch_bridge/adapters/llama.py). Each run fingerprints the chosen adapter, shared probe, inputs and question. Modifying an unrelated adapter leaves the run valid.

| Adapter function | Responsibility |
| --- | --- |
| `sources(plan)` | List the checkpoint and data first, then vocabulary or other external assets. Adapter source is recorded automatically. |
| `configure(plan)` | Record model metadata, ordered sample IDs, labels, scoring rule, gain, head count and submodule names. |
| `prepared(plan, dtype)` | Return a model in `eval()` mode and batches of `(sample IDs, tuple of positional inputs, integer class labels)`. |
| `measure` and `expected_tensors` | Capture the actual run with the probe. Rebuild the expected tensor fingerprints independently from the input files. |

The [probe](../pytorch_bridge/probe.py) supports the packed binary example and Llama with separate Q/K/V projections, grouped-query attention, rotary position embeddings and a causal mask. The `extract` hook reconstructs scores from observed tensors. `logits` selects classification or next-token scores. The probe compares weights times V with the actual projection input using predeclared limits. The Llama adapter supports one device, one weight file, individual texts and eager attention with visible weights. Sharding, quantization, fused operators and other architectures require dedicated support and tests.

The [intervention](../pytorch_bridge/intervene.py) replaces the weighted value for one query in one head immediately before the output projection. Other keys retain their relative proportions. The baseline must reproduce exactly after removing the probe and each set of interventions. A forced replacement can exceed the natural scoring limit. Its effect is specific to this network and intervention.

### Interpret the numerical bounds

Let $n$ count the other visible keys, and let $d$ be the target score minus the highest competing score. After factoring out the target’s exponential in Softmax, each competing term is at most $e^{-d}$. The target weight therefore satisfies

$$
w_{t} \ge \frac{1}{1+n e^{-d}}.
$$

For bias-free cosine scores with a positive gain $g$ and nonzero query and key vectors, every score lies in $[-g,g]$. The target can lead another key by at most $2g$, so

$$
w_{t} \le \frac{1}{1+n e^{-2g}}.
$$

In the demo, $n=2$ and $g=1$, giving a ceiling of approximately 0.786986. Forcing a weight of 0.8 lets us measure how the output changes. In bf16, the difference between that ceiling and 0.8 falls within the configured absolute tolerance of 0.035. The report flags this case as borderline. The [numerical tolerances](../pytorch_bridge/diagnose.py) are experiment settings. They do not establish a floating-point error bound for the whole network.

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

Use byte-identical weights and data on both machines. Generated JSON now uses LF on both platforms. Existing files stay unchanged. Even a line ending change in an older demo input affects its hash. Use `--checkpoint` and `--data` to point to copies of the same files. Windows records the process-visible OS and kernel library versions separately. Schema 3 also compares V, intervention distributions and projection inputs per sample.

The predeclared absolute comparison thresholds are `1e-12` for fp64, `2e-5` for fp32, `0.004` for fp16 and `0.035` for bf16. A changed prediction, correctness flag or key decision on any sample, or a numerical discrepancy exceeding its limit, fails comparison. Matching total counts alone are insufficient. The Llama example uses fp32 Softmax, which affects the within-run probability check. Paired interventions still require exact baseline equality.

Complete v0.01 experiment directories can be audited historically. They lack the source snapshots and comparison criteria of v0.02, so strict comparison needs new runs. Paths within the project are relative. Original locations are retained as provenance. Historical audits do not visit those paths.

**Upgrading to v0.05**　Keep the original run directory and the receipt digest you stored separately. Use `audit` to check the saved measurements and `reproduce` to collect a fresh run. The tool version is part of the environment check, so `audit --current` may flag an upgrade. Intervention measurements missing from an older archive require a new run.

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

## Optional dependencies and full checks

Only studies importing Mathlib or TorchLean need the extra dependencies. Keep the mathematics libraries at the revisions in [lake-manifest.json](../lake-manifest.json). If you have already built those versions, set `RESEARCH_PACKAGES` to their `.lake/packages` directory. `RESEARCH_LEAN` can select the Lean executable.

```sh
lake exe cache get
python -X utf8 torchlean_deps.py
```

Keep the `.ir.sig` files when moving Lean dependencies. Missing files can trigger an `unknown declaration` error in the interpreter. Restore the complete math library cache from a trusted, pinned version. When upgrading from v0.01, rerun the build command above to include these files in the TorchLean inventory.

The [build script](../torchlean_deps.py) fetches pinned versions of TorchLean and FloatLib from the [lock file](../torchlean.lock.json) and records the build artifacts required for eight approved modules. These cover attention, sum reduction, Softmax, causal masking, LayerNorm, transformer blocks, nearest rounding and mixed-precision error analysis. Approval permits imports. Each proposition still needs its own proof.

```sh
python loyatrace.py check
python loyatrace.py check --pytorch
python loyatrace.py check --workers 2 --torchlean --experiment examples/llama.json
```

The first checks registered studies and runs tests. When PyTorch and NumPy are installed, tests include synthetic model runs in isolated projects. The second also archives and strictly checks a new demo experiment. The third adds positive and negative TorchLean causal mask tests and the pretrained experiment. Prepare those dependencies and weights first. Registration waits during a full run and input fingerprints are compared before and after. Set `--workers` on `check` or `check_all.py` to limit concurrency (default 4, minimum 1). Standard output and diagnostics go to separate `.log` and `.stderr` files.

See `最新复核.md` and `runs/full/<run-id>/summary.md`. **`全套复核通过` means that the checks listed in that invocation passed.** Submit the exact wording you wish to cite to the [claim checker](../tools/claims.py) separately.

## Find a command by task

Use `python loyatrace.py --help`. Exit codes are `0` for the requested operation completed, `1` for failure or rejection, `2` for command-line usage errors, `3` for a verified finite-table counterexample and `4` for pending review. Older scripts retain their own codes. Append the commands below to `python loyatrace.py`.

| Task | Command or script | Output |
| --- | --- | --- |
| Check a proof against its registered proposition | [`prove Demo`](../verify.py) · [Kernel check](../Audit.lean) | Rendered propositions, goal coverage, axiom dependencies and kernel logs |
| Check uniqueness in a finite candidate set | [`table examples/table.json`](../table_model.py) | Consistent rows, unique answers, disagreements or counterexamples within the table |
| Run an experiment | [`run examples/demo.json`](../pytorch_bridge/check.py) | Plan, model and input fingerprints, per-sample observations, interventions and exit status |
| Compare the question and its formalization | [Separate review script](claims.en.md) | A review packet with the question, quantifiers, assumptions, definitions and exact formulas |
| Review individual research claims | [`review --from-run "RUN_DIR"`](../tools/quick_review.py) | Sentence-level coverage, references, numerical differences, reviewer decisions and citation status |
| Run the full suite | [`check`](../check_all.py) | A report covering registered studies, tests and optional PyTorch checks for that invocation |

## Limits and troubleshooting

| Symptom or goal | Next step |
| --- | --- |
| Missing compiler or wrong version | Check `lean --version`, `lean-toolchain` and `RESEARCH_LEAN`. |
| Pin mismatch or stale record | Identify the change by comparing the registered and current files. For a proof-only change, rerun `prove`. |
| Archive audit failed | Preserve the original directory. Inspect `failure.json`, `model.exit.json`, `model.log` or `check.log` before starting a new run. |
| Only a summary or screenshot is available | Obtain the execution receipt and per-sample records. A summary alone cannot confirm successful execution. |
| Extending a result to new data, training or GPU execution | Register a new plan and test the wider scope. A run only covers its observed inputs, devices and conditions. |

- SHA-256 fingerprints detect differences from a known record. If one party can replace both files and fingerprints, the archive alone cannot authenticate the operator, the reviewer or the execution time.
- Check both the readable goal and its explicit operators, types and instances against the source definitions. Ordinary warnings stay in the log. Proof placeholders are rejected. Compilation restricts child processes via Windows Job Objects or Linux `libseccomp.so.2`. Other platforms lack this restriction. Kernel replay runs in a separate directory using the saved auditor source.
- Compiling Lean files and loading model adapters can execute code. Isolate untrusted inputs. The tool supplies no operating-system sandbox.
- Git ignores `studies/`, `runs/`, `work/`, local registries, build directories and common checkpoint formats by default. Reports may contain local paths, samples and model details. Inspect every file you intend to share.

[Back to overview](../README.en.md) · [Claim review guide](claims.en.md) · [Tests](../tests/) · [简体中文](guide.zh-CN.md)
