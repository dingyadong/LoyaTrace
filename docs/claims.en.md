# Trace a sentence back to its evidence

**LoyaTrace v0.05 · In testing**　|　[Back to overview](../README.en.md) · [简体中文](claims.zh-CN.md)

Use the [unified CLI](guide.en.md#check-a-measurement) for automatic preparation of counts, evidence and joint claims. The guide also shows how to use the underlying scripts. Pending review returns 4 through the CLI and 2 in `tools/claims.py`.

This guide follows two sentences. The first cites a Lean check of an identity on natural numbers. The second reports the number of correct predictions after a PyTorch intervention. A joint claim needs a reason to connect the particular theorem to the particular measurement.

## Choose the evidence your claim needs

| `kind` | Question | Minimum evidence |
| --- | --- | --- |
| `math` | Does this proposition hold? | A registered `Goal`, a particular formal check, premises and reasoning steps |
| `experiment` | What happened on these inputs with this model? | An experiment plan, an execution receipt, raw observations, metrics and tolerances |
| `joint` | Does this measurement agree with a theoretical prediction? | Both kinds of evidence, a criterion fixed before the experiment and the same proof run referenced by the experiment and the review |

**List the parts of the question first.** Give each part a unique `id`. Once that list is registered, the checker can identify a missing answer by its ID. A reviewer still needs to compare the list with the original question to catch omissions in the list itself.

## Example 1. Prepare a Lean result for review

[Check the example proof](../README.en.md#check-a-proof) first. Record the path under `runs/check/Demo/…` printed by `python loyatrace.py prove Demo`. We will call this directory `DEMO_RUN`. Use the specific formal run you intend to cite. A draft or a different check of the same goal cannot stand in for that run.

Save the following UTF-8 file as `work/math_demo.py`. It creates `work/math/` and writes three example JSON files. If the directory already exists, inspect its contents first. The script refuses to overwrite the directory.

```python
from pathlib import Path
import sys
from tools.review import identity
from verify import ROOT, registry, sha, write_json

run = Path(sys.argv[1]).resolve()
dest = ROOT / "work/math"
dest.mkdir(parents=True)
source = dest / "question.json"
goal = "Demo.Goal.main"
q = dict(question="Does adding zero on the right preserve every natural number?",
         domain="Natural numbers including zero", quantifiers="For every n",
         premises=["n is a natural number"], conclusion="n + 0 = n",
         bindings={"Demo": dict(pin=registry()["Demo"], goals=["main"])})
write_json(source, q)
step = dict(uses=["P1", goal], target="Apply the registered identity to n")
claim = dict(id="identity", kind="math", question=q["question"], scope=q["domain"],
             goals=[goal], witness={goal: "无此要求"}, steps=[step])
spec = dict(source=source.relative_to(ROOT).as_posix(),
            source_sha256=sha(source.read_bytes()), claims=[claim])
write_json(dest / "spec.json", spec)

quote = "Every natural number n satisfies n + 0 = n."
answer = dict(id="identity", kind="math", goals=[goal], scope=q["domain"],
              line=1, quote=quote, steps=[dict(step, argument="The checked formula applies to every natural n.")])
record = dict(report=(run / "报告.md").relative_to(ROOT).as_posix(),
              receipt_sha256=sha((run / "SHA256SUMS").read_bytes()))
sub = dict(spec_sha256=identity(spec), text=quote, answers=[answer],
           frame={k: q[k] for k in ("domain", "quantifiers", "premises")},
           proof_origin="指定正式存档", proofs={"Demo": record})
write_json(dest / "submission.json", sub)
```

From the repository root, replace `DEMO_RUN` with the directory you recorded and run the following commands.

```sh
python -X utf8 -m work.math_demo "DEMO_RUN"
python -X utf8 tools/claims.py --spec work/math/spec.json --register
python -X utf8 tools/review.py work/math/question.json --records work/math/submission.json
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/submission.json
```

Expect exit code **2** from each of the last two commands. The first prepares the question for review. The second evaluates the sentence. Open `runs/claims/<run-id>/报告.md`. Look for `目标公式已证（指定正式存档）` (the archived proof establishes the goal), `待独立复核` (independent review pending) and `0 项可引用` (zero claims ready to cite). These statements can all hold at the same time.

This example generates the specification and the answer together for convenience. In an actual study, split the question into parts and run `--register` before asking for an answer. The following fields identify different parts of the record.

| Field | What it identifies | Where to get it |
| --- | --- | --- |
| `pin` | The registered version of a study | The study's value in `registry.json` |
| `source_sha256` | The exact bytes of the question file | `sha(source.read_bytes())` |
| `spec_sha256` | The specification with its keys sorted | The output of `--register` or `identity(spec)` |
| `receipt_sha256` | The exact bytes of the archive's `SHA256SUMS` file | `sha((run / "SHA256SUMS").read_bytes())` |
| `packet_sha256` | The version of the material presented for review | The value in the current `blank.json` |

Two runs can have the same study pin and different receipts. If an experiment names a proof archive, use its exact path and receipt when reviewing the question.

### Try a change the checker should reject

Copy `work/math/submission.json` to `work/math/changed.json`. In the copy, change only `frame.quantifiers` from `For every n` to `For some n`. Keep the registered question and proof intact.

```sh
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/changed.json
```

Expect exit code **1** and `量词不符` (quantifier mismatch). This check compares two explicit fields. If someone alters only the prose and leaves the structured fields intact, a reviewer still needs to read the sentence to notice that change.

## Example 2. Recompute a model measurement

Generate the demo files in the [quick start](../README.en.md#quick-start), then run `python -X utf8 examples/claims_demo.py` with PyTorch and NumPy. The [example](../examples/claims_demo.py) registers a decrease in correct answers via `examples/demo.json`. Both submissions give 2 → 0. The first sentence says 2 → 0, the second says 2 → 2. The reviews should return 4 and 1 respectively. The demo script exits with 0 only when both checks behave as expected.

1. Open the second `runs/claims/<id>/报告.md` printed by the example. Find the exact experiment it references in `experiment.directory` in the adjacent `submission.json`.
2. Inspect `plan.json` in that directory. Check the model, sample IDs, labels, precisions, intervention site and registered criteria. Compare `model.exit.json` and `model.log` for the command, timing, exit code and log fingerprint.
3. Open `raw-fp64.json`. For each entry in `rows`, inspect `label`, `logit`, `promote.logit` and `erase.logit`. The score must be strictly positive for label 1 and strictly negative for label 0. Zero scores earn no credit.
4. Compare your count with `groups.fp64.outcomes.promote.correct` in `result.json`. Both predictions under this intervention are wrong, so the count is 0. The claim report identifies the sentence that reported 2.
5. Use `python loyatrace.py audit "RUN_DIR"` to recompute the archived results. Add `--current` to check local weights, input tensors and environment. Only a new run produces fresh measurements.

## How to check an experimental statement

Replace `RUN_DIR` with the CPU run from the example above. This reads the archive without running the model again.

```sh
python loyatrace.py review --from-run "RUN_DIR" --quote "On CPU, correct answers went from 2 to 0 and GPU was not tested."
```

Open `报告.md` in the directory printed by the command. All four sentences below refer to the same run. **The first two both return 4.** The first matches the measurements and awaits independent review. The second gives only the score after intervention, leaving the comparison incomplete.

| Sentence | Result | What to check |
| --- | --- | --- |
| On CPU, correct answers went from 2 to 0 and GPU was not tested. | Recognized facts agree, exit 4 | Independent review is still required for citation |
| After intervention, 0 of 2 questions were correct on CPU. | Incomplete, exit 4 | The score of 0/2 matches the record. Include the baseline to compare the two scores. |
| 2 correct before and 1 correct after. | Conflict, exit 1 | The intervention group actually had 0 correct |
| Correct answers went from 2 to 0, another metric was 42. | Incomplete, exit 4 | Identify the metric, group and unit, and supply the evidence |

- A fraction such as “after 0/2” also checks the denominator. Percentages are compared with accuracy. For multiple precisions use “fp32 2 → 0, fp16 2 → 0”. An unqualified measurement must agree with all relevant groups.
- Layer and head indices start at zero. “Layer 15” uses the final index of the recorded module path. One intervention site cannot establish a result across several layers. The assigned attention share is distinct from the original share. When original shares vary by sample, a number inside the observed range cannot establish a common value.
- “GPU was not tested” describes only the conditions of this run. Claims about performance on a different device need their own evidence.
- In `result.json`, each item in `claims[].text_checks` has `reported`, `expected` and `match`. A null match marks something the checker could not establish. Clarify unidentified readings and missing measurements before resubmitting. The tool adds separate entries to `blank.json` for remaining interpretations. Reviewers still need to read the question, quantifiers and causal arguments. Revised sentences need a new review.

## Review several claims together

The first question asks whether assigning an attention share reduces the number of correct answers. The second asks whether the total correct answers across both attempts equals the first count. It needs both the measured zero in the second attempt and `Demo.Goal.main`, which proves addition of zero for natural numbers. Attempts are counted separately. The identity gives no evidence about other inputs.

Prepare Lean, PyTorch and NumPy. In a fresh checkout register Demo with `python loyatrace.py init --demo`. Skip initialization if Demo is already registered. Replace `RUN_DIR` below with the directory printed by the first command.

```sh
python loyatrace.py run --questions examples/joint-questions.json
python loyatrace.py review --from-run "RUN_DIR"
python loyatrace.py review --from-run "RUN_DIR" --answers examples/joint-answers.json
```

1. In the [question file](../examples/joint-questions.json), list the original question, claim IDs, goals, steps and decision criteria. LoyaTrace resolves registered versions from `goals` and saves the question and corresponding proof records. Choose one of `--questions`, `--predict` and `--claims-spec`. Omit `examples/demo.json` here because it already declares a prediction.
2. The second command generates an `answers.json` template and lists unanswered items. Fill in each `quote` with one sentence and provide one entry in `arguments` per step. Separate English and Chinese sentences. Leave the experimental record intact.
3. The third command uses the [example answers](../examples/joint-answers.json). Substitute your file. You may include `values` and `prediction` per precision. The report marks automatically populated fields. A computed value cannot show that the author reported it. Both example claims should await independent review with exit code 4.

For imported records add `--receipt-sha256 "RECEIPT"` to `review`. See [moving and reproducing runs](guide.en.md#moving-and-reproducing-runs). Compare the detected wording with the measurements. Reviewers still need to check reasoning, wording, omissions and scope when no numerical conflict was found.

### Use a full specification

Use the `spec.json` and `submission.json` next to the claim report as format examples. Save new files in `work/` and leave the original evidence directory intact.

- **Question.** Include `question`, `domain`, `quantifiers`, a nonempty `premises` list, `conclusion` and `bindings`. For experiments, include `scoring` and make sure the adapter uses the same rule.
- **Parts of the question.** Specify `scope`, `goals`, `witness` and `steps`. In a step, `P1` refers to the first premise and `S1` refers to the first earlier step. Include a registered goal or metric and a `target` in each step. The answer supplies the reasoning as `argument`.
- **Experiment.** See [experiment(plan)](../tools/claim_spec.py) for the conditions extracted from a plan. Define the model, inputs, intervention site, metric, comparison direction, threshold and tolerance before running. Require zero tolerance when either side counts correct answers, examples or flips. The checker also compares recognized measurements within individual reasoning steps. Auto-filled values cannot supply a comparison missing from the sentence. Review wording outside the parser’s coverage separately.
- **Text.** Put the answer in `text`. Reference a whole line with its one-based `line` number and exact `quote`. Assign each nonempty line to a claim ID or list it separately under `conjectures`. Ask the reviewer to check for additional assertions within a line.
- **Joint claims.** Add relevant studies and goals to the question's `bindings` and use `Study.Goal.name` in `goals`. Copy `proofs` from that experiment's `result.json` into the submission unchanged. The natural-number identity above cannot explain a change in attention weights.

Here the files are called `work/spec.json` and `work/submission.json`. After the experiment, fill in the submission using its receipt before running the final command.

```sh
python -X utf8 tools/claims.py --spec work/spec.json --register
python -X utf8 pytorch_bridge/check.py --claims-spec work/spec.json
python -X utf8 tools/claims.py --spec work/spec.json --submission work/submission.json
```

Use `--claims-spec`, `--questions` or `--predict` before the experiment to record these criteria as `预定判据` (specified in advance). An analysis using a different list after the run is a `事后观察` (post hoc observation). The claim checker reads stored evidence. Use the literal values `复算旧记录` for `execution` and `指定正式存档` for `proof_origin` where applicable.

## Independent review and citation decisions

Give the reviewer `packet.json` and `blank.json` from the claim report directory. The first contains the materials. The second is a blank review form bound to their fingerprint. Use the form generated by `tools/claims.py` for claims. The separate form generated by `tools/review.py` covers only the question and its formalization.

Give a specific reason for each decision, including what you checked. A bare `ok` or a reason duplicated across all fields is rejected. Reports retain the reviewer and reasons. Format checks cannot authenticate the reviewer or establish the soundness of the judgment. Common Chinese counts from zero through 99 are supported. An incomplete comparison or an unrecognized reading still requires review.

The reviewer fills in `reviewer` on a copy, marks each item `一致` (agrees) or `不一致` (disagrees), and gives specific reasons in `reason`. Obtain the completed file's SHA-256 from the reviewer through an independent channel. For the first example, replace `TRUSTED_SHA256` with that value.

```sh
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/submission.json --review work/opinion.json --trusted-sha256 TRUSTED_SHA256
```

| `tools/claims.py` exit code | Meaning |
| ---: | --- |
| 0 | The listed checks passed. Preserve the exact wording, kind of evidence and scope when citing a claim. |
| 1 | A mismatch, damaged record or invalid input was detected. Inspect `issues` and the individual differences. |
| 2 | Information is missing or pending, such as an opinion, an execution record or a proof. |

Inspect `claims[].citable` in `result.json` for each sentence, together with the overall exit code and any unassigned text. Approval of one sentence does not extend to a whole paper. An independently supplied hash can establish which file was reviewed. The review process still has to establish the reviewer's identity and independence.
