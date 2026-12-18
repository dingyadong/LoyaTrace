# LoyaTrace

**v0.05 · In testing**　·　[简体中文](README.md)　·　[Quick start](#quick-start)　·　[User guide](docs/guide.en.md)　·　[Apache 2.0](LICENSE)

LoyaTrace is a local command-line tool for **checking Lean 4 proofs, PyTorch models and experimental results**. Check your own proof, a colleague’s model change or an AI-assisted write-up separately. When you link them, each claim gets a report showing the evidence it uses, any counterexamples and what remains unchecked.

**New in v0.05 — check custom attention formulas.** Replace Softmax with Sigmoid and the code can match your new formula exactly while three weights of 0.5 add up to 1.5. The report checks the implementation and the row-sum claim separately. [Try the example](docs/research.en.md#custom-attention) · [Check multiple training steps](docs/research.en.md#check-multiple-training-steps) · [Link evidence to individual claims](docs/research.en.md#link-a-model-a-run-and-a-proof)

| What you're working on | How to check it |
| --- | --- |
| ✍️ You've found a shorter proof | [Try it on the same statement](#check-a-proof). Each version gets its own report. |
| 🤖 An AI assistant filled in a proof | [Lock the statement first](#checking-an-ai-written-proof). Changing an assumption will fail the check. |
| 🧪 You're checking a results section | [Check the text against the run](#check-a-measurement). Did 0 correct answers become 2 in the write-up? |
| 📐 Does the code implement your equation? | [Write the formula separately](docs/research.en.md#independent-math-specification). Try the same code with two specifications that differ only in attention scale. |
| 🛠️ After replacing Softmax with Sigmoid, is the result still a weighted average? | [Check the new formula and test row sums](docs/research.en.md#custom-attention). The example shows which row breaks the argument. |
| 🔍 An attention scale disappeared or a training parameter was frozen | [Compare the graph, intermediate values and Lean definitions](docs/research.en.md#check-a-model). A change in trainability is visible even if the output stays the same. |
| 🧩 Did scaling V help by reducing interference? | [Look for competing explanations and run a control](docs/research.en.md#test-a-causal-explanation). See which predictions disagree. |
| 🤝 A colleague used a GPU you don't have | [Recompute their scores](#moving-and-reproducing-runs) with Python alone. |

## Checking an AI-written proof

Suppose you ask, **“Is every natural number smaller than twice itself?”** The proof starts with “Let `n > 0`.”

That first line rules out zero. Try substituting it into the original claim. The inequality `0 < 0 + 0` is false. Adding the word *positive* gives you a different theorem, one you can prove.

Write the statement in `Spec.lean`, check the assumptions and use `pin` to register it. Whether you write the proof yourself or ask an assistant for help, keep it in `Proof.lean`. If the statement changes, `prove` reports `命题指纹不符` (statement fingerprint mismatch). If you change only the proof, Lean checks the new argument against the same goal.

**Check the first translation into Lean yourself.** If the original formula already says *positive*, that's what Lean will check. A proof in prose or LaTeX needs to be written in Lean first. [Work through the positive case →](docs/guide.en.md#check-a-mathematical-argument)

## Quick start

Use Python 3.10 or newer. If you used **Code → Download ZIP** on GitHub, extract the files, open a terminal in the project directory and run only the last line.

```sh
git clone https://github.com/dingyadong/LoyaTrace.git
cd LoyaTrace
python loyatrace.py init --demo
```

If you have a different Lean version installed, select it on **first initialization** with `python loyatrace.py init --lean 4.37.0-rc2 --demo`. For an existing registry use [migration](docs/guide.en.md). Mathlib and TorchLean must also match the selected compiler.

Run initialization once. It creates a math example and two synthetic samples locally. The message `尚未验证` means the example has been registered and still needs its first proof check. **Pick any example below.** The terminal and reports currently use Simplified Chinese.

<details>
<summary>Which Python and dependencies am I using?</summary>

On Windows, `.\loyatrace.cmd` can replace `python loyatrace.py`. It prefers the interpreter in `work/.venv`. On macOS and Linux, you can replace `python` with `python3` or start the CLI with `sh loyatrace`.

Run `python loyatrace.py doctor` to see your Python, Lean and PyTorch installations. The proof example works without PyTorch. The model example works without Lean. If you've already initialized `Demo`, go straight to the example you want.

</details>

### Try a counterexample with Python alone

A model goes from eight correct answers to nine on the same ten questions. Can the answers alone tell you that reduced feature interference was the only cause?

```sh
python loyatrace.py challenge examples/challenge.json
```

This uses [ten synthetic observations](examples/challenge.json). Expect exit code **`1`**. In the directory printed by the command, open section 10 of `claim-001.md`. Two explanations fit every recorded answer but predict different outcomes for a proposed intervention. The checker rejects the claim of a unique cause. The intervention itself has yet to run. [Design a control experiment →](docs/research.en.md#test-a-causal-explanation)

### Check a proof

The demo proves that adding zero on the right leaves any natural number unchanged. Install [elan](https://github.com/leanprover/elan), then use it to get the version of Lean this project uses.

```sh
elan toolchain install leanprover/lean4:v4.36.0
python loyatrace.py prove Demo
```

The terminal prints the report directory and a summary.

```text
Demo　通过　1 条命题，6 个声明
```

Here `通过` means the check passed for one proposition. Lean replayed six declarations. Open `报告.md` in that directory and look under `实际证明的命题` for `∀ (n : Nat), n + (0 : Nat) = n`. The symbol `∀` means “for every,” and `Nat` includes zero.

**Try a second proof.** In `studies/Demo/Proof.lean`, replace `rfl` on the last line with `exact Nat.add_zero n`, keeping the indentation. Run `python loyatrace.py status Demo`. You'll see `记录已过期` because the proof changed. Run `python loyatrace.py prove Demo` again to check your revision. The previous report stays in `runs/check/Demo/`.

### Check a measurement

This example runs on the CPU. With [PyTorch](https://pytorch.org/get-started/locally/) and NumPy (`python -m pip install numpy`) in the same environment, run the [demo script](examples/claims_demo.py).

```sh
python -X utf8 examples/claims_demo.py
```

A small model answers two questions. The script sets one attention weight to `0.8` and asks the same questions again. It then checks two sentences against this single run. Both submissions list **2 → 0** in the table. Only the last digit differs in the text.

| Sentence (translated) | Result |
| --- | --- |
| Across the two questions, correct answers went from 2 to **0**. | `已识别项一致` · Counts match, independent review pending |
| Across the two questions, correct answers went from 2 to **2**. | `与证据冲突` · The sentence says 2, the run shows 0 |

The script prints two paths under `runs/claims/`. Open the second `报告.md` to find the discrepancy. The first sentence still needs an independent reviewer to check its reasoning and scope. Two observations on this model cannot establish that raising an attention weight always hurts accuracy.

[Check your own sentence](docs/guide.en.md#check-a-measurement) · [Try a pretrained model](docs/guide.en.md#try-a-pretrained-language-model) · [Review a claim that uses both a proof and a run](docs/claims.en.md#review-several-claims-together)

### Moving and reproducing runs

If a colleague sends you a complete LoyaTrace run directory, replace `RUN_DIR` with its local path. You can audit it without their GPU, model weights, PyTorch or Lean.

```sh
python loyatrace.py audit "RUN_DIR"
```

`audit` recomputes scores from saved outputs without running the model again. To check that the files match what your colleague sent, ask for the receipt digest through a separate trusted channel. To test a different GPU, use `reproduce` to start another run. [Check receipts and compare devices →](docs/guide.en.md#moving-and-reproducing-runs)

## Where to go next

- **Proofs**　[Create a study](docs/guide.en.md#check-a-mathematical-argument) · [Check finite candidates](docs/guide.en.md#check-a-finite-candidate-table) · [Switch Lean versions](docs/guide.en.md#managing-lean-versions)
- **Model checks**　[From tokens to vocabulary logits](docs/research.en.md#check-a-pretrained-decoder) · [Check AdamW updates and mixed precision](docs/research.en.md#check-multiple-training-steps)
- **Experiments**　[Connect your model](docs/guide.en.md#connect-your-own-pytorch-model) · [Understand attention bounds](docs/guide.en.md#interpret-the-numerical-bounds)
- **Review**　[Check individual claims](docs/claims.en.md) · [Commands and exit codes](docs/guide.en.md#find-a-command-by-task) · [Run the full suite](docs/guide.en.md#optional-dependencies-and-full-checks) · [Troubleshooting](docs/guide.en.md#limits-and-troubleshooting)

> Compiling Lean files and loading model adapters can execute code. Use an isolated environment for untrusted code. Check reports for samples, model information and local paths before sharing them.

## License

LoyaTrace is licensed under the [Apache License, Version 2.0](LICENSE). Third-party dependencies and separately downloaded models retain their own licenses.

Copyright (c) 2026 dingyadong
