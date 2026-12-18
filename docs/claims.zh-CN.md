# 从一句回答查到原始证据

**LoyaTrace v0.05 · 正在测试**　|　[返回首页](../README.md) · [English](claims.en.md)

用[统一入口](guide.zh-CN.md#核对一条实验读数)可自动整理实验记录、答对数和联合结论。下文也保留了直接调用底层脚本的例子。统一入口用退出码 4 表示待独立复核，底层 `tools/claims.py` 用 2。

这份指南用两个例子解释怎样核验一句话。第一个例子把一条自然数恒等式绑定到一次具体的 Lean 检查。第二个例子追查一次 PyTorch 干预的答对数。两者只在证据确实相关时才应合并成联合结论。

## 先选证据类型

| `kind` | 适用问题 | 最少需要什么 |
| --- | --- | --- |
| `math` | 数学命题是否成立 | 已登记的 `Goal`、指定的正式检查记录、列明的前提与推导步骤 |
| `experiment` | 指定模型在指定样本上出现了什么现象 | 实验条件、收据、原始读数、指标与容差 |
| `joint` | 某个理论预测是否与这次实测相符 | 以上两类证据、实验前固定的判据，以及实验和审题共同引用的同一轮证明 |

**先确定原题有哪些子问题。** 给每个子问题分配唯一的 `id`。清单固定后，程序可以标出回答漏掉的编号。如果原始清单本身漏掉一个子问题，必须由审查者比对原文才能发现。

## 例一　从 Lean 报告生成审查材料

先[检查数学示例](../README.md#检查一个数学命题)。在 `python loyatrace.py prove Demo` 的输出中找到本次 `runs/check/Demo/…` 目录，下面称为 `DEMO_RUN`。请使用实际目录，不能填 `runs/draft/`，也不要凭“最新”二字选择其他轮次。

把下列代码保存为 `work/math_demo.py`，编码为 UTF-8。它会新建 `work/math/` 并生成三份教学用 JSON。若该目录已经存在，请先检查已有材料，脚本不会覆盖它。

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

在仓库根目录执行，将 `DEMO_RUN` 换成上面记录的路径。

```sh
python -X utf8 -m work.math_demo "DEMO_RUN"
python -X utf8 tools/claims.py --spec work/math/spec.json --register
python -X utf8 tools/review.py work/math/question.json --records work/math/submission.json
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/submission.json
```

最后两条命令预计都返回 **2**。第一条生成题意审查材料，第二条生成逐句报告。打开 `runs/claims/<本轮目录>/报告.md`，核对“目标公式已证（指定正式存档）”“待独立复核”和“0 项可引用”是否同时出现。它们分别描述数学证明、审查进度和文字能否引用。

这个例子为了教学同时生成清单和示例答案。实际研究时，研究者应先完成拆题和 `--register`，再请回答者提交正文。请保留以下差别。

| 标识 | 绑定的内容 | 如何取得 |
| --- | --- | --- |
| `pin` | 某个课题的登记版本 | `registry.json` 中对应课题的值 |
| `source_sha256` | 原题文件的确切字节 | `sha(source.read_bytes())` |
| `spec_sha256` | 按键排序后计算的清单指纹 | `--register` 打印的值或 `identity(spec)` |
| `receipt_sha256` | 某次存档中 `SHA256SUMS` 文件的字节 | `sha((run / "SHA256SUMS").read_bytes())` |
| `packet_sha256` | 供审查者确认的材料版本 | 本轮 `blank.json` 中的值 |

同一命题重跑两遍，登记版本可以相同，引用的存档却不同。若实验证据指定了某份证明，审题时也要使用那份证明的路径和收据。

### 亲自试一次拒绝

复制 `work/math/submission.json` 为 `work/math/changed.json`，只把 `frame.quantifiers` 从 `For every n` 改成 `For some n`。保留已登记的原题和证明。

```sh
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/changed.json
```

程序应返回 **1**，指出“量词不符”。这是对两个明确字段的比对。只改正文中一个词，同时维持结构化字段不变，仍需审查者阅读原句才能识别这种偷换。

## 例二　复查模型实测

先按[快速上手](../README.md#快速上手)生成示例文件，再在装有 PyTorch 和 NumPy 的环境执行 `python -X utf8 examples/claims_demo.py`。[示例](../examples/claims_demo.py)用 `examples/demo.json` 预先登记答对数减少。两次提交都填 2 → 0，第一次原句也写 2 → 0，第二次原句写 2 → 2。两次复核应分别返回 4 和 1。脚本只有在两种判定都符合预期时才返回 0。

1. 打开终端打印的第二份 `runs/claims/<编号>/报告.md`。从同目录 `submission.json` 的 `experiment.directory` 找到它引用的实验目录。
2. 在该目录的 `plan.json` 中核对模型、样本 ID、标签、精度组、干预位置与判据清单。用 `model.exit.json` 和 `model.log` 对照子进程命令、时间、退出码和日志指纹。
3. 打开 `raw-fp64.json`，在每个 `rows` 元素中核对 `label`、`logit`、`promote.logit` 和 `erase.logit`。标签为 1 时分数须严格大于 0，标签为 0 时须严格小于 0，零分不计正确。
4. 对照 `result.json` 里的 `groups.fp64.outcomes.promote.correct` 与逐行计数。示例中两行都错，所以正确数是 0。回到逐条报告查看哪一句填了 2。
5. 用 `python loyatrace.py audit "RUN_DIR"` 复算记录。加 `--current` 另查本机的权重、输入张量及环境。只有重新运行模型才能得到新读数。

## 怎样核对一句实验结论

把 `RUN_DIR` 换成上例的 CPU 实验目录。这里只读存档，不用重新运行模型。

```sh
python loyatrace.py review --from-run "RUN_DIR" --quote "在 CPU 上，答对数从 2 变为 0，未测试 GPU。"
```

查看输出中的“原句核对”，再打开 `报告.md` 看每一项的原话和复算值。下表用同一份记录检查四句话。**前两句都返回 4**。第一句的数字已核对，等待独立审查。第二句只写了干预后的成绩，还缺少比较所需的基线。

| 原句 | 核对结果 | 下一步 |
| --- | --- | --- |
| 在 CPU 上，答对数从 2 变为 0，未测试 GPU。 | 已识别项一致，返回 4 | 读数相符，正式引用前仍须独立审查 |
| 在 CPU 上，干预后 2 道题中答对 0 道，未测试 GPU。 | 尚未核对完整，返回 4 | 干预后的 0/2 与记录相符，补上干预前的成绩再比较 |
| 干预前后分别答对 2 道和 1 道。 | 与证据冲突，返回 1 | 核对第二组，记录中是 0 道 |
| 答对数从 2 变为 0，另一个指标为 42。 | 尚未核对完整，返回 4 | 写清指标、实验组和单位，并提供对应记录 |

- 题数可以写成“干预后答对 0/2”。百分比按准确率核对，分母也要与样本数相符。多种精度可写成“fp32 2 → 0，fp16 2 → 0”。未限定精度时，读数须符合所有相关组。
- 层号和头号从 0 开始。写“第 15 层”时会核对模块名末尾的编号。只记录了一个干预位置时，证据不能支持多个层都接受了干预。指定的目标键份额与原始份额分开查。各题原始份额不同时，落在最小值与最大值之间的单个数字也不能当作所有题的共同读数。
- “未测试”指本次记录没有对应条件。另一种设备的表现需要另一份记录。“不能推广到所有设备”可以用来明确边界。
- `result.json` 的 `claims[].text_checks` 逐项列出 `reported`、`expected` 和 `match`。空值表示程序没有核清。若有未识别的读数或缺少对应实测结论，先澄清再提交。其余文字推论会在 `blank.json` 中单列，需审查者给出依据。题意、因果解释和量词仍要逐句阅读。改写过的句子需要重新审查，旧意见不能直接沿用。

## 一次核验多条结论

这组例子先问指定注意力份额后答对数是否减少，再问两次答题的正确数相加是否等于第一次的正确数。第二条同时需要存档中第二次答对 0 道的记录和 Lean 中的 `Demo.Goal.main`（任意自然数加零不变）。两次作答分开计数。这个等式没有证明干预对其他样本有效。

先准备 Lean、PyTorch、NumPy。新仓库用 `python loyatrace.py init --demo` 登记 Demo，已登记者可直接运行以下命令。把 `RUN_DIR` 换成第一条命令打印的目录。

```sh
python loyatrace.py run --questions examples/joint-questions.json
python loyatrace.py review --from-run "RUN_DIR"
python loyatrace.py review --from-run "RUN_DIR" --answers examples/joint-answers.json
```

1. 在[问题文件](../examples/joint-questions.json)列出原题、每个子问题的编号、命题、推导步骤和判据。程序按 `goals` 查找登记版本，保存原题和同轮证明。`--questions`、`--predict`、`--claims-spec` 三选一。这里不要再带已配置 `predict` 的 `examples/demo.json`。
2. 第二条命令生成 `answers.json` 空表，尚未回答的项会列为缺失。按编号填写 `quote` 原句和 `arguments` 中与各步一一对应的理由。每条只写一句，中英文分句都要分开。不要编辑原始存档。
3. 第三条命令使用[示例答案](../examples/joint-answers.json)。换成自己的文件即可。可以另给按精度分组的 `values` 和 `prediction`。省略时，报告标明哪些字段由程序补入。自动填入的读数不能证明作者曾经报告过它。样例两条都应待独立复核，退出码 4。

合作复查时，在 `review` 命令上加 `--receipt-sha256 "RECEIPT"`。收据的传递和复算范围见[换机器与复现](guide.zh-CN.md#换机器与复现)。审查原句时，请对照报告中的实测值和识别出的文字。即使未发现数字冲突，审查者仍要核对论证、文字含义、遗漏项和适用范围。

### 使用完整清单

以逐条报告旁的 `spec.json` 和 `submission.json` 为参考。在 `work/` 中另存自己的文件，保留证据目录不动。

- **原题**包括 `question`、`domain`、`quantifiers`、非空 `premises` 列表、`conclusion` 和 `bindings`。与实验关联时另列 `scoring`，并与适配器一致。
- **子问题**列出 `scope`、`goals`、`witness` 和 `steps`。步骤中的 `P1` 表示第一条前提，`S1` 表示前面的第一步。每步还须包含一个登记的命题或指标，附上 `target`。提交回答时补上 `argument` 写明文字推导。
- **实验条件**由 [experiment(plan)](../tools/claim_spec.py) 提取。先确定模型、样本及干预位置，明确指标、比较方向、阈值和容差。答对数、总数和翻转数在比较的任一侧出现时，容差必须为 0。核对时也会逐步检查推导中能识别的实验数字。自动填好的数值无法替原句表达比较关系。遇到工具读不懂的说法，仍需逐条人工核对。
- **正文**按行保存到 `text`。每个回答用从 1 开始的 `line` 和完整 `quote` 引用一行。每个非空行都要归到一个编号或单独列出的 `conjectures`。独立审查者核对原句是否夹带额外结论。
- **联合结论**须把相关课题及目标放进原题的 `bindings`，并在 `goals` 中使用 `Study.Goal.name`。将本轮实验 `result.json` 的 `proofs` 原样引用到提交材料。把自然数示例与一个无关的注意力实验放在一起，并不能建立理论与实验的联系。

下面以 `work/spec.json` 和 `work/submission.json` 为例。请在实验完成后，依据该轮收据填写提交材料，再执行最后一步。

```sh
python -X utf8 tools/claims.py --spec work/spec.json --register
python -X utf8 pytorch_bridge/check.py --claims-spec work/spec.json
python -X utf8 tools/claims.py --spec work/spec.json --submission work/submission.json
```

在实验开始前通过 `--claims-spec`、`--questions` 或 `--predict` 固定判据，才能把这版判据记作“预定判据”。事后引用不同清单只能算“事后观察”。逐条核验读取指定存档，因此实验来源 `execution` 填 `复算旧记录`，数学证明来源 `proof_origin` 填 `指定正式存档`。

## 独立审查与最终判定

让审查者取得逐条报告目录中的 `packet.json` 和 `blank.json`。前者是审查材料，后者是与材料指纹绑定的空白表。逐条审查需要使用 `tools/claims.py` 生成的表，`tools/review.py` 生成的是另一张仅用于审题的表。

每项理由请写出所核对的原文或读数，以及据此作出的判断。只写 `ok` 或逐格复制同一理由会被拒绝。报告保留审查者和理由。这些格式检查不能验证身份或判断理由本身正确。中文计数支持零至九十九的常见写法。缺少比较的一侧、表意不清或未识别的数字会保留为待核实。

审查者在副本中填入 `reviewer`，对每一项给出 `一致` 或 `不一致`，并在 `reason` 中写明具体依据。请审查者通过独立渠道提供完成文件的 SHA-256。将下面的 `TRUSTED_SHA256` 替换为该值。例一可按下面的方式提交意见。

```sh
python -X utf8 tools/claims.py --spec work/math/spec.json --submission work/math/submission.json --review work/opinion.json --trusted-sha256 TRUSTED_SHA256
```

| `tools/claims.py` 退出码 | 如何阅读 |
| ---: | --- |
| 0 | 本次清单中的各项核对通过。引用时保留原句、证据类型和范围 |
| 1 | 发现不符、损坏或无效输入。按 `issues` 和逐项差异定位 |
| 2 | 仍有缺项或待核实事项，例如缺少意见、执行依据或证明 |

逐句查看 `result.json` 中的 `claims[].citable`，同时查看整体退出码和未绑定文字。一个可引用的句子无法替整篇论文背书。外部指纹可比对材料版本，审查者的真实身份与独立性还需要组织流程保障。
