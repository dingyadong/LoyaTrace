# LoyaTrace · 核验 AI 写下的科研结论

**v0.01 · 正在测试**　|　简体中文 · [English](README.en.md)　|　[快速上手](#快速上手) · [逐条核验指南](docs/claims.zh-CN.md)

**AI 说“已经证明了”或“实验验证了”，你能把这句话写进论文吗？**

LoyaTrace 是一款本地命令行工具，帮助研究者核查 AI 写出的数学推导和机器学习实验结论。你提交原题、回答和证据，它在报告中逐条标出**漏答的问题、与原始记录不符的数字，以及还缺依据的结论**。

它会分别检查三个问题。**证明成立吗？实验跑完了吗？证据支持这句结论吗？**

## 同一次实验，两份回答

调整模型后，它能答对更多题吗？[随附演示](examples/claims_demo.py)会在本地跑一次实验，再用同一批记录核对下面两种说法。

| 回答里的说法 | 工具查到了什么 | 这句话能引用吗？ |
| --- | --- | --- |
| “调整后仍然答对了两道题。” | 逐题重新计数，实际答对 **0 道**。报告列出了具体指标和差值。 | **不能。** 数字与记录冲突。 |
| “这两道题的答对数从 2 降到了 0。” | 四种计算精度下的记录都相符。 | **待独立复核。** 还需要有人确认原句准确表达了实验范围。 |

实验顺利跑完了，但“调整能提高答对率”这个预测没有得到支持。即使把数字写对了，也不能从两个样本推出这种调整对所有模型都有害。

<details>
<summary>展开查看实测数据和核验报告原文节选</summary>

演示在 CPU 上运行一个未训练的模型，输入为两个合成样本。实验开始前就登记了判断标准，要求调整后的答对数高于原始答对数。调整方式是把一个注意力头对指定位置的权重设为 80%，另做一次清零对照。每格是**答对数 / 样本数**。

| 计算精度 | 原始模型 | 指定键调至 80% | 指定键清零 |
| --- | ---: | ---: | ---: |
| fp64 | 2 / 2 | 0 / 2 | 2 / 2 |
| fp32 | 2 / 2 | 0 / 2 | 2 / 2 |
| fp16 | 2 / 2 | 0 / 2 | 2 / 2 |
| bf16 | 2 / 2 | 0 / 2 | 2 / 2 |

第一题的正确标签是 1。双精度下，分类分数从 `+1.48518` 变成了 `−0.45379`，预测随之翻转。第一份回答把双精度调整组的答对数写成了 2。报告将问题定位到具体指标。

> fp64 promote.correct 报 2，复算 0，差 2，容差 0。

</details>

## 三个实际优势

1. **找出漏答和被改动的条件。** 先列出子问题、适用范围和推导步骤，工具再逐项核对。比如题目要求“对所有自然数”，回答却在量词一栏填了“对某个自然数”，报告会把两者并列显示。Lean 4 负责检查证明是否真的推出了登记的公式。
2. **从一个数字查回每条原始记录。** 对已接入的 PyTorch 实验，工具核对模型权重、输入、进程退出状态和逐样本输出，再重新计算指标。只有一张结果表时，报告会指出还缺哪些执行依据。
3. **区分事前预测和事后解释。** 工具会标明判断标准是否在实验开始前就已登记。对于同时引用理论和实验的结论，它还会核对实验和审题材料是否引用了同一轮证明。独立审查者负责判断文字有没有夸大结论。

## 你需要准备什么

先把研究问题分成若干小问并登记，再为每一问提交回答原句和对应证据。数学问题可以只用 Lean，实验问题可以只查 PyTorch 记录。工具会生成一份可阅读的 Markdown 报告和一份便于程序处理的 JSON 结果。

**只粘贴一段聊天记录还不够。** 当前版本按你提供的清单和结构化字段核对。原题是否拆全、公式是否忠实、文字推导是否合理，仍需独立审查。测试期间，输入格式、模型接口和报告字段可能调整。

[运行第一个例子](#快速上手) · [查看如何提交自己的回答](docs/claims.zh-CN.md) · [接入自己的模型](#接入自己的-pytorch-模型)

## 快速上手

以下命令都在仓库根目录运行。需要 Git、Python 和 Lean 4。建议使用 Python 3.10 的独立环境。按 [lean-toolchain](lean-toolchain) 安装 Lean **4.36.0**，本地数学示例只用 Python 标准库和 Lean 自带库。运行 PyTorch 部分才需要 PyTorch 与 NumPy。

```sh
git clone https://github.com/dingyadong/LoyaTrace.git
cd LoyaTrace
elan toolchain install leanprover/lean4:v4.36.0
lean --version
python -X utf8 init.py --demo
python -X utf8 verify.py check Demo
python -X utf8 verify.py status Demo
```

`elan` 是 Lean 的工具链管理器。如果工具链已就绪，跳过安装命令即可。Windows 下建议先在 PowerShell 运行 `$env:PYTHONUTF8 = "1"`，使子进程也按 UTF-8 读写。

`init.py --demo` 在本机创建登记表、`studies/Demo/` 和 `work/demo/`。它只需执行一次，会拒绝覆盖已有示例。如果只想从空白项目开始，运行 `python init.py`，随后自行登记课题。

**第一份报告在哪里？** 打开命令输出的 `runs/check/Demo/<本轮目录>/报告.md`。报告应当显示一个命题，内容为 `∀ (n : Nat), n + (0 : Nat) = n`。下面三份文件可以进一步复查。

- `check.log` 记录实际调用的编译器、命令和内核输出。
- `result.json` 保存结构化判定、逐项目标、公式及其公理依赖。
- `SHA256SUMS` 列出输入副本和报告的文件指纹，可用来发现文件是否变化。

### 复现上面的 PyTorch 对照

本版示例使用 Python 3.10、PyTorch 2.9.1、NumPy 2.2.6，在 CPU 上运行。如果已经有这些依赖，可直接运行示例。

```sh
python -m pip install torch==2.9.1 numpy==2.2.6
python -X utf8 examples/claims_demo.py
```

程序会打印实验目录和两份逐条报告。演示程序正常退出表示它观察到了预期的两种判定。

| 输出 | 逐条核验退出码 | 为什么 |
| --- | ---: | --- |
| `runs/examples/<本轮目录>/pending/报告.md` | 2 | 复算读数符合，尚缺独立审查意见 |
| `runs/examples/<本轮目录>/wrong/报告.md` | 1 | 双精度干预组的答对数与原始记录冲突 |

如需单独测量指定位置，可运行下列命令。层内的头、查询位置和目标键均从 0 开始编号。

```sh
python -X utf8 pytorch_bridge/check.py --layer block --head 0 --query 0 --target 1 --required 0.8 --dtypes fp64 fp32 fp16 bf16
```

复制输出中的“本轮目录”，替换下面的 `RUN_DIR`。复算需要相同的解释器、输入文件、代码与运行环境。它检查已有存档，不重新执行模型前向计算。

```sh
python -X utf8 pytorch_bridge/check.py --audit "RUN_DIR"
```

数学示例与这里的 PyTorch 示例相互独立。默认实验的 [question.json](pytorch_bridge/question.json) 中 `bindings` 为空，因此其报告明确标为没有绑定 Lean 命题。[逐条核验指南](docs/claims.zh-CN.md)说明如何在实验前登记相关命题和判据。

## 按任务查找命令

| 你想核查什么 | 运行入口 | 你能得到什么 |
| --- | --- | --- |
| AI 是否证明了登记的命题 | [verify.py](verify.py) 和 [Audit.lean](Audit.lean) | 实际公式、目标覆盖情况、依赖公理和内核日志 |
| 有限候选能否唯一确定答案 | [table_model.py](table_model.py) | 相容候选、唯一答案、分歧或反例，范围限于输入表 |
| 模型到底运行了什么 | [pytorch_bridge/check.py](pytorch_bridge/check.py) | 执行计划、模型与输入指纹、逐样本读数、干预结果和退出码 |
| 中文题意与公式是否一致 | [tools/review.py](tools/review.py) | 并排审查原题、量词、前提、定义与本次公式所需的材料 |
| 回答是否漏项、错报或超出证据范围 | [tools/claims.py](tools/claims.py) | 按原句列出缺项、推导依据、复算差异、独立意见和可引用状态 |
| 当前工具和本地课题能否一起重跑 | [check_all.py](check_all.py) | 本轮测试、登记课题及可选 PyTorch 复核的汇总 |

## 用自己的数学问题

先写下研究对象、定义域、量词、必要前提和预期结论，再建立一个课题。

```sh
python -X utf8 verify.py new MyStudy
```

在 `studies/MyStudy/` 中编辑这三个文件。模板里的 `done` 故意保留未完成的证明，第一次检查失败属于正常现象。

| 文件 | 内容 |
| --- | --- |
| `study.json` | 标题、适用范围和每个命题编号的文字说明 |
| `Spec.lean` | 导入 `Framework`，用 `def Goal.main : Prop := …` 写下要证明的精确命题 |
| `Proof.lean` | 导入 `Spec`，用 `theorem Answer.main : Goal.main := …` 给出证明 |

例如，要主张“每个正自然数都小于它的两倍”，[Under](Framework.lean) 同时要求给出一个满足前提的实例和对全部合格对象的证明。若要反驳全称命题，`Refute` 要求给出满足全部前提且违反结论的对象。

```sh
python -X utf8 verify.py draft MyStudy
python -X utf8 verify.py pin MyStudy
python -X utf8 verify.py check MyStudy
```

1. `draft` 允许试验。先请另一位审查者核对题意，尤其是“对所有”有没有变成“存在”，是否偷偷加入了能直接推出结论的前提。
2. `pin` 固定题意、范围、命题定义、基础定义和相关版本。你仍可以修改证明。真正要改变命题时，建议另建课题以便对照。原地更新需要显式传入 `--replaces` 和旧指纹。
3. `check` 根据源码重新编译，在独立进程中由 Lean 内核重验本地声明。每个 `Answer.<编号>` 的类型都必须精确指向对应的 `Goal.<编号>`。本地公理会被拒绝，依赖公理只允许 `propext`、`Quot.sound` 和 `Classical.choice`。
4. `status` 查看最近一次正式记录和当前源码是否仍一致。改动证明后要重新执行 `check`。

**为什么还需要人核对题意？** “所有自然数都大于零”在 0 处为假。若把它写成 `∀ n : Nat, 0 < n → 0 < n`，一个正确的证明也只能说明增加前提后的命题成立。登记能发现此后发生的改动，第一次翻译的忠实性仍需人来判断。

### 检查有限候选表

```sh
python -X utf8 verify.py table examples/table.json
```

[输入表](examples/table.json)中两行都符合已知条件。它们在“乙”列给出不同答案，在“丙”列都给出 1。报告会分别展示分歧与唯一性。若输入声称某个答案必然成立，而表中存在反例，此命令以退出码 2 表示已核验拒绝依据。这个含义与逐条核验命令的退出码 2 不同。

## 接入自己的 PyTorch 模型

从 [adapter.py](pytorch_bridge/adapter.py) 开始。仓库提供一个可执行的未训练模型和 JSON 输入格式。其他网络需按自己的模型结构实现适配，单独替换权重路径不能改变模型架构。

| 适配位置 | 需要提供的内容 |
| --- | --- |
| `sources(plan)` | 本轮所依赖的权重、数据、模型代码、词表或其他变换文件 |
| `configure(plan)` | 模型信息、有序样本 ID、标签、打分规则、增益、头数和子模块名称 |
| `prepared(plan, dtype)` | 处于 `eval()` 的模型与批次。批次格式为 `(样本 ID 列表, 位置参数元组, 二分类标签张量)` |
| `measure` 与 `expected_tensors` | 前者调用探针取得实测数据，后者按输入重新构造张量指纹，不能从实测文件复制指纹 |

[探针](pytorch_bridge/probe.py)在前向计算中读取拼接的 Q、K、V、分数、权重、残差及投影分量，并核对权重乘 V 和投影输入是否一致。默认接口要求每个样本有一个二分类分数，指定层恰好执行一次，注意力块能返回分数和权重。融合算子或其他输出格式可能需要额外适配。

[干预](pytorch_bridge/intervene.py)只替换一个头、一个查询在输出投影前的加权值，剩余键按原比例分配。工具会在移除探针和干预后检查基线能否精确复现。强制替换可能越过自然打分机制的上限，因此它只能说明给定网络对该替换的响应。

### 读懂数值界限

设目标外有 $n$ 个可见键，$d$ 是目标分数减去其他键的最高分。对可见键做 Softmax 时，每个其他键相对目标的指数项至多为 $e^{-d}$，所以目标份额的实数下界为

$$
w_{t} \ge \frac{1}{1+n e^{-d}}.
$$

若分数等于正增益 $g$ 乘以无偏置的余弦相似度，查询与键均非零，则分数都在 $[-g,g]$ 内。目标最多领先其他键 $2g$，于是

$$
w_{t} \le \frac{1}{1+n e^{-2g}}.
$$

示例中 $n=2$、$g=1$，上界约为 0.786986。强行指定 0.8 能测到输出变化。对 bf16 而言，上界距 0.8 的差小于设定的绝对容差 0.035，报告保留“数值临界，证据不足”。[数值检查](pytorch_bridge/diagnose.py)使用的容差属于实验设定，不能用来声称已经证明整网浮点误差界。

## 可选依赖与全套复核

只有导入 Mathlib 或 TorchLean 的命题才需要额外依赖。使用与 [lake-manifest.json](lake-manifest.json) 一致的数学库版本。若已在别处构建相同依赖，可将 `RESEARCH_PACKAGES` 指向其 `.lake/packages`，`RESEARCH_LEAN` 可以指定 Lean 可执行文件。

```sh
lake exe cache get
python -X utf8 torchlean_deps.py
```

[构建脚本](torchlean_deps.py)按 [版本锁](torchlean.lock.json) 获取 TorchLean 和 FloatLib，构建并记录 8 个准入模块所需的产物。范围包含注意力、求和、Softmax、因果掩码、LayerNorm、Transformer 块、最近舍入和混合精度误差。准入表示允许在指定命题里使用这些定义，每项结论仍需单独证明。

```sh
python -X utf8 check_all.py --freeze
python -X utf8 check_all.py --freeze --pytorch python
```

按需选择一条命令。首条重跑已登记课题、登记指纹核对和测试。第二条额外执行 PyTorch 对照并复算本轮记录，末尾的 `python` 可替换为具有所需依赖的解释器路径。`--freeze` 让新的登记操作等待，不会阻止编辑器修改文件。

结果见 `最新复核.md` 和 `runs/full/<本轮目录>/summary.md`。**“全套复核通过”只覆盖该轮列出的检查。** 拟引用的文字还需要单独提交给 [逐条核验程序](tools/claims.py)。

## 使用边界与排错

| 情况 | 如何处理 |
| --- | --- |
| 缺少编译器或版本不符 | 先核对 `lean --version`、`lean-toolchain` 和 `RESEARCH_LEAN` |
| 命题指纹不符、记录过期 | 比对原始登记和现有源码，确认改变了什么。只修改证明时重跑 `check` 即可 |
| 存档核验失败 | 查看 `failure.json`、`model.exit.json`、`model.log` 或 `check.log`，保留原目录后另起一轮 |
| 只有摘要或截图 | 需要执行收据、逐样本原始记录和复算结果，无法据摘要确认模型成功执行 |
| 想推广到其他数据、训练过程或 GPU | 为新范围另定计划并实测。当前 CPU 演示没有覆盖这些情形 |

- 本地 SHA-256 指纹能发现与已知版本的差异。若同一人可改写所有文件和指纹，单靠这些文件无法认证操作者、审查者或执行时间。
- 编译 Lean 和加载模型适配器会执行代码。检查不受信任的输入时，请使用隔离的运行环境。工具没有提供操作系统级沙箱。
- `studies/`、`runs/`、`work/`、登记表、构建目录和常见权重格式默认不提交。报告可能含本机路径、样本及模型信息。共享前请检查每个准备提交的文件。

[查看逐条核验指南](docs/claims.zh-CN.md) · [查看测试用例](tests/) · [Read in English](README.en.md)
