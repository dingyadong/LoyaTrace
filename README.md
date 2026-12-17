# LoyaTrace

**v0.02.2 · 正在测试**　|　简体中文 · [English](README.en.md)　|　[快速上手](#快速上手) · [逐条核验指南](docs/claims.zh-CN.md)

LoyaTrace 是一款用于检查数学证明和复核机器学习实验的本地命令行工具。研究者可以用它检查自己的工作，也可以复核合作者的结果。

命题登记后，可以反复修改证明。LoyaTrace 用 Lean 4 检查证明。如果命题或前提发生变化，程序会提示与登记版本不符。

对于接入 LoyaTrace 的 PyTorch 实验，程序会保存模型和输入的文件指纹、运行日志及每个样本的输出。复核时可以从原始输出重新计算准确率，与报告中的数字逐项比对。

两项功能可以单独使用。对于同时引用证明和实验的研究结论，复核报告会列出对应的证明版本和实验记录。公式是否准确表达了原问题、结论能否推广到其他条件，仍需研究者判断。

## 快速上手

在仓库根目录使用 Python 3.10 或更高版本。Windows 可用 `.\loyatrace.cmd` 代替 `python loyatrace.py`，它优先使用 `work/.venv`，否则使用当前的 Python。macOS 和 Linux 可用 `sh loyatrace`。`doctor` 列出当前环境，按要做的工作安装依赖。查看已有实验只需要 Python 标准库。

```sh
python loyatrace.py --version
python loyatrace.py doctor
python loyatrace.py init --demo --config experiment.json
```

初始化只需一次。它创建登记表、数学示例 `studies/Demo/`、合成数据 `work/demo/` 和可编辑配置，不会覆盖已有示例。已有用户可直接使用 [demo.json](examples/demo.json)。若从空白开始，运行 `python loyatrace.py init`。

### 检查一个数学命题

安装 [lean-toolchain](lean-toolchain) 指定的 Lean。`elan` 是管理多个 Lean 版本的工具。

```sh
elan toolchain install leanprover/lean4:v4.36.0
python loyatrace.py prove Demo
python loyatrace.py status Demo
```

打开输出目录下的 `报告.md`，核对公式 `∀ (n : Nat), n + (0 : Nat) = n`。同目录的 `check.log`、`result.json`、`SHA256SUMS` 分别记录编译与内核输出、判定和文件指纹。

### 核对一条实验读数

需要 PyTorch 和 NumPy。用现有合适的安装即可。本地测试用的是 Python 3.10、PyTorch 2.9.1 和 NumPy 2.2.6。选用 [demo.yaml](examples/demo.yaml) 还需安装 PyYAML。

```sh
python loyatrace.py run examples/demo.json
python loyatrace.py audit "RUN_DIR"
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0
```

把 `RUN_DIR` 换成第一条命令打印的本轮目录。`run` 事先固定“答对数减少”这个判据，执行原始、指定份额和清零三组测量。两条合成输入在未训练模型上分别得到 2、0、2 道正确。`review` 会自动整理清单、原句、读数和收据。省略两个数字可以生成实测摘要。填 `--after 2` 可以观察程序怎样拒绝错误读数。

读数一致时，命令返回 **4，待独立复核**。这时已经可以查阅测量报告。只有准备引用具体表述时才需要审查者核对原题、量词、推导及范围。审查者另存 `blank.json`，逐项写明理由，并独立传递意见文件指纹。

可以只用 `--quote` 交原句，也可以同时给出 `--before` 和 `--after`。比如下面这句把干预后的 0 道写成了 2 道。即使表格里的数字正确，复核仍会拒绝这句话，返回 1。

```sh
python loyatrace.py review --from-run "RUN_DIR" --before 2 --after 0 --quote "本次 2 道题中，答对数从 2 变为 2。"
```

报告把原句、提交的数字和逐题复算值分开列出。例如“干预后 2 道题中答对 0 道”会分别核对总题数和答对数。“未测试 GPU”只描述这一次运行。说法与记录矛盾时返回 1。读数含义不明确时返回 4，报告会指出需要澄清的片段。即使审查者勾选了“一致”，这些读数仍不能引用。

详见[怎样核对一句实验结论](docs/claims.zh-CN.md#怎样核对一句实验结论)。多条回答或需要同时引用 Lean 证明时，见[联合核验示例](docs/claims.zh-CN.md#一次核验多条结论)。

```sh
python loyatrace.py hash "opinion.json"
python loyatrace.py review --packet "REVIEW_DIR" --opinion "opinion.json" --trusted-sha256 "SHA256"
```

`REVIEW_DIR` 指 `runs/claims/` 下本轮报告所在目录。`SHA256` 必须来自可信的独立渠道。多人协作和包含多条结论的用法见[逐条核验指南](docs/claims.zh-CN.md)。

### 在预训练模型上试一次

[示例配置](examples/llama.json)选用 SmolLM2-135M。下载脚本只取固定版本的配置、分词器和单个权重文件，核对三个 SHA256。文件留在本地 `work/SmolLM2-135M/`。有同样文件时直接核对。推理阶段只加载本地文件。

请先在独立的 Python 环境里装好适合自己设备的 PyTorch。`deps` 只检查[Llama 示例用的版本](requirements-llama.txt)。如提示缺失或版本不同，再执行 `deps --install`，它会在当前解释器中安装所列版本，可能调整已有依赖。Llama 探针按 `transformers==4.57.3` 的内部接口编写，其他版本需要先做数值对照。历史复算无需安装这些依赖。

```sh
python loyatrace.py deps
python loyatrace.py deps --install
python examples/fetch_model.py
python loyatrace.py run examples/llama.json
python loyatrace.py reproduce "RUN_DIR" examples/llama.json --device cpu
```

[六条输入](examples/next_token.json)各留出最后一个词元作为答案。报告比较三组的全词表输出、首选词元和答对数。`model.layers.15` 表示从 0 编号的第 16 层，`head=5`，`query=-1` 表示最后一个输入位置。`target=1` 的注意力份额被指定为 0.8 或 0。默认精度为 fp32。两个模型示例都未绑定 Lean 命题。

需要核对答对数时，可以在运行前加 `--predict same`（预测不变）、`increase`（增加）或 `decrease`（减少）。用这轮新目录运行 `review --from-run "RUN_DIR"`，即可生成逐项材料。预测是否得到支持和读数有没有报错会分别列出。事后选择的判据不能补写成预先预测。

## 换机器与复现

把完整的实验目录 `RUN_DIR` 交给合作者，另通过可信渠道发送实验结束时保存的 `runs/receipts/<编号>.sha256` 中的 64 位指纹。它对应实验目录内 `SHA256SUMS` 的文件内容。请先检查目录是否含敏感输入、源码或本机路径。接收方在自己的 LoyaTrace 中运行以下命令，把 `RECEIPT` 换成这串指纹。

```sh
python loyatrace.py audit "RUN_DIR" --trusted-sha256 "RECEIPT"
python loyatrace.py review --from-run "RUN_DIR" --receipt-sha256 "RECEIPT"
```

`audit` 只读。`review` 会先复算，再将外部记录复制到本机 `runs/bridge/`，遇到同名但内容不同的记录会停止。已预登记判据的新版实验带有原题，联合课题还带有同轮证明材料。接收方只需 Python 标准库，无需原 GPU、权重、登记目录或 Lean。程序核对存档，不运行其中的源码，也没有重新证明或推理。旧版记录须有预登记判据，缺少证明副本时仍需相符的原证明记录。

只收到目录时也可以复算。但没有本机执行时另存的收据或独立取得的指纹，结论不能获准引用。指纹不符会被拒绝。独立复核意见和压缩包各有自己的指纹，不能和实验收据混用。用 `review --packet` 提交外部记录的审查意见时也要加 `--receipt-sha256 "RECEIPT"`。

| 目的 | 运行 `python loyatrace.py` 后接 | 实际检查 |
| --- | --- | --- |
| 查阅历史实验 | `audit RUN_DIR` 或 `report RUN_DIR` | 核对清单、计划、进程收据、逐题记录及复算结果。无需原设备。可用 `--trusted-sha256` 核对独立保存的 `SHA256SUMS` 文件指纹 |
| 核对本地环境 | `audit RUN_DIR --current` | 额外检查当前源码、模型、输入和环境，重新构造张量指纹，不做前向推理。移动输入后可加 `--checkpoint PATH --data PATH` |
| 再做一次 | `reproduce RUN_DIR CONFIG --device cuda` | 用本机可信配置另开实验并逐题对照，不运行存档中的代码 |
| 对照已有两轮 | `compare FIRST SECOND` | 要求权重、数据、张量指纹、研究条件、种子、相关源码和精度等一致。列出设备与环境变化，拒绝复用同一轮 |
| 导出单次记录 | `archive RUN_DIR --level light` | 只打包所选运行目录。`full` 另含经核对的模型与数据。请先确认有权分享 |
| 核对归档 | `inspect PACKAGE.zip --trusted-sha256 SHA256` | 流式核对压缩包和每个成员的指纹，不解压或执行程序 |

`auto` 在 CUDA 可用时使用 CUDA，否则选择 CPU。可显式指定 `--device cpu` 或 `--device cuda`，以及 `--threads 4 --seed 0 --dtypes fp32 fp16 bf16 fp64`。显式要求的设备、精度、驱动信息或确定性计算不可用时，本轮失败。CUDA 使用当前可见的默认设备，记录型号、计算能力、驱动、CUDA、cuDNN、PyTorch 等信息，并关闭 TF32。其他显卡需独立实测。

跨运行比较使用事前固定的绝对容差。fp64 为 `1e-12`，fp32 为 `2e-5`，fp16 为 `0.004`，bf16 为 `0.035`。逐题任一预测、答题结果或关键判断变化，或任一受检数值超出容差，都不能通过。总分相同仍可能未通过。Llama 示例的 Softmax 在 fp32 下计算，单次运行的概率检查会计入这层精度。运行内的基线和配对干预仍需精确一致。

v0.01 完整实验目录支持历史复算。旧格式缺少新版的源码副本和预登记复现标准，需要新跑一轮才能做新版严格对照。项目相对路径用于定位本地文件，原始命令和位置保留在收据中。移动目录后，`audit` 不会访问旧位置。

## 管理 Lean 版本

登记时写入 `studies/课题名/environment.lock.json`，保存当时的 Lean 工具链和依赖锁。旧课题请在更新根目录的版本文件**之前**执行 `lock`。只有和原登记指纹吻合的环境才能补锁。尚未补锁就改了版本时，先从可信存档恢复原锁文件。

```sh
python loyatrace.py lock Demo
python loyatrace.py prove Demo --original-env
elan toolchain install leanprover/lean4:v4.37.0
python loyatrace.py prove Demo --lean 4.37.0
python loyatrace.py migrate Demo --lean 4.37.0
python loyatrace.py archive Demo --level offline
```

`prove Demo` 默认选择该课题锁定的版本。`--lean` 在独立目录重验原版和目标版，保存两边的日志、目标和公理，见 `runs/migration/`。`migrate` 要求两次检查成功且显示的目标与公理一致，另行登记并正式检查 `Demo_v4_37_0`，保留原课题。显示的公式相同仍需复核定义的含义。锁定编译器版本不保证未来操作系统能运行旧二进制程序。

需要 Mathlib 或 TorchLean 的新版本应先准备 `environments/X.Y.Z/lake-manifest.json`、对应的 `.lake/packages/` 和按需提供的 `torchlean.lock.json`，再运行 `python torchlean_deps.py --lean X.Y.Z`。4.36.0 使用根目录的原有缓存。版本缺失、提交不符、依赖源码有改动或 TorchLean 编译清单不符都会阻止通过。

课题归档默认 `light`，包含正式检查记录、源码与锁文件。`full` 增加所用依赖的受版本控制源码。`offline` 还包含相应编译产物和本平台的 Lean 工具链，可能占用数 GB。归档不含操作系统、Python 环境和完整 Git 历史。恢复外部依赖后仍需核验版本。只从可信来源恢复可执行文件。

如果收到的是**可信来源、同一平台、无需外部库**的离线课题包，可在未安装原版 Lean 的机器上运行以下命令。先通过独立渠道核对整个 ZIP 的指纹。`recheck-offline` 会执行归档内的编译器和 Lean 代码，不要对来历不明的文件运行。

```sh
python loyatrace.py recheck-offline PACKAGE.zip --trusted-sha256 SHA256
```

程序会在临时目录重新编译，核对原始命题、编译器指纹和完整内核报告。输出在 `runs/offline/`，不会改动登记表。含 Mathlib 或 TorchLean 的课题仍需恢复并检查锁定的 Git 依赖，使用 `prove 课题名 --original-env` 重验。

## 按任务查找命令

统一入口 `python loyatrace.py --help`。退出码 `0` 表示所请求的操作完成，`1` 表示拒绝或失败，`2` 表示命令行参数错误，`3` 表示有限表反例已核验，`4` 表示待审。历史脚本保留各自退出码。下表列出实现位置。

| 任务 | 运行入口 | 输出 |
| --- | --- | --- |
| 检查登记命题的证明 | [verify.py](verify.py) 和 [Audit.lean](Audit.lean) | 实际公式、目标覆盖情况、依赖公理和内核日志 |
| 检查有限候选中的答案唯一性 | [table_model.py](table_model.py) | 相容候选、唯一答案、分歧或反例，范围限于输入表 |
| 复核模型实验 | [pytorch_bridge/check.py](pytorch_bridge/check.py) | 执行计划、模型与输入指纹、逐样本读数、干预结果和退出码 |
| 核对原题与公式 | [tools/review.py](tools/review.py) | 供审查者比对的原题、量词、前提、定义和公式 |
| 逐条核验研究结论 | [tools/claims.py](tools/claims.py) | 按原句列出缺项、推导依据、复算差异、独立意见和可引用状态 |
| 运行全套复核 | [check_all.py](check_all.py) | 本轮测试、登记课题及可选 PyTorch 复核的汇总 |

## 登记和检查数学命题

先写下研究对象、定义域、量词、必要前提和预期结论，再建立一个课题。

```sh
python loyatrace.py new MyStudy
```

在 `studies/MyStudy/` 中编辑这三个文件。模板里的 `done` 故意保留未完成的证明，第一次检查失败属于正常现象。

| 文件 | 内容 |
| --- | --- |
| `study.json` | 标题、适用范围和每个命题编号的文字说明 |
| `Spec.lean` | 导入 `Framework`，用 `def Goal.main : Prop := …` 写下要证明的精确命题 |
| `Proof.lean` | 导入 `Spec`，用 `theorem Answer.main : Goal.main := …` 给出证明 |

例如，要主张“每个正自然数都小于它的两倍”，[Under](Framework.lean) 同时要求给出一个满足前提的实例和对全部合格对象的证明。若要反驳全称命题，`Refute` 要求给出满足全部前提且违反结论的对象。

```sh
python loyatrace.py draft MyStudy
python loyatrace.py pin MyStudy
python loyatrace.py prove MyStudy
```

1. `draft` 允许试验。先请另一位审查者核对题意，尤其是“对所有”有没有变成“存在”，是否额外引入了能直接推出结论的前提。
2. `pin` 固定题意、范围、命题定义、基础定义和相关版本。你仍可以修改证明。真正要改变命题时，建议另建课题以便对照。原地更新需要显式传入 `--replaces` 和旧指纹。
3. `prove` 根据源码重新编译，在独立进程中由 Lean 内核重验本地声明。每个 `Answer.<编号>` 的类型都必须精确指向对应的 `Goal.<编号>`。本地公理会被拒绝，依赖公理只允许 `propext`、`Quot.sound` 和 `Classical.choice`。
4. `status` 查看最近一次正式记录和当前源码是否仍一致。改动证明后要重新执行 `prove`。

例如，“所有自然数都大于零”在 0 处为假。若把它写成 `∀ n : Nat, 0 < n → 0 < n`，一个正确的证明也只能说明增加前提后的命题成立。登记能发现此后发生的改动，第一次翻译的忠实性仍需人来判断。

### 检查有限候选表

```sh
python loyatrace.py table examples/table.json
```

[输入表](examples/table.json)中两行都符合已知条件。它们在“乙”列给出不同答案，在“丙”列都给出 1。报告会分别展示分歧与唯一性。若输入声称某个答案必然成立，而表中存在反例，统一入口返回 3。旧命令 `verify.py table` 对同一情形返回 2。

## 接入自己的 PyTorch 模型

同结构权重可以通过配置切换。不同结构在 `pytorch_bridge/adapters/名称.py` 新增独立适配器，用 `--adapter 名称` 选择。保留原文件，参考 [demo](pytorch_bridge/adapter.py) 和 [llama](pytorch_bridge/adapters/llama.py)。每轮记录选中适配器、共享探针、所用文件和题意指纹，修改无关适配器不影响旧实验。

| 适配位置 | 需要提供的内容 |
| --- | --- |
| `sources(plan)` | 依次列出权重、数据，再列出词表和其他外部文件。适配器文件自动记录 |
| `configure(plan)` | 模型信息、有序样本 ID、标签、打分规则、增益、头数和子模块名称 |
| `prepared(plan, dtype)` | 处于 `eval()` 的模型与批次。批次格式为 `(样本 ID 列表, 位置参数元组, 整数类别标签张量)` |
| `measure` 与 `expected_tensors` | 前者调用探针取得实测数据，后者按输入重新构造张量指纹，不能从实测文件复制指纹 |

[探针](pytorch_bridge/probe.py)支持合并投影的二分类示例，以及分离 Q/K/V、分组查询注意力（多个查询头共享键值头）、旋转位置编码和因果掩码的 Llama 示例。`extract` 从实测张量重建分数，`logits` 选择分类或下一词元输出。探针按预定精度阈值核对权重乘 V 与实际投影输入的差异。当前 Llama 接口仅支持单设备、单文件权重、逐条文本和可读出权重的 eager 注意力。分片、量化、融合算子及其他架构需要另做适配与验收。

[干预](pytorch_bridge/intervene.py)只替换一个头、一个查询在输出投影前的加权值，剩余键按原比例分配。工具会在移除探针和干预后检查基线能否精确复现。强制替换可能越过自然打分机制的上限，因此它只能说明给定网络对该替换的响应。

### 注意力权重的上下界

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

迁移 Lean 依赖时要保留 `.ir.sig` 文件。缺少这些文件时，Lean 解释器可能报 `unknown declaration`。请从可信的锁定版本恢复完整数学库缓存。v0.01 升级后首次使用 TorchLean 时，重新运行上面的构建命令以记录这些文件。

[构建脚本](torchlean_deps.py)按 [版本锁](torchlean.lock.json) 获取 TorchLean 和 FloatLib，构建并记录 8 个准入模块所需的产物。范围包含注意力、求和、Softmax、因果掩码、LayerNorm、Transformer 块、最近舍入和混合精度误差。准入表示允许在指定命题里使用这些定义，每项结论仍需单独证明。

```sh
python loyatrace.py check
python loyatrace.py check --pytorch
python loyatrace.py check --workers 2 --torchlean --experiment examples/llama.json
```

首条复核登记课题并运行测试。安装了 PyTorch 与 NumPy 时，测试还会在独立临时项目中运行合成模型。第二条另存一轮合成模型实验并严格复核。第三条另验 TorchLean 因果掩码正反例和预训练模型，需要先准备相应依赖和权重。全套检查期间暂停登记写入，开始和结束时核对输入指纹。`check` 和 `check_all.py` 都可用 `--workers` 设置并发任务数，默认 4，最小 1。标准输出和诊断信息分别写入 `.log` 和 `.stderr`。

结果见 `最新复核.md` 和 `runs/full/<本轮目录>/summary.md`。**“全套复核通过”只覆盖该轮列出的检查。** 拟引用的文字还需要单独提交给 [逐条核验程序](tools/claims.py)。

## 使用边界与排错

| 情况 | 如何处理 |
| --- | --- |
| 缺少编译器或版本不符 | 先核对 `lean --version`、`lean-toolchain` 和 `RESEARCH_LEAN` |
| 命题指纹不符、记录过期 | 比对原始登记和现有源码，确认改变了什么。只修改证明时重跑 `prove` 即可 |
| 存档核验失败 | 查看 `failure.json`、`model.exit.json`、`model.log` 或 `check.log`，保留原目录后另起一轮 |
| 只有摘要或截图 | 需要执行收据、逐样本原始记录和复算结果，无法据摘要确认模型成功执行 |
| 想推广到其他数据、训练过程或 GPU | 为新范围另定计划并实测。记录不覆盖未测设备、数据或训练过程 |

- 本地 SHA-256 指纹能发现与已知版本的差异。若同一人可改写所有文件和指纹，单靠这些文件无法认证操作者、审查者或执行时间。
- 编译 Lean 和加载模型适配器会执行代码。检查不受信任的输入时，请使用隔离的运行环境。工具没有提供操作系统级沙箱。
- `studies/`、`runs/`、`work/`、登记表、构建目录和常见权重格式默认不提交。报告可能含本机路径、样本及模型信息。共享前请检查每个准备提交的文件。

[查看逐条核验指南](docs/claims.zh-CN.md) · [查看测试用例](tests/) · [Read in English](README.en.md)
