# 从模型到研究结论

**v0.05 · 正在测试**　·　[回到首页](../README.md) · [English](research.en.md) · [如何复算和独立审查](claims.zh-CN.md)

**只想看为什么多答对一题还不能确定原因？** 在项目根目录运行下面这条命令，只需要 Python 3.10 或更高版本。

```sh
python loyatrace.py challenge examples/challenge.json
```

这份[假设数据](../examples/challenge.json)中，干预前答对 8 道，干预后答对 9 道。提交的结论说，唯一原因是特征干扰减少。预期退出码是 **1**。打开命令给出目录里的 `claim-001.md`，第 10 项有两个解释。它们能逐题复现两组结果，在程序选出的理想干预下，一个预测答对 8 道，另一个预测 9 道。这次建议同时阻断六条路径，能让 4,032 对候选的预测出现分歧。现有读数无法区分它们。这里没有实际做这项干预。

## 核对模型

要看真实模型如何变成公式，先装好适合本机的 PyTorch 和 NumPy。首次使用可按[依赖说明](guide.zh-CN.md#可选依赖与全套复核)准备 Lean、Mathlib 和 TorchLean。未提供独立数学规范时，只做数值检查可以省略 `--lean`。下文中大写占位词都要换成实际值。

```sh
python loyatrace.py init --demo
python loyatrace.py model examples/model_block.py --lock work/block.json
```

**先读 [示例模型](../examples/model_block.py) 和新建的 `work/block.json`。** 它们应与原题逐项对应。例子中有两行四维输入、固定正弦位置表、共享的 Q 和 K 权重、冻结的 V、缩放因子 0.5、因果掩码、ReLU、残差与 LayerNorm。把打印的 SHA256 单独保存。固定时不会覆盖旧文件，也不会判断原题是否已被忠实表达。如果第一版就漏了一项，需要独立审题发现它。

```sh
python loyatrace.py model examples/model_block.py --against work/block.json --sha256 LOCK_SHA256 --lean
```

在 `runs/research/日期-时间-编号/` 查阅结果。想试一次故障检测，可复制工厂文件，把 `scale=0.5` 改成 `scale=1.0`，再把命令中的工厂路径换成副本，沿用原来的契约与摘要。省略 `scale` 会让 PyTorch 在这个例子中使用等值的默认缩放。

| 想查什么 | 文件和字段 |
| --- | --- |
| 模型哪里变了 | `graph.json` 包含本次 FX 图、调用位置、运算顺序、实参、张量形状与参数身份。`contract.json` 是预期图，`result.json` 的 `changes` 逐项列出变化。 |
| 哪些结论要重验 | 新模型对照旧契约失败时，`rerun` 提示影响范围，`affected` 列出本地明确引用该契约的报告、证明目标或实验收据。重新执行 `--against` 才会触发检查。不会改写历史结果，也无法追踪未登记的外部引用。 |
| 哪个数值不对 | `tests` 和 `steps` 列出节点、最大绝对差、索引、实测值和参考值。`counterexamples` 汇总超限项。`gaps` 和 `lean.scope` 分别列出未完成的核对和 Lean 覆盖范围。 |
| 数学上到底证了什么 | 支持的图会生成 `mapping.json` 和 `Spec.lean`。加 `--lean` 或使用带独立规范的契约会生成 `Proof.lean` 并运行 `Audit.lean`，检查 `lean.log` 中的实际命题、使用的公理和内核重验结果。 |

**五种等级，先看它评价的对象。** `result.json` 的 `level` 是当前实现对照，`numerical` 是数值结果，`lean.levels` 按数学目标单列。

| 等级 | 可得出的结论 |
| --- | --- |
| 严格等价性已证明 | `Goal.graph` 在固定形状的实数定义间成立。示例将点积后的缩放移入有限和，其他相同子项沿用同一翻译规则。两端共享的翻译错误仍可能存在。 |
| 给定条件下等价性已证明 | `Goal.mask8` 在键位置晚于查询位置时，证明 TorchLean 掩码权重为零，因而替换该项的值不改变其加权贡献。还给出满足条件的下标。 |
| 有限测试暂未发现差异 | 仅本次指定的浮点数据、权重、样本和容差。 |
| 已发现不一致 | 有契约差异或实测反例。冻结参数、变更源码等可以只触发结构差异。 |
| 暂时无法验证 | 跟踪失败、缺少规则、未运行相应检查等，原因随报告保存。 |

Lean 使用实数。输入、权重和固定表作为符号参数，共享权重只对应一个变量。TorchLean 提供 Softmax 和因果掩码，行归一化等用显式实数定义。自动生成的目标未登记为研究者审核过的原题。没有证明 FX 抽取、Python 执行、浮点内核、权重来源或训练过程正确。

### 自定义注意力

假设你把注意力权重换成了 `tril(sigmoid(0.75 × QKᵀ))`。想检查两件事，一是代码有没有照公式算，二是原来“输出是历史向量的凸组合”这个解释还能不能用。凸组合要求每行权重都非负且和为 1。

在项目根目录运行下面三条命令。第二条需要 Lean 和 TorchLean，第三条应返回 **1**。

```sh
python loyatrace.py model inspect examples/model_gated.py
python loyatrace.py model verify examples/model_gated.py --spec examples/gated.spec.json
python loyatrace.py model verify examples/model_gated.py --requires examples/unit-sum.requires.json
```

1. **先看提取结果。** `graph.json` 里是实际计算图，`coverage.json` 记录可读矩阵、没用到的参数和翻译缺口。通用模型会生成 `spec-template.json`，预填输入和参数，问题、步骤和输出留给你独立写。`inspect` 会运行本地代码，退出 0 只表示盘点完成。
2. **核对实现。** [模型](../examples/model_gated.py)有固定的 V、可训练的 Q、SiLU 门控和残差。[独立规范](../examples/gated.spec.json)还参与两步 AdamW 的数值对照。`verify` 适合直接试跑，使用本次生成的图，没有历史基准。需要监测以后改动时，用下节的 `--lock` 固定规范和实现，再用 `--against` 加外部摘要复核。
3. **找能推翻解释的输入。** [依赖清单](../examples/unit-sum.requires.json)要求 `tril` 节点满足 `nonnegative`、`unit_sum`、`causal`。全零输入时，第三行的三个权重都是 0.5，和为 1.5。即使公式实现正确，这条权重性质也不成立。`result.json` 里的 `blocked_claims` 列出受影响的结论。检查对象是乘 V 前的权重，不能由此推断所有输入上的最终输出都在凸包外。

可指定另一处能读取的矩阵节点或解码器的 `weights/15`。`at_most_one` 要求元素不大于 1。行和按最后一维计算，容差记在 `sum_atol`。因果性要求主对角线上方严格为零，只适用于这里的对齐方式。自动发现的节点只作观察，必须显式登记依赖才会影响结论。若融合算子不暴露权重，不能靠最终输出确认内部性质。

**换成自己的网络。** 先按[接口](#接入自己的结构)写 `build()`。已支持的运算可以自由组合。对从未见过的算子，先像[自定义 CUDA 示例](../examples/model_fused.py)那样单独写数值参考实现，再重复盘点。未能提取的运算会留下缺口或明确报错。下例需要支持 Jiterator 的 CUDA 环境。即使数值一致，加上 `--lean` 仍应得到 **4**，因为没有该算子的翻译和证明。

```sh
python loyatrace.py model verify examples/model_fused.py
python loyatrace.py model verify examples/model_fused.py --lean
```

**只改预训练模型中的某一层。** 按[解码器说明](#检查预训练解码器)准备权重后再运行。这个[例子](../examples/model_llama_variant.py)只在内存里改编号 15 的层，将缩放从 0.125 调到 0.1875，并换成 Sigmoid。独立的[逐层配置](../examples/llama.attention.json)用从 0 开始的层号，未列出的层仍按标准公式检查。当前可选 `softmax`、`sigmoid` 或 `relu_square`。每层都核对实际缩放和权重函数。若不传配置，会沿用标准公式，从而发现改动。自定义公式不能沿用标准注意力的三臂实验记录。

```sh
python loyatrace.py model verify examples/model_llama_variant.py --attention examples/llama.attention.json --lean --threads 4
```

这里仍会分别对照同精度实现和双精度参考。任一超差都保留为不一致。解码器的四项 Lean 目标只覆盖[下文列出的性质](#检查预训练解码器)，未证明完整模型或硬件内核的语义。

### 在另一台电脑复核

把完整模型报告目录复制到另一处，通过独立渠道保存并核对命令打印的报告摘要。报告可能包含工厂源码、实验标识、输入和局部读数，分享前请检查内容。`REPORT_DIR` 是复制后的路径，`REPORT_SHA256` 是 `manifest.json` 的指纹。

```sh
python -S -B -X utf8 loyatrace.py model replay REPORT_DIR --sha256 REPORT_SHA256
```

不需要显卡、PyTorch 或 Lean。复核会检查文件清单、已存误差与阈值、失败项和被拦截的结论。退出 0 表示有限测试未发现差异，1 表示记录冲突或实验存在不一致，4 表示仍有未验证内容。请看输出区分文件校验失败与成功复现反例。仅凭这些记录无法重算全部张量，也无法证实提供摘要的人的身份。

如果程序在跟踪模型或绑定实验时中止，可能连计算图都没能生成。此时只核对存档清单、源码副本和中止记录，显示原始原因，返回 4。此类记录没有可复算的读数，不能用于联审。

要复现迁移和篡改测试，选一个新目录。`RUN_DIR` 来自 `run --predict same`，`RECEIPT_SHA256` 是实验收据。可重复使用 `--model`，也可用 `--linked REPORT_DIR REPORT_SHA256` 加入绑定同一实验的联审。

```sh
python -m unittest discover -s tests -p test_v004.py -v
python -I -S -B -X utf8 examples/check_portable.py work/portable RUN_DIR --receipt-sha256 RECEIPT_SHA256 --model REPORT_DIR REPORT_SHA256
```

### 独立数学规范

如果模型第一版就漏了注意力缩放，把它当基准反复核对，仍可能看不出问题。可以先照论文或自己的推导写出预期公式。看[这个例子](../examples/block.spec.json)，其中 `["z", "attention", "q", "k", "v", true, 0.5]` 明确指定因果掩码和缩放，不从 PyTorch 猜测这两个值。

```sh
python loyatrace.py model examples/model_block.py --lock work/independent.json --spec examples/block.spec.json
python loyatrace.py model examples/model_block.py --against work/independent.json --sha256 LOCK_SHA256
```

第一条命令把规范和实现一起固定。阅读原题、假设和公式后，再把第一条打印的摘要填到第二条。带独立规范的核对会自动调用 Lean，缺少证明不能通过。想直接试一次正反例，可用 `python examples/check_spec.py work/first-spec-check`。选择一个不存在的目录。脚本保持模型不动，只把另一份规范的缩放改为 1，另跑一次门控模型。只有正确版通过，且错误版同时留下数值反例和未完成的 Lean 目标，脚本才会成功。

| 要填什么 | 核对方式 |
| --- | --- |
| `question` 和 `assumptions` | 记录原题，与工厂声明逐项比对假设。文字不会变成可随意使用的 Lean 公理。题意仍要独立审查。 |
| `bindings` 和 `aliases` | 逐项列出输入、可训练参数、固定参数和缓冲区的角色与形状。共享名称指向同一个变量，例如键和查询权重。 |
| `nodes` 和 `output` | 依次写步骤名、算子、输入名和常数，指定唯一输出。拒绝未用的分支、漏写的参数、重复名称和维度不符。 |

当前支持固定形状的二维矩阵和一维参数。基础运算有 `mm(x,y)`、`add(x,y)`、`relu(x)`、`linear(x,w,b)`、`layer_norm(x,w,b,eps)`、`softmax(x,causal)`、`attention(q,k,v,causal,scale)`。可组合的其他运算有 `transpose(x)`、`scale(x,s)`、`mul(x,y)`、`sub(x,y)`、`square(x)`、`tril(x,diagonal)`、`sigmoid(x)`、`silu(x)`。布尔开关和常数须显式指定。JSON 浮点常数按解析后的二进制值转为精确有理数。新运算须同时扩展[数学规范和数值求值](../tools/model_spec.py)、[计算图翻译](../tools/model_lean.py)和[算子证明](../tools/operators/Proof.lean)。

在 `mapping.json` 中对照计算图和手写步骤。普通 `Goal.graph` 比较两份图生成的实数函数。`Goal.independent` 进一步用[15 个算子等式和 3 条性质中的相关结论](../tools/operators/Spec.lean)，把提取的实数前向与另写的定义联系起来。例如注意力一边调用 TorchLean，另一边显式计算指数权重和加权和。另有 NumPy 按手写步骤独立计算，逐样本比较实际输出。该证明覆盖指定形状的全部实数输入和权重，不覆盖 Python 翻译程序本身、浮点执行、自动微分或解码器模板。

若想单独复核算子定理，可在已准备 TorchLean 的新工作区运行以下命令。如果旧版已经登记 `OperatorSemantics`，保留原课题，用新名字单独登记这 18 项。已有同名的 v0.04 课题时，核对内容后直接运行最后一条。

```sh
python -c "import shutil; shutil.copytree('tools/operators', 'studies/OperatorSemanticsV004')"
python loyatrace.py pin OperatorSemanticsV004
python loyatrace.py prove OperatorSemanticsV004
```

### 接入自己的结构

`model` 会执行本地 Python 文件，只能使用你信任的代码。文件需提供无参 `build()`，返回 `dict(model=模型, inputs=(浮点张量,), assumptions=["逐项写明假设"])`。可传多个输入，同精度，使用固定随机种子。动态输入走 FX 的占位节点。用 `nn.Parameter`、`requires_grad=False`、`register_buffer` 和对象复用表达可训练参数、固定参数、缓冲区和共享关系。注意检查 `unused`。文件、声明、图、参数和输入指纹、训练模式、检查器版本等一起固定，修改注释也可能要求重验。

- **前向**对照原模型、PyTorch FX 计算图和独立的 NumPy 双精度解释器。样本包括给定输入、全零、全一和四组固定种子的随机输入。原模型和 FX 输出要求相同。NumPy 参考的绝对阈值为 fp64 `1e-9`、fp32 `5e-5`、fp16 `0.02`、bf16 `0.12`。这些值是筛查标准，不提供全域舍入界。新建的通用模型契约另存七组输入和输出指纹。`history` 只比较同一输入下的逐位输出，缺旧记录时保持未知。不会用新权重推算旧输出。
- **训练**可同时传入 `optimizer` 和 `target`，选择 SGD、Adam 或 AdamW。[训练核对示例](#检查多步训练)说明每一步检查哪些状态。
- **扩展**可给自定义函数加 `@torch.fx.wrap`，在 `build()` 中传 `extensions={函数: 独立的NumPy实现}`。见[立方函数与错误操作测试](../tests/test_research.py)。这只增加数值规则。要加入 Lean，需在[翻译器](../tools/model_lean.py)明确处理参数、形状、前提和证明，并添加正反例。
- **覆盖范围**见[通用运算](../tools/model_graph.py)和[解码器实现](../tools/model_decoder.py)。前者的 Lean 翻译主要支持二维矩阵和一维参数，后者单独处理整数词元和多头解码层。未支持的掩码、随机失活、依赖输入的控制流和其他未支持机制都需要另行检查。

### 检查多步训练

```sh
python loyatrace.py model examples/model_adamw.py --lock work/adamw.json
python loyatrace.py model examples/model_adamw.py --against work/adamw.json --sha256 LOCK_SHA256
```

在 `build()` 返回值中设置正整数 `training_steps`。默认两步，以下示例运行四步。检查仅覆盖这些实际执行的步骤。

[示例](../examples/model_adamw.py)在 CUDA 上用 fp16，在 CPU 上用 bf16。主参数保持 fp32。`steps` 中有每步实际输出精度、反向梯度、更新后权重、步号、一阶和二阶矩、AMSGrad 的历史最大值以及梯度缩放器状态。缩放器将损失放大再还原梯度，遇到非有限梯度时检查停止并保留缺口。

- 单参数组、空初态、输出和目标同形、均方误差、最多 256 个可训练标量。SGD 支持动量，Adam 支持耦合权重衰减，AdamW 将权重衰减与梯度更新分开。
- 普通训练使用 fp64，以步长 `1e-5` 和一半步长比较差分，检查左右斜率。遇到不可微点等无法稳定估计的情况会记录缺口。梯度绝对阈值为 `2e-6`。另用实测梯度以 `1e-12` 核对更新及状态。冻结参数要求不变。还会核对参数身份、共享关系、优化器配置和末步更新后的前向状态。观察到未建模的钩子时无法通过。
- 混合精度时传 `amp="fp16"` 或 `amp="bf16"`。在本步主参数处单独计算 fp64 参考梯度，损失和梯度的绝对阈值分别按精度取 `0.003` 和 `0.02`，主参数更新与矩状态为 `2e-7`。只对照平滑实数近似。没有证明量化算子的导数、不可微点、中途恢复或长期训练轨迹。

### 检查预训练解码器

先[准备 SmolLM2 权重和环境](guide.zh-CN.md#在预训练模型上试一次)。下面的命令读取本地文件。[示例工厂](../examples/model_llama.py)与[实验](../examples/llama.json)共用相同输入。`--predict same` 表示事前预测答对数不变，实际结果仍由运行记录决定。

```sh
python loyatrace.py run examples/llama.json --predict same
python loyatrace.py model examples/model_llama.py --lock work/decoder.json
python loyatrace.py model examples/model_llama.py --against work/decoder.json --sha256 LOCK_SHA256 --bridge RUN_DIR --receipt-sha256 RECEIPT_SHA256 --lean
python loyatrace.py review --from-run RUN_DIR --receipt-sha256 RECEIPT_SHA256 --model-report MODEL_DIR --model-sha256 REPORT_SHA256
```

先独立查看契约和摘要。`RUN_DIR` 是第一条命令的实验目录，`MODEL_DIR` 是第三条命令的报告目录。即使第三条返回 1，也可以把包含关联记录的完整报告交给第四条，查看哪些结论被拦截。只读复算可在另一台机器上进行，运行模型本身仍需相符的本机环境。

| 对照对象 | 怎样核对 |
| --- | --- |
| 真实执行图 | 按输入长度捕获 PyTorch 底层算子图。`graphs` 记录运算、顺序、维度、参数身份。`scores` 从权重函数反查每层点积、缩放、掩码和轴。原模型和图回放的所有位置输出要求完全相等。 |
| 数学公式 | 用权重单独重建嵌入、RMSNorm、分组查询、旋转位置编码、因果注意力、残差、门控前馈和输出投影。比较每层全部注意力权重和隐藏状态，以及每个位置的全词表输出。另测全零、最大词元和固定随机序列。 |
| 浮点差异 | FP32 参考沿用 PyTorch 基础算子，FP64 参考另写归一化、指数与位置公式。两者均逐元素要求 `绝对差 ≤ 5e-5 + 5e-5 × 参考值绝对值`。`breakdown` 分开统计。参考实现共享底层张量库，不能排除共同错误。 对照额外核对末位预测词元。即使浮点差在阈值内，只要首选词元改变也会报告不一致；词元相同也不能抵消超限。 |
| 三臂实验 | 核验收据、来源、权重、真实词元、标签和顺序。在同一模型上重做指定位置的提高和清零，逐题比对三组末位全词表输出，要求完全相等。还会用两种参考实现重算干预结果。 |
| Lean | [模板](../tools/model_decoder_lean.py)按模型结构和维度生成实数前向。`Goal.graph` 证明点积缩放移入有限和不改变实数定义的输出。`Goal.group` 检查分组下标，`Goal.mask` 检查未来位置权重。`Goal.scoreError` 给出已知累加和乘法误差界时的分数误差界。 |

生成的实数定义没有证明 PyTorch 图到模板的翻译正确，也没有证明硬件满足误差前提。任何一项超限都保留为反例。即使 Lean 所有目标通过，也不会把该模型判断为等价。

当前只支持 FP32、单段无填充、关闭缓存、默认全维旋转位置编码、完整因果掩码、SiLU、eager 模式的 Llama 和 Qwen2。真实权重和三臂关联示例为 SmolLM2。Qwen2 在[自动化测试](../tests/test_decoder_training.py)中使用随机初始化的小尺寸实例。未核验预训练 Qwen 权重、滑动窗口、量化、融合注意力或大模型训练。

## 检验因果解释

`challenge` 读取手填的设计与逐项正误，核对模型、参数、种子、训练预算、数据分布、控制条件与样本数。它会列出改善、变差和不变的数量。配对符号检验的双侧 p 值需要独立单位和零假设下对称的变化方向。同一题的不同精度不能算多次独立训练。`paired_p_exact` 保留精确分数，浮点结果过小无法表示时 `paired_p` 留空。超过 4,096 个方向不一致的配对时两者都留空。

涉及多种子或其他分层时，请给 `pairs` 逐项填入 `id`、`seed`、`stratum`、`baseline` 和 `promote`。程序按顺序核对两臂的 0/1 读数、种子覆盖及配对唯一性，重建频数表。若同时提交的表与重建结果冲突，会拒绝。缺少逐项依据时，不采用多种子分层调整差值。手填的配对表不能证明实验真实执行过。

可用 `graph` 提交有向无环图，用 `cells` 提交分层计数。程序检查调整变量是否包含处理的后代、是否仍有未阻断的混杂路径、各层是否都有两组数据。仅当满足所给图的[后门准则](https://bayes.cs.ucla.edu/R218-B.pdf#page=6)且组间有重叠时才计算分层标准化差。图的真实性、未观测混杂和抽样方式仍需外部证据。估计总效应也不能直接识别中间机制。没有图时将 `graph` 设为 `null` 并留下空的 `cells` 数组。

`result.json` 中 `competition` 枚举梯度、有效学习率、收敛速度、正则化、特征干扰、补偿路径和随机波动或偏差的 127 个非空组合。默认顶层 `rule` 为 `"any"`，任一活跃路径足以传递变化。改成 `"all"` 表示选中路径缺一不可。两种假设分开检验。路径出现在所有候选中、单独足够、不可缺少、唯一解释是四件不同的事。判断只在指定模型族和理想干预假设内成立。

`witness` 保存符合全部逐题读数却对新干预给出不同预测的两种模型。`experiments` 给出提高组尚未做的单路径对照。`next` 枚举各处理臂尚未做的单路径与组合阻断，优先区分更多候选对，同分时选择更少的路径。没有可区分的候选对时留空。候选全部被排除时应重新审视模型族，不能据此确认某个原因。

如果另有理想阻断的数据，在 `interventions` 中逐项填写 `arm`、`blocked` 路径名列表和 `observed` 正误数组，程序会重验每个候选。真实操作是否只影响指定路径必须另行论证。手填数据始终标为未核实执行。

### 跑一组真实的合成训练对照

```sh
python loyatrace.py controls examples/controls.json
```

用单独保存的摘要复算训练记录。只需 Python 标准库，会检查计划、重复运行记录、逐个种子的读数和七项预测。没有重新训练。

```sh
python loyatrace.py controls replay CONTROL_DIR --sha256 CONTROL_SHA256
```

[实验脚本](../tools/controls.py)先写计划，再用 CPU 双精度训练二词元分类器。每个种子运行 11 个训练组，共用初值和数据。前四组交叉比较 V 缩放与梯度范数匹配，第五组匹配 V 相对更新量。另三对分别将预算加倍、对 V 施加权重衰减、冻结读取器。原值组和缩放组还要在去掉干扰项和新留出集上各评测一次。

看 `raw.json`、`repeat.json` 和 `result.json` 的 `comparisons`。七条可反驳的预测各有一份 `claim-*.md`。逐题正误、总分和跨种子方向分别报告。新留出集只按种子比较，不与旧题逐一配对。统计单位是种子。每组在同一进程中重建并重复，没有独立外部执行收据。某条预测被反驳时，不能据此断言对应机制完全不存在。

## 将实验、模型和证明放入同一份报告

准备好 [Demo](../README.md#快速上手) 和 Lean 后运行。此处使用另一份模型契约，`RUN_DIR` 是 `run` 打印的目录。

```sh
python loyatrace.py prove Demo
python loyatrace.py model examples/model_demo.py --lock work/demo-contract.json
python loyatrace.py run --questions examples/joint-questions.json
python loyatrace.py model examples/model_demo.py --against work/demo-contract.json --sha256 DEMO_SHA256 --bridge RUN_DIR
python loyatrace.py review --from-run RUN_DIR --answers examples/joint-answers.json --model-report MODEL_DIR --model-sha256 REPORT_SHA256
```

`MODEL_DIR` 和 `REPORT_SHA256` 来自上一步核对目录和其 `manifest.json` 摘要。Demo 自动关联 fp64 基线，预训练 Llama 示例另可关联 fp32 三臂。核对模型源码、权重、输入张量、题目顺序、标签和逐题输出，再用实验收据与计划指纹阻止串用其他轮次。未证明干预实现的形式语义。异机复算另传 `--receipt-sha256 RECEIPT_SHA256`，两个摘要都应从独立可信渠道取得。复核带模型的审查意见时也要带上相同的模型材料。仅凭文件哈希无法确认材料作者和原始执行环境可信。

**按结论绑定模型。** 例如，一句只依赖注意力各行和为 1，另一句还假定看不到未来位置。先用 `model inspect` 确定节点名。给 `--lock` 同时传 `--requires`，文件可写成下面的数组。把输出摘要填入 `--questions` 对应两条结论的 `model_contract_sha256`，两条的 `id` 分别是 `counts`、`masked`。Demo 只运行 `--dtypes fp64`。复核时用同一契约执行 `--against`、`--bridge` 和上述联审。若只有预先登记的性质遇到反例，报告会标出受影响的结论。契约变化、覆盖缺口或一般数值错误依然阻止整体通过，其他项也需独立复核。

```json
[
  {"claim":"counts","site":"softmax","properties":["unit_sum","nonnegative"]},
  {"claim":"masked","site":"softmax","properties":["causal"]}
]
```

**试试冻结参数。** 复制 [Demo 工厂](../examples/model_demo.py) 到 `work/frozen_demo.py`，在 `return dict(...)` 前插入一行 `model.block.qkv.weight.requires_grad_(False)`。运行 `python loyatrace.py model work/frozen_demo.py --against work/demo-contract.json --sha256 DEMO_SHA256`。即使数值仍一致，`changes` 也应包含 `state.block.qkv.weight.role`，`affected` 应列出刚刚关联的报告。

`review` 在 `runs/claims/` 下为每条结论及另列猜想生成 `claim-001.md` 和同名 JSON，涵盖原题、命题、前提、模型、证明、实验、复现、因果、竞争解释、反例、范围、缺口、下一项实验和最强结论。推理期三组正误只在注意力重分配和下游读取两个假设间搜索，不推断训练机制。

预登记问题可在每个 `claims` 项另填 `inference`，取 `math`、`fact`、`association`、`causal`、`mechanism` 或 `conjecture`。它与原有 `kind` 证据类型分开。原句和推导中的关键词可以触发更严格的限制，无法完整理解任意自然语言。当前证据不支持把因果、机制、统计推断或猜想升级成已核实事实。原题是否表达正确、文字推导是否充分仍需独立复核。

**读退出码时看命令。** `0` 表示请求的操作完成，包括成功固定契约，或成功跑完发现反例的 `controls`。`1` 表示冲突或失败，`2` 表示参数错误，`4` 表示待审或未能验证。原有 `3` 仍用于核验反例的命令。结论是否可引用应查看 `review` 中该条的 `citable`。

```sh
python -m unittest discover -s tests -p test_v003.py -v
python -m unittest discover -s tests -p test_research.py -v
python -m unittest discover -s tests -p test_decoder_training.py -v
python loyatrace.py check --workers 3 --torchlean --experiment examples/llama.json
```

全套命令需要先准备[预训练权重](guide.zh-CN.md#在预训练模型上试一次)和相应依赖，同时启用 TorchLean 和实验检查时会运行 `examples/check_spec.py`，见 `formulas.log`。预训练模型的逐层高精度对照和训练对照需另行运行上面的解码器命令与 `controls`。全套测试通过也可能有模型读数超限。
