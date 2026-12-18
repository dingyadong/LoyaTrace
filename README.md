# LoyaTrace

**v0.05 · 正在测试**　·　[English](README.en.md)　·　[快速上手](#快速上手)　·　[使用指南](docs/guide.zh-CN.md)　·　[Apache 2.0](LICENSE)

LoyaTrace 是一个本地命令行工具，用来**检查 Lean 4 数学证明、核对 PyTorch 模型和实验结果**。自己写的证明、同事改的模型、AI 整理的实验结论，都可以分开查。需要一起看时，每条结论都有一份报告，列出它用了哪些证据、哪里有反例、还有什么没验证。

**v0.05 新增了对自定义注意力公式的检查。** 例如，把 Softmax 换成 Sigmoid 后，代码可能完全符合新公式，但三个权重都是 0.5 时，加起来是 1.5。报告会把“实现符合公式”和“权重之和为 1”分开判断。[运行这个例子](docs/research.zh-CN.md#自定义注意力) · [检查多步训练](docs/research.zh-CN.md#检查多步训练) · [逐条核对结论](docs/research.zh-CN.md#将实验模型和证明放入同一份报告)

| 你在做什么 | 可以怎么查 |
| --- | --- |
| ✍️ 自己写了两版证明，想试试更短的那版 | [先固定命题，再换证明](#检查一个数学命题)。每次重验都保留当时的公式、证明和结果。 |
| 🤖 请 AI 补全证明，担心它悄悄加了条件 | [把题目和证明分开](#如果证明是-ai-写的)。改了已登记的前提，证明就无法通过复核。 |
| 🧪 写实验报告，怀疑正文抄错了数字 | [核对报告里的原句](#核对一条实验读数)。表格是 0 道，正文写成 2 道，报告会标出差异。 |
| 📐 想核对代码有没有实现自己写的公式 | [把公式单独写一份](docs/research.zh-CN.md#独立数学规范)。看同一段代码在缩放为 0.5 和 1 的两份规范下分别得到什么结果。 |
| 🛠️ 把 Softmax 换成 Sigmoid 后，输出还是历史向量的加权平均吗？ | [先核对新公式，再测每行权重之和](docs/research.zh-CN.md#自定义注意力)。可以直接运行示例，看哪一行推翻了这个解释。 |
| 🔍 注意力公式里漏了缩放，或者训练时有参数被冻结 | [对照计算图、逐层数值和 Lean 定义](docs/research.zh-CN.md#核对模型)。即使输出一样，也会标出参数状态的变化。 |
| 🧩 限制 V 后多答对一题，能归功于干扰减少吗？ | [找另一种解释，再跑对照实验](docs/research.zh-CN.md#检验因果解释)。看哪些解释符合现有读数、下一次该测什么。 |
| 🤝 合作者发来实验记录，手边没有同款显卡 | [用 Python 复算](#换机器与复现)。可以直接查存档里的答题结果。 |

## 如果证明是 AI 写的

假设你问的是 **“每个自然数都小于它的两倍吗？”** AI 给出的第一步是“设 `n > 0`”。

这一步漏掉了 `0`。代进去就能看到，`0 < 0 + 0` 不成立。加上一个“正”字，原题就变成了另一道可以证明的题。

在 LoyaTrace 里，你先把题目写进 `Spec.lean`，核对后用 `pin` 固定下来。无论自己动笔，还是让 AI 补全，都把证明写在 `Proof.lean`。如果有人顺手改了题目，`prove` 会报告“命题指纹不符”。如果只改了证明，Lean 会检查新推导能否推出原来的结论。

**第一次把文字写成公式时，仍要自己核对。** 如果一开始就写了 `n > 0`，Lean 只会检查正数的情况。普通文字或 LaTeX 推导需要先写成 Lean 代码。[跟着这个例子写一份证明 →](docs/guide.zh-CN.md#登记和检查数学命题)

## 快速上手

准备 Python 3.10 或更高版本。用下面的命令下载并初始化项目。如果你从 GitHub 的 **Code → Download ZIP** 下载了源码，解压后在项目根目录只运行最后一行。

```sh
git clone https://github.com/dingyadong/LoyaTrace.git
cd LoyaTrace
python loyatrace.py init --demo
```

只装了其他 Lean 版本时，可在**首次初始化**时改用 `python loyatrace.py init --lean 4.37.0-rc2 --demo`。已有登记请用[版本迁移](docs/guide.zh-CN.md)，Mathlib 和 TorchLean 也需匹配所选编译器。

初始化只做一次。它会在本机生成一道数学题和两条合成样本。看到“尚未验证”是正常的，题目刚刚登记，证明还没运行。**下面的示例可以任选一个。**

<details>
<summary>找不到 python，或不确定装了哪些依赖？</summary>

Windows 可以把 `python loyatrace.py` 换成 `.\loyatrace.cmd`，它优先使用 `work/.venv`。macOS 和 Linux 可以用 `python3` 代替 `python`，也可用 `sh loyatrace` 启动工具。

运行 `python loyatrace.py doctor` 查看当前 Python、Lean 和 PyTorch 环境。只检查证明时可以跳过 PyTorch，只跑下面的模型示例时可以跳过 Lean。已有 `Demo` 的用户直接使用下方命令即可。

</details>

### 只用 Python 试一个反例

假设模型在同样的十道题里，从答对八道变成答对九道。有人说“唯一原因是特征干扰减少了”。只看逐题结果，能确定原因吗？

```sh
python loyatrace.py challenge examples/challenge.json
```

这里用的是[构造的十道题记录](examples/challenge.json)。预期退出码是 **`1`**。打开命令打印的目录，查看 `claim-001.md` 的第 10 项。两种解释都符合现有记录，对下一次干预却给出不同预测。程序据此拒绝“唯一原因”这个判断。预测中的干预还没有执行。[查看怎么设计对照实验 →](docs/research.zh-CN.md#检验因果解释)

### 检查一个数学命题

示例要证明“任意自然数加零，结果不变”。先安装 [elan](https://github.com/leanprover/elan)，用它安装项目指定的 Lean 版本。

```sh
elan toolchain install leanprover/lean4:v4.36.0
python loyatrace.py prove Demo
```

终端会打印报告目录和检查结果。

```text
Demo　通过　1 条命题，6 个声明
```

打开该目录的 `报告.md`，在“实际证明的命题”下能看到 `∀ (n : Nat), n + (0 : Nat) = n`。这里的 `∀` 表示“对每一个”，`Nat` 包括零。

**试着换一种证法。** 打开 `studies/Demo/Proof.lean`，把最后一行的 `rfl` 换成 `exact Nat.add_zero n`，保留缩进。运行 `python loyatrace.py status Demo` 会看到“记录已过期”。再运行 `python loyatrace.py prove Demo`，就能得到新证明的检查结果。旧报告仍在 `runs/check/Demo/`。

### 核对一条实验读数

这个示例只用 CPU。请在同一个 Python 环境中安装 [PyTorch](https://pytorch.org/get-started/locally/) 和 NumPy（`python -m pip install numpy`），然后运行仓库自带的[演示脚本](examples/claims_demo.py)。

```sh
python -X utf8 examples/claims_demo.py
```

脚本让一个小模型做两道题，然后把其中一个注意力权重设为 `0.8`，再做一遍。它用同一份运行记录核对两句话。两份表格都填了 **2 → 0**，正文只差最后一个数字。

| 提交的原句 | 复核结果 |
| --- | --- |
| 本次 2 道题中，答对数从 2 变为 **0**。 | 数字相符，待独立复核 |
| 本次 2 道题中，答对数从 2 变为 **2**。 | 与证据冲突，原句报 2，复算为 0 |

终端会打印两份 `runs/claims/…/报告.md` 的路径。打开第二份就能找到写错的数字。第一份里的数字相符，仍需另一位审查者核对推理和适用范围。比如，仅凭这两道题就断言“调高注意力权重总会降低准确率”，证据就不够。

[换成自己的原句](docs/guide.zh-CN.md#核对一条实验读数) · [试用预训练模型](docs/guide.zh-CN.md#在预训练模型上试一次) · [一起核对证明和实验](docs/claims.zh-CN.md#一次核验多条结论)

### 换机器与复现

收到合作者发来的完整 LoyaTrace 实验目录后，把下面的 `RUN_DIR` 换成它在本机的路径。只读复算不需要原来的显卡、模型权重、PyTorch 或 Lean。

```sh
python loyatrace.py audit "RUN_DIR"
```

`audit` 从存档重新计数，不会重新运行模型。要确认收到的文件与发送时一致，请向对方单独索取实验收据上的文件指纹。要看换一块显卡后结果是否相同，需要用 `reproduce` 另跑一轮。[查看收据核对和跨设备复现步骤 →](docs/guide.zh-CN.md#换机器与复现)

## 继续使用

- **数学证明**　[新建课题](docs/guide.zh-CN.md#登记和检查数学命题) · [检查有限候选表](docs/guide.zh-CN.md#检查有限候选表) · [切换 Lean 版本](docs/guide.zh-CN.md#管理-lean-版本)
- **逐层核对**　[从词元到全词表输出](docs/research.zh-CN.md#检查预训练解码器) · [检查 AdamW 更新和混合精度](docs/research.zh-CN.md#检查多步训练)
- **模型实验**　[接入自己的模型](docs/guide.zh-CN.md#接入自己的-pytorch-模型) · [理解注意力权重的上下界](docs/guide.zh-CN.md#注意力权重的上下界)
- **复核与排错**　[逐条核验指南](docs/claims.zh-CN.md) · [命令与退出码](docs/guide.zh-CN.md#按任务查找命令) · [全套复核](docs/guide.zh-CN.md#可选依赖与全套复核) · [常见问题](docs/guide.zh-CN.md#使用边界与排错)

> 编译 Lean 文件和加载模型适配器都可能执行代码。请在隔离环境中检查来源不明的代码。对外分享报告前，请检查其中的样本、模型信息和本机路径。

## 许可证

LoyaTrace 采用 [Apache 许可证 2.0](LICENSE)。第三方依赖和另行下载的模型遵循各自的许可条款。

Copyright (c) 2026 dingyadong
