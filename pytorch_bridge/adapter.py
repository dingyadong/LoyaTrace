"""合成数据演示适配器。其他模型在 adapters 下单独添加。"""
from pathlib import Path

import torch
from torch import nn

from verify import load
from .diagnose import check
from .probe import DTYPES, digest, probe
from .evidence import QUESTION_SHA256

QUESTION = "pytorch_bridge/question.json"


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(2, 6, bias=False)
        self.proj = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).unsqueeze(1).chunk(3, dim=-1)
        scores = nn.functional.normalize(q, dim=-1) @ nn.functional.normalize(k, dim=-1).transpose(-2, -1)
        weights = torch.softmax(scores, dim=-1)
        return x + self.proj((weights @ v).squeeze(1)), scores, weights


class DemoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Attention()

    def forward(self, x):
        y, _, _ = self.block(x)
        return (y[:, 0, 0],)


def sources(plan):
    return [Path(plan[k]) for k in ("checkpoint", "data")]


def configure(plan):
    rows = load(Path(plan["data"]))
    plan["ids"] = [r["id"] for r in rows]
    plan["labels"] = [r["label"] for r in rows]
    check(rows and len(set(plan["ids"])) == len(rows), "样本清单为空或标识重复")
    check(all(type(y) is int and y in (0, 1) for y in plan["labels"]), "二分类标签无效")
    plan["model"] = dict(name="DemoModel", step=0, trained=False)
    plan["site"].update(heads=1, scoring="cosine", gain=1, qkv="qkv", proj="proj")


def prepared(plan, dtype):
    model = DemoModel().to(dtype=DTYPES[dtype])
    weights = load(Path(plan["checkpoint"]))
    model.load_state_dict({k: torch.tensor(v, dtype=DTYPES[dtype]) for k, v in weights.items()}, strict=True)
    rows = load(Path(plan["data"]))
    ids = [r["id"] for r in rows]
    x = torch.tensor([r["x"] for r in rows], dtype=DTYPES[dtype])
    y = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    check(ids == plan["ids"] and y.tolist() == plan["labels"], "样本或标签与计划不符")
    return model.eval(), [(ids, (x,), y)]


def expected_tensors(plan, dtype):
    """从原始输入重建指纹，既不调用 forward，也不读取实测结果。"""
    model, data = prepared(plan, dtype)
    tensors = ((str((ids, i)), t) for ids, args, y in data for i, t in enumerate((*args, y)))
    return dict(state_sha256=digest(model.state_dict().items()), inputs_sha256=digest(tensors))


def measure(plan, dtype):
    model, data = prepared(plan, dtype)
    device = plan["environment"]["device"]
    batches = [(ids, (x.to(device),), y.to(device)) for ids, (x,), y in data]
    raw = probe(model.to(device), batches, plan["site"], dtype)
    raw["model"] = plan["model"]
    return raw
