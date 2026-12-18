"""非归一化因果注意力。与 gated.spec.json 分别编写，可独立修改其中一侧作反例。"""
import torch
from torch import nn


class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.eye(3, dtype=torch.float64) / 2)
        self.v = nn.Parameter(torch.eye(3, dtype=torch.float64), requires_grad=False)

    def forward(self, x):
        scores = (x @ self.q) @ x.transpose(-1, -2)
        weights = torch.tril(torch.sigmoid(scores * 0.75))
        context = weights @ (x @ self.v)
        return x + context * torch.nn.functional.silu(x)


def build():
    m = Gated()
    x = torch.arange(9, dtype=torch.float64).reshape(3, 3) / 8
    return dict(model=m, inputs=(x,), optimizer=torch.optim.AdamW([m.q], lr=0.01),
                target=x.flip(0), assumptions=["三行三维输入，无填充，因果位置从零开始"])
