"""两行四维单头块。显式位置表、共享权重、有限差分和两步含动量的 SGD。"""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("position", torch.arange(8, dtype=torch.float64).reshape(2, 4).sin())
        self.query = nn.Parameter(torch.randn(4, 4, dtype=torch.float64) / 2)
        self.key = self.query
        self.value = nn.Parameter(torch.eye(4, dtype=torch.float64), requires_grad=False)
        self.norm = nn.LayerNorm(4, dtype=torch.float64)

    def forward(self, x):
        h = x + self.position
        q, k, v = h @ self.query, h @ self.key, h @ self.value
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.5)
        return self.norm(h + torch.relu(z))


def build():
    torch.manual_seed(19)
    model = Block()
    inputs = (torch.randn(2, 4, dtype=torch.float64),)
    return dict(model=model, inputs=inputs, assumptions=["固定长度为 2，位置表由构造函数生成"],
                optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                          lr=0.03, momentum=0.8),
                target=torch.linspace(-1, 1, 8, dtype=torch.float64).reshape(2, 4))
