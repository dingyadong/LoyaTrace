"""可指定步数的 AdamW 和 AMSGrad。指定混合精度时也核对缩放器状态。"""
import os

import torch
from torch import nn


def example(device, amp, steps=2):
    torch.manual_seed(72)
    dtype = torch.float32 if amp else torch.float64
    net = nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 2)).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03, amsgrad=True, foreach=False)
    return dict(model=net, inputs=(torch.randn(3, 3, device=device, dtype=dtype),),
                target=torch.randn(3, 2, device=device, dtype=dtype), optimizer=optimizer, amp=amp,
                training_steps=steps, assumptions=[f"固定一个三行批次，重复 {steps} 步。混合精度的梯度与 fp64 平滑近似比较。"])


def build():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        return example("cuda", "fp16", steps=4)
    return example("cpu", "bf16", steps=4)
