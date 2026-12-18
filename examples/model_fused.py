"""可选的真实 CUDA 自定义融合算子。需要支持 Jiterator 的 PyTorch 与 CUDA。"""
import numpy as np
import torch

if not torch.cuda.is_available() or not hasattr(torch.cuda, "jiterator"):
    raise RuntimeError("此示例需要 CUDA 与 torch.cuda.jiterator")

kernel = torch.cuda.jiterator._create_jit_fn(
    "template <typename T> T mix(T x, T y) { return (x*x + y) / (1 + y*y); }")


@torch.fx.wrap
def fused_mix(x, y):
    return kernel(x, y)


def reference(x, y):
    return np.divide(np.square(x) + y, 1 + np.square(y))


class Mixer(torch.nn.Module):
    def forward(self, x, y):
        return fused_mix(x, y) + x


def build():
    x = torch.linspace(-1., 1., 32, device="cuda").reshape(4, 8)
    return dict(model=Mixer(), inputs=(x, x.flip(0)), extensions={fused_mix: reference},
                assumptions=["CUDA fp32 双输入，只检查前向"])
