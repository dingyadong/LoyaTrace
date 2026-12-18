"""复用 examples/llama.json 的本地权重、所有输入与设备选择。"""
import os

from pytorch_bridge.adapters import llama
from pytorch_bridge.runtime import configure_device
from verify import ROOT, load


def build():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = load(ROOT / "examples/llama.json")
    dtype, = config["dtypes"]
    device = configure_device(config, [dtype], llama.PACKAGES)["device"]
    model, data = llama.prepared(config, dtype)
    batches = [(ids, (x.to(device),), y.to(device)) for ids, (x,), y in data]
    return dict(model=model.to(device), inputs=batches[0][1],
                bridge=dict(dtype=dtype, batches=batches),
                assumptions=["无填充、每次一段词元、位置从 0 开始，关闭缓存，按末位预测下一个词元。"])
