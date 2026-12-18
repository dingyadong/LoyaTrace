"""将已有 DemoModel 的同一 FP64 输入、权重和原始输出与 bridge 记录核对。"""
from pytorch_bridge.adapter import configure, prepared
from verify import ROOT


def build():
    plan = dict(data=str(ROOT / "work/demo/samples.json"), checkpoint=str(ROOT / "work/demo/model.json"), site={})
    configure(plan)
    model, batches = prepared(plan, "fp64")
    ids, args, labels = batches[0]
    return dict(model=model, inputs=args, bridge=dict(ids=ids, labels=labels, dtype="fp64"),
                assumptions=["未干预的基线输出，固定样本顺序"])
