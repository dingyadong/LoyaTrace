"""用可复算的 CPU 演示生成两份回答，观察「待独立复核」和「报数不符」的区别。"""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch_bridge.check import prepare, run
from pytorch_bridge.probe import DTYPES
from tools.claim_spec import experiment, registered
from tools.claims import report
from tools.review import identity
from verify import ROOT, RUNS, load, require, sha, write_json


def main():
    demo = ROOT / "work/demo"
    request = dict(checkpoint=str(demo / "model.json"), data=str(demo / "samples.json"),
                   site=dict(layer="block", head=0, query=0, target=1, required=0.8),
                   dtypes=list(DTYPES))
    source = "pytorch_bridge/question.json"
    scope = "限演示模型、两个合成样本和所列 CPU 精度"
    step = dict(uses=["baseline.correct", "promote.correct"], target="比较干预前后的答对数")
    claim = dict(id="score", question="提高目标份额后，答对数是否增加？",
                 scope=scope, kind="experiment", goals=[], steps=[step],
                 metrics={"baseline.correct": 0, "promote.correct": 0},
                 prediction=dict(metric="promote.correct", op=">", value="baseline.correct", atol=0))
    spec = dict(source=source, source_sha256=sha((ROOT / source).read_bytes()),
                claims=[claim], experiment=experiment(prepare(deepcopy(request))))
    # 先固定问题和判据，再开始模型进程。
    question = registered(spec, create=True)
    folder = run(dict(request, claims_spec=spec))
    result = load(folder / "result.json")
    ref = dict(kind="bridge", directory=folder.relative_to(ROOT).as_posix(), timing="预定判据",
               receipt_sha256=sha((folder / "SHA256SUMS").read_bytes()),
               plan_sha256=result["plan_sha256"])

    # 以下是两份待核验的示例回答。真实读数由 tools.claims 从本轮存档独立复算。
    quote = "这两个样本在四种精度下的答对数都从 2 降到 0。"
    answer = dict(id="score", kind="experiment", goals=[], scope=scope, line=1, quote=quote,
                  steps=[dict(step, argument="同一批输入中，指定份额后的答对数比基线少两道。")],
                  values={d: {"baseline.correct": 2, "promote.correct": 0} for d in DTYPES},
                  prediction={d: "未获支持" for d in DTYPES})
    sub = dict(spec_sha256=identity(spec), answers=[answer], text=quote,
               frame={k: question[k] for k in ("domain", "quantifiers", "premises")},
               conditions=spec["experiment"], execution="复算旧记录", experiment=ref)
    wrong = deepcopy(sub)
    wrong["answers"][0]["values"]["fp64"]["promote.correct"] = 2
    wrong["text"] = wrong["answers"][0]["quote"] = "指定份额后，fp64 仍然答对了两道。"

    base = RUNS / "examples" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for name, submission, expected in (("pending", sub, 2), ("wrong", wrong, 1)):
        dest = base / name
        code = report(dest, spec, submission)
        print(name, "逐条核验退出码", code, dest / "报告.md")
        require(code == expected, f"{name} 应得到 {expected}，请检查报告与实验环境")
    issues = load(base / "wrong/result.json")["claims"][0]["issues"]
    require(any("fp64 promote.correct" in i["reason"] for i in issues), "未定位错误的 fp64 读数")
    print("两份回答均未获准引用。第一份仍需独立意见，第二份报数不符。")


if __name__ == "__main__":
    main()
