"""为单项答对数比较生成结构化材料。研究者独立审核题意，脚本不代填意见。"""
from datetime import datetime

from tools.claim_judge import observations, predict
from tools.claim_spec import experiment, registered
from tools.claims import report
from tools.review import identity
from verify import ROOT, RUNS, load, require, sha


def preregister(plan, direction):
    from pytorch_bridge.runtime import adapter
    source = adapter(plan["adapter"]).QUESTION
    require(not plan["bindings"], "含数学证明的联合问题请使用完整清单")
    rules = {"increase": (">", "增加"), "decrease": ("<", "减少"), "same": ("=", "不变")}
    require(direction in rules, "预测应为 increase、decrease 或 same")
    op, word = rules[direction]
    step = dict(uses=["baseline.correct", "promote.correct"], target="核对同一组输入在干预前后的答对数量")
    claim = dict(id="score", question=f"指定份额后答对数是否{word}？",
                 scope="仅限本次登记的模型、输入、精度、设备和干预位置", kind="experiment",
                 goals=[], steps=[step], metrics={"baseline.correct": 0, "promote.correct": 0},
                 prediction=dict(metric="promote.correct", op=op, value="baseline.correct", atol=0))
    spec = dict(source=source, source_sha256=sha((ROOT / source).read_bytes()),
                claims=[claim], experiment=experiment(plan))
    registered(spec, create=True)
    return spec


def from_run(folder, before=None, after=None, quote=None):
    from pytorch_bridge.history import replay
    plan, result = replay(folder, verbose=False)
    spec = plan.get("claims_spec")
    require(spec and len(spec["claims"]) == 1, "请在实验前用 run --predict 固定答对数判据")
    c = spec["claims"][0]
    require(c["kind"] == "experiment" and len(c["steps"]) == 1 and
            set(c["metrics"]) == {"baseline.correct", "promote.correct"}, "该清单请使用完整逐条核验入口")
    require((before is None) == (after is None), "请同时给出 --before 和 --after，或都留空生成实测摘要")
    require(quote is None or before is not None, "引用原句时须提供原句声称的两项答对数")
    actual, prediction, text = {}, {}, []
    for dtype, group in result["groups"].items():
        values = observations(group)
        a, b = ((values["baseline.correct"], values["promote.correct"]) if before is None else (before, after))
        actual[dtype] = {"baseline.correct": a, "promote.correct": b}
        prediction[dtype] = predict(c["prediction"], values, group["tolerance"])
        text.append(f"{dtype} 从 {a} 变为 {b}")
    line = quote or "本次样本的答对数在指定份额前后，" + "，".join(text) + "。"
    answer = dict(id=c["id"], kind="experiment", goals=[], scope=c["scope"], line=1, quote=line,
                  steps=[dict(c["steps"][0], argument="逐项统计同一批样本的预测与标签是否相符，再比较两组总数。")],
                  values=actual, prediction=prediction)
    ref = dict(kind="bridge", directory=folder.relative_to(ROOT).as_posix(), timing="预定判据",
               receipt_sha256=sha((folder / "SHA256SUMS").read_bytes()), plan_sha256=result["plan_sha256"])
    q = registered(spec)
    sub = dict(spec_sha256=identity(spec), answers=[answer], text=line,
               frame={k: q[k] for k in ("domain", "quantifiers", "premises")},
               conditions=spec["experiment"], execution="复算旧记录", experiment=ref)
    return submit(spec, sub)


def submit(spec, submission, opinion=None, trusted=None):
    dest = RUNS / "claims" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    code = report(dest, spec, submission, opinion.read_bytes() if opinion else None, trusted, pending_exit=4)
    print("逐条核验", dest / "报告.md")
    status = load(dest / "result.json")
    for row in status["claims"]:
        counts = row["metrics"] if row["kind"] != "math" else {}
        for dtype, metrics in counts.items():
            if {"baseline.correct", "promote.correct"} <= metrics.keys():
                before = metrics["baseline.correct"]["recomputed"]
                after = metrics["promote.correct"]["recomputed"]
                print(f"{dtype} 复算答对数 {before} → {after}")
        print(row["id"], "可引用" if row["citable"] else "未获准引用",
              *(x["reason"] for x in row["issues"]))
    return code
