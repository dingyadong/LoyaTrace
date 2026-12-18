"""按预登记问题生成单条或联合核验材料。研究者独立审核题意，脚本不代填意见。"""
from datetime import datetime
import shutil

from tools.claim_judge import observations, predict
from tools.claim_spec import experiment, registered
from tools.claims import report
from tools.review import identity
from verify import ROOT, RUNS, identifier, load, registry, require, sha, write_json


COUNT_STEP = dict(uses=["baseline.correct", "promote.correct"], target="核对同一组输入在干预前后的答对数量")


def preregister(plan, direction):
    from pytorch_bridge.runtime import adapter
    source = adapter(plan["adapter"]).QUESTION
    require(not plan["bindings"], "含数学证明的联合问题请使用完整清单")
    rules = {"increase": (">", "增加"), "decrease": ("<", "减少"), "same": ("=", "不变")}
    require(direction in rules, "预测应为 increase、decrease 或 same")
    op, word = rules[direction]
    claim = dict(id="score", question=f"指定份额后答对数是否{word}？",
                 scope="仅限本次登记的模型、输入、精度、设备和干预位置", kind="experiment",
                 goals=[], steps=[COUNT_STEP], metrics={"baseline.correct": 0, "promote.correct": 0},
                 prediction=dict(metric="promote.correct", op=op, value="baseline.correct", atol=0))
    spec = dict(source=source, source_sha256=sha((ROOT / source).read_bytes()),
                claims=[claim], experiment=experiment(plan))
    registered(spec, create=True)
    return spec


def questions(plan, path):
    """由一份原题和逐项判据固定课题版本及实验条件，不代写目标或推导。"""
    original = load(path)
    require(isinstance(original, dict) and isinstance(original.get("claims"), list), "问题文件须包含 claims 数组")
    claims = original.pop("claims")
    require(any(c["kind"] != "math" for c in claims), "运行实验须有实验或联合判据，纯数学题请使用 review --spec")
    require("bindings" not in original, "使用 --questions 时按 goals 自动绑定登记命题，请勿另填 bindings")
    pins, bindings = registry(), {}
    for claim in claims:
        for ref in claim["goals"]:
            name, goal = ref.split(".Goal.")
            require(identifier(name) in pins, f"{name} 尚未登记")
            goals = bindings.setdefault(name, dict(pin=pins[name], goals=[]))["goals"]
            if identifier(goal) not in goals:
                goals.append(goal)
    q = dict(original, bindings=bindings)
    require(q["scoring"] == plan["site"]["scoring"], "原题打分方式与本轮计划不符")
    source = RUNS / "claims/questions" / (identity(q) + ".json")
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        write_json(source, q)
    require(load(source) == q, "已保存的题意有变化")
    spec = dict(source=source.relative_to(ROOT).as_posix(), source_sha256=sha(source.read_bytes()),
                claims=claims, experiment=experiment(plan))
    registered(spec, create=True)
    return spec


def local_run(folder, receipt):
    """只从命令行指定的目录接收记录。先核对，保留原件，不覆盖同名记录。"""
    from pytorch_bridge.history import replay
    plan, result = replay(folder, receipt, verbose=False)
    require(plan.get("schema") in (2, 3) and plan.get("claims_spec"),
            "没有预登记判据。可用 audit 查看数据，或在新实验前用 --predict 或 --questions 固定判据")
    run_id = load(folder / "origin.json")["id"]
    dest = RUNS / "bridge" / run_id
    actual = sha((folder / "SHA256SUMS").read_bytes())
    if folder != dest:
        require(dest.resolve() == dest and not dest.is_symlink(), "本地存档路径含重定向")
        if dest.exists():
            require(sha((dest / "SHA256SUMS").read_bytes()) == actual, "本地已有不同的同名记录，未覆盖")
        else:
            shutil.copytree(folder, dest, symlinks=True)
        # 随后的逐条核验会从本地目录独立复算，并与这里取得的指纹比对。
    return dest, plan, result, actual


def from_run(folder, before=None, after=None, quote=None, *, answers=None, receipt=None, model=None):
    folder, plan, result, digest = local_run(folder, receipt)
    spec, q = plan["claims_spec"], plan["question"]
    claims = spec["claims"]
    c = claims[0]
    single = (len(claims) == 1 and c["kind"] == "experiment" and c["id"] == "score"
              and c["steps"] == [COUNT_STEP] and set(c["metrics"]) == set(COUNT_STEP["uses"]))
    require((before is None) == (after is None), "请同时给出 --before 和 --after，或都留空生成实测摘要")
    require((before is None and quote is None) or (single and answers is None),
            "多项或联合结论请使用 --answers，不能同时填写单句参数")
    groups = result["groups"]
    template = None
    if answers is not None:
        given = load(answers)
        require(isinstance(given, dict) and given.keys() <= {c["id"] for c in claims}, "回答含未登记的编号")
    elif single:
        lines, numbers = [], {}
        for dtype, group in groups.items():
            obs = observations(group)
            a, b = (obs["baseline.correct"], obs["promote.correct"]) if before is None else (before, after)
            numbers[dtype] = {"baseline.correct": a, "promote.correct": b}
            lines.append(f"{dtype} 从 {a} 变为 {b}")
        given = {"score": dict(quote=quote if quote is not None else "本次样本的答对数在指定份额前后，" +
                               "，".join(lines) + "。", values=numbers,
                               arguments=["逐项统计同一批样本的预测与标签是否相符，再比较两组总数。"])}
    else:
        require(before is None and quote is None, "自定义判据请使用 --answers")
        template = {c["id"]: dict(quote="", arguments=["" for _ in c["steps"]]) for c in claims}
        given = {}
    rows = []
    for c in claims:
        if c["id"] not in given:
            continue
        item = given[c["id"]]
        require(isinstance(item, dict) and item.keys() <= {"quote", "arguments", "values", "prediction"},
                "每项只填 quote、arguments 以及可选的 values 和 prediction")
        arguments = item.get("arguments", [])
        require(isinstance(arguments, list) and len(arguments) <= len(c["steps"]), "有多余或无效的推导步骤")
        line = item["quote"]
        require(isinstance(line, str) and line.strip() and len(line.splitlines()) == 1, "每个编号须填写一行原句")
        row = dict(id=c["id"], kind=c["kind"], goals=c["goals"], scope=c["scope"], line=len(rows)+1,
                   quote=line, steps=[dict(s, argument=a) for s, a in zip(c["steps"], arguments)])
        if c["kind"] == "math":
            require(not item.keys() & {"values", "prediction"}, "纯数学项不能带实测结果")
        else:
            values = {d: observations(g) for d, g in groups.items()}
            auto = [k for k in ("prediction", "values") if k not in item]
            if answers is None and before is None:
                auto.append("values")
            if auto:
                row["autofill"] = auto
            row["values"] = item.get("values", {d: {k: v[k] for k in c["metrics"] if k in v}
                                               for d, v in values.items()})
            row["prediction"] = item.get("prediction", {d: predict(c["prediction"], values[d], g["tolerance"])
                                                       for d, g in groups.items()})
        rows.append(row)
    ref = dict(kind="bridge", directory=folder.relative_to(ROOT).as_posix(), timing="预定判据",
               receipt_sha256=digest, plan_sha256=result["plan_sha256"])
    sub = dict(spec_sha256=identity(spec), answers=rows, text="\n".join(row["quote"] for row in rows),
               frame={k: q[k] for k in ("domain", "quantifiers", "premises")},
               conditions=spec["experiment"], execution="复算旧记录", experiment=ref)
    if result["proofs"]:
        sub.update(proof_origin="指定正式存档", proofs=result["proofs"])
    return submit(spec, sub, receipt=receipt, template=template, model=model)


def submit(spec, submission, opinion=None, trusted=None, *, receipt=None, template=None, model=None):
    dest = RUNS / "claims" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    code = report(dest, spec, submission, opinion.read_bytes() if opinion else None, trusted,
                  pending_exit=4, receipt_sha256=receipt, model=model)
    if template is not None:
        write_json(dest / 'answers.json', template)
        print('填写原句和推导后使用 --answers', dest / 'answers.json')
    print("逐条核验", dest / "报告.md")
    status = load(dest / "result.json")
    for item in status["issues"]:
        print(item["reason"])
    execution = status.get("execution")
    if execution:
        print(execution["status"], execution.get("receipt_trust", ""), "当前环境未检查")
    for row in status["claims"]:
        counts = row["metrics"] if isinstance(row["metrics"], dict) else {}
        for dtype, metrics in counts.items():
            if {"baseline.correct", "promote.correct"} <= metrics.keys():
                before = metrics["baseline.correct"]["recomputed"]
                after = metrics["promote.correct"]["recomputed"]
                print(f"{dtype} 复算答对数 {before} → {after}")
        if row.get("text_checks"):
            print("原句核对", row["text_status"])
            for item in row["text_checks"]:
                if item.get("manual"):
                    print("待独立审查", item["reported"])
        print(row["id"], row["verdict"], "可引用" if row["citable"] else "未获准引用",
              *(x["reason"] for x in row["issues"]))
    return code
