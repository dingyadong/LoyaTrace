"""从明确引用的收据取得证明和独立复算值。这个模块不运行 verify、模型或提交者的脚本。"""
import re
import subprocess

from tools.claim_spec import experiment
from tools.review import formal, identity
from verify import ROOT, RUNS, Rejected, load, require, sha

BAD_RECORD = (Rejected, OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError)


def issue(why, code=1):
    return dict(code=code, reason=why)


def problem(err):
    if isinstance(err, KeyError):
        return issue(f"记录缺字段 {err}")
    text = str(err)
    if "高于余弦份额上界" in text or "低于注意力份额下界" in text:
        text = "证据冲突，须核对对象、前提、实现与容差。" + text
    return issue(text, 2 if "已过期" in text else 1)


def proofs(question, refs):
    records, errors = {}, {}
    for name, binding in question["bindings"].items():
        if name not in refs:
            errors[name] = issue(f"缺少 {name} 指定的正式证明", 2)
            continue
        try:
            records[name] = formal(name, binding, refs[name])
        except BAD_RECORD as exc:
            errors[name] = problem(exc)
    return records, errors


def proof_check(c, records, errors):
    goals, problems = {}, []
    for ref in c["goals"]:
        name, goal = ref.split(".Goal.")
        if name in errors:
            problems.append(errors[name])
            continue
        record = records[name]
        statement = record["statements"][goal]
        witness = c["witness"][ref]
        if witness in ("Under", "Refute"):
            # 外层可能还有全称量词。仅定位候选标记，具体作用域与前提由独立意见核对。
            if not re.search(rf"\b{witness}\b", statement):
                problems.append(issue(f"{ref} 未找到 {witness}，缺前提实例或反例依据", 2))
        elif witness != "无此要求":
            if witness == ref or witness not in c["goals"]:
                problems.append(issue(f"{ref} 缺独立实例命题 {witness}", 2))
            else:
                other, lemma = witness.split(".Goal.")
                if other not in records or "∃" not in records[other]["statements"][lemma]:
                    problems.append(issue(f"{witness} 缺少所需的存在实例", 2))
        goals[ref] = dict(statement=statement, pin=record["pin"], report=record["report"],
                          receipt_sha256=record["receipt_sha256"], witness=witness,
                          definitions=list(record["definitions"]), upstream=record["upstream"])
    return goals, problems


def replay(spec, ref):
    """无效实验不妨碍检查正文、题意或有效的独立证明。"""
    problems = []
    state = dict(status="执行待核实", source=ref, issues=problems, paths={})
    if not ref:
        problems.append(issue("缺少实验执行依据", 2))
        return state, None
    kind = ref.get("kind")
    if kind != "bridge":
        labels = {"analysis": "对历史数据做新计算，未核实原模型执行",
                  "control": "只有算子对照，缺完整模型执行依据",
                  "summary": "只有摘要，缺少进程和逐题执行依据"}
        if kind == "full":
            folder = (ROOT / ref["directory"]).resolve()
            labels["full"] = ("全套复核本轮未执行实验" if
                "本轮未指定 --pytorch" in (folder / "summary.md").read_text(encoding="utf-8")
                else "需引用全套复核实际生成的对接目录")
        state["status"] = labels.get(kind, "未接入统一核验的记录")
        problems.append(issue(state["status"], 2))
        return state, None

    folder = (ROOT / ref["directory"]).resolve()
    require(folder.parent == RUNS / "bridge" and re.fullmatch(r"\d{8}-\d{6}-\d{6}", folder.name),
            "须指定 runs/bridge 下的完整模型运行目录")
    base = folder.relative_to(ROOT).as_posix()
    for f in ["plan.json", "result.json", "model.log", "model.exit.json", "failure.json", "SHA256SUMS",
              *[f"raw-{d}.json" for d in spec["experiment"]["dtypes"]]]:
        if (folder / f).is_file():
            state["paths"][f] = base + "/" + f
    if (folder / "failure.json").exists():
        problems.append(issue("运行失败，见 " + base + "/failure.json"))
    receipt = folder / "model.exit.json"
    if receipt.exists():
        code = load(receipt)["exit"]
        state["exit"] = code
        if code != 0:
            problems.append(issue(f"模型执行失败，退出码 {code}，见 {base}/model.log"))
    else:
        problems.append(issue("缺少模型进程收据 model.exit.json", 1 if (folder / "SHA256SUMS").is_file() else 2))
    if any(p["code"] == 1 for p in problems):
        state["status"] = "执行失败" if "exit" in state or (folder / "failure.json").exists() else "记录损坏"
        return state, None
    if not (folder / "SHA256SUMS").exists():
        problems.append(issue("缺完整执行依据和文件清单 SHA256SUMS", 2))
        return state, None
    actual = sha((folder / "SHA256SUMS").read_bytes())
    state["receipt_sha256"] = actual
    if ref.get("receipt_sha256") != actual:
        problems.append(issue(f"实验收据版本不符，期望 {ref.get('receipt_sha256')}，实际 {actual}"))
    try:
        from pytorch_bridge.check import audit
        plan, result = audit(folder)
    except ModuleNotFoundError as err:
        if err.name != "torch":
            raise
        problems.append(issue("请用本项目 PyTorch 解释器复算模型证据", 2))
        return state, None
    except BAD_RECORD + (RuntimeError,) as err:
        error = problem(err)
        state["status"] = "记录过期" if error["code"] == 2 else "记录损坏或证据冲突"
        problems.append(error)
        return state, None
    state.update(status="执行成功，复算旧记录", plan_sha256=result["plan_sha256"],
                 conditions=experiment(plan), proofs=result["proofs"])
    if ref.get("plan_sha256") != result["plan_sha256"]:
        problems.append(issue("所引计划版本与实际执行计划不符"))
    if experiment(plan) != spec["experiment"] or plan["question"] != load(ROOT / spec["source"]):
        problems.append(issue("样本、模型、题意或适用条件与原题清单不符"))
    if plan.get("claims_sha256") == identity(spec) and plan.get("claims_spec") == spec:
        state["timing"] = "预定判据"
    else:
        state["timing"] = "事后观察"
    if state["timing"] != ref.get("timing"):
        problems.append(issue(f"计划时间属性不符，实际为{state['timing']}"))
    return state, result
