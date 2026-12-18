"""从明确引用的收据取得证明和独立复算值。这个模块不运行 verify、模型或提交者的脚本。"""
import re
import subprocess

from pytorch_bridge.diagnose import BoundConflict
from pytorch_bridge.history import replay as historical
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
    if isinstance(err, BoundConflict):
        text = "证据冲突，须核对对象、前提、实现与容差。" + text
    return issue(text, 2 if "已过期" in text else 1)


def proofs(question, refs, execution=None):
    records, errors = {}, {}
    for name, binding in question["bindings"].items():
        if name not in refs:
            errors[name] = issue(f"缺少 {name} 指定的正式证明", 2)
            continue
        try:
            copy = None
            if execution and execution.get("proof_copies"):
                actual = execution["proofs"][name]
                require(all(actual[k] == refs[name][k] for k in ("report", "receipt_sha256")),
                        f"{name} 跨轮引用，须使用实验所引证明及收据")
                copy = ROOT / execution["source"]["directory"] / "proofs" / name
            records[name] = formal(name, binding, refs[name], verified_copy=copy)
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
        explicit = record.get("explicit", {}).get(goal)
        if not explicit:
            problems.append(issue(f"{ref} 旧证明缺少完整运算实例，需重新运行证明检查", 2))
        goals[ref] = dict(statement=statement, explicit=explicit, pin=record["pin"], report=record["report"],
                          receipt_sha256=record["receipt_sha256"], witness=witness,
                          definitions=list(record["definitions"]), upstream=record["upstream"])
    return goals, problems


def replay(spec, ref, receipt_sha256=None):
    """无效实验不妨碍检查正文、题意或有效的独立证明。"""
    problems = []
    state = dict(status="执行待核实", source=ref, issues=problems, paths={},
                 recomputed=False, receipt_trust="未核对外部指纹", current_environment="未检查")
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
            summary = folder / "summary.md"
            require(folder.parent == RUNS / "full" and ref["directory"] == folder.relative_to(ROOT).as_posix()
                    and summary.resolve() == summary and not summary.is_symlink(),
                    "须指定 runs/full 下本轮目录及其原始 summary.md")
            labels["full"] = ("全套复核本轮未执行实验" if
                "本轮未指定 --pytorch" in summary.read_text(encoding="utf-8")
                else "需引用全套复核实际生成的对接目录")
        state["status"] = labels.get(kind, "未接入统一核验的记录")
        problems.append(issue(state["status"], 2))
        return state, None

    folder = (ROOT / ref["directory"]).resolve()
    require(folder.parent == RUNS / "bridge" and re.fullmatch(r"\d{8}-\d{6}-\d{6}", folder.name),
            "须指定 runs/bridge 下的完整模型运行目录")
    base = folder.relative_to(ROOT).as_posix()
    require(base == ref["directory"], "实验引用须为项目相对路径")
    for path in folder.iterdir():
        require(not path.is_symlink() and path.resolve() == path, "实验目录含链接或路径重定向")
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
        plan, result = historical(folder, receipt_sha256, verbose=False)
    except BAD_RECORD as err:
        state["status"] = "理论边界与实测冲突" if isinstance(err, BoundConflict) else "记录完整性核验失败"
        problems.append(problem(err))
        return state, None
    anchor = RUNS / "receipts" / (folder.name + ".sha256")
    if anchor.is_file():
        if anchor.read_text(encoding="ascii").strip() != actual:
            problems.append(issue("与本机执行时另存的收据指纹不同"))
        else:
            state["receipt_trust"] = "本机执行收据一致"
    if receipt_sha256 is not None:
        state["receipt_trust"] = "外部指纹一致"
    if state["receipt_trust"] == "未核对外部指纹":
        problems.append(issue("只核对了存档内部一致性，引用前需用 --receipt-sha256 提供独立取得的实验收据指纹", 2))
    state.update(status="存档显示执行成功，已复算旧记录", plan_sha256=result["plan_sha256"], recomputed=True,
                 conditions=experiment(plan), proofs=result["proofs"], proof_copies=bool(plan.get("proof_copies")))
    if plan.get("schema") != 3:
        problems.append(issue("旧记录缺少独立的投影干预见证，需重新运行后判断干预结论", 2))
    if ref.get("plan_sha256") != result["plan_sha256"]:
        problems.append(issue("所引计划版本与实际执行计划不符"))
    if identity(experiment(plan)) != identity(spec["experiment"]):
        problems.append(issue("样本、模型或适用条件与原题清单不符"))
    state["question"] = plan["question"]
    if plan.get("schema") in (2, 3) and plan.get("claims_sha256") == identity(spec) and plan.get("claims_spec") == spec:
        state["timing"] = "预定判据"
    else:
        state["timing"] = "事后观察"
    if state["timing"] != ref.get("timing"):
        problems.append(issue(f"计划时间属性不符，实际为{state['timing']}"))
    return state, result
