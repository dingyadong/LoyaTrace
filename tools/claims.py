"""固定原始清单或核验逐条回答。默认只读证据，不运行提交者代码、Lean 或模型。"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import review, research_report
from tools.claim_evidence import BAD_RECORD, issue, problem, proofs, replay
from tools.claim_judge import compare, judge, paragraphs
from tools.claim_report import markdown
from tools.claim_spec import registered
from verify import ROOT, RUNS, Rejected, decode, load, require, sha, write_json


def review_fields(c):
    fields = list(review.FIELDS) + ["原文拆分完整", "适用范围", "拟引用原句"]
    if c["kind"] != "experiment":
        fields += ["定义与实际公式", "前提实例及反例适用性"]
    if c["kind"] != "math":
        fields += ["计划与逐行条件", "观测与预测"]
    fields += [f"推导第{i+1}步" for i in range(len(c["steps"]))]
    return fields


def adjudicate(row, material, fields, note):
    row["review"] = "待独立复核"
    if not note or not note.get("reviewer") or not note.get("decisions"):
        row["issues"].append(issue("缺独立意见或仅有空表", 2))
        return
    try:
        agreed = review.decisions(material, note, fields)
    except (Rejected, KeyError, TypeError) as exc:
        row["issues"].append(issue(f"意见无效，材料或逐项理由不符。{exc}"))
        return
    row["opinion"] = note
    row["review"] = "独立意见一致" if agreed else "独立意见不一致"
    for k, item in note["decisions"].items():
        if item["decision"] != "一致":
            row["issues"].append(issue(f"{k} 不一致。{item['reason']}"))


def checked_review(blob, trusted, issues):
    if blob is None:
        return {}
    if not trusted:
        issues.append(issue("未独立取得意见指纹，不能使用此表", 2))
        return {}
    if sha(blob) != trusted.lower():
        issues.append(issue("意见文件与外部指纹不同"))
        return {}
    try:
        notes = decode(blob)["claims"]
        require(isinstance(notes, dict), "意见须按编号提供")
        return notes
    except (Rejected, ValueError, KeyError, TypeError) as exc:
        issues.append(issue(f"独立意见文件无效 {exc}"))
        return {}


def model_binding(claim, spec, linked, execution):
    """只有事前绑定同一契约且完整覆盖的性质反例，才可限定在受影响的结论。"""
    pin = claim.get("model_contract_sha256")
    if claim["kind"] == "math" or not (pin or linked):
        return None, []
    if linked is None:
        return "缺少事前指定的模型核对报告", [issue("须提供已登记契约对应的 --model-report", 2)]
    ids = {d["claim"] for d in linked["requires"]}
    bound = {c["id"] for c in spec["claims"] if c.get("model_contract_sha256") == pin}
    if pin:
        if execution["timing"] != "预定判据" or pin != linked["contract"]:
            return "契约不符", [issue("模型契约未在本轮实验前登记，或摘要不一致")]
        if claim["id"] not in ids or not ids <= bound:
            return "依赖不完整", [issue("性质依赖与事前绑定此契约的结论编号不符")]
        if spec["experiment"]["dtypes"] != [linked["scope"]["dtype"]]:
            return "精度范围不符", [issue("模型核对只覆盖一种精度，请按登记精度分别实验", 2)]
    if linked["level"] == "有限测试暂未发现差异":
        return ("本项登记性质在有限样本上未发现违反" if pin else "补充模型报告，未事前绑定单项性质"), []
    if (pin and linked["counterexamples"] and not linked["changes"] and not linked["gaps"]
            and all(c.get("claim") in ids and c["node"].startswith("property/") for c in linked["counterexamples"])):
        if claim["id"] not in linked["blocked_claims"]:
            return "本项登记性质在有限样本上未发现违反，其他项有反例，整体核对未通过", []
        return "本项有反例", [issue("本项所需模型性质存在反例")]
    return linked["level"], [issue("关联模型核对未通过，" + linked["level"] + "。详见分项对照和反例。")]


def evaluate(spec, sub, blob=None, trusted=None, *, receipt_sha256=None, model=None):
    review.identity(sub)  # 拒绝非有限 JSON 数字。
    require(isinstance(sub, dict) and isinstance(sub.get("text"), str) and isinstance(sub.get("answers"), list),
            "须提供完整正文 text 和逐条回答 answers")
    for key in ("frame", "proofs", "conditions", "experiment"):
        require(isinstance(sub.get(key, {}), dict), f"{key} 须为对象")
    require(isinstance(sub.get("conditions", {}).get("site", {}), dict), "conditions.site 须为对象")
    require(isinstance(sub.get("conjectures", []), list) and
            all(isinstance(g, dict) and type(g.get("line")) is int and isinstance(g.get("quote"), str)
                for g in sub.get("conjectures", [])), "另列猜想须提供行号和原句")
    version = review.identity(spec)
    execution, result = None, None
    if any(c["kind"] != "math" for c in spec["claims"]):
        try:
            execution, result = replay(spec, sub.get("experiment"), receipt_sha256)
        except BAD_RECORD as exc:
            execution = dict(status="记录无效", source=sub.get("experiment"), paths={}, issues=[problem(exc)],
                             recomputed=False)
    else:
        require(receipt_sha256 is None, "纯数学项不使用实验收据指纹")
    if result and execution["timing"] == "预定判据":
        q = execution["question"]
        path = RUNS / "claims/specs" / (version + ".json")
        if path.exists():
            require(load(path) == dict(spec=spec, original=q), "本地原题登记与执行时清单不符")
    else:
        q = registered(spec)
        if result and review.identity(q) != review.identity(execution["question"]):
            execution["issues"].append(issue("原题与实验计划所列题意不符"))
    ids = [c["id"] for c in spec["claims"]]
    lines, by_id, extras, issues = paragraphs(sub, ids)
    notes = checked_review(blob, trusted, issues)
    common, model_issues = [], []
    other = sub.keys() - {"spec_sha256", "text", "frame", "proof_origin", "answers", "conjectures",
                          "execution", "experiment", "conditions", "proofs"}
    if other:
        common.append(issue(f"存在未绑定的回答字段 {sorted(other)}"))
    compare(common, "原题版本", version, sub.get("spec_sha256"))
    for k, label in (("domain", "定义域"), ("quantifiers", "量词"), ("premises", "必要前提")):
        compare(common, label, q[k], sub.get("frame", {}).get(k))
    refs = sub.get("proofs", {})
    for name in refs.keys() - q["bindings"].keys():
        common.append(issue(f"原题未绑定的课题 {name}"))
    records, errors = proofs(q, refs, execution)
    if execution is not None:
        conditions = sub.get("conditions", {})
        scoring = conditions.get("site", {}).get("scoring")
        if scoring and scoring != spec["experiment"]["site"]["scoring"]:
            model_issues.append(issue(f"{scoring} 打分与登记条件不符，不能套用本组判据"))
        for k, v in spec["experiment"].items():
            compare(model_issues, f"实测范围 {k}", v, conditions.get(k))
        for k in conditions.keys() - spec["experiment"].keys():
            model_issues.append(issue(f"未登记的实测条件 {k}"))
        if result:
            for name, actual in result["proofs"].items():
                if name not in records:
                    model_issues.append(errors.get(name, issue(f"缺少实验所引 {name} 证明", 2)))
                elif records[name]["receipt_sha256"] != actual["receipt_sha256"]:
                    model_issues.append(issue(f"{name} 跨轮引用。实验用 {actual['report']}，审题用 {records[name]['report']}"))
    elif sub.get("experiment") or sub.get("conditions"):
        common.append(issue("纯数学报告混入未登记实验"))
    if execution is not None:
        if "execution" not in sub:
            model_issues.append(issue("缺少实验来源标记，须注明复算旧记录", 2))
        elif sub["execution"] != "复算旧记录":
            model_issues.append(issue("此入口只复算旧记录，不能声称本轮重跑原模型"))
    if any(c["goals"] for c in spec["claims"]):
        if "proof_origin" not in sub:
            common.append(issue("缺少证明来源标记，须注明指定正式存档", 2))
        elif sub["proof_origin"] != "指定正式存档":
            common.append(issue("只核对指定正式存档，不能声称本次汇总重新运行了证明"))
    if notes.keys() - set(ids):
        issues.append(issue("独立意见含未知编号"))
    # 独立意见固定材料本身。每台机器另行核实外部收据，缺失时仍不能引用。
    material_execution = execution and {k: v for k, v in execution.items() if k not in ("receipt_trust", "issues")}
    context = dict(original=q, spec=spec, submission=sub, proofs=records, proof_errors=errors,
                   execution=material_execution, unbound=extras)
    research = research_report.bridge_evidence(execution, result)
    linked = research_report.model_report(*model, execution) if model else None
    if linked:
        context["model"] = linked
    packet = dict(context=context, claims={})
    blank = dict(claims={})
    rows = []
    for c in spec["claims"]:
        key = c["id"]
        binding, problems = model_binding(c, spec, linked, execution)
        try:
            row = judge(c, by_id.get(key, []), lines, records, errors, execution, result, common, model_issues + problems)
        except (TypeError, KeyError, ValueError, AttributeError) as exc:
            row = dict(id=key, question=c["question"], kind=c["kind"], scope=c["scope"], quote=None, line=None,
                       coverage="提交格式错误", issues=[issue(f"回答字段无效 {exc}")], formulas={}, steps=[],
                       proof="待核实", execution="待核实", metrics={}, prediction="待核实", generated=[])
        if binding:
            row["model_link"] = binding
        checked = {k: v for k, v in row.items() if k != "issues"}
        row["inferences"], restrictions = research_report.guard(c, row)
        row["issues"].extend(issue(why, 2) for why in restrictions)
        evidence_issues = row["issues"].copy()
        packet["claims"][key] = checked
        material = dict(context=context, claim=checked)
        fields = review_fields(c)
        fields.extend(f"原句第{i}项文字推论" for i, item in enumerate(row.get("text_checks", []), 1)
                      if item.get("manual"))
        blank["claims"][key] = dict(packet_sha256=review.identity(material), reviewer="",
                                     decisions={k: dict(decision="", reason="") for k in fields})
        note = notes.get(key)
        if note is not None and not isinstance(note, dict):
            row["issues"].append(issue("独立意见结构无效"))
            note = None
        adjudicate(row, material, fields, note)
        row["packet_sha256"] = blank["claims"][key]["packet_sha256"]
        row["citable"] = not issues and not row["issues"]
        if row["citable"]:
            row["verdict"] = "已核对，可按范围引用"
        elif execution and c["kind"] != "math" and not execution["recomputed"]:
            row["verdict"] = execution["status"] + "，未完成复算"
        elif execution and (c["kind"] != "math" or execution.get("proof_copies")) and any(
                x["code"] == 1 for x in execution["issues"]):
            row["verdict"] = "实验收据或引用不符"
        elif any(x["code"] == 1 for x in issues + row["issues"]):
            row["verdict"] = "结论与证据不符" if any(x["code"] == 1 for x in evidence_issues) else "审查材料不符"
        elif evidence_issues or issues:
            row["verdict"] = "证据不足或覆盖不全"
        else:
            row["verdict"] = "待独立复核"
        rows.append(row)
    all_issues = issues + [r for row in rows for r in row["issues"]]
    code = 1 if any(x["code"] == 1 for x in all_issues) else 2 if all_issues else 0
    skipped = ["本次未运行 Lean、原模型、独立分析脚本或训练。已核对的证据均来自指定存档。"]
    if not execution:
        skipped.append("纯数学报告，模型检查不适用。")
    if any(r["review"] == "待独立复核" for r in rows):
        skipped.append("尚有中文题意、文字推导或原句未经独立确认。")
    summary = dict(exit=code, research=research, model=linked, spec_sha256=version, original=q, claims=rows, issues=issues, unbound=extras,
                   conjectures=sub.get("conjectures", []), execution=execution, skipped=skipped,
                   review_sha256=sha(blob) if blob is not None else None, trusted_sha256=trusted)
    return summary, packet, blank


def report(dest, spec, sub, blob=None, trusted=None, *, pending_exit=2, receipt_sha256=None, model=None):
    dest.mkdir(parents=True)
    write_json(dest / "spec.json", spec)
    write_json(dest / "submission.json", sub)
    if blob is not None:
        (dest / "opinion.json").write_bytes(blob)
    try:
        summary, packet, blank = evaluate(spec, sub, blob, trusted, receipt_sha256=receipt_sha256, model=model)
        research_report.reports(dest, summary)
        write_json(dest / "packet.json", packet)
        write_json(dest / "blank.json", blank)
    except BAD_RECORD as exc:
        summary = dict(exit=1, issues=[issue(f"无法读取原题或回答 {exc}")], claims=[],
                       skipped=["输入无效，未通过核验。"])
    if summary["exit"] == 2:
        summary["exit"] = pending_exit
    summary["external_receipt_sha256"] = receipt_sha256
    write_json(dest / "result.json", summary)
    (dest / "报告.md").write_text(markdown(summary, dest), encoding="utf-8")
    return summary["exit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register", action="store_true", help="在接收回答前固定清单")
    group.add_argument("--submission", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--trusted-sha256")
    args = parser.parse_args()
    if args.trusted_sha256 and not args.review or args.register and args.review:
        parser.error("审查意见须与回答同时提供")
    try:
        spec = load(args.spec)
        if args.register:
            registered(spec, create=True)
            print("清单已固定，研究者仍须核对原文拆分", review.identity(spec))
            return 0
        dest = RUNS / "claims" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        code = report(dest, spec, load(args.submission), args.review.read_bytes() if args.review else None,
                      args.trusted_sha256)
        print("逐条报告", dest / "报告.md", "退出码", code)
        return code
    except BAD_RECORD as exc:
        print("输入或存档错误", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
