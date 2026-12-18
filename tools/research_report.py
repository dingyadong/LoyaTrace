"""把一条结论和它实际具备的证据放在一起。没有收据或模型对应关系时保留未知。"""
import json
import re

from pytorch_bridge.diagnose import correct
from pytorch_bridge.evidence import checked_archive
from .causal import INFERENCE, KINDS, UNIDENTIFIED, distinguish, inference, next_experiment, paired
from .claim_text import overreach
from verify import ROOT, literal, load, require, sha, write_json

FIELDS = ("原始研究问题", "实际形式化命题", "前提与假设", "模型一致性", "数学证明", "实验记录与复算",
          "可复现性", "因果识别", "竞争假设", "反例与反驳", "适用范围", "尚未解决的问题", "下一项实验", "最强结论")


def save(dest, number, key, kind, text, items):
    require(len(items) == len(FIELDS), "研究报告缺项")
    name = f"claim-{number:03d}"
    summary = dict(id=key, kind=kind, quote=text, sections=dict(zip(FIELDS, items)))
    write_json(dest / (name + ".json"), summary)
    lines = [f"# {literal(key)}　{kind}", literal(str(text or "未提交原句")), f"[机器记录]({name}.json)"]
    for i, (title, value) in enumerate(summary["sections"].items(), 1):
        lines.append(f"## {i}. {title}")
        if isinstance(value, str):
            lines.append(literal(value))
        else:
            lines.append("\n".join("    " + s for s in json.dumps(value, ensure_ascii=False, indent=2).splitlines()))
    (dest / (name + ".md")).write_text("\n\n".join(lines) + "\n", encoding="utf8")


def challenge_reports(dest, plan, result):
    audit = result["competition"]
    for i, c in enumerate(result["claims"], 1):
        save(dest, i, c["id"], c["kind_label"], c["text"], [
            plan["question"], "无 Lean 命题。候选结构方程为有限构造。", plan["assumptions"] + audit["assumptions"],
            "未绑定模型", "未运行", dict(source="手填，未核验执行", counts=result["counts"]),
            "仅可重算所给表，未独立重复训练",
            dict(status=UNIDENTIFIED, reason=audit["reason"], identification=c["identification"],
                 total_effect=result["adjustment"],
                 evidence=audit["evidence"], missing=result["design_issues"]),
            dict(paths=list(dict.fromkeys(x for s in audit["compatible"] for x in s)),
                 combinations=len(audit["compatible"]), equation=audit["equations"], limits=audit["caution"]),
            dict(objections=c["objections"], witness=audit["witness"], text_checks=c["text_checks"]),
            dict(requested=c["scope"], observed=plan["design"], exceeded=c["out_of_scope"]),
            result["design_issues"] + c["pending"] + ["理想阻断的排他性缺验证，查阅 result.json 的全部候选和预测"],
            next_experiment(audit), c["strongest"]])


def bridge_evidence(execution, result):
    """只读取通过收据复核的逐题数据，并检查再次读取期间的完整性。"""
    if not result or execution["issues"] or not execution["recomputed"]:
        return {}
    folder = ROOT / execution["source"]["directory"]
    pairs, counter, combined, ids = {}, [], {k: [] for k in ("baseline", "promote", "erase")}, []
    for dtype, group in result["groups"].items():
        rows = load(folder / f"raw-{dtype}.json")["rows"]
        arms = {key: [int(correct((r if key == "baseline" else r[key])["logit"], r["label"])) for r in rows]
                for key in combined}
        pairs[dtype] = paired(arms["baseline"], arms["promote"])
        for arm in arms:
            require(sum(arms[arm]) == group["outcomes"][arm]["correct"], "配对读数与复算总数不符")
            combined[arm].extend(arms[arm])
        for i, r in enumerate(rows):
            ids.append([dtype, r["id"]])
            if arms["baseline"][i] != arms["promote"][i]:
                counter.append(dict(id=r["id"], dtype=dtype, before=arms["baseline"][i], after=arms["promote"][i]))
    checked_archive(folder)
    require(sha((folder / "SHA256SUMS").read_bytes()) == execution["receipt_sha256"], "因果审查期间实验存档改变")
    contest = distinguish(combined, [], catalog=INFERENCE)
    return dict(pairs=pairs, flips=counter, order=ids, competition=contest,
                design=["同一计划、权重、样本顺序和标签。只干预推理期的指定位置。",
                        "一个执行种子，各精度共用题目，不能视为独立训练重复。未检验数据总体代表性。",
                        "无训练预算对照、机制选择性阻断和独立重复。构造只拟合三臂逐题正误，不解释全部内部张量。"])


def model_report(folder, expected, execution):
    require(execution and execution.get("recomputed") and not execution["issues"], "模型关联缺少已锚定的实验")
    from .model_replay import archive
    r, g = archive(folder, expected, execution)
    return dict(level=r["level"], scope=r["bridge"], contract=r["contract_sha256"], report=expected,
                breakdown=r.get("breakdown", {}), diagnostics=r.get("diagnostics"),
                lean=r["lean"], gaps=r["gaps"], changes=r["changes"], counterexamples=r["counterexamples"],
                limitations=r["limits"], assumptions=g["assumptions"], independent=g.get("math_spec"),
                requires=g.get("requires", []), blocked_claims=r.get("blocked_claims", []))


def guard(claim, row):
    """结构化要求优先，识别出的越界文字只能增加限制，绝不自动放行原句。"""
    default = "math" if claim["kind"] == "math" else "fact"
    requested = claim.get("inference", default)
    quotes = [row.get("quote")] + [s["actual"].get("argument") for s in row["steps"]]
    categories = {inference(t, default) for t in quotes} | {requested}
    problems = []
    if requested not in KINDS or (requested == "math") != (default == "math"):
        problems.append("推论类型与证据类别不一致")
    if claim["kind"] == "joint":
        categories.add("math")
    if default == "math" and requested == "math" and not any(
            re.search(r"实验|样本|模型|准确率|干预|训练|因果|causal|experiment|accuracy|model", t, re.I)
            for t in quotes if isinstance(t, str)):
        return ["math"], problems
    if default != "math":
        for text in quotes:
            if not isinstance(text, str):
                continue
            if re.search(r"(?:多次|多轮|多组种子)(?:重复)?实验|多个(?:随机)?种子|\bmultiple (?:seeds|runs)\b", text, re.I):
                problems.append("单份收据不能证明多轮独立实验可重复")
            if claim["kind"] == "experiment" and re.search(r"(?:已由|经过|得到|由)\s*Lean\s*(?:4\s*)?(?:证明|验证)", text, re.I):
                problems.append("本项只登记了实验，不能将实验读数当作 Lean 证明")
    if categories & {"causal", "mechanism"}:
        problems.append(UNIDENTIFIED + "。当前证据缺少能区分竞争解释的受控干预")
    if categories & {"association", "conjecture"}:
        problems.append("统计推断或猜想需要单独证据，不能作为已证事实引用")
    if default != "math" and any(overreach(t) for t in quotes if isinstance(t, str)):
        problems.append("原句推广到登记范围外或声称已证明实现等价")
    return sorted(categories), problems


def reports(dest, summary):
    execution = summary["execution"] or {}
    q, evidence = summary["original"], summary["research"]
    model = summary.get("model")
    for i, row in enumerate(summary["claims"], 1):
        math = row["kind"] == "math"
        obs = {} if math else evidence
        issues = [v["reason"] for v in summary["issues"] + row["issues"]]
        contest = obs.get("competition", {})
        strongest = []
        if row["formulas"]:
            strongest.append("指定存档内的公式成立，题意与应用范围另审。")
        if obs:
            strongest += [f"{d} 的 {v['n']} 题中，答对数由 {v['before']} 变为 {v['after']}。"
                          for d, v in obs["pairs"].items()]
        if row["citable"]:
            strongest.append("已独立核对范围内原句 " + row["quote"])
        mechanism = dict(status=UNIDENTIFIED, reason=contest.get("reason", "缺少执行依据"),
                         design=obs.get("design", []), assumptions=contest.get("assumptions", []))
        counter = dict(witness=contest.get("witness"), order=obs.get("order", []),
                       changes=obs.get("flips", []), conflicting=[v for v in row.get("text_checks", []) if v.get("match") is False])
        if model and not math:
            counter["model"] = model["counterexamples"]
        na = "纯数学项不适用"
        save(dest, i, row["id"], "、".join(KINDS.get(k, "未知") for k in row["inferences"]), row["quote"], [
            dict(original=q["question"], part=row["question"], opinion=row.get("opinion", row["review"])), row["formulas"] or "无已核实的目标公式",
            dict(domain=q["domain"], quantifiers=q["quantifiers"], premises=q["premises"], steps=row["steps"]),
            na if math else (dict(model, claim_status=row["model_link"]) if model else
                             row.get("model_link", "暂时无法验证。无与该收据绑定的模型核对材料。")),
            row["proof"], na if math else dict(status=row["execution"], receipt=execution.get("receipt_sha256"),
                         trust=execution.get("receipt_trust"), results=obs.get("pairs", {}), paths=execution.get("paths")),
            na if math else "只核对所列记录。未在此报告中独立重跑模型或训练。",
            na if math else mechanism, na if math else contest.get("experiments", "未取得可核对的读数"),
            counter, dict(claim=row["scope"], conditions=None if math else execution.get("conditions")),
            issues + ([] if math else obs.get("design", [])),
            "核对命题与原题，检查反例与前提实例" if math else
            (next_experiment(contest) if contest else "补充可重放的模型实验和外部收据"),
            strongest or ["证据不足"]])
    for j, c in enumerate(summary["conjectures"], 1):
        save(dest, len(summary["claims"]) + j, "猜想" + str(j), KINDS["conjecture"], c["quote"],
             [q["question"], "未绑定", q["premises"], "未知", "无", "无", "未检验", UNIDENTIFIED,
              "待建模", "未搜索", "未登记", "缺可核对命题", "预登记区分实验", "仅为猜想"])
