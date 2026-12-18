"""只用 result.json 的判定生成报告，引用原话时保留原行号。"""
from os.path import relpath
from pathlib import Path
from verify import ROOT, literal


def markdown(result, dest):
    root = Path(relpath(ROOT, dest)).as_posix()
    rows = result["claims"]
    counts = sum(r["citable"] for r in rows)
    labels = {0: "逐条核验通过", 1: "存在不符或损坏", 2: "仍有未覆盖或待核实项", 4: "仍有未覆盖或待核实项"}
    out = ["# " + labels[result["exit"]], "",
           f"退出码 {result['exit']}。{len(rows)} 项中 {counts} 项可引用。"
           "单项通过不认可其他句子或整段推论。", "",
           "[机器判定](result.json) · [完整回答](submission.json) · [原始清单](spec.json)", ""]
    if rows:
        links = "[实际公式、定义与逐项材料](packet.json) · [空白审查表](blank.json)"
        if result["review_sha256"]:
            links += " · [所交意见，效力见逐项判定](opinion.json)"
        out += [links, "", "## 每条结论的证据和边界", ""]
        for i, r in enumerate(rows + result.get("conjectures", []), 1):
            key = r.get("id", "另列猜想")
            out.append(f"- [{literal(key)}](claim-{i:03d}.md) · [JSON](claim-{i:03d}.json)")
        if result.get("research"):
            out += ["", "因果机制尚不可识别。逐题读数、竞争解释和区分实验见各项报告。", ""]
    out.extend("- " + literal(item["reason"]) for item in result["issues"])
    out += ["", "## 未覆盖、待核实与不可引用", ""]
    for r in rows:
        if r["citable"]:
            continue
        reasons = "。".join(literal(i["reason"]) for i in r["issues"])
        out += [f"- **{literal(r['id'])}**　{r['coverage']}。{reasons}"]
    if counts == len(rows) and rows:
        out += ["无。"]
    out += ["", "## 可引用原句", ""]
    for r in rows:
        if r["citable"]:
            out += [f"- **{literal(r['id'])}**　第 {r['line']} 行　{literal(r['quote'])}"]
    if not counts:
        out += ["暂无。下方保留能独立核实的公式和读数。"]
    if rows:
        q = result["original"]
        out += ["", "## 原问题与前提", "", literal(q["question"]), "", literal(q["domain"]), "",
                literal(q["quantifiers"]), ""]
        out += [f"- P{i}　{literal(p)}" for i, p in enumerate(q["premises"], 1)]
        out += ["", literal(q["conclusion"]), ""]
    execution = result.get("execution")
    if execution:
        out += ["## 模型证据", "", execution["status"] + "。仅在指定输入和干预范围内解释。", ""]
        if execution.get("recomputed"):
            out += [f"已从逐题输出复算。{execution['receipt_trust']}。当前环境未检查。"
                    "未重新加载权重或执行模型。快捷入口可按记录补全结构化字段，原句另行核对。", "", f"收据 SHA256　`{execution['receipt_sha256']}`", ""]
        else:
            out += ["**尚未完成逐题复算。** 不能据退出码推断读数正确。", ""]
        if "conditions" in execution:
            e = execution["conditions"]
            site = e["site"]
            out += [f"{execution['timing']}。{e['device']}，模型 {e['model']['name']}，"
                    f"{site['layer']} 头 {site['head']}，查询 {site['query']}，键 {site['target']}，"
                    f"指定份额 {site['required']}。样本及输入指纹见计划。", ""]
        out += [" · ".join(f"[{key}]({root}/{path})" for key, path in execution["paths"].items()), ""]
        for name, rec in execution.get("proofs", {}).items():
            target = rec["report"]
            if execution.get("proof_copies"):
                target = execution["source"]["directory"] + f"/proofs/{name}/报告.md"
            out += [f"- [{name} 实验实际引用]({root}/{target})　`{rec['receipt_sha256']}`"]
    for r in rows:
        out += ["", f"## {literal(r['id'])}　{literal(r['question'])}", "",
                f"**{r['verdict']}**　{r['proof']}。实验为{r['execution']}。{r['review']}。", "", literal(r["scope"]), ""]
        if "model_link" in r:
            out += ["模型核对　" + literal(r["model_link"]), ""]
        if isinstance(r["quote"], str):
            out += [f"提交第 {r['line']} 行　{literal(r['quote'])}", ""]
        if "opinion" in r:
            note = r["opinion"]
            out += ["审查者（自报）　" + literal(note["reviewer"]), ""]
            for field, item in note["decisions"].items():
                out.append(f"- {literal(field)}　{item['decision']}。{literal(item['reason'])}")
            out.append("")
        if r.get("autofill"):
            fields = {"values": "结构化读数", "prediction": "预测是否获支持"}
            out += ["按记录自动填写了" + "、".join(fields[k] for k in r["autofill"]) + "。请另行核对原句。", ""]
        if r.get("text_checks"):
            out += [f"原句核对　**{r['text_status']}**", "",
                    "| 原句中的读数或表述 | 对应项 | 本轮依据或待核对原因 | 判定 |", "|---|---|---|---|"]
            for item in r["text_checks"]:
                outcome = {True: "一致", False: "与证据冲突", None: "尚未核对"}[item["match"]]
                fields = (item["reported"], item["field"], item["expected"], outcome)
                out.append("| " + " | ".join(literal(str(v)).replace("|", "&#124;") for v in fields) + " |")
            out.append("")
        if r.get("text_scope"):
            out += [r["text_scope"], ""]
        for ref, proof in r["formulas"].items():
            out += [f"- [{ref}]({root}/{proof['report']})　" +
                    " · ".join(f"[{p.split('/')[-1]}]({root}/{p})" for p in proof["definitions"]),
                    "", "    " + proof["statement"].replace("\n", "\n    "), ""]
            out += ["展开的运算符和类型实例", "",
                    "    " + (proof.get("explicit") or "旧记录未提供").replace("\n", "\n    "), ""]
            for path, hits in proof["upstream"].items():
                out += [f"上游定义位置　[{path.split('/')[-1]}]({root}/{path}) 第 {'、'.join(hits)} 行。", ""]
        for step in r["steps"]:
            target = step["expected"]["target"]
            status = "需检查" if step["issues"] else "已核对引用"
            out.append(f"- 第 {step['step']} 步　{literal(target)}。{status}。")
        if "criterion" in r:
            p = r["criterion"]
            out += ["", f"清单判据为 `{p['metric']} {p['op']} {p['value']}`，容差 {p['atol']}。", ""]
        if r["generated"]:
            out += ["按原始记录复算的观察", ""]
            for (dtype, pred), sentence in zip(r["prediction"].items(), r["generated"]):
                out.append(f"- {literal(sentence)}判据结果为{pred}。")
    if result.get("conjectures"):
        out += ["", "## 另列猜想，未经核实", ""]
        out.extend(f"- 第 {g['line']} 行　{literal(g['quote'])}" for g in result["conjectures"])
    out += ["", "## 未执行的检查与限制", "", *("- " + s for s in result["skipped"]),
            "- 本地指纹不能认证审查者身份。未提交的文字、未见数据、GPU 和整网浮点误差不在核验范围。", ""]
    return "\n".join(out)
