"""跨设备对照。阈值从实验计划读取，任何关键判断变化都单独报告。"""
from datetime import datetime

from verify import RUNS, load, sha, write_json
from .diagnose import TOLERANCE, check, choice, correct
from .evidence import digest, seal
from .history import replay


def difference(x, y):
    if isinstance(x, list):
        check(isinstance(y, list) and len(x) == len(y), "张量长度不同")
        return max((difference(a, b) for a, b in zip(x, y)), default=0)
    return abs(x - y)


def decisions(row, detail, site):
    outputs = [a["logit"] for a in (row, row["promote"], row["erase"])]
    return dict(choices=[choice(x) for x in outputs], correct=[correct(x, row["label"]) for x in outputs],
                reached=detail["weight"] >= site["required"], sufficient=detail["gap_sufficient"],
                diagnosis=detail["diagnosis"])


def paired(a, b, da, db, site):
    check(all(a.get(k) == b.get(k) for k in ("id", "label", "visible", "input_ids")), "样本、掩码或标签不同")
    errors = {key: difference(a[key], b[key]) for key in
              ("logit", "weights", "scores", "keys", "query_vector", "residual", "attention")}
    if "context_atol" in site:
        errors["context_abs_error"] = difference(a["context_abs_error"], b["context_abs_error"])
    arm_fields = ("logit", "weight", "delta_context")
    if site.get("intervention_check") == "projection-v1":
        check(a["length"] == b["length"], "真实序列长度不同")
        for key in ("values", "projected"):
            errors[key] = difference(a[key], b[key])
        arm_fields += ("distribution", "projected")
    for arm in ("promote", "erase"):
        for key in arm_fields:
            errors[f"{arm}.{key}"] = difference(a[arm][key], b[arm][key])
    left, right = decisions(a, da, site), decisions(b, db, site)
    return dict(id=a["id"], errors=errors, max_error=max(errors.values()), original=left, repeat=right,
                changed=[k for k in left if left[k] != right[k]])


def compare(left, right):
    pa, ra = replay(left, verbose=False)
    pb, rb = replay(right, verbose=False)
    check(pa.get("schema") == pb.get("schema") in (2, 3), "仅新版存档预先固定了复现标准")
    check(pa["origin_sha256"] != pb["origin_sha256"], "不能用同一轮存档充当独立复现")
    for key in ("inputs", "tensors", "model", "ids", "labels", "question", "dtypes", "site", "adapter", "comparison"):
        check(digest(pa[key]) == digest(pb[key]), f"实验条件不同，不能直接比较 {key}")
    ea, eb = pa["environment"], pb["environment"]
    check(ea["seed"] == eb["seed"], "随机种子不同")
    for plan in (pa, pb):
        check(plan["comparison"] == {d: TOLERANCE[d] for d in plan["dtypes"]}, "复现阈值与预定规则不符")
    check(digest(pa.get("claims_spec", {}).get("claims")) == digest(pb.get("claims_spec", {}).get("claims")),
          "研究主张或预定判据不同")
    changes = {k: [ea.get(k), eb.get(k)] for k in sorted(ea.keys() | eb.keys()) if ea.get(k) != eb.get(k)}
    result = dict(environments=[ea, eb], differences=changes, groups={},
                  receipts=[sha((p / "SHA256SUMS").read_bytes()) for p in (left, right)])
    lines = ["# 两次运行对照", "", f"原记录 {left.name}，复测 {right.name}。", "",
             f"运行环境有差异的字段为 {', '.join(changes) or '无'}。", "",
             "核对每题三组输出、预测、答题结果、注意力数值和关键判断。只说明这两次运行。", ""]
    for dtype, tol in pa["comparison"].items():
        ga, gb = ra["groups"][dtype], rb["groups"][dtype]
        a, b = (load(p / f"raw-{dtype}.json")["rows"] for p in (left, right))
        rows = [paired(x, y, dx, dy, pa["site"]) for x, y, dx, dy in
                zip(a, b, ga["details"], gb["details"], strict=True)]
        diff = max(row["max_error"] for row in rows)
        mismatches = [r["id"] for r in rows if r["changed"]]
        predictions = {}
        if "claims_spec" in pa:
            from tools.claim_judge import observations, predict
            for c in pa["claims_spec"]["claims"]:
                if c["kind"] != "math":
                    predictions[c["id"]] = [predict(c["prediction"], observations(g), g["tolerance"]) for g in (ga, gb)]
        stable = all(x == y and "待核实" not in x for x, y in predictions.values())
        ok = diff <= tol and not mismatches and stable
        result["groups"][dtype] = dict(rows=rows, atol=tol, predictions=predictions, passed=ok,
                                       max_error=diff, changed=mismatches)
        worst = max(rows, key=lambda row: row["max_error"])
        field = max(worst["errors"], key=worst["errors"].get)
        verdict = ("预登记判据稳定" if stable else "预登记判据有变化或临界") if predictions else "未预登记主张"
        lines.append(f"- {dtype} 最大绝对差 {diff:.10g}，事前容差 {tol:g}，判断改变的样本 {mismatches}，"
                     f"{verdict}。{'符合标准' if ok else '未通过'}。" +
                     (f"最大差异在样本 {worst['id']} 的 {field}。" if diff else ""))
    result["passed"] = all(g["passed"] for g in result["groups"].values())
    folder = RUNS / "compare" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    write_json(folder / "result.json", result)
    (folder / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (folder / "SHA256SUMS").write_bytes(seal(folder))
    print("\n".join(lines), folder / "报告.md", sep="\n")
    return 0 if result["passed"] else 1
