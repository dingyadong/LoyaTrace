"""比较登记字段和能定位的原句读数，推理和语义仍须独立核对。"""
from tools.claim_text import inspect_quote, multiple_sentences
from tools.claim_evidence import issue, proof_check
from tools.claim_spec import check_count_tolerance, number
from tools.review import identity

NA = "不适用"


def compare(issues, label, expected, actual):
    if actual is None:
        issues.append(issue(f"缺少{label}，期望 {expected}", 2))
    elif identity(expected) != identity(actual):
        issues.append(issue(f"{label}不符，期望 {expected}，实际 {actual}"))


def paragraphs(sub, ids):
    lines = sub["text"].splitlines()
    used, by_id, issues = {}, {}, []
    for i, a in enumerate(sub["answers"], 1):
        if not isinstance(a, dict) or not isinstance(a.get("id"), str):
            issues.append(issue(f"第 {i} 个回答缺少有效编号"))
            continue
        key = a["id"]
        if key not in ids:
            issues.append(issue(f"未知编号 {key}"))
        by_id.setdefault(key, []).append(a)
    for entry in sub["answers"] + sub.get("conjectures", []):
        if not isinstance(entry, dict):
            continue
        line = entry.get("line")
        if type(line) is not int or not 1 <= line <= len(lines):
            issues.append(issue(f"正文位置无效 {line}"))
            continue
        if line in used:
            issues.append(issue(f"第 {line} 行重复绑定"))
        if entry.get("quote") == lines[line-1] and lines[line-1].strip():
            used[line] = entry.get("id", "另列猜想")
        else:
            issues.append(issue(f"第 {line} 行引用与正文不符"))
    extra = []
    for i, text in enumerate(lines, 1):
        if text.strip() and i not in used:
            extra.append(dict(line=i, text=text))
            issues.append(issue(f"第 {i} 行未绑定依据，原文为「{text}」"))
    return lines, by_id, extra, issues


def derivation(c, a, issues):
    expected, actual = c["steps"], a.get("steps", [])
    checked = []
    for i, want in enumerate(expected, 1):
        row = actual[i-1] if i <= len(actual) else {}
        errors = []
        if not row.get("uses"):
            errors.append(issue(f"第 {i} 步缺少依据，需 {want['uses']}", 2))
        else:
            compare(errors, f"第 {i} 步依据", want["uses"], row["uses"])
        compare(errors, f"第 {i} 步结论", want["target"], row.get("target"))
        if not isinstance(row.get("argument"), str) or not row["argument"].strip():
            errors.append(issue(f"第 {i} 步缺少推导文字", 2))
        checked.append(dict(step=i, expected=want, actual=row, issues=errors))
        issues.extend(errors)
    if len(actual) > len(expected):
        issues.append(issue(f"有未绑定的额外推导，自第 {len(expected)+1} 步起"))
    return checked


def observations(group):
    values = {arm + "." + k: v for arm, o in group["outcomes"].items() for k, v in o.items()}
    rows = group["details"]
    values["bounds.max_weight"] = max(r["weight"] for r in rows)
    values["bounds.min_weight"] = min(r["weight"] for r in rows)
    values["bounds.min_lower"] = min(r["lower"] for r in rows)
    if all(r["ceiling"] is not None for r in rows):
        values["bounds.max_ceiling"] = max(r["ceiling"] for r in rows)
    return values


def predict(rule, values, tol):
    check_count_tolerance(rule)
    left = values[rule["metric"]]
    right = rule["value"] if number(rule["value"]) else values[rule["value"]]
    d, eps = left - right, rule["atol"]
    if (rule["metric"].startswith("bounds.") or str(rule["value"]).startswith("bounds.")) and abs(d) <= tol + eps:
        return "数值临界，待核实"
    ok = {"<": d < -eps, ">": d > eps, "=": abs(d) <= eps,
          "<=": d <= eps, ">=": d >= -eps}[rule["op"]]
    return "获支持" if ok else "未获支持"


def numeric(c, a, execution, result, issues):
    values, predictions, sentences = {}, {}, []
    if not result:
        return values, predictions, sentences
    for dtype, group in result["groups"].items():
        observed = observations(group)
        reported = a.get("values", {}).get(dtype, {})
        differences = values[dtype] = {}
        for k, tol in c["metrics"].items():
            if k not in observed:
                issues.append(issue(f"{dtype} 打分条件不适用，不能使用 {k}"))
                continue
            got, expected = reported.get(k), observed[k]
            delta = got - expected if number(got) else None
            differences[k] = dict(recomputed=expected, reported=got, delta=delta, atol=tol)
            if got is None:
                issues.append(issue(f"{dtype} 缺 {k}，复算 {expected}", 2))
            elif delta is None or abs(delta) > tol:
                issues.append(issue(f"{dtype} {k} 报 {got}，复算 {expected}，差 {delta}，容差 {tol}"))
        for k in reported.keys() - c["metrics"].keys():
            issues.append(issue(f"{dtype} 额外指标 {k} 未在本项登记"))
        if differences.keys() != c["metrics"].keys():
            continue
        prediction = ("事后观察" if execution["timing"] == "事后观察" else
                      predict(c["prediction"], observed, group["tolerance"]))
        predictions[dtype] = prediction
        if "待核实" in prediction:
            issues.append(issue(f"{dtype} {prediction}", 2))
        compare(issues, f"{dtype} 预测结果", prediction, a.get("prediction", {}).get(dtype))
        facts = "，".join(f"{k} 为 {v['recomputed']:.12g}" for k, v in differences.items())
        sentences.append(f"{dtype} 共 {len(group['details'])} 题，{facts}。")
    for field in ("values", "prediction"):
        for dtype in a.get(field, {}).keys() - result["groups"].keys():
            issues.append(issue(f"未测精度 {dtype} 出现在 {field}"))
    return values, predictions, sentences


def judge(c, answers, lines, records, errors, execution, result, common, model_issues):
    key = c["id"]
    issues = list(common)
    row = dict(id=key, question=c["question"], kind=c["kind"], scope=c["scope"],
               coverage="已提交" if answers else "未覆盖", issues=issues, steps=[], quote=None, line=None,
               execution=NA, prediction=NA, metrics=NA, proof=NA, formulas={}, generated=[])
    if not answers:
        issues.append(issue(f"{key} 未覆盖", 2))
    if len(answers) > 1:
        issues.append(issue(f"重复编号 {key}"))
    a = answers[0] if answers else {}
    if answers:
        other = a.keys() - {"id", "line", "quote", "scope", "goals", "kind", "steps", "values", "prediction", "autofill"}
        if other:
            issues.append(issue(f"本项含未登记的额外字段 {sorted(other)}"))
        if "autofill" in a:
            if c["kind"] == "math" or not isinstance(a["autofill"], list) or not all(
                    k in ("values", "prediction") for k in a["autofill"]):
                issues.append(issue("自动填写标记无效"))
            else:
                row["autofill"] = a["autofill"]
        line, quote = a.get("line"), a.get("quote")
        row.update(line=line, quote=quote, submitted_scope=a.get("scope"))
        if type(line) is not int or not 1 <= line <= len(lines) or not quote or quote != lines[line-1]:
            issues.append(issue(f"第 {line} 行原句和位置不符"))
        elif multiple_sentences(quote):
            issues.append(issue(f"第 {line} 行含未拆分的额外推论，请逐句绑定"))
        for field, label in (("scope", "适用范围"), ("goals", "目标命题"), ("kind", "证据类型")):
            compare(issues, label, c[field], a.get(field))
        row["steps"] = derivation(c, a, issues)
    if c["kind"] != "experiment":
        formulas, proof_issues = proof_check(c, records, errors)
        row["formulas"] = formulas
        row["proof"] = ("目标公式已证（指定正式存档）" if len(formulas) == len(c["goals"])
                        else "正式证明待核实")
        issues.extend(proof_issues)
    if c["kind"] == "math" and execution and execution.get("proof_copies"):
        issues.extend(execution["issues"])
    if c["kind"] != "math":
        row.update(execution=execution["status"], criterion=c["prediction"], prediction="待核实", metrics={})
        issues.extend(model_issues + execution["issues"])
        if result and c["kind"] == "joint":
            if execution["timing"] != "预定判据":
                issues.append(issue("联合预测没有同版本的事前判据，只能作事后观察", 2))
            for ref in c["goals"]:
                name, goal = ref.split(".Goal.")
                if goal not in result["proofs"].get(name, {}).get("statements", {}):
                    issues.append(issue(f"{ref} 不在本次实验适用的目标清单中"))
        if answers:
            vals, preds, text = numeric(c, a, execution, result, issues)
            row.update(metrics=vals, prediction=preds or "待核实", generated=text)
            if result and isinstance(row["quote"], str):
                values = {dtype: observations(g) for dtype, g in result["groups"].items()}
                checks, conflicts = inspect_quote(row["quote"], values, execution["conditions"])
                for step in row["steps"]:
                    text = step["actual"].get("argument")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    items, problems = inspect_quote(text, values, execution["conditions"])
                    step["text_checks"] = items
                    for err in problems:
                        fault = issue(f"第 {step['step']} 步推导 {err['reason']}", err["code"])
                        step["issues"].append(fault)
                        conflicts.append(fault)
                # 自动填入的结构化答案不能代替原句。只识别出设备等条件时仍缺实测结论。
                measured = {item["metric"] for item in checks if "metric" in item}
                relevant = set(c["metrics"])
                for arm in ("baseline", "promote", "erase"):
                    pair = {arm + ".correct", arm + ".accuracy"}
                    if pair & relevant:
                        relevant.update(pair)
                        if arm != "erase":
                            relevant.add("direction")
                compared = {c["prediction"]["metric"], c["prediction"]["value"]}
                groups = {k.split(".")[0] for k in compared if isinstance(k, str)
                          and k.endswith((".correct", ".accuracy"))}
                read = {k.split(".")[0] for k in measured if k.endswith((".correct", ".accuracy"))}
                if "values" in row.get("autofill", []) and len(groups) == 2 and not groups <= read and not (
                        groups == {"baseline", "promote"} and "direction" in measured):
                    reason = "缺少比较双方的读数或变化方向，不能用自动填表补足原句"
                    checks.append(dict(field="尚未核对", reported=row["quote"], expected=reason, match=None))
                    conflicts.append(issue(reason, 2))
                elif not measured & relevant:
                    reason = "没有识别出实验读数或变化方向，请写明组别和指标"
                    checks.append(dict(field="尚未核对", reported=row["quote"], expected=reason, match=None))
                    conflicts.append(issue(reason, 2))
                row["text_checks"] = checks
                row["text_status"] = ("与证据冲突" if any(x["code"] == 1 for x in conflicts) else
                                      "尚未核对完整" if conflicts or any(x["match"] is None for x in checks)
                                      else "已识别项一致")
                row["text_scope"] = "只核对本轮记录。未识别读数需澄清，文字推论和题意仍须独立审查。"
                issues.extend(conflicts)
    elif "values" in a or "prediction" in a:
        issues.append(issue("纯数学项混入未登记的实验陈述"))
    return row
