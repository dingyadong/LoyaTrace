"""只用标准库复核模型存档的读数、清单与聚合结果，不执行工厂或证明。"""
from math import isfinite

from .model_labels import expected_levels
from .review import identity
from verify import decode, load, require, sha

ATOL = {"torch.float64": 1e-9, "torch.float32": 5e-5, "torch.float16": .02, "torch.bfloat16": .12}
TRAIN_ATOL = {None: (2e-6, 1e-12), "bf16": (.02, 2e-7), "fp16": (.003, 2e-7)}


LAST_TOKEN = {"logits", "fp32/logits", "fp32/promote", "fp32/erase", "reference/promote", "reference/erase"}


def diagnostics(rows):
    first, pairs, changed = None, 0, []
    for row in rows:
        for c in row["checks"]:
            key = dict(case=row.get("case", row.get("step")), node=c["node"])
            if not c["match"] and first is None:
                first = key
            if "top1" in c:
                pairs += 1
                if c["top1"]["observed"] != c["top1"]["expected"]:
                    changed.append(dict(**key, **c["top1"]))
    return dict(first_failure=first, last_token_pairs=pairs, top1_changes=changed)


def breakdown(rows, decoder):
    """分开统计归档重放、同精度与跨精度对照，任何一项越线均不放行。"""
    counts = {}
    for row in rows:
        for c in row["checks"]:
            key = c["node"].split("/")[0]
            if key == "property":
                key = "结论所需性质"
            elif not decoder:
                key = "训练" if "step" in row else "前向"
            else:
                key = {"archive": "归档三臂", "fp32": "同精度前向与干预", "eager": "ATen 图回放",
                       "score_scale": "图中缩放与归一化轴", "normalizer": "图中权重公式",
                       "softmax_axis": "图中缩放与归一化轴"}.get(key, "fp64 前向与干预")
            group = counts.setdefault(key, dict(tested=0, failed=0, exact=0))
            group["tested"] += 1
            group["failed"] += int(not c["match"])
            group["exact"] += int(c.get("max_abs") == 0)
    return counts


def archive(folder, expected, execution=None):
    blob = (folder / "manifest.json").read_bytes()
    require(sha(blob) == expected, "模型核对清单与独立摘要不符")
    require(not folder.is_symlink(), "不接受符号链接报告目录")
    manifest = decode(blob)
    require(all(p.is_file() and not p.is_symlink() for p in folder.iterdir())
            and {p.name: sha(p.read_bytes()) for p in folder.iterdir() if p.name != "manifest.json"} == manifest,
            "模型核对材料有改动")

    def unchanged():
        require(sha((folder / "manifest.json").read_bytes()) == expected and
                all(sha((folder / k).read_bytes()) == v for k, v in manifest.items()), "复核期间存档改变")

    r = load(folder / "result.json")
    # 工厂、追踪或实验绑定中止时，只有失败原因。不能把缺失的读数当成空测试集。
    if "tests" not in r:
        require(execution is None, "中止记录无法绑定实验")
        require(set(r) - {"affected"} == {"level", "gaps", "rerun"} and r["level"] == "暂时无法验证"
                and isinstance(r["gaps"], list) and r["gaps"] and all(isinstance(x, str) and x.strip() for x in r["gaps"])
                and {"factory.py.txt", "报告.md"} <= manifest.keys(), "中止记录不完整或声称已验证")
        if "graph.json" in manifest:
            require(load(folder / "graph.json")["factory"] == manifest["factory.py.txt"], "工厂文件指纹不符")
        unchanged()
        return r, None
    g = load(folder / "graph.json")
    require(r.get("graph_sha256") == identity(g), "模型图摘要不符")
    if execution:
        require(r.get("bridge", {}).get("receipt") == execution["receipt_sha256"]
                and r["bridge"]["plan_sha256"] == execution["plan_sha256"], "模型核对对应另一轮实验")
    require(r["contract_sha256"] == manifest["contract.json"], "模型契约与清单不符")
    if not r["changes"]:
        require(identity(load(folder / "contract.json")) == identity(g), "模型契约与图不一致却未记录变更")
    if not r["changes"] and not r["gaps"] and r["tests"]:
        if "math_spec" in g:
            lean = r["lean"]
            require("independent" in lean.get("levels", {}) and
                    {g["id"] for g in lean.get("audit", {}).get("goals", [])} == set(lean["levels"]) and
                    all(lean["files"].get(f) == manifest.get(f) and f in manifest for f in ("Spec.lean", "Proof.lean"))
                    and all(any(c["node"] == "eager/independent" for c in t["checks"]) for t in r["tests"]),
                    "独立规范缺少对应证明或数值对照")
        if "behavior" in g:
            require([t["case"] for t in r["tests"]] == list(g["behavior"]) and len(r["tests"]) == 7,
                    "模型核对未覆盖预登记的全部样本")
        require(all(row["checks"] for row in r["tests"] + r["steps"]), "缺少逐项对照")
        if "decoder" in g and "bridge" in r:
            ids = r["bridge"]["ids"]
            require(len(r["tests"]) == len(ids) + 3 and [t["case"] for t in r["tests"][:len(ids)]] == ids and
                    all({"archive/baseline", "archive/promote", "archive/erase", "reference/promote", "reference/erase",
                         "fp32/promote", "fp32/erase"}
                        <= {v["node"] for v in row["checks"]} for row in r["tests"][:len(ids)]),
                    "缺少逐题三臂重放或独立干预对照")
    require(manifest.get("factory.py.txt") == g["factory"], "工厂文件指纹不符")
    if r["lean"].get("audit"):
        proof = r["lean"]
        audit, levels = proof["audit"], expected_levels(g)
        ids = [goal["id"] for goal in audit["goals"]]
        require(proof["levels"] == levels and len(ids) == len(levels) and set(ids) == set(levels)
                and all(proof["files"][k] == manifest[k] for k in ("Spec.lean", "Proof.lean"))
                and "lean.log" in manifest, "Lean 命题、分类或源码不符，旧分类须重新核验")
        recorded = decode((folder / "lean.log").read_bytes().rstrip().splitlines()[-1])
        require(recorded == {k: v for k, v in audit.items() if k != "version"}
                and all(set(v["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"}
                        for v in [audit, *audit["goals"]]), "Lean 日志、公理与审计记录不符")
        if g["schema"] >= 2:
            require(all(v.get("explicit") and "⋯" not in v["explicit"] for v in audit["goals"]),
                    "缺少完整展开公式")
    elif "math_spec" in g or r["lean"].get("levels"):
        require(r["level"] != "有限测试暂未发现差异" and not r["lean"].get("levels"), "缺 Lean 审计记录")
    reconcile(r, g)
    unchanged()
    return r, g


def number(x):
    return type(x) in (int, float) and isfinite(x)


def decision(c):
    if "difference" in c:
        return False
    a, b = c["observed"], c["expected"]
    if "max_abs" not in c:
        return identity(a) == identity(b)
    require(all(number(z) for z in (a, b, c["atol"], c["max_abs"]))
            and c["atol"] >= 0 and abs(a - b) == c["max_abs"], "最大误差与逐项读数冲突")
    if "rtol" not in c:
        return c["max_abs"] <= c["atol"]
    a, b = c["worst_actual"], c["worst_expected"]
    require(all(number(z) for z in (a, b, c["rtol"], c["max_ratio"]))
            and c["rtol"] >= 0 and c["atol"] > 0 and abs(a - b) <= c["max_abs"], "最差位置与绝对误差冲突")
    ratio = abs(a - b) / (c["atol"] + c["rtol"] * abs(b))
    require(isfinite(ratio) and ratio == c["max_ratio"] and
            c["max_abs"] / (c["atol"] + c["rtol"] * abs(c["expected"])) <= ratio,
            "逐元素容差与读数不符")
    return ratio <= 1 and ("top1" not in c or c["top1"]["observed"] == c["top1"]["expected"])


def dependencies(t, g):
    readings = t.get("properties", {})
    require(set(readings) == set(g.get("sites", [])), "缺中间值观测")
    for site, m in readings.items():
        tol = g["decoder"]["atol"] if "decoder" in g else ATOL[g["inputs"][0]["dtype"]]
        require(all(number(m[key]) for key in ("sum_atol", "min", "max", "future", "row_sum"))
                and all(type(x) is bool for x in m["holds"].values()), "性质观测缺少数值或布尔标记")
        require(m["sum_atol"] == tol and m["min"] <= m["max"] and m["future"] >= 0, "性质检查的阈值或读数无效")
        props = dict(unit_sum=abs(m["row_sum"] - 1) <= m["sum_atol"], nonnegative=m["min"] >= 0,
                     at_most_one=m["max"] <= 1, causal=m["future"] == 0)
        require(props == m["holds"], "中间值与性质标记冲突")
    expected = [(f"property/{d['site']}/{key}", d["claim"], readings[d["site"]]["holds"][key], True)
                for site in sorted(readings) for d in g["requires"] if d["site"] == site for key in d["properties"]]
    require([(c["node"], c["claim"], c["observed"], c["expected"]) for c in t["checks"]
             if c["node"].startswith("property/")] == expected, "性质依赖与判定不符")


def check_kind(c, g, row):
    """从登记节点确定读数类型，禁止删掉误差字段后用两个相同的布尔值代替张量。"""
    name = c["node"]
    tag, _, key = name.partition("/")
    training = "step" in row
    prop = not training and tag == "property"
    require(("claim" in c) == prop, "只有登记的性质观测可以归属单项结论")
    if "difference" in c:
        require(c["match"] is False and not prop, "不接受结构差异的通过标记")
        return
    meta = None
    if prop:
        meta = bool
    elif training:
        meta = {"names": list, "training": dict, "optimizer/groups": int, "optimizer/params": list,
                "optimizer/config": dict, "optimizer/extra_state": int, "training/input": str,
                "training/target": str, "post_forward/state": bool}.get(name)
        if key and tag in ("identity", "binding", "state"):
            meta = {"identity": bool, "binding": dict, "state": list}[tag]
        if tag in ("scale", "growth_tracker"):
            policy = g["optimizer"]["scaler"]
            n, rest = divmod(row["step"], policy["growth_interval"])
            expected = policy["init_scale"] * policy["growth_factor"] ** n if tag == "scale" else rest
            require(c["expected"] == expected, "AMP 缩放与登记步数不符")
    elif "decoder" in g and tag == "normalizer":
        meta = str
        length = next((v["length"] for v in g["inputs"] if v["id"] == row["case"]), g["inputs"][0]["length"])
        path = g["graphs"][str(length)]["scores"][int(key)]
        rule = g["decoder"].get("attention", {}).get("layers", {}).get(key, {"normalizer": "softmax"})
        require(c["observed"] == path["normalizer"] and c["expected"] == rule["normalizer"],
                "权重公式与登记或计算图不符")
    if meta is not None:
        require("max_abs" not in c and type(c["observed"]) is meta and type(c["expected"]) is meta
                and (meta is not bool or c["expected"]), "元数据类型或预期不符 " + name)
    else:
        require({"max_abs", "atol", "index", "observed", "expected"} <= c.keys(), "缺少数值误差或读数 " + name)
        for field in (["index", "worst_index"] if "rtol" in c else ["index"]):
            idx = c.get(field)
            require(isinstance(idx, list) and all(type(i) is int and i >= 0 for i in idx), "误差坐标无效")
    if g.get("schema", 1) >= 2:
        require(("top1" in c) == ("decoder" in g and name in LAST_TOKEN), "末位词元对照缺失或多余")
    if "top1" in c:
        require(set(c["top1"]) == {"observed", "expected"}
                and all(type(i) is int and 0 <= i < g["decoder"]["vocab"] for i in c["top1"].values()),
                "末位词元下标不合法")


def thresholds(c, g, training):
    if "max_abs" not in c:
        return
    name, rtol = c["node"], None
    tag = name.split("/")[0]
    if training:
        plan = g["optimizer"]
        if tag in ("growth_tracker", "scale", "state_step"):
            tol = 0.
        elif tag == "parameter":
            # 优化器只登记共享张量的首个名称，逐项读数保留每个别名。
            item = g["state"][name.split("/", 1)[1]]
            trainable = item["alias"] in plan["params"]
            require(trainable == (item["role"] == "trainable"), "训练参数角色与优化器冲突 " + name)
            tol = plan["atol"] if trainable else 0.
        elif tag in ("loss", "post_forward", "gradient"):
            tol = plan["atol"]
        else:
            tol = plan["update_atol"]
    elif "decoder" in g:
        tol = 0.
        if tag not in ("eager", "archive", "score_scale", "softmax_axis"):
            tol, rtol = g["decoder"]["atol"], g["decoder"]["rtol"]
            require(tol == rtol == 5e-5, "解码器阈值不符")
    else:
        tol = 0. if name.split("[")[0] == "eager/FX" else ATOL[g["inputs"][0]["dtype"]]
    require(c["atol"] == tol and c.get("rtol") == rtol, "逐项容差与固定策略不符 " + name)


def training_nodes(g):
    plan = g["optimizer"]
    tags = {"gradient", "step"}
    if plan["type"] == "SGD":
        if plan["momentum"]:
            tags.add("momentum")
    else:
        tags.update(("state_step", "exp_avg", "exp_avg_sq"))
        if plan["amsgrad"]:
            tags.add("max_exp_avg_sq")
    required = {"loss", "training/input", "training/target", "optimizer/config", "optimizer/params",
                "optimizer/groups", "optimizer/extra_state", "training", "names"}
    required.update(f"{tag}/{key}" for key in g["state"] for tag in ("identity", "binding"))
    if plan["amp"]:
        required.update(("scale", "growth_tracker"))
    required.update(f"{tag}/{key}" for key in plan["params"] for tag in tags)
    required.update(f"parameter/{key}" for key, item in g["state"].items()
                    if not plan["amp"] or item["role"] != "trainable")
    return required


def reconcile(r, g):
    rows, bad = r["tests"] + r["steps"], []
    decoder = "decoder" in g
    plan = g.get("optimizer")
    if plan:
        require(type(plan["steps"]) is int and plan["steps"] > 0
                and (plan["atol"], plan["update_atol"]) == TRAIN_ATOL.get(plan["amp"]),
                "训练步数或容差与固定策略不符")
    if not r["changes"] and not r["gaps"] and r["tests"]:
        if decoder:
            require([t["case"] for t in r["tests"]] ==
                    [item["id"] for item in g["inputs"]] + ["zero", "last", "random"], "缺解码器测试")
        require(len(r["steps"]) == (plan["steps"] if plan else 0)
                and all(type(s["step"]) is int and s["step"] == i for i, s in enumerate(r["steps"], 1)),
                "训练步骤与登记不符")
        if plan:
            required = training_nodes(g)
            for row in r["steps"]:
                require(required <= {v["node"] for v in row["checks"]}, "缺梯度、更新或优化器状态对照")
            require({"post_forward", "post_forward/state"} <= {c["node"] for c in r["steps"][-1]["checks"]},
                    "缺更新后的前向对照")
    for t in rows:
        if "case" in t:
            dependencies(t, g)
            nodes = {c["node"].split("[")[0] for c in t["checks"]}
            required = {"eager/FX", "eager/contract"} | {v["name"] for v in g.get("nodes", [])}
            if decoder:
                required = {"eager/ATen", "logits", "fp32/logits"}
                for i in range(g["decoder"]["depth"]):
                    required.update(f"{p}/{i}" for p in ("score_scale", "weights", "hidden", "fp32/weights", "fp32/hidden"))
                    if "requires" in g:
                        required.add(f"normalizer/{i}")
                        if g["decoder"].get("attention", {}).get("layers", {}).get(str(i), {}).get("normalizer", "softmax") == "softmax":
                            # 公式错配时，实际图可能没有 softmax 维度。
                            facts = [v["observed"] for v in t["checks"] if v["node"] == f"normalizer/{i}"]
                            if facts == ["softmax"]:
                                required.add(f"softmax_axis/{i}")
            if "math_spec" in g:
                required.add("eager/independent")
            if not r["changes"]:
                require(required <= nodes, "缺少逐节点对照")
        failed = []
        for c in t["checks"]:
            if not r["changes"]:
                thresholds(c, g, "step" in t)
            if "requires" not in g and c["node"] == "post_forward/state" and "observed" not in c:
                continue  # 旧版只保存此项的布尔结果
            check_kind(c, g, t)
            require(c["match"] is decision(c), "读数和判定冲突 " + c["node"])
            if not c["match"]:
                failed.append(c)
        require(failed == t["failed"], "逐项失败清单不符")
        bad.extend(dict(c, case=t.get("case", t.get("step"))) for c in failed)
    require(bad == r["counterexamples"] and breakdown(rows, decoder) == r["breakdown"], "反例或分项总数不符")
    if g.get("schema", 1) >= 2:
        require(r.get("diagnostics") == diagnostics(rows), "首个差异或末位词元统计不符")
    require(sorted({v["claim"] for v in bad if "claim" in v}) == r.get("blocked_claims", []), "受影响结论清单不符")
    expected = ("已发现不一致" if bad or r["changes"] else
                "暂时无法验证" if r["gaps"] or not r["tests"] else "有限测试暂未发现差异")
    require(r["level"] == expected, "总判定与逐项证据冲突")


def replay(folder, expected):
    r, graph = archive(folder, expected)
    if graph is None:
        print("清单与中止记录一致，未产生可复算的读数。", r["level"], *r["gaps"])
        return 4
    print("清单和已存读数复算一致，未重跑模型或 Lean。", r["level"], r["breakdown"])
    return {"已发现不一致": 1, "暂时无法验证": 4, "有限测试暂未发现差异": 0}[r["level"]]
