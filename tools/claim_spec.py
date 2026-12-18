"""研究者先固定原文、子问题和判据。登记不代表审题通过。"""
import re
from math import isfinite
from pathlib import Path

from pytorch_bridge.diagnose import tolerance
from tools.review import FIELDS, identity
from verify import ROOT, RUNS, decode, identifier, load, registry, require, sha, write_json

KINDS = {"math": "数学定理", "fact": "实验事实", "association": "统计相关性",
         "causal": "因果关系", "mechanism": "机制解释", "conjecture": "未经验证的猜想"}
ARMS = ("baseline", "promote", "erase")
OUTCOMES = ("correct", "total", "accuracy", "flips", "max_abs_delta", "mean_abs_delta")
METRICS = {f"{arm}.{key}" for arm in ARMS for key in OUTCOMES} | {
    "bounds.max_ceiling", "bounds.min_lower", "bounds.max_weight", "bounds.min_weight"}
OPS = ("<", ">", "<=", ">=", "=")


def number(x):
    return type(x) in (int, float) and isfinite(x)


def check_count_tolerance(rule):
    for operand in (rule["metric"], rule["value"]):
        if isinstance(operand, str) and operand.endswith((".correct", ".total", ".flips")):
            require(rule["atol"] == 0, "计数预测必须精确比较，容差须为零")


def experiment(plan):
    files = plan["inputs"]["files"]
    assets = {k: v for k, v in files.items() if k.startswith("asset/")}
    return dict(checkpoint_sha256=files["checkpoint"], data_sha256=files["data"],
                assets=assets, adapter=plan["adapter"], seed=plan["environment"]["seed"],
                threads=plan["environment"]["threads"],
                model=plan["model"], site=plan["site"], ids=plan["ids"], dtypes=plan["dtypes"],
                device=plan["environment"]["device"], arms=list(ARMS),
                tolerances={d: tolerance(plan["site"], d) for d in plan["dtypes"]})


def validate(spec):
    source = (ROOT / spec["source"]).resolve()
    require(source.is_relative_to(ROOT), "题意文件须位于项目目录内")
    blob = source.read_bytes()
    require(sha(blob) == spec["source_sha256"], "原始题意文件已换版，请重新核对")
    return validate_question(spec, decode(blob), registry())


def validate_question(spec, q, pins):
    require(all(q[k] for k in FIELDS) and isinstance(q["premises"], list), "原问题字段不全")
    goals = set()
    for name, b in q["bindings"].items():
        identifier(name)
        require(pins.get(name) == b["pin"], f"{name} 登记指纹不符")
        goals.update(f"{name}.Goal.{g}" for g in b["goals"])
    ids = [identifier(c["id"]) for c in spec["claims"]]
    require(ids and len(ids) == len(set(ids)), "原题编号为空或重复")
    for c in spec["claims"]:
        kind = c["kind"]
        if "model_contract_sha256" in c:
            fingerprint = c["model_contract_sha256"]
            require(kind != "math" and isinstance(fingerprint, str) and re.fullmatch("[0-9a-f]{64}", fingerprint),
                    "实验或联合结论的 model_contract_sha256 须为 64 位小写十六进制摘要")
        if "inference" in c:
            require(isinstance(c["inference"], str) and c["inference"] in KINDS
                    and (c["inference"] == "math") == (kind == "math"), "推论类别与证据类型不一致")
        require(kind in ("math", "joint", "experiment") and c["question"].strip()
                and c["scope"].strip(), f"{c['id']} 缺问题、证据类型或范围")
        refs = set(c["goals"])
        require(refs <= goals and len(refs) == len(c["goals"]) and bool(refs) == (kind != "experiment"),
                f"{c['id']} 目标与原题不符")
        require(c.get("witness", {}).keys() == refs, "逐个目标指定 Under、Refute、实例命题或无此要求")
        metrics = c.get("metrics", {})
        require(bool(metrics) == (kind != "math") and metrics.keys() <= METRICS, "观测量与证据类型不符")
        for key, tol in metrics.items():
            require(number(tol) and tol >= 0, "报数容差须为非负有限数")
            if key.split(".")[1] in ("correct", "total", "flips"):
                require(tol == 0, "计数不可设近似容差")
        if kind != "math":
            p = c["prediction"]
            require(p["metric"] in metrics and p["op"] in OPS and number(p["atol"]) and p["atol"] >= 0
                    and (number(p["value"]) or p["value"] in metrics), "判据的指标、方向、阈值或容差错误")
            check_count_tolerance(p)
        require(c["steps"], "须列出关键步骤")
        sources = refs | set(metrics)
        allowed = sources | {f"P{i+1}" for i in range(len(q["premises"]))}
        for i, step in enumerate(c["steps"], 1):
            uses = set(step["uses"])
            require(step["target"].strip() and uses <= allowed and uses & sources, f"第 {i} 步没有可核对的依据")
            allowed.add(f"S{i}")
    if any(c["kind"] != "math" for c in spec["claims"]):
        e = spec["experiment"]
        require(e["dtypes"] and e["ids"] and e["arms"] == list(ARMS), "未固定精度、题表或对照组")
    return q


def archived_question(folder, plan):
    """按实验源码副本查题意，绝不自动登记收到的清单。"""
    spec = plan["claims_spec"]
    require(plan["claims_sha256"] == identity(spec), "原始清单指纹不符")
    source = spec["source"]
    base = folder / "source"
    path = (base / source).resolve()
    require(path.is_relative_to(base) and path.relative_to(base).as_posix() == source and
            plan["inputs"]["files"].get(source) == spec["source_sha256"], "题意必须来自存档源码清单")
    blob = path.read_bytes()
    require(sha(blob) == spec["source_sha256"], "原始题意指纹不符")
    q = decode(blob)
    pins = {name: item["pin"] for name, item in plan["bindings"].items()}
    require(identity(q) == identity(plan["question"]) and q["scoring"] == plan["site"]["scoring"],
            "存档原题与计划不符")
    require(identity(experiment(plan)) == identity(spec["experiment"]), "存档判据的适用条件不符")
    validate_question(spec, q, pins)
    return q


def registered(spec, *, create=False):
    q = validate(spec)
    path = RUNS / "claims/specs" / (identity(spec) + ".json")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            write_json(path, dict(spec=spec, original=q))
    require(path.is_file() and load(path) == dict(spec=spec, original=q), "原始清单未固定或已经变化")
    return q


def match_plan(plan, spec):
    q = registered(spec)
    require(q == plan["question"], "实验题意与固定的原题不符")
    actual = experiment(plan)
    expected = spec["experiment"]
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    require(identity(actual) == identity(expected), f"实验计划与清单不符，差异项 {changed}")
    for c in spec["claims"]:
        for ref in c["goals"]:
            name, goal = ref.split(".Goal.")
            require(goal in plan["bindings"].get(name, {}).get("goals", []),
                    f"{ref} 不适用于 {plan['site']['scoring']} 打分")
    return identity(spec)
