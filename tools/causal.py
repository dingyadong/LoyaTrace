"""有限证据的可识别性检查。只用标准库，异机复算不加载模型或存档内代码。"""
from datetime import datetime
from fractions import Fraction
from itertools import combinations
from math import comb
import re

from tools.claim_spec import KINDS
from tools.claim_text import inspect_quote, multiple_sentences
from verify import RUNS, identifier, load, require, write_json

UNIDENTIFIED = "因果机制尚不可识别"


# 名称、可操作的检验、应记录的量。预测取决于待区分的具体模型。
TESTS = {
    "gradient": ("梯度大小", "逐步匹配 V 梯度范数，保留各自方向", "每步梯度范数和方向余弦"),
    "lr": ("有效学习率", "学习率与 V 限制做交叉实验，匹配实际相对更新量", "更新范数/权重范数"),
    "speed": ("收敛速度", "同时按训练步数与验证集损失配对，再延长预算", "完整学习曲线与平台期表现"),
    "regularization": ("正则化", "交叉扫描权重衰减，比较等训练损失下的留出表现", "训练和留出损失差"),
    "interference": ("特征干扰", "打乱干扰特征并保持目标特征不变，再做恢复干预", "干扰投影与恢复前后逐题输出"),
    "compensation": ("补偿路径", "冻结旁路并单独恢复其激活，对照等规模随机冻结", "各旁路激活与消融效应"),
    "variation": ("随机波动或设计偏差", "按种子配对初始化和数据次序，在新留出集上重复", "逐种子效应与反向样本"),
}


def inference(text, default):
    if not isinstance(text, str):
        return default
    # 只移除技术名词或明确否定的短语，继续检查同句的其他断言。
    text = re.sub(r"因果掩码|\bcausal[- ]mask(?:s|ing)?\b|"
                  r"(?:未|没有|不|不能|无法|尚未)(?:作出?|进行|验证|证明|支持|推断|确定|识别|主张|建立|涉及)"
                  r"(?:任何)?因果(?:关系|推断|推论|解释|结论|效应|机制)|"
                  r"\b(?:no|without|not making (?:a |any )?)\s*causal (?:inference|claim|conclusion)s?\b",
                  " ", text, flags=re.I)
    for kind, pattern in (
        ("mechanism", r"唯一原因|归因于|归功于|机制是|源于|得益于|因为|由于|通过.+(?:从而|提高|降低)|原因是|due to|because|mediated by|explained by|attributed to"),
        ("causal", r"导致|引起|造成|使得|因果|带来|促使|决定(?:了)?(?:答对数|准确率|性能)|caus(?:e[sd]?|al)|results? in"),
        ("association", r"显著相关|统计显著|正相关|负相关|correlat|statistically significant"),
        ("conjecture", r"猜想|推测|可能是|hypothes|conjecture"),
    ):
        if re.search(pattern, text, re.I):
            return kind
    return default


def paired(before, after):
    require(len(before) == len(after) and before and all(type(x) is int and x in (0, 1)
            for arm in (before, after) for x in arm), "必须提供成对的二值读数")
    wins = sum(y > x for x, y in zip(before, after))
    losses = sum(y < x for x, y in zip(before, after))
    k = wins + losses
    # 不将相关的精度、重复观测或同一模型的题目当成独立训练重复。
    exact = None
    if k <= 4096:
        exact = min(Fraction(1), Fraction(2 * sum(comb(k, i) for i in range(min(wins, losses) + 1)), 1 << k))
    p = float(exact) if exact is not None else None
    return dict(n=len(before), before=sum(before), after=sum(after), improved=wins, worsened=losses,
                ties=len(before) - k, difference=(wins - losses) / len(before), paired_p=p or None,
                paired_p_exact=str(exact) if exact is not None else None,
                assumption="双侧精确符号检验，仅在配对单位独立、零假设下不一致方向等概率时解释。超过4096个不一致项不计算。")


def reachable(start, edges):
    found = set(start)
    while True:
        more = {b for a, b in edges if a in found} - found
        if not more:
            return found
        found |= more


def backdoor(graph):
    """删除处理发出的边，在祖先子图连接共同父节点，再移除调整集检查连通性。"""
    require(set(graph) == {"treatment", "outcome", "edges", "adjust", "observed"}, "因果图字段不全或有额外字段")
    x, y = graph["treatment"], graph["outcome"]
    edges = graph["edges"]
    require(all(isinstance(e, list) and len(e) == 2 and all(isinstance(v, str) and v for v in e)
                for e in edges), "每条有向边须有两个端点")
    nodes = {v for e in edges for v in e}
    observed, z = set(graph["observed"]), set(graph["adjust"])
    require(x != y and {x, y} <= observed <= nodes and z <= observed - {x, y}, "处理、结果或调整集不合法")
    require(all(a not in reachable({b}, edges) for a, b in edges), "因果图存在环")
    descendants = sorted(z & reachable({x}, edges))
    cut = [(a, b) for a, b in edges if a != x]
    ancestors = reachable(z | {x, y}, [(b, a) for a, b in cut])
    moral = [(a, b) for a, b in cut if b in ancestors]
    for child in ancestors:
        moral.extend(combinations({a for a, b in cut if b == child}, 2))
    undirected = [(a, b) for a, b in moral if a not in z and b not in z]
    path = y in reachable({x}, undirected + [(b, a) for a, b in undirected])
    return dict(sufficient=not descendants and not path, descendants=descendants, open_backdoor=path,
                scope="仅检验所给无环图上总效应的后门充分条件。图与现实的一致性、可交换性和重叠性仍需证据。")


def standardize(cells, graph):
    """二值处理/结果在所给频数表上的标准化差，不能替代真实执行收据。"""
    check = backdoor(graph)
    groups = {}
    for row in cells:
        require(set(row) == {"stratum", "treated", "success", "total"}
                and set(row["stratum"]) == set(graph["adjust"]), "分层必须逐项对应调整集")
        key = tuple(sorted(row["stratum"].items()))
        t, ok, n = row["treated"], row["success"], row["total"]
        require(type(t) is int and t in (0, 1) and type(ok) is type(n) is int and 0 <= ok <= n and n > 0
                and t not in groups.setdefault(key, {}), "非法或重复的分层计数")
        groups[key][t] = (Fraction(ok, n), n)
    check["overlap"] = bool(groups) and all(len(v) == 2 for v in groups.values())
    if check["sufficient"] and check["overlap"]:
        total = sum(n for g in groups.values() for _, n in g.values())
        delta = sum((g[1][0] - g[0][0]) * (g[1][1] + g[0][1]) for g in groups.values()) / total
        check["standardized_difference"] = str(delta)
        check["data"] = "外部频数表的条件计算，未核实抽样与执行，未识别中介"
    return check


INFERENCE = {
    "routing": ("注意力重分配", "固定读取器并逐键恢复原始权重", "各键对目标分数的贡献"),
    "readout": ("下游读取与阈值", "固定中间表示，交叉替换读取器和阈值", "分类间隔与逐题翻转"),
}


def distinguish(arms, interventions, names=None, catalog=TESTS, rule="any"):
    """显式选择任一路径足够或所有选定路径缺一不可，均为假设。"""
    require(rule in ("any", "all"), "路径组合规则只能是 any 或 all")
    names = list(catalog) if names is None else names
    require(len(names) >= 2 and len(set(names)) == len(names) and set(names) <= catalog.keys(), "未知或重复机制")
    require(set(arms) >= {"baseline", "promote"} and all(isinstance(y, list) and len(y) == len(arms["baseline"])
            for y in arms.values()), "各处理臂须逐项配对")
    require(all(type(i) is int for y in arms.values() for i in y), "结果须为整数读数")
    def interrupted(subset, blocked):
        return set(subset) <= blocked if rule == "any" else bool(set(subset) & blocked)

    def predict(subset, arm, blocked):
        return arms["baseline" if interrupted(subset, set(blocked)) else arm]

    tests = [dict(arm=k, blocked=[], observed=v) for k, v in arms.items()]
    for test in interventions:
        require(set(test) == {"arm", "blocked", "observed"} and test["arm"] in arms
                and isinstance(test["blocked"], list) and len(test["blocked"]) == len(set(test["blocked"]))
                and set(test["blocked"]) <= set(names)
                and isinstance(test["observed"], list) and len(test["observed"]) == len(arms["baseline"])
                and all(type(v) is int for v in test["observed"]), "干预缺少处理臂或与逐项证据不匹配")
        tests.append(test)
    compatible, rejected = [], []
    for i in range(1, len(names) + 1):
        for subset in combinations(names, i):
            for j, test in enumerate(tests):
                pred = predict(subset, test["arm"], test["blocked"])
                if pred != test["observed"]:
                    rejected.append(dict(paths=list(subset), test=j, expected=pred, observed=test["observed"]))
                    break
            else:
                compatible.append(list(subset))
    # 穷举所有非平凡阻断，优先区分更多候选，其次减少同时阻断的路径。
    done = {(t["arm"], frozenset(t["blocked"])) for t in tests}
    candidates = []
    for size in range(1, len(names)):
        for blocked in combinations(names, size):
            off = frozenset(blocked)
            lost = sum(interrupted(s, off) for s in compatible)
            count = lost * (len(compatible) - lost)
            for arm, values in arms.items():
                if arm != "baseline" and (arm, off) not in done:
                    candidates.append((count if values != arms["baseline"] else 0, arm, blocked))
    candidates.sort(key=lambda x: -x[0])

    def design(score, arm, blocked):
        labels = "、".join(catalog[n][0] for n in blocked)
        return dict(path="+".join(blocked), hypothesis=labels,
                    action="同时阻断 " + labels if len(blocked) > 1 else catalog[blocked[0]][1],
                    protocols={n: catalog[n][1] for n in blocked},
                    measure=[catalog[n][2] for n in blocked],
                    ideal_do=dict(arm=arm, blocked=list(blocked)), cost_paths=len(blocked),
                    if_interrupted=arms["baseline"], if_transmitted=arms[arm],
                    discriminated_pairs=score,
                    limitation="路径数只作成本代理。须另证操作选择性并核对其余路径是否保持不变。")

    designs = [design(*c) for c in candidates if len(c[2]) == 1 and c[1] == "promote"]
    best = witness = None
    if candidates and candidates[0][0] > 0:
        score, arm, blocked = candidates[0]
        best = design(score, arm, blocked)
        models = []
        for lost in (True, False):
            subset = next(s for s in compatible if interrupted(s, set(blocked)) == lost)
            models.append(dict(paths=subset, fitted=[predict(subset, t["arm"], t["blocked"]) for t in tests],
                               prediction=predict(subset, arm, blocked)))
        witness = dict(do=best["ideal_do"], checked_rows=sum(len(t["observed"]) for t in tests), models=models)
    condition = "任一选中路径传递 T" if rule == "any" else "所有选中路径都传递 T"
    return dict(status=UNIDENTIFIED, table=arms, evidence=tests, rule=rule,
                equations=f"U 为行号，T 为处理臂。各路径默认传递 T，阻断时为 baseline。若{condition}，则 Y=table[T,U]，否则 Y=table[baseline,U]。",
                assumptions=["可按行固定外生条件", "理想阻断仅关闭指定路径", condition + "时且仅此时处理生效"],
                reason=("存在拟合全部所列读数但干预预测不同的模型" if witness else
                        "所列模型族均与读数矛盾" if not compatible else "在指定族内未构造出不同预测，不能排除族外解释"),
                compatible=compatible, rejected=rejected, witness=witness, experiments=designs, next=best,
                considered=len(candidates),
                caution="构造只拟合这里列出的观测。路径名为假设，实际操作可能同时影响其他路径，不能把理想阻断当成已完成的实验。")


def next_experiment(contest):
    if contest["next"]:
        return contest["next"]
    if not contest["compatible"]:
        return "所列模型都与证据冲突，请先复核干预有效性和候选方程。"
    return "在当前候选族和指标下没有可区分实验。补充不同输入、连续分数或独立机制测量。"


def identify(contest, name):
    """以指定方程为条件。没有处理差异时不推断必要性或充分性。"""
    joint = contest["rule"] == "all"
    family = contest["compatible"]

    def assess(pred, needs_effect=False):
        if not family:
            return "无相容模型"
        if needs_effect and contest["table"]["baseline"] == contest["table"]["promote"]:
            return "未观察到处理差异"
        n = sum(pred(s) for s in family)
        return "全部符合" if n == len(family) else "排除" if not n else "未确定"

    return dict(path=name, present=assess(lambda s: name in s), unique=assess(lambda s: s == [name]),
                necessary=assess(lambda s: name in s if joint else s == [name], True),
                sufficient=assess(lambda s: s == [name] if joint else name in s, True),
                redundant=assess(lambda s: not joint and name in s and len(s) > 1, True),
                multiple=assess(lambda s: len(s) > 1),
                joint_required=assess(lambda s: joint and name in s and len(s) > 1, True),
                scope="仅在指定组合规则内判断，不能据此排除其他组合机制")


def paired_adjustment(plan, issues):
    """同一行绑定一次配对、一个共同的处理前分层和两臂结果。频数表只用于交叉检查。"""
    graph, cells, design = plan["graph"], plan["cells"], plan["design"]
    supplied = standardize(cells, graph)
    arms = plan["arms"]
    for t, arm in enumerate(("baseline", "promote")):
        group = [cell for cell in cells if cell["treated"] == t]
        if cells:
            require(sum(c["success"] for c in group) == sum(arms[arm]) and
                    sum(c["total"] for c in group) == len(arms[arm]), "分层频数表与逐项结果冲突")
    pairs = plan.get("pairs")
    if pairs is None:
        if cells and not graph["adjust"]:
            return supplied
        if cells and graph["adjust"] == ["seed"] and all(len(d["seeds"]) == 1 for d in design.values()):
            seed = design["baseline"]["seeds"][0]
            if design["promote"]["seeds"] == [seed]:
                require(all(type(c["stratum"]["seed"]) is int and c["stratum"]["seed"] == seed
                            for c in cells), "频数表含未登记种子")
                supplied["binding"] = "同一登记种子，按两臂全部读数核对"
                return supplied
        if cells:
            issues.append("分层表缺少逐项配对依据或种子不一致，未采用调整差值")
        return standardize([], graph)
    require(isinstance(pairs, list) and len(pairs) == len(arms["baseline"]), "逐项配对数量不符")
    groups, seen, seeds = {}, set(), set()
    for i, p in enumerate(pairs):
        require(isinstance(p, dict) and set(p) == {"id", "seed", "stratum", "baseline", "promote"}
                and isinstance(p["id"], str) and p["id"].strip() and type(p["seed"]) is int
                and all(p["seed"] in d["seeds"] for d in design.values()), "配对编号或种子未登记")
        key = p["seed"], p["id"]
        require(key not in seen, "重复的种子和样本编号")
        seen.add(key)
        seeds.add(p["seed"])
        z = p["stratum"]
        require(isinstance(z, dict) and set(z) == set(graph["adjust"])
                and all(type(v) in (str, int) for v in z.values())
                and z.get("seed", p["seed"]) == p["seed"], "逐项分层与因果图或种子冲突")
        for t, arm in enumerate(("baseline", "promote")):
            require(type(p[arm]) is int and p[arm] == arms[arm][i], f"第 {i+1} 对与原读数冲突")
            cell = groups.setdefault((tuple(sorted(z.items())), t), dict(stratum=z, treated=t, success=0, total=0))
            cell["success"] += p[arm]
            cell["total"] += 1
    require(all(seeds == set(d["seeds"]) for d in design.values()), "配对记录未覆盖全部种子")
    rebuilt = list(groups.values())
    if cells:
        from .review import identity
        require(sorted(map(identity, cells)) == sorted(map(identity, rebuilt)), "分层表无法从逐项配对重建")
    return dict(standardize(rebuilt, graph), binding="按样本和种子从外部逐项表重建，未核验实际执行", cells=rebuilt)


def challenge(plan):
    """所有声明都是待检查对象，任何手填读数都不赋予已执行状态。"""
    require(set(plan) - {"rule", "pairs"} == {"question", "assumptions", "design", "arms", "interventions", "graph", "cells", "claims"},
            "计划字段不全或含未处理的证据")
    design, arms = plan["design"], plan["arms"]
    fields = {"seeds", "budget", "model", "parameters", "distribution", "controls"}
    require(set(design) == set(arms) == {"baseline", "promote"} and all(set(d) == fields for d in design.values()),
            "需为基线和干预分别填入设计条件")
    require(isinstance(plan["question"], str) and plan["question"].strip() and isinstance(plan["assumptions"], list)
            and all(isinstance(x, str) for x in plan["assumptions"]), "原题或假设无效")
    for d in design.values():
        require(isinstance(d["seeds"], list) and all(type(s) is int for s in d["seeds"])
                and len(set(d["seeds"])) == len(d["seeds"]) and type(d["budget"]) is int and d["budget"] >= 0
                and isinstance(d["controls"], dict) and all(isinstance(d[k], str) for k in ("model", "parameters", "distribution")),
                "实验设计字段无效")
    issues = []
    for key in sorted(fields):
        left, right = design["baseline"][key], design["promote"][key]
        if not left or not right:
            issues.append(key + " 缺失或为零")
        if left != right:
            issues.append(key + " 未匹配，可能混杂")
    if len(design["baseline"]["seeds"]) <= 1:
        issues.append("缺独立种子重复")
    counts = paired(arms["baseline"], arms["promote"])
    if not plan["graph"]:
        require(not plan["cells"] and "pairs" not in plan, "分层表须指定因果图")
        adjustment = None
        issues.append("未指定因果图，未检查后门路径")
    else:
        adjustment = paired_adjustment(plan, issues)
        if not adjustment["sufficient"]:
            issues.append("指定调整集未满足后门准则")
        if not adjustment["overlap"]:
            issues.append("分层样本缺失或两组不重叠")
    for test in plan["interventions"]:
        require(all(i in (0, 1) for i in test["observed"]), "附加干预须为逐项二值读数")
    contest = distinguish(arms, plan["interventions"], rule=plan.get("rule", "any"))
    require(plan["claims"] and len({identifier(c["id"]) for c in plan["claims"]}) == len(plan["claims"]),
            "结论编号为空或重复")
    rows = []
    for c in plan["claims"]:
        require(set(c) == {"id", "kind", "text", "scope", "direction", "exclusive"} and c["kind"] in KINDS
                and c["direction"] in ("increase", "same", "decrease") and isinstance(c["text"], str)
                and c["text"].strip() and (c["exclusive"] is None or c["exclusive"] in TESTS)
                and set(c["scope"]) == fields | {"n"}, "请填写结论类型、条件、方向和可选的唯一机制")
        out = [k for k in sorted(fields) if any(c["scope"][k] != d[k] for d in design.values())]
        if type(c["scope"]["n"]) is not int or c["scope"]["n"] != counts["n"]:
            out.append("n")
        delta = counts["after"] - counts["before"]
        expected = "increase" if delta > 0 else "decrease" if delta < 0 else "same"
        contrary = []
        if c["direction"] != expected:
            contrary.append(dict(expected=c["direction"], actual=expected))
        name = c["exclusive"]
        ident = identify(contest, name) if name else None
        if not name and re.search(r"唯一(?:原因|机制)|(?:only|sole) (?:cause|reason|mechanism)", c["text"], re.I):
            contrary.append(dict(text="唯一归因须明确填写 exclusive 并核验竞争解释"))
        if not contest["compatible"]:
            contrary.append(dict(conflict="给定证据与整个候选族冲突"))
        if name:
            rejected = next((s for s in contest["rejected"] if s["paths"] == [name]), None)
            if rejected:
                contrary.append(dict(refuted_exclusive=rejected))
            elif len(contest["compatible"]) > 1:
                other = next(s for s in contest["compatible"] if s != [name])
                contrary.append(dict(unsupported_uniqueness=name, alternative=other))
        metrics = {arm + "." + key: value for arm, values in arms.items()
                   for key, value in (("total", len(values)), ("correct", sum(values)))}
        checks, notes = inspect_quote(c["text"], {"逐题表": metrics}, {"model": {"name": design["baseline"]["model"]}})
        if multiple_sentences(c["text"]):
            contrary.append(dict(text="请将多句结论逐条提交"))
        contrary.extend(dict(text=v["reason"]) for v in notes if v["code"] == 1)
        rows.append(dict(**c, kind_label=KINDS[c["kind"]], detected=inference(c["text"], c["kind"]),
                         identification=ident, text_checks=checks, pending=[v for v in notes if v["code"] != 1],
                         out_of_scope=out, objections=contrary, citable=False,
                         strongest=f"所给表内，{counts['n']} 对读数的答对数由 {counts['before']} 变为 {counts['after']}。未核实外部实验。"))
    return dict(counts=counts, design_issues=issues, adjustment=adjustment, competition=contest, claims=rows,
                exit=1 if any(c["out_of_scope"] or c["objections"] for c in rows) else 4)


def run(path):
    from .research_report import challenge_reports
    from .review import identity
    data = load(path)
    identity(data)
    dest = RUNS / "research" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    write_json(dest / "plan.json", data)
    result = challenge(data)
    result["plan_sha256"] = identity(data)
    write_json(dest / "result.json", result)
    challenge_reports(dest, data, result)
    print(UNIDENTIFIED, result["competition"]["reason"], "独立报告", dest)
    return result["exit"]
