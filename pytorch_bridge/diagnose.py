"""只做有限数值检查。公式与题意的对应需要另行审核。"""
from collections import Counter
import math

LLAMA_TRANSFORMERS = ("4.57.1", "4.57.3")

# 这是数值一致性检查的绝对容差，不是由 Lean 证明的舍入误差界。
TOLERANCE = {"fp64": 1e-12, "fp32": 2e-5, "fp16": 0.004, "bf16": 0.035}


def check(ok, message):
    if not ok:
        raise ValueError(message)


class BoundConflict(ValueError):
    """实测越过理论边界及容差，需重新核对证据。"""


def share(n, gap):
    # 1 / (1 + n * exp(-gap))，分开计算以免极端负分差溢出。
    if gap < 0:
        x = math.exp(gap)
        return x / (x + n)
    return 1 / (1 + n * math.exp(-gap))


def cosine(q, k):
    nq, nk = math.hypot(*q), math.hypot(*k)
    check(nq > 0 and nk > 0 and len(q) == len(k), "余弦定理要求非零且同维的查询和键")
    return math.fsum(a / nq * (b / nk) for a, b in zip(q, k))


def tolerance(site, dtype):
    # 显式记录混合精度 Softmax。FP64 外围计算不代表归一化使用双精度。
    return max(TOLERANCE[dtype], TOLERANCE[site.get("softmax_dtype", dtype)])


def bounds(row, site, dtype):
    tol = tolerance(site, dtype)
    s, w, visible = row["scores"], row["weights"], row["visible"]
    check(len(s) == len(w) == len(visible) == len(row["keys"]) > 1, "可见键、分数和权重数不符或没有干扰项")
    check(all(type(i) is int and i >= 0 for i in visible) and
          visible == sorted(set(visible)) and site["target"] in visible, "可见位置重复、乱序或目标被遮蔽")
    idx = visible.index(site["target"])
    check(all(math.isfinite(x) for x in s) and all(0 <= x <= 1 for x in w), "分数或份额无效")
    peak = max(s)
    exps = [math.exp(x - peak) for x in s]
    total = math.fsum(exps)
    discrepancy = max(abs(p - e / total) for p, e in zip(w, exps))
    check(discrepancy <= tol and abs(math.fsum(w) - 1) <= tol, "实测权重与可见最终分数的 Softmax 不符")
    n, p = len(s) - 1, site["required"]
    check(0 < p < 1, "要求的份额须在 0 与 1 之间")
    gap = s[idx] - max(s[:idx] + s[idx + 1:])
    floor = share(n, gap)
    if w[idx] < floor - tol:
        raise BoundConflict("实测份额低于注意力份额下界且超过数值容差")
    data = dict(distractors=n, gap=gap, weight=w[idx], softmax_abs_error=discrepancy,
                lower=floor, gap_needed=math.log(n) + math.log(p) - math.log1p(-p),
                gap_sufficient=floor >= p, ceiling=None, required=p)
    if site["scoring"] == "cosine":
        g = site["gain"]
        check(g > 0 and math.isfinite(g), "余弦界要求固定正增益")
        ref = [cosine(row["query_vector"], k) for k in row["keys"]]
        error = max(abs(a / g - b) for a, b in zip(s, ref))
        check(error <= tol, "分数与无偏置单组余弦不符，不能套用余弦界")
        limit = share(n, 2 * g)
        if w[idx] > limit + tol:
            raise BoundConflict("实测份额高于余弦份额上界且超过数值容差")
        data.update(ceiling=limit, score_abs_error_normalized=error)
    else:
        check(site["scoring"] == "softmax", "未支持的打分契约")
        if site.get("task") == "next_token":
            q, keys = row["query_vector"], row["keys"]
            length = len(row["input_ids"])
            end = length if site["query"] == -1 else site["query"] + 1
            check(visible == list(range(end)) and end <= length, "实际可见键与因果掩码不符")
            check(len(q) == site["head_dim"] and all(len(k) == len(q) for k in keys), "头维度不符")
            dots = [[x * y for x, y in zip(q, k)] for k in keys]
            scale = len(q) ** -0.5
            error = max(abs(math.fsum(d) * scale - a) / max(1, math.fsum(map(abs, d)) * scale)
                        for a, d in zip(s, dots))
            check(error <= TOLERANCE[dtype], "旋转后 QK 与缩放点积分数不符")
            data.update(score_abs_error_normalized=error)
    return data


def choice(logit):
    if isinstance(logit, list):
        check(len(logit) >= 2 and all(math.isfinite(x) for x in logit), "类别分数缺失或非有限")
        return logit.index(max(logit))
    return int(logit > 0)


def correct(logit, label):
    if isinstance(logit, list):
        check(type(label) is int and 0 <= label < len(logit), "标签超出词表或类别范围")
        return choice(logit) == label
    check(label in (0, 1) and math.isfinite(logit), "二分类标签或输出无效")
    return logit * (2 * label - 1) > 0


def diagnosis(d, row, tol):
    # 份额目标只约束指定头的指定键，不等同于任务必须满足的条件。
    p, w, cap = d["required"], d["weight"], d["ceiling"]
    base = correct(row["logit"], row["label"])
    fixed = correct(row["promote"]["logit"], row["label"])
    if cap is not None and cap + tol < p:
        return "架构上限低于份额目标"
    if abs(w - p) <= tol or (cap is not None and abs(cap - p) <= tol):
        return "数值临界，证据不足"
    if w < p:
        if cap is not None and not base and fixed:
            return "当前头未达到可行份额，干预后答对（训练不足的线索）"
        return "未达到份额目标，原因证据不足"
    if not base:
        return "份额达标仍答错，需检查值向量和后续读取"
    return "份额达标且答对"


def audit_projection(row, site, dtype):
    """用 Python 双精度从原始 V、基线分布和约定份额复算，独立于 torch 与执行器。"""
    w, visible, values = row["weights"], row["visible"], row["values"]
    target, dim = visible.index(site["target"]), len(row["query_vector"])
    mass = math.fsum(w[:target] + w[target + 1:])
    tol = TOLERANCE[dtype]

    def vector(v):
        return len(v) == dim and all(type(x) in (int, float) and math.isfinite(x) for x in v)

    check(type(row["length"]) is int and ("input_ids" not in row or row["length"] == len(row["input_ids"])),
          "序列长度与输入不符")
    check(dim and mass > 0 and len(values) == len(w) and all(map(vector, values)), "干预 V 或非目标质量无效")
    for arm in (None, "promote", "erase"):
        a = row[arm] if arm else row
        weights = w
        if arm:
            p = site["required"] if arm == "promote" else 0.
            wanted = [p if i == target else x / mass * (1 - p) for i, x in enumerate(w)]
            dist = a["distribution"]
            check(len(dist) == row["length"] > visible[-1] and
                  all(type(x) in (int, float) and 0 <= x <= 1 and (x == 0 or i in visible)
                  for i, x in enumerate(dist)), "干预后的遮蔽或权重错误")
            weights = [dist[i] for i in visible]
            check(a["weight"] == weights[target] and abs(math.fsum(weights) - 1) <= tol and
                  all(abs(x - y) <= tol * max(y, 1e-5) + (6e-8 if dtype == "fp16" else 0)
                      for x, y in zip(weights, wanted)), "干预份额或其他键比例错误")
        check(vector(a["projected"]), "缺少实际投影向量或维度错误")
        for x, column in zip(a["projected"], zip(*values)):
            products = [u * v for u, v in zip(weights, column)]
            check(abs(x - math.fsum(products)) <= tol * max(1, math.fsum(map(abs, products))),
                  "实际投影向量与权重乘 V 不符")
        if arm:
            check(math.isclose(a["delta_context"], math.dist(row["projected"], a["projected"]),
                               rel_tol=1e-10, abs_tol=1e-12), "干预变化量与投影向量不符")


def analyze(raw):
    site, rows = raw["site"], raw["rows"]
    check(raw["schema"] == 1 and rows, "缺少探针数据或格式不符")
    check([r["id"] for r in rows] == raw["ids"] and len(set(raw["ids"])) == len(rows),
          "样本遗漏、重复或顺序改变")
    tol = tolerance(site, raw["dtype"])
    counts, details = Counter(), []
    for r in rows:
        for out in (r, r["promote"], r["erase"]):
            score = out["logit"]
            check((isinstance(score, list) and len(score) == site["classes"]) if "classes" in site
                  else type(score) in (float, int), "输出类别数与预定任务不符")
        d = bounds(r, site, raw["dtype"])
        if "intervention_check" in site:
            check(site["intervention_check"] == "projection-v1", "未知干预规则")
            audit_projection(r, site, raw["dtype"])
        if "context_atol" in site:
            limit = TOLERANCE[raw["dtype"]]
            check(site["context_atol"][raw["dtype"]] == limit and 0 <= r["context_abs_error"] <= limit,
                  "投影输入重建误差不合格")
            d["context_abs_error"] = r["context_abs_error"]
        check(r["promote"]["target"] == site["required"] and r["erase"]["target"] == 0,
              "干预未按预定份额执行")
        for arm in ("promote", "erase"):
            a = r[arm]
            check(abs(a["weight"] - a["target"]) <= tol, "干预后的份额未达要求")
            check(math.isfinite(a["delta_context"]) and a["delta_context"] >= 0, "干预分量无效")
            correct(a["logit"], r["label"])
        d["diagnosis"] = diagnosis(d, r, tol)
        counts[d["diagnosis"]] += 1
        details.append(dict(id=r["id"], **d))
    outcomes = {}
    for arm in ("baseline", "promote", "erase"):
        def score(r):
            return r["logit"] if arm == "baseline" else r[arm]["logit"]
        changes = [max(abs(a-b) for a,b in zip(score(r), r["logit"])) if isinstance(score(r), list)
                   else score(r) - r["logit"] for r in rows]
        good = sum(correct(score(r), r["label"]) for r in rows)
        outcomes[arm] = dict(correct=good, total=len(rows), accuracy=good / len(rows),
                             flips=sum(choice(score(r)) != choice(r["logit"]) for r in rows),
                             max_abs_delta=max(map(abs, changes)),
                             mean_abs_delta=math.fsum(map(abs, changes)) / len(rows))
    return dict(outcomes=outcomes, counts=dict(counts), tolerance=tol, details=details)
