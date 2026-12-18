"""直接测量中间值。自动发现的候选只用于诊断，显式登记的性质才是核验条件。"""
import numpy as np

from .model_graph import Unsupported

PROPERTIES = ("unit_sum", "nonnegative", "at_most_one", "causal")


def register(graph, requires):
    nodes = {r["name"]: r for r in graph.get("nodes", [])}
    sites = {f"weights/{i}" for i in range(graph.get("decoder", {}).get("depth", 0))}
    for row in nodes.values():
        if row["op"] != "matmul" or not row["args"] or not isinstance(row["args"][0], dict):
            continue
        name = row["args"][0].get("ref")
        parent = nodes.get(name)
        if parent and parent["op"] in {"softmax", "sigmoid", "tril", "square", "relu", "pow", "mul"}:
            if len(parent["output"].get("shape", [])) >= 2:
                sites.add(name)
    if not isinstance(requires, list):
        raise Unsupported("性质依赖必须是数组")
    seen = set()
    for req in requires:
        if not (isinstance(req, dict) and set(req) == {"claim", "site", "properties"} and
                all(isinstance(req[k], str) and req[k].strip() for k in ("claim", "site")) and
                isinstance(req["properties"], list) and req["properties"] and
                all(p in PROPERTIES for p in req["properties"]) and
                len(set(req["properties"])) == len(req["properties"])):
            raise Unsupported("无效的性质依赖，需要 claim、site 和非空 properties")
        site = req["site"]
        for prop in req["properties"]:
            key = (req["claim"], site, prop)
            if key in seen:
                raise Unsupported(f"性质依赖重复 {key}")
            seen.add(key)
        if site not in sites:
            layout = nodes.get(site, {}).get("output")
            if not isinstance(layout, dict) or len(layout["shape"]) < 2:
                raise Unsupported(f"性质依赖 {site} 缺少可读取的矩阵节点")
            sites.add(site)
    graph.update(sites=sorted(sites), requires=requires)


def observe(graph, values, tol, checks):
    records = {}
    for site in graph.get("sites", []):
        x = values[site]
        if x.ndim < 2 or not x.size or not np.isfinite(x).all():
            raise Unsupported(site + " 缺少有限的矩阵观测")
        mass = x.sum(axis=-1, dtype=np.float64)
        i = np.unravel_index(abs(mass - 1).argmax(), mass.shape)
        low, high = float(x.min()), float(x.max())
        future = float(abs(np.triu(x, 1)).max())
        worst = float(mass[i])
        props = dict(unit_sum=abs(worst - 1) <= tol, nonnegative=low >= 0,
                     at_most_one=high <= 1, causal=future == 0)
        records[site] = dict(min=low, max=high, row_sum=worst, row=list(map(int, i)),
                             future=future, sum_atol=tol, holds=props)
        for req in graph["requires"]:
            if req["site"] == site:
                for key in req["properties"]:
                    checks.append(dict(node=f"property/{site}/{key}", claim=req["claim"],
                                       observed=props[key], expected=True, match=props[key]))
    return records
