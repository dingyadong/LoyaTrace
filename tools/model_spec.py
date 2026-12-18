"""独立数学规范。只读图的外部签名，不从 FX 节点推导要证明的运算。"""
import math

import numpy as np

from .model_graph import Unsupported


# 参数个数只计张量。其余参数分别处理，不允许插入原始 Lean 代码。
OPS = {
    "add": ("residual", 2), "mm": ("product", 2), "relu": ("relu", 1),
    "linear": ("linear", 3), "layer_norm": ("norm", 3),
    "softmax": ("rows", 1), "attention": ("attention", 3),
    "transpose": ("transposed", 1), "scale": ("scaled", 1), "mul": ("hadamard", 2),
    "sub": ("difference", 2), "square": ("squared", 1), "tril": ("lower", 1),
    "sigmoid": ("logistic", 1), "silu": ("silu", 1),
}


def expect(condition, message):
    if not condition:
        raise Unsupported("独立规范 " + message)


def constant(x):
    expect(type(x) in (float, int) and math.isfinite(x), "常数必须是有限实数")
    a, b = x.as_integer_ratio()
    return f"(({a} : ℝ) / {b})"


def dimensions(op, shapes):
    x, *other = shapes
    expect(len(x) == 2, op + " 首参数需要矩阵")
    m, n = x
    if op == "mm":
        y, = other
        expect(len(y) == 2 and y[0] == n, "矩阵共享维度不符")
        return [m, y[1]]
    if op == "linear":
        w, b = other
        expect(len(w) == 2 and w[1] == n and b == [w[0]], "线性层维度不符")
        return [m, w[0]]
    if op == "attention":
        k, v = other
        expect(len(k) == len(v) == 2 and k[1] == n and k[0] == v[0], "注意力维度不符")
        return [m, v[1]]
    if op == "transpose":
        return [n, m]
    if op in ("add", "sub", "mul"):
        expect(other == [x], "逐元素运算维度不符")
    if op == "layer_norm":
        expect(other == [[n], [n]], "归一化参数维度不符")
    return x


def independent(spec, graph, arguments):
    expect(isinstance(spec, dict) and set(spec) == {
        "question", "assumptions", "bindings", "aliases", "nodes", "output"}, "字段缺失或多余")
    expect(isinstance(spec["question"], str) and spec["question"].strip(), "须有原始问题")
    expect(spec["assumptions"] == graph["assumptions"], "假设与模型声明不同")
    expected = {"input:" + r["name"]: ["input", r["output"]["shape"]]
                for r in graph["nodes"] if r["op"] == "placeholder"}
    aliases = {}
    for name, attr in graph["state"].items():
        if name == attr["alias"]:
            expected["state:" + name] = [attr["role"], attr["shape"]]
        else:
            aliases["state:" + name] = "state:" + attr["alias"]
    bindings = spec["bindings"]
    expect(bindings == expected and bindings.keys() == arguments.keys() and
           all(type(n) is int and n > 0 for _, shape in bindings.values() for n in shape),
           "输入、参数角色、维度或未使用参数不符")
    expect(spec["aliases"] == aliases, "参数共享关系不符")
    expect(isinstance(spec["nodes"], list) and spec["nodes"], "缺少计算步骤")
    symbols = {name: v[0] for name, v in arguments.items()}
    shapes = {name: shape for name, (_, shape) in bindings.items()}
    for name, origin in aliases.items():
        symbols[name], shapes[name] = symbols[origin], shapes[origin]
    terms, used, mapping = [], set(), {}
    for i, row in enumerate(spec["nodes"]):
        expect(isinstance(row, list) and len(row) >= 3, f"第 {i+1} 步格式不符")
        key, op, *args = row
        expect(isinstance(key, str) and key.isidentifier() and key not in symbols, "步骤名称无效或重复")
        expect(isinstance(op, str) and op in OPS, f"不支持的算子 {op}")
        name, size = OPS[op]
        refs, extras = args[:size], args[size:]
        expect(len(refs) == size and all(isinstance(r, str) and r in symbols for r in refs),
               key + " 引用未知变量或参数数目不符")
        used.update(refs)
        shape = dimensions(op, [shapes[r] for r in refs])
        params = [symbols[r] for r in refs]
        if op in ("softmax", "attention"):
            expect(len(extras) == (2 if op == "attention" else 1) and type(extras[0]) is bool,
                   key + " 需要显式因果开关与相应参数")
            params = [str(extras[0]).lower(), *map(constant, extras[1:]), *params]
        elif op == "tril":
            expect(len(extras) == 1 and type(extras[0]) is int, "须显式指定下三角整数偏移")
            params.insert(0, f"({extras[0]} : Int)")
        elif op == "scale":
            expect(len(extras) == 1, "须显式指定缩放因子")
            params.insert(0, constant(extras[0]))
        elif op == "layer_norm":
            expect(len(extras) == 1, "须显式指定 epsilon")
            params.append(constant(extras[0]))
            expect(extras[0] > 0, "epsilon 必须为正")
        else:
            expect(not extras, key + " 存在未处理的参数")
        var = "r" + str(i)
        term = f"Reference.{name} " + " ".join(params)
        mapping[key] = dict(variable=var, term=term, shape=shape)
        terms.append(f"  let {var} : Grid {shape[0]} {shape[1]} := {term}")
        symbols[key], shapes[key] = var, shape
    out = spec["output"]
    expect(isinstance(out, str) and out in mapping and set(symbols) == used | {out},
           "输出无效或存在与输出无关的步骤、输入或权重")
    expect(shapes[out] == graph["nodes"][-1]["output"]["shape"], "输出形状不同")
    params = " ".join(f"({p} : {t})" for p, t in arguments.values())
    m, n = shapes[out]
    code = f"def Independent {params} : Grid {m} {n} :=\n" + "\n".join(terms) + f"\n  {symbols[out]}\n\n"
    return code, dict(source=spec, nodes=mapping, arguments=arguments)


def evaluate(spec, inputs, params):
    """只计算通过 independent 检查的外部规范。输入按占位符名称绑定。"""
    env = {"input:" + name: x for name, x in inputs.items()}
    env.update({"state:" + name: x for name, x in params.items()})
    for alias, origin in spec["aliases"].items():
        env[alias] = env[origin]

    def rows(scores, causal):
        if causal:
            scores = np.where(np.tri(*scores.shape, dtype=bool), scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    for key, op, *args in spec["nodes"]:
        count = OPS[op][1]
        x, *other = [env[name] for name in args[:count]]
        if op == "add":
            value = x + other[0]
        elif op == "sub":
            value = x - other[0]
        elif op == "mul":
            value = x * other[0]
        elif op == "transpose":
            value = x.T
        elif op == "scale":
            value = args[-1] * x
        elif op == "square":
            value = x * x
        elif op == "tril":
            value = np.where(np.tri(*x.shape, k=args[-1], dtype=bool), x, 0.)
        elif op in ("sigmoid", "silu"):
            logistic = np.exp(-np.logaddexp(0., -x))
            value = logistic if op == "sigmoid" else x * logistic
        elif op == "mm":
            value = x @ other[0]
        elif op == "relu":
            value = np.where(x >= 0, x, 0.)
        elif op == "linear":
            w, b = other
            value = b + x @ w.T
        elif op == "layer_norm":
            w, b = other
            c = x - x.mean(axis=1, keepdims=True)
            value = w * (c / np.sqrt((c*c).mean(axis=1, keepdims=True) + args[-1])) + b
        elif op == "softmax":
            value = rows(x, args[-1])
        elif op == "attention":
            k, v = other
            value = rows((x @ k.T) * args[-1], args[-2]) @ v
        else:
            raise Unsupported("独立数值规范未覆盖 " + op)
        env[key] = value
    return env[spec["output"]]
