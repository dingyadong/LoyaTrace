"""可信本地模型的 FX 快照。节点顺序、常量、关键字、共享和可训练性均进入契约。"""
import inspect
import math
import operator
import re
from pathlib import Path

import numpy as np
import torch
from torch import fx, nn
import torch.nn.functional as F

from pytorch_bridge.probe import digest
from verify import sha


class Unsupported(ValueError):
    """保留未覆盖的机制。"""


FUNCTIONS = {
    operator.add: "add", torch.add: "add", operator.sub: "sub", torch.sub: "sub",
    operator.mul: "mul", torch.mul: "mul", operator.truediv: "div", torch.div: "div",
    operator.matmul: "matmul", torch.matmul: "matmul", torch.mm: "matmul", torch.bmm: "matmul",
    operator.getitem: "getitem", torch.transpose: "transpose", torch.reshape: "reshape",
    torch.relu: "relu", F.relu: "relu", F.silu: "silu", F.gelu: "gelu", torch.tanh: "tanh",
    torch.sigmoid: "sigmoid", torch.cos: "cos", torch.sin: "sin",
    torch.tril: "tril", torch.triu: "triu", torch.square: "square", torch.pow: "pow", operator.pow: "pow",
    torch.sum: "sum", torch.mean: "mean", torch.exp: "exp", torch.sqrt: "sqrt", torch.rsqrt: "rsqrt",
    torch.abs: "abs", operator.neg: "neg", torch.neg: "neg", torch.log: "log", torch.log1p: "log1p",
    torch.einsum: "einsum", torch.outer: "outer", torch.stack: "stack",
    F.normalize: "normalize", F.layer_norm: "layer_norm", F.linear: "linear",
    F.softmax: "softmax", torch.softmax: "softmax", F.scaled_dot_product_attention: "sdpa",
    torch.cat: "cat", torch.unsqueeze: "unsqueeze", torch.squeeze: "squeeze", torch.chunk: "chunk",
}
METHODS = {"add", "sub", "mul", "div", "matmul", "transpose", "t", "reshape", "view", "relu",
           "tril", "triu", "square", "pow", "sum", "mean", "exp", "sqrt", "rsqrt", "abs", "neg", "log", "log1p",
           "tanh", "sigmoid", "cos", "sin", "softmax", "permute", "squeeze", "unsqueeze", "chunk"}
MODULES = {nn.Linear: "linear", nn.ReLU: "relu", nn.Softmax: "softmax", nn.SiLU: "silu",
           nn.LayerNorm: "layer_norm", nn.GELU: "gelu", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid"}


def source(obj):
    path = inspect.getsourcefile(obj)
    if not path or not Path(path).is_file():
        raise Unsupported(f"缺少可复核源码 {obj}")
    return dict(file=Path(path).name, sha256=sha(Path(path).read_bytes()),
                line=inspect.getsourcelines(obj)[1])


def encode(x):
    if isinstance(x, fx.Node):
        return {"ref": x.name}
    if isinstance(x, tuple):
        return {"tuple": list(map(encode, x))}
    if isinstance(x, list):
        return list(map(encode, x))
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, slice):
        return {"slice": [x.start, x.stop, x.step]}
    if x is None or type(x) in (str, int, bool) or type(x) is float and math.isfinite(x):
        return x
    raise Unsupported(f"未建模常量 {x!r}")


def decode(x, env):
    if isinstance(x, list):
        return [decode(v, env) for v in x]
    if not isinstance(x, dict):
        return x
    if set(x) == {"ref"}:
        return env[x["ref"]]
    if set(x) == {"tuple"}:
        return tuple(decode(v, env) for v in x["tuple"])
    if set(x) == {"slice"}:
        return slice(*x["slice"])
    return {k: decode(v, env) for k, v in x.items()}


def layout(x):
    if isinstance(x, (tuple, list)):
        return [layout(v) for v in x]
    if not torch.is_tensor(x):
        raise Unsupported(f"未建模的输出类型 {type(x)}")
    return dict(shape=list(x.shape), dtype=str(x.dtype), device=str(x.device),
                stride=list(x.stride()), grad=x.requires_grad)


def array(t):
    if isinstance(t, (tuple, list)):
        return tuple(array(v) for v in t)
    if not torch.is_tensor(t) or not t.is_floating_point():
        raise Unsupported("目前数值对照只接收实浮点张量")
    return t.detach().cpu().double().numpy().copy()


def state(model):
    return dict(list(model.named_parameters(remove_duplicate=False)) +
                list(model.named_buffers(remove_duplicate=False)))


def describe(model):
    params = dict(model.named_parameters(remove_duplicate=False))
    seen, storage, data = {}, {}, {}
    for name, t in state(model).items():
        key = (str(t.device), t.untyped_storage().data_ptr())
        alias = seen.setdefault(id(t), name)
        data[name] = dict(**layout(t), role=("buffer" if name not in params else
                          "trainable" if t.requires_grad else "fixed"), alias=alias,
                          storage=storage.setdefault(key, name), offset=t.storage_offset(),
                          value=digest([(name, t)]))
    return data


def nodes(gm, extra, gaps):
    records = []
    for n in gm.graph.nodes:
        op, args, kw = n.op, list(n.args), dict(n.kwargs)
        target = str(n.target)
        if op == "call_function":
            target = getattr(n.target, "__module__", "") + "." + n.target.__qualname__
            op = FUNCTIONS.get(n.target) or ("custom:" + target if n.target in extra else None)
        elif op == "call_method":
            op = target if target in METHODS else None
        elif op == "call_module":
            m = gm.get_submodule(target)
            op = MODULES.get(type(m))
            if op in ("linear", "layer_norm"):
                if op == "layer_norm":
                    args.append(list(m.normalized_shape))
                args.extend({"state": target + "." + s} if getattr(m, s) is not None else None
                            for s in ("weight", "bias"))
                if op == "layer_norm":
                    kw["eps"] = m.eps
            elif op == "softmax":
                kw["dim"] = m.dim
            elif op == "gelu":
                kw["approximate"] = m.approximate
            elif getattr(m, "inplace", False):
                op = None
        if op is None:
            gaps.append(f"{n.name} 未支持 {n.op} {target}")
        locations = [dict(file=Path(p).name, line=int(i)) for p, i in
                     re.findall(r'File "([^"]+)", line (\d+), in forward', n.stack_trace or "")]
        records.append(dict(name=n.name, op=op or "unsupported", kind=n.op, target=target, locations=locations,
                            args=encode(args), kwargs=encode(kw),
                            uses=[v.name for v in n.users],
                            scope=list(n.meta.get("nn_module_stack", {})),
                            expression=n.format_node()))
    return records


class Capture(fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        self.shapes[n.name] = layout(out)
        self.values[n.name] = array(out)
        return out

    def collect(self, xs):
        self.values, self.shapes = {}, {}
        self.run(*xs)
        return self.values


def trace(model, inputs, extensions, gaps):
    for operation, reference in extensions.items():
        if operation in FUNCTIONS or operation is reference or not callable(reference):
            raise Unsupported("扩展须为新算子并提供单独的参考函数，不能替换内置规则")
    sources = {}
    for name, m in model.named_modules(remove_duplicate=False):
        if not type(m).__module__.startswith("torch.nn."):
            sources[name] = source(type(m))
        if "forward" in vars(m):
            sources[name + ":forward"] = source(m.forward)
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
            gaps.append(f"{name} 含未展开的 Hook")
    attrs = describe(model)
    original_inputs = digest([(str(i), v) for i, v in enumerate(inputs)])
    if any(v["alias"] != v["storage"] for v in attrs.values()):
        gaps.append("不同对象共用存储，尚未验证视图更新语义")
    tracer = fx.Tracer()
    tracer.record_stack_traces = True
    gm = fx.GraphModule(model, tracer.trace(model))
    records = nodes(gm, extensions, gaps)
    for fn in extensions:
        key = "custom:" + fn.__module__ + "." + fn.__qualname__
        if not any(row["op"] == key for row in records):
            gaps.append("扩展未在图中出现 " + key)
    runner = Capture(gm)
    runner.collect(inputs)
    for r in records:
        r["output"] = runner.shapes[r["name"]]
        if r["op"] == "get_attr" and r["target"] not in attrs:
            gaps.append(r["name"] + " 包含 FX 内联常量，来源或运行时依赖未确认")
    if attrs != describe(model):
        gaps.append("跟踪期间模型参数或缓冲区发生改变")
    if original_inputs != digest([(str(i), v) for i, v in enumerate(inputs)]):
        gaps.append("跟踪期间输入发生改变")
    used = {r["target"] for r in records if r["op"] == "get_attr"}
    used.update(v["state"] for r in records for v in r["args"] if isinstance(v, dict) and "state" in v)
    aliases = {attrs[name]["alias"] for name in used if name in attrs}
    unused = [name for name, info in attrs.items() if info["alias"] not in aliases]
    return runner, dict(nodes=records, state=attrs, unused=unused, inputs=layout(inputs),
                        input_hash=original_inputs,
                        training={k: m.training for k, m in model.named_modules()}, sources=sources,
                        extensions={fn.__module__ + "." + fn.__qualname__: dict(reference=source(ref), operation=source(fn))
                                    for fn, ref in extensions.items()})


def softmax(x, dim=None, *, _stacklevel=3, dtype=None):
    if type(dim) is not int or dtype is not None:
        raise Unsupported("Softmax 需要显式指定维度")
    e = np.exp(x - np.max(x, axis=dim, keepdims=True))
    return e / e.sum(axis=dim, keepdims=True)


def sdpa(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
    if dropout_p or enable_gqa or attn_mask is not None:
        raise Unsupported("SDPA 的 dropout、自定义掩码或 GQA 尚未在此解释器建模")
    s = (q @ np.swapaxes(k, -1, -2)) * (1 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if is_causal:
        s = np.where(np.tri(*s.shape[-2:], dtype=bool), s, -np.inf)
    return softmax(s, -1) @ v


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    axes = tuple(range(-len(normalized_shape), 0))
    d = x - x.mean(axis=axes, keepdims=True)
    y = d / np.sqrt((d ** 2).mean(axis=axes, keepdims=True) + eps)
    return y * (1 if weight is None else weight) + (0 if bias is None else bias)


def gelu(x, approximate="none"):
    if approximate != "none":
        raise Unsupported("尚未核对 GELU 近似式")
    return .5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def chunk(x, chunks, dim=0):
    step = math.ceil(x.shape[dim] / chunks)
    return tuple(np.split(x, range(step, x.shape[dim], step), axis=dim))


def normalize(x, p=2., dim=1, eps=1e-12, out=None):
    if out is not None:
        raise Unsupported("未建模 normalize 写入指定存储")
    return x / np.maximum(np.linalg.norm(x, ord=p, axis=dim, keepdims=True), eps)


def activation(x, inplace=False):
    if inplace:
        raise Unsupported("未建模原地修改")
    return x


def sigmoid(x):
    # 在饱和区也保持有限，避免直接 exp(-x) 溢出。
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


def reduce_ref(fn, x, dim=None, keepdim=False):
    axis = tuple(dim) if isinstance(dim, list) else dim
    return fn(x, axis=axis, keepdims=keepdim)


REFERENCE = {
    "add": lambda x, y, *, alpha=1: x + alpha * y, "sub": lambda x, y, *, alpha=1: x - alpha * y,
    "mul": operator.mul, "div": operator.truediv, "matmul": operator.matmul, "getitem": operator.getitem,
    "transpose": lambda x, dim0, dim1: np.swapaxes(x, dim0, dim1), "t": lambda x: x.T,
    "reshape": lambda x, *s: x.reshape(*s), "view": lambda x, *s: x.reshape(*s),
    "permute": lambda x, *axes: x.transpose(*axes), "unsqueeze": lambda x, dim: np.expand_dims(x, dim),
    "squeeze": lambda x, dim=None: np.squeeze(x, axis=dim), "chunk": chunk, "cat": lambda xs, dim=0: np.concatenate(xs, dim),
    "linear": lambda x, w, bias=None: x @ w.T + (0 if bias is None else bias),
    "relu": lambda x, inplace=False: np.maximum(activation(x, inplace), 0),
    "silu": lambda x, inplace=False: activation(x, inplace) * sigmoid(x),
    "sigmoid": sigmoid, "gelu": gelu, "tanh": np.tanh,
    "tril": lambda x, diagonal=0: np.tril(x, diagonal), "triu": lambda x, diagonal=0: np.triu(x, diagonal),
    "square": np.square, "pow": lambda x, exponent: np.power(x, exponent),
    "sum": lambda *a, **kw: reduce_ref(np.sum, *a, **kw),
    "mean": lambda *a, **kw: reduce_ref(np.mean, *a, **kw),
    "exp": np.exp, "sqrt": np.sqrt, "rsqrt": lambda x: 1 / np.sqrt(x),
    "abs": np.abs, "neg": np.negative, "log": np.log, "log1p": np.log1p,
    "einsum": np.einsum, "outer": np.outer, "stack": lambda xs, dim=0: np.stack(xs, axis=dim),
    "cos": np.cos, "sin": np.sin, "normalize": normalize, "layer_norm": layer_norm, "softmax": softmax, "sdpa": sdpa,
}


def interpret(records, params, xs, extensions):
    env = {}
    refs = {**REFERENCE, **{"custom:" + fn.__module__ + "." + fn.__qualname__: ref for fn, ref in extensions.items()}}
    inputs = iter(xs)
    for r in records:
        op = r["op"]
        if op == "placeholder":
            v = next(inputs)
        elif op == "get_attr":
            v = params[r["target"]]
        else:
            args = [params[a["state"]] if isinstance(a, dict) and "state" in a else decode(a, env)
                    for a in r["args"]]
            v = args[0] if op == "output" else refs[op](*args, **decode(r["kwargs"], env))
        env[r["name"]] = v
    return env
