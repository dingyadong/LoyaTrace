"""Llama/Qwen2 的真实 ATen 执行路径，另用 fp64 从权重重建前向。"""
from collections import Counter
from importlib.metadata import version
from math import isfinite

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from pytorch_bridge.probe import digest
from .model_replay import LAST_TOKEN
from .model_graph import Unsupported, array, describe, source, state
from .model_tests import SEED, compare

FAMILIES = {"LlamaForCausalLM": "llama", "Qwen2ForCausalLM": "qwen2"}
# 分类仅用于定位和拒绝未覆盖算子，不据此断言整段图等价。
OPS = set("""
view.default _unsafe_view.default mul.Tensor add.Tensor t.default mm.default addmm.default
expand.default transpose.int unsqueeze.default slice.Tensor clone.default cat.default bmm.default
pow.Tensor_Scalar mean.dim rsqrt.default neg.default alias.default _softmax.default silu.default
arange.default sub.Tensor select.int bitwise_and.Tensor index.Tensor embedding.default arange.start
ne.Scalar cumsum.default add_.Tensor new_ones.default le.Tensor eq.Tensor lift_fresh_copy.default
scalar_tensor.default where.self _to_copy.default cos.default sin.default
sigmoid.default relu.default
""".split())


def batches(case):
    if "bridge" in case:
        data = case["bridge"]["batches"]
        if not data or len(case["inputs"]) != 1 or not torch.equal(case["inputs"][0], data[0][1][0]):
            raise Unsupported("解码器首条输入不符")
        return data
    return [(["input"], case["inputs"], None)]


def shape_spec(model):
    c = model.config
    family = FAMILIES[type(model).__name__]
    if (c.model_type != family or c._attn_implementation != "eager" or c.use_cache or
            any(layer.training for layer in model.modules()) or c.hidden_act != "silu" or
            getattr(c, "rope_scaling", None) or getattr(c, "rope_interleaved", False) or
            getattr(c, "partial_rotary_factor", 1.) != 1. or getattr(c, "use_sliding_window", False) or
            set(getattr(c, "layer_types", None) or []) - {"full_attention"}):
        raise Unsupported("解码器限 eval、eager 全因果注意力、无缓存、默认全维 RoPE 与 SiLU")
    h, k, w = c.num_attention_heads, c.num_key_value_heads, c.hidden_size
    d = getattr(c, "head_dim", None) or w // h
    if not (h >= k > 0 and h % k == 0 and d > 0 and d % 2 == 0 and c.num_hidden_layers > 0):
        raise Unsupported("未覆盖的分组或旋转维度")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise Unsupported("解码器当前仅校准了 fp32 权重")
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    if tied != c.tie_word_embeddings:
        raise Unsupported("嵌入与输出权重的绑定和配置不一致")
    return dict(family=family, depth=c.num_hidden_layers, width=w, intermediate=c.intermediate_size,
                heads=h, kv=k, dim=d, vocab=c.vocab_size, theta=float(c.rope_theta), eps=float(c.rms_norm_eps),
                scale=d ** -.5, tied=tied, qkv_bias=family == "qwen2" or getattr(c, "attention_bias", False),
                o_bias=getattr(c, "attention_bias", False), mlp_bias=getattr(c, "mlp_bias", False),
                semantics="eval, eager, no cache/padding, positions 0..n-1, full causal mask, split-half RoPE",
                reference="independent fp64 formulas and separate fp32 order, eager vs ATen exactly",
                atol=5e-5, rtol=5e-5)


def layer_rule(cfg, layer):
    return cfg.get("attention", {}).get("layers", {}).get(str(layer), dict(normalizer="softmax", scale=cfg["scale"]))


def set_attention(cfg, spec):
    if not (isinstance(spec, dict) and set(spec) == {"question", "default", "layers"}
            and isinstance(spec["question"], str) and spec["question"].strip() and spec["default"] == "standard"
            and isinstance(spec["layers"], dict) and spec["layers"]):
        raise Unsupported("须独立指定研究问题、默认 standard 和逐层注意力公式")
    for i, item in spec["layers"].items():
        if not (i in {str(j) for j in range(cfg["depth"])} and isinstance(item, dict)
                and set(item) == {"normalizer", "scale"}
                and item["normalizer"] in ("softmax", "sigmoid", "relu_square")
                and type(item["scale"]) in (float, int) and isfinite(item["scale"])):
            raise Unsupported(f"第 {i} 层的缩放或权重公式无效")
    cfg["attention"] = spec


def score_path(node):
    """从实际权重沿实参反查掩码、缩放与打分。不能从声明填补图中缺失的运算。"""
    kind = str(node.target)
    if kind == "aten._softmax.default":
        add, dim, half_to_float = node.args
        normalizer = "softmax"
    elif kind == "aten.sigmoid.default":
        add, = node.args
        dim, half_to_float, normalizer = None, False, "sigmoid"
    else:
        if len(node.users) != 1:
            raise Unsupported("解码器 ReLU 权重没有唯一平方节点")
        squared, = node.users
        if not (str(squared.target) == "aten.pow.Tensor_Scalar" and squared.args[1] == 2 or
                str(squared.target) == "aten.mul.Tensor" and squared.args == (node, node)):
            raise Unsupported("未识别的 ReLU 注意力变体")
        add, = node.args
        node = squared
        dim, half_to_float, normalizer = None, False, "relu_square"
    if str(add.target) != "aten.add.Tensor":
        raise Unsupported("注意力权重未经过显式掩码加法")
    mul, mask = add.args
    if str(mul.target) != "aten.mul.Tensor" or type(mul.args[1]) not in (int, float):
        raise Unsupported("无法定位明确的注意力缩放常数")
    dot = mul.args[0]
    while str(dot.target) in ("aten._unsafe_view.default", "aten.view.default"):
        dot = dot.args[0]
    if str(dot.target) != "aten.bmm.default" or half_to_float:
        raise Unsupported("打分并非已支持的逐头矩阵乘或精度已变")
    return dict(dot=dot.name, scale_node=mul.name, scale=mul.args[1], mask=mask.name, add=add.name,
                 weights=node.name, normalizer=normalizer, axis=dim)


def graph_record(gm, names, cfg, gaps):
    nodes, ops, parameters, scores = [], Counter(), set(), []
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        rec = dict(name=node.name, kind=node.op, expression=node.format_node())
        if isinstance(val, torch.Tensor):
            rec.update(shape=list(val.shape), dtype=str(val.dtype), device=str(val.device))
        if node.op == "get_attr":
            t = getattr(gm, node.target)
            if id(t) in names:
                rec["parameter"] = names[id(t)]
                parameters.add(rec["parameter"])
            elif t.numel() == 1:
                rec["constant"] = t.item()
            else:
                gaps.append(f"{node.name} 未绑定的张量 {list(t.shape)}")
        elif node.op == "call_function":
            op = str(node.target).removeprefix("aten.")
            rec["operator"] = op
            ops[op] += 1
            if op in ("_softmax.default", "sigmoid.default", "relu.default"):
                scores.append(score_path(node))
        elif node.op not in ("placeholder", "output"):
            gaps.append(f"{node.name} 未覆盖的图节点 {node.op}")
        nodes.append(rec)
    gaps.extend("未覆盖的解码器算子 " + s for s in sorted(ops.keys() - OPS))
    n = cfg["depth"]
    if len(scores) != n:
        gaps.append(f"逐层注意力预期 {n} 实际 {len(scores)}")
    for op, count in [("embedding.default", 1), ("silu.default", n),
                      ("rsqrt.default", 2*n + 1), ("bmm.default", 2*n + 1),
                      ("cos.default", 1), ("sin.default", 1)]:
        if ops[op] != count:
            gaps.append(f"{op} 预期 {count} 实际 {ops[op]}")
    gaps.extend("未定位参数或缓冲区 " + s for s in sorted(set(names.values()) - parameters))
    return dict(nodes=nodes, operators=dict(ops), scores=scores)


@torch.no_grad()
def capture_decoder(case, attention=None):
    if any(k in case for k in ("extensions", "target", "optimizer", "amp", "training_steps")):
        raise Unsupported("解码器后端只核对前向，未覆盖自定义运算和训练过程")
    m = case["model"]
    cfg = shape_spec(m)
    if attention is not None:
        set_attention(cfg, attention)
    desc = describe(m)
    if any(v["alias"] != v["storage"] for v in desc.values()):
        raise Unsupported("不同对象共享存储，尚未验证解码器视图语义")
    names = {id(t): desc[k]["alias"] for k, t in state(m).items()}
    graphs, runners, gaps, inputs = {}, {}, [], []
    for ids, args, y in batches(case):
        x, = args
        if x.ndim != 2 or x.shape[0] != 1 or x.dtype != torch.long or len(ids) != 1 or not (
                2 <= x.shape[1] <= m.config.max_position_embeddings and x.min() >= 0 and x.max() < cfg["vocab"]):
            raise Unsupported("要求单段无填充的合法词元序列，长度至少 2")
        length = str(x.shape[1])
        inputs.append(dict(id=ids[0], length=int(length), tokens=digest([("tokens", x)]),
                           label=y.item() if y is not None else None))
        if length not in runners:
            original = x.clone()
            gm = make_fx(lambda tokens: m(tokens).logits, tracing_mode="real")(x)
            if not torch.equal(x, original):
                gaps.append("跟踪期间词元改变")
            graphs[length] = graph_record(gm, names, cfg, gaps)
            runners[length] = gm
    if any(layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks for layer in m.modules()):
        gaps.append("模型带有契约外 Hook")
    if describe(m) != desc:
        gaps.append("跟踪期间解码器权重或缓冲区改变")
    graph = dict(decoder=cfg, inputs=inputs, graphs=graphs, state=desc, transformers=version("transformers"),
                 source=source(type(m)),
                 overrides={str(i): source(layer.self_attn.forward) for i, layer in enumerate(m.model.layers)
                            if "forward" in vars(layer.self_attn)})
    return runners, graph, list(dict.fromkeys(gaps))


def reference(m, x, cfg, intervention=None, *, fp32=False):
    """独立写出前向公式。仅共享张量基础运算，不用 HF 的模块、旋转、掩码或注意力函数。"""
    h, d, k = cfg["heads"], cfg["dim"], cfg["kv"]
    n = x.shape[1]
    p = dict(m.named_parameters(remove_duplicate=False))
    used = set()

    def weight(name):
        used.add(name)
        return p[name] if fp32 else p[name].double()

    def affine(z, name, bias=False):
        y = z @ weight(name + ".weight").T
        return y + weight(name + ".bias") if bias else y

    def rms(z, name):
        v = (z*z).mean(-1, keepdim=True) + cfg["eps"]
        unit = z * torch.rsqrt(v) if fp32 else z / torch.sqrt(v)
        return unit * weight(name + ".weight")

    position = torch.arange(n, device=x.device, dtype=torch.double)
    j = torch.arange(d//2, device=x.device, dtype=torch.double)
    if fp32:
        # 与 HF 相同，默认频率在模型构造时以 CPU fp32 生成。
        inv = 1. / cfg["theta"] ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
        angle = position[:, None].float() * inv.to(x.device)
    else:
        angle = position[:, None] / cfg["theta"] ** (2*j/d)
    cos, sin = angle.cos(), angle.sin()

    def rotate(z):
        a, b = z.chunk(2, -1)
        return torch.cat([a*cos - b*sin, b*cos + a*sin], -1)

    out = {}
    z = weight("model.embed_tokens.weight")[x[0]]
    for i in range(cfg["depth"]):
        prefix = f"model.layers.{i}."
        a = prefix + "self_attn."
        u = rms(z, prefix + "input_layernorm")

        def proj(key, heads):
            v = affine(u, a + key + "_proj", cfg["qkv_bias"]).reshape(n, heads, d)
            return v.permute(1, 0, 2).repeat_interleave(h // heads, dim=0)

        q, keys, v = rotate(proj("q", h)), rotate(proj("k", k)), proj("v", k)
        rule = layer_rule(cfg, i)
        scores = (q @ keys.transpose(-1, -2)) * rule["scale"]
        scores.masked_fill_(position[:, None] < position, -torch.inf)
        if rule["normalizer"] == "sigmoid":
            weights = torch.sigmoid(scores) if fp32 else torch.exp(-torch.logaddexp(-scores, torch.zeros_like(scores)))
        elif rule["normalizer"] == "relu_square":
            weights = torch.relu(scores).square() if fp32 else scores.clamp_min(0) ** 2
        elif fp32:
            weights = torch.softmax(scores, -1)
        else:
            exp = (scores - scores.amax(-1, keepdim=True)).exp()
            weights = exp / exp.sum(-1, keepdim=True)
        if intervention and intervention[0]["layer"] == prefix[:-1]:
            site, value = intervention
            row = weights[site["head"], site["query"]]
            row[site["target"]] = 0
            row.copy_(row / row.sum() * (1. - value))
            row[site["target"]] = value
        out[f"weights/{i}"] = weights
        context = (weights @ v).transpose(0, 1).reshape(n, h*d)
        z = z + affine(context, a + "o_proj", cfg["o_bias"])
        v = rms(z, prefix + "post_attention_layernorm")
        mlp = prefix + "mlp."
        gate = affine(v, mlp + "gate_proj", cfg["mlp_bias"])
        up = affine(v, mlp + "up_proj", cfg["mlp_bias"])
        activated = torch.nn.functional.silu(gate) if fp32 else gate / (1 + (-gate).exp())
        z = z + affine(activated * up, mlp + "down_proj", cfg["mlp_bias"])
        out[f"hidden/{i}"] = z
    out["logits"] = affine(rms(z, "model.norm"), "lm_head")
    if used != p.keys():
        raise Unsupported("参考表达式未使用参数 " + ", ".join(sorted(p.keys() - used)))
    return out


def measure(m, x, site=None):
    """记录未干预的每层输出，接入实验时再在同一模型上执行两次原干预。"""
    from pytorch_bridge.intervene import run_arm
    out, handles, tap = {}, [], {}

    def hook(key, fn):
        def save(module, args, result):
            if key in out:
                raise Unsupported(key + " 重复执行")
            out[key] = fn(result)
        return save

    def capture_context(module, args):
        tap["context"], = args

    for i, layer in enumerate(m.model.layers):
        handles.append(layer.register_forward_hook(hook(f"hidden/{i}", lambda z: z[0])))
        handles.append(layer.self_attn.register_forward_hook(hook(f"weights/{i}", lambda z: z[1][0])))
    if site:
        att = m.get_submodule(site["layer"]).self_attn
        handles.append(att.o_proj.register_forward_pre_hook(capture_context))
        handles.append(att.v_proj.register_forward_hook(hook("v", lambda z: z)))
    try:
        out["logits"] = m(x).logits[0]
    finally:
        for handle in handles:
            handle.remove()
    if site:
        h = site["head"]
        ws = out["weights/" + site["layer"].split(".")[-1]][h, site["query"]].unsqueeze(0)
        v = out.pop("v").unflatten(-1, (site["kv_heads"], site["head_dim"]))
        values = v[:, :, h // (site["heads"] // site["kv_heads"])]
        forward = lambda: m(x).logits[:, -1]
        for arm, value in (("promote", site["required"]), ("erase", 0.)):
            result, = run_arm(forward, att.o_proj, site, tap["context"], ws, values, value)
            out[arm] = result["logit"]
    return out


def check_tensor(label, observed, ref, cfg):
    # 逐元素判据。保留最大绝对差与最接近/超过容差的两个位置。
    a, b = array(observed), array(ref)
    check, = compare(label, a, b, cfg["atol"])
    if a.shape == b.shape:
        import numpy as np
        if label in LAST_TOKEN:
            def top(x):
                return int(x.reshape(-1, x.shape[-1])[-1].argmax())
            check["top1"] = dict(observed=top(a), expected=top(b))
        ratio = np.abs(a - b) / (cfg["atol"] + cfg["rtol"] * np.abs(b))
        idx = np.unravel_index(ratio.argmax(), ratio.shape)
        same_token = "top1" not in check or check["top1"]["observed"] == check["top1"]["expected"]
        check.update(rtol=cfg["rtol"], match=bool(ratio[idx] <= 1 and same_token), max_ratio=float(ratio[idx]),
                     worst_index=list(map(int, idx)), worst_actual=float(a[idx]), worst_expected=float(b[idx]))
    return check


@torch.no_grad()
def search_decoder(case, runners, graph, rows):
    from .model_properties import observe
    m, cfg = case["model"], graph["decoder"]
    data = batches(case)
    examples = [(ids[0], x, i) for i, (ids, (x,), _) in enumerate(data)]
    first = examples[0][1]
    rng = torch.Generator().manual_seed(SEED)
    examples.extend([("zero", torch.zeros_like(first), None),
                     ("last", torch.full_like(first, cfg["vocab"] - 1), None),
                     ("random", torch.randint(cfg["vocab"], first.shape, generator=rng).to(first.device), None)])
    for key, x, i in examples:
        original = x.clone()
        site = case.get("_site") if i is not None else None
        actual = measure(m, x, site)
        fx = runners[str(x.shape[1])](x)
        checks = compare("eager/ATen", array(actual["logits"]), array(fx[0]), 0.)
        for layer, path in enumerate(graph["graphs"][str(x.shape[1])]["scores"]):
            rule = layer_rule(cfg, layer)
            checks += compare(f"score_scale/{layer}", path["scale"], rule["scale"], 0.)
            checks.append(dict(node=f"normalizer/{layer}", observed=path["normalizer"],
                               expected=rule["normalizer"], match=path["normalizer"] == rule["normalizer"]))
            if path["normalizer"] == "softmax":
                checks += compare(f"softmax_axis/{layer}", path["axis"] % 4, 3, 0.)
        same = reference(m, x, cfg, fp32=True)
        checks += [check_tensor("fp32/" + k, actual[k], v, cfg) for k, v in same.items()]
        ref = reference(m, x, cfg)
        checks += [check_tensor(k, actual[k], v, cfg) for k, v in ref.items()]
        if site:
            raw = case["_rows"][i]
            checks += compare("archive/baseline", array(actual["logits"][-1]), raw["logit"], 0.)
            for arm, value in (("promote", site["required"]), ("erase", 0.)):
                checks += compare("archive/" + arm, actual[arm], raw[arm]["logit"], 0.)
                for tag, same_precision in [("fp32/", True), ("reference/", False)]:
                    y = reference(m, x, cfg, (site, value), fp32=same_precision)["logits"][-1]
                    checks.append(check_tensor(tag + arm, y.new_tensor(actual[arm]), y, cfg))
        if not torch.equal(x, original):
            raise Unsupported("执行期间修改输入")
        properties = observe(graph, {s: array(actual[s]) for s in graph.get("sites", [])}, cfg["atol"], checks)
        rows.append(dict(case=key, properties=properties, checks=checks, failed=[v for v in checks if not v["match"]]))
    if describe(m) != graph["state"]:
        raise Unsupported("执行期间改变了参数或缓冲区")


def link_decoder(case, plan, rows):
    from pytorch_bridge.adapters import llama
    from verify import require
    m, b = case["model"], case["bridge"]
    data = batches(case)
    ids = [key for (key,), _, _ in data]
    fingerprints = dict(state_sha256=digest(m.state_dict().items()),
                        inputs_sha256=digest((str((names, i)), t) for names, args, y in data
                                             for i, t in enumerate((*args, y))))
    cfg, site = shape_spec(m), plan["site"]
    require(plan["adapter"] == cfg["family"] == "llama" and b["dtype"] == "fp32" and
            plan["inputs"]["files"]["pytorch_bridge/adapters/llama.py"] == source(llama.prepared)["sha256"]
            and plan["environment"]["packages"]["transformers"] == version("transformers") and
            plan["environment"]["device"] == next(m.parameters()).device.type and
            fingerprints == plan["tensors"][b["dtype"]], "解码器来源、设备、张量或依赖不同")
    require([r["id"] for r in rows] == ids == plan["ids"] and
            [r["label"] for r in rows] == plan["labels"] == [y.item() for _, _, y in data] and
            [r["input_ids"] for r in rows] == plan["tokens"] == [x[0].tolist() for _, (x,), _ in data],
            "解码器样本、标签或词元不符")
    require((site["heads"], site["kv_heads"], site["head_dim"]) == (cfg["heads"], cfg["kv"], cfg["dim"]),
            "实验与图中的注意力维度不同")
    case.update(_site=site, _rows=rows)
    return dict(dtype=b["dtype"], tensors=fingerprints, ids=ids, site=site,
                scope="核对基线、提高与清零三臂的逐题末位全词表输出，并以独立 fp64 前向对照，详见 tests")
