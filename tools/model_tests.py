"""固定绝对阈值的有限反例搜索；训练用 NumPy 双步长差分并检查单侧斜率。"""
from copy import deepcopy

import numpy as np
import torch

from pytorch_bridge.probe import digest
from .model_graph import Unsupported, array, describe, interpret, state
from .model_properties import observe
from .model_replay import ATOL, TRAIN_ATOL

SEED = 417


def compare(label, actual, expected, tol):
    if isinstance(actual, tuple) or isinstance(expected, tuple):
        if not isinstance(actual, tuple) or not isinstance(expected, tuple) or len(expected) != len(actual):
            return [dict(node=label, difference="输出结构不同", match=False)]
        return [r for i, (x, y) in enumerate(zip(actual, expected)) for r in compare(f"{label}[{i}]", x, y, tol)]
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return [dict(node=label, difference="维度不同", observed=list(actual.shape),
                     expected=list(expected.shape), match=False)]
    if not actual.size or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise Unsupported(label + " 含非有限值或空张量")
    diff = np.abs(actual - expected)
    index = np.unravel_index(diff.argmax(), diff.shape)
    scale, error = abs(float(expected[index])), float(diff[index])
    relative = error / scale if scale else None
    if relative is not None and not np.isfinite(relative):
        relative = None
    diagnosis = ("绝对差超限，相对差在双精度舍入量级，原因未证实"
                 if error > tol and relative is not None and relative <= 16 * np.finfo(float).eps
                 else "绝对差超限" if error > tol else "绝对差在阈值内")
    return [dict(node=label, index=list(map(int, index)), observed=float(actual[index]),
                 expected=float(expected[index]), max_abs=error, relative_at_max=relative,
                 abs_diagnosis=diagnosis, atol=tol, match=bool(diff[index] <= tol))]


def cases(xs):
    rng = np.random.default_rng(SEED)
    yield "input", xs
    yield "zero", tuple(torch.zeros_like(x) for x in xs)
    yield "constant", tuple(torch.ones_like(x) for x in xs)
    for i, scale in enumerate([1e-4, 1., 4., 32.]):
        yield f"random{i}", tuple(x.new_tensor(rng.standard_normal(x.shape) * scale) for x in xs)


def parameters(model, graph):
    params = {}
    tensors = state(model)
    for name, item in graph["state"].items():
        if name == item["alias"]:
            params[name] = array(tensors[name])
        else:
            params[name] = params[item["alias"]]
    return params


def output_digests(case):
    """锁定原输入和输出的逐位指纹，不存原始张量或反序列化权重。"""
    def parts(v, key):
        if isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                yield from parts(item, key + "/" + str(i))
        else:
            if not torch.is_tensor(v) or not torch.isfinite(v).all():
                raise Unsupported("历史行为要求有限张量")
            yield key, v

    model = case["model"]
    before = describe(model)
    outputs = {}
    for tag, inputs in cases(case["inputs"]):
        x = digest(parts(inputs, "input"))
        y = model(*inputs)
        outputs[tag] = dict(x=x, y=digest(parts(y, "output")))
        if before != describe(model) or digest(parts(inputs, "input")) != x:
            raise Unsupported("固定历史行为时输入或模型变动")
    return outputs


def search(case, runner, graph, current, rows):
    model, xs = case["model"], case["inputs"]
    params = parameters(model, graph)
    extensions = case.get("extensions", {})
    if len({x.dtype for x in xs}) != 1:
        raise Unsupported("混合输入精度尚未分配逐节点误差阈值")
    if any(v["dtype"] != str(xs[0].dtype) for v in graph["state"].values()):
        raise Unsupported("混合参数精度尚未支持")
    tol = ATOL[str(xs[0].dtype)]
    placeholders = [r["name"] for r in graph["nodes"] if r["op"] == "placeholder"]
    for tag, inputs in cases(xs):
        before = array(inputs)
        refs = interpret(graph["nodes"], params, before, extensions)
        obs = runner.collect(inputs)
        eager = array(model(*inputs))
        if describe(model) != current["state"] or any(not np.array_equal(x, y) for x, y in zip(before, array(inputs))):
            raise Unsupported("执行期间改变了参数、缓冲区或输入")
        checks = compare("eager/FX", eager, obs["output"], 0.)
        checks.extend(compare("eager/contract", eager, refs["output"], tol))
        if "math_spec" in graph and graph == current:
            from .model_spec import evaluate
            expected = evaluate(graph["math_spec"], dict(zip(placeholders, before)), params)
            checks.extend(compare("eager/independent", eager, expected, tol))
        if graph["nodes"] != current["nodes"] or graph["state"] != current["state"]:
            now = interpret(current["nodes"], parameters(model, current), before, extensions)
            checks.extend(compare("eager/current", eager, now["output"], tol))
        for r in graph["nodes"]:
            name = r["name"]
            if name in obs:
                checks.extend(compare(name, obs[name], refs[name], tol))
        properties = observe(current, obs, tol, checks)
        rows.append(dict(case=tag, properties=properties, checks=checks, failed=[x for x in checks if not x["match"]]))


def optimizer_spec(case):
    if not ({"target", "optimizer", "amp", "training_steps"} & case.keys()):
        return None
    if not {"optimizer", "target"} <= case.keys():
        raise Unsupported("训练必须同时指定优化器与目标")
    steps = case.get("training_steps", 2)
    if type(steps) is not int or steps < 1:
        raise Unsupported("training_steps 必须是正整数")
    opt, model = case["optimizer"], case["model"]
    if type(opt) not in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW) or len(opt.param_groups) != 1:
        raise Unsupported("训练对照限单参数组的原生 SGD、Adam 或 AdamW")
    g = opt.param_groups[0]
    if torch.is_tensor(g["lr"]):
        raise Unsupported("不支持张量学习率")
    if any(g.get(k) for k in ("maximize", "differentiable", "fused", "capturable", "nesterov", "dampening")):
        raise Unsupported("尚未覆盖最大化、可微、捕获、融合、Nesterov 或阻尼更新")
    if opt.state:
        raise Unsupported("仅覆盖空初态，尚未验证从中途恢复")
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    ids = [id(p) for p in g["params"]]
    if set(ids) != set(names) or len(set(ids)) != len(ids):
        raise Unsupported("优化器参数组与可训练参数不符")
    if sum(p.numel() for p in g["params"]) > 256:
        raise Unsupported("完整中心差分限 256 个可训练标量")
    amp = case.get("amp")
    if amp not in TRAIN_ATOL:
        raise Unsupported("混合精度仅接受 bf16 或 fp16")
    options = dict(momentum=float(g["momentum"])) if type(opt) is torch.optim.SGD else dict(
        betas=list(map(float, g["betas"])), eps=float(g["eps"]), amsgrad=g["amsgrad"],
        decoupled=type(opt) is torch.optim.AdamW or g.get("decoupled_weight_decay", False))
    return dict(type=type(opt).__name__, loss="mean((output-target)^2)", lr=float(g["lr"]),
                weight_decay=float(g["weight_decay"]), foreach=g["foreach"], **options,
                params=[names[k] for k in ids], steps=steps, initial_state={}, delta=1e-5,
                amp=amp, scaler=dict(init_scale=128., growth_interval=2, growth_factor=2., backoff_factor=.5)
                if amp else None, atol=TRAIN_ATOL[amp][0], update_atol=TRAIN_ATOL[amp][1],
                target=digest([("target", case["target"])]))


def update(spec, point, grad, previous):
    """独立的 NumPy 单步公式。状态含偏差修正所用的真实步数。"""
    decay, lr = spec["weight_decay"], spec["lr"]
    if spec.get("decoupled"):
        point = point * (1 - lr * decay)
    else:
        grad = grad + point * decay
    if spec["type"] == "SGD":
        v = spec["momentum"] * previous.get("momentum_buffer", 0) + grad
        return point - lr * v, {"momentum_buffer": v} if spec["momentum"] else {}
    a, b = spec["betas"]
    t = previous.get("step", 0) + 1
    m = previous.get("exp_avg", 0) * a + (1 - a) * grad
    v = previous.get("exp_avg_sq", 0) * b + (1 - b) * grad**2
    new = dict(step=t, exp_avg=m, exp_avg_sq=v)
    if spec["amsgrad"]:
        v = new["max_exp_avg_sq"] = np.maximum(v, previous.get("max_exp_avg_sq", 0))
    direction = (m / (1 - a**t)) / (np.sqrt(v / (1 - b**t)) + spec["eps"])
    return point - lr * direction, new


def difference(loss, p, h, name, tol):
    """用两个尺度的单侧外推检测折点。无法可靠判别时不制造梯度反例。"""
    grad = np.empty_like(p)
    base = loss()
    for i in np.ndindex(p.shape):
        value = p[i]
        slopes = []
        try:
            for step in (h, h / 2):
                p[i] = value + step
                hi = loss()
                p[i] = value - step
                lo = loss()
                slopes.append(((base - lo) / step, (hi - base) / step))
        finally:
            p[i] = value
        wide, fine = map(np.asarray, slopes)
        left, right = 2 * fine - wide
        if (not np.isfinite(slopes).all() or abs(left - right) > tol
                or abs(fine.mean() - wide.mean()) > tol):
            raise Unsupported(f"{name}{i} 单侧斜率或步长不稳定，左 {left} 右 {right}，"
                              f"h={h} 原始斜率 {slopes}。不能确定导数或反向规则")
        grad[i] = fine.mean()
    return grad


def training_hooks(case):
    opt = case.get("optimizer")
    if opt is None:
        return []
    hooks = []
    if opt._optimizer_step_pre_hooks or opt._optimizer_step_post_hooks:
        hooks.append("优化器 Hook")
    if any(t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None)
           for t in case["model"].parameters()):
        hooks.append("参数梯度 Hook")
    return [h + " 未建模，仅运行诊断，不能据此确认训练一致" for h in hooks]


def live_checks(case, original, graph, options):
    model, opt = case["model"], case["optimizer"]
    actual, meta = state(model), describe(model)
    checks = []

    def verify(node, observed, expected):
        checks.append(dict(node=node, observed=observed, expected=expected, match=observed == expected))

    verify("names", sorted(actual), sorted(original))
    for name in sorted(original.keys() & actual.keys()):
        verify("identity/" + name, actual[name] is original[name], True)
        fields = ("alias", "storage", "role", "grad", "shape", "stride", "offset", "dtype", "device")
        verify("binding/" + name, {k: meta[name][k] for k in fields},
               {k: graph["state"][name][k] for k in fields})
    verify("training", {k: m.training for k, m in model.named_modules()}, graph["training"])
    verify("optimizer/groups", len(opt.param_groups), 1)
    names = {id(v): k for k, v in model.named_parameters()}
    if len(opt.param_groups) == 1:
        group = opt.param_groups[0]
        verify("optimizer/params", [names.get(id(v)) for v in group["params"]], graph["optimizer"]["params"])
        verify("optimizer/config", {k: v for k, v in group.items() if k != "params"}, options)
    verify("optimizer/extra_state", sum(names.get(id(v)) not in graph["optimizer"]["params"] for v in opt.state), 0)
    verify("training/target", digest([("target", case["target"])]), graph["optimizer"]["target"])
    verify("training/input", digest([(str(i), v) for i, v in enumerate(case["inputs"])]), graph["input_hash"])
    return checks, actual


def train(case, graph, records):
    spec = graph["optimizer"]
    model, opt = case["model"], case["optimizer"]
    xs, target = case["inputs"], case["target"]
    original = state(model)
    options = deepcopy({k: v for k, v in opt.param_groups[0].items() if k != "params"})
    tensors = original
    amp = spec["amp"]
    master = torch.float32 if amp else torch.float64
    if any(t.dtype != master for t in (*xs, target, *tensors.values())):
        raise Unsupported("普通训练要求 fp64，混合精度要求输入、目标和主参数为 fp32")
    device = xs[0].device.type
    if device not in ("cpu", "cuda"):
        raise Unsupported("训练对照只支持 CPU 和 CUDA")
    dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    if amp == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise Unsupported("当前设备不支持原生 bf16")
    if amp:
        scaler = torch.amp.GradScaler(device, **spec["scaler"])
        if not scaler.is_enabled():
            raise Unsupported("梯度缩放未启用")
    params = parameters(model, graph)
    x, y = array(xs), array(target)

    def reference():
        if "math_spec" in graph:
            from .model_spec import evaluate
            names = [n["name"] for n in graph["nodes"] if n["op"] == "placeholder"]
            return evaluate(graph["math_spec"], dict(zip(names, x)), params)
        return interpret(graph["nodes"], params, x, case.get("extensions", {}))["output"]

    def loss():
        pred = reference()
        if not isinstance(pred, np.ndarray) or pred.shape != y.shape:
            raise Unsupported("训练对照要求单张量输出，且与目标同形")
        return np.square(pred - y).mean()

    tol, tight = spec["atol"], spec["update_atol"]
    history, independent = {}, {}
    for step in range(1, spec["steps"] + 1):
        opt.zero_grad(set_to_none=True)
        expected_loss = loss()
        with torch.autocast(device, dtype=dtype, enabled=bool(amp)):
            output = model(*xs)
        if amp and output.dtype != dtype:
            raise Unsupported("未观察到指定精度的输出，不能确认混合精度执行")
        measured_loss = (output.to(master) - target).square().mean()
        checks = compare("loss", measured_loss.item(), expected_loss, tol)
        if amp:
            scaler.scale(measured_loss).backward()
            scaler.unscale_(opt)
        else:
            measured_loss.backward()
        predicted, estimates = {}, {}
        for name in spec["params"]:
            p, t = params[name], tensors[name]
            grad = difference(loss, p, spec["delta"], name, min(tol, 2e-6))
            if t.grad is None:
                raise Unsupported(name + " 未产生梯度")
            actual = array(t.grad)
            if not np.isfinite(actual).all():
                raise Unsupported(name + " 梯度非有限，未接受本步，也未把跳步计为有效更新")
            checks += compare("gradient/" + name, actual, grad, tol)
            predicted[name] = update(spec, array(t), actual, history.get(name, {}))
            if not amp:
                estimates[name], independent[name] = update(spec, p, grad, independent.get(name, {}))
        if amp:
            scaler.step(opt)
            scaler.update()
            policy = spec["scaler"]
            growth, tracker = divmod(step, policy["growth_interval"])
            scale = policy["init_scale"] * policy["growth_factor"] ** growth
            checks += compare("scale", scaler.get_scale(), scale, 0.)
            checks += compare("growth_tracker", scaler.state_dict()["_growth_tracker"], tracker, 0.)
        else:
            opt.step()
        integrity, tensors = live_checks(case, original, graph, options)
        checks.extend(integrity)
        changed = any(not c["match"] for c in integrity)
        for name, (expected, moments) in predicted.items():
            if name not in tensors:
                continue
            t = tensors[name]
            checks += compare("step/" + name, array(t), expected, tight)
            actual_state = opt.state.get(t, {})
            if actual_state.keys() != moments.keys():
                checks.append(dict(node="state/" + name, observed=sorted(actual_state),
                                   expected=sorted(moments), match=False))
            for key in sorted(moments.keys() & actual_state.keys()):
                label = {"momentum_buffer": "momentum", "step": "state_step"}.get(key, key)
                checks += compare(label + "/" + name, array(actual_state[key]), moments[key],
                                  0. if key == "step" else tight)
            history[name] = moments
            params[name][...] = array(t) if amp else estimates[name]
        for name, t in tensors.items():
            if name in params and (not amp or not t.requires_grad):
                checks += compare("parameter/" + name, array(t), params[name], tol if t.requires_grad else 0.)
        if not changed and step == spec["steps"]:
            before = describe(model)
            with torch.autocast(device, dtype=dtype, enabled=bool(amp)):
                final = model(*xs)
            ref = reference()
            checks += compare("post_forward", array(final), ref, tol)
            checks += live_checks(case, original, graph, options)[0]
            unchanged = before == describe(model)
            checks.append(dict(node="post_forward/state", observed=unchanged, expected=True, match=unchanged))
        records.append(dict(step=step, forward_dtype=str(output.dtype), checks=checks,
                            failed=[v for v in checks if not v["match"]]))
        if changed:
            break
