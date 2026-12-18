"""采集实际前向中的注意力、值向量和投影。允许适配器指定分离投影和位置编码。"""
import hashlib
import torch

from .diagnose import TOLERANCE, bounds, check
from .intervene import run_arm

DTYPES = {"fp64": torch.float64, "fp32": torch.float32,
          "fp16": torch.float16, "bf16": torch.bfloat16}


def digest(tensors):
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(repr((name, tuple(t.shape), str(t.dtype))).encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def observed_arm(forward, proj, site, context, ws, values, requested):
    """从投影模块和模型输出独立取样，不用执行干预的函数自报替换成功。"""
    received, outputs = [], []
    head, heads, query, target = (site[k] for k in ("head", "heads", "query", "target"))

    def observe(module, args, output):
        received.append(args[0].clone())

    def measure():
        out = forward()
        outputs.append(out.clone())
        return out

    handle = proj.register_forward_hook(observe)
    try:
        results = run_arm(measure, proj, site, context.clone(), ws.clone(), values.clone(), requested)
    finally:
        handle.remove()
    check(len(received) == len(outputs) == 1 and len(results) == len(ws), "干预次数或样本数不符")
    # 独立计算期望分布和投影输入，整张量核对其他查询与头未被修改。
    other = torch.arange(ws.size(-1), device=ws.device) != target
    masked = torch.where(other, ws, 0.)
    expected = torch.where(other, masked / masked.sum(-1, keepdim=True) * (1 - requested), requested)
    reference = context.clone()
    reference.unflatten(-1, (heads, -1))[:, query, head] = torch.bmm(expected[:, None], values)[:, 0]
    check(torch.equal(received[0], reference), "干预实际投影输入与预定替换不符")
    selected = received[0].unflatten(-1, (heads, -1))[:, query, head]
    for i, arm in enumerate(results):
        check(arm["logit"] == outputs[0][i].tolist() and arm["distribution"] == expected[i].tolist(),
              "干预报告的模型输出或权重与实测不符")
        arm["projected"] = selected[i].tolist()
    return results


@torch.inference_mode()
def probe(model, batches, site, dtype, *, logits=lambda out: out[0],
          attention=lambda out: (out[1], out[2]), extra=None, extract=None):
    """batches 的每项为 (唯一 ID 列表, 模型位置参数元组, 整数标签)。"""
    check(not any(m.training for m in model.modules()), "探针要求整个模型处于 eval 模式")
    block = model.get_submodule(site["layer"])
    proj = block.get_submodule(site["proj"])
    modules = dict(block=block, proj=proj)
    modules.update(extra if extra is not None else {"qkv": block.get_submodule(site["qkv"])})
    device = next(model.parameters()).device
    check(all(t.device == device for t in model.state_dict().values()), "模型跨设备，不支持此布局")
    heads, head, query, target = [site[k] for k in ("heads", "head", "query", "target")]
    check(0 <= head < heads and target >= 0 and (query >= 0 or query == -1 and site.get("task") == "next_token"), "头或位置越界")
    data = list(batches)
    ids = [i for names, _, _ in data for i in names]
    check(ids and len(ids) == len(set(ids)), "没有样本或样本标识重复")
    raw = dict(schema=1, device=device.type, dtype=dtype, site=site, ids=ids, rows=[],
               state_sha256=digest(model.state_dict().items()),
               inputs_sha256=digest((str((names, i)), t) for names, args, y in data
                                    for i, t in enumerate((*args, y))))
    for names, args, labels in data:
        size = len(names)
        check(labels.shape == (size,), "标签数不匹配")
        check(all(t.device == device for t in (*args, labels)), "模型与输入设备不同")
        taps = {}

        def forward():
            result = logits(model(*args))
            shape = (size, site["classes"]) if "classes" in site else (size,)
            check(result.shape == shape and result.device == device and torch.isfinite(result).all().item(),
                  "模型输出形状、设备或有限性不符")
            return result

        def tap(name):
            def save(module, inputs, output):
                check(name not in taps, "指定层重复调用，无法唯一定位")
                taps[name] = inputs[0] if inputs else None, output
            return save

        handles = [m.register_forward_hook(tap(name)) for name, m in modules.items()]
        try:
            baseline = forward()
        finally:
            for handle in handles:
                handle.remove()
        check(taps.keys() == modules.keys(), "目标层未实际执行")
        residual, output = taps["block"]
        context, component = taps["proj"]
        if extract is None:
            scores, weights = attention(output)
            packed = taps["qkv"][1]
            check(packed.ndim == 3 and packed.size(-1) % (3 * heads) == 0, "需要拼接的 QKV")
            q, k, v = [t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in packed.chunk(3, -1)]
        else:
            q, k, v, scores, weights = extract(taps)
        check(all(t.dtype == DTYPES[dtype] and t.device == device for t in
                  (q, k, v, scores, weights, context, component, residual, baseline)), "运行精度或设备不符")
        check(q.shape == k.shape == v.shape and q.shape[:2] == (size, heads), "Q、K、V 展开形状不一致")
        length = q.size(2)
        check(scores.shape == weights.shape == (size, heads, length, length)
              and max(query, target) < length, "分数、权重形状或查询位置错误")
        reconstructed = (weights @ v).transpose(1, 2).flatten(-2)
        check(context.shape == reconstructed.shape, "实际投影输入形状错误")
        errors = (reconstructed.double() - context.double()).abs().flatten(1).amax(1)
        check(site["context_atol"][dtype] == TOLERANCE[dtype] and (errors <= TOLERANCE[dtype]).all().item(),
              "权重乘 V 与实际投影输入的误差超过事先固定的绝对容差")
        ws, ss = weights[:, head, query], scores[:, head, query]
        base_rows = []
        for j, key in enumerate(names):
            keep = ~ss[j].isneginf()
            check((ws[j, ~keep] == 0).all().item(), "遮蔽位置权重非零")
            row = dict(id=key, length=length, label=labels[j].item(), logit=baseline[j].tolist(), context_abs_error=errors[j].item(),
                       visible=keep.nonzero().flatten().tolist(), scores=ss[j, keep].tolist(),
                       weights=ws[j, keep].tolist(), query_vector=q[j, head, query].tolist(),
                       values=v[j, head, keep].tolist(),
                       projected=context.unflatten(-1, (heads, -1))[j, query, head].tolist(),
                       keys=k[j, head, keep].tolist(), residual=residual[j, query].tolist(),
                       attention=component[j, query].tolist())
            if site.get("task") == "next_token":
                row["input_ids"] = args[0][j].tolist()
            bounds(row, site, dtype)
            base_rows.append(row)
        check(torch.equal(forward(), baseline), "移除探针后基线无法精确复现")
        for arm, requested in (("promote", site["required"]), ("erase", 0.0)):
            results = observed_arm(forward, proj, site, context, ws, v[:, head], requested)
            check(len(results) == size, "干预样本缺失")
            for row, result in zip(base_rows, results):
                row[arm] = result
        check(torch.equal(forward(), baseline), "干预结束后的基线发生变化")
        raw["rows"].extend(base_rows)
    check(raw["state_sha256"] == digest(model.state_dict().items()), "运行期间权重或缓冲发生改变")
    return raw
