"""支持拼接 QKV 和输出投影的注意力块。分数与权重来自真实 forward 的返回值。"""
import hashlib
import torch

from .diagnose import bounds, check
from .intervene import run_arm

DTYPES = {"fp64": torch.float64, "fp32": torch.float32,
          "fp16": torch.float16, "bf16": torch.bfloat16}


def digest(tensors):
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(repr((name, tuple(t.shape), str(t.dtype))).encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def probe(model, batches, site, dtype, *, logits=lambda out: out[0],
          attention=lambda out: (out[1], out[2])):
    """batches 的每项为 (唯一 ID 列表, 模型位置参数元组, 二分类标签)。"""
    check(not any(m.training for m in model.modules()), "探针要求整个模型处于 eval 模式")
    block = model.get_submodule(site["layer"])
    qkv, proj = block.get_submodule(site["qkv"]), block.get_submodule(site["proj"])
    heads, head, query, target = [site[k] for k in ("heads", "head", "query", "target")]
    check(0 <= head < heads and min(query, target) >= 0, "头或位置越界")
    data = list(batches)
    ids = [i for names, _, _ in data for i in names]
    check(ids and len(ids) == len(set(ids)), "没有样本或样本标识重复")
    raw = dict(schema=1, dtype=dtype, site=site, ids=ids, rows=[],
               state_sha256=digest(model.state_dict().items()),
               inputs_sha256=digest((str((names, i)), t) for names, args, y in data
                                    for i, t in enumerate((*args, y))))
    for names, args, labels in data:
        size = len(names)
        check(labels.shape == (size,), "标签数不匹配")
        taps = {}

        def forward():
            result = logits(model(*args))
            check(result.shape == (size,) and torch.isfinite(result).all().item(),
                  "需要每个输入一个有限的二分类分数")
            return result

        def tap(name):
            def save(module, inputs, output):
                check(name not in taps, "指定层重复调用，无法唯一定位")
                taps[name] = inputs[0], output
            return save

        handles = [m.register_forward_hook(tap(name)) for name, m in
                   (("block", block), ("qkv", qkv), ("proj", proj))]
        try:
            baseline = forward()
        finally:
            for handle in handles:
                handle.remove()
        check(set(taps) == {"block", "qkv", "proj"}, "目标层未实际执行")
        residual, output = taps["block"]
        context, component = taps["proj"]
        scores, weights = attention(output)
        packed = taps["qkv"][1]
        check(all(t.dtype == DTYPES[dtype] for t in (packed, scores, weights, context,
                                                     component, residual, baseline)), "运行精度不符")
        check(packed.ndim == 3 and packed.size(-1) % (3 * heads) == 0, "需要拼接的 QKV")
        q, k, v = [t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in packed.chunk(3, -1)]
        length = q.size(2)
        check(scores.shape == weights.shape == (size, heads, length, length)
              and max(query, target) < length, "分数、权重形状或查询位置错误")
        check(torch.equal((weights @ v).transpose(1, 2).flatten(-2), context),
              "实际投影输入与返回权重乘 V 不一致")
        ws, ss = weights[:, head, query], scores[:, head, query]
        base_rows = []
        for j, key in enumerate(names):
            keep = ~ss[j].isneginf()
            check((ws[j, ~keep] == 0).all().item(), "遮蔽位置权重非零")
            row = dict(id=key, label=labels[j].item(), logit=baseline[j].item(),
                       visible=keep.nonzero().flatten().tolist(), scores=ss[j, keep].tolist(),
                       weights=ws[j, keep].tolist(), query_vector=q[j, head, query].tolist(),
                       keys=k[j, head, keep].tolist(), residual=residual[j, query].tolist(),
                       attention=component[j, query].tolist())
            bounds(row, site, dtype)
            base_rows.append(row)
        check(torch.equal(forward(), baseline), "移除探针后基线无法精确复现")
        for arm, requested in (("promote", site["required"]), ("erase", 0.0)):
            results = run_arm(forward, proj, site, context, ws, v[:, head], requested)
            check(len(results) == size, "干预样本缺失")
            for row, result in zip(base_rows, results):
                row[arm] = result
        check(torch.equal(forward(), baseline), "干预结束后的基线发生变化")
        raw["rows"].extend(base_rows)
    check(raw["state_sha256"] == digest(model.state_dict().items()), "运行期间权重或缓冲发生改变")
    return raw
