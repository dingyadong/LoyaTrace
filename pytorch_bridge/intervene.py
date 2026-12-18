"""在输出投影前只替换一个头、一个查询的加权值，其他键的相对比例不变。"""
import torch
from .diagnose import check


def redirect(weights, values, key, requested):
    others = weights.clone()
    others[:, key] = 0
    mass = others.sum(-1, keepdim=True)
    check(bool((mass > 0).all()), "干扰项权重全零，不能按原比例分配")
    after = others / mass * (1 - requested)
    after[:, key] = requested
    return (after.unsqueeze(1) @ values).squeeze(1), after


def run_arm(forward, proj, site, original, weights, values, requested):
    query, head, heads = site["query"], site["head"], site["heads"]
    replacement, actual = redirect(weights, values, site["target"], requested)
    changes = []

    def inject(module, args):
        (x,) = args
        check(torch.equal(x, original), "干预前状态不同，无法与基线配对")
        new = x.clone()
        selected = new.unflatten(-1, (heads, -1))[:, query, head]
        changes.append((selected.double() - replacement.double()).norm(dim=-1))
        selected.copy_(replacement)
        return (new,)

    handle = proj.register_forward_pre_hook(inject)
    try:
        logits = forward()
    finally:
        handle.remove()
    check(len(changes) == 1, "目标投影必须恰好执行一次")
    return [dict(target=requested, weight=w[site["target"]], distribution=w, delta_context=d, logit=y)
            for w, d, y in zip(actual.tolist(), changes[0].tolist(), logits.tolist())]
