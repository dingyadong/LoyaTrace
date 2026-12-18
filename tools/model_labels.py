"""按命题的实际含义报告 Lean 结果，生成和只读复核使用同一份清单。"""
from verify import require

EXACT = "严格等价性已证明"
CONDITIONAL = "给定未来位置条件，掩码为零已证明"
EQUATIONS = ("transpose scale hadamard subtract square sigmoid tril silu mm residual activation "
             "linear layerNorm softmax attention").split()
OPERATOR_LEVELS = dict(dict.fromkeys(EQUATIONS, EXACT),
                       sigmoidRange="实数 Sigmoid 取值严格介于零和一之间已证明",
                       sigmoidMass="存在行和不为一的 Sigmoid 反例已证明",
                       futureZero="下三角操作清零未来位置已证明")
DECODER_LEVELS = dict(graph=EXACT, group="查询头分组下标界已证明", mask=CONDITIONAL,
                      scoreError="给定累加与乘法误差前提下的分数误差界已证明")


def expected_levels(graph):
    if "decoder" in graph:
        return DECODER_LEVELS
    levels = {"graph": EXACT}
    if "math_spec" in graph:
        levels.update(OPERATOR_LEVELS, independent=EXACT)
    shapes = {v["name"]: v["output"].get("shape") for v in graph["nodes"]}
    for i, v in enumerate(graph["nodes"]):
        if v["op"] == "sdpa" and v["kwargs"].get("is_causal"):
            shape = shapes[v["args"][1]["ref"]]
            require(shape and len(shape) == 2, "缺少实数掩码维度")
            if shape[0] >= 2:
                levels[f"mask{i}"] = CONDITIONAL
    return levels
