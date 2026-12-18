"""固定形状实数子语言。只从数据化的节点发射白名单 Lean 项，不插入用户文本。"""
import tempfile
from pathlib import Path

from verify import COMMON, ROOT, certify, load, sha, write_json
from .model_graph import Unsupported
from .model_labels import CONDITIONAL, EXACT, OPERATOR_LEVELS, expected_levels

FINITE = "有限测试暂未发现差异"
DIFFERENT = "已发现不一致"
UNKNOWN = "暂时无法验证"

LIBRARY = ROOT / "tools/operators"
OPERATORS = tuple(load(LIBRARY / "study.json")["goals"])
PRELUDE = (LIBRARY / "Spec.lean").read_text(encoding="utf8").split("def emitMM ", 1)[0]
DOT = """theorem distribute {n : Nat} (x y : Fin n → ℝ) (s : ℝ) :
    dotAfter x y s = dotInside x y s := by
  exact Finset.sum_mul _ _ _
"""


def scalar(x):
    if type(x) not in (float, int):
        raise Unsupported("Lean 标量须为常数")
    a, b = x.as_integer_ratio()
    return f"(({a} : ℝ) / {b})"


def lower(graph, name, dot, operators=None):
    def emit(law, term, original):
        if operators is None:
            return original
        operators.add(law)
        return term

    args, body, mapping, values, masks = {}, [], {}, {}, []
    dims = {}

    def symbol(key, shape):
        if key not in args:
            if len(shape) not in (1, 2) or not all(type(n) is int and n > 0 for n in shape):
                raise Unsupported("Lean 只支持非空一维参数与二维张量")
            typ = f"Grid {shape[0]} {shape[1]}" if len(shape) == 2 else f"Fin {shape[0]} → ℝ"
            args[key] = ("p" + str(len(args)), typ)
        return args[key][0]

    def attr(key):
        info = graph["state"][key]
        return symbol("state:" + info["alias"], info["shape"])

    uses_dot = False
    for i, node in enumerate(graph["nodes"]):
        op, key, kw = node["op"], node["name"], node["kwargs"]
        a = node["args"]
        if op == "output":
            if len(a) != 1 or not isinstance(a[0], dict) or "ref" not in a[0]:
                raise Unsupported("Lean 只支持单矩阵输出")
            result = values[a[0]["ref"]]
            break
        if operators is not None and op not in {"placeholder", "get_attr", "add", "relu", "matmul", "sdpa",
                                                "linear", "softmax", "layer_norm", "mul", "sub", "transpose",
                                                "t", "square", "pow", "sigmoid", "tril", "silu"}:
            raise Unsupported(f"{key} 的 {op} 不在独立规范覆盖的算子内")
        out = node["output"]
        if not isinstance(out, dict) or len(out["shape"]) != 2:
            raise Unsupported(key + " 不是二维张量")
        m, n = dims[key] = out["shape"]
        if type(m) is not int or type(n) is not int:
            raise Unsupported("维度无效")
        ar = [values[v["ref"]] if isinstance(v, dict) and "ref" in v else v for v in a]
        if op == "placeholder" and not a:
            term = symbol("input:" + key, [m, n])
        elif op == "get_attr":
            term = attr(node["target"])
        elif op in ("add", "sub", "mul", "div") and not kw and len(a) == 2:
            sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
            if op == "div" and (isinstance(a[1], dict) or a[1] == 0):
                raise Unsupported("实数除法尚需非零分母条件")
            x, y = [v + " i j" if isinstance(w, dict) else scalar(w) for v, w in zip(ar, a)]
            term = f"fun i j => {x} {sym} {y}"
            tensors = [j for j, v in enumerate(a) if isinstance(v, dict)]
            if len(tensors) == 2:
                if dims[a[0]["ref"]] != dims[a[1]["ref"]]:
                    raise Unsupported("未证明广播语义 " + key)
                law, fn = {"add": ("residual", "emitAdd"), "mul": ("hadamard", "emitMul"),
                           "sub": ("subtract", "emitSub")}[op]
                term = emit(law, f"{fn} {ar[0]} {ar[1]}", term)
            elif op == "mul" and len(tensors) == 1:
                j, = tensors
                term = emit("scale", f"emitScale {scalar(a[1-j])} {ar[j]}", term)
            elif operators is not None:
                raise Unsupported("独立规范只支持张量间加减或常数缩放")
        elif op in ("sigmoid", "silu") and len(a) == 1 and (not kw or op == "silu" and kw == {"inplace": False}):
            exponent = f"(1 + Real.exp (-({ar[0]} i j)))"
            numerator = "1" if op == "sigmoid" else ar[0] + " i j"
            term = emit(op, f"emit{op.capitalize()} {ar[0]}", f"fun i j => {numerator} / {exponent}")
        elif (op == "square" and len(a) == 1 and not kw or
              op == "pow" and (len(a) == 2 and a[1] == 2 and not kw or len(a) == 1 and kw == {"exponent": 2})):
            term = emit("square", f"emitSquare {ar[0]}", f"fun i j => ({ar[0]} i j) ^ 2")
        elif op == "tril" and (len(a) == 1 and set(kw) <= {"diagonal"} or len(a) == 2 and not kw):
            diagonal = a[1] if len(a) == 2 else kw.get("diagonal", 0)
            if type(diagonal) is not int:
                raise Unsupported("下三角掩码需要整数偏移")
            d = f"({diagonal} : Int)"
            term = emit("tril", f"emitLower {d} {ar[0]}",
                        f"fun i j => if (j.val : Int) ≤ i.val + {d} then {ar[0]} i j else 0")
        elif op == "linear" and len(a) == 3 and not kw and all(
                w is None or isinstance(w, dict) and "state" in w for w in a[1:]):
            weight = attr(a[1]["state"])
            bias = "0" if a[2] is None else attr(a[2]["state"]) + " j"
            term = f"fun i j => (∑ k, {ar[0]} i k * {weight} j k) + {bias}"
            if operators is not None and a[2] is None:
                raise Unsupported("独立规范中的线性层需要偏置")
            if a[2] is not None:
                term = emit("linear", f"emitLinear {ar[0]} {weight} {attr(a[2]['state'])}", term)
        elif op == "matmul" and not kw and len(a) == 2:
            term = f"fun i j => ∑ k, {ar[0]} i k * {ar[1]} k j"
            term = emit("mm", f"emitMM {ar[0]} {ar[1]}", term)
        elif op in ("relu", "sin", "cos") and (not kw or op == "relu" and kw == {"inplace": False}) and len(a) == 1:
            fn = {"relu": "max 0", "sin": "Real.sin", "cos": "Real.cos"}[op]
            term = f"fun i j => {fn} ({ar[0]} i j)"
            if op == "relu":
                term = emit("activation", f"emitRelu {ar[0]}", term)
        elif (op == "t" and len(a) == 1 and not kw or op == "transpose" and
              len(a) == 3 and {a[1] % 2, a[2] % 2} == {0, 1} and not kw):
            term = emit("transpose", f"emitTranspose {ar[0]}", f"fun i j => {ar[0]} j i")
        elif op == "softmax" and (len(a) == 1 and kw.get("dim") in (1, -1) and
                                 set(kw) <= {"dim", "_stacklevel", "dtype"} and kw.get("dtype") is None
                                 or len(a) == 2 and a[1] in (1, -1) and not kw):
            if operators is not None:
                operators.add("softmax")
            term = f"rowWeights false {ar[0]}"
        elif op == "layer_norm" and len(a) == 4 and a[1] == [n] and set(kw) == {"eps"} and kw["eps"] > 0:
            if any(not isinstance(w, dict) or "state" not in w for w in a[2:]):
                raise Unsupported(key + " 需要仿射参数")
            if operators is not None:
                operators.add("layerNorm")
            term = f"normRows {ar[0]} {attr(a[2]['state'])} {attr(a[3]['state'])} {scalar(kw['eps'])}"
        elif op == "sdpa" and len(a) == 3 and set(kw) <= {"scale", "is_causal"}:
            q, k, v = ar
            width = dims[a[0]["ref"]][1]
            nk = dims[a[1]["ref"]][0]
            scale = scalar(kw["scale"]) if kw.get("scale") is not None else f"(1 / Real.sqrt {width})"
            causal = "true" if kw.get("is_causal") else "false"
            if causal == "true" and nk >= 2:
                masks.append((m, nk, i))
            uses_dot = True
            if operators is not None and dot == "dotAfter":
                operators.add("attention")
                term = f"emitAtt {causal} {scale} {q} {k} {v}"
            else:
                body.append(f"  let s{i} : Grid {m} {nk} := fun i j => {dot} ({q} i) ({k} j) {scale}")
                term = f"fun i j => ∑ l, rowWeights {causal} s{i} i l * {v} l j"
        else:
            raise Unsupported(f"{key} 的 {op} 或实参未接入 Lean")
        values[key] = f"v{i}"
        mapping[key] = dict(variable=values[key], term=term)
        body.append(f"  let v{i} : Grid {m} {n} := {term}")
    params = " ".join(f"({p} : {t})" for p, t in args.values())
    code = f"def {name} {params} : Grid {m} {n} :=\n" + "\n".join(body) + "\n  " + result + "\n\n"
    return code, dict(nodes=mapping, arguments=args), uses_dot, masks


def generate(pinned, current):
    independent_spec = "math_spec" in pinned
    if "decoder" in current:
        if independent_spec:
            raise Unsupported("解码器尚无独立数学规范翻译")
        from .model_decoder_lean import generate_decoder
        return generate_decoder(pinned, current)
    expected, left, _, _ = lower(pinned, "Contract", "dotInside", set() if independent_spec else None)
    operators = set() if independent_spec else None
    observed, right, dot, masks = lower(current, "Extracted", "dotAfter", operators)
    if left["arguments"] != right["arguments"]:
        raise Unsupported("两版符号输入或权重绑定不同")
    mapping = dict(contract=left, extracted=right)
    goals = {"graph": EXACT}
    spec, proof = PRELUDE, "import Spec\nopen TorchLean\n\n"
    if independent_spec:
        from .model_spec import independent
        if not operators:
            raise Unsupported("未提取到可核对的规范算子")
        code, mapping["independent"] = independent(pinned["math_spec"], current, right["arguments"])
        spec = (LIBRARY / "Spec.lean").read_text(encoding="utf8") + "\n" + code
        proof = (LIBRARY / "Proof.lean").read_text(encoding="utf8") + "\n"
        goals.update({key: OPERATOR_LEVELS[key] for key in OPERATORS})
    spec += expected + observed + "def Goal.graph : Prop := Extracted = Contract\n"
    proof += (DOT if dot else "") + "theorem Answer.graph : Goal.graph := by\n"
    if independent_spec:
        proof += "  unfold Goal.graph Extracted Contract\n"
        proof += "  simp only [emitAtt, distribute]\n" if dot else "  rfl\n"
        spec += "def Goal.independent : Prop := Extracted = Independent\n"
        proof += "theorem Answer.independent : Goal.independent := by\n  unfold Goal.independent Extracted Independent\n"
        for law in sorted(operators):
            proof += f"  have h_{law} := @Answer.{law}\n  unfold Goal.{law} at h_{law}\n"
        proof += "  simp only [" + ", ".join("h_" + k for k in sorted(operators)) + "]\n"
        goals["independent"] = EXACT
    else:
        proof += "  unfold Goal.graph Extracted Contract\n  simp only [distribute]\n" if dot else "  rfl\n"
    for m, n, i in masks:
        key = f"mask{i}"
        spec += f"""
def Goal.{key} : Prop :=
  Under (fun p : Fin {m} × Fin {n} => p.1.val < p.2.val)
    (fun p => ∀ (x : Grid {m} {n}) (a b : ℝ),
      rowWeights true x p.1 p.2 = 0 ∧
      rowWeights true x p.1 p.2 * a = rowWeights true x p.1 p.2 * b)
"""
        proof += f"""
theorem Answer.{key} : Goal.{key} := by
  refine ⟨⟨(0, 1), by decide⟩, ?_⟩
  intro p hp x a b
  have hz : rowWeights true x p.1 p.2 = 0 :=
    TorchLean.Softmax.innermost_causalMask_eq_zero (diagonal := 0)
      (Tensor.ofCoordFn fun z => x z.1 z.2.1 : Tensor ℝ [{m},{n}]) p.1 p.2 hp
  exact ⟨hz, by rw [hz, zero_mul, zero_mul]⟩
"""
        goals[key] = CONDITIONAL
    return spec, proof, goals, mapping


def prove(pinned, current, dest):
    spec, proof, goals, mapping = generate(pinned, current)
    if goals != expected_levels(current):
        raise Unsupported("生成目标与应核对的命题清单不一致")
    files = {key: (ROOT / key).read_bytes() for key in (*COMMON, "torchlean.lock.json", "torchlean_deps.py")}
    for name, source in [("Spec.lean", spec), ("Proof.lean", proof)]:
        files[name] = source.encode()
        (dest / name).write_bytes(files[name])
    write_json(dest / "mapping.json", mapping)
    with tempfile.TemporaryDirectory() as tmp, (dest / "lean.log").open("w", encoding="utf-8") as log:
        result = certify(files, dict(goals=goals), Path(tmp), log)
    scope = ("解码器实数模板中的点积分配律、头分组与因果掩码。误差传播以累加和缩放误差上界为前提，"
             "未证明硬件满足上界，未证明 ATen 图到模板的转换。" if "decoder" in current else
             "仅为两个生成的固定形状实数前向定义。权重与输入全称量化，未证明 FX 抽取、训练或浮点实现。")
    if "independent" in goals:
        scope = ("独立数学规范与提取定义在固定形状、实数前向上相等，算子等式与性质详见逐项目标。"
                 "输入与权重全称量化，共享参数使用同一符号。未证明原题翻译、FX 抽取、训练或浮点执行。")
    return dict(scope=scope,
                levels=goals, audit=result, files={k: sha(v) for k, v in files.items()})
