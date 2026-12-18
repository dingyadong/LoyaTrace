"""解码器实数解释。权重表只在指定有限坐标上读，输入词元与层号有界。"""
from .model_graph import Unsupported
from .model_lean import DOT, PRELUDE, scalar
from .model_labels import DECODER_LEVELS


def generate_decoder(pinned, current):
    from .model_decoder import layer_rule
    if pinned != current:
        raise Unsupported("解码器图或配置不一致")
    c = current["decoder"]
    for g in current["graphs"].values():
        if len(g["scores"]) != c["depth"] or any(
                path["normalizer"] != layer_rule(c, i)["normalizer"] or
                path["normalizer"] == "softmax" and path["axis"] % 4 != 3 or
                path["scale"] != layer_rule(c, i)["scale"] for i, path in enumerate(g["scores"])):
            raise Unsupported("实际图的权重公式、缩放或归一化轴与实数定义不符")
    w, d, h, m = (c[k] for k in ("width", "dim", "heads", "intermediate"))
    groups, depth, vocab = h // c["kv"], c["depth"], c["vocab"]
    if not all(type(v) is int and v > 0 for v in (w, d, h, m, groups, depth, vocab)):
        raise Unsupported("非法解码器维度")
    biased = {k: "true" if c[k + "_bias"] else "false" for k in ("qkv", "o", "mlp")}
    output = "p.embedding" if c["tied"] else "p.output"
    scale, mode = scalar(c["scale"]), "0"
    for layer, rule in c.get("attention", {}).get("layers", {}).items():
        idx = int(layer)
        tag = ("softmax", "sigmoid", "relu_square").index(rule["normalizer"])
        scale = f"if l = {idx} then {scalar(rule['scale'])} else {scale}"
        mode = f"if l = {idx} then {tag} else {mode}"
    index = "l" if "attention" in c else "_"
    spec = PRELUDE + f"""
def scoreScale ({index} : Nat) : ℝ := {scale}
def weightMode ({index} : Nat) : Nat := {mode}

def causalWeights {{n : Nat}} (l : Nat) (s : Grid n n) : Grid n n :=
  if weightMode l = 0 then rowWeights true s
  else fun i j => if i.val < j.val then 0 else
    if weightMode l = 1 then 1 / (1 + Real.exp (-(s i j))) else (max 0 (s i j))^2

abbrev Features := Nat → ℝ
abbrev Weight := Nat → Features
abbrev DotFn := (Fin {d} → ℝ) → (Fin {d} → ℝ) → ℝ → ℝ

structure Affine where
  matrix : Weight
  bias : Features

structure DecoderLayer where
  beforeAttn : Features
  beforeMLP : Features
  query : Affine
  key : Affine
  value : Affine
  mix : Affine
  gate : Affine
  up : Affine
  down : Affine

structure Decoder where
  embedding : Weight
  layers : Fin {depth} → DecoderLayer
  finalNorm : Features
  output : Weight

def project (n : Nat) (bias : Bool) (p : Affine) (x : Features) : Features :=
  fun i => (∑ j : Fin n, p.matrix i j.val * x j.val) + (if bias then p.bias i else 0)

def rms (g x : Features) : Features :=
  let s := (∑ j : Fin {w}, (x j.val)^2) / ({w} : ℝ)
  fun i => x i / Real.sqrt (s + {scalar(c["eps"])}) * g i

def rotate (z : Features) (t head : Nat) (j : Fin {d}) : ℝ :=
  let i := j.val % {d//2}
  let a := z (head * {d} + i)
  let b := z (head * {d} + i + {d//2})
  let angle := (t : ℝ) / Real.rpow {scalar(c["theta"])} ((2 : ℝ) * i / {d})
  if j.val < {d//2} then a * Real.cos angle - b * Real.sin angle
  else b * Real.cos angle + a * Real.sin angle

def block {{n : Nat}} (dot : DotFn) (x : Fin n → Features) (l : Nat) (p : DecoderLayer) : Fin n → Features :=
  let norm := fun i => rms p.beforeAttn (x i)
  let q := fun i => project {w} {biased["qkv"]} p.query (norm i)
  let k := fun i => project {w} {biased["qkv"]} p.key (norm i)
  let v := fun i => project {w} {biased["qkv"]} p.value (norm i)
  let scores : Nat → Grid n n := fun r i j =>
    dot (rotate (q i) i.val r) (rotate (k j) j.val (r / {groups})) (scoreScale l)
  let context : Fin n → Features := fun i t =>
    let r := t / {d}
    ∑ j, causalWeights l (scores r) i j * v j (r / {groups} * {d} + t % {d})
  fun i =>
    let a := project {d*h} {biased["o"]} p.mix (context i)
    let y := fun j => x i j + a j
    let u := rms p.beforeMLP y
    let g := project {w} {biased["mlp"]} p.gate u
    let up := project {w} {biased["mlp"]} p.up u
    let middle := fun j => (g j / (1 + Real.exp (-(g j)))) * up j
    let down := project {m} {biased["mlp"]} p.down middle
    fun j => y j + down j

def logits (dot : DotFn) (n : Nat) (p : Decoder) (ts : Fin n → Fin {vocab}) : Grid n {vocab} :=
  let x := fun i => p.embedding (ts i).val
  let z := (List.ofFn p.layers).zipIdx.foldl (fun acc t => block dot acc t.2 t.1) x
  fun i v => ∑ j : Fin {w}, {output} v.val j.val * rms p.finalNorm (z i) j.val

def Goal.graph : Prop := logits (@dotAfter {d}) = logits (@dotInside {d})

def Goal.group : Prop := ∀ r : Fin {h}, r.val / {groups} < {c["kv"]}

structure Cell where
  n : Nat
  i : Fin n
  j : Fin n

def Goal.mask : Prop :=
  Under (fun p : Cell => p.i.val < p.j.val)
    (fun p => ∀ l (s : Grid p.n p.n), causalWeights l s p.i p.j = 0)

structure ScoreTrace where
  layer : Nat
  q : Fin {d} → ℝ
  k : Fin {d} → ℝ
  accumulated : ℝ
  rounded : ℝ
  sumError : ℝ
  mulError : ℝ

def Goal.scoreError : Prop :=
  Under (fun p : ScoreTrace =>
    |p.accumulated - ∑ j, p.q j * p.k j| ≤ p.sumError ∧
    |p.rounded - p.accumulated * scoreScale p.layer| ≤ p.mulError)
    (fun p => |p.rounded - dotAfter p.q p.k (scoreScale p.layer)| ≤
      p.mulError + p.sumError * |scoreScale p.layer|)
"""
    proof = "import Spec\nopen TorchLean\n\n" + DOT + f"""
theorem Answer.graph : Goal.graph := by
  have e : (@dotAfter {d}) = (@dotInside {d}) := by
    funext x y s
    exact distribute x y s
  unfold Goal.graph
  rw [e]

theorem Answer.group : Goal.group := by
  intro r
  omega

theorem Answer.mask : Goal.mask := by
  refine ⟨⟨⟨2, 0, 1⟩, by decide⟩, ?_⟩
  intro p hij l s
  unfold causalWeights
  split
  · exact TorchLean.Softmax.innermost_causalMask_eq_zero (diagonal := 0)
      (Tensor.ofCoordFn fun z => s z.1 z.2.1 : Tensor ℝ [p.n,p.n]) p.i p.j hij
  · simp [hij]

theorem Answer.scoreError : Goal.scoreError := by
  refine ⟨⟨⟨0, fun _ => 0, fun _ => 0, 0, 0, 0, 0⟩, by simp⟩, ?_⟩
  intro p hp
  apply (abs_sub_le p.rounded (p.accumulated * scoreScale p.layer) _).trans
  apply add_le_add hp.2
  unfold dotAfter
  rw [← sub_mul, abs_mul]
  exact mul_le_mul_of_nonneg_right hp.1 (abs_nonneg _)
"""
    mapping = dict(dimensions=c, scores={k: g["scores"] for k, g in current["graphs"].items()},
                   weights={k: v["alias"] for k, v in current["state"].items()},
                   nodes={n: {node["name"]: node.get("parameter", node.get("operator", node["kind"]))
                              for node in g["nodes"]} for n, g in current["graphs"].items()},
                   scope="按结构模板实例化实数前向。graph 只证明点积缩放分配后整个定义不变。")
    return spec, proof, DECODER_LEVELS.copy(), mapping
