import Framework
import TorchLean.NN.Attention.CausalMask

open TorchLean
noncomputable section
abbrev Grid (m n : Nat) := Fin m → Fin n → ℝ

def rowWeights {m n : Nat} (causal : Bool) (x : Grid m n) : Grid m n :=
  let scores : Tensor ℝ [m,n] := Tensor.ofCoordFn fun z => x z.1 z.2.1
  let mask := if causal then some (Attention.causalMask m n 0) else none
  fun i j => Tensor.get2 (Softmax.innermost scores mask) i j

def dotAfter {n : Nat} (x y : Fin n → ℝ) (s : ℝ) :=
  (∑ k, x k * y k) * s
def dotInside {n : Nat} (x y : Fin n → ℝ) (s : ℝ) :=
  ∑ k, x k * y k * s

def normRows {m n : Nat} (x : Grid m n) (w b : Fin n → ℝ) (eps : ℝ) : Grid m n :=
  fun i j =>
    let avg := (∑ k, x i k) / (n : ℝ)
    let variance := (∑ k, (x i k - avg)^2) / (n : ℝ)
    (x i j - avg) / Real.sqrt (variance + eps) * w j + b j

/- 固定形状实数语义。这里的算子适用于任意相容维度，分母按 Lean 实数运算理解。
   执行入口只接受正维度与正的 LayerNorm epsilon。-/
def emitMM {m n p : Nat} (a : Grid m n) (b : Grid n p) : Grid m p :=
  fun i j => ∑ k, a i k * b k j

def emitAdd {m n : Nat} (a b : Grid m n) : Grid m n := fun i j => a i j + b i j
def emitRelu {m n : Nat} (x : Grid m n) : Grid m n := fun i j => max 0 (x i j)
def emitTranspose {m n : Nat} (x : Grid m n) : Grid n m := fun i j => x j i
def emitScale {m n : Nat} (s : ℝ) (x : Grid m n) : Grid m n := fun i j => x i j * s
def emitMul {m n : Nat} (x y : Grid m n) : Grid m n := fun i j => x i j * y i j
def emitSub {m n : Nat} (x y : Grid m n) : Grid m n := fun i j => x i j - y i j
def emitSquare {m n : Nat} (x : Grid m n) : Grid m n := fun i j => x i j ^ 2
def emitSigmoid {m n : Nat} (x : Grid m n) : Grid m n :=
  fun i j => 1 / (1 + Real.exp (-(x i j)))
def emitLower {m n : Nat} (d : Int) (x : Grid m n) : Grid m n :=
  fun i j => if (j.val : Int) ≤ i.val + d then x i j else 0
def emitSilu {m n : Nat} (x : Grid m n) : Grid m n :=
  fun i j => x i j / (1 + Real.exp (-(x i j)))

def emitLinear {m n p : Nat} (a : Grid m n) (w : Grid p n) (bias : Fin p → ℝ) : Grid m p :=
  fun i j => (∑ k, a i k * w j k) + bias j

def emitAtt {m n d p : Nat} (causal : Bool) (scale : ℝ)
    (q : Grid m d) (k : Grid n d) (v : Grid n p) : Grid m p :=
  let scores : Grid m n := fun i j => dotAfter (q i) (k j) scale
  fun i j => ∑ l, rowWeights causal scores i l * v l j

namespace Reference

def transposed {m n : Nat} (x : Grid m n) : Grid n m := (Matrix.of x).transpose
def scaled {m n : Nat} (s : ℝ) (x : Grid m n) : Grid m n := s • x
def hadamard {m n : Nat} (x y : Grid m n) : Grid m n := x * y
def difference {m n : Nat} (x y : Grid m n) : Grid m n := x - y
def squared {m n : Nat} (x : Grid m n) : Grid m n := hadamard x x
def logistic {m n : Nat} (x : Grid m n) : Grid m n :=
  fun i j => (Real.exp (-(x i j)) + 1)⁻¹
def lower {m n : Nat} (d : Int) (x : Grid m n) : Grid m n :=
  fun i j => if (j.val : Int) - i.val > d then 0 else x i j
def silu {m n : Nat} (x : Grid m n) : Grid m n := hadamard x (logistic x)

def product {m n p : Nat} (a : Grid m n) (b : Grid n p) : Grid m p :=
  fun i j => (Matrix.of a * Matrix.of b) i j

def residual {m n : Nat} (a b : Grid m n) : Grid m n := a + b

def relu {m n : Nat} (x : Grid m n) : Grid m n :=
  fun i j => if 0 ≤ x i j then x i j else 0

def linear {m n p : Nat} (a : Grid m n) (w : Grid p n) (bias : Fin p → ℝ) : Grid m p :=
  fun i j => bias j + product a (fun r s => w s r) i j

def norm {m n : Nat} (x : Grid m n) (w b : Fin n → ℝ) (eps : ℝ) : Grid m n :=
  fun i j =>
    let centered := fun k => x i k - (∑ r, x i r) / (n : ℝ)
    let var := (∑ k, centered k * centered k) / (n : ℝ)
    w j * (centered j / Real.sqrt (var + eps)) + b j

def rows {m n : Nat} (causal : Bool) (s : Grid m n) : Grid m n :=
  fun i j =>
    let mass := fun r : Fin n =>
      if causal = false ∨ r.val ≤ i.val then Real.exp (s i r) else 0
    mass j / ∑ r, mass r

def attention {m n d p : Nat} (causal : Bool) (scale : ℝ)
    (q : Grid m d) (k : Grid n d) (v : Grid n p) : Grid m p :=
  let scores : Grid m n := fun i j => ∑ l, q i l * k j l * scale
  product (rows causal scores) v

end Reference

def Goal.mm : Prop := ∀ {m n p} (x : Grid m n) (y : Grid n p), emitMM x y = Reference.product x y
def Goal.transpose : Prop := ∀ {m n} (x : Grid m n), emitTranspose x = Reference.transposed x
def Goal.scale : Prop := ∀ {m n} (s : ℝ) (x : Grid m n), emitScale s x = Reference.scaled s x
def Goal.hadamard : Prop := ∀ {m n} (x y : Grid m n), emitMul x y = Reference.hadamard x y
def Goal.subtract : Prop := ∀ {m n} (x y : Grid m n), emitSub x y = Reference.difference x y
def Goal.square : Prop := ∀ {m n} (x : Grid m n), emitSquare x = Reference.squared x
def Goal.sigmoid : Prop := ∀ {m n} (x : Grid m n), emitSigmoid x = Reference.logistic x
def Goal.tril : Prop := ∀ {m n} (d : Int) (x : Grid m n), emitLower d x = Reference.lower d x
def Goal.silu : Prop := ∀ {m n} (x : Grid m n), emitSilu x = Reference.silu x
def Goal.sigmoidRange : Prop := ∀ {m n} (x : Grid m n) i j,
  0 < emitSigmoid x i j ∧ emitSigmoid x i j < 1
def Goal.sigmoidMass : Prop := ∃ x : Grid 1 3, (∑ j, emitSigmoid x 0 j) ≠ 1
def Goal.futureZero : Prop := ∀ {m n} (x : Grid m n) i j,
  i.val < j.val → emitLower 0 x i j = 0
def Goal.residual : Prop := ∀ {m n} (x y : Grid m n), emitAdd x y = Reference.residual x y
def Goal.activation : Prop := ∀ {m n} (x : Grid m n), emitRelu x = Reference.relu x
def Goal.linear : Prop := ∀ {m n p} (x : Grid m n) (w : Grid p n) (b : Fin p → ℝ),
  emitLinear x w b = Reference.linear x w b
def Goal.layerNorm : Prop := ∀ {m n} (x : Grid m n) (w b : Fin n → ℝ) (eps : ℝ),
  normRows x w b eps = Reference.norm x w b eps
def Goal.softmax : Prop := ∀ {m n} (c : Bool) (x : Grid m n), rowWeights c x = Reference.rows c x
def Goal.attention : Prop := ∀ {m n d p} (c : Bool) (s : ℝ) (q : Grid m d) (k : Grid n d) (v : Grid n p),
  emitAtt c s q k v = Reference.attention c s q k v
