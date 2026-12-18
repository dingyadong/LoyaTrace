import Spec
open TorchLean

theorem Answer.transpose : Goal.transpose := by
  intro m n x
  rfl

theorem Answer.scale : Goal.scale := by
  intro m n s x
  funext i j
  exact mul_comm (x i j) s

theorem Answer.hadamard : Goal.hadamard := by
  intro m n x y
  rfl

theorem Answer.subtract : Goal.subtract := by
  intro m n x y
  rfl

theorem Answer.square : Goal.square := by
  intro m n x
  funext i j
  exact pow_two (x i j)

theorem Answer.sigmoid : Goal.sigmoid := by
  intro m n x
  funext i j
  simp only [emitSigmoid, Reference.logistic, one_div, add_comm]

theorem Answer.tril : Goal.tril := by
  intro m n d x
  funext i j
  unfold emitLower Reference.lower
  split <;> split <;> first | rfl | omega

theorem Answer.silu : Goal.silu := by
  intro m n x
  funext i j
  simp only [emitSilu, Reference.silu, Reference.hadamard, Reference.logistic,
    Pi.mul_apply, div_eq_mul_inv, add_comm]

theorem Answer.sigmoidRange : Goal.sigmoidRange := by
  intro m n x i j
  have hp := Real.exp_pos (-(x i j))
  unfold emitSigmoid
  constructor
  · exact div_pos zero_lt_one (add_pos zero_lt_one hp)
  · exact (div_lt_one (add_pos zero_lt_one hp)).2 (lt_add_of_pos_right _ hp)

theorem Answer.sigmoidMass : Goal.sigmoidMass := by
  refine ⟨fun _ _ => 0, ?_⟩
  norm_num [emitSigmoid, Finset.sum_const]

theorem Answer.futureZero : Goal.futureZero := by
  intro m n x i j hij
  unfold emitLower
  exact ite_eq_right (by omega)

theorem Answer.mm : Goal.mm := by
  intro m n p x y
  funext i j
  simp [emitMM, Reference.product, Matrix.mul_apply]

theorem Answer.residual : Goal.residual := by
  intro m n x y
  rfl

theorem Answer.activation : Goal.activation := by
  intro m n x
  funext i j
  simp [emitRelu, Reference.relu, max_def]

theorem Answer.linear : Goal.linear := by
  intro m n p x w b
  funext i j
  simp [emitLinear, Reference.linear, Reference.product, Matrix.mul_apply, add_comm]

theorem Answer.layerNorm : Goal.layerNorm := by
  intro m n x w b eps
  funext i j
  simp only [normRows, Reference.norm, pow_two]
  rw [mul_comm]

theorem Answer.softmax : Goal.softmax := by
  intro m n c x
  funext i j
  unfold rowWeights
  rw [Tensor.get2_eq_getScalar_unstack, Softmax.unstack_innermost_matrix, Softmax.getScalar_vec]
  cases c <;>
    simp [Reference.rows, Softmax.allowed, Attention.causalMask]

theorem Answer.attention : Goal.attention := by
  intro m n d p c s q k v
  have h := fun x : Grid m n => Answer.softmax c x
  funext i j
  simp only [emitAtt, Reference.attention, Reference.product, Matrix.mul_apply,
    Matrix.of_apply, h, dotAfter, Finset.sum_mul]
