/- 条件命题同时需要一个满足前提的实例和对所有实例的证明。 -/
universe u
def Under {α : Sort u} (pre post : α → Prop) : Prop :=
  (∃ x, pre x) ∧ ∀ x, pre x → post x

theorem Under.apply {α : Sort u} {pre post : α → Prop} (h : Under pre post)
    (x : α) (hx : pre x) : post x :=
  h.2 x hx

/-- 给出一个满足前提但违背结论的对象。 -/
def Refute {α : Sort u} (pre post : α → Prop) : Prop :=
  ∃ x, pre x ∧ ¬ post x

theorem Refute.incompatible {α : Sort u} {pre post : α → Prop}
    (w : Refute pre post) (h : Under pre post) : False := by
  obtain ⟨x, hpre, hfalse⟩ := w
  exact hfalse (h.apply x hpre)
