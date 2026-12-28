import Mathlib.Algebra.Order.BigOperators.Group.Finset
import NormalForm.OnRange
import NormalForm.Several

/-!
# An integer expression of several loop variables

With every variable but one a number, an expression is one of one variable, and all that is proved of those holds. Where
no comparison mixes variables, the shape in one variable does not depend on the others, and that makes a grid of values
enough.
-/

namespace NormalForm

variable {n : ℕ} {f g : (Fin n → ℕ) → ℤ} {s : Fin n → Shape}

/-! ### One variable at a time -/

mutual

theorem formula_along (i : Fin n) (x : Fin n → ℕ) (t : ℕ) :
    ∀ e : MultiFormula n, (e.along i x).eval t = e.eval (Function.update x i t)
  | .lit _ => rfl
  | .var j => by
    by_cases h : j = i
    · subst h; simp [MultiFormula.along, MultiFormula.eval, Formula.eval]
    · simp [MultiFormula.along, MultiFormula.eval, Formula.eval, h]
  | .add a b | .sub a b | .min a b | .max a b => by
    simp only [MultiFormula.along, MultiFormula.eval, Formula.eval, formula_along i x t a, formula_along i x t b]
  | .mul _ a | .div a _ | .mod a _ => by
    simp only [MultiFormula.along, MultiFormula.eval, Formula.eval, formula_along i x t a]
  | .choose u a b => by
    simp only [MultiFormula.along, MultiFormula.eval, Formula.eval, test_along i x t u, formula_along i x t a,
      formula_along i x t b]

theorem test_along (i : Fin n) (x : Fin n → ℕ) (t : ℕ) :
    ∀ u : MultiTest n, (u.along i x).eval t = u.eval (Function.update x i t)
  | .le a b => by
    simp only [MultiTest.along, MultiTest.eval, Test.eval, formula_along i x t a, formula_along i x t b]
  | .not u => by simp only [MultiTest.along, MultiTest.eval, Test.eval, test_along i x t u]
  | .and u v | .or u v => by
    simp only [MultiTest.along, MultiTest.eval, Test.eval, test_along i x t u, test_along i x t v]

end

/-! ### The shape in one variable does not depend on the others -/

mutual

/-- An expression reads the variables written in it alone. -/
theorem formula_reads {x y : Fin n → ℕ} : ∀ e : MultiFormula n, (∀ j ∈ e.reads, x j = y j) → e.eval x = e.eval y
  | .lit _, _ => rfl
  | .var i, h => by simpa [MultiFormula.eval, MultiFormula.reads] using h
  | .add a b, h | .sub a b, h | .min a b, h | .max a b, h => by
    simp only [MultiFormula.reads, Finset.forall_mem_union] at h
    simp only [MultiFormula.eval, formula_reads a h.1, formula_reads b h.2]
  | .mul _ a, h | .div a _, h | .mod a _, h => by
    simp only [MultiFormula.eval, formula_reads a h]
  | .choose t a b, h => by
    simp only [MultiFormula.reads, Finset.forall_mem_union] at h
    simp only [MultiFormula.eval, test_reads t h.1, formula_reads a h.2.1, formula_reads b h.2.2]

theorem test_reads {x y : Fin n → ℕ} : ∀ t : MultiTest n, (∀ j ∈ t.reads, x j = y j) → t.eval x = t.eval y
  | .le a b, h => by
    simp only [MultiTest.reads, Finset.forall_mem_union] at h
    simp only [MultiTest.eval, formula_reads a h.1, formula_reads b h.2]
  | .not t, h => by simp only [MultiTest.eval, test_reads t h]
  | .and t u, h | .or t u, h => by
    simp only [MultiTest.reads, Finset.forall_mem_union] at h
    simp only [MultiTest.eval, test_reads t h.1, test_reads u h.2]

end

/-- A comparison that reads one variable settles at one place. In that variable it is one function, whatever the others
are. In any other it is constant, and the sign of a constant is settled at once. -/
theorem settle_same {a b : MultiFormula n} (one : (a.reads ∪ b.reads).card ≤ 1) (i : Fin n) (x y : Fin n → ℕ) (s : Shape) :
    s.settle (fun t => (a.along i x).eval t - (b.along i x).eval t) =
      s.settle fun t => (a.along i y).eval t - (b.along i y).eval t := by
  simp only [formula_along]
  by_cases hi : i ∈ a.reads ∪ b.reads
  · have same (t : ℕ) : ∀ j ∈ a.reads ∪ b.reads, Function.update x i t j = Function.update y i t j := fun j hj => by
      simp [Finset.card_le_one.1 one j hj i hi]
    simp only [fun t => formula_reads a fun j hj => same t j (Finset.mem_union_left _ hj),
      fun t => formula_reads b fun j hj => same t j (Finset.mem_union_right _ hj)]
  · have still (z : Fin n → ℕ) (t : ℕ) : ∀ j ∈ a.reads ∪ b.reads, Function.update z i t j = z j := fun j hj =>
      Function.update_of_ne (fun (e : j = i) => hi (e ▸ hj)) ..
    simp only [fun z t => formula_reads a fun j hj => still z t j (Finset.mem_union_left _ hj),
      fun z t => formula_reads b fun j hj => still z t j (Finset.mem_union_right _ hj), Shape.settle, sub_self,
      Int.natAbs_zero, Nat.div_zero]

mutual

theorem formula_shape_same (i : Fin n) (x y : Fin n → ℕ) :
    ∀ e : MultiFormula n, e.mixes = false → (e.along i x).shape = (e.along i y).shape
  | .lit _, _ => rfl
  | .var j, _ => by by_cases h : j = i <;> simp [MultiFormula.along, Formula.shape, h]
  | .add a b, h | .sub a b, h => by
    simp only [MultiFormula.mixes, Bool.or_eq_false_iff] at h
    simp only [MultiFormula.along, Formula.shape, formula_shape_same i x y a h.1, formula_shape_same i x y b h.2]
  | .mul _ a, h | .div a _, h | .mod a _, h => by
    simp only [MultiFormula.along, Formula.shape, formula_shape_same i x y a h]
  | .min a b, h | .max a b, h => by
    simp only [MultiFormula.mixes, Bool.or_eq_false_iff, decide_eq_false_iff_not, not_lt] at h
    simp only [MultiFormula.along, Formula.shape, formula_shape_same i x y a h.2.1, formula_shape_same i x y b h.2.2,
      settle_same h.1 i x y]
  | .choose t a b, h => by
    simp only [MultiFormula.mixes, Bool.or_eq_false_iff] at h
    simp only [MultiFormula.along, Formula.shape, test_shape_same i x y t h.1, formula_shape_same i x y a h.2.1,
      formula_shape_same i x y b h.2.2]

theorem test_shape_same (i : Fin n) (x y : Fin n → ℕ) :
    ∀ t : MultiTest n, t.mixes = false → (t.along i x).shape = (t.along i y).shape
  | .le a b, h => by
    simp only [MultiTest.mixes, Bool.or_eq_false_iff, decide_eq_false_iff_not, not_lt] at h
    simp only [MultiTest.along, Test.shape, formula_shape_same i x y a h.2.1, formula_shape_same i x y b h.2.2,
      settle_same h.1 i x y]
  | .not t, h => by simp only [MultiTest.along, Test.shape, test_shape_same i x y t h]
  | .and t u, h | .or t u, h => by
    simp only [MultiTest.mixes, Bool.or_eq_false_iff] at h
    simp only [MultiTest.along, Test.shape, test_shape_same i x y t h.1, test_shape_same i x y u h.2]

end

theorem multi_straight : Statement.multi_straight := fun n e h i x => by
  have := formula_straight (e.along i x)
  rwa [formula_shape_same i x 0 e h, funext fun t => formula_along i x t e] at this

/-! ### A grid of values is enough -/

/-- Two functions that are straight in each variable agree on all of a set of points where they agree on its points in
the grid. The set holds, with a point, the ones below it. A point outside the grid is on the line of two such ones. -/
theorem StraightIn.agree {Q : (Fin n → ℕ) → Prop} (hf : StraightIn f s) (hg : StraightIn g s)
    (below : ∀ x i t, Q x → t ≤ x i → Q (Function.update x i t))
    (h : ∀ x, Q x → (∀ i, x i < (s i).past + 2 * (s i).period) → f x = g x) (x : Fin n → ℕ) (hx : Q x) : f x = g x := by
  induction hk : ∑ i, x i using Nat.strong_induction_on generalizing x with
  | _ k ih =>
    by_cases small : ∀ i, x i < (s i).past + 2 * (s i).period
    · exact h x hx small
    · obtain ⟨i, hi⟩ := not_forall.1 small
      obtain ⟨y, hy⟩ := Nat.exists_eq_add_of_le' (show 2 * (s i).period ≤ x i by omega)
      have smaller (t : ℕ) (ht : t < x i) : f (Function.update x i t) = g (Function.update x i t) := by
        refine ih _ (hk ▸ Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ i, by simpa using ht⟩) _
          (below x i t hx ht.le) rfl
        by_cases e : j = i
        · subst e; simpa using ht.le
        · simp [e]
      have pos := (hf i x).pos
      have hf := (hf i x).step y (by omega)
      have hg := (hg i x).step y (by omega)
      have := smaller y (by omega)
      have := smaller (y + (s i).period) (by omega)
      simp only [← hy, Function.update_eq_self] at hf hg
      omega

theorem StraightIn.both {t : Fin n → Shape} (hf : StraightIn f s) (hg : StraightIn g t) :
    StraightIn f (fun i => (s i).join (t i)) ∧ StraightIn g fun i => (s i).join (t i) :=
  ⟨fun i x => ((hf i x).both (hg i x)).1, fun i x => ((hf i x).both (hg i x)).2⟩

theorem grid_fixes : Statement.grid_fixes := fun _ _ _ _ _ hf hg h x =>
  (hf.both hg).1.agree (Q := fun _ => True) (hf.both hg).2 (fun _ _ _ _ _ => trivial) (fun x _ => h x) x trivial

theorem same_by_grid : Statement.same_by_grid := by
  intro n a b ha hb
  have ha := multi_straight n a ha
  have hb := multi_straight n b hb
  refine ⟨⟨fun h x _ => h x, grid_fixes n _ _ _ _ ha hb⟩, fun r =>
    ⟨fun h x hx => h x fun i => (hx i).trans_le (min_le_left ..), fun h => ?_⟩⟩
  refine (ha.both hb).1.agree (ha.both hb).2 (fun x i t hx ht j => ?_) fun x hx small =>
    h x fun i => lt_min (hx i) (small i)
  by_cases e : j = i
  · subst e; simpa using ht.trans_lt (hx j)
  · simpa [e] using hx j

instance (a b : MultiFormula n) [ha : Fact (a.mixes = false)] [hb : Fact (b.mixes = false)] : Decidable (a.Same b) :=
  decidable_of_iff _ (same_by_grid n a b ha.out hb.out).1.symm

end NormalForm
