import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FinCases
import NormalForm.OnRange
import NormalForm.Several

/-!
# An integer expression of several loop variables

With every variable but one a number, an expression is one of one variable, and all that is proved of those holds. A
function that splits is fixed by its axes, so its parts have a form each. Where no comparison mixes variables, the shape
in one variable does not depend on the others, and that makes a grid of values enough.
-/

namespace NormalForm

variable {n : ℕ} {f g : (Fin n → ℕ) → ℤ} {c : ℤ} {p : Fin n → ℕ → ℤ} {r : Fin n → ℕ} {s : Fin n → Shape}
  {S T : SplitForm n}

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

theorem along_eval : Statement.along_eval := fun _ e i x t => formula_along i x t e

/-! ### A function that splits is fixed by its axes -/

/-- On the axis of `i` every other part is zero. -/
theorem sum_single (zero : ∀ i, p i 0 = 0) (i : Fin n) (t : ℕ) : ∑ j, p j ((Pi.single i t : Fin n → ℕ) j) = p i t := by
  rw [Finset.sum_eq_single i (fun j _ ne => by simp [ne, zero]) (by simp), Pi.single_eq_same]

theorem part_zero (f : (Fin n → ℕ) → ℤ) (i : Fin n) : part f i 0 = 0 := by simp [part]

theorem box_split_unique : Statement.box_split_unique := by
  intro n f r c p pos h
  have origin : f 0 = c := by simpa [h.zero] using h.sum 0 pos
  refine ⟨origin.symm, fun i t ht => ?_⟩
  have axis := h.sum (Pi.single i t) fun j => by
    by_cases e : j = i
    · subst e; simpa using ht
    · simpa [e] using pos j
  rw [sum_single h.zero] at axis
  rw [part, axis, origin]
  ring

/-- A function splits exactly when it splits on every box. -/
theorem SplitsAs.on (h : SplitsAs f c p) (r : Fin n → ℕ) : SplitsOnAs f r c p := ⟨h.zero, fun x _ => h.sum x⟩

theorem split_unique : Statement.split_unique := fun n f c p h =>
  have fixed (t : ℕ) := box_split_unique n f (fun _ => t + 1) c p (fun _ => t.succ_pos) (h.on _)
  ⟨(fixed 0).1, funext fun i => funext fun t => (fixed t).2 i t t.lt_succ_self⟩

theorem splits_iff : Statement.splits_iff := by
  refine fun n f => ⟨fun ⟨c, p, h⟩ => ?_, fun h => ⟨f 0, part f, part_zero f, h⟩⟩
  obtain ⟨rfl, rfl⟩ := split_unique n f c p h
  exact h.sum

theorem box_splits_iff : Statement.box_splits_iff := by
  refine fun n f r => ⟨fun ⟨c, p, h⟩ x hx => ?_, fun h => ⟨f 0, part f, part_zero f, h⟩⟩
  obtain ⟨rfl, fixed⟩ := box_split_unique n f r c p (fun i => (Nat.zero_le _).trans_lt (hx i)) h
  rw [h.sum x hx, Finset.sum_congr rfl fun i _ => fixed i (x i) (hx i)]

instance (f : (Fin n → ℕ) → ℤ) (r : Fin n → ℕ) : Decidable (SplitsOn f r) := decidable_of_iff _ (box_splits_iff n f r).symm

theorem split_by_axes : Statement.split_by_axes := by
  refine fun n f g hf hg => ⟨fun h => ⟨h 0, fun i t => h _⟩, fun ⟨origin, axes⟩ x => ?_⟩
  rw [(splits_iff n f).1 hf, (splits_iff n g).1 hg]
  simp only [part, origin, axes]

theorem same_by_axes : Statement.same_by_axes := by
  intro n a b ha hb
  refine (split_by_axes n _ _ ha hb).trans (and_congr_right fun _ => forall_congr' fun i => ?_)
  have h := (formula_by_values (a.along i 0) (b.along i 0)).1
  simp only [Formula.Same, formula_along] at h
  exact h

/-! ### The normal form -/

theorem part_eval : Statement.part_eval := fun _ e i =>
  funext fun t => congrArg (· - e.eval 0) (formula_along i 0 t e)

/-- The normal form is the value at the origin and the forms of the parts. -/
theorem splitFormOf_iff : SplitFormOf f S ↔ Splits f ∧ S.constant = f 0 ∧ ∀ i, FormOf (part f i) (S.parts i) := by
  constructor
  · rintro ⟨p, h, forms⟩
    obtain ⟨origin, rfl⟩ := split_unique n f _ p h
    exact ⟨⟨_, _, h⟩, origin, forms⟩
  · rintro ⟨h, origin, forms⟩
    exact ⟨part f, ⟨part_zero f, origin ▸ (splits_iff n f).1 h⟩, forms⟩

theorem split_form_unique : Statement.split_form_unique := by
  intro n f g S T hS hT
  obtain ⟨hf, cS, pS⟩ := splitFormOf_iff.1 hS
  obtain ⟨hg, cT, pT⟩ := splitFormOf_iff.1 hT
  obtain ⟨c, parts⟩ := S
  obtain ⟨c', parts'⟩ := T
  constructor
  · intro h
    obtain rfl : f = g := funext h
    exact congrArg₂ _ (cS.trans cT.symm) (funext fun i => (pS i).unique (pT i))
  · rintro ⟨⟩ x
    rw [(splits_iff n f).1 hf, (splits_iff n g).1 hg, ← cS, ← cT]
    simp only [← form_says _ _ (pS _), ← form_says _ _ (pT _)]

theorem split_form_computed : Statement.split_form_computed := fun _ e h =>
  splitFormOf_iff.2 ⟨h, rfl, fun i => part_eval _ e i ▸ form_computed (e.part i)⟩

theorem split_form_exists : Statement.split_form_exists := fun n e =>
  ⟨fun h => ⟨e.splitForm, split_form_computed n e h, fun _ hS =>
      (split_form_unique n _ _ _ _ hS (split_form_computed n e h)).1 fun _ => rfl⟩,
    fun h _ hS => h (splitFormOf_iff.1 hS).1⟩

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

/-- A sum of parts is straight in each variable as its part is. -/
theorem StraightIn.sum (h : StraightIn f s) : StraightIn (fun x => f 0 + ∑ i, part f i (x i)) s := by
  intro i x
  have one (t : ℕ) : f 0 + ∑ j, part f j (Function.update x i t j) =
      f (Function.update 0 i t) + ∑ j ∈ Finset.univ.erase i, part f j (x j) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Finset.sum_congr rfl fun j hj => by
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)], Function.update_self]
    simp only [part, Pi.single]
    ring
  simp only [one]
  exact ⟨(h i 0).pos, fun t ht => by linear_combination (h i 0).step t ht⟩

theorem splits_by_grid : Statement.splits_by_grid := fun n e he =>
  have h := multi_straight n e he
  ⟨fun ⟨c, p, hp⟩ => ⟨c, p, hp.on _⟩, fun hs => (splits_iff n _).2 fun x =>
    h.agree (Q := fun _ => True) h.sum (fun _ _ _ _ _ => trivial)
      (fun x _ => (box_splits_iff n _ _).1 hs x) x trivial⟩

instance (a b : MultiFormula n) [ha : Fact (a.mixes = false)] [hb : Fact (b.mixes = false)] : Decidable (a.Same b) :=
  decidable_of_iff _ (same_by_grid n a b ha.out hb.out).1.symm

instance (e : MultiFormula n) [he : Fact (e.mixes = false)] : Decidable (Splits e.eval) :=
  decidable_of_iff _ (splits_by_grid n e he.out).symm

/-! ### The limit -/

/-- With the other variable at `past + period`, the first step past the threshold rises by `period` and the next one by
nothing. -/
theorem min_mixes : Statement.min_mixes := by
  refine ⟨by decide, fun i past period h => ?_, fun h => ?_⟩
  · have h := h fun _ => past + period
    have pos := h.pos
    have step := h.step past le_rfl
    fin_cases i <;> simp [MultiFormula.eval, Function.update] at step <;> omega
  · have := (splits_iff 2 _).1 h fun _ => 1
    simp [MultiFormula.eval, part, Fin.sum_univ_two] at this

/-! ### On a box -/

/-- A box where every part has a form has a point. -/
theorem splitFormOn_iff : SplitFormOn f r S ↔
    (∀ i, 0 < r i) ∧ SplitsOn f r ∧ S.constant = f 0 ∧ ∀ i, FormOn (part f i) (r i) (S.parts i) := by
  constructor
  · rintro ⟨p, h, forms⟩
    have pos (i : Fin n) : 0 < r i := Nat.pos_of_ne_zero fun e => (range_exists (p i)).1 _ (e ▸ forms i)
    obtain ⟨origin, fixed⟩ := box_split_unique n f r _ p pos h
    exact ⟨pos, ⟨_, _, h⟩, origin, fun i => (forms i).congr (fixed i)⟩
  · rintro ⟨-, h, origin, forms⟩
    exact ⟨part f, ⟨part_zero f, origin ▸ (box_splits_iff n f r).1 h⟩, forms⟩

theorem box_form_unique : Statement.box_form_unique := by
  intro n f g r S T hS hT
  obtain ⟨pos, hf, cS, pS⟩ := splitFormOn_iff.1 hS
  obtain ⟨-, hg, cT, pT⟩ := splitFormOn_iff.1 hT
  obtain ⟨c, parts⟩ := S
  obtain ⟨c', parts'⟩ := T
  constructor
  · intro h
    have origin : f 0 = g 0 := h 0 pos
    refine congrArg₂ _ (cS.trans (origin.trans cT.symm)) (funext fun i => ((pS i).congr fun t ht => ?_).unique (pT i))
    rw [part, part, origin, h (Pi.single i t) fun j => ?_]
    by_cases e : j = i
    · subst e; simpa using ht
    · simpa [e] using pos j
  · rintro ⟨⟩ x hx
    rw [(box_splits_iff n f r).1 hf x hx, (box_splits_iff n g r).1 hg x hx, ← cS, ← cT]
    exact congrArg _ (Finset.sum_congr rfl fun i _ =>
      (range_says _ _ _ (pS i) _ (hx i)).symm.trans (range_says _ _ _ (pT i) _ (hx i)))

theorem box_form_computed : Statement.box_form_computed := fun _ f r pos h =>
  splitFormOn_iff.2 ⟨pos, h, rfl, fun i => range_computed (part f i) (r i) (pos i)⟩

theorem box_form_exists : Statement.box_form_exists := fun n f r pos =>
  ⟨fun h => ⟨splitFormOn f r, box_form_computed n f r pos h, fun _ hS =>
      (box_form_unique n _ _ _ _ _ hS (box_form_computed n f r pos h)).1 fun _ _ => rfl⟩,
    fun h _ hS => h (splitFormOn_iff.1 hS).2.1⟩

theorem box_form_settles : Statement.box_form_settles := fun _ _ _ ⟨p, h, forms⟩ r long =>
  ⟨p, h.on r, fun i => range_settles _ _ (forms i) _ (long i)⟩

end NormalForm
