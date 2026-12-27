import Mathlib.Data.Int.GCD
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import NormalForm.Statements

/-!
# An integer expression of one loop variable has one normal form

First what a straight function is good for: a wider shape, any number of periods at once, and equality by values. Then
the shape of every expression, by recursion on it. Last the normal form: the least threshold does not depend on the
period, and two periods give their greatest common divisor.
-/

namespace NormalForm

variable {α : Type} {f g : ℕ → ℤ} {p q : ℕ → α} {T U L M : ℕ}

/-! ### Straight and repeating functions -/

/-- `k` periods add `k` times what one adds. -/
theorem Straight.many (h : Straight f T L) {x : ℕ} (hx : T ≤ x) (k : ℕ) :
    f (x + k * L) = f x + k * (f (x + L) - f x) := by
  have two (k : ℕ) : f (x + k * L) = f x + k * (f (x + L) - f x) ∧
      f (x + (k + 1) * L) = f x + (k + 1) * (f (x + L) - f x) := by
    induction k with
    | zero => simp
    | succ k ih =>
      refine ⟨by simpa using ih.2, ?_⟩
      have := h.step (x + k * L) (by omega)
      rw [show x + k * L + 2 * L = x + (k + 1 + 1) * L by ring, show x + k * L + L = x + (k + 1) * L by ring] at this
      push_cast
      linear_combination this + 2 * ih.2 - ih.1
  exact (two k).1

theorem Straight.wider (h : Straight f T L) (hT : T ≤ U) (hL : L ∣ M) (hM : 0 < M) : Straight f U M := by
  obtain ⟨k, rfl⟩ := hL
  refine ⟨hM, fun x hx => ?_⟩
  have hx : T ≤ x := hT.trans hx
  rw [show x + 2 * (L * k) = x + (2 * k) * L by ring, show L * k = k * L by ring, h.many hx, h.many hx]
  push_cast
  ring

theorem Repeats.many (h : Repeats p T L) {x : ℕ} (hx : T ≤ x) (k : ℕ) : p (x + k * L) = p x := by
  induction k with
  | zero => simp
  | succ k ih => rw [← ih, ← h.step (x + k * L) (by omega)]; congr 1; ring

theorem Repeats.wider (h : Repeats p T L) (hT : T ≤ U) (hL : L ∣ M) (hM : 0 < M) : Repeats p U M := by
  obtain ⟨k, rfl⟩ := hL
  exact ⟨hM, fun x hx => by rw [mul_comm, h.many (hT.trans hx)]⟩

/-- Both functions have the joined shape. -/
theorem Straight.both {s t : Shape} (hf : Straight f s.past s.period) (hg : Straight g t.past t.period) :
    Straight f (s.join t).past (s.join t).period ∧ Straight g (s.join t).past (s.join t).period :=
  have pos := Nat.lcm_pos hf.pos hg.pos
  ⟨hf.wider (le_max_left ..) (Nat.dvd_lcm_left ..) pos, hg.wider (le_max_right ..) (Nat.dvd_lcm_right ..) pos⟩

theorem Repeats.both {s t : Shape} (hp : Repeats p s.past s.period) (hq : Repeats q t.past t.period) :
    Repeats p (s.join t).past (s.join t).period ∧ Repeats q (s.join t).past (s.join t).period :=
  have pos := Nat.lcm_pos hp.pos hq.pos
  ⟨hp.wider (le_max_left ..) (Nat.dvd_lcm_left ..) pos, hq.wider (le_max_right ..) (Nat.dvd_lcm_right ..) pos⟩

/-- Two lines that agree at two points agree. With `U` ahead of both thresholds, or past them. -/
theorem Straight.agree (hf : Straight f T L) (hg : Straight g T L)
    (h : ∀ x < max U T + 2 * L, U ≤ x → f x = g x) (x : ℕ) : U ≤ x → f x = g x := by
  induction x using Nat.strong_induction_on with
  | _ x ih =>
    intro hU
    by_cases hx : x < max U T + 2 * L
    · exact h x hx hU
    · obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le' (show 2 * L ≤ x by omega)
      have pos := hf.pos
      have := hf.step y (by omega)
      have := hg.step y (by omega)
      have := ih y (by omega) (by omega)
      have := ih (y + L) (by omega) (by omega)
      omega

theorem Repeats.agree (h : Repeats p T L) {b : α} (hb : ∀ x < T + L, p x = b) (x : ℕ) : p x = b := by
  induction x using Nat.strong_induction_on with
  | _ x ih =>
    by_cases hx : x < T + L
    · exact hb x hx
    · obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le' (show L ≤ x by omega)
      rw [h.step y (by omega)]
      exact ih y (by have := h.pos; omega)

theorem agree_everywhere : Statement.agree_everywhere := fun _ _ _ _ hf hg h x =>
  have both := hf.both hg
  both.1.agree (U := 0) both.2 (fun x hx _ => h x (by simpa [Shape.enough] using hx)) x (Nat.zero_le x)

/-! ### Every expression has the shape -/

theorem Straight.add (hf : Straight f T L) (hg : Straight g T L) : Straight (fun x => f x + g x) T L :=
  ⟨hf.pos, fun x hx => by linear_combination hf.step x hx + hg.step x hx⟩

theorem Straight.mul (n : ℤ) (hf : Straight f T L) : Straight (fun x => n * f x) T L :=
  ⟨hf.pos, fun x hx => by linear_combination n * hf.step x hx⟩

theorem Straight.sub (hf : Straight f T L) (hg : Straight g T L) : Straight (fun x => f x - g x) T L := by
  simpa [sub_eq_add_neg] using hf.add (hg.mul (-1))

/-- Over `n` periods the function adds `n` times its slope, so the quotient adds the slope. -/
theorem Straight.div (hf : Straight f T L) (n : ℕ+) : Straight (fun x => f x / (n : ℕ)) T (L * n) := by
  have n0 : ((n : ℕ) : ℤ) ≠ 0 := by simp
  refine ⟨Nat.mul_pos hf.pos n.pos, fun x hx => ?_⟩
  have once := hf.many hx n
  have twice := hf.many hx (2 * n)
  rw [show x + 2 * (L * n) = x + 2 * n * L by ring, show x + L * n = x + n * L by ring]
  simp only [once, twice]
  push_cast
  rw [show f x + 2 * ((n : ℕ) : ℤ) * (f (x + L) - f x) = f x + (n : ℕ) * (2 * (f (x + L) - f x)) by ring,
    Int.add_mul_ediv_left _ _ n0, Int.add_mul_ediv_left _ _ n0]
  ring

theorem Straight.mod (hf : Straight f T L) (n : ℕ+) : Straight (fun x => f x % (n : ℕ)) T (L * n) := by
  simp only [Int.emod_def]
  exact (hf.wider le_rfl (Dvd.intro _ rfl) (Nat.mul_pos hf.pos n.pos)).sub ((hf.div n).mul (n : ℕ))

/-- A line does not change its sign after `|v| / |s| + 1` periods. -/
theorem sign_settled (v s : ℤ) {k : ℕ} (hk : v.natAbs / s.natAbs + 1 ≤ k) :
    v + (k + 1 : ℕ) * s ≤ 0 ↔ v + k * s ≤ 0 := by
  rcases eq_or_ne s 0 with rfl | h
  · simp
  · have far : v.natAbs < k * s.natAbs := Nat.lt_mul_of_div_lt (by omega) (Int.natAbs_pos.2 h)
    have far : |v| < k * |s| := by rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs]; exact_mod_cast far
    push_cast
    obtain ⟨low, high⟩ := abs_lt.1 far
    rcases h.lt_or_gt with h | h
    · rw [abs_of_neg h] at low high
      constructor <;> intro <;> nlinarith
    · rw [abs_of_pos h] at low high
      constructor <;> intro <;> nlinarith

theorem Straight.settle {s : Shape} (hg : Straight g s.past s.period) :
    Repeats (fun x => decide (g x ≤ 0)) (s.settle g).past (s.settle g).period := by
  refine ⟨hg.pos, fun x hx => decide_eq_decide.2 ?_⟩
  let wait (i : ℕ) : ℕ := (g (s.past + i)).natAbs / (g (s.past + i + s.period) - g (s.past + i)).natAbs + 1
  have hx : s.past + s.period * (Finset.range s.period).sup wait ≤ x := hx
  obtain ⟨i, k, hi, rfl⟩ : ∃ i k, i < s.period ∧ x = s.past + i + k * s.period :=
    ⟨(x - s.past) % s.period, (x - s.past) / s.period, Nat.mod_lt _ hg.pos, by
      have := Nat.mod_add_div' (x - s.past) s.period
      omega⟩
  have long : (Finset.range s.period).sup wait ≤ k := by
    by_contra lt
    have := Nat.mul_le_mul_left s.period (show k + 1 ≤ (Finset.range s.period).sup wait by omega)
    rw [Nat.mul_add, Nat.mul_comm s.period k] at this
    omega
  change g (_ + s.period) ≤ 0 ↔ _
  rw [show s.past + i + k * s.period + s.period = s.past + i + (k + 1) * s.period by ring,
    hg.many (Nat.le_add_right ..), hg.many (Nat.le_add_right ..)]
  exact sign_settled _ _ ((Finset.le_sup (f := wait) (Finset.mem_range.2 hi)).trans long)

theorem Straight.choose {p : ℕ → Bool} (hp : Repeats p T L) (hf : Straight f T L) (hg : Straight g T L) :
    Straight (fun x => if p x then f x else g x) T L :=
  ⟨hf.pos, fun x hx => by
    have once := hp.many hx 1
    have twice := hp.many hx 2
    rw [one_mul] at once
    simp only [once, twice]
    split
    exacts [hf.step x hx, hg.step x hx]⟩

/-- The comparison of two functions, and the side it picks. -/
theorem Straight.compare {s t : Shape} (hf : Straight f s.past s.period) (hg : Straight g t.past t.period) :
    let r := (s.join t).settle fun x => f x - g x
    Repeats (fun x => decide (f x ≤ g x)) r.past r.period ∧ Straight f r.past r.period ∧ Straight g r.past r.period := by
  obtain ⟨hf, hg⟩ := hf.both hg
  exact ⟨by simpa using (hf.sub hg).settle, hf.wider (Nat.le_add_right ..) dvd_rfl hf.pos,
    hg.wider (Nat.le_add_right ..) dvd_rfl hg.pos⟩

mutual

theorem formula_straight' : ∀ e : Formula, Straight e.eval e.shape.past e.shape.period
  | .lit _ => ⟨one_pos, fun _ _ => by simp [Formula.eval]⟩
  | .var => ⟨one_pos, fun _ _ => by simp [Formula.eval]; ring⟩
  | .add a b => have h := (formula_straight' a).both (formula_straight' b); h.1.add h.2
  | .sub a b => have h := (formula_straight' a).both (formula_straight' b); h.1.sub h.2
  | .mul n a => (formula_straight' a).mul n
  | .div a n => (formula_straight' a).div n
  | .mod a n => (formula_straight' a).mod n
  | .min a b => by
    obtain ⟨h, ha, hb⟩ := (formula_straight' a).compare (formula_straight' b)
    simpa [Formula.eval, Formula.shape, min_def] using Straight.choose h ha hb
  | .max a b => by
    obtain ⟨h, ha, hb⟩ := (formula_straight' a).compare (formula_straight' b)
    simpa [Formula.eval, Formula.shape, max_def] using Straight.choose h hb ha
  | .choose t a b => by
    obtain ⟨ha, hb⟩ := (formula_straight' a).both (formula_straight' b)
    have ht := test_repeats' t
    have pos := Nat.lcm_pos ht.pos ha.pos
    exact Straight.choose (ht.wider (le_max_left ..) (Nat.dvd_lcm_left ..) pos)
      (ha.wider (le_max_right ..) (Nat.dvd_lcm_right ..) pos) (hb.wider (le_max_right ..) (Nat.dvd_lcm_right ..) pos)

theorem test_repeats' : ∀ t : Test, Repeats t.eval t.shape.past t.shape.period
  | .le a b => ((formula_straight' a).compare (formula_straight' b)).1
  | .not t => ⟨(test_repeats' t).pos, fun x hx => congrArg Bool.not ((test_repeats' t).step x hx)⟩
  | .and t u => have h := (test_repeats' t).both (test_repeats' u)
    ⟨h.1.pos, fun x hx => congrArg₂ and (h.1.step x hx) (h.2.step x hx)⟩
  | .or t u => have h := (test_repeats' t).both (test_repeats' u)
    ⟨h.1.pos, fun x hx => congrArg₂ or (h.1.step x hx) (h.2.step x hx)⟩

end

theorem formula_straight : Statement.formula_straight := formula_straight'

theorem test_repeats : Statement.test_repeats := test_repeats'

/-! ### Decided by values -/

/-- Where the first `m` values are enough with no size, they are enough on every range. -/
theorem on_range {P : ℕ → Prop} {m : ℕ} (h : (∀ x < m, P x) → ∀ x, P x) :
    ((∀ x, P x) ↔ ∀ x < m, P x) ∧ ∀ n, (∀ x < n, P x) ↔ ∀ x < min n m, P x := by
  refine ⟨⟨fun h x _ => h x, h⟩, fun n => ⟨fun h x hx => h x (by omega), fun hn => ?_⟩⟩
  rcases le_total n m with le | le
  · simpa [le] using hn
  · exact fun x _ => h (by simpa [le] using hn) x

theorem formula_by_values : Statement.formula_by_values := fun a b =>
  on_range (agree_everywhere _ _ _ _ (formula_straight a) (formula_straight b))

theorem test_by_values : Statement.test_by_values := fun t _ => on_range (test_repeats t).agree

instance (a b : Formula) : Decidable (a.Same b) := decidable_of_iff _ (formula_by_values a b).1.symm

instance (t : Test) : Decidable t.Always := decidable_of_iff _ (test_by_values t true).1.symm

instance (t : Test) : Decidable t.Never := decidable_of_iff _ (test_by_values t false).1.symm

/-! ### The normal form -/

/-- Whether a straight function has another shape too is a question about its first values: what two steps of the other
period differ by is straight itself. -/
theorem Straight.by_values (hf : Straight f T L) (hM : 0 < M)
    (h : ∀ x < max U T + 2 * L, U ≤ x → f (x + 2 * M) - f (x + M) = f (x + M) - f x) : Straight f U M :=
  have shift (d : ℕ) : Straight (fun x => f (x + d)) T L := ⟨hf.pos, fun x hx => by
    simpa [Nat.add_right_comm] using hf.step (x + d) (by omega)⟩
  ⟨hM, ((shift (2 * M)).sub (shift M)).agree ((shift M).sub (shift 0)) h⟩

/-- The threshold of one period is a threshold of any other that works at all. -/
theorem Straight.past (hf : Straight f T L) (hg : Straight f U M) : Straight f T M := by
  have far : Straight f (max T U) M := hg.wider (le_max_right ..) dvd_rfl hg.pos
  refine ⟨hg.pos, fun x hx => ?_⟩
  -- Past `U` along the class of `x` modulo `L`, two steps of `M` add the same. So they do at `x`.
  have at_ (k : ℕ) := far.step (x + (U + k) * L) (by have := Nat.le_mul_of_pos_right (U + k) hf.pos; omega)
  have shift (k d : ℕ) := hf.many (x := x + d) (by omega) (U + k)
  have h0 := at_ 0
  have h1 := at_ 1
  simp only [Nat.add_right_comm x _ (2 * M), Nat.add_right_comm x _ M, shift, hf.many hx] at h0 h1
  push_cast at h0 h1
  linear_combination (U + 1) * h0 - U * h1

/-- **Two periods give their greatest common divisor.** -/
theorem Straight.gcd (hL : Straight f T L) (hM : Straight f T M) : Straight f T (L.gcd M) := by
  set d := L.gcd M with hd
  have posL : (0 : ℤ) < L := by exact_mod_cast hL.pos
  have posM : (0 : ℤ) < M := by exact_mod_cast hM.pos
  obtain ⟨u, v, uv⟩ : ∃ u v : ℕ, u * L = d + v * M := by
    let j : ℤ := |L.gcdA M| + |L.gcdB M|
    have bezout : (d : ℤ) = L * L.gcdA M + M * L.gcdB M := Nat.gcd_eq_gcd_ab L M
    have := neg_abs_le (L.gcdA M)
    have := le_abs_self (L.gcdB M)
    have := abs_nonneg (L.gcdA M)
    have := abs_nonneg (L.gcdB M)
    obtain ⟨u, hu⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ L.gcdA M + M * j by nlinarith)
    obtain ⟨v, hv⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ L * j - L.gcdB M by nlinarith)
    exact ⟨u, v, by zify; rw [← hu, ← hv, bezout]; ring⟩
  -- The two slopes are one: over `L * M` steps both give the same rise.
  have slopes {x : ℕ} (hx : T ≤ x) : M * (f (x + L) - f x) = L * (f (x + M) - f x) := by
    have := (hL.many hx M).symm.trans ((congrArg (fun k => f (x + k)) (mul_comm M L)).trans (hM.many hx L))
    linarith
  have repeatL : Repeats (fun x => f (x + L) - f x) T L := ⟨hL.pos, fun x hx => by
    simpa [Nat.add_assoc, two_mul] using hL.step x hx⟩
  have repeatM : Repeats (fun x => f (x + L) - f x) T M := ⟨hM.pos, fun x hx => by
    refine mul_left_cancel₀ posM.ne' ?_
    have := hM.step x hx
    rw [two_mul, ← Nat.add_assoc] at this
    rw [slopes hx, slopes (hx.trans (Nat.le_add_right ..)), this]⟩
  have slopeL {x : ℕ} (hx : T ≤ x) : f (x + d + L) - f (x + d) = f (x + L) - f x := by
    have := repeatM.many (show T ≤ x + d by omega) v
    rw [Nat.add_assoc x d, ← uv, repeatL.many hx] at this
    exact this.symm
  have slopeM {x : ℕ} (hx : T ≤ x) : f (x + d + M) - f (x + d) = f (x + M) - f x :=
    mul_left_cancel₀ posL.ne' (by rw [← slopes hx, ← slopes (by omega), slopeL hx])
  have rise {x : ℕ} (hx : T ≤ x) : f (x + d) - f x = u * (f (x + L) - f x) - v * (f (x + M) - f x) := by
    have h := hM.many (show T ≤ x + d by omega) v
    rw [Nat.add_assoc x d, ← uv, hL.many hx, slopeM hx] at h
    linarith
  refine ⟨Nat.gcd_pos_of_pos_left _ hL.pos, fun x hx => ?_⟩
  rw [two_mul, ← Nat.add_assoc, rise hx, rise (show T ≤ x + d by omega), slopeL hx, slopeM hx]

/-- The form fixes the shapes its function has. -/
theorem form_shapes : Statement.form_shapes := by
  intro f F hF past period
  refine ⟨fun h => ?_, fun ⟨pos, hT, hL⟩ => hF.straight.wider hT hL pos⟩
  have least := h.past hF.straight
  have hT := hF.past_least _ least
  have both := h.gcd least
  have := hF.period_least _ _ both
  have := Nat.le_of_dvd hF.straight.pos (Nat.gcd_dvd_right period F.period)
  exact ⟨h.pos, hT, by rw [show F.period = period.gcd F.period by omega]; exact Nat.gcd_dvd_left ..⟩

/-- A function has one form at most: both numbers are least. -/
theorem FormOf.unique {F G : Form} (hF : FormOf f F) (hG : FormOf f G) : F = G := by
  obtain ⟨past, period, values⟩ := F
  obtain ⟨past', period', values'⟩ := G
  obtain rfl : period = period' := (hF.period_least _ _ hG.straight).antisymm (hG.period_least _ _ hF.straight)
  obtain rfl : past = past' := (hF.past_least _ hG.straight).antisymm (hG.past_least _ hF.straight)
  exact congrArg _ (hF.values.trans hG.values.symm)

/-- A stored value is the value of the function. -/
theorem FormOf.stored {F : Form} (hF : FormOf f F) {x : ℕ} (hx : x < F.past + 2 * F.period) :
    F.values.getD x 0 = f x := by
  simp [hF.values, List.getD, hx]

theorem form_says : Statement.form_says := by
  intro f F hF x
  have pos := hF.straight.pos
  unfold Form.at_
  split
  · exact hF.stored (by omega)
  · have inside := Nat.mod_lt (x - F.past) pos
    have here := Nat.mod_add_div' (x - F.past) F.period
    simp only [hF.stored (show F.past + (x - F.past) % F.period < _ by omega),
      hF.stored (show F.past + (x - F.past) % F.period + F.period < _ by omega)]
    rw [← hF.straight.many (Nat.le_add_right ..)]
    congr 1
    omega

theorem form_unique : Statement.form_unique := by
  intro a b F G hF hG
  constructor
  · intro h
    rw [show a.eval = b.eval from funext h] at hF
    exact hF.unique hG
  · rintro rfl x
    rw [← form_says _ _ hF, form_says _ _ hG]

theorem form_on_range : Statement.form_on_range := by
  intro a b F G hF hG n
  refine ⟨by simp only [form_says _ _ hF, form_says _ _ hG], fun hn => ?_⟩
  rw [← form_unique a b F G hF hG]
  exact ⟨fun h => agree_everywhere _ _ ⟨F.past, F.period⟩ ⟨G.past, G.period⟩ hF.straight hG.straight
    fun x hx => h x (by omega), fun h x _ => h x⟩

/-! ### The normal form, computed -/

theorem isStraight_iff (e : Formula) (past period : ℕ) : e.isStraight past period ↔ Straight e.eval past period := by
  simp only [Formula.isStraight, decide_eq_true_eq]
  exact ⟨fun h => (formula_straight e).by_values h.1 h.2, fun h => ⟨h.pos, fun x _ => h.step x⟩⟩

/-- Where `n` has `p`, the search finds the least number that does. -/
theorem firstBelow_least {n : ℕ} {p : ℕ → Bool} (h : p n) : p (firstBelow n p) ∧ ∀ m, p m → firstBelow n p ≤ m := by
  unfold firstBelow
  cases found : (List.range n).find? p with
  | none =>
    refine ⟨h, fun m hm => ?_⟩
    by_contra lt
    exact List.find?_eq_none.1 found m (List.mem_range.2 (not_le.1 lt)) hm
  | some k =>
    obtain ⟨hk, -, before⟩ := List.find?_range_eq_some.1 found
    refine ⟨hk, fun m hm => ?_⟩
    by_contra lt
    simpa [hm] using before m (not_le.1 lt)

theorem form_computed : Statement.form_computed := by
  intro e
  have he := formula_straight e
  obtain ⟨h1, least1⟩ := firstBelow_least ((isStraight_iff e e.shape.past _).2 he)
  obtain ⟨h2, least2⟩ := firstBelow_least (p := (e.isStraight · e.form.period)) h1
  exact ⟨(isStraight_iff ..).1 h2, fun _ _ h => least1 _ ((isStraight_iff ..).2 (he.past h)),
    fun _ h => least2 _ ((isStraight_iff ..).2 h), rfl⟩

theorem form_exists : Statement.form_exists := fun e =>
  ⟨e.form, form_computed e, fun _ h => h.unique (form_computed e)⟩

/-! ### Bounds and small forms -/

mutual

theorem period_divides : ∀ e : Formula, e.shape.period ∣ e.divisors
  | .lit _ | .var => dvd_rfl
  | .add a b | .sub a b | .min a b | .max a b =>
    (Nat.lcm_dvd_mul ..).trans (Nat.mul_dvd_mul (period_divides a) (period_divides b))
  | .mul _ a => period_divides a
  | .div a _ | .mod a _ => Nat.mul_dvd_mul_right (period_divides a) _
  | .choose t a b => (Nat.lcm_dvd_mul ..).trans (Nat.mul_dvd_mul (test_period_divides t)
      ((Nat.lcm_dvd_mul ..).trans (Nat.mul_dvd_mul (period_divides a) (period_divides b))))

theorem test_period_divides : ∀ t : Test, t.shape.period ∣ t.divisors
  | .le a b => (Nat.lcm_dvd_mul ..).trans (Nat.mul_dvd_mul (period_divides a) (period_divides b))
  | .not t => test_period_divides t
  | .and t u | .or t u => (Nat.lcm_dvd_mul ..).trans (Nat.mul_dvd_mul (test_period_divides t) (test_period_divides u))

end

theorem past_zero : ∀ e : Formula, e.compares = false → e.shape.past = 0
  | .lit _, _ | .var, _ => rfl
  | .add a b, h | .sub a b, h => by
    simp only [Formula.compares, Bool.or_eq_false_iff] at h
    simp [Formula.shape, Shape.join, past_zero a h.1, past_zero b h.2]
  | .mul _ a, h | .div a _, h | .mod a _, h => past_zero a h

theorem form_bounds : Statement.form_bounds := fun e F hF =>
  have ⟨_, hT, hL⟩ := (form_shapes _ F hF _ _).1 (formula_straight e)
  ⟨hL.trans (period_divides e), hT, fun h => Nat.le_zero.1 (hT.trans (past_zero e h).le)⟩

theorem form_lit : Statement.form_lit := fun c =>
  ⟨formula_straight (.lit c), fun _ _ h => h.pos, fun _ _ => Nat.zero_le _, rfl⟩

theorem form_var : Statement.form_var :=
  ⟨formula_straight .var, fun _ _ h => h.pos, fun _ _ => Nat.zero_le _, rfl⟩

/-- A period `p` below `d` would give a line through the first two values of the class of zero, and it misses `d * p`. -/
theorem form_div : Statement.form_div := by
  intro d
  have h := formula_straight (Formula.var.div d)
  simp only [Formula.shape, one_mul] at h
  refine ⟨h, fun _ p hp => ?_, fun _ _ => Nat.zero_le _, by simp [Formula.eval]⟩
  by_contra lt
  have hp := h.past hp
  have line := hp.many le_rfl d
  have pos := hp.pos
  have small : ((p : ℤ) / (d : ℕ)) = 0 := Int.ediv_eq_zero_of_lt (by omega) (by exact_mod_cast not_le.1 lt)
  simp [Formula.eval, small] at line
  omega

theorem form_mod : Statement.form_mod := by
  intro d
  have h := formula_straight (Formula.var.mod d)
  simp only [Formula.shape, one_mul] at h
  refine ⟨h, fun _ p hp => ?_, fun _ _ => Nat.zero_le _, by simp [Formula.eval]⟩
  by_contra lt
  have hp := h.past hp
  have line := hp.many le_rfl d
  have pos := hp.pos
  have small : ((p : ℤ) % (d : ℕ)) = p := Int.emod_eq_of_lt (by omega) (by exact_mod_cast not_le.1 lt)
  simp [Formula.eval, small] at line
  omega

theorem form_clamp : Statement.form_clamp := by
  intro c
  have eval (x : ℕ) : (((Formula.var.sub (.lit c)).max (.lit 0))).eval x = max ((x : ℤ) - c) 0 := rfl
  refine ⟨⟨one_pos, fun x (hx : c ≤ x) => ?_⟩, fun _ _ h => h.pos, fun T h => show c ≤ T from ?_, ?_⟩
  · simp only [eval]
    push_cast
    omega
  · by_contra lt
    have := h.step (c - 1) (by omega)
    simp only [eval] at this
    omega
  · refine List.ext_getElem (by simp) fun x h1 h2 => ?_
    simp only [List.length_append, List.length_replicate, List.length_singleton] at h1
    simp only [List.getElem_append, List.length_replicate, List.getElem_replicate, List.getElem_singleton,
      List.getElem_map, List.getElem_range, eval]
    split <;> omega

/-! ### An index of one loop -/

/-- An operation on two integers has a value only where both have one. -/
theorem both_some {x y : Option ℤ} {op : ℤ → ℤ → ℤ} (h : (do return op (← x) (← y) : Option ℤ).isSome) :
    x.isSome ∧ y.isSome := by
  cases x <;> cases y <;> simp_all

theorem index_is_formula : Statement.index_is_formula := by
  intro a i h
  induction i with
  | lit n => exact ⟨.lit n, fun _ => rfl⟩
  | axis b =>
    by_cases ne : b = a
    · exact ⟨.var, fun x => by simp [Index.eval, Formula.eval, List.lookup, ne]⟩
    · simp [Index.eval, List.lookup, beq_eq_false_iff_ne.2 ne] at h
  | add i j hi hj =>
    have ⟨si, sj⟩ := both_some h
    have ⟨⟨e, he⟩, ⟨e', he'⟩⟩ := And.intro (hi si) (hj sj)
    exact ⟨.add e e', fun x => by simp [Index.eval, Formula.eval, he, he']⟩
  | sub i j hi hj =>
    have ⟨si, sj⟩ := both_some h
    have ⟨⟨e, he⟩, ⟨e', he'⟩⟩ := And.intro (hi si) (hj sj)
    exact ⟨.sub e e', fun x => by simp [Index.eval, Formula.eval, he, he']⟩
  | min i j hi hj =>
    have ⟨si, sj⟩ := both_some h
    have ⟨⟨e, he⟩, ⟨e', he'⟩⟩ := And.intro (hi si) (hj sj)
    exact ⟨.min e e', fun x => by simp [Index.eval, Formula.eval, he, he']⟩
  | max i j hi hj =>
    have ⟨si, sj⟩ := both_some h
    have ⟨⟨e, he⟩, ⟨e', he'⟩⟩ := And.intro (hi si) (hj sj)
    exact ⟨.max e e', fun x => by simp [Index.eval, Formula.eval, he, he']⟩
  | mul n i hi =>
    obtain ⟨e, he⟩ := hi (both_some (x := some n) (op := (· * ·)) h).2
    exact ⟨.mul n e, fun x => by simp [Index.eval, Formula.eval, he]⟩
  | div i n hi =>
    rcases Nat.eq_zero_or_pos n with rfl | pos
    · simp [Index.eval] at h
    · simp only [Index.eval, pos.ne', ite_false] at h
      have ⟨e, he⟩ := hi (both_some (y := some (n : ℤ)) h).1
      exact ⟨.div e ⟨n, pos⟩, fun x => by simp [Index.eval, Formula.eval, he, pos.ne']⟩
  | mod i n hi =>
    rcases Nat.eq_zero_or_pos n with rfl | pos
    · simp [Index.eval] at h
    · simp only [Index.eval, pos.ne', ite_false] at h
      have ⟨e, he⟩ := hi (both_some (y := some (n : ℤ)) h).1
      exact ⟨.mod e ⟨n, pos⟩, fun x => by simp [Index.eval, Formula.eval, he, pos.ne']⟩

end NormalForm
