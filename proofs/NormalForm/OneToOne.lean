import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.LinearAlgebra.LinearIndependent.Lemmas
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import NormalForm.Statements

/-!
# When two trips pass the same arguments

Work repeats exactly when the map from a trip to its arguments is not one-to-one. Two trips differ in some coordinate, and
putting every other coordinate at 0 keeps that difference. This is why the question splits.
-/

namespace NormalForm

variable {ι κ : Type}

theorem workRepeats_iff {trips : Set (ι → ℕ)} {g : κ → (ι → ℕ) → ℤ} :
    WorkRepeats trips g ↔ ¬ Set.InjOn (fun x k => g k x) trips := by
  simp only [WorkRepeats, Set.InjOn, funext_iff (β := fun _ : κ => ℤ)]
  push Not
  exact ⟨fun ⟨x, hx, y, hy, ne, h⟩ => ⟨x, hx, y, hy, h, ne⟩, fun ⟨x, hx, y, hy, h, ne⟩ => ⟨x, hx, y, hy, ne, h⟩⟩

theorem repeatsBelow_iff {n : ℕ} {f : κ → ℕ → ℤ} :
    RepeatsBelow n f ↔ ¬ Set.InjOn (fun x k => f k x) (Set.Iio n) := by
  simp only [RepeatsBelow, Set.InjOn, funext_iff, Set.mem_Iio]
  push Not
  exact ⟨fun ⟨x, hx, y, hy, ne, h⟩ => ⟨x, hx, y, hy, h, ne⟩, fun ⟨x, hx, y, hy, h, ne⟩ => ⟨x, hx, y, hy, ne, h⟩⟩

/-! ### The split -/

theorem work_by_groups : Statement.work_by_groups := by
  intro ι κ γ _ group of r g reads
  constructor
  · rintro ⟨x, hx, x', hx', ne, same⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.1 ne
    refine ⟨fun j => (hx j).pos, group i, fun j => x j, fun j => hx j, fun j => x' j, fun j => hx' j,
      fun h => hi (congrFun h ⟨i, rfl⟩), fun ⟨k, hk⟩ => ?_⟩
    have at_ (z : ι → ℕ) : inGroup group (group i) (g k) (fun j => z j) = g k z :=
      reads k _ _ fun j hj => dite_eq_left (hj.trans hk)
    exact (at_ x).trans ((same k).trans (at_ x').symm)
  · rintro ⟨pos, c, y, hy, y', hy', ne, same⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.1 ne
    have inside {z : {i // group i = c} → ℕ} (hz : z ∈ tripsOf fun i : {i // group i = c} => r i) :
        (fun i => if h : group i = c then z ⟨i, h⟩ else 0) ∈ tripsOf r := fun j => by
      dsimp only
      split
      exacts [hz _, pos j]
    refine ⟨_, inside hy, _, inside hy', fun h => hi (by simpa [i.2] using congrFun h i.1), fun k => ?_⟩
    by_cases hk : of k = c
    · exact same ⟨k, hk⟩
    · exact reads k _ _ fun j (hj : group j = of k) => by simp [hj, hk]

theorem work_unread : Statement.work_unread := fun _ _ _ _ _ => by simp [WorkRepeats, Set.Nontrivial]

theorem work_no_trip : Statement.work_no_trip := fun _ _ _ _ ⟨i, hi⟩ ⟨_, hx, _⟩ => by simpa [hi] using hx i

theorem reads_one : Statement.reads_one := fun _ i f =>
  ⟨fun h => ⟨fun v => f fun _ => v, fun x => h x (fun _ => x i) fun _ hj => by rw [hj]⟩,
    fun ⟨_, hp⟩ _ _ h => by rw [hp, hp, h i rfl]⟩

theorem work_by_coordinates : Statement.work_by_coordinates := by
  classical
  intro ι κ of r f
  constructor
  · rintro ⟨x, hx, x', hx', ne, same⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.1 ne
    exact ⟨fun j => (hx j).pos, i, x i, hx i, x' i, hx' i, hi, fun ⟨k, hk⟩ => by simpa [hk] using same k⟩
  · rintro ⟨pos, i, v, hv, v', hv', ne, same⟩
    have inside {w : ℕ} (hw : w < r i) : Function.update (0 : ι → ℕ) i w ∈ tripsOf r := fun j => by
      by_cases h : j = i
      · subst h; simpa
      · simpa [h] using pos j
    refine ⟨_, inside hv, _, inside hv', fun h => ne (by simpa using congrFun h i), fun k => ?_⟩
    by_cases hk : of k = i
    · simpa [hk] using same ⟨k, hk⟩
    · simp [hk]

theorem work_free_coordinate : Statement.work_free_coordinate := by
  classical
  intro ι κ r g i pos two reads
  refine ⟨0, pos, Function.update (0 : ι → ℕ) i 1, fun j => ?_, fun h => by simpa using congrFun h i,
    fun k => reads k _ _ fun j hj => by simp [show j ≠ i from hj]⟩
  by_cases h : j = i
  · subst h; simpa
  · simpa [h] using pos j

/-! ### One coordinate -/

theorem coordinate_by_values : Statement.coordinate_by_values := fun _ n _ => by
  rw [repeatsBelow_iff, List.nodup_map_iff_inj_on List.nodup_range]
  simp [Set.InjOn]

theorem coordinate_back : Statement.coordinate_back := fun _ n f => by
  rw [repeatsBelow_iff, not_not]
  exact ⟨fun h => ⟨_, fun x hx => h.leftInvOn_invFunOn hx⟩, fun ⟨_, h⟩ => Set.LeftInvOn.injOn h⟩

theorem coordinate_settled : Statement.coordinate_settled :=
  fun _ _ _ k h ⟨x, hx, x', hx', ne, same⟩ => ne (h x hx x' hx' (same k))

theorem coordinate_line : Statement.coordinate_line := fun κ n f k a b ha h =>
  coordinate_settled κ n f k fun x hx x' hx' e => by
    rw [h x hx, h x' hx'] at e
    exact_mod_cast mul_left_cancel₀ ha (add_right_cancel e)

theorem coordinate_quotient : Statement.coordinate_quotient := by
  rintro κ n f k l d hk hl ⟨x, hx, x', hx', ne, same⟩
  have q := same k
  have m := same l
  rw [hk x hx, hk x' hx'] at q
  rw [hl x hx, hl x' hx'] at m
  exact ne (by exact_mod_cast (Int.mul_ediv_add_emod x d).symm.trans (q ▸ m ▸ Int.mul_ediv_add_emod x' d))

theorem coordinate_digits : Statement.coordinate_digits := by
  rintro κ n f m d digit top ⟨x, hx, x', hx', ne, same⟩
  have left : x / ∏ i ∈ Finset.range m, d i = x' / ∏ i ∈ Finset.range m, d i := by
    obtain short | ⟨k, hk⟩ := top
    · rw [Nat.div_eq_of_lt (hx.trans_le short), Nat.div_eq_of_lt (hx'.trans_le short)]
    · exact_mod_cast (hk x hx).symm.trans ((same k).trans (hk x' hx'))
  have all : ∀ j ≤ m, x / ∏ i ∈ Finset.range j, d i = x' / ∏ i ∈ Finset.range j, d i := fun j hj => by
    induction hj using Nat.decreasingInduction with
    | self => exact left
    | of_succ j hj ih =>
      obtain ⟨k, hk⟩ := digit j hj
      have e : x / (∏ i ∈ Finset.range j, d i) % d j = x' / (∏ i ∈ Finset.range j, d i) % d j := by
        exact_mod_cast (hk x hx).symm.trans ((same k).trans (hk x' hx'))
      rw [Finset.prod_range_succ, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at ih
      rw [← Nat.div_add_mod (x / _) (d j), ih, e, Nat.div_add_mod]
  exact ne (by simpa using all 0 m.zero_le)

/-- One coordinate is decided by its values below `n`. -/
instance RepeatsBelow.decidable [Fintype κ] (n : ℕ) (f : κ → ℕ → ℤ) : Decidable (RepeatsBelow n f) :=
  decidable_of_iff _ (coordinate_by_values κ n f).symm

/-- So a box is decided, where each argument is an expression of one coordinate: one coordinate after another. -/
instance WorkRepeats.decidable [Fintype ι] [DecidableEq ι] [Fintype κ] (r : ι → ℕ) (args : κ → ι × Formula) :
    Decidable (WorkRepeats (tripsOf r) (formulaArguments args)) :=
  decidable_of_iff _ (work_by_coordinates ι κ (fun k => (args k).1) r fun k x => (args k).2.eval x).symm

/-! ### The count, and a part of the trips -/

theorem work_by_count : Statement.work_by_count := by
  classical
  intro ι κ _ r g
  have box : tripsOf r = Fintype.piFinset fun i => Finset.range (r i) := by ext; simp [tripsOf]
  have count : (tripsOf r).ncard = ∏ i, r i := by rw [box, Set.ncard_coe_finset]; simp
  have finite : (tripsOf r).Finite := box ▸ Finset.finite_toSet _
  refine ⟨count, ?_⟩
  rw [workRepeats_iff, ← Set.ncard_image_iff finite, ← count]
  exact (Set.ncard_image_le finite).lt_iff_ne.symm

theorem work_inside : Statement.work_inside :=
  fun _ _ _ _ _ sub no ⟨x, hx, x', hx', h⟩ => no ⟨x, sub hx, x', sub hx', h⟩

/-! ### Whole-number sums -/

theorem work_of_sums : Statement.work_of_sums := by
  intro ι κ _ r b A
  have step (x x' : ι → ℕ) (k : κ) : b k + ∑ i, A k i * x i = b k + ∑ i, A k i * x' i ↔
      ∑ i, A k i * ((x i : ℤ) - x' i) = 0 := by simp [mul_sub, sub_eq_zero]
  constructor
  · rintro ⟨x, hx, x', hx', ne, same⟩
    refine ⟨fun i => x i - x' i, fun h => ne (funext fun i => ?_), fun i => ?_, fun k => (step x x' k).1 (same k)⟩
    · have := congrFun h i
      simp only [Pi.zero_apply] at this
      omega
    · have := hx i
      have := hx' i
      rw [abs_lt]
      dsimp only
      omega
  · rintro ⟨d, ne, short, same⟩
    have part (i) : ((d i).toNat : ℤ) - (-d i).toNat = d i := by omega
    refine ⟨fun i => (d i).toNat, fun i => ?_, fun i => (-d i).toNat, fun i => ?_, fun h => ne (funext fun i => ?_),
      fun k => (step _ _ k).2 (by simpa only [part] using same k)⟩
    · have := abs_lt.1 (short i)
      dsimp only
      omega
    · have := abs_lt.1 (short i)
      dsimp only
      omega
    · have := congrFun h i
      dsimp only [Pi.zero_apply] at this ⊢
      omega

/-- The last coordinates of a flat index stay below what one step of the first adds. So no step changes nothing. -/
theorem flat_step : ∀ {n : ℕ} (r : Fin n → ℕ) (d : Fin n → ℤ), (∀ i, |d i| < r i) →
    |∑ i, (flatWeight r i : ℤ) * d i| < ∏ i, (r i : ℤ) ∧ (∑ i, (flatWeight r i : ℤ) * d i = 0 → d = 0)
  | 0, _, _, _ => ⟨by simp, fun _ => Subsingleton.elim _ _⟩
  | n + 1, r, d, short => by
    obtain ⟨small, zero⟩ := flat_step (fun i => r i.succ) (fun i => d i.succ) fun i => short i.succ
    have weight (i : Fin n) : flatWeight r i.succ = flatWeight (fun i => r i.succ) i := Fin.prod_Ioi_succ r i
    have first : (flatWeight r 0 : ℤ) = ∏ i : Fin n, (r i.succ : ℤ) := by simp [flatWeight]
    rw [Fin.sum_univ_succ, Fin.prod_univ_succ, first]
    simp only [weight]
    generalize ∑ i, (flatWeight (fun i => r i.succ) i : ℤ) * d i.succ = s at *
    generalize ∏ i : Fin n, (r i.succ : ℤ) = p at *
    have h := short 0
    rw [abs_lt] at small h ⊢
    have key : p * d 0 + s = 0 → d 0 = 0 := fun e => by
      by_contra ne
      obtain lt | gt := lt_or_gt_of_ne ne <;> nlinarith
    refine ⟨by constructor <;> nlinarith, fun e => ?_⟩
    have d0 := key e
    have rest := zero (by simpa [d0] using e)
    funext i
    refine Fin.cases d0 (fun j => congrFun rest j) i

theorem work_flat_index : Statement.work_flat_index := by
  rintro κ n r g k b hk ⟨x, hx, x', hx', ne, same⟩
  obtain ⟨d, nz, short, zero⟩ := (work_of_sums (Fin n) Unit r (fun _ => b) fun _ i => flatWeight r i).1
    ⟨x, hx, x', hx', ne, fun _ => (hk x hx).symm.trans ((same k).trans (hk x' hx'))⟩
  exact nz ((flat_step r d short).2 (zero ()))

theorem work_two_weights : Statement.work_two_weights := by
  intro r a b nz
  have sums := work_of_sums (Fin 2) Unit r (fun _ => 0) fun _ => ![a, b]
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, zero_add, Fin.forall_fin_two] at sums
  rw [sums]
  have pos : 0 < a.gcd b := Nat.pos_of_ne_zero fun h => by rw [Int.gcd_eq_zero_iff] at h; tauto
  have one := Int.gcd_ediv_gcd_ediv_gcd pos
  have part {c : ℤ} (h : (a.gcd b : ℤ) ∣ c) : c.natAbs / a.gcd b = (c / a.gcd b).natAbs := by
    rw [Int.natAbs_ediv_of_dvd h, Int.natAbs_natCast]
  rw [part (Int.gcd_dvd_left ..), part (Int.gcd_dvd_right ..)]
  have ha := Int.mul_ediv_cancel' (Int.gcd_dvd_left a b)
  have hb := Int.mul_ediv_cancel' (Int.gcd_dvd_right a b)
  have g0 : (a.gcd b : ℤ) ≠ 0 := by exact_mod_cast pos.ne'
  generalize a / a.gcd b = a' at *
  generalize b / a.gcd b = b' at *
  have shorter {p q : ℤ} {n : ℕ} (dvd : p ∣ q) (zero : q = 0 → p = 0) (h : |q| < n) : p.natAbs < n := by
    by_cases q0 : q = 0
    · simpa [zero q0, q0] using h
    · have := Int.natAbs_le_of_dvd_ne_zero dvd q0
      rw [Int.abs_eq_natAbs] at h
      omega
  constructor
  · rintro ⟨d, ne, ⟨short0, short1⟩, zero⟩
    have e : a' * d 0 + b' * d 1 = 0 := mul_left_cancel₀ g0 (by linear_combination zero () + d 0 * ha + d 1 * hb)
    have some : ¬ (d 0 = 0 ∧ d 1 = 0) := fun h => ne (funext (Fin.forall_fin_two.2 h))
    constructor
    · refine shorter (Int.dvd_of_dvd_mul_right_of_gcd_one (b := a') ⟨-d 1, by linear_combination e⟩
        (by rwa [Int.gcd_comm])) (fun h => ?_) short0
      simpa [h, show d 1 ≠ 0 from fun h1 => some ⟨h, h1⟩] using e
    · refine shorter (Int.dvd_of_dvd_mul_right_of_gcd_one (b := b') ⟨-d 0, by linear_combination e⟩ one)
        (fun h => ?_) short1
      simpa [h, show d 0 ≠ 0 from fun h0 => some ⟨h0, h⟩] using e
  · rintro ⟨short0, short1⟩
    refine ⟨![b', -a'], fun h => ?_, ⟨?_, ?_⟩, fun _ => ?_⟩
    · have h0 : b' = 0 := congrFun h 0
      have h1 : -a' = 0 := congrFun h 1
      simp [h0, neg_eq_zero.1 h1] at one
    · exact (Int.abs_eq_natAbs b').trans_lt (Int.ofNat_lt.2 short0)
    · exact ((abs_neg a').trans (Int.abs_eq_natAbs a')).trans_lt (Int.ofNat_lt.2 short1)
    · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      linear_combination -b' * ha + a' * hb

theorem work_independent : Statement.work_independent := by
  intro ι κ _ b A
  rw [Fintype.linearIndependent_iff]
  simp only [work_of_sums ι κ _ b A, funext_iff, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
  constructor
  · intro no d zero
    by_contra ne
    exact no (fun i => (d i).natAbs + 1) ⟨d, fun h => ne fun i => congrFun h i, fun i => by simp,
      fun k => by simpa [mul_comm] using zero k⟩
  · rintro all r ⟨d, ne, -, zero⟩
    exact ne (funext (all d fun k => by simpa [mul_comm] using zero k))

end NormalForm
