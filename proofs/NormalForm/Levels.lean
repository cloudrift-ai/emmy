import NormalForm.Deeper
import NormalForm.Rows

/-!
# Guards, and ranges that read several loops

The ends of a nest come from one step (`far_most`): a whole-number sum is greatest at an end of the innermost range, that
end is a whole-number sum of the outer coordinates, and so the question is one of the outer loops alone. The count comes
from another (`low_up`): summing a polynomial over a range whose ends are such sums gives a polynomial of one degree more,
and a polynomial is summed from its differences at a few trips.
-/

namespace NormalForm

open Finset fwdDiff

variable {n : ℕ}

/-! ### Guards -/

namespace Stairs

theorem cut_has {S : Stairs} {e start stop : Line} {x : Fin 2 → ℤ} : (S.cut e start stop).Has x ↔
    ((S.first ≤ x 0 ∧ x 0 < S.past) ∧ 1 ≤ e.at (x 0)) ∧ start.at (x 0) ≤ x 1 ∧ x 1 < stop.at (x 0) := by
  rw [Has, cut, mem_rows]

theorem under_parts (S : Stairs) {g : Guard} (unit : g.j = 0 ∨ g.j = 1 ∨ g.j = -1) :
    ((S.under g).map trips).Pairwise Disjoint ∧ ∀ x, x ∈ together ((S.under g).map trips) ↔ S.Has x ∧ g.Holds x := by
  have two {S T : Stairs} (h : ∀ x, S.Has x → ¬ T.Has x) : ([S, T].map trips).Pairwise Disjoint :=
    List.pairwise_pair.2 (disjoint_left.2 fun x hx hy => h x (mem_trips.1 hx) (mem_trips.1 hy))
  simp only [mem_all]
  obtain ⟨i, j, most⟩ := g
  obtain rfl | rfl | rfl := unit
  · refine ⟨List.pairwise_singleton _ _, fun x => ?_⟩
    simp only [under, ite_true, List.mem_singleton, exists_eq_left, cut_has]
    simp only [Guard.Holds, Has, Line.at, neg_mul]
    omega
  · simp only [under, one_ne_zero, ite_false, ite_true, List.mem_cons, List.not_mem_nil, or_false, exists_eq_or_imp,
      exists_eq_left]
    constructor
    · refine two fun x => ?_
      simp only [cut_has, less_at]
      simp only [Line.at, Line.less, sub_mul, neg_mul]
      omega
    · intro x
      simp only [cut_has, less_at]
      simp only [Line.at, Line.less, Guard.Holds, Has, sub_mul, neg_mul]
      omega
  · simp only [under, show (-1 : ℤ) ≠ 0 by decide, show (-1 : ℤ) ≠ 1 by decide, ite_false, List.mem_cons,
      List.not_mem_nil, or_false, exists_eq_or_imp, exists_eq_left]
    constructor
    · refine two fun x => ?_
      simp only [cut_has, less_at]
      simp only [Line.at, Line.less, sub_mul]
      omega
    · intro x
      simp only [cut_has, less_at]
      simp only [Line.at, Line.less, Guard.Holds, Has, sub_mul]
      omega

theorem underAll_parts (S : Stairs) (guards : List Guard) (unit : ∀ g ∈ guards, g.j = 0 ∨ g.j = 1 ∨ g.j = -1) :
    ((S.underAll guards).map trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((S.underAll guards).map trips) ↔ S.Has x ∧ ∀ g ∈ guards, g.Holds x := by
  suffices ∀ parts : List Stairs, (parts.map trips).Pairwise Disjoint →
      ((guards.foldl (fun parts g => parts.flatMap (·.under g)) parts).map trips).Pairwise Disjoint ∧
        ∀ x, x ∈ together ((guards.foldl (fun parts g => parts.flatMap (·.under g)) parts).map trips) ↔
          x ∈ together (parts.map trips) ∧ ∀ g ∈ guards, g.Holds x by
    obtain ⟨h, h'⟩ := this [S] (List.pairwise_singleton _ _)
    exact ⟨h, fun x => (h' x).trans (by rw [mem_all]; simp)⟩
  induction guards with
  | nil => exact fun parts h => ⟨h, by simp⟩
  | cons g guards ih =>
    intro parts apart
    have one (S : Stairs) := under_parts S (unit g List.mem_cons_self)
    have inside (S : Stairs) (A) (hA : A ∈ (S.under g).map trips) : A ⊆ S.trips := fun x hx =>
      mem_trips.2 (((one S).2 x).1 (mem_together.2 ⟨A, hA, hx⟩)).1
    obtain ⟨h, h'⟩ := ih (fun g hg => unit g (List.mem_cons_of_mem _ hg)) (parts.flatMap (·.under g)) (by
      rw [List.map_flatMap]
      exact List.pairwise_flatMap.2 ⟨fun S _ => (one S).1, (List.pairwise_map.1 apart).imp fun h A hA B hB =>
        h.mono (inside _ A hA) (inside _ B hB)⟩)
    refine ⟨h, fun x => (h' x).trans ?_⟩
    have : x ∈ together ((parts.flatMap (·.under g)).map trips) ↔ x ∈ together (parts.map trips) ∧ g.Holds x := by
      simp only [mem_all, List.mem_flatMap]
      constructor
      · rintro ⟨T, ⟨S, hS, hT⟩, hx⟩
        have := ((one S).2 x).1 (mem_all.2 ⟨T, hT, hx⟩)
        exact ⟨⟨S, hS, this.1⟩, this.2⟩
      · rintro ⟨⟨S, hS, hx⟩, hg⟩
        obtain ⟨T, hT, hx⟩ := mem_all.1 (((one S).2 x).2 ⟨hx, hg⟩)
        exact ⟨T, ⟨S, hS, hT⟩, hx⟩
    rw [this, List.forall_mem_cons, and_assoc]

end Stairs

/-! ### Whole-number sums -/

namespace WholeSum

theorem less_at (e f : WholeSum n) (x : Fin n → ℤ) : (e.less f).at x = e.at x - f.at x := by
  simp only [WholeSum.at, less, sub_mul, sum_sub_distrib]; ring

theorem at_split (e : WholeSum (n + 1)) (x : Fin (n + 1) → ℤ) :
    e.at x = e.outer.at (Fin.init x) + e.last * x (Fin.last n) := by
  simp only [WholeSum.at, Fin.sum_univ_castSucc, outer, last, Fin.init]; ring

theorem at_snoc (e : WholeSum (n + 1)) (x : Fin n → ℤ) (j : ℤ) : e.at (Fin.snoc x j) = e.outer.at x + e.last * j := by
  rw [at_split, Fin.init_snoc, Fin.snoc_last]

theorem put_at (e : WholeSum (n + 1)) (f : WholeSum n) (x : Fin n → ℤ) : (e.put f).at x = e.at (Fin.snoc x (f.at x)) := by
  rw [at_snoc]
  simp only [WholeSum.at, put, add_mul, sum_add_distrib, mul_add, mul_sum, mul_assoc, outer]
  ring

theorem coordinate_at (i : Fin n) (x : Fin n → ℤ) : (coordinate i).at x = x i := by
  simp [WholeSum.at, coordinate, Pi.single_apply]

theorem at_add (e : WholeSum n) (x h : Fin n → ℤ) : e.at (x + h) = e.at x + ∑ i, e.times i * h i := by
  simp only [WholeSum.at, Pi.add_apply, mul_add, sum_add_distrib]; ring

end WholeSum

namespace Loops

theorem has_iff : ∀ {n : ℕ} {L : Loops n} {x : Fin n → ℤ}, x ∈ L.trips ↔ L.Has x
  | _, none, x => by simp [trips, Has, eq_iff_true_of_subsingleton]
  | _, inside L s t, x => by rw [trips, mem_withInner, Has, has_iff]

theorem snoc_mem {L : Loops n} {s t : WholeSum n} {x : Fin n → ℤ} {j : ℤ} :
    Fin.snoc x j ∈ (inside L s t).trips ↔ x ∈ L.trips ∧ s.at x ≤ j ∧ j < t.at x := by
  rw [trips, mem_withInner, Fin.init_snoc, Fin.snoc_last]

theorem Full.long {L : Loops n} {s t : WholeSum n} (h : (inside L s t).Full) {x : Fin n → ℤ} (hx : x ∈ L.trips) :
    s.at x < t.at x := h.2 x hx

/-- **A whole-number sum is greatest at `far`.** -/
theorem far_most : ∀ {n : ℕ} {L : Loops n}, L.Full → ∀ g : WholeSum n,
    L.far g ∈ L.trips ∧ ∀ x ∈ L.trips, g.at x ≤ g.at (L.far g)
  | _, none, _, g => ⟨by simp [trips, far], fun x _ => le_of_eq (congrArg _ (Subsingleton.elim _ _))⟩
  | _, inside L s t, full, g => by
    rw [far]
    split_ifs with up
    all_goals
      obtain ⟨mem, most⟩ := far_most full.1 (g.put _)
      have := full.long mem
      refine ⟨snoc_mem.2 ⟨mem, ?_⟩, fun x hx => ?_⟩
    · simp only [WholeSum.at] at *; omega
    · obtain ⟨hx, lo, hi⟩ := mem_withInner.1 hx
      have most := most _ hx
      rw [WholeSum.put_at, WholeSum.put_at] at most
      refine le_trans ?_ most
      rw [WholeSum.at_split, WholeSum.at_snoc]
      exact add_le_add_right (mul_le_mul_of_nonneg_left (by simp only [WholeSum.at] at *; omega) up) _
    · omega
    · obtain ⟨hx, lo, hi⟩ := mem_withInner.1 hx
      have most := most _ hx
      rw [WholeSum.put_at, WholeSum.put_at] at most
      refine le_trans ?_ most
      rw [WholeSum.at_split, WholeSum.at_snoc]
      exact add_le_add_right (mul_le_mul_of_nonpos_left lo (by omega)) _

theorem long_iff {L : Loops n} (full : L.Full) (s t : WholeSum n) (least : ℤ) :
    (∀ x ∈ L.trips, s.at x + least ≤ t.at x) ↔ s.at (L.far (s.less t)) + least ≤ t.at (L.far (s.less t)) := by
  obtain ⟨mem, most⟩ := far_most full (s.less t)
  refine ⟨fun h => h _ mem, fun h x hx => ?_⟩
  have := most x hx
  rw [WholeSum.less_at, WholeSum.less_at] at this
  omega

theorem inside_full {L : Loops n} {s t : WholeSum n} :
    (inside L s t).Full ↔ L.Full ∧ s.at (L.far (s.less t)) < t.at (L.far (s.less t)) :=
  and_congr_right fun full => long_iff full s t 1

instance decidableFull : {n : ℕ} → (L : Loops n) → Decidable L.Full
  | _, none => isTrue trivial
  | _, inside L _ _ => haveI := decidableFull L; decidable_of_iff _ inside_full.symm

theorem Full.never {L : Loops n} (h : L.Full) : L.NeverCross := by
  induction L with
  | none => trivial
  | inside L s t ih => exact ⟨ih h.1, fun x hx => by have := h.2 x hx; omega⟩

theorem ends {L : Loops n} (full : L.Full) (i : Fin n) :
    first L.trips i = L.far ⟨fun j => -(WholeSum.coordinate i).times j, 0⟩ i ∧
      past L.trips i = L.far (WholeSum.coordinate i) i + 1 := by
  constructor
  · obtain ⟨mem, most⟩ := far_most full ⟨fun j => -(WholeSum.coordinate i).times j, 0⟩
    refine Stairs.first_is ⟨_, mem, rfl⟩ fun x hx => ?_
    have neg (y : Fin n → ℤ) : (WholeSum.mk (fun j => -(WholeSum.coordinate i).times j) 0).at y = -y i := by
      rw [← WholeSum.coordinate_at i y]; simp [WholeSum.at, WholeSum.coordinate]
    have := most x hx
    rw [neg, neg] at this
    omega
  · obtain ⟨mem, most⟩ := far_most full (WholeSum.coordinate i)
    refine Stairs.past_is ⟨_, mem, rfl⟩ fun x hx => ?_
    have := most x hx
    rw [WholeSum.coordinate_at, WholeSum.coordinate_at] at this
    omega

/-! ### Outer loops that are a box -/

theorem box_trips : ∀ {n : ℕ} (lo hi : Fin n → ℤ), (box lo hi).trips = tripBox lo hi
  | 0, _, _ => by ext x; simp [box, trips, mem_tripBox, eq_iff_true_of_subsingleton]
  | n + 1, lo, hi => by
    ext x
    rw [box, trips, mem_withInner, box_trips, mem_tripBox, mem_tripBox, Fin.forall_fin_succ']
    simp [WholeSum.at, Fin.init]

theorem box_full : ∀ {n : ℕ} {lo hi : Fin n → ℤ}, (∀ i, lo i < hi i) → (box lo hi).Full
  | 0, _, _, _ => trivial
  | _ + 1, lo, hi, h => ⟨box_full fun i => h i.castSucc, fun x _ => by simpa [WholeSum.at] using Int.add_one_le_iff.2 (h (Fin.last _))⟩

theorem box_far : ∀ {n : ℕ} (lo hi : Fin n → ℤ) (g : WholeSum n) (i : Fin n),
    (box lo hi).far g i = if 0 ≤ g.times i then hi i - 1 else lo i
  | n + 1, lo, hi, g, i => by
    rw [box, far]
    refine Fin.lastCases ?_ (fun i => ?_) i
    · rw [Fin.snoc_last, WholeSum.last]
      split_ifs <;> simp [WholeSum.at]
    · rw [Fin.snoc_castSucc, box_far]
      have : (g.put (if 0 ≤ g.last then ⟨0, hi (Fin.last n) - 1⟩ else ⟨0, lo (Fin.last n)⟩)).times i =
          g.times i.castSucc := by
        split_ifs <;> simp [WholeSum.put, WholeSum.outer, Fin.init]
      simp only at this ⊢
      rw [this]
      rfl

/-- The sum of a whole-number sum over a box. -/
theorem box_sum (lo hi : Fin n → ℤ) (le : ∀ i, lo i ≤ hi i) (e : WholeSum n) : ∑ x ∈ tripBox lo hi, e.at x =
    e.plus * ∏ i, (hi i - lo i) +
      ∑ i, e.times i * ((lo i + hi i - 1) * (hi i - lo i) / 2) * ∏ j ∈ univ.erase i, (hi j - lo j) := by
  have card : ((tripBox lo hi).card : ℤ) = ∏ i, (hi i - lo i) := by
    rw [trip_box_count, Nat.cast_prod]
    exact prod_congr rfl fun i _ => Int.toNat_of_nonneg (sub_nonneg.2 (le i))
  have one (i : Fin n) : ∑ x ∈ tripBox lo hi, x i =
      ((lo i + hi i - 1) * (hi i - lo i) / 2) * ∏ j ∈ univ.erase i, (hi j - lo j) := by
    have line : ∑ v ∈ Ico (lo i) (hi i), v = (lo i + hi i - 1) * (hi i - lo i) / 2 := by
      obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.2 (le i))
      have := Stairs.sum_line ⟨1, 0⟩ (lo i) k
      rw [← show hi i = lo i + k by omega] at this
      simpa [Line.at] using this
    have := prod_univ_sum (fun i => Ico (lo i) (hi i)) fun j v => if j = i then v else 1
    rw [← mul_prod_erase univ _ (mem_univ i)] at this
    simp only [ite_true] at this
    rw [line, prod_congr rfl fun j hj => (by
      simp only [ite_eq_right (ne_of_mem_erase hj), sum_const, Int.card_Ico, nsmul_eq_mul, mul_one]
      exact Int.toNat_of_nonneg (sub_nonneg.2 (le j)) : _ = hi j - lo j)] at this
    rw [this, tripBox]
    exact sum_congr rfl fun x _ => by simp
  simp only [WholeSum.at, sum_add_distrib, sum_const, nsmul_eq_mul, card]
  rw [sum_comm, add_comm, mul_comm]
  simp only [← mul_sum, one, mul_assoc]

theorem box_inner_count {lo hi : Fin n → ℤ} (le : ∀ i, lo i ≤ hi i) {s t : WholeSum n}
    (h : ∀ x ∈ tripBox lo hi, s.at x ≤ t.at x) : ((withInner (tripBox lo hi) s.at t.at).card : ℤ) =
      (t.less s).plus * ∏ i, (hi i - lo i) + ∑ i, (t.less s).times i *
        ((lo i + hi i - 1) * (hi i - lo i) / 2) * ∏ j ∈ univ.erase i, (hi j - lo j) := by
  rw [(inner_count _ _ _ _).2 h, ← box_sum lo hi le]
  exact sum_congr rfl fun x _ => (WholeSum.less_at ..).symm

end Loops

/-! ### Polynomials by their differences

`Low m f` says that `f` is a polynomial of degree below `m`: a step in any direction changes it by one of degree below
`m - 1`. -/

section Low

variable {M N : Type} [AddCommGroup M] [AddCommGroup N]

def Low : ℕ → (M → ℤ) → Prop
  | 0, f => ∀ x, f x = 0
  | m + 1, f => ∀ h, Low m fun x => f (x + h) - f x

theorem Low.zero : ∀ m, Low m fun _ : M => 0
  | 0 => fun _ => rfl
  | m + 1 => fun _ => by simpa using Low.zero m

theorem Low.add : ∀ {m : ℕ} {f g : M → ℤ}, Low m f → Low m g → Low m fun x => f x + g x
  | 0, f, g, hf, hg => fun x => by change f x + g x = 0; rw [hf, hg, add_zero]
  | _ + 1, f, g, hf, hg => fun h => by simpa only [add_sub_add_comm] using (hf h).add (hg h)

theorem Low.neg : ∀ {m : ℕ} {f : M → ℤ}, Low m f → Low m fun x => -f x
  | 0, f, hf => fun x => by change -f x = 0; rw [hf, neg_zero]
  | _ + 1, f, hf => fun h => by simpa only [neg_sub, neg_sub_neg] using (hf h).neg

theorem Low.sub {m : ℕ} {f g : M → ℤ} (hf : Low m f) (hg : Low m g) : Low m fun x => f x - g x := by
  simpa only [sub_eq_add_neg] using hf.add hg.neg

theorem Low.succ : ∀ {m : ℕ} {f : M → ℤ}, Low m f → Low (m + 1) f
  | 0, f, hf => fun h x => by change f (x + h) - f x = 0; rw [hf, hf, sub_zero]
  | _ + 1, _, hf => fun h => (hf h).succ

/-- A map that takes a step to a step keeps the degree. -/
theorem Low.comp {a : N → M} (step : ∀ h, ∃ k, ∀ x, a (x + h) = a x + k) : ∀ {m : ℕ} {f : M → ℤ}, Low m f →
    Low m fun x => f (a x)
  | 0, _, hf => fun x => hf _
  | _ + 1, f, hf => fun h => by
    obtain ⟨k, hk⟩ := step h
    simpa only [hk] using (hf k).comp step

/-- The sum of `f` from nought up to `z`, and for a `z` below nought the opposite of the sum from there. -/
def up (f : ℤ → ℤ) (z : ℤ) : ℤ := ∑ i ∈ Ico 0 z, f i - ∑ i ∈ Ico z 0, f i

theorem up_succ (f : ℤ → ℤ) (z : ℤ) : up f (z + 1) = up f z + f z := by
  rcases le_or_gt 0 z with h | h
  · have : Ico 0 (z + 1) = insert z (Ico 0 z) := by ext i; simp only [mem_insert, mem_Ico]; omega
    rw [up, up, this, sum_insert (by simp), Ico_eq_empty_of_le h, Ico_eq_empty_of_le (show 0 ≤ z + 1 by omega)]
    ring
  · have : Ico z 0 = insert z (Ico (z + 1) 0) := by ext i; simp only [mem_insert, mem_Ico]; omega
    rw [up, up, this, sum_insert (by simp), Ico_eq_empty_of_le h.le, Ico_eq_empty_of_le (show z + 1 ≤ 0 by omega)]
    ring

theorem up_sub (f g : ℤ → ℤ) (z : ℤ) : up (fun i => f i - g i) z = up f z - up g z := by
  simp only [up, sum_sub_distrib]; ring

theorem sum_up (f : ℤ → ℤ) (a : ℤ) (k : ℕ) : ∑ i ∈ range k, f (a + i) = up f (a + k) - up f a := by
  induction k with
  | zero => simp
  | succ k ih => rw [sum_range_succ, ih, Nat.cast_succ, ← add_assoc, up_succ]; ring

theorem snoc_step (s : WholeSum n) (c : ℤ) (h : Fin n → ℤ) : ∃ k : Fin (n + 1) → ℤ, ∀ x : Fin n → ℤ,
    (Fin.snoc (x + h) (s.at (x + h) + c) : Fin (n + 1) → ℤ) = Fin.snoc x (s.at x + c) + k := by
  refine ⟨Fin.snoc h (∑ i, s.times i * h i), fun x => funext (Fin.lastCases ?_ fun i => ?_)⟩
  · simp only [Fin.snoc_last, Pi.add_apply, WholeSum.at_add]; ring
  · simp only [Fin.snoc_castSucc, Pi.add_apply]

/-- **Summed up to a whole-number sum, a polynomial is one of a degree more.** -/
theorem low_up (s : WholeSum n) : ∀ {m : ℕ} {f : (Fin (n + 1) → ℤ) → ℤ}, Low m f →
    Low (m + 1) fun x => up (fun j => f (Fin.snoc x j)) (s.at x)
  | 0, _, hf => fun h x => by simp [up, hf _]
  | m + 1, f, hf => fun h => by
    -- a fixed number of terms more
    have more (g : (Fin (n + 1) → ℤ) → ℤ) (hg : Low (m + 1) g) (c : ℤ) : Low (m + 1) fun x =>
        up (fun j => g (Fin.snoc x j)) (s.at x + c) - up (fun j => g (Fin.snoc x j)) (s.at x) := by
      induction c with
      | zero => simpa using Low.zero (m + 1)
      | succ c ih =>
        refine Eq.mp (congrArg _ (funext fun x => ?_)) (ih.add (hg.comp (a := fun x => (Fin.snoc x (s.at x + c) : Fin (n + 1) → ℤ)) (snoc_step s c)))
        rw [← add_assoc, up_succ]; ring
      | pred c ih =>
        refine Eq.mp (congrArg _ (funext fun x => ?_)) (ih.sub
          (hg.comp (a := fun x => (Fin.snoc x (s.at x + (-c - 1)) : Fin (n + 1) → ℤ)) (snoc_step s (-c - 1))))
        rw [show s.at x + -(c : ℤ) = s.at x + (-c - 1) + 1 by ring, up_succ]; ring
    -- and the change of the terms that both have
    have shift (x : Fin n → ℤ) (j : ℤ) : (Fin.snoc (x + h) j : Fin (n + 1) → ℤ) = Fin.snoc x j + Fin.snoc h 0 :=
      funext (Fin.lastCases (by simp) fun i => by simp)
    have moved : Low (m + 1) fun y => f (y + Fin.snoc h 0) :=
      hf.comp fun k => ⟨k, fun x => add_right_comm x k _⟩
    refine Eq.mp (congrArg _ (funext fun x => ?_)) ((more _ moved (∑ i, s.times i * h i)).add (low_up s (hf (Fin.snoc h 0))))
    simp only [up_sub, shift, WholeSum.at_add]
    ring

theorem Low.differences {m : ℕ} {f : ℤ → ℤ} (h : Low m f) : ∀ k, m ≤ k → ∀ a, Δ_[1]^[k] f a = 0 := by
  induction m generalizing f with
  | zero =>
    intro k _ a
    rw [show f = fun _ => 0 from funext h, fwdDiff_iter_eq_sum_shift]
    simp
  | succ m ih =>
    intro k hk a
    obtain ⟨k, rfl⟩ : ∃ l, k = l + 1 := ⟨k - 1, by omega⟩
    rw [Function.iterate_succ_apply]
    exact ih (h 1) k (by omega) a

/-- The sum over a range, from the differences at its first few numbers. The polynomial is asked for on the range
alone. -/
theorem sum_differences {m : ℕ} {f g : ℤ → ℤ} (hg : Low m g) (a : ℤ) (k : ℕ) (same : ∀ i < k, f (a + i) = g (a + i)) :
    ∑ i ∈ range m, (k.descFactorial (i + 1) / (i + 1).factorial : ℕ) * Δ_[1]^[i] f a = up g (a + k) - up g a := by
  have differ (i : ℕ) (hi : i < k) : Δ_[1]^[i] f a = Δ_[1]^[i] g a := by
    rw [fwdDiff_iter_eq_sum_shift, fwdDiff_iter_eq_sum_shift]
    refine sum_congr rfl fun j hj => ?_
    rw [nsmul_one, same j (by have := mem_range.1 hj; omega)]
  have whole := sum_range_shift_eq_sum_fwdDiff_iter 1 g a k
  simp only [nsmul_eq_mul, mul_one] at whole
  rw [← sum_up, whole]
  simp only [← Nat.choose_eq_descFactorial_div_factorial]
  have left : ∑ i ∈ range m, (k.choose (i + 1) : ℤ) * Δ_[1]^[i] f a =
      ∑ i ∈ range (max m k), (k.choose (i + 1) : ℤ) * Δ_[1]^[i] g a := by
    refine .trans (sum_congr rfl fun i _ => ?_) (sum_subset (range_subset_range.2 (le_max_left m k)) fun i _ hi => ?_)
    · rcases lt_or_ge i k with hi | hi
      · rw [differ i hi]
      · rw [Nat.choose_eq_zero_of_lt (by omega)]; simp
    · rw [hg.differences i (by simpa using hi), mul_zero]
  rw [left]
  refine (sum_subset (range_subset_range.2 (le_max_right m k)) fun i _ hi => ?_).symm
  rw [Nat.choose_eq_zero_of_lt (by simp at hi; omega)]; simp

end Low

namespace Loops

theorem sum_inside {L : Loops n} {s t : WholeSum n} (f : (Fin (n + 1) → ℤ) → ℤ) :
    ∑ y ∈ (inside L s t).trips, f y = ∑ x ∈ L.trips, ∑ j ∈ Ico (s.at x) (t.at x), f (Fin.snoc x j) := by
  rw [trips, withInner, sum_biUnion]
  · exact sum_congr rfl fun x _ => sum_image fun j _ j' _ h => (Fin.snoc_inj.1 h).2
  · intro x _ y _ ne
    simp only [Function.onFun, disjoint_left, mem_image, not_exists, not_and]
    rintro _ ⟨j, _, rfl⟩ j' _ h
    exact ne (Fin.snoc_inj.1 h).1.symm

theorem sum_over : ∀ {n : ℕ} {L : Loops n}, L.NeverCross → ∀ {m : ℕ} {f g : (Fin n → ℤ) → ℤ}, Low m g →
    (∀ x ∈ L.trips, f x = g x) → ∑ x ∈ L.trips, f x = L.sumOver m f
  | _, none, _, _, f, _, _, _ => by simp [trips, sumOver]
  | n + 1, inside L s t, never, m, f, g, hg, same => by
    have inner (x : Fin n → ℤ) (hx : x ∈ L.trips) : t.at x = s.at x + (t.at x - s.at x).toNat := by
      have := never.2 x hx; omega
    have one (x : Fin n → ℤ) : Low m fun j => g (Fin.snoc x j) := hg.comp (a := fun j => (Fin.snoc x j : Fin (n + 1) → ℤ))
      fun h => ⟨Fin.snoc 0 h, fun j => funext (Fin.lastCases (by simp) fun i => by simp)⟩
    have row (x : Fin n → ℤ) (hx : x ∈ L.trips) := sum_differences (f := fun j => f (Fin.snoc x j)) (one x) (s.at x)
      (t.at x - s.at x).toNat fun i hi => same _ (snoc_mem.2 ⟨hx, by omega, by omega⟩)
    rw [sumOver, ← sum_over never.1 ((low_up t hg).sub (low_up s hg)) fun x hx => by rw [row x hx, ← inner x hx],
      sum_inside]
    refine sum_congr rfl fun x hx => ?_
    rw [row x hx, ← sum_up]
    rw [sum_congr rfl fun j hj => same _ (snoc_mem.2 ⟨hx, mem_Ico.1 hj⟩)]
    refine (sum_nbij' (fun i : ℕ => s.at x + i) (fun j => (j - s.at x).toNat) ?_ ?_ ?_ ?_ fun _ _ => rfl).symm
    all_goals intro i hi; simp only [mem_range, mem_Ico] at hi ⊢; omega

theorem count_eq {L : Loops n} (never : L.NeverCross) : (L.trips.card : ℤ) = L.count := by
  rw [count, ← sum_over never (m := 1) (g := fun _ => 1) (fun _ _ => sub_self 1) fun _ _ => rfl]
  simp

end Loops
end NormalForm
