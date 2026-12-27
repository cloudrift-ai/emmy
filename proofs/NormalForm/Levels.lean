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
    lowest L.trips i = L.far ⟨fun j => -(WholeSum.coordinate i).times j, 0⟩ i ∧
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
  | _ + 1, lo, hi, h => ⟨box_full fun i => h i.castSucc, fun x _ => by
     simpa [WholeSum.at] using Int.add_one_le_iff.2 (h (Fin.last _))⟩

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
        refine Eq.mp (congrArg _ (funext fun x => ?_)) (ih.add
          (hg.comp (a := fun x => (Fin.snoc x (s.at x + c) : Fin (n + 1) → ℤ)) (snoc_step s c)))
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

/-! ### The two innermost loops -/

theorem slice_has : ∀ {L : Loops (n + 2)} {y : Fin n → ℤ} {i j : ℤ},
    (Fin.snoc (Fin.snoc y i : Fin (n + 1) → ℤ) j : Fin (n + 2) → ℤ) ∈ L.trips ↔
      y ∈ L.outer.outer.trips ∧ (L.slice y).Has ![i, j]
  | inside (inside L s t) u v, y, i, j => by
    rw [snoc_mem, snoc_mem, WholeSum.at_snoc, WholeSum.at_snoc, and_assoc]
    simp only [outer, slice, Stairs.Has, Line.at, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    refine and_congr_right fun _ => ?_
    omega

theorem share_slices (L M : Loops (n + 2)) : ¬ Disjoint L.trips M.trips ↔
    ∃ y ∈ L.outer.outer.trips, y ∈ M.outer.outer.trips ∧ (L.slice y).Meets (M.slice y) := by
  simp only [← Stairs.meets_iff, not_disjoint_iff, Stairs.mem_trips]
  constructor
  · rintro ⟨x, hx, hy⟩
    rw [← Fin.snoc_init_self x, ← Fin.snoc_init_self (Fin.init x : Fin (n + 1) → ℤ)] at hx hy
    obtain ⟨hx, h⟩ := slice_has.1 hx
    obtain ⟨hy, h'⟩ := slice_has.1 hy
    exact ⟨_, hx, hy, _, h, h'⟩
  · rintro ⟨y, hx, hy, z, h, h'⟩
    have : ![z 0, z 1] = z := List.ofFn_inj.1 rfl
    rw [← this] at h h'
    exact ⟨_, slice_has.2 ⟨hx, h⟩, slice_has.2 ⟨hy, h'⟩⟩

theorem count_slices : ∀ L : Loops (n + 2), L.trips.card = ∑ y ∈ L.outer.outer.trips, (L.slice y).count
  | inside (inside L s t) u v => by
    rw [trips, (inner_count _ _ _ _).1, ← Nat.cast_inj (R := ℤ), Nat.cast_sum, sum_inside, Nat.cast_sum]
    refine sum_congr rfl fun y _ => ?_
    rw [Stairs.count_eq, Stairs.card_trips, Nat.cast_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [WholeSum.at_snoc, WholeSum.at_snoc, Stairs.length, less_at]
    simp only [slice, Line.at]
    congr 2
    ring

/-! ### Two nests that share a trip -/

theorem mem_ranges : ∀ {n : ℕ} {L : Loops n} {x : Fin n → ℤ}, L.Has x ↔ ∀ e ∈ L.ranges, 1 ≤ e.at x
  | _, none, _ => by simp [Has, ranges]
  | _, inside L s t, x => by
    have lo : (WholeSum.mk (Fin.snoc (fun i => -s.times i) 1) (1 - s.plus)).at x =
        x (Fin.last _) - s.at (Fin.init x) + 1 := by
      simp only [WholeSum.at, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, neg_mul, sum_neg_distrib, Fin.init]
      ring
    have hi : (WholeSum.mk (Fin.snoc t.times (-1)) t.plus).at x = t.at (Fin.init x) - x (Fin.last _) := by
      simp only [WholeSum.at, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, Fin.init]
      ring
    have out (e : WholeSum _) : (WholeSum.mk (Fin.snoc e.times 0) e.plus).at x = e.at (Fin.init x) := by
      simp only [WholeSum.at, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, Fin.init]
      ring
    simp only [Has, ranges, List.forall_mem_cons, List.forall_mem_map, lo, hi, out, mem_ranges (L := L)]
    constructor
    · exact fun ⟨h, a, b⟩ => ⟨by omega, by omega, h⟩
    · exact fun ⟨a, b, h⟩ => ⟨h, by omega, by omega⟩

theorem between (lows highs : List ℤ) (h : ∀ a ∈ lows, ∀ b ∈ highs, a ≤ b) :
    ∃ j, (∀ a ∈ lows, a ≤ j) ∧ ∀ b ∈ highs, j ≤ b := by
  rcases lows.toFinset.eq_empty_or_nonempty with none | some
  · obtain ⟨j, hj⟩ := highs.toFinset.bddBelow
    exact ⟨j, by simp [(List.toFinset_eq_empty_iff _).1 none], fun b hb => hj (by simpa using hb)⟩
  · exact ⟨lows.toFinset.max' some, fun a ha => le_max' _ _ (List.mem_toFinset.2 ha),
      h _ (List.mem_toFinset.1 (max'_mem _ some))⟩

theorem pair_at (e f : WholeSum (n + 1)) (x : Fin n → ℤ) :
    (WholeSum.mk (fun i => e.outer.times i + f.outer.times i) (e.plus + f.plus - 1)).at x =
      e.outer.at x + f.outer.at x - 1 := by
  simp only [WholeSum.at, WholeSum.outer, add_mul, sum_add_distrib]; ring

theorem mem_without {sums : List (WholeSum (n + 1))} {f : WholeSum n} : f ∈ without sums ↔
    (∃ e ∈ sums, e.last = 0 ∧ e.outer = f) ∨ ∃ e ∈ sums, e.last = 1 ∧ ∃ g ∈ sums, g.last = -1 ∧
      ⟨fun i => e.outer.times i + g.outer.times i, e.plus + g.plus - 1⟩ = f := by
  simp only [without, List.mem_append, List.mem_flatMap, List.mem_filter, decide_eq_true_eq, List.mem_map, and_assoc]

theorem of_without {sums : List (WholeSum (n + 1))} {x : Fin n → ℤ} {j : ℤ}
    (h : ∀ e ∈ sums, 1 ≤ e.at (Fin.snoc x j)) : ∀ e ∈ without sums, 1 ≤ e.at x := by
  intro f hf
  obtain ⟨e, he, zero, rfl⟩ | ⟨e, he, one, g, hg, neg, rfl⟩ := mem_without.1 hf
  · have := h e he
    rwa [WholeSum.at_snoc, zero, zero_mul, add_zero] at this
  · have := h e he
    have := h g hg
    rw [WholeSum.at_snoc] at *
    rw [one] at *
    rw [neg] at *
    rw [pair_at]
    omega

theorem to_without {sums : List (WholeSum (n + 1))} (unit : ∀ e ∈ sums, e.last = 0 ∨ e.last = 1 ∨ e.last = -1)
    {x : Fin n → ℤ} (h : ∀ e ∈ without sums, 1 ≤ e.at x) : ∃ j, ∀ e ∈ sums, 1 ≤ e.at (Fin.snoc x j) := by
  obtain ⟨j, lo, hi⟩ := between ((sums.filter (·.last = 1)).map fun e => 1 - e.outer.at x)
    ((sums.filter (·.last = -1)).map fun e => e.outer.at x - 1) (by
      simp only [List.forall_mem_map, List.mem_filter, decide_eq_true_eq]
      intro e he f hf
      have := h _ (mem_without.2 (.inr ⟨e, he.1, he.2, f, hf.1, hf.2, rfl⟩))
      rw [pair_at] at this
      omega)
  simp only [List.forall_mem_map, List.mem_filter, decide_eq_true_eq] at lo hi
  refine ⟨j, fun e he => ?_⟩
  rw [WholeSum.at_snoc]
  rcases unit e he with last | last | last
  · have := h _ (mem_without.2 (.inl ⟨e, he, last, rfl⟩))
    rw [last]; omega
  · have := lo e ⟨he, last⟩
    rw [last]; omega
  · have := hi e ⟨he, last⟩
    rw [last]; omega

theorem mem_fold (i : ℤ) : ∀ (sums : List (WholeSum 1)) (r : ℤ × ℤ),
    ((sums.foldl (fun r e => (Line.mk e.last e.plus).rows r) r).1 ≤ i ∧
      i < (sums.foldl (fun r e => (Line.mk e.last e.plus).rows r) r).2) ↔
        (r.1 ≤ i ∧ i < r.2) ∧ ∀ e ∈ sums, 1 ≤ e.at fun _ => i
  | [], r => by simp
  | e :: sums, r => by
    have : e.at (fun _ => i) = (Line.mk e.last e.plus).at i := by simp [WholeSum.at, Line.at, WholeSum.last]
    rw [List.foldl_cons, mem_fold i sums, mem_rows, List.forall_mem_cons, this, and_assoc]

theorem somewhere_of (r : ℤ × ℤ) : ∀ {n : ℕ} {sums : List (WholeSum (n + 1))} {x : Fin (n + 1) → ℤ},
    r.1 ≤ x 0 ∧ x 0 < r.2 → (∀ e ∈ sums, 1 ≤ e.at x) → Somewhere r n sums
  | 0, sums, x, hr, h => by
    have : (fun _ => x 0) = x := funext (Fin.forall_fin_one.2 rfl)
    have := (mem_fold (x 0) sums r).2 ⟨hr, by rwa [this]⟩
    exact this.1.trans_lt this.2
  | n + 1, sums, x, hr, h => show Somewhere r n (without sums) from somewhere_of r (x := Fin.init x) hr
      (of_without (j := x (Fin.last _)) (by rwa [Fin.snoc_init_self]))

theorem of_somewhere (r : ℤ × ℤ) : ∀ {n : ℕ} {sums : List (WholeSum (n + 1))}, Plain n sums → Somewhere r n sums →
    ∃ x : Fin (n + 1) → ℤ, (r.1 ≤ x 0 ∧ x 0 < r.2) ∧ ∀ e ∈ sums, 1 ≤ e.at x
  | 0, sums, _, h => ⟨fun _ => _, (mem_fold _ sums r).1 ⟨le_rfl, h⟩⟩
  | n + 1, sums, plain, h => by
    obtain ⟨x, hr, hx⟩ := of_somewhere r plain.2 h
    obtain ⟨j, hj⟩ := to_without plain.1 hx
    exact ⟨Fin.snoc x j, by rwa [← Fin.castSucc_zero, Fin.snoc_castSucc], hj⟩

theorem in_outermost : ∀ {n : ℕ} {L : Loops (n + 1)} {x : Fin (n + 1) → ℤ}, L.Has x →
    L.outermost.1 ≤ x 0 ∧ x 0 < L.outermost.2
  | 0, inside L s t, x, h => by simpa [WholeSum.at, outermost] using h.2
  | _ + 1, inside L _ _, _, h => in_outermost (L := L) h.1

theorem apart_of {L M : Loops (n + 1)} (h : ¬ L.Meets M) : Disjoint L.trips M.trips := disjoint_left.2 fun _ hx hy =>
  h (somewhere_of _ (in_outermost (has_iff.1 hx))
    (List.forall_mem_append.2 ⟨mem_ranges.1 (has_iff.1 hx), mem_ranges.1 (has_iff.1 hy)⟩))

theorem meets_iff {L M : Loops (n + 1)} (plain : Plain n (L.ranges ++ M.ranges)) :
    ¬ Disjoint L.trips M.trips ↔ L.Meets M := by
  refine ⟨not_imp_comm.1 apart_of, fun h => ?_⟩
  obtain ⟨x, -, hx⟩ := of_somewhere _ plain h
  obtain ⟨hx, hy⟩ := List.forall_mem_append.1 hx
  exact not_disjoint_iff.2 ⟨x, has_iff.2 (mem_ranges.2 hx), has_iff.2 (mem_ranges.2 hy)⟩

/-! ### The one nest -/

theorem fit_at : ∀ {n : ℕ} {L : Loops n}, L.Full → ∀ {f : (Fin n → ℤ) → ℤ} {F : WholeSum n},
    (∀ x ∈ L.trips, f x = F.at x) → ∀ x ∈ L.trips, (L.fit f).at x = F.at x
  | _, none, _, f, F, h, x, hx => by
    rw [← h x hx, Subsingleton.elim x ![]]; simp [fit, WholeSum.at]
  | n + 1, inside L s t, full, f, F, h, x, hx => by
    obtain ⟨mem, most⟩ := far_most full.1 (t.less s)
    have long := full.long mem
    simp only [fit]
    set far := L.far (t.less s)
    set b := if s.at far + 1 < t.at far then f (Fin.snoc far (s.at far + 1)) - f (Fin.snoc far (s.at far)) else 0 with hb
    have rest := fit_at full.1 (f := fun y => f (Fin.snoc y (s.at y)) - b * s.at y)
      (F := (F.put s).less (WholeSum.put ⟨Fin.snoc 0 b, 0⟩ s)) (fun y hy => by
        have := full.long hy
        rw [h _ (snoc_mem.2 ⟨hy, by omega, by omega⟩), WholeSum.less_at, WholeSum.put_at, WholeSum.put_at,
          WholeSum.at_snoc ⟨Fin.snoc 0 b, 0⟩]
        simp [WholeSum.at, WholeSum.outer, WholeSum.last])
    obtain ⟨hx, lo, hi⟩ := mem_withInner.1 hx
    have rest := rest _ hx
    rw [WholeSum.less_at, WholeSum.put_at, WholeSum.put_at, WholeSum.at_snoc, WholeSum.at_snoc] at rest
    rw [WholeSum.at_split, WholeSum.at_split F]
    have last : (WholeSum.mk (Fin.snoc (L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y).times b : Fin (n + 1) → ℤ)
        (L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y).plus).last = b := by simp [WholeSum.last]
    have outer : (WholeSum.mk (Fin.snoc (L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y).times b : Fin (n + 1) → ℤ)
        (L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y).plus).outer =
          L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y := by simp [WholeSum.outer]
    have zero : (WholeSum.mk (Fin.snoc 0 b : Fin (n + 1) → ℤ) 0).outer.at (Fin.init x) = 0 := by
      simp [WholeSum.at, WholeSum.outer]
    have lastb : (WholeSum.mk (Fin.snoc 0 b : Fin (n + 1) → ℤ) 0).last = b := by simp [WholeSum.last]
    rw [zero, lastb] at rest
    rw [last, outer, rest]
    by_cases two : s.at far + 1 < t.at far
    · have : b = F.last := by
        rw [hb, ite_eq_left two, h _ (snoc_mem.2 ⟨mem, by omega, by omega⟩), h _ (snoc_mem.2 ⟨mem, by omega, by omega⟩),
          WholeSum.at_snoc, WholeSum.at_snoc]
        ring
      rw [this]; ring
    · have := most _ hx
      rw [WholeSum.less_at, WholeSum.less_at] at this
      rw [show x (Fin.last n) = s.at (Fin.init x) by omega]
      ring

theorem mem_all {parts : List (Loops n)} {x : Fin n → ℤ} :
    x ∈ together (parts.map trips) ↔ ∃ P ∈ parts, x ∈ P.trips := by simp [mem_together]

theorem outer_mem {P : Loops (n + 1)} (full : P.Full) {x : Fin n → ℤ} (h : x ∈ P.outer.trips) :
    P.start.at x < P.stop.at x := by
  cases P; exact full.long h

theorem mem_outer_iff {P : Loops (n + 1)} {x : Fin n → ℤ} {j : ℤ} :
    Fin.snoc x j ∈ P.trips ↔ x ∈ P.outer.trips ∧ P.start.at x ≤ j ∧ j < P.stop.at x := by
  cases P; exact snoc_mem

theorem Full.outer {P : Loops (n + 1)} (full : P.Full) : P.outer.Full := by cases P; exact full.1

/-- What the least start and the greatest stop of the parts are, where they are together the nest `W`. -/
theorem ends_whole {parts : List (Loops (n + 1))} (full : ∀ P ∈ parts, P.Full) {W : Loops (n + 1)} (fullW : W.Full)
    (h : W.trips = together (parts.map trips)) {x : Fin n → ℤ} (hx : x ∈ W.outer.trips) :
    leastStart parts x = W.start.at x ∧ greatestStop parts x = W.stop.at x := by
  have row := outer_mem fullW hx
  have part {P} (hP : P ∈ parts) {j} (hj : Fin.snoc x j ∈ P.trips) := (mem_outer_iff.1 (h ▸ mem_all.2 ⟨P, hP, hj⟩)).2
  have ends {P} (hP : P ∈ parts) (hx : x ∈ P.outer.trips) : W.start.at x ≤ P.start.at x ∧ P.stop.at x ≤ W.stop.at x := by
    have := outer_mem (full P hP) hx
    have := part hP (mem_outer_iff.2 ⟨hx, le_rfl, this⟩)
    have := part hP (j := P.stop.at x - 1) (mem_outer_iff.2 ⟨hx, by omega, by omega⟩)
    omega
  constructor
  · obtain ⟨P, hP, mem⟩ := mem_all.1 (h ▸ mem_outer_iff.2 ⟨hx, le_rfl, row⟩)
    obtain ⟨mem, le, -⟩ := mem_outer_iff.1 mem
    rw [leastStart, List.min?_eq_some_iff.2 ⟨List.mem_map.2 ⟨P, List.mem_filter.2 ⟨hP, by simpa [← has_iff] using mem⟩,
      le_antisymm le (ends hP mem).1⟩, ?_⟩, Option.getD_some]
    simp only [List.forall_mem_map, List.mem_filter, decide_eq_true_eq, ← has_iff]
    exact fun Q ⟨hQ, hx⟩ => (ends hQ hx).1
  · obtain ⟨P, hP, mem⟩ := mem_all.1 (h ▸ mem_outer_iff.2 ⟨hx, Int.le_sub_one_of_lt row, sub_one_lt _⟩)
    obtain ⟨mem, -, lt⟩ := mem_outer_iff.1 mem
    rw [greatestStop, List.max?_eq_some_iff.2 ⟨List.mem_map.2 ⟨P, List.mem_filter.2 ⟨hP, by simpa [← has_iff] using mem⟩,
      le_antisymm (ends hP mem).2 (Int.le_of_sub_one_lt lt)⟩, ?_⟩, Option.getD_some]
    simp only [List.forall_mem_map, List.mem_filter, decide_eq_true_eq, ← has_iff]
    exact fun Q ⟨hQ, hx⟩ => (ends hQ hx).2

theorem outer_whole {parts : List (Loops (n + 1))} (full : ∀ P ∈ parts, P.Full) {W : Loops (n + 1)} (fullW : W.Full)
    (h : W.trips = together (parts.map trips)) : W.outer.trips = together ((parts.map outer).map trips) := by
  ext x
  simp only [mem_all, List.mem_map, exists_exists_and_eq_and]
  constructor
  · intro hx
    obtain ⟨P, hP, mem⟩ := mem_all.1 (h ▸ mem_outer_iff.2 ⟨hx, le_rfl, outer_mem fullW hx⟩)
    exact ⟨P, hP, (mem_outer_iff.1 mem).1⟩
  · rintro ⟨P, hP, hx⟩
    exact (mem_outer_iff.1 (h ▸ mem_all.2 ⟨P, hP, mem_outer_iff.2 ⟨hx, le_rfl, outer_mem (full P hP) hx⟩⟩)).1

/-- **The one nest is found whenever there is one.** -/
theorem around_whole : ∀ {n : ℕ} {parts : List (Loops n)}, (∀ P ∈ parts, P.Full) → ∀ {W : Loops n}, W.Full →
    W.trips = together (parts.map trips) → (around parts).Full ∧ (around parts).trips = W.trips
  | 0, _, _, none, _, _ => ⟨trivial, rfl⟩
  | n + 1, parts, full, inside W s t, fullW, h => by
    obtain ⟨full', same⟩ := around_whole (List.forall_mem_map.2 fun P hP => (full P hP).outer) fullW.1
      (outer_whole full fullW h)
    have lo := fit_at full' (F := s) fun x hx => (ends_whole full fullW h (same ▸ hx)).1
    have hi := fit_at full' (F := t) fun x hx => (ends_whole full fullW h (same ▸ hx)).2
    refine ⟨⟨full', fun x hx => ?_⟩, ?_⟩
    · rw [lo x hx, hi x hx]; exact fullW.2 x (same ▸ hx)
    · ext x
      rw [around, trips, trips, mem_withInner, mem_withInner, ← same]
      exact and_congr_right fun hx => by rw [lo _ hx, hi _ hx]

theorem within_iff : ∀ {n : ℕ} {P W : Loops n}, P.Full → (P.Within W ↔ P.trips ⊆ W.trips)
  | _, none, none, _ => iff_of_true trivial Subset.rfl
  | _, inside L s t, inside M u v, full => by
    obtain ⟨mem, most⟩ := far_most full.1 (u.less s)
    obtain ⟨mem', most'⟩ := far_most full.1 (t.less v)
    rw [Within, within_iff full.1]
    constructor
    · rintro ⟨sub, lo, hi⟩ x hx
      obtain ⟨hx, le, lt⟩ := mem_withInner.1 hx
      have := most _ hx
      have := most' _ hx
      simp only [WholeSum.less_at] at *
      exact mem_withInner.2 ⟨sub hx, by omega, by omega⟩
    · intro sub
      have ends {x} (hx : x ∈ L.trips) : x ∈ M.trips ∧ u.at x ≤ s.at x ∧ t.at x ≤ v.at x := by
        have := full.long hx
        obtain ⟨h, le, -⟩ := snoc_mem.1 (sub (snoc_mem.2 ⟨hx, le_rfl, this⟩))
        obtain ⟨-, -, lt⟩ := snoc_mem.1 (sub (snoc_mem.2 ⟨hx, Int.le_sub_one_of_lt this, sub_one_lt _⟩))
        exact ⟨h, le, by omega⟩
      have := ends mem
      have := ends mem'
      rw [WholeSum.less_at, WholeSum.less_at]
      exact ⟨fun x hx => (ends hx).1, by omega, by omega⟩

theorem sum_count {parts : List (Loops n)} (full : ∀ P ∈ parts, P.Full) :
    (parts.map count).sum = countOf (parts.map trips) := by
  rw [countOf, List.map_map, Nat.cast_list_sum, List.map_map]
  exact congrArg _ (List.map_congr_left fun P hP => (count_eq (full P hP).never).symm)

theorem fill_whole {parts : List (Loops n)} (full : ∀ P ∈ parts, P.Full) (apart : (parts.map trips).Pairwise Disjoint) :
    Fill parts ↔ ∃ W : Loops n, W.Full ∧ W.trips = together (parts.map trips) := by
  constructor
  · rintro ⟨fullW, within, count⟩
    refine ⟨_, fullW, (cover_count _ _ _ (List.forall_mem_map.2 fun P hP => (within_iff (full P hP)).1 (within P hP))
      apart ?_).symm⟩
    rwa [sum_count full, ← count_eq fullW.never, Nat.cast_inj] at count
  · rintro ⟨W, fullW, h⟩
    obtain ⟨fullA, same⟩ := around_whole full fullW h
    refine ⟨fullA, fun P hP => (within_iff (full P hP)).2 fun x hx => ?_, ?_⟩
    · rw [same, h]; exact mem_all.2 ⟨P, hP, hx⟩
    · rw [sum_count full, ← count_eq fullA.never, same, h, Nat.cast_inj]
      exact (cover_count_apart _ _ _ rfl).2.2 apart

/-- One level: what a set of trips needs to be a full nest, beside its outer trips being one. -/
theorem level (U : Finset (Fin (n + 1) → ℤ)) : (∃ W : Loops (n + 1), W.Full ∧ W.trips = U) ↔
    (∃ V : Loops n, V.Full ∧ V.trips = outerTrips U) ∧ rowCover [U] = U ∧ ∃ s t : WholeSum n, ∀ x ∈ outerTrips U,
      lowest (rowAt U x) (Fin.last n) = s.at x ∧ past (rowAt U x) (Fin.last n) = t.at x := by
  have one : together [U] = U := by simp
  constructor
  · rintro ⟨W, full, rfl⟩
    cases W with | inside V s t => ?_
    have outer : V.trips = outerTrips (inside V s t).trips := by
      ext x
      rw [mem_outer]
      constructor
      · exact fun hx => ⟨_, mem_rowAt.2 ⟨snoc_mem.2 ⟨hx, le_rfl, full.long hx⟩, Fin.init_snoc ..⟩⟩
      · rintro ⟨y, hy⟩
        obtain ⟨mem, rfl⟩ := mem_rowAt.1 hy
        exact (mem_withInner.1 mem).1
    refine ⟨⟨V, full.1, outer⟩, (row_cover_of (outer := V.trips) (lo := s.at) (hi := t.at) one).trans one, s, t, ?_⟩
    intro x hx
    rw [← outer] at hx
    have long := full.long hx
    constructor
    · refine Stairs.first_is ⟨_, mem_rowAt.2 ⟨snoc_mem.2 ⟨hx, le_rfl, long⟩, Fin.init_snoc ..⟩, Fin.snoc_last ..⟩ ?_
      intro y hy
      obtain ⟨mem, rfl⟩ := mem_rowAt.1 hy
      exact (mem_withInner.1 mem).2.1
    · refine Stairs.past_is ⟨_, mem_rowAt.2 ⟨snoc_mem.2 ⟨hx, Int.le_sub_one_of_lt long, sub_one_lt _⟩,
        Fin.init_snoc ..⟩, by rw [Fin.snoc_last]; ring⟩ ?_
      intro y hy
      obtain ⟨mem, rfl⟩ := mem_rowAt.1 hy
      exact (mem_withInner.1 mem).2.2
  · rintro ⟨⟨V, full, outer⟩, rows, s, t, ends⟩
    refine ⟨inside V s t, ⟨full, fun x hx => ?_⟩, ?_⟩
    · rw [outer] at hx
      obtain ⟨y, hy⟩ := mem_outer.1 hx
      have := in_ends hy (Fin.last n)
      rw [(ends x hx).1, (ends x hx).2] at this
      omega
    · rw [← rows]
      ext x
      rw [rowCover, one, trips, mem_withInner, mem_withInner, outer]
      exact and_congr_right fun hx => by rw [(ends _ hx).1, (ends _ hx).2]

end Loops

theorem Stairs.nest_trips (S : Stairs) : S.nest.trips = S.trips ∧ (S.rows.1 < S.rows.2 → S.nest.Full) := by
  constructor
  · ext x
    rw [mem_trips, Loops.has_iff]
    have := in_rows (S := S) (i := x 0)
    simp only [nest, Loops.Has, true_and, WholeSum.at, univ_eq_empty, sum_empty, zero_add, Fin.sum_univ_one,
      Matrix.cons_val_fin_one, Has, Line.at] at this ⊢
    change ((S.rows.1 ≤ x 0 ∧ x 0 < S.rows.2) ∧ S.start.times * x 0 + S.start.plus ≤ x 1 ∧
      x 1 < S.stop.times * x 0 + S.stop.plus) ↔ _
    omega
  · refine fun some => ⟨⟨trivial, fun x _ => by simpa [WholeSum.at] using Int.add_one_le_iff.2 some⟩, fun x hx => ?_⟩
    have h := (Loops.has_iff.1 hx).2
    simp only [WholeSum.at, univ_eq_empty, sum_empty, zero_add] at h
    have := in_rows.1 h
    simp only [WholeSum.at, Fin.sum_univ_one, Matrix.cons_val_fin_one, Line.at] at this ⊢
    exact this.2.2

/-! ### What the rules compute is decided -/

namespace Loops

instance decidablePlain : (n : ℕ) → (sums : List (WholeSum (n + 1))) → Decidable (Plain n sums)
  | 0, _ => isTrue trivial
  | n + 1, sums => haveI := decidablePlain n (without sums); inferInstanceAs (Decidable (_ ∧ _))

instance decidableSomewhere (r : ℤ × ℤ) : (n : ℕ) → (sums : List (WholeSum (n + 1))) → Decidable (Somewhere r n sums)
  | 0, _ => inferInstanceAs (Decidable (_ < _))
  | n + 1, sums => decidableSomewhere r n (without sums)

instance (L M : Loops (n + 1)) : Decidable (L.Meets M) := decidableSomewhere _ _ _

instance decidableWithin : {n : ℕ} → (L M : Loops n) → Decidable (L.Within M)
  | _, none, none => isTrue trivial
  | _, inside L _ _, inside M _ _ => haveI := decidableWithin L M; inferInstanceAs (Decidable (_ ∧ _))

instance (parts : List (Loops n)) : Decidable (Fill parts) := inferInstanceAs (Decidable (_ ∧ _))

end Loops

/-! ### The statements -/

theorem guard_parts : Statement.guard_parts := fun S _ => S.under_parts

theorem guards_parts : Statement.guards_parts := Stairs.underAll_parts

theorem loops_far : Statement.loops_far := fun _ _ g full => Loops.far_most full g

theorem loops_ends : Statement.loops_ends := fun _ _ i full => Loops.ends full i

theorem loops_long : Statement.loops_long := fun _ _ s t least full => Loops.long_iff full s t least

theorem loops_box : Statement.loops_box := fun _ lo hi => ⟨Loops.box_trips lo hi, Loops.box_full, Loops.box_far lo hi⟩

theorem box_inner_count : Statement.box_inner_count := fun _ _ _ _ _ le h => Loops.box_inner_count le h

theorem loops_count : Statement.loops_count := fun _ _ => Loops.count_eq

theorem loops_count_slices : Statement.loops_count_slices := fun _ => Loops.count_slices

theorem loops_apart : Statement.loops_apart := fun _ _ _ => Loops.apart_of

theorem loops_meet : Statement.loops_meet := fun _ _ _ => Loops.meets_iff

theorem loops_meet_slices : Statement.loops_meet_slices := fun _ => Loops.share_slices

theorem loops_level : Statement.loops_level := fun _ => Loops.level

theorem loops_around : Statement.loops_around := fun _ _ _ full fullW h =>
  (Loops.around_whole full fullW h).imp_right (·.trans h)

theorem loops_fill : Statement.loops_fill := fun _ _ => Loops.fill_whole

theorem stairs_nest : Statement.stairs_nest := Stairs.nest_trips

end NormalForm
