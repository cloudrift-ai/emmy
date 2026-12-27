import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import NormalForm.Cover
import NormalForm.SameCells

/-!
# When sibling loops of one index map are one loop

Everything rests on two short facts. Parts that share no point have as many points as their union, and a subset with as
many points as the whole is the whole. And the cover lies in every box that holds the parts, so a box that the parts fill
is the cover. How two parts lie to each other is never looked at.
-/

namespace NormalForm

variable {α : Type} {n m : ℕ}

/-! ### The count -/

section Count

variable [DecidableEq α]

@[simp] theorem together_nil : together ([] : List (Finset α)) = ∅ := rfl
@[simp] theorem together_cons (S : Finset α) (parts) : together (S :: parts) = S ∪ together parts := rfl
omit [DecidableEq α] in
@[simp] theorem countOf_nil : countOf ([] : List (Finset α)) = 0 := rfl
omit [DecidableEq α] in
@[simp] theorem countOf_cons (S : Finset α) (parts) : countOf (S :: parts) = S.card + countOf parts := by simp [countOf]

@[simp] theorem mem_together {x : α} : ∀ {parts : List (Finset α)}, x ∈ together parts ↔ ∃ S ∈ parts, x ∈ S
  | [] => by simp
  | S :: parts => by simp [mem_together]

theorem together_subset {parts : List (Finset α)} {whole : Finset α} :
    together parts ⊆ whole ↔ ∀ S ∈ parts, S ⊆ whole := by
  simp only [Finset.subset_iff, mem_together]
  exact ⟨fun h S hS x hx => h ⟨S, hS, hx⟩, fun h x ⟨S, hS, hx⟩ => h S hS hx⟩

theorem disjoint_together {S : Finset α} {parts : List (Finset α)} :
    Disjoint S (together parts) ↔ ∀ T ∈ parts, Disjoint S T := by
  simp only [Finset.disjoint_left, mem_together, not_exists, not_and]
  exact ⟨fun h T hT x hx => h hx T hT, fun h x hx T hT => h T hT hx⟩

/-- The union has at most as many points as the parts, and as many exactly when no two parts share one. -/
theorem card_together : ∀ parts : List (Finset α), (together parts).card ≤ countOf parts ∧
    (countOf parts = (together parts).card ↔ parts.Pairwise Disjoint)
  | [] => by simp
  | S :: parts => by
    obtain ⟨le, eq⟩ := card_together parts
    have both := Finset.card_union_add_card_inter S (together parts)
    rw [together_cons, countOf_cons, List.pairwise_cons, ← disjoint_together, ← eq, Finset.disjoint_iff_inter_eq_empty,
      ← Finset.card_eq_zero]
    omega

theorem cover_count : Statement.cover_count := fun _ _ whole parts inside apart count =>
  Finset.eq_of_subset_of_card_le (together_subset.2 inside) (by rw [← count, (card_together parts).2.2 apart])

theorem cover_count_apart : Statement.cover_count_apart := fun _ _ _ parts h => h ▸ card_together parts

end Count

/-! ### The cover -/

theorem mem_tripBox {lo hi x : Fin n → ℤ} : x ∈ tripBox lo hi ↔ ∀ i, lo i ≤ x i ∧ x i < hi i := by simp [tripBox]

theorem first_eq {S : Finset (Fin n → ℤ)} (h : S.Nonempty) (i : Fin n) : lowest S i = S.inf' h (· i) := dite_eq_left h
theorem past_eq {S : Finset (Fin n → ℤ)} (h : S.Nonempty) (i : Fin n) : past S i = S.sup' h (· i) + 1 := dite_eq_left h

theorem subset_ends (S : Finset (Fin n → ℤ)) : S ⊆ tripBox (lowest S) (past S) := fun x hx => mem_tripBox.2 fun i => by
  rw [first_eq ⟨x, hx⟩, past_eq ⟨x, hx⟩]
  exact ⟨Finset.inf'_le (· i) hx, Int.lt_add_one_of_le (Finset.le_sup' (· i) hx)⟩

/-- A box that holds a set with a trip starts no later and ends no earlier. -/
theorem ends_le {S : Finset (Fin n → ℤ)} (h : S.Nonempty) {lo hi : Fin n → ℤ} (sub : S ⊆ tripBox lo hi) (i : Fin n) :
    lo i ≤ lowest S i ∧ past S i ≤ hi i := by
  rw [first_eq h, past_eq h]
  exact ⟨Finset.le_inf' h _ fun x hx => (mem_tripBox.1 (sub hx) i).1,
    Int.add_one_le_of_lt ((Finset.sup'_lt_iff h).2 fun x hx => (mem_tripBox.1 (sub hx) i).2)⟩

theorem ends_subset {S : Finset (Fin n → ℤ)} {lo hi : Fin n → ℤ} (sub : S ⊆ tripBox lo hi) :
    tripBox (lowest S) (past S) ⊆ tripBox lo hi := fun x hx => mem_tripBox.2 fun i => by
  have hx := mem_tripBox.1 hx i
  by_cases h : S.Nonempty
  · exact ⟨(ends_le h sub i).1.trans hx.1, hx.2.trans_le (ends_le h sub i).2⟩
  · rw [lowest, past, dite_eq_right h, dite_eq_right h] at hx
    omega

theorem cover_around : Statement.cover_around := fun _ _ =>
  ⟨together_subset.1 (subset_ends _), fun _ _ h => ends_subset (together_subset.2 h)⟩

theorem cover_only : Statement.cover_only := fun _ _ _ _ h =>
  (ends_subset h.subset).antisymm (h ▸ subset_ends _)

/-- Parts that share no trip fill their cover exactly when the counts agree. -/
theorem fill_iff {parts : List (Finset (Fin n → ℤ))} (apart : parts.Pairwise Disjoint) :
    together parts = cover parts ↔ countOf parts = (cover parts).card :=
  ⟨fun h => ((cover_count_apart _ _ parts h).2).2 apart, cover_count _ _ parts (cover_around _ _).1 apart⟩

theorem cover_judges : Statement.cover_judges := fun _ _ apart => .trans
  ⟨fun ⟨_, _, h⟩ => h.trans (cover_only _ _ _ _ h).symm, fun h => ⟨_, _, h⟩⟩ (fill_iff apart)

/-! ### The order of the parts -/

theorem cover_congr {parts others : List (Finset (Fin n → ℤ))} (h : together parts = together others) :
    cover parts = cover others := by rw [cover, cover, h]

theorem cover_order : Statement.cover_order := fun _ parts others perm => by
  have same : cover parts = cover others := cover_congr (Finset.ext fun x => by simp [perm.mem_iff])
  rw [FillCover, FillCover, same, perm.pairwise_iff fun h => h.symm, countOf, (perm.map _).sum_eq]
  exact ⟨rfl, Iff.rfl⟩

theorem cover_groups : Statement.cover_groups := fun _ groups => by
  have union : together (groups.map together) = together groups.flatten := Finset.ext fun x => by
    simp only [mem_together, List.mem_map, List.mem_flatten]
    aesop
  have same := cover_congr union
  refine ⟨same, fun apart => ?_⟩
  have between : (groups.map together).Pairwise Disjoint := List.pairwise_map.2 <|
    (List.pairwise_flatten.1 apart).2.imp fun h => disjoint_together.2 fun T hT =>
      (disjoint_together.2 fun S hS => (h S hS T hT).symm).symm
  rw [FillCover, FillCover, and_iff_right apart, and_iff_right between, ← fill_iff apart, ← fill_iff between, union, same]

/-! ### From trips to cells -/

theorem cell_add (P : Place n m) (x y : Fin n → ℤ) : P.cell (x + y) = P.cell x + ∑ i, y i • P.column i := by
  simp only [Place.cell, Pi.add_apply, add_smul, Finset.sum_add_distrib, add_assoc]

/-- Independent columns give different trips different cells, at any whole-number trips. -/
theorem cell_injective {P : Place n m} (h : LinearIndependent ℤ P.column) : Function.Injective P.cell :=
  fun x y same => funext fun i => sub_eq_zero.1 <| Fintype.linearIndependent_iff.1 h (fun i => x i - y i) (by
    simpa only [sub_smul, Finset.sum_sub_distrib, sub_eq_zero] using add_left_cancel same) i

theorem cover_cells : Statement.cover_cells := fun _ _ _ h S _ =>
  ⟨(Finset.disjoint_image (cell_injective h)).symm, Finset.card_image_of_injective S (cell_injective h)⟩

/-- A box of trips is the box from nought with the same ranges, moved. -/
theorem box_moved (P Q : Place n m) (lo hi : Fin n → ℤ) (range : ∀ i, Q.range i = (hi i - lo i).toNat)
    (cell : ∀ x, Q.cell x = P.cell (lo + x)) : Q.cells = (tripBox lo hi).image P.cell := by
  ext p
  simp only [Place.mem_cells, Finset.mem_image, Place.mem_trips, mem_tripBox, range, cell]
  constructor
  · rintro ⟨x, hx, e⟩
    exact ⟨lo + x, fun i => by have := hx i; simp only [Pi.add_apply]; omega, e⟩
  · rintro ⟨x, hx, e⟩
    exact ⟨x - lo, fun i => by have := hx i; simp only [Pi.sub_apply]; omega, by rwa [add_sub_cancel]⟩

theorem cover_place : Statement.cover_place := fun n m P parts => by
  have cell (x) : (P.over parts).cell x = P.cell (lowest (together parts) + x) := (cell_add P _ x).symm
  refine ⟨cell, box_moved P _ _ _ (fun _ => rfl) cell, fun ind some => (place_proper _ _ _).2 ⟨fun i => ?_, ?_⟩⟩
  · obtain ⟨x, hx⟩ := some
    have := mem_tripBox.1 (subset_ends _ hx) i
    simp only [Place.over]
    omega
  · exact ind.comp _ Subtype.val_injective

theorem cover_one_loop : Statement.cover_one_loop := fun _ _ P parts ind apart => by
  rw [(cover_place _ _ P parts).2.1, (Finset.image_injective (cell_injective ind)).eq_iff]
  exact fill_iff (apart.imp fun h => (cover_cells _ _ P ind _ _).1.2 h)

/-! ### Two corners, one map -/

/-- One trip shows the shift as well as all of them do. -/
theorem shift_iff {P Q : Place n m} (h : Q.column = P.column) (x k : Fin n → ℤ) :
    Q.cell x = P.cell (x + k) ↔ Q.corner = P.corner + ∑ i, k i • P.column i := by
  rw [cell_add, Place.cell, Place.cell, h, add_right_comm, add_left_inj]

theorem one_map : Statement.one_map := fun _ _ _ _ k h =>
  ⟨fun all => (shift_iff h 0 k).1 (all 0), fun e x => (shift_iff h x k).2 e⟩

theorem one_map_shift : Statement.one_map_shift := fun _ _ _ _ ind x y k l h hk hl =>
  cell_injective ind (((shift_iff h x k).1 hk).symm.trans ((shift_iff h y l).1 hl))

theorem one_map_part : Statement.one_map_part := fun _ _ P Q k h e => by
  have cell := (one_map _ _ P Q k h).2 e
  refine ⟨fun S => ?_, box_moved P Q _ _ (fun i => by simp) fun x => by rw [cell, add_comm]⟩
  rw [Finset.image_image]
  exact Finset.image_congr fun x _ => cell x

/-! ### What the ranges say -/

theorem first_is {T : Finset (Fin n → ℤ)} {i : Fin n} {v : ℤ} (mem : ∃ x ∈ T, x i = v) (low : ∀ x ∈ T, v ≤ x i) :
    lowest T i = v := by
  obtain ⟨x, hx, rfl⟩ := mem
  rw [first_eq ⟨x, hx⟩]
  exact le_antisymm (Finset.inf'_le _ hx) (Finset.le_inf' _ _ low)

theorem past_is {T : Finset (Fin n → ℤ)} {i : Fin n} {v : ℤ} (mem : ∃ x ∈ T, x i + 1 = v) (high : ∀ x ∈ T, x i < v) :
    past T i = v := by
  obtain ⟨x, hx, rfl⟩ := mem
  rw [past_eq ⟨x, hx⟩]
  exact congrArg (· + 1) (le_antisymm (Finset.sup'_le _ _ fun y hy => Int.lt_add_one_iff.1 (high y hy)) (Finset.le_sup' (· i) hx))
theorem trip_boxes_meet : Statement.trip_boxes_meet := fun _ a b c d => by
  simp only [Finset.not_disjoint_iff, mem_tripBox]
  constructor
  · rintro ⟨x, h, h'⟩ i
    have := h i
    have := h' i
    omega
  · exact fun h => ⟨fun i => max (a i) (c i), fun i => ⟨le_max_left _ _, (h i).trans_le (min_le_left _ _)⟩,
      fun i => ⟨le_max_right _ _, (h i).trans_le (min_le_right _ _)⟩⟩

theorem trip_box_count : Statement.trip_box_count := fun _ _ _ => by simp [tripBox]

theorem trip_ends : Statement.trip_ends := fun _ =>
  ⟨fun lo hi some => by
    obtain ⟨x, hx⟩ := some
    have hx := mem_tripBox.1 hx
    -- the two far corners of the box are trips of it
    have low : lo ∈ tripBox lo hi := mem_tripBox.2 fun i => by have := hx i; omega
    have high : (fun i => hi i - 1) ∈ tripBox lo hi := mem_tripBox.2 fun i => by have := hx i; omega
    exact ⟨funext fun i => first_is ⟨_, low, rfl⟩ fun x hx => (mem_tripBox.1 hx i).1,
      funext fun i => past_is ⟨_, high, sub_add_cancel _ _⟩ fun x hx => (mem_tripBox.1 hx i).2⟩,
  fun S T hS hT i => by
    rw [first_eq (hS.mono Finset.subset_union_left), first_eq hS, first_eq hT, past_eq hS, past_eq hT,
      past_eq (hS.mono Finset.subset_union_left), Finset.inf'_union hS hT, Finset.sup'_union hS hT, max_add_add_right]
    exact ⟨rfl, rfl⟩⟩

/-- A sum over a nest is a sum over the inner range at each outer trip. -/
theorem sum_withInner {M : Type} [AddCommMonoid M] (outer : Finset (Fin n → ℤ)) (lo hi : (Fin n → ℤ) → ℤ)
    (f : (Fin (n + 1) → ℤ) → M) :
    ∑ y ∈ withInner outer lo hi, f y = ∑ x ∈ outer, ∑ j ∈ Finset.Ico (lo x) (hi x), f (Fin.snoc x j) := by
  rw [withInner, Finset.sum_biUnion]
  · exact Finset.sum_congr rfl fun x _ => Finset.sum_image fun j _ j' _ h => (Fin.snoc_inj.1 h).2
  · intro x _ y _ ne
    simp only [Function.onFun, Finset.disjoint_left, Finset.mem_image, not_exists, not_and]
    rintro _ ⟨j, _, rfl⟩ j' _ h
    exact ne (Fin.snoc_inj.1 h).1.symm

theorem inner_count : Statement.inner_count := fun _ outer lo hi => by
  have count : (withInner outer lo hi).card = ∑ x ∈ outer, (hi x - lo x).toNat := by
    rw [Finset.card_eq_sum_ones, sum_withInner]
    simp
  refine ⟨count, fun h => ?_⟩
  rw [count, Nat.cast_sum]
  exact Finset.sum_congr rfl fun x hx => Int.toNat_of_nonneg (sub_nonneg.2 (h x hx))

/-- A box of one coordinate is a range. -/
theorem sum_box_one (a b : ℤ) (f : ℤ → ℕ) : ∑ x ∈ tripBox ![a] ![b], f (x 0) = ∑ i ∈ Finset.Ico a b, f i :=
  Finset.sum_nbij' (· 0) (fun i => ![i]) (fun x hx => by simpa [mem_tripBox] using hx)
    (fun i hi => by simpa [mem_tripBox] using hi) (fun x _ => funext (Fin.forall_fin_one.2 rfl)) (fun _ _ => rfl)
    fun _ _ => rfl

theorem triangle_count : Statement.triangle_count := fun k => by
  rw [(inner_count _ _ _ _).1, sum_box_one 0 k fun i => (i + 1 - 0).toNat]
  have : ∑ i ∈ Finset.Ico (0 : ℤ) k, (i + 1 - 0).toNat = ∑ i ∈ Finset.range k, (i + 1) := by
    refine Finset.sum_nbij' Int.toNat (↑) ?_ ?_ ?_ ?_ ?_ <;> intro i hi <;> simp at hi ⊢ <;> omega
  rw [this, ← add_zero (∑ i ∈ Finset.range k, (i + 1)), ← Finset.sum_range_succ' (fun i => i),
    Finset.sum_range_id, Nat.add_sub_cancel, mul_comm]

end NormalForm
