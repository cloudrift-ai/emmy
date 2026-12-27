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

section Count

variable [DecidableEq α]

@[simp] theorem together_nil : together ([] : List (Finset α)) = ∅ := rfl
omit [DecidableEq α] in
@[simp] theorem countOf_nil : countOf ([] : List (Finset α)) = 0 := rfl

end Count

/-! ### The cover -/

theorem mem_tripBox {lo hi x : Fin n → ℤ} : x ∈ tripBox lo hi ↔ ∀ i, lo i ≤ x i ∧ x i < hi i := by simp [tripBox]

theorem first_eq {S : Finset (Fin n → ℤ)} (h : S.Nonempty) (i : Fin n) : lowest S i = S.inf' h (· i) := dite_eq_left h
theorem past_eq {S : Finset (Fin n → ℤ)} (h : S.Nonempty) (i : Fin n) : past S i = S.sup' h (· i) + 1 := dite_eq_left h

theorem subset_ends (S : Finset (Fin n → ℤ)) : S ⊆ tripBox (lowest S) (past S) := fun x hx => mem_tripBox.2 fun i => by
  rw [first_eq ⟨x, hx⟩, past_eq ⟨x, hx⟩]
  exact ⟨Finset.inf'_le (· i) hx, Int.lt_add_one_of_le (Finset.le_sup' (· i) hx)⟩

/-! ### From trips to cells -/

theorem cell_add (P : Place n m) (x y : Fin n → ℤ) : P.cell (x + y) = P.cell x + ∑ i, y i • P.column i := by
  simp only [Place.cell, Pi.add_apply, add_smul, Finset.sum_add_distrib, add_assoc]

/-- Independent columns give different trips different cells, at any whole-number trips. -/
theorem cell_injective {P : Place n m} (h : LinearIndependent ℤ P.column) : Function.Injective P.cell :=
  fun x y same => funext fun i => sub_eq_zero.1 <| Fintype.linearIndependent_iff.1 h (fun i => x i - y i) (by
    simpa only [sub_smul, Finset.sum_sub_distrib, sub_eq_zero] using add_left_cancel same) i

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
