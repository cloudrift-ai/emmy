import NormalForm.Core.NestedFinds
import NormalForm.Core.Siblings

/-!
# Steps on the loops of a kernel as it is written

A reader on the full table lists every trip. A normalizer has the loops alone, and rewrites them. Each rewrite says for a
trip of the old loops which trip of the new ones does its work. **One statement serves every step** (`step_keeps`): the
facts are those of `Siblings`, asked of the trips that the parts are sent to. The steps after it only say which map it is, and
which facts are left to ask.
-/

namespace NormalForm.Core

open Finset
attribute [-instance] List.LE' List.instLinearOrder

/-! ### The one statement -/

section Keeps

variable {ι α β γ : Type} [DecidableEq β]

/-- **What a step asks.** The part `i` runs the trips `U i`, and its trip `x` is the trip `send i x` of the one loop nest `V`. -/
structure Asked (parts : Finset ι) (U : ι → Finset α) (V : Finset β) (send : ι → α → β) : Prop where
  /-- No part leaves the nest. -/
  inside : ∀ i ∈ parts, (U i).image (send i) ⊆ V
  /-- No two trips of one part are one trip. -/
  once : ∀ i ∈ parts, Set.InjOn (send i) (U i)
  /-- No two parts overlap. -/
  apart : (parts : Set ι).PairwiseDisjoint fun i => (U i).image (send i)
  /-- Nothing is missing. With known sizes a count answers this (`two_of_three`). -/
  all : V \ parts.biUnion (fun i => (U i).image (send i)) = ∅

/-- **A step keeps what is computed.** `e i x` is what the part does at its trip: a stored cell with its term, or an operand
of a sum. Where the facts hold, and the nest does the same at the trip it is sent to, both do the same things equally often.
A load of a stored cell is its value, wherever the store stands, so `same` asks nothing more for it. The one exception is a cell
that depends on itself through its loads: where a loop loads one, its trips keep their order. -/
theorem step_keeps {parts : Finset ι} {U : ι → Finset α} {V : Finset β} {send : ι → α → β} (h : Asked parts U V send)
    {e : ι → α → γ} {e' : β → γ} (same : ∀ i ∈ parts, ∀ x ∈ U i, e' (send i x) = e i x) :
    V.val.map e' = ∑ i ∈ parts, (U i).val.map (e i) := by
  have whole : V = parts.disjiUnion (fun i => (U i).image (send i)) h.apart := by
    rw [disjiUnion_eq_biUnion]
    exact (sdiff_eq_empty_iff_subset.1 h.all).antisymm (biUnion_subset.2 h.inside)
  rw [whole, disjiUnion_val, Multiset.map_bind, Multiset.bind, Multiset.join, Finset.sum]
  refine congrArg _ (Multiset.map_congr rfl fun i hi => ?_)
  rw [image_val_of_injOn (h.once i hi), Multiset.map_map]
  exact Multiset.map_congr rfl fun x hx => same i hi x hx

/-- **One nest rewritten as another.** `back` is the way back, and the four facts are comparisons of numbers at every trip. Loops
in another order, a loop turned, moved or cut into digits are all of this kind, and so is a nest solved from its indices. -/
lemma Asked.one {U : Finset α} {V : Finset β} {send : α → β} {back : β → α} (inside : ∀ x ∈ U, send x ∈ V)
    (inside' : ∀ y ∈ V, back y ∈ U) (left : ∀ x ∈ U, back (send x) = x) (right : ∀ y ∈ V, send (back y) = y) :
    Asked {()} (fun _ => U) V fun _ => send where
  inside _ _ := image_subset_iff.2 inside
  once _ _ x hx y hy e := by rw [← left x hx, ← left y hy, e]
  apart := by simp
  all := by
    rw [singleton_biUnion, sdiff_eq_empty_iff_subset]
    exact fun y hy => mem_image.2 ⟨_, inside' y hy, right y hy⟩

end Keeps

/-- Entries that are the same in any order give one table, where no cell is stored twice. -/
lemma table_kept {L M : List (Cell × Tree)} (once : (L.map Prod.fst).Nodup) (h : (L : Multiset (Cell × Tree)) = M) :
    sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) L = sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) M := by
  have perm := Multiset.coe_eq_coe.1 h
  refine Terms.sortBy_unique ((Terms.sortBy_perm _ M).trans perm.symm) (Terms.sortBy_sorted _ M) fun a ha b hb e => ?_
  refine List.inj_on_of_nodup_map once ha hb (cell_ext ?_ ?_) <;> simp_all

/-- The same for the operands of a sum, a product or a maximum: a tree has them in one order. `step_keeps` with the operand as `e`
gives `h`, so a step on the loops inside a sum is the step on the loops around a store. -/
lemma operands_kept {L M : List Tree} (spelled : ∀ t ∈ L, Spelled t) (h : (L : Multiset Tree) = M) :
    sortBy Tree.code L = sortBy Tree.code M := by
  exact Terms.sortBy_unique ((Terms.sortBy_perm _ M).trans (Multiset.coe_eq_coe.1 h.symm)) (Terms.sortBy_sorted _ M) fun a ha b hb e =>
    Terms.code_injective (spelled a ha) (spelled b hb) e

/-- **An operand that does not read the loop** stands outside it: as a multiple in a sum, and as a power in a product. That it is
the one value `c` at every trip is asked by the laws and not of the text, so `X[j] - X[j] + c` is such an operand too. -/
theorem out_of_loop {ι : Type} {U : Finset ι} {x y : ι → Term} {c : Term} (still : ∀ i ∈ U, Equal (y i) c) :
    ∑ i ∈ U, Terms.Meaning.mk (.add (x i) (y i)) = ∑ i ∈ U, .mk (x i) + (#U : ℚ) • .mk c ∧
      ∏ i ∈ U, Terms.Meaning.mk (.mul (x i) (y i)) = (∏ i ∈ U, .mk (x i)) * .mk c ^ #U := by
  rw [Nat.cast_smul_eq_nsmul, ← sum_const, ← prod_const, ← sum_congr rfl fun i hi => Terms.Meaning.mk_eq.2 (still i hi),
    ← prod_congr rfl fun i hi => Terms.Meaning.mk_eq.2 (still i hi), ← sum_add_distrib, ← prod_mul_distrib]
  exact ⟨rfl, rfl⟩

/-! ### The steps -/

variable {n : ℕ} {V : Finset (Trip n)}

/-- **A loop may start at 0, and may run the other way.** Nothing is asked of the ranges. -/
theorem moved (s t : Trip n → ℤ) :
    Asked {()} (fun _ => inside V s t) (inside V (fun _ => 0) fun x => t x - s x) (fun _ p => (p.1, p.2 - s p.1)) ∧
      Asked {()} (fun _ => inside V s t) (inside V (fun _ => 0) fun x => t x - s x) fun _ p => (p.1, t p.1 - 1 - p.2) := by
  refine ⟨.one (back := fun p => (p.1, p.2 + s p.1)) ?_ ?_ ?_ ?_, .one (back := fun p => (p.1, t p.1 - 1 - p.2)) ?_ ?_ ?_ ?_⟩ <;>
    rintro ⟨x, j⟩ h <;> simp only [mem_inside, Prod.mk.injEq, true_and] at h ⊢ <;>
    first | omega | exact ⟨h.1, by omega, by omega⟩

/-- **Two loops may change places** where neither range reads the other loop. -/
theorem swapped (s t s' t' : Trip n → ℤ) :
    Asked {()} (fun _ => inside (inside V s t) (fun p => s' p.1) fun p => t' p.1)
      (inside (inside V s' t') (fun p => s p.1) fun p => t p.1) fun _ p => ((p.1.1, p.2), p.1.2) := by
  refine .one (back := fun p => ((p.1.1, p.2), p.1.2)) ?_ ?_ ?_ ?_ <;> rintro ⟨⟨x, i⟩, j⟩ h <;>
    simp only [mem_inside] at h ⊢ <;> tauto

/-- **A loop in its digits.** `m` is the number of blocks, the last one short or not: that is what is asked. The range of the
last digit is a clamp, and where the blocks are whole it is the number `D`. -/
theorem in_digits {D : ℤ} (pos : 0 < D) {t m : Trip n → ℤ} (blocks : ∀ x ∈ V, D * (m x - 1) < t x ∧ t x ≤ D * m x) :
    Asked {()} (fun _ => inside V (fun _ => 0) t)
        (inside (inside V (fun _ => 0) m) (fun _ => 0) fun p => min D (t p.1 - D * p.2)) (fun _ p => ((p.1, p.2 / D), p.2 % D)) ∧
      ((∀ x ∈ V, t x = D * m x) → ∀ p ∈ inside V (fun _ => 0) m, min D (t p.1 - D * p.2) = D) := by
  constructor
  · refine .one (back := fun p => (p.1.1, D * p.1.2 + p.2)) ?_ ?_ ?_ ?_
    · rintro ⟨x, j⟩ h
      simp only [mem_inside] at h ⊢
      have := blocks x h.1
      have below := Int.emod_lt_of_pos j pos
      have := Int.mul_ediv_add_emod j D
      exact ⟨⟨h.1, Int.ediv_nonneg h.2.1 pos.le, Int.ediv_lt_of_lt_mul pos (by linarith)⟩, Int.emod_nonneg j pos.ne',
        lt_min below (by omega)⟩
    · rintro ⟨⟨x, q⟩, r⟩ h
      simp only [mem_inside, lt_min_iff] at h ⊢
      exact ⟨h.1.1, by have := mul_nonneg pos.le h.1.2.1; omega, by omega⟩
    · exact fun p _ => Prod.ext rfl (Int.mul_ediv_add_emod p.2 D)
    · rintro ⟨⟨x, q⟩, r⟩ h
      simp only [mem_inside, lt_min_iff] at h
      have ⟨e, e'⟩ := (Int.ediv_emod_unique pos).2 ⟨add_comm r (D * q), h.2.1, h.2.2.1⟩
      simp only [e, e']
  · rintro whole ⟨x, q⟩ h
    simp only [mem_inside] at h
    have := mul_le_mul_of_nonneg_left (show q + 1 ≤ m x by omega) pos.le
    exact min_eq_left (by dsimp only; linarith [whole x h.1])

end NormalForm.Core
