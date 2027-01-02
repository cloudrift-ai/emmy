import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Finset.Union
import NormalForm.Core.Reader

/-!
# Sibling loops that make up a whole

Sibling loops are parts, each a finite set. They are one loop when they are together a set that a reader knows, and no two
share a trip. Whether they make up a given set is three questions, and each asks whether a set is empty: a part less the
whole, one part and another, the whole less all parts. Where the sizes are known, a count answers one of the last two.
-/

namespace NormalForm.Core

open Finset

variable {ι α : Type} [DecidableEq α]

/-- **Two of three.** Of parts inside a whole, two of these give the third: no two share an element, they are all of the
whole, they have as many elements as it has. -/
theorem two_of_three {whole : Finset α} {parts : Finset ι} {part : ι → Finset α} (inside : ∀ i ∈ parts, part i ⊆ whole) :
    ((parts : Set ι).PairwiseDisjoint part ∧ whole \ parts.biUnion part = ∅ →
        ∑ i ∈ parts, (part i).card = whole.card) ∧
      ((parts : Set ι).PairwiseDisjoint part ∧ ∑ i ∈ parts, (part i).card = whole.card →
        whole \ parts.biUnion part = ∅) ∧
      (whole \ parts.biUnion part = ∅ ∧ ∑ i ∈ parts, (part i).card = whole.card →
        (parts : Set ι).PairwiseDisjoint part) := by
  have sub : parts.biUnion part ⊆ whole := biUnion_subset.2 inside
  simp only [sdiff_eq_empty_iff_subset]
  refine ⟨fun ⟨apart, all⟩ => ?_, fun ⟨apart, count⟩ => ?_, fun ⟨all, count⟩ => ?_⟩
  · rw [← card_biUnion apart, sub.antisymm all]
  · exact (eq_of_subset_of_card_le sub (by rw [card_biUnion apart, count])).ge
  · -- as many pairs of a part and an element of it as elements: no element is in two
    have pairs : (parts.sigma part).image Sigma.snd = parts.biUnion part := by ext; simp
    have once : Set.InjOn Sigma.snd (parts.sigma part : Set (Σ _ : ι, α)) :=
      card_image_iff.1 (by rw [pairs, card_sigma, count, sub.antisymm all])
    exact fun i hi j hj ne => disjoint_left.2 fun x hx hx' => ne
      (congrArg Sigma.fst (@once ⟨i, x⟩ (by simp_all) ⟨j, x⟩ (by simp_all) rfl))

/-- **One candidate, judged.** The parts are together something that the guess finds exactly when they make up the guess.
Nothing else has to be tried. -/
theorem judged {D : Type} {mean : D → Finset α} {guess : Finset α → D} {parts : Finset ι} {part : ι → Finset α} {U}
    (all : U = parts.biUnion part) :
    ((Reader.first mean fun U => [guess U]).read U).isSome ↔
      (∀ i ∈ parts, part i \ mean (guess U) = ∅) ∧ mean (guess U) \ parts.biUnion part = ∅ := by
  subst all
  simp only [Reader.first_finds, List.mem_singleton, exists_eq_left, sdiff_eq_empty_iff_subset, ← biUnion_subset]
  exact ⟨fun h => ⟨h.ge, h.le⟩, fun h => h.2.antisymm h.1⟩

end NormalForm.Core
