import Mathlib.Combinatorics.Colex

/-!
# Which cells hold the same kind of value

A *description* says a value for each cell, and it is *right at* a cell where that is the value of the cell. **A kind is a
description and the cells where it is right.** Two cells are of one kind where one description is right at both. That does
not chain: `f` can be right at the cells of `g`, and `g` at those of `h`, with `f` wrong at those of `h`. So a grouping
needs a rule.

**The rule.** A description that is right wherever another is right takes the other in. A nest goes to a description that
takes in its own and that none takes in. Where several do, it goes to the one that starts first.

"Right wherever the other is right" chains, so a nest gets to its end in one step. "Right at all cells of the other nest"
does not: there the end depends on which nest goes first.

The rule reads two things: which description is right at which cell, and which one each cell has now. How "right at" is
answered is not its question: by equal terms, or by a decision under the facts of the trips. A "no" for "not told"
never makes a wrong group. But where it depends on the spelling, one computation can get two groupings.

It does not give the fewest groups. A nest goes whole or not at all, so one that two others could take in parts stays.
-/

namespace NormalForm

open Finset

namespace Kinds

variable {C D : Type} [Fintype C] [Fintype D] [LinearOrder C] (right : D → C → Bool) (own : C → D)

/-- The cells where the description `d` is right. -/
def kind (d : D) : Finset C := {c | right d c}

/-- No description takes `d` in, but for those that are right at the same cells. -/
def Stays (d : D) : Prop := ∀ e, kind right d ⊆ kind right e → kind right e ⊆ kind right d

instance (d : D) : Decidable (Stays right d) := inferInstanceAs (Decidable (∀ _, _ → _))

/-- The order of the kinds. Of two, the one that has the first cell where they differ starts first, and is the greater one
here. No number of cells is compared. -/
def start (k : Finset C) : Colex (Finset Cᵒᵈ) := toColex k

/-- **The rule.** The kind that the cell `c` goes to, where `own c` is the description of its nest. -/
def goes (c : C) : Finset C := ofColex (α := Finset Cᵒᵈ) <|
  ({d | kind right (own c) ⊆ kind right d ∧ Stays right d} : Finset D).sup fun d => start (kind right d)

/-- The groups: the cells that go to one kind. -/
def groups : Finset (Finset C) := univ.image fun c => univ.filter fun b => goes right own b = goes right own c

end Kinds

open Kinds

/-! ## What is proved -/

namespace Statement

/-- **A group has a description that is right at every cell of it,** and that no other takes in. -/
def kinds_right : Prop :=
  ∀ (C D : Type) [Fintype C] [Fintype D] [LinearOrder C] (right : D → C → Bool) (own : C → D), (∀ c, right (own c) c) →
    ∀ c, ∃ d, Stays right d ∧ goes right own c = kind right d ∧ ∀ b, goes right own b = goes right own c → right d b

/-- **Every cell is in one group,** and the cells of a nest stay together. -/
def kinds_once : Prop :=
  ∀ (C D : Type) [Fintype C] [Fintype D] [LinearOrder C] (right : D → C → Bool) (own : C → D),
    (∀ c, ∃! G, G ∈ groups right own ∧ c ∈ G) ∧ ∀ b c, own b = own c → goes right own b = goes right own c

/-- **The groups are read off the relation.** Other descriptions, more of them or in another order, give the same groups
where they are right at the same cells. -/
def kinds_by_relation : Prop :=
  ∀ (C D E : Type) [Fintype C] [Fintype D] [Fintype E] [LinearOrder C] (right : D → C → Bool) (own : C → D)
    (right' : E → C → Bool) (own' : C → E), Set.range (kind right) = Set.range (kind right') →
      (∀ c, kind right (own c) = kind right' (own' c)) → goes right own = goes right' own'

/-- **Once is enough.** Give each cell a description of its group, and keep of the others whichever: the rule changes
nothing. -/
def kinds_again : Prop :=
  ∀ (C D E : Type) [Fintype C] [Fintype D] [Fintype E] [LinearOrder C] (right : D → C → Bool) (own : C → D)
    (kept : E → D) (own' : C → E), (∀ c, kind right (kept (own' c)) = goes right own c) →
      goes (fun e => right (kept e)) own' = goes right own

/-- **Where one description is right at every cell, there is one group.** -/
def kinds_one : Prop :=
  ∀ (C D : Type) [Fintype C] [Fintype D] [LinearOrder C] (right : D → C → Bool) (own : C → D),
    (∃ d, ∀ c, right d c) → ∀ c, goes right own c = univ

end Statement

/-! ## The proofs -/

namespace Kinds

variable {C D : Type} [Fintype C] [Fintype D] [LinearOrder C] {right : D → C → Bool} {own : C → D}

/-- Each description is taken in by one that stays. -/
theorem exists_stays (d : D) : ∃ e, kind right d ⊆ kind right e ∧ Stays right e := by
  obtain ⟨e, he, most⟩ := exists_max_image ({e | kind right d ⊆ kind right e} : Finset D) (fun e => #(kind right e))
    ⟨d, by simp⟩
  simp only [mem_filter_univ] at he most
  exact ⟨e, he, fun f h => (eq_of_subset_of_card_le h (most f (he.trans h))).superset⟩

/-- What `goes` is: the first of the kinds that take in the cell's own and stay. -/
theorem goes_greatest (c : C) : IsGreatest
    (start '' (kind right '' {d | kind right (own c) ⊆ kind right d ∧ Stays right d})) (start (goes right own c)) := by
  let all : Finset D := {d | kind right (own c) ⊆ kind right d ∧ Stays right d}
  have mem {d} : d ∈ all ↔ kind right (own c) ⊆ kind right d ∧ Stays right d := mem_filter_univ d
  obtain ⟨d, hd, eq⟩ := exists_mem_eq_sup all ((exists_stays (own c)).imp fun _ => mem.2) fun d => start (kind right d)
  change IsGreatest _ (all.sup fun d => start (kind right d))
  refine ⟨⟨_, ⟨d, mem.1 hd, rfl⟩, eq.symm⟩, ?_⟩
  rintro _ ⟨_, ⟨f, hf, rfl⟩, rfl⟩
  exact le_sup (f := fun d => start (kind right d)) (mem.2 hf)

theorem goes_kind (c : C) : ∃ d, (kind right (own c) ⊆ kind right d ∧ Stays right d) ∧ kind right d = goes right own c := by
  obtain ⟨_, ⟨d, hd, rfl⟩, eq⟩ := (goes_greatest (right := right) (own := own) c).1
  exact ⟨d, hd, eq⟩

end Kinds

theorem kinds_right : Statement.kinds_right := fun _ _ _ _ _ right own at_own c => by
  obtain ⟨d, ⟨_, stays⟩, eq⟩ := goes_kind (right := right) (own := own) c
  refine ⟨d, stays, eq.symm, fun b h => ?_⟩
  obtain ⟨e, ⟨sub, _⟩, eq'⟩ := goes_kind (right := right) (own := own) b
  have := sub (mem_filter_univ _ |>.2 (at_own b))
  rw [eq', h, ← eq] at this
  simpa [kind] using this

theorem kinds_once : Statement.kinds_once := fun _ _ _ _ _ right own => by
  refine ⟨fun c => ⟨_, ⟨mem_image_of_mem _ (mem_univ c), by simp⟩, ?_⟩, fun b c h => by
    have first := goes_greatest (right := right) (own := own) b
    rw [h] at first
    exact first.unique (goes_greatest c)⟩
  rintro G ⟨hG, hc⟩
  obtain ⟨b, _, rfl⟩ := mem_image.1 hG
  simp only [(mem_filter_univ _).1 hc]

theorem kinds_by_relation : Statement.kinds_by_relation := fun C D E _ _ _ _ right own right' own' range same => by
  have sub {D E : Type} [Fintype D] [Fintype E] {right : D → C → Bool} {right' : E → C → Bool}
      (range : Set.range (kind right) = Set.range (kind right')) (k : Finset C) :
      kind right '' {d | k ⊆ kind right d ∧ Stays right d} ⊆ kind right' '' {d | k ⊆ kind right' d ∧ Stays right' d} := by
    rintro _ ⟨d, ⟨h, stays⟩, rfl⟩
    obtain ⟨e, he⟩ := range ▸ Set.mem_range_self (f := kind right) d
    refine ⟨e, ⟨he ▸ h, fun f => ?_⟩, he⟩
    obtain ⟨g, hg⟩ := range.symm ▸ Set.mem_range_self (f := kind right') f
    rw [he, ← hg]
    exact stays g
  funext c
  have h := goes_greatest (right := right) (own := own) c
  rw [same, (sub range _).antisymm (sub range.symm _)] at h
  exact h.unique (goes_greatest c)

theorem kinds_again : Statement.kinds_again := fun _ _ _ _ _ _ _ right own kept own' h => by
  funext c
  obtain ⟨e, ⟨sub, _⟩, eq⟩ := goes_kind (right := fun e => right (kept e)) (own := own') c
  obtain ⟨d, ⟨_, stays⟩, eq'⟩ := goes_kind (right := right) (own := own) c
  change kind right (kept (own' c)) ⊆ kind right (kept e) at sub
  change kind right (kept e) = _ at eq
  rw [h, ← eq'] at sub
  rw [← eq, ← eq']
  exact (stays _ sub).antisymm sub

theorem kinds_one : Statement.kinds_one := fun _ _ _ _ _ right own ⟨d, all⟩ c => by
  obtain ⟨e, ⟨_, stays⟩, eq⟩ := goes_kind (right := right) (own := own) c
  have : kind right d = univ := by simp [kind, all]
  exact eq ▸ univ_subset_iff.1 (this ▸ stays d (this ▸ subset_univ _))

end NormalForm
