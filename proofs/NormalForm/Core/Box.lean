import Mathlib.Algebra.Order.Group.Defs
import Mathlib.Algebra.Order.Module.Defs
import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Union
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Module
import NormalForm.Core.Reader

/-!
# A box read off its cells, in directions nobody gives

A box is a corner and sides, each a direction and an extent. The cells alone say what it is. The least cell is the corner.
The least other cell is one step along the first direction. The extent is how many steps along it are cells. The cells
with no cell one step before them are the box of the other sides. So the reader goes on with those, until only the corner
is left. It asks for a least cell and whether a cell is there, and nothing else.

The cells lie in any ordered group: lists of whole numbers in lexicographic order are one.
-/

namespace NormalForm.Core

open Finset

variable {G : Type} [AddCommGroup G] [LinearOrder G]

/-- The cells of the box with this corner and these sides. -/
def cells (c : G) : List (G × ℕ) → Finset G
  | [] => {c}
  | (v, n) :: sides => (range n).biUnion fun a => (cells c sides).image (· + a • v)

/-- The sides, read off the cells `S` with the least one `c`. Every side leaves fewer cells, so `S.card` turns are
enough. -/
def readSides (c : G) : ℕ → Finset G → List (G × ℕ)
  | 0, _ => []
  | turns + 1, S =>
    if h : (S.erase c).Nonempty then
      let v := (S.erase c).min' h - c
      (v, #{a ∈ range (#S + 1) | c + a • v ∈ S}) :: readSides c turns {p ∈ S | p - v ∉ S}
    else []

def readBox (S : Finset G) : G × List (G × ℕ) :=
  let c := if h : S.Nonempty then S.min' h else 0
  (c, readSides c #S S)

/-- **A box as it is read:** the directions rise from above zero, each side has two cells or more, and no two cells of the
later sides are a multiple of the direction apart. Independent directions are apart in this way. -/
def Good : List (G × ℕ) → Prop
  | [] => True
  | (v, n) :: sides => 0 < v ∧ 2 ≤ n ∧ (∀ s ∈ sides, v < s.1) ∧
      (∀ p ∈ cells 0 sides, ∀ k : ℤ, p + k • v ∈ cells 0 sides → k = 0) ∧ Good sides

variable {c v p : G} {n : ℕ} {sides : List (G × ℕ)}

lemma mem_cells : p ∈ cells c ((v, n) :: sides) ↔ ∃ a < n, p - (a : ℤ) • v ∈ cells c sides := by
  simp [cells, ← eq_sub_iff_add_eq]

lemma mem_moved : ∀ {sides : List (G × ℕ)} {p : G}, p ∈ cells c sides ↔ p - c ∈ cells 0 sides
  | [], p => by simp [cells, sub_eq_zero]
  | (v, n) :: sides, p => by simp only [mem_cells, mem_moved (sides := sides), sub_right_comm]

lemma corner_mem : ∀ {sides : List (G × ℕ)}, Good sides → c ∈ cells c sides
  | [], _ => by simp [cells]
  | (v, n) :: sides, ⟨_, two, _, _, good⟩ => mem_cells.2 ⟨0, by omega, by simpa using corner_mem good⟩

/-- Two cells of the other sides are no multiple of the first direction apart. -/
lemma Good.apart (h : Good ((v, n) :: sides)) (hp : p ∈ cells c sides) {k : ℤ} (hq : p + k • v ∈ cells c sides) : k = 0 :=
  h.2.2.2.1 _ (mem_moved.1 hp) k (by convert mem_moved.1 hq using 1; abel)

/-- The steps along the first direction that are cells. -/
lemma along (h : Good ((v, n) :: sides)) (a : ℕ) : c + a • v ∈ cells c ((v, n) :: sides) ↔ a < n := by
  have corner : c ∈ cells c sides := corner_mem h.2.2.2.2
  rw [mem_cells]
  refine ⟨fun ⟨b, hb, hp⟩ => ?_, fun ha => ⟨a, ha, by simpa using corner⟩⟩
  have := h.apart (k := a - b) corner (by convert hp using 1; module)
  omega

/-- The box of the other sides is the cells with no cell one step before. -/
lemma mem_rest (h : Good ((v, n) :: sides)) :
    p ∈ cells c ((v, n) :: sides) ∧ p - v ∉ cells c ((v, n) :: sides) ↔ p ∈ cells c sides := by
  simp only [mem_cells]
  constructor
  · rintro ⟨⟨a, ha, hp⟩, first⟩
    obtain _ | a := a
    · simpa using hp
    · exact absurd ⟨a, by omega, by convert hp using 1; push_cast; module⟩ first
  · refine fun hp => ⟨⟨0, by have := h.2.1; omega, by simpa using hp⟩, fun ⟨a, _, hq⟩ => ?_⟩
    have := h.apart (k := -(a + 1)) hp (by convert hq using 1; module)
    omega

variable [IsOrderedAddMonoid G]

/-- A cell is the corner, or no less than a step along the first direction. -/
lemma least (hv : 0 < v) : ∀ {sides : List (G × ℕ)} {p : G}, (∀ s ∈ sides, v ≤ s.1) → p ∈ cells c sides → p = c ∨ c + v ≤ p
  | [], p, _, hp => .inl (by simpa [cells] using hp)
  | (w, n) :: sides, p, hs, hp => by
    obtain ⟨a, _, hp⟩ := mem_cells.1 hp
    have hw : v ≤ w := hs _ List.mem_cons_self
    have ih := least hv (fun s h => hs s (List.mem_cons_of_mem _ h)) hp
    obtain rfl | ha := Nat.eq_zero_or_pos a
    · simpa using ih
    · have h1 : c ≤ p - (a : ℤ) • w := ih.elim (·.ge) (le_trans (le_add_of_nonneg_right hv.le))
      have h2 : v ≤ (a : ℤ) • w := hw.trans (by simpa using zsmul_le_zsmul_left (hv.le.trans hw) (by omega : (1 : ℤ) ≤ a))
      exact .inr (by simpa using add_le_add h1 h2)

omit [IsOrderedAddMonoid G] in
lemma Good.rising (h : Good ((v, n) :: sides)) : ∀ s ∈ (v, n) :: sides, v ≤ s.1 := fun s hs => by
  obtain rfl | hs := List.mem_cons.1 hs
  exacts [le_rfl, (h.2.2.1 s hs).le]

lemma readSides_finds : ∀ {sides : List (G × ℕ)} {turns : ℕ}, Good sides → sides.length ≤ turns →
    readSides c turns (cells c sides) = sides
  | [], 0, _, _ => rfl
  | [], _ + 1, _, _ => by simp [readSides, cells]
  | (v, n) :: sides, turns + 1, h, le => by
    have second : IsLeast ((cells c ((v, n) :: sides)).erase c : Set G) (c + v) := by
      refine ⟨mem_coe.2 (mem_erase.2 ⟨by simpa using h.1.ne', ?_⟩), fun p hp => ?_⟩
      · simpa using (along h 1).2 (by have := h.2.1; omega)
      · exact (least h.1 h.rising (mem_of_mem_erase hp)).resolve_left (ne_of_mem_erase hp)
    have some : ((cells c ((v, n) :: sides)).erase c).Nonempty := ⟨_, second.1⟩
    have hv : ((cells c ((v, n) :: sides)).erase c).min' some - c = v := by
      rw [(isLeast_min' _ some).unique second, add_sub_cancel_left]
    have few : n ≤ #(cells c ((v, n) :: sides)) := by
      have := card_le_card_of_injOn (s := range n) (t := cells c ((v, n) :: sides)) (fun a => c + a • v)
        (fun a ha => mem_coe.2 ((along h a).2 (by simpa using ha))) fun a _ b _ e =>
          (nsmul_left_strictMono h.1).injective (by simpa using e)
      rwa [card_range] at this
    have extent : {a ∈ range (#(cells c ((v, n) :: sides)) + 1) | c + a • v ∈ cells c ((v, n) :: sides)} = range n := by
      ext a
      simp only [mem_filter, mem_range, along h]
      omega
    have rest : {p ∈ cells c ((v, n) :: sides) | p - v ∉ cells c ((v, n) :: sides)} = cells c sides := by
      ext p
      rw [mem_filter, mem_rest h]
    rw [readSides, dite_eq_left some]
    simp only [hv, extent, rest, card_range]
    rw [readSides_finds h.2.2.2.2 (by simpa using le)]

omit [IsOrderedAddMonoid G] in
lemma length_lt : ∀ {sides : List (G × ℕ)}, Good sides → sides.length < #(cells c sides)
  | [], _ => by simp [cells]
  | (v, n) :: sides, h => by
    refine (Nat.succ_le_of_lt (length_lt h.2.2.2.2)).trans_lt
      (card_lt_card ⟨fun p hp => ((mem_rest h).2 hp).1, fun sub => ?_⟩)
    have second := (mem_rest h).2 (sub ((along h 1).2 (by have := h.2.1; omega)))
    exact second.2 (by simpa using ((mem_rest h).2 (corner_mem h.2.2.2.2)).1)

/-- **The reader finds every such box.** -/
theorem readBox_finds (h : Good sides) : readBox (cells c sides) = (c, sides) := by
  have corner : IsLeast (cells c sides : Set G) c := ⟨corner_mem h, fun p hp => by
    match sides, h with
    | [], _ => exact (mem_singleton.1 hp).ge
    | (v, n) :: sides, h =>
      exact (least h.1 h.rising hp).elim (·.ge) fun le => (le_add_of_nonneg_right h.1.le).trans le⟩
  have some : (cells c sides).Nonempty := ⟨c, corner.1⟩
  simp only [readBox, dite_eq_left some, (isLeast_min' _ some).unique corner, readSides_finds h (length_lt h).le]

/-- The box of a set of cells. -/
def box : Reader (mean := fun b : G × List (G × ℕ) => cells b.1 b.2) := .first _ fun S => [readBox S]

/-- **So a set of cells is one such box at most.** -/
theorem box_one : {b : G × List (G × ℕ) | Good b.2}.InjOn fun b => cells b.1 b.2 :=
  box.unique fun b hb => by
    have e : readBox (cells b.1 b.2) = b := readBox_finds hb
    exact (Reader.first_one (by rw [e])).trans (congrArg _ e)

/-! A box of cells. The directions are found, also where they depend on each other and no two trips share a cell. -/

example : (box (G := ℤ)).read (cells 7 [(6, 2), (2, 3)]) = some (7, [(2, 6)]) := by decide +kernel
example : (box (G := ℤ)).read (cells 0 [(3, 2), (2, 2)]) = some (0, [(2, 2), (3, 2)]) := by decide +kernel
/-- Two sets that the compiler gave two forms on 2026-12-27, by how their parts were written. Each is one box. -/
example : (box (G := ℤ)).read {0, 1, 2, 3, 4, 5} = some (0, [(1, 6)]) ∧
    (box (G := ℤ)).read {0, 2, 3, 4, 5, 7} = some (0, [(2, 3), (3, 2)]) := by decide +kernel
example : (box (G := ℤ)).read {0, 1, 3} = none := by decide +kernel

end NormalForm.Core
