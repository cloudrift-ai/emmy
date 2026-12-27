import Mathlib.LinearAlgebra.LinearIndependent.Basic
import Mathlib.Tactic.IntervalCases
import NormalForm.Core.Box
import NormalForm.Core.Nest
import NormalForm.Core.Values

/-!
# A size that is a name

A kernel with a size `N` says one set for each `N` from 1 on. Two such kernels are one computation when they say the same
at every size. **The guess looks at large sizes, and the check at every size.** The guess is the description with `N` in
it that a reader gives from some size on. It is the form where it is right at every size from 1 on, and else there is
none. So no least size is a part of a form.
-/

namespace NormalForm.Core

open Finset

section Every

variable {M D E : Type} {mean : D → M}

/-- The reader for all sizes. `at_ e N` is the description `e` with the size `N` put in. -/
noncomputable def everySize (r : Reader mean) (at_ : E → ℕ+ → D) : Reader fun e N => mean (at_ e N) where
  read x := open Classical in
    if h : ∃ e, (∃ n, ∀ N ≥ n, r.read (x N) = some (at_ e N)) ∧ ∀ N, mean (at_ e N) = x N then some h.choose else none
  sound {x d} h := by
    split at h
    · next h' => exact Option.some_inj.1 h ▸ funext h'.choose_spec.2
    · cases h

/-- **A description is read back at every size** where the reader gives it from some size on, and no two descriptions are
the same from some size on. Below that size the reader of one size may give another. -/
theorem everySize_finds {r : Reader mean} {at_ : E → ℕ+ → D} {e : E}
    (large : ∃ n, ∀ N ≥ n, r.read (mean (at_ e N)) = some (at_ e N))
    (one : ∀ e', (∃ n, ∀ N ≥ n, at_ e' N = at_ e N) → e' = e) :
    (everySize r at_).read (fun N => mean (at_ e N)) = some e := by
  have h : ∃ e', (∃ n, ∀ N ≥ n, r.read (mean (at_ e N)) = some (at_ e' N)) ∧ ∀ N, mean (at_ e' N) = mean (at_ e N) :=
    ⟨e, large, fun _ => rfl⟩
  refine (dite_eq_left h).trans (congrArg some (one _ ?_))
  obtain ⟨⟨m, hm⟩, _⟩ := h.choose_spec
  obtain ⟨n, hn⟩ := large
  exact ⟨max m n, fun N hN => Option.some_inj.1
    ((hm N (le_of_max_le_left hN)).symm.trans (hn N (le_of_max_le_right hN)))⟩

end Every

/-! ### A box -/

section Box

variable {G : Type} [AddCommGroup G] [LinearOrder G] [IsOrderedAddMonoid G] {c v : G} {sides : List (G × ℕ)}

omit [IsOrderedAddMonoid G] in
lemma cells_sum : ∀ {sides : List (G × ℕ)} {p : G}, p ∈ cells 0 sides →
    ∃ a : Fin sides.length → ℤ, p = ∑ i, a i • sides[i].1
  | [], p, h => ⟨fun _ => 0, by simpa [cells] using h⟩
  | (v, n) :: sides, p, h => by
    obtain ⟨b, _, h⟩ := mem_cells.1 h
    obtain ⟨a, h⟩ := cells_sum h
    exact ⟨Fin.cons (b : ℤ) a, by rw [sub_eq_iff_eq_add'.1 h]; simp [Fin.sum_univ_succ]⟩

omit [IsOrderedAddMonoid G] in
/-- **Independent directions are one box at every size from 2 on.** The extents and the corner may be any functions of
the size. -/
theorem good_of_independent : ∀ {sides : List (G × ℕ)}, LinearIndependent ℤ (fun i : Fin sides.length => sides[i].1) →
    (∀ s ∈ sides, 0 < s.1 ∧ 2 ≤ s.2) → sides.Pairwise (·.1 < ·.1) → Good sides
  | [], _, _, _ => trivial
  | (v, n) :: sides, free, ok, rising => by
    obtain ⟨before, rising⟩ := List.pairwise_cons.1 rising
    refine ⟨(ok _ List.mem_cons_self).1, (ok _ List.mem_cons_self).2, before, fun p hp k hq => ?_,
      good_of_independent (free.comp Fin.succ (Fin.succ_injective _)) (fun s hs => ok s (List.mem_cons_of_mem _ hs))
        rising⟩
    obtain ⟨a, rfl⟩ := cells_sum hp
    obtain ⟨b, hb⟩ := cells_sum hq
    refine Fintype.linearIndependent_iff.1 free (Fin.cons k fun i => a i - b i) ?_ 0
    refine (Fin.sum_univ_succ _).trans ?_
    change k • v + ∑ i : Fin sides.length, (a i - b i) • sides[i].1 = 0
    simp only [sub_smul, Finset.sum_sub_distrib, ← hb]
    abel

lemma box_finds (h : Good sides) : box.read (cells c sides) = some (c, sides) := by
  have := readBox_finds (c := c) h
  simpa [box, this] using Reader.first_one (mean := fun b : G × List (G × ℕ) => cells b.1 b.2)
    (guess := readBox) (x := cells c sides) (by simp [this])

end Box

/-- **Dependent directions turn with the size.** `n` cells in a row and `n` more from 10 on are two rows up to size 4, are
missed from 5 to 9, and are one row from 10 on. So the least size is not always 2, and it is read off the set. -/
example (n : ℕ) :
    (2 ≤ n → n < 5 → box.read (cells (0 : ℤ) [(1, n), (10, 2)]) = some (0, [(1, n), (10, 2)])) ∧
    (5 ≤ n → n < 10 → box.read (cells (0 : ℤ) [(1, n), (10, 2)]) = none) ∧
    (10 ≤ n → box.read (cells (0 : ℤ) [(1, n), (10, 2)]) = some (0, [(1, n + 10)])) := by
  refine ⟨fun h h' => ?_, fun h h' => ?_, fun h => ?_⟩
  · interval_cases n <;> decide +kernel
  · interval_cases n <;> decide +kernel
  · have one (p : ℤ) : p ∈ cells (0 : ℤ) [(1, n), (10, 2)] ↔ p ∈ cells (0 : ℤ) [(1, n + 10)] := by
      have single (q : ℤ) : q ∈ cells (0 : ℤ) [] ↔ q = 0 := mem_singleton
      simp only [mem_cells, single, smul_eq_mul]
      constructor
      · rintro ⟨a, ha, b, hb, h⟩
        exact ⟨p.toNat, by omega, by omega⟩
      · rintro ⟨a, ha, h⟩
        by_cases a < 10
        · exact ⟨a, by omega, 0, by omega, by omega⟩
        · exact ⟨a - 10, by omega, 1, by omega, by omega⟩
    rw [Finset.ext one]
    exact box_finds ⟨one_pos, by omega, by simp, by simp [cells], trivial⟩

/-! ### A nest -/

/-- Each loop has two trips next to each other somewhere. -/
def Wide : (n : ℕ) → Finset (Trip n) → Prop
  | 0, U => U.Nonempty
  | n + 1, U => Wide n (outer U) ∧ ∃ x j, (x, j) ∈ U ∧ (x, j + 1) ∈ U

lemma sum_unique : ∀ {n : ℕ} {U : Finset (Trip n)} {g h : Sum n}, Wide n U → (U : Set (Trip n)).EqOn g.at h.at → g = h
  | 0, _, _, _, ⟨x, hx⟩, e => e hx
  | n + 1, U, (g, a), (h, b), ⟨wide, x, j, h1, h2⟩, e => by
    have e1 : g.at x + a * j = h.at x + b * j := e h1
    have e2 : g.at x + a * (j + 1) = h.at x + b * (j + 1) := e h2
    obtain rfl : a = b := by linear_combination e2 - e1
    refine Prod.ext (sum_unique wide fun y hy => ?_) rfl
    obtain ⟨i, hi⟩ := mem_outer.1 hy
    exact add_right_cancel (e (mem_row.1 hi) : g.at y + a * i = h.at y + a * i)

/-- The loops around each loop are wide, and it takes a trip at each trip of them. -/
def Seen : {n : ℕ} → Nest n → Prop
  | 0, _ => True
  | _ + 1, (W, s, t) => Seen W ∧ Wide _ W.trips ∧ ∀ x ∈ W.trips, s.at x < t.at x

/-- **A nest is read back as it stands** at every size where each loop around another has two trips and no range is
empty. So with a size in the ends the answer has the size in the same places. -/
theorem nest_seen : ∀ {n : ℕ} {W : Nest n}, Seen W → Level n W.trips ∧ readNest n W.trips = W
  | 0, _, _ => ⟨⟨(), mem_singleton_self _⟩, rfl⟩
  | n + 1, (W, s, t), ⟨seen, wide, full⟩ => by
    obtain ⟨level, same⟩ := nest_seen seen
    obtain ⟨rows, out, ends⟩ := inside_rows W.trips s.at t.at
    rw [filter_true_of_mem full] at out
    have lo : (W.trips : Set (Trip n)).EqOn (low (inside W.trips s.at t.at)) s.at := fun x hx =>
      (ends x (by rw [out]; exact hx)).1
    have hi : (W.trips : Set (Trip n)).EqOn (high (inside W.trips s.at t.at)) t.at := fun x hx =>
      (ends x (by rw [out]; exact hx)).2
    have level' : Level (n + 1) (inside W.trips s.at t.at) :=
      ⟨out.symm ▸ level, rows, s, t, out.symm ▸ lo, out.symm ▸ hi⟩
    refine ⟨level', ?_⟩
    change (readNest n (outer (inside W.trips s.at t.at)), readSum n (outer (inside W.trips s.at t.at)) _,
      readSum n (outer (inside W.trips s.at t.at)) _) = _
    rw [out, same]
    exact Prod.ext rfl (Prod.ext (sum_unique wide fun x hx => (readSum_finds level s lo hx).trans (lo hx))
      (sum_unique wide fun x hx => (readSum_finds level t hi hx).trans (hi hx)))

/-- `for i in 0..N: for j in i..N`. -/
def corner (N : ℕ) : Nest 2 := (((), (0 : ℤ), (N : ℤ)), ((0 : ℤ), 1), ((N : ℤ), 0))

lemma mem_one {s t i : ℤ} : (((), i) : Trip 1) ∈ Nest.trips (n := 1) ((), s, t) ↔ s ≤ i ∧ i < t :=
  mem_inside.trans (and_iff_right (mem_singleton_self _))

lemma seen_two {past : ℤ} {s t : Sum 1} (h : 2 ≤ past) (some : ∀ i, 0 ≤ i → i < past → s.at ((), i) < t.at ((), i)) :
    Seen (n := 2) (((), (0 : ℤ), past), s, t) := by
  exact ⟨⟨trivial, ⟨(), mem_singleton_self _⟩, fun _ _ => by simp only [Sum.at]; omega⟩,
    ⟨⟨(), mem_outer.2 ⟨0, mem_row.2 (mem_one.2 (by omega))⟩⟩, (), 0, mem_one.2 (by omega), mem_one.2 (by omega)⟩,
    fun ⟨(), i⟩ hi => some i (mem_one.1 hi).1 (mem_one.1 hi).2⟩

/-- **The triangle is one description from size 2 on.** -/
example {N : ℕ} (h : 2 ≤ N) : (nest 2).read (corner N).trips = some (corner N) := by
  have seen : Seen (corner N) := seen_two (by omega) fun i h0 h1 => by simp only [Sum.at]; omega
  exact (nest_finds (nest_seen seen).1).trans (congrArg some (nest_seen seen).2)

/-- At size 1 it is another one: the inner loop is read as `0..1`. At size 0 there is no nest. -/
example : ((nest 2).read (corner 1).trips = some (((), (0 : ℤ), (1 : ℤ)), ((0 : ℤ), 0), ((1 : ℤ), 0))) ∧
    (corner 0).trips = ∅ := by
  constructor
  · change (nest 2).read (corner 1).trips = some (α := Nest 2) _
    decide +kernel
  · decide +kernel

/-- `for i in 0..N + a: for j in i..N + b`, for every `N`. -/
def corners (e : ℤ × ℤ) (N : ℕ+) : Nest 2 := (((), (0 : ℤ), (N : ℤ) + e.1), ((0 : ℤ), 1), ((N : ℤ) + e.2, 0))

/-- **So the triangle has one form at every size.** That the reader of one size gives another at size 1 does not matter:
the form is right there too. -/
example : (everySize (nest 2) corners).read (fun N => (corners (0, 0) N).trips) = some (0, 0) := by
  refine everySize_finds (r := nest 2) ⟨2, fun N hN => ?_⟩ fun e ⟨n, h⟩ => ?_
  · have hN : 2 ≤ (N : ℕ) := hN
    have seen : Seen (corners (0, 0) N) := seen_two (by simpa using mod_cast hN) fun i h0 h1 => by
      simp only [Sum.at] at *; omega
    exact (nest_finds (nest_seen seen).1).trans (congrArg some (nest_seen seen).2)
  · have h := h n le_rfl
    exact Prod.ext (add_left_cancel (congrArg (·.1.2.2) h)) (add_left_cancel (congrArg (·.2.2.1) h))

/-- **An end need not be a sum of the size.** `for i in 0..N: for j in i..N - i` has rows for `i` below half of `N`. From
size 3 on it is one description, and the size stands in it under a quotient. -/
def half (N : ℕ) : Nest 2 := (((), (0 : ℤ), ((N + 1) / 2 : ℤ)), ((0 : ℤ), 1), ((N : ℤ), -1))

example {N : ℕ} (h : 3 ≤ N) :
    (nest 2).read (Nest.trips (n := 2) (((), (0 : ℤ), (N : ℤ)), ((0 : ℤ), 1), ((N : ℤ), -1))) = some (half N) := by
  have seen : Seen (half N) := seen_two (by omega) fun i h0 h1 => by simp only [Sum.at]; omega
  have same : Nest.trips (n := 2) (((), (0 : ℤ), (N : ℤ)), ((0 : ℤ), 1), ((N : ℤ), -1)) = (half N).trips := by
    ext ⟨⟨⟨⟩, i⟩, j⟩
    refine mem_inside.trans (((and_congr_left' mem_one).trans ?_).trans
      ((and_congr_left' mem_one).symm.trans mem_inside.symm))
    simp only [Sum.at]
    omega
  rw [same]
  exact (nest_finds (nest_seen seen).1).trans (congrArg some (nest_seen seen).2)

/-! ### A function on `0..N` -/

/-- The values of `f` on `0..N`. -/
def upTo (f : ℕ → ℤ) (N : ℕ) : List ℤ := (List.range N).map f

/-- `x % 4` settles at size 11 and `min(x, 3)` at size 6. Below, a shorter table or one with another period says the same
values. That a function which repeats always settles is `range_settles`. -/
example : (∀ N ∈ Finset.Icc 11 24, table.read (upTo (fun x => (x % 4 : ℕ)) N) =
      some ⟨N, 0, 4, [0, 1, 2, 3, 0, 1, 2, 3]⟩) ∧
    table.read (upTo (fun x => (x % 4 : ℕ)) 10) = some ⟨10, 2, 3, [0, 1, 2, 3, 0, 1, 2, 3]⟩ ∧
    (∀ N ∈ Finset.Icc 6 24, table.read (upTo (fun x => (min x 3 : ℕ)) N) = some ⟨N, 3, 1, [0, 1, 2, 3, 3]⟩) ∧
    table.read (upTo (fun x => (min x 3 : ℕ)) 4) = some ⟨4, 0, 1, [0, 1]⟩ := by decide +kernel

end NormalForm.Core
