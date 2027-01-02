import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Finset.Prod
import Mathlib.Data.Int.Interval
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import NormalForm.Core.Reader

/-!
# A nest read off its set of trips

A trip of `n + 1` loops is a trip of the outer `n` and a number. Of a set of trips one reads three things: its outer
trips, and at each of them the least number and the one past the greatest. A set with no gap in a row is fixed by these
(`rows_fix`). So a nest is read one loop at a time, from the inside out, and the ends of each loop are functions on the
trips of the loops around it. The functions are read too, here as whole-number sums.

A set of trips has no empty row and no loop that takes no trip. Those are ways to write a nest, and nothing here asks for
their absence.
-/

namespace NormalForm.Core

open Finset

section Rows

variable {α : Type} [DecidableEq α]

/-- The outer trips. -/
def outer (U : Finset (α × ℤ)) : Finset α := U.image Prod.fst

/-- The numbers of the innermost loop at the outer trip `x`. -/
def row (U : Finset (α × ℤ)) (x : α) : Finset ℤ := {p ∈ U | p.1 = x}.image Prod.snd

/-- The least number of the row, and one past the greatest. Of an empty row both are 0. -/
def low (U : Finset (α × ℤ)) (x : α) : ℤ := if h : (row U x).Nonempty then (row U x).min' h else 0
def high (U : Finset (α × ℤ)) (x : α) : ℤ := if h : (row U x).Nonempty then (row U x).max' h + 1 else 0

/-- One loop inside the trips `V`, with its two ends. -/
def inside (V : Finset α) (s t : α → ℤ) : Finset (α × ℤ) := V.biUnion fun x => (Ico (s x) (t x)).image (Prod.mk x)

/-- No row has a gap. -/
def Rows (U : Finset (α × ℤ)) : Prop := inside (outer U) (low U) (high U) = U

lemma mem_row {U : Finset (α × ℤ)} {x : α} {j : ℤ} : j ∈ row U x ↔ (x, j) ∈ U := by simp [row]
lemma mem_outer {U : Finset (α × ℤ)} {x : α} : x ∈ outer U ↔ (row U x).Nonempty := by
  simp [outer, Finset.Nonempty, mem_row]
lemma mem_inside {V : Finset α} {s t : α → ℤ} {x : α} {j : ℤ} : (x, j) ∈ inside V s t ↔ x ∈ V ∧ s x ≤ j ∧ j < t x := by
  simp [inside]

/-- **A set whose rows have no gap is its outer trips and the two ends,** and nothing else. -/
theorem rows_fix {U V : Finset (α × ℤ)} (hU : Rows U) (hV : Rows V) :
    U = V ↔ outer U = outer V ∧ (outer U : Set α).EqOn (low U) (low V) ∧ (outer U : Set α).EqOn (high U) (high V) := by
  refine ⟨fun h => h ▸ ⟨rfl, fun _ _ => rfl, fun _ _ => rfl⟩, fun ⟨out, lo, hi⟩ => ?_⟩
  rw [← hU, ← hV, ← out]
  ext ⟨x, j⟩
  simp only [mem_inside]
  exact and_congr_right fun hx => by rw [lo hx, hi hx]

/-- **Every loop inside other loops is such a set,** also where some of its rows are empty. The ends that are read are the
ones it is written with, at each trip that has a row. -/
theorem inside_rows (V : Finset α) (s t : α → ℤ) :
    Rows (inside V s t) ∧ outer (inside V s t) = {x ∈ V | s x < t x} ∧
      ∀ x ∈ outer (inside V s t), low (inside V s t) x = s x ∧ high (inside V s t) x = t x := by
  have at_ {x} (hx : x ∈ V) : row (inside V s t) x = Ico (s x) (t x) := by ext; simp [mem_row, mem_inside, hx]
  have out : outer (inside V s t) = {x ∈ V | s x < t x} := by
    ext x
    by_cases hx : x ∈ V
    · simp [mem_outer, at_ hx, hx]
    · simp [mem_outer, hx, Finset.Nonempty, mem_row, mem_inside]
  have ends x (hx : x ∈ outer (inside V s t)) : low (inside V s t) x = s x ∧ high (inside V s t) x = t x := by
    have ⟨hV, lt⟩ := mem_filter.1 (out ▸ hx)
    have some := mem_outer.1 hx
    have e := at_ hV
    simp only [low, high, some, dite_true]
    constructor
    · exact (IsLeast.unique (isLeast_min' _ some) (by rw [e]; exact ⟨by simpa, fun y hy => (mem_Ico.1 hy).1⟩))
    · have := (isGreatest_max' _ some).unique (b := t x - 1)
        (by rw [e]; exact ⟨by simp; omega, fun y hy => by have := (mem_Ico.1 hy).2; omega⟩)
      omega
  refine ⟨?_, out, ends⟩
  ext ⟨x, j⟩
  rw [mem_inside]
  constructor
  · rintro ⟨hx, h⟩
    rw [(ends x hx).1, (ends x hx).2] at h
    exact mem_inside.2 ⟨(mem_filter.1 (out ▸ hx)).1, h⟩
  · intro h
    have hx : x ∈ outer (inside V s t) := mem_outer.2 ⟨j, mem_row.2 h⟩
    exact ⟨hx, by rw [(ends x hx).1, (ends x hx).2]; exact (mem_inside.1 h).2⟩

/-- What one step of the innermost loop adds to `f`, where some row has two trips. It is the least such step, so that it
is read off the set. -/
def step (U : Finset (α × ℤ)) (f : α × ℤ → ℤ) : ℤ :=
  let steps := {p ∈ U | (p.1, p.2 + 1) ∈ U}
  if h : steps.Nonempty then steps.inf' h fun p => f (p.1, p.2 + 1) - f p else 0

lemma low_mem {U : Finset (α × ℤ)} {x : α} (hx : x ∈ outer U) : (x, low U x) ∈ U := by
  have some := mem_outer.1 hx
  rw [low, dite_eq_left some]
  exact mem_row.1 (min'_mem _ some)

/-- Where `f` adds a multiple of the innermost loop, that multiple is the step, or no row has two trips. -/
lemma step_or_one {U : Finset (α × ℤ)} (rows : Rows U) {f : α × ℤ → ℤ} {g : α → ℤ} {a : ℤ}
    (h : ∀ x j, (x, j) ∈ U → f (x, j) = g x + a * j) {x : α} {j : ℤ} (hp : (x, j) ∈ U) :
    (a - step U f) * (j - low U x) = 0 := by
  by_cases two : ({p ∈ U | (p.1, p.2 + 1) ∈ U}).Nonempty
  · have : step U f = a := by
      unfold step
      rw [dite_eq_left two]
      refine (inf'_congr two rfl fun p hp => ?_).trans (inf'_const two a)
      have ⟨h1, h2⟩ := mem_filter.1 hp
      rw [h _ _ h1, h _ _ h2]
      ring
    simp [this]
  · refine mul_eq_zero_of_right _ (sub_eq_zero.2 (by_contra fun ne => two ⟨(x, low U x), ?_⟩))
    have hx : x ∈ outer U := mem_outer.2 ⟨j, mem_row.2 hp⟩
    have at_ (i) : (x, i) ∈ U ↔ x ∈ outer U ∧ low U x ≤ i ∧ i < high U x := by rw [← mem_inside, rows]
    have := (at_ j).1 hp
    exact mem_filter.2 ⟨low_mem hx, (at_ _).2 ⟨hx, by omega, by omega⟩⟩

end Rows

/-! ### Trips of several loops, and whole-number sums of them -/

/-- A trip of `n` loops, the innermost last. -/
def Trip : ℕ → Type
  | 0 => Unit
  | n + 1 => Trip n × ℤ

instance : ∀ n, DecidableEq (Trip n)
  | 0 => inferInstanceAs (DecidableEq Unit)
  | n + 1 => haveI := instDecidableEqTrip n; inferInstanceAs (DecidableEq (Trip n × ℤ))

/-- A whole-number sum of the loops: a multiple for each, and a number. -/
def Sum : ℕ → Type
  | 0 => ℤ
  | n + 1 => Sum n × ℤ

def Sum.at : {n : ℕ} → Sum n → Trip n → ℤ
  | 0, c, _ => c
  | _ + 1, (e, c), (x, j) => e.at x + c * j

instance : ∀ n, DecidableEq (Sum n)
  | 0 => inferInstanceAs (DecidableEq ℤ)
  | n + 1 => haveI := instDecidableEqSum n; inferInstanceAs (DecidableEq (Sum n × ℤ))

/-- The sum that `f` is on the trips `U`, if it is one. Where no row has two trips, the innermost loop is a function of
the others, and the sum does not read it. -/
def readSum : (n : ℕ) → Finset (Trip n) → (Trip n → ℤ) → Sum n
  | 0, _, f => f ()
  | n + 1, U, f =>
    let a := step U f
    (readSum n (outer U) fun x => let least := low U x; f (x, least) - a * least, a)

/-! ### The nest -/

/-- A nest: for each loop its two ends, as sums of the loops around it. -/
def Nest : ℕ → Type
  | 0 => Unit
  | n + 1 => Nest n × Sum n × Sum n

instance : ∀ n, DecidableEq (Nest n)
  | 0 => inferInstanceAs (DecidableEq Unit)
  | n + 1 => haveI := instDecidableEqNest n; inferInstanceAs (DecidableEq (Nest n × Sum n × Sum n))

def Nest.trips : {n : ℕ} → Nest n → Finset (Trip n)
  | 0, _ => {()}
  | _ + 1, (outer, s, t) => inside outer.trips s.at t.at

/-- **The nest, from the inside out.** -/
def readNest : (n : ℕ) → Finset (Trip n) → Nest n
  | 0, _ => ()
  | n + 1, U => (readNest n (outer U), readSum n (outer U) (low U), readSum n (outer U) (high U))

/-- What a set of trips needs to be read, one loop at a time: no gap in a row, and ends that are sums. -/
def Level : (n : ℕ) → Finset (Trip n) → Prop
  | 0, U => U.Nonempty
  | n + 1, U => Level n (outer U) ∧ Rows U ∧
      ∃ s t : Sum n, (outer U : Set (Trip n)).EqOn (low U) s.at ∧ (outer U : Set (Trip n)).EqOn (high U) t.at

lemma Sum.add_mul : ∀ {n : ℕ} (e s : Sum n) (c : ℤ), ∃ g : Sum n, ∀ x, g.at x = e.at x + c * s.at x
  | 0, (e : ℤ), (s : ℤ), c => ⟨(e + c * s : ℤ), fun _ => rfl⟩
  | n + 1, (e, a), (s, b), c => by
    obtain ⟨g, hg⟩ := Sum.add_mul e s c
    exact ⟨(g, a + c * b), fun (x, j) => by simp only [Sum.at, hg]; ring⟩

/-- A sum on such a set is read as a sum with the same values there. -/
theorem readSum_finds : ∀ {n : ℕ} {U : Finset (Trip n)} {f : Trip n → ℤ}, Level n U → ∀ g : Sum n,
    (U : Set (Trip n)).EqOn f g.at → (U : Set (Trip n)).EqOn (readSum n U f).at f
  | 0, _, _, _, _, _ => fun _ _ => rfl
  | n + 1, U, f, ⟨out, rows, s, _, lo, _⟩, (g, a), h => by
    obtain ⟨g', hg'⟩ := Sum.add_mul g s (a - step U f)
    have h (x : Trip n) (j : ℤ) (hp : (x, j) ∈ U) : f (x, j) = g.at x + a * j := h hp
    have ih := readSum_finds out g' (f := fun x => f (x, low U x) - step U f * low U x) fun x hx => by
      have := h _ _ (low_mem hx)
      have := lo hx
      simp only [hg', ← this, h _ _ (low_mem hx)]
      ring
    rintro ⟨x, j⟩ hp
    have hx : x ∈ outer U := mem_outer.2 ⟨j, mem_row.2 hp⟩
    have := step_or_one rows h hp
    change (readSum n (outer U) _).at x + step U f * j = _
    rw [ih hx, h _ _ hp]
    dsimp only
    rw [h _ _ (low_mem hx)]
    linear_combination -this

/-- **The reader finds a nest whenever the set has the shape.** The shape is asked of the set, so no way of writing a nest
is left out for a loop that takes no trip or a range that is empty at some trips. -/
theorem readNest_finds : ∀ {n : ℕ} {U : Finset (Trip n)}, Level n U → (readNest n U).trips = U
  | 0, U, h => by
    obtain ⟨⟨⟩, h⟩ := h
    exact (Finset.eq_singleton_iff_unique_mem.2 ⟨h, fun _ _ => rfl⟩).symm
  | n + 1, U, ⟨out, rows, s, t, lo, hi⟩ => by
    rw [readNest, Nest.trips, readNest_finds out]
    refine Eq.trans ?_ rows
    ext ⟨x, j⟩
    simp only [mem_inside]
    exact and_congr_right fun hx => by rw [readSum_finds out s lo hx, readSum_finds out t hi hx]

/-- The nest of a set of trips. -/
def nest (n : ℕ) : Reader (Nest.trips (n := n)) := .first _ fun U => [readNest n U]

theorem nest_finds {n : ℕ} {U : Finset (Trip n)} (h : Level n U) : (nest n).read U = some (readNest n U) :=
  Reader.first_one (readNest_finds h)

/-! A nest. `for i in 0..5: for j in i..3` has two empty rows, and is read as the triangle it is. -/

private def triangle (past : ℤ) : Nest 2 := (((), (0 : ℤ), past), ((0 : ℤ), 1), ((3 : ℤ), 0))

example : (nest 2).read (triangle 5).trips = some (triangle 3) := by decide +kernel

/-- **Where it breaks.** `for i in 0..6: for j in (i + 1) / 2 ..= i / 2` has a row for even `i` alone. Its rows have no
gap, and its outer trips do. So with quotients as ends a guard still may leave no nest. -/
example : let U := inside (Finset.Ico (0 : ℤ) 6) (fun i => (i + 1) / 2) fun i => i / 2 + 1
    outer U = {0, 2, 4} := by decide +kernel

end NormalForm.Core
