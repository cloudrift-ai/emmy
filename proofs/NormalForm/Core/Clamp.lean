import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.Lex
import NormalForm.Core.Nest

/-!
# A clamp of whole-number sums, read off its values

`min(s, t)` is the greatest number below two sums, and `max(s, t)` the least above them, so nothing is cut where it turns.
The function is given and its writing is read off. The sums are among those that it *follows*: the sum read off a trip and
the trips one step after it. The first writing that is right is taken, and the fewest sums come first: one, then two under
a `min`, then two under a `max`, then three as `max(low, min(sum, high))`. A side that is never reached is so not written.

On all numbers the sums of a `min` that are needed are the faces of one polyhedron, so they are one set. On a few trips a sum
may be met once, and then others pass through that value: `min(2 * i, 5)` and `min(2 * i, i + 2)` agree for `i` below 4. The
order settles it: the bound is the sum with the least multiples.
-/

namespace NormalForm.Core

open Finset

variable {n : ℕ}

/-- `max(low, min(sum, high))`, where a side may be missing. -/
structure Clamp (n : ℕ) where
  low : Option (Sum n) := none
  sum : Sum n
  high : Option (Sum n) := none

instance : Coe (Sum n) (Clamp n) := ⟨fun s => { sum := s }⟩

def Clamp.at (c : Clamp n) (x : Trip n) : ℤ :=
  let below := match c.high with
    | some t => min (c.sum.at x) (t.at x)
    | none => c.sum.at x
  match c.low with
  | some t => max (t.at x) below
  | none => below

@[simp] lemma Clamp.at_sum (s : Sum n) : (s : Clamp n).at = s.at := rfl

/-- **One nesting is enough** where the low side is not above the high one. Where it is, the two differ, and `Clamp` has the
one in which the low side wins. -/
theorem clamp_nesting {low high : ℤ} (h : low ≤ high) (s : ℤ) : min high (max s low) = max low (min s high) := by omega

/-- The multiples of a sum, the innermost loop first, and its number. -/
def Sum.code : {n : ℕ} → Sum n → List ℤ
  | 0, (c : ℤ) => [c]
  | _ + 1, (e, c) => c :: e.code

def Sum.ofCode : (n : ℕ) → List ℤ → Sum n
  | 0, k => k.headD 0
  | n + 1, k => (Sum.ofCode n k.tail, k.headD 0)

/-- `y` is `x`, or one step after it in some of the loops. -/
def near : {n : ℕ} → Trip n → Trip n → Bool
  | 0, _, _ => true
  | _ + 1, (x, i), (y, j) => near x y && (j = i || j = i + 1)

/-- The sums that `f` follows, those with the least multiples first. -/
def followed (V : Finset (Trip n)) (f : Trip n → ℤ) : List (Sum n) :=
  ((V.image fun x => (readSum n {y ∈ V | near x y} f).code).sort (· ≤ ·)).map (Sum.ofCode n)

/-- The first clamp of two sums that is `f`, or of three. It has no more than `most` sums. -/
def clampOf (most : ℕ) (V : Finset (Trip n)) (f : Trip n → ℤ) : Option (Clamp n) :=
  let sums := followed V f
  let above (W : Finset (Trip n)) := sums.filter fun s => ∀ x ∈ W, f x ≤ s.at x
  let lows := sums.filter fun s => ∀ x ∈ V, s.at x ≤ f x
  let right (c : Clamp n) : Bool := ∀ x ∈ V, c.at x = f x
  let mins (low : Option (Sum n)) (sums : List (Sum n)) := sums.reverse.flatMap fun s => sums.map fun t => (⟨low, s, t⟩ : Clamp n)
  ((mins none (above V)).find? right).or <|
    ((lows.flatMap fun l : Sum n => sums.reverse.map fun s => (⟨l, s, none⟩ : Clamp n)).find? right).or <|
      if most < 3 then none else lows.findSome? fun l : Sum n => (mins (some l) (above {x ∈ V | l.at x < f x})).find? right

/-- What is read of `f`: the sum that it is, or else a clamp of no more than `most` sums. -/
def solve (most : ℕ) (V : Finset (Trip n)) (f : Trip n → ℤ) : Clamp n :=
  let s := readSum n V f
  if 1 < most ∧ ¬ ∀ x ∈ V, s.at x = f x then (clampOf most V f).getD s else s

/-! ### Nests with such ends

-/

/-- **A `min` in an upper end cuts nothing:** its trips meet two conditions at once, so they are one convex set. A `max` in a
lower end is the same. -/
theorem inside_min (V : Finset (Trip n)) (s t u : Trip n → ℤ) :
    inside V s (fun x => min (t x) (u x)) = inside V s t ∩ inside V s u := by
  ext ⟨x, j⟩
  simp only [mem_inter, mem_inside, lt_min_iff]
  tauto

/-- For each loop its two ends. -/
def Ends : ℕ → Type
  | 0 => Unit
  | n + 1 => Ends n × Clamp n × Clamp n

def Ends.trips : {n : ℕ} → Ends n → Finset (Trip n)
  | 0, _ => {()}
  | _ + 1, (outer, s, t) => inside outer.trips s.at t.at

def readEnds (most : ℕ) : (n : ℕ) → Finset (Trip n) → Ends n
  | 0, _ => ()
  | n + 1, U => (readEnds most n (outer U), solve most (outer U) (low U), solve most (outer U) (high U))

/-- A plain sum is read as before, also where a clamp may be. -/
lemma solve_finds (most : ℕ) {V : Finset (Trip n)} {f : Trip n → ℤ} (h : Level n V) (g : Sum n) (e : ∀ x ∈ V, f x = g.at x) :
    ∀ x ∈ V, (solve most V f).at x = f x := by
  have plain : ∀ x ∈ V, (readSum n V f).at x = f x := fun x hx => readSum_finds h g e hx
  rw [solve, ite_eq_right fun no => no.2 plain]
  exact plain

lemma readEnds_finds (most : ℕ) : ∀ {n : ℕ} {U : Finset (Trip n)}, Level n U → (readEnds most n U).trips = U
  | 0, _, h => readNest_finds h
  | n + 1, U, ⟨out, rows, s, t, lo, hi⟩ => by
    rw [readEnds, Ends.trips, readEnds_finds most out]
    refine Eq.trans ?_ rows
    ext ⟨x, j⟩
    simp only [mem_inside]
    exact and_congr_right fun hx => by rw [solve_finds most out s lo x hx, solve_finds most out t hi x hx]

end NormalForm.Core
