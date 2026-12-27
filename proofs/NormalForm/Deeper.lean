import Mathlib.Algebra.Group.ForwardDiff
import NormalForm.Stairs

/-!
# Guards, and ranges that read several loops

`Stairs` is about one loop inside one other. This file says two things more. A guard on such a part gives more parts of
the same kind (`Stairs.under`). And a nest may be of any depth, where the start and the stop of each loop are a number plus
a whole multiple of every coordinate around it (`Loops`). Its ends, its count, whether two of them share a trip, and the
one nest that several can be together are computed level by level, from the innermost loop outward. `Statements` says so,
and `Levels` proves it. Nothing in the kernels or in their normal form reads this file.

One thing is asked of a nest that is not asked of a part with stairs: every trip of the outer loops has a trip inside it
(`Loops.Full`). For one outer loop the rows with a trip are a range, and the others can be cut off. For two they need not
be a nest.
-/

namespace NormalForm

open Finset fwdDiff

variable {n : ℕ}

/-! ### A guard on a part with stairs -/

/-- `i * x 0 + j * x 1 <= most`, a comparison of a whole-number sum of the two coordinates with a number. -/
structure Guard where
  i : ℤ
  j : ℤ
  most : ℤ

def Guard.Holds (g : Guard) (x : Fin 2 → ℤ) : Prop := g.i * x 0 + g.j * x 1 ≤ g.most

instance (g : Guard) (x : Fin 2 → ℤ) : Decidable (g.Holds x) := inferInstanceAs (Decidable (_ ≤ _))

namespace Stairs

/-- The part with other ends, in the rows where the line `e` is at least 1. -/
def cut (S : Stairs) (e start stop : Line) : Stairs :=
  ⟨(e.rows (S.first, S.past)).1, (e.rows (S.first, S.past)).2, start, stop⟩

/-- **The parts that a guard leaves.** A guard on `i` alone leaves some rows. One that bounds `j` is a second stop where
its multiple is 1, and a second start where it is -1. The part is then cut where the two stops, or the two starts,
cross. -/
def under (S : Stairs) (g : Guard) : List Stairs :=
  if g.j = 0 then [S.cut ⟨-g.i, g.most + 1⟩ S.start S.stop]
  else if g.j = 1 then
    let stop : Line := ⟨-g.i, g.most + 1⟩
    let below := stop.less S.stop
    [S.cut ⟨below.times, below.plus + 1⟩ S.start S.stop, S.cut (S.stop.less stop) S.start stop]
  else
    let start : Line := ⟨g.i, -g.most⟩
    let below := S.start.less start
    [S.cut ⟨below.times, below.plus + 1⟩ S.start S.stop, S.cut (start.less S.start) start S.stop]

/-- The parts that several guards leave, one guard after the other. -/
def underAll (S : Stairs) (guards : List Guard) : List Stairs :=
  guards.foldl (fun parts g => parts.flatMap (·.under g)) [S]

end Stairs

/-! ### Whole-number sums -/

/-- A number plus a whole multiple of each of `n` coordinates. -/
structure WholeSum (n : ℕ) where
  times : Fin n → ℤ
  plus : ℤ
deriving DecidableEq

def WholeSum.at (e : WholeSum n) (x : Fin n → ℤ) : ℤ := ∑ i, e.times i * x i + e.plus

namespace WholeSum

def less (e f : WholeSum n) : WholeSum n := ⟨fun i => e.times i - f.times i, e.plus - f.plus⟩

/-- The multiple of the last coordinate, and the sum without it. -/
def last (e : WholeSum (n + 1)) : ℤ := e.times (Fin.last n)
def outer (e : WholeSum (n + 1)) : WholeSum n := ⟨Fin.init e.times, e.plus⟩

/-- The sum with `f` put in for the last coordinate. -/
def put (e : WholeSum (n + 1)) (f : WholeSum n) : WholeSum n :=
  ⟨fun i => e.outer.times i + e.last * f.times i, e.plus + e.last * f.plus⟩

/-- The coordinate `i`. -/
def coordinate (i : Fin n) : WholeSum n := ⟨Pi.single i 1, 0⟩

end WholeSum

/-! ### A nest of any depth -/

/-- `n` loops, the outermost first. The start and the stop of each loop read all the loops around it. -/
inductive Loops : ℕ → Type
  | none : Loops 0
  | inside {k : ℕ} (outer : Loops k) (start stop : WholeSum k) : Loops (k + 1)

namespace Loops

def outer : Loops (n + 1) → Loops n | inside L _ _ => L
def start : Loops (n + 1) → WholeSum n | inside _ s _ => s
def stop : Loops (n + 1) → WholeSum n | inside _ _ t => t

def trips : {n : ℕ} → Loops n → Finset (Fin n → ℤ)
  | _, none => {![]}
  | _, inside L s t => withInner L.trips s.at t.at

/-- The trip `x` is one of them, by comparisons. -/
def Has : {n : ℕ} → Loops n → (Fin n → ℤ) → Prop
  | _, none, _ => True
  | _, inside L s t, x => L.Has (Fin.init x) ∧ s.at (Fin.init x) ≤ x (Fin.last _) ∧ x (Fin.last _) < t.at (Fin.init x)

instance decidableHas : {n : ℕ} → (L : Loops n) → (x : Fin n → ℤ) → Decidable (L.Has x)
  | _, none, _ => isTrue trivial
  | _, inside L _ _, x => haveI := decidableHas L (Fin.init x); inferInstanceAs (Decidable (_ ∧ _))

/-- Every loop takes at least `least` trips, at every trip of the loops around it. -/
def Long (least : ℤ) : {n : ℕ} → Loops n → Prop
  | _, none => True
  | _, inside L s t => L.Long least ∧ ∀ x ∈ L.trips, s.at x + least ≤ t.at x

/-- No start is past its stop. -/
def NeverCross (L : Loops n) : Prop := L.Long 0

/-- Every trip of the outer loops has a trip inside it. -/
def Full (L : Loops n) : Prop := L.Long 1

/-- The nest whose trips are a box. -/
def box : {n : ℕ} → (lo hi : Fin n → ℤ) → Loops n
  | 0, _, _ => none
  | _ + 1, lo, hi => inside (box (Fin.init lo) (Fin.init hi)) ⟨0, lo (Fin.last _)⟩ ⟨0, hi (Fin.last _)⟩

/-- **The trip where a whole-number sum is greatest.** The innermost coordinate is at one end of its range, and the sign
of its multiple says which. That end is a sum of the outer coordinates, so it is put in, and the outer loops are next. -/
def far : {n : ℕ} → Loops n → WholeSum n → Fin n → ℤ
  | _, none, _ => ![]
  | _, inside L s t, g =>
      let e := if 0 ≤ g.last then ⟨t.times, t.plus - 1⟩ else s
      let x := L.far (g.put e)
      Fin.snoc x (e.at x)

/-! ### The count -/

/-- The sum of `f` over the trips, for an `f` that is a polynomial of degree below `degree`. A loop of any length is
summed from the differences of `f` at its first few trips. -/
def sumOver : {n : ℕ} → Loops n → (degree : ℕ) → ((Fin n → ℤ) → ℤ) → ℤ
  | _, none, _, f => f ![]
  | _, inside L s t, degree, f => L.sumOver (degree + 1) fun x => ∑ k ∈ range degree,
      ((t.at x - s.at x).toNat.descFactorial (k + 1) / (k + 1).factorial : ℕ) *
        Δ_[1]^[k] (fun j => f (Fin.snoc x j)) (s.at x)

/-- **The count,** as a formula: the sum of 1. -/
def count (L : Loops n) : ℤ := L.sumOver 1 fun _ => 1

/-- The two innermost loops at a trip of the others, as a part with stairs. -/
def slice : Loops (n + 2) → (Fin n → ℤ) → Stairs
  | inside (inside _ s t) u v, x => ⟨s.at x, t.at x, ⟨u.last, u.outer.at x⟩, ⟨v.last, v.outer.at x⟩⟩

/-! ### Two nests that share a trip -/

/-- The ranges of the outermost loop, and all ranges as sums that are at least 1. -/
def outermost : {n : ℕ} → Loops (n + 1) → ℤ × ℤ
  | 0, inside _ s t => (s.plus, t.plus)
  | _ + 1, inside L _ _ => L.outermost

def ranges : {n : ℕ} → Loops n → List (WholeSum n)
  | _, none => []
  | _, inside L s t => ⟨Fin.snoc (fun i => -s.times i) 1, 1 - s.plus⟩ :: ⟨Fin.snoc t.times (-1), t.plus⟩ ::
      L.ranges.map fun e => ⟨Fin.snoc e.times 0, e.plus⟩

/-- The innermost coordinate taken out of sums that are at least 1. A sum that does not read it stays, and one where it
has the multiple 1 is added to each where it has the multiple -1. -/
def without (sums : List (WholeSum (n + 1))) : List (WholeSum n) :=
  (sums.filter (·.last = 0)).map WholeSum.outer ++ (sums.filter (·.last = 1)).flatMap fun e =>
    (sums.filter (·.last = -1)).map fun f => ⟨fun i => e.outer.times i + f.outer.times i, e.plus + f.plus - 1⟩

/-- Every coordinate but the outermost has the multiples 0, 1 and -1 when it is taken out. -/
def Plain : (n : ℕ) → List (WholeSum (n + 1)) → Prop
  | 0, _ => True
  | n + 1, sums => (∀ e ∈ sums, e.last = 0 ∨ e.last = 1 ∨ e.last = -1) ∧ Plain n (without sums)

/-- All sums are at least 1 somewhere, with the outermost coordinate in the range `r`. The last coordinate that is left is
decided by its rows. -/
def Somewhere (r : ℤ × ℤ) : (n : ℕ) → List (WholeSum (n + 1)) → Prop
  | 0, sums =>
      let rows := sums.foldl (fun r e => (Line.mk e.last e.plus).rows r) r
      rows.1 < rows.2
  | n + 1, sums => Somewhere r n (without sums)

/-- **Two nests share a trip,** with none listed. Where this is false they share none. Where it is true they share one if
`Plain` holds. -/
def Meets (L M : Loops (n + 1)) : Prop := Somewhere L.outermost n (L.ranges ++ M.ranges)

/-! ### What several nests are together -/

/-- **The whole-number sum that `f` is on the trips,** from its values at two trips for each loop. The multiple of the
innermost coordinate is read at the longest range, and is 0 where no range has two trips. -/
def fit : {n : ℕ} → Loops n → ((Fin n → ℤ) → ℤ) → WholeSum n
  | _, none, f => ⟨![], f ![]⟩
  | _, inside L s t, f =>
      let x := L.far (t.less s)
      let b := if s.at x + 1 < t.at x then f (Fin.snoc x (s.at x + 1)) - f (Fin.snoc x (s.at x)) else 0
      let rest := L.fit fun y => f (Fin.snoc y (s.at y)) - b * s.at y
      ⟨Fin.snoc rest.times b, rest.plus⟩

/-- The least start and the greatest stop that a part has at the trip `x` of the outer loops, and 0 where none has it. -/
def leastStart (parts : List (Loops (n + 1))) (x : Fin n → ℤ) : ℤ :=
  (((parts.filter (·.outer.Has x)).map (·.start.at x)).min?).getD 0
def greatestStop (parts : List (Loops (n + 1))) (x : Fin n → ℤ) : ℤ :=
  (((parts.filter (·.outer.Has x)).map (·.stop.at x)).max?).getD 0

/-- **The one nest that several can be together.** Its outer loops are the one nest that the outer loops of the parts can
be, and its start and its stop are the sums that the least start and the greatest stop are there. -/
def around : {n : ℕ} → List (Loops n) → Loops n
  | 0, _ => none
  | _ + 1, parts =>
      let W := around (parts.map outer)
      inside W (W.fit (leastStart parts)) (W.fit (greatestStop parts))

/-- Every range of the first nest is inside that of the second, read where it sticks out most. -/
def Within : {n : ℕ} → Loops n → Loops n → Prop
  | _, none, none => True
  | _, inside L s t, inside M u v => L.Within M ∧ (u.less s).at (L.far (u.less s)) ≤ 0 ∧
      (t.less v).at (L.far (t.less v)) ≤ 0

/-- **The rule,** for parts of which no two share a trip. The one nest is full and holds every part, and it has as many
trips as they have together. -/
def Fill (parts : List (Loops n)) : Prop :=
  (around parts).Full ∧ (∀ P ∈ parts, P.Within (around parts)) ∧ (parts.map count).sum = (around parts).count

end Loops

/-- The part with stairs as a nest of two loops, without the rows that have no trip. -/
def Stairs.nest (S : Stairs) : Loops 2 :=
  .inside (.inside .none ⟨![], S.rows.1⟩ ⟨![], S.rows.2⟩) ⟨![S.start.times], S.start.plus⟩ ⟨![S.stop.times], S.stop.plus⟩

end NormalForm
