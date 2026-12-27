import NormalForm.Deeper

/-!
# A nest with empty ranges, cut into full nests

A kernel may write a nest in which some range is empty at some trip of the loops around it, as `j in 0..i` at `i = 0`. The
rule of `Deeper` asks for full nests. This file cuts such a nest into full ones, and puts the cut ahead of the rule.

A guard is written as a whole-number sum that is at least 1: `s <= c` is `1 <= c + 1 - s`. A guard on a nest is a second
start or a second stop for the innermost loop it reads. Which of the two counts is a guard on the loops around that one, so
the nest is cut one loop further out, and so on (`Loops.keep`). That a range has a trip is such a guard as well: `1 <= stop -
start`. This gives the full parts (`Loops.cut`). The last part says so, and `FullParts` proves it. Nothing in the kernels or in
their normal form reads this file.
-/

namespace NormalForm

variable {n : ℕ}

namespace WholeSum

def add (e f : WholeSum n) : WholeSum n := ⟨fun i => e.times i + f.times i, e.plus + f.plus⟩

/-- `1 - e`, which is at least 1 exactly where `e` is not. -/
def opposite (e : WholeSum n) : WholeSum n := ⟨fun i => -e.times i, 1 - e.plus⟩

end WholeSum

namespace Loops

/-- **The innermost loop under a guard:** what is left to ask of the loops around it, and the start and the stop it has
there. A guard with the multiple 1 is the second start `1 - e.outer`. One with -1 is the second stop `e.outer`. -/
def narrowed (start stop : WholeSum n) (e : WholeSum (n + 1)) : List (WholeSum n × WholeSum n × WholeSum n) :=
  if e.last = 0 then [(e.outer, start, stop)]
  else if e.last = 1 then
    let first := e.outer.add start
    [(first, start, stop), (first.opposite, e.outer.opposite, stop)]
  else
    let first := e.outer.add stop.opposite
    [(first, start, stop), (first.opposite, start, e.outer)]

/-- **The nests that a guard leaves:** those whose trips together are the trips of `L` where `e` is at least 1. The
outermost loop is settled by its rows, whatever its multiple. -/
def keep : {n : ℕ} → Loops n → WholeSum n → List (Loops n)
  | 0, L, e => if 1 ≤ e.plus then [L] else []
  | 1, L, e =>
      let rows := (Line.mk e.last e.plus).rows (L.start.plus, L.stop.plus)
      [inside none ⟨![], rows.1⟩ ⟨![], rows.2⟩]
  | _ + 2, L, e => (narrowed L.start L.stop e).flatMap fun p => (L.outer.keep p.1).map (inside · p.2.1 p.2.2)

/-- Every coordinate but the outermost has the multiple 0, 1 or -1 in the guard when its loop is narrowed. -/
def CanKeep : {n : ℕ} → Loops n → WholeSum n → Prop
  | 0, _, _ => True
  | 1, _, _ => True
  | _ + 2, L, e => (e.last = 0 ∨ e.last = 1 ∨ e.last = -1) ∧ ∀ p ∈ narrowed L.start L.stop e, L.outer.CanKeep p.1

/-- **The full parts of a nest.** The loops around the innermost are kept where its range has a trip, and are then cut
into full parts themselves. -/
def cut : {n : ℕ} → Loops n → List (Loops n)
  | 0, L => [L]
  | _ + 1, L => ((L.outer.keep (L.stop.less L.start)).flatMap cut).map (inside · L.start L.stop)

/-- The guards that the cut takes have the multiples that it needs. -/
def CanCut : {n : ℕ} → Loops n → Prop
  | 0, _ => True
  | _ + 1, L => L.outer.CanKeep (L.stop.less L.start) ∧ ∀ M ∈ L.outer.keep (L.stop.less L.start), M.CanCut

/-- **The whole rule,** for parts as they are written. No two meet, and their full parts are together one full nest. -/
def Joined (parts : List (Loops (n + 1))) : Prop := parts.Pairwise (¬ ·.Meets ·) ∧ Fill (parts.flatMap cut)

/-- The one nest that they are then. -/
def join (parts : List (Loops n)) : Loops n := around (parts.flatMap cut)

end Loops

/-! ## What is proved -/

namespace Statement

/-! ### A nest with empty ranges, cut into full nests

A nest as a kernel writes it need not be full: some range may be empty at some trip of the loops around it (`Emptied`). -/

/-- **A guard on a nest of any depth is more nests,** no two sharing a trip. The guard is written as a whole-number sum `e`
that is at least 1, so `s <= c` is the sum `c + 1 - s`. It takes the multiples 0, 1 and -1 of every coordinate but the
outermost, also in the guards that it becomes on the outer loops (`Loops.CanKeep`). -/
def loops_keep : Prop :=
  ∀ (n : ℕ) (L : Loops n) (e : WholeSum n), L.CanKeep e →
    ((L.keep e).map Loops.trips).Pairwise Disjoint ∧
      ∀ x, x ∈ together ((L.keep e).map Loops.trips) ↔ x ∈ L.trips ∧ 1 ≤ e.at x

/-- One nest for one loop, and at most twice as many for each loop more. -/
def loops_keep_length : Prop := ∀ (n : ℕ) (L : Loops (n + 1)) (e : WholeSum (n + 1)), (L.keep e).length ≤ 2 ^ n

/-- **The cut into full parts.** They are full, no two share a trip, and together they are the nest. -/
def loops_cut : Prop :=
  ∀ (n : ℕ) (L : Loops n), L.CanCut → (∀ W ∈ L.cut, W.Full) ∧ (L.cut.map Loops.trips).Pairwise Disjoint ∧
    together (L.cut.map Loops.trips) = L.trips

/-- There is no part exactly when there is no trip. -/
def loops_cut_none : Prop := ∀ (n : ℕ) (L : Loops n), L.CanCut → (L.cut = [] ↔ L.trips = ∅)

/-- At most 1, 1, 2, 8 and 64 parts for one to five loops. -/
def loops_cut_length : Prop := ∀ (n : ℕ) (L : Loops n), L.cut.length ≤ 2 ^ (n - 1).choose 2

/-- **Two loops** are one full part or none, whatever the multiples. -/
def loops_cut_two : Prop :=
  ∀ L : Loops 2, L.CanCut ∧ (L.trips = ∅ ∧ L.cut = [] ∨ ∃ W : Loops 2, L.cut = [W] ∧ W.Full ∧ W.trips = L.trips)

/-- **Three loops** can be cut when the length of the innermost range has the multiple 0, 1 or -1 of the middle one. -/
def loops_cut_three : Prop :=
  ∀ L : Loops 3, L.CanCut ↔ (L.stop.less L.start).last = 0 ∨ (L.stop.less L.start).last = 1 ∨
    (L.stop.less L.start).last = -1

/-- **Parts that share no trip are together one full nest exactly when their full parts are,** by the rule. -/
def loops_fill_cuts : Prop :=
  ∀ (n : ℕ) (parts : List (Loops n)), (∀ P ∈ parts, P.CanCut) → (parts.map Loops.trips).Pairwise Disjoint →
    (Loops.Fill (parts.flatMap Loops.cut) ↔ ∃ W : Loops n, W.Full ∧ W.trips = together (parts.map Loops.trips))

/-- **The whole rule never says yes wrongly,** and then `Loops.join` is the nest. -/
def loops_joined : Prop :=
  ∀ (n : ℕ) (parts : List (Loops (n + 1))), (∀ P ∈ parts, P.CanCut) → Loops.Joined parts →
    (parts.map Loops.trips).Pairwise Disjoint ∧
      (Loops.join parts).Full ∧ (Loops.join parts).trips = together (parts.map Loops.trips)

/-- **The whole rule,** for parts as they are written. It says yes exactly when no two of them share a trip and together
they are one full nest. -/
def loops_join : Prop :=
  ∀ (n : ℕ) (parts : List (Loops (n + 1))), (∀ P ∈ parts, P.CanCut) →
    parts.Pairwise (fun P Q => Loops.Plain n (P.ranges ++ Q.ranges)) →
      (Loops.Joined parts ↔ (parts.map Loops.trips).Pairwise Disjoint ∧
        ∃ W : Loops (n + 1), W.Full ∧ W.trips = together (parts.map Loops.trips))

/-- **The nest is fixed by the trips.** Two lists of parts that are together the same full nest give one nest, with the same
starts and stops, though the full parts may differ. -/
def loops_join_same : Prop :=
  ∀ (n : ℕ) (parts others : List (Loops n)) (W : Loops n), (∀ P ∈ parts, P.CanCut) → (∀ P ∈ others, P.CanCut) → W.Full →
    W.trips = together (parts.map Loops.trips) → W.trips = together (others.map Loops.trips) →
      Loops.join parts = Loops.join others

/-- So `Loops.around` is a normal form of full nests. -/
def loops_form : Prop :=
  ∀ (n : ℕ) (L M : Loops n), L.Full → M.Full → (L.trips = M.trips ↔ Loops.around [L] = Loops.around [M])

end Statement

end NormalForm
