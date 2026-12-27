import NormalForm.Facts
import NormalForm.Examples.Boxes
import NormalForm.Examples.Share

/-!
# Facts about joining and sharing
-/

namespace NormalForm.Examples

-- Every box of the cells `(j, j)` and `(j, j + 1)` has the two sides of `alongDiagonal`, whatever its corner.
example (b : Box 2) (h : b.Spells twoDiagonals) :
    (b.sides.map Box.forwards).Perm (alongDiagonal.sides.map Box.forwards) :=
  have along : alongDiagonal.Spells twoDiagonals := by decide
  box_sides 2 b _ h.1 along.1 fun p => (h.2 p).trans (along.2 p).symm

/-- `for k in 0..4: S[2 * k] = …; for k in 0..4: S[2 * k + 1] = …`: the first store passes `(k, 0)`, the second `(k, 1)`,
and each stores the cell `2 * k + j` of what it passes. -/
def evenAndOdd : List (Point 2) :=
  (List.range 4).map (fun k : ℕ => point k 0) ++ (List.range 4).map fun k : ℕ => point k 1

-- No cell is stored twice, and there are 8 trips for the 8 points of `for k in 0..4: for j in 0..2`. So they fill it.
#guard (evenAndOdd.map fun p => 2 * p 0 + p 1).Nodup
#guard evenAndOdd.length = 8 ∧ evenAndOdd.Perm (⟨point 0 0, [(point 0 1, 2), (point 1 0, 4)]⟩ : Box 2).points

/-- Two calls in loops of their own, and both pass the rows `0..4`. -/
def rowsTwice : List ℕ := List.range 4 ++ List.range 4

-- They make 8 calls, as many as the box of the rows `0..8` has points, and every row passed is in it. But the rows
-- `4..8` are not passed. So the count is enough only where no two trips pass the same point.
#guard rowsTwice.length = (List.range 8).length ∧ rowsTwice ⊆ List.range 8 ∧ ¬ rowsTwice.Nodup
#guard ¬ rowsTwice.Perm (List.range 8) ∧ ∀ row ∈ List.range 8, 4 ≤ row → row ∉ rowsTwice

/-- `for i in 0..3: for j in 0..4: S[i, j] = …`, and then the same loops with a load of `S[i, max(j - 1, 0)]`. -/
def loadsBefore : List (Trip × Trip) :=
  (List.range 3).flatMap fun i : ℕ => (List.range 4).map fun j : ℕ => ([(i : ℤ), max ((j : ℤ) - 1) 0], [(i : ℤ), j])

/-- The same with a load of `S[i, min(j + 1, 3)]`, which the first nest stores one trip later. -/
def loadsAfter : List (Trip × Trip) :=
  (List.range 3).flatMap fun i : ℕ => (List.range 4).map fun j : ℕ => ([(i : ℤ), min ((j : ℤ) + 1) 3], [(i : ℤ), j])

-- Both loops can be shared with the first, and the loop over `i` alone with the second.
#guard shareFrom loadsBefore 0 2 = 2 ∧ shareFrom loadsAfter 0 2 = 1
#guard LegalToShare loadsAfter 0 ∧ LegalToShare loadsAfter 1 ∧ ¬ LegalToShare loadsAfter 2

/-- Three nests over `i` in `0..4`. Nest 0 stores `S[i]`, nest 1 loads `S[3 - i]`, and nest 2 does not touch `S`. These are
the dependences from one nest to another. -/
def reversed (a b : Fin 3) : List (Trip × Trip) :=
  if a = 0 ∧ b = 1 then (List.range 4).map fun i : ℕ => ([3 - (i : ℤ)], [(i : ℤ)]) else []

/-- "May share" as a relation between two nests: sharing their one loop is legal. -/
def mayShare (a b : Fin 3) : Prop := LegalToShare (reversed a b) 1 ∧ LegalToShare (reversed b a) 1

instance : DecidableRel mayShare := fun _ _ => inferInstanceAs (Decidable (_ ∧ _))

-- Nests 0 and 1 may not share, and nest 2 may share with either. So there are two ways to share with nothing left to
-- share, `{0, 2}, {1}` and `{0}, {2, 1}`: the legal depths of each two nests do not say how to share three.
#guard ¬ mayShare 0 1 ∧ mayShare 0 2 ∧ mayShare 2 1
example : NothingLeftToShare mayShare [[0, 2], [1]] ∧ NothingLeftToShare mayShare [[0], [2, 1]] :=
  have two := relation_two_results _ mayShare (by decide) (fun _ _ => And.symm) 0 2 1 (by decide) (by decide) (by decide)
  ⟨two.1, two.2.1⟩

end NormalForm.Examples
