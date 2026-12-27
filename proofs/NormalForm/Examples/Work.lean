import NormalForm.Parts
import NormalForm.Examples.OneVariable

/-!
# When two trips pass the same arguments

`x` is the coordinate an argument reads. Lean's own kernel decides most of these, one coordinate at a time.
-/

namespace NormalForm.Examples

/-- The coordinates `a5` and `a6` are 0 and 1. The arguments are `a6`, `a6 < 5 ? a6 : 0` and `a5`. -/
def clamped {n : ℕ} : Fin 3 → Fin (n + 2) × Formula := ![(1, x), (1, .choose (.le x 4) x 0), (0, x)]

-- With a third coordinate that no argument reads, in `0..2`, it repeats. With that one in `0..1` it does not.
example : WorkRepeats (tripsOf ![6, 8, 2]) (formulaArguments (clamped (n := 1))) := by decide
example : ¬ WorkRepeats (tripsOf ![6, 8, 1]) (formulaArguments (clamped (n := 1))) := by decide

-- A box with no trip repeats nothing, though the third coordinate alone still repeats.
example : ¬ WorkRepeats (tripsOf ![0, 8, 2]) (formulaArguments (clamped (n := 1))) := by decide
example : RepeatsBelow 2 fun k : {k // (clamped (n := 1) k).1 = 2} => fun v => (clamped (n := 1) k).2.eval v := by decide

/-- `x / 96`, `x / 12 % 8` and `x % 12` -/
def threeDigits : Fin 3 → Formula := ![x / (96 : ℕ+), x / (12 : ℕ+) % (8 : ℕ+), x % (12 : ℕ+)]

/-- The trips of `for i in 0..2: for k in 0..i + 1`: `(0, 0)`, `(1, 0)` and `(1, 1)`. -/
def lowerTrips : Set (Fin 2 → ℕ) := {v | v 0 < 2 ∧ v 1 < v 0 + 1}

-- `i + k` is 0, 1 and 2 on them, so nothing repeats. On the box around them it does: `(0, 1)` and `(1, 0)` both give 1.
example : lowerTrips ⊆ tripsOf ![2, 2] := fun v ⟨h0, h1⟩ => Fin.forall_fin_two.2 ⟨h0, show v 1 < 2 by omega⟩
example : ¬ WorkRepeats lowerTrips fun (_ : Unit) v => (v 0 : ℤ) + v 1 := by
  rintro ⟨v, ⟨h0, h1⟩, w, ⟨h0', h1'⟩, ne, same⟩
  have : (v 0 : ℤ) + v 1 = w 0 + w 1 := same ()
  exact ne (funext (Fin.forall_fin_two.2 ⟨by omega, by omega⟩))

end NormalForm.Examples
