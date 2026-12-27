import NormalForm.Parts
import NormalForm.Examples.Several

/-!
# Arguments written over digits

`v 0` and `v 1` are the coordinates of a trip `v`. A flat sum of parts that fit is replaced by its parts, and Lean's own
kernel then decides one coordinate at a time.
-/

namespace NormalForm.Examples

-- `(4 * d0 + d1) % 4` and `(4 * d0 + d1) / 4`, with `d1` below 4, are `d1` and `d0`. As expressions, on the box 6 by 4.
example : ∀ v, (∀ k, v k < ![6, 4] k) →
    (((4 : ℤ) * Several.i + Several.j) % (4 : ℕ+)).eval v = Several.j.eval v ∧
      (((4 : ℤ) * Several.i + Several.j) / (4 : ℕ+)).eval v = Several.i.eval v := by decide

/-- `40 * d0 + 4 * d1 + d2` as a flat sum. The first range is never read, and stands as 1. -/
theorem three_parts (d0 d1 d2 : ℤ) : flatSum ![1, 10, 4] ![d0, d1, d2] = 40 * d0 + 4 * d1 + d2 := by
  simp [flatSum, Fin.sum_univ_three, show flatWeight ![1, 10, 4] 0 = 40 by decide,
    show flatWeight ![1, 10, 4] 1 = 4 by decide, show flatWeight ![1, 10, 4] 2 = 1 by decide]

-- With `d1` below 10 and `d2` below 4: `% 4` is `d2`, `/ 4` is `10 * d0 + d1`, and `/ 4 % 10` is `d1`. `d0` is any integer.
example (d0 d1 d2 : ℤ) (h1 : 0 ≤ d1 ∧ d1 < 10) (h2 : 0 ≤ d2 ∧ d2 < 4) :
    (40 * d0 + 4 * d1 + d2) % 4 = d2 ∧ (40 * d0 + 4 * d1 + d2) / 4 = 10 * d0 + d1 ∧
      (40 * d0 + 4 * d1 + d2) / 4 % 10 = d1 := by
  have fit : Fits ![1, 10, 4] ![d0, d1, d2] := fun j hj => match j with
    | 0 => absurd hj (by decide)
    | 1 => h1
    | 2 => h2
  have weight : flatWeight ![1, 10, 4] 1 = 4 := by decide
  have rest := (flat_remainder 3 _ _ 1 fit).1
  have front := (flat_quotient 3 _ _ 1 fit).1
  have digit := flat_digit 3 _ _ 1 fit h1.1 h1.2
  rw [three_parts, weight] at rest front digit
  have last : flatSum (after 1 ![1, 10, 4]) (after 1 ![d0, d1, d2]) = d2 := by simp [flatSum, flatWeight, after]
  have two : flatSum (upTo 1 ![1, 10, 4]) (upTo 1 ![d0, d1, d2]) = 10 * d0 + d1 :=
    (Fin.sum_univ_two _).trans (congrArg₂ (· + ·) (congrArg (· * d0) (show ((flatWeight _ _ : ℕ) : ℤ) = 10 by decide))
      (one_mul d1))
  exact ⟨rest.trans last, front.trans two, digit⟩

-- The first part has no range. Where it is past the one written for it, the last remainder is not that part.
example : flatSum ![2, 4] ![5, 1] / flatWeight ![2, 4] 0 % 2 = 1 := by decide

theorem fits_range {n : ℕ} {range : Fin n → ℕ} {i : Fin n} {D : ℕ} (h : range i ≤ D) :
    ∀ v ∈ tripsOf range, 0 ≤ Formula.var.eval (v i) ∧ Formula.var.eval (v i) < D := fun _ hv =>
  ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 ((hv i).trans_le h)⟩

-- The same argument written as an expression. The check by bounds says that its parts fit, and lists no trip.
example : EqualTogether (tripsOf ![4608, 128])
    ![fun v => (MultiFormula.flat 2048 ![1, 128] ![Several.i / (384 : ℕ+), Several.j]).eval v]
    fun k v => (![Several.i / (384 : ℕ+), Several.j] k).eval v := written_together _ _ _ _ _ _ (by decide)
#guard fitsByBounds ![4608, 129] ![1, 128] ![Several.i / (384 : ℕ+), Several.j] = false

/-- `4 * d0 + d1` -/
def number (v : Fin 2 → ℕ) : ℤ := 4 * (v 0 : ℤ) + v 1

-- A quotient is rounded down, so with `b` below 0 it goes below `a`: `(4 * 1 - 1) / 4` is `1 + (-1)`, and the remainder 3.
example : ((4 : ℤ) * 1 + -1) / 4 = 1 + -1 / 4 ∧ (-1 : ℤ) / 4 = -1 ∧ ((4 : ℤ) * 1 + -1) % 4 = 3 := by decide

end NormalForm.Examples
