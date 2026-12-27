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

/-- An argument `D * a + b + c` beside others, where `a`, `b` and the others are each an expression of one coordinate. Its
two parts take its place, and then `decide` reads one coordinate after another. -/
theorem by_two_parts {κ : Type} {n : ℕ} (range : Fin n → ℕ) (D c : ℤ) (a b : Fin n × Formula) (others : κ → Fin n × Formula)
    (fit : ∀ v ∈ tripsOf range, 0 ≤ b.2.eval (v b.1) ∧ b.2.eval (v b.1) < D) :
    WorkRepeats (tripsOf range)
        (Sum.elim ![fun v => D * a.2.eval (v a.1) + b.2.eval (v b.1) + c] (formulaArguments others)) ↔
      WorkRepeats (tripsOf range) (formulaArguments (Sum.elim ![a, b] others)) := by
  have parts : formulaArguments (Sum.elim ![a, b] others) =
      Sum.elim ![fun v => a.2.eval (v a.1), fun v => b.2.eval (v b.1)] (formulaArguments others) := by
    funext k
    match k with
    | .inl 0 | .inl 1 | .inr _ => rfl
  rw [parts]
  exact together_work _ _ _ _ _ _ (together_beside _ _ _ _ _ _ _ _ _ _
    (flat_two_together _ _ D c _ _ fit) (together_values _ _ _ _ _ fun _ _ _ => rfl))

theorem fits_range {n : ℕ} {range : Fin n → ℕ} {i : Fin n} {D : ℕ} (h : range i ≤ D) :
    ∀ v ∈ tripsOf range, 0 ≤ Formula.var.eval (v i) ∧ Formula.var.eval (v i) < D := fun _ hv =>
  ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 ((hv i).trans_le h)⟩

-- `8 * (a1 / 6) + a7` and `a1 % 6`, with `a7` below 8: nothing repeats. The first argument alone repeats.
example : ¬ WorkRepeats (tripsOf ![24, 8])
    (Sum.elim ![fun v => 8 * (x / (6 : ℕ+)).eval (v 0) + x.eval (v 1) + 0] (formulaArguments ![(0, x % (6 : ℕ+))])) :=
  (by_two_parts _ 8 0 (0, _) (1, _) _ (fits_range (by decide))).not.2 (by decide)
example : WorkRepeats (tripsOf ![24, 8])
    (Sum.elim ![fun v => 8 * (x / (6 : ℕ+)).eval (v 0) + x.eval (v 1) + 0] (formulaArguments (![] : Fin 0 → _))) :=
  (by_two_parts _ 8 0 (0, _) (1, _) _ (fits_range (by decide))).2 (by decide)

-- `128 * (a1 / 384) + a7 + 2048` and `a1 % 384`, with `a7` below 128 and any range of `a1`. No value is listed: a quotient
-- with its remainder settles `a1`, and `a7` is a part itself.
example (n : ℕ) : ¬ WorkRepeats (tripsOf ![n, 128]) (Sum.elim
    ![fun v => 128 * (x / (384 : ℕ+)).eval (v 0) + x.eval (v 1) + 2048] (formulaArguments ![(0, x % (384 : ℕ+))])) := by
  refine (by_two_parts _ 128 2048 (0, _) (1, _) _ (fits_range le_rfl)).not.2 fun h => ?_
  obtain ⟨-, i, h⟩ := (work_by_coordinates _ _ (fun k => (Sum.elim ![(0, x / (384 : ℕ+)), (1, x)]
    ![(0, x % (384 : ℕ+))] k : Fin 2 × Formula).1) _ fun k v => (Sum.elim ![(0, x / (384 : ℕ+)), (1, x)]
    ![(0, x % (384 : ℕ+))] k : Fin 2 × Formula).2.eval v).1 h
  match i with
  | 0 => exact coordinate_quotient _ _ _ ⟨.inl 0, rfl⟩ ⟨.inr 0, rfl⟩ 384 (fun _ _ => rfl) (fun _ _ => rfl) h
  | 1 => exact coordinate_settled _ _ _ ⟨.inl 1, rfl⟩ (fun _ _ _ _ => Int.ofNat_inj.1) h

-- The same argument written as an expression. The check by bounds says that its parts fit, and lists no trip.
example : EqualTogether (tripsOf ![4608, 128])
    ![fun v => (MultiFormula.flat 2048 ![1, 128] ![Several.i / (384 : ℕ+), Several.j]).eval v]
    fun k v => (![Several.i / (384 : ℕ+), Several.j] k).eval v := written_together _ _ _ _ _ _ (by decide)
#guard fitsByBounds ![4608, 129] ![1, 128] ![Several.i / (384 : ℕ+), Several.j] = false

/-- `4 * d0 + d1` -/
def number (v : Fin 2 → ℕ) : ℤ := 4 * (v 0 : ℤ) + v 1

/-- One argument `4 * d0 + d1` repeats exactly when a step of 1 and 4 back fits in the box. -/
theorem number_repeats (range : Fin 2 → ℕ) : WorkRepeats (tripsOf range) ![number] ↔ 1 < range 0 ∧ 4 < range 1 := by
  rw [together_work _ _ _ _ ![number] (fun (_ : Unit) v => 4 * (v 0 : ℤ) + 1 * v 1) fun _ _ _ _ => by simp [number]]
  simpa using work_two_weights range 4 1 (by decide)

-- `(4 * d0 + d1) / 4` with `d1` below 8 is `d0 + d1 / 4`, and mixes the two coordinates still. With the remainder beside
-- it, the two are replaced by the number `4 * d0 + d1`. So work repeats on 2 by 8, and does not on 2 by 4.
example (d0 d1 : ℤ) : (4 * d0 + d1) / 4 = d0 + d1 / 4 ∧ (4 * d0 + d1) % 4 = d1 % 4 := quotient_of_sum 4 d0 d1 (by decide)
example : WorkRepeats (tripsOf ![2, 8]) ![fun v => number v / 4, fun v => number v % 4] :=
  (together_work _ _ _ _ _ _ (quotient_together _ _ number 4)).2 ((number_repeats _).2 (by decide))
example : ¬ WorkRepeats (tripsOf ![2, 4]) ![fun v => number v / 4, fun v => number v % 4] :=
  (together_work _ _ _ _ _ _ (quotient_together _ _ number 4)).not.2 ((number_repeats _).not.2 (by decide))

-- A quotient is rounded down, so with `b` below 0 it goes below `a`: `(4 * 1 - 1) / 4` is `1 + (-1)`, and the remainder 3.
example : ((4 : ℤ) * 1 + -1) / 4 = 1 + -1 / 4 ∧ (-1 : ℤ) / 4 = -1 ∧ ((4 : ℤ) * 1 + -1) % 4 = 3 := by decide

-- The parts have to fit. With `d1` below 8, `4 * d0 + d1` repeats: `(0, 4)` and `(1, 0)` both give 4. Its parts do not.
example : WorkRepeats (tripsOf ![2, 8]) ![number] ∧
    ¬ WorkRepeats (tripsOf ![2, 8]) (formulaArguments ![(0, x), (1, x)]) :=
  ⟨(number_repeats _).2 (by decide), by decide⟩

-- `a0 / 96`, `a0 / 12 % 8` and `a0 % 12` are the digits of `a0` over the ranges 8 and 12, so they are replaced by `a0`.
example (N : ℤ) : digit ![1, 8, 12] N = ![N / 96, N / 12 % 8, N % 12] := by
  funext j
  match j with
  | 0 => rfl
  | 1 => rfl
  | 2 => exact congrArg (· % 12) (Int.ediv_one N)
example (trips : Set (Fin 1 → ℕ)) :
    EqualTogether trips (fun j v => digit ![1, 8, 12] (v 0) j) ![fun v => (v 0 : ℤ)] :=
  digits_together _ _ _ 2 _ (by decide)

end NormalForm.Examples
