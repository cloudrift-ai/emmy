import NormalForm.Core.AnyNest
import NormalForm.Core.FreeTripsExamples

/-!
# Two sums in one loop, and two that cannot share one

`free` is the sums of `X` and of `Y`, each over 5 trips: one loop or two, and the values are the same. In `chain` the second sum reads the
first, so the nest with one loop does not fit.
-/
namespace NormalForm.Core.AnyNest
open FreeTrips MvPolynomial

/-- `X[a]`, or `Y[a]`. -/
noncomputable def cellOf (b a : ℕ) : Line polynomials :=
  .op [] (fun _ => .load b [X a]) (fun _ e => Hash.symbols.load ⟨b, [e a]⟩) (by simp [Body.value])
noncomputable def zero : Line polynomials := .op [] (fun _ => .lit 0) (fun _ _ => (0 : ℚ) • 1) (by simp [Body.value])
/-- Names 0 and 1 are the loads, 2 and 3 their sums. Each sum has a trip of its own. -/
noncomputable def free : Lines polynomials where
  line | 0 => cellOf 0 0 | 1 => cellOf 1 1 | 2 => .fold (.all .add) (C 5) 0 0 | 3 => .fold (.all .add) (C 5) 1 1 | _ => zero
  body | 0 => .load 0 [X 0] | 1 => .load 1 [X 1] | 2 => sum 5 0 (.load 0 [X 0]) | 3 => sum 5 1 (.load 1 [X 1]) | _ => .lit 0
  right v := by rcases v with _ | _ | _ | _ | v <;> rfl

@[simp] theorem no_trip : (5 : MvPolynomial ℕ ℤ).vars = ∅ := vars_C (σ := ℕ) (r := (5 : ℤ))
noncomputable def joined : Nest (Ends (MvPolynomial ℕ ℤ)) := .loop (none, C 5) (.put 0 (.put 1 .done)) [2, 3] .done
noncomputable def apart : Nest (Ends (MvPolynomial ℕ ℤ)) :=
  .loop (none, C 5) (.put 0 .done) [2] (.loop (none, C 5) (.put 1 .done) [3] .done)

theorem joined_fits : joined.Fits free.shape ∅ := by
  simp [joined, Nest.Fits, Nest.after, Lines.shape, free, cellOf, Body.reads]
theorem apart_fits : apart.Fits free.shape ∅ := by
  simp [apart, Nest.Fits, Nest.after, Lines.shape, free, cellOf, sum, Body.reads]
example (m e) : joined.run free.running m e 3 = apart.run free.running m e 3 :=
  (free.computes joined_fits (by simp [joined, Nest.after])).trans (free.computes apart_fits (by simp [apart, Nest.after])).symm

/-- Name 1 is the first sum times `Y`. -/
noncomputable def chain : Lines polynomials where
  line
    | 0 => cellOf 0 0
    | 1 => .op [2] (fun l => .mul (l.headD (.lit 0)) (.load 1 [X 1]))
        (fun l e => Hash.symbols.times (l.headD ((0 : ℚ) • 1)) (Hash.symbols.load ⟨1, [e 1]⟩))
        (by rintro (_ | ⟨x, l⟩) e <;> simp [Body.value])
    | 2 => .fold (.all .add) (C 5) 0 0 | 3 => .fold (.all .add) (C 5) 1 1 | _ => zero
  body
    | 0 => .load 0 [X 0] | 1 => .mul (sum 5 0 (.load 0 [X 0])) (.load 1 [X 1]) | 2 => sum 5 0 (.load 0 [X 0])
    | 3 => sum 5 1 (.mul (sum 5 0 (.load 0 [X 0])) (.load 1 [X 1])) | _ => .lit 0
  right v := by rcases v with _ | _ | _ | _ | v <;> rfl
/-- The first sum is not complete inside of its loop. -/
example : ¬joined.Fits chain.shape ∅ := by simp [joined, Nest.Fits, Lines.shape, chain, cellOf]
example : apart.Fits chain.shape ∅ := by
  simp [apart, Nest.Fits, Nest.after, Lines.shape, chain, cellOf, sum, Body.reads]

/-- One loop for `S(n) - S(m)`: name 1 is that of `X`, for sizes `m` and `n` of which nothing is known: names 7 and 8. -/
noncomputable def ends : Lines polynomials where
  line | 0 => cellOf 0 0 | 1 => .span (X 7) (X 8) 0 0 | _ => zero
  body | 0 => .load 0 [X 0] | 1 => less (X 7) (X 8) 0 (.load 0 [X 0]) | _ => .lit 0
  right v := by rcases v with _ | _ | v <;> rfl
/-- One loop will do for the two sums. -/
example : (Nest.loop (some (X 7), X 8) (.put 0 .done) [1] .done).Fits ends.shape ∅ := by
  simp [Nest.Fits, Nest.after, Lines.shape, ends, cellOf]
end NormalForm.Core.AnyNest
