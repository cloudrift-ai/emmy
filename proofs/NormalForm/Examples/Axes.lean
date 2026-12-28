import NormalForm.Axes
import NormalForm.Core.Partition

/-! # The common cut of small stores -/

namespace NormalForm.Examples

-- 16 by 128 and 32 by 64 have the common cut 16 by 2 by 64. The digits of both are sums of its digits.
#guard (List.range 2048).all fun n => let x : ℤ := n; match Core.digits [64, 2] x with
  | [r, m, c] => 0 ≤ c ∧ c < 16 ∧ (x / 128, x % 128) = (c, 64 * m + r) ∧ (x / 64, x % 64) = (2 * c + m, r)
  | _ => false

/-- The form test `divisors_that_do_not_nest`: `/ 2` and `/ 3` over a loop of 6 have no common cut. -/
example : ¬ ∃ C : Set ℕ, (∀ s : Bool, (if s then {2} else {3} : Set ℕ) ⊆ C) ∧ ∀ d ∈ C, ∀ e ∈ C, BlocksNest 6 d e := fun h => by
  have := (cuts_common 6 Bool (fun s => if s then {2} else {3}) (by simp) (by simp)).1.1 h 2 (by simp) 3 (by simp)
  omega

end NormalForm.Examples
