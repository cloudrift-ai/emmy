import Mathlib.Data.Nat.ModEq
import NormalForm.Core.SizeRuns
import NormalForm.Core.TestSets

/-!
# What the list of sizes tells apart

`Core/SizeRuns` has the sizes that the runs take. Here is a class of functions of one size that they tell apart: from size 4 on a line
with a period `p` up to 4, as `N`, `N / 2`, `(N + 3) / 4` and `N % 3` are. Both functions need one such `p`. A list is fixed, so by
`fixed_misses` there are pairs that it joins, and the last part has three.
-/

namespace NormalForm.Core.Sizes
open Set

/-- From size 4 on, `p` more in the size adds one fixed number. -/
def Steady (p : ℕ) : Set (ℕ → ℚ) := {f | ∃ a, ∀ n, 4 ≤ n → f (n + p) = f n + a}

theorem steps {f : ℕ → ℚ} {p : ℕ} {a : ℚ} (h : ∀ n, 4 ≤ n → f (n + p) = f n + a) {n : ℕ} (large : 4 ≤ n) (k : ℕ) :
    f (n + p * k) = f n + k * a := by
  induction k with
  | zero => simp
  | succ k ih => rw [Nat.mul_succ, ← Nat.add_assoc, h _ (by omega), ih]; push_cast; ring

/-- Sizes 1, 2 and 3, a larger one with each remainder by `p`, and two with one remainder tell such functions apart. -/
theorem steady_told {T : Set ℕ} {p : ℕ} (small : ∀ n ∈ [1, 2, 3], n ∈ T) (each : ∀ r < p, ∃ t ∈ T, 4 ≤ t ∧ t % p = r) (pos : 0 < p)
    (twice : ∃ s ∈ T, ∃ t ∈ T, 4 ≤ s ∧ s < t ∧ s % p = t % p) : Tells T {n | 1 ≤ n} (Steady p) := by
  rintro f ⟨a, hf⟩ g ⟨b, hg⟩ same n (hn : 1 ≤ n)
  have ahead {m n : ℕ} (le : m ≤ n) (eq : m % p = n % p) : ∃ k, n = m + p * k := by
    obtain ⟨k, hk⟩ := (Nat.modEq_iff_dvd' le).1 eq
    exact ⟨k, by omega⟩
  obtain ⟨s, hs, t, ht, large, lt, eq⟩ := twice
  obtain ⟨k, rfl⟩ := ahead lt.le eq
  have ab : a = b := by
    have := same ht
    rw [steps hf large, steps hg large, same hs, add_right_inj] at this
    exact mul_left_cancel₀ (Nat.cast_ne_zero.2 fun h => by simp [h] at lt) this
  subst ab
  by_cases le : n ≤ 3
  · exact same (small n (by simp; omega))
  obtain ⟨t, ht, large, eq⟩ := each (n % p) (Nat.mod_lt _ pos)
  rcases le_total t n with le' | le'
  · obtain ⟨k, rfl⟩ := ahead le' eq
    rw [steps hf large, steps hg large, same ht]
  · obtain ⟨k, rfl⟩ := ahead le' eq.symm
    have := same ht
    rw [steps hf (by omega), steps hg (by omega)] at this
    exact add_right_cancel this

/-- The sizes that the runs give to one place. -/
def sizesAt (i : ℕ) : List ℕ := runs.map (·.2.getD i 0)

/-- **What the list tells.** Two functions of one size that are steady with one period up to 4 agree at every size from 1 on, if they
agree in the runs. -/
theorem periods_told : ∀ i ∈ places, ∀ p ∈ [1, 2, 3, 4], Tells {n | n ∈ sizesAt i} {n | 1 ≤ n} (Steady p) := fun i hi p hp => by
  have all : ∀ i ∈ places, ∀ p ∈ [1, 2, 3, 4], (∀ n ∈ [1, 2, 3], n ∈ sizesAt i) ∧ (∀ r < p, ∃ t ∈ sizesAt i, 4 ≤ t ∧ t % p = r) ∧
      0 < p ∧ ∃ s ∈ sizesAt i, ∃ t ∈ sizesAt i, 4 ≤ s ∧ s < t ∧ s % p = t % p := by decide
  obtain ⟨small, each, pos, twice⟩ := all i hi p hp
  exact steady_told small each pos twice

/-! ### Pairs that are joined -/

/-- Two functions of the size at place `i` that are the same in every run, and differ at the size `n`. -/
abbrev Joined {V : Type} [DecidableEq V] (i n : ℕ) (f g : ℕ → V) : Prop := (∀ m ∈ sizesAt i, f m = g m) ∧ f n ≠ g n

/-- A test that turns between two sizes of the list. -/
example : Joined 0 100 (fun n => decide (n < 100)) (fun n => decide (n < 200)) := by decide
/-- A quotient with a period of 16: no run has the remainder 8 there, the only one that tells the two apart. -/
example : Joined 0 8 (fun n => (n + 7) / 16) (fun n => (n + 8) / 16) := by decide
/-- **Two periods.** One is steady with the period 3 and the other with 4. The third size of no run tells them apart. -/
example : Joined 2 4 (fun n => decide (n % 3 = 1)) (fun n => decide (n % 4 = 1)) := by decide
/-- Two sizes that are equal at times, and `false`, are no such pair: one run has them equal, and large. -/
example : ∀ i ∈ places, ∀ j ∈ places, ∃ r ∈ runs, r.2.getD i 0 = r.2.getD j 0 ∧ 4 ≤ r.2.getD i 0 := by decide

end NormalForm.Core.Sizes
