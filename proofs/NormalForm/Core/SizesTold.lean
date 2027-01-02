import Mathlib.Data.Nat.ModEq
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import NormalForm.Core.SizeRuns
import NormalForm.Core.TestSets

/-!
# What the list of sizes tells apart

`Core/SizeRuns` has the sizes that the runs take. Here is a class of functions of one size that they tell apart: a line with a period up
to 4, as `N`, `N / 2`, `(N + 3) / 4` and `N % 3` are. A list is fixed, so by `fixed_misses` there are pairs that it joins, and the last
part has two.

* `periods_told`: two functions with one period, from size 4 on.
* `two_periods_told`: two functions with any two periods, from size 1 on.
-/

namespace NormalForm.Core.Sizes
open Set

/-- From size `first` on, `p` more in the size adds one fixed number. -/
def Steady (first p : ℕ) : Set (ℕ → ℚ) := {f | ∃ a, ∀ n, first ≤ n → f (n + p) = f n + a}

theorem steps {f : ℕ → ℚ} {first p : ℕ} {a : ℚ} (h : ∀ n, first ≤ n → f (n + p) = f n + a) {n : ℕ} (large : first ≤ n) (k : ℕ) :
    f (n + p * k) = f n + k * a := by
  induction k with
  | zero => simp
  | succ k ih => rw [Nat.mul_succ, ← Nat.add_assoc, h _ (by omega), ih]; push_cast; ring

/-- Sizes 1, 2 and 3, a larger one with each remainder by `p`, and two with one remainder tell such functions apart. -/
theorem steady_told {T : Set ℕ} {p : ℕ} (small : ∀ n ∈ [1, 2, 3], n ∈ T) (each : ∀ r < p, ∃ t ∈ T, 4 ≤ t ∧ t % p = r) (pos : 0 < p)
    (twice : ∃ s ∈ T, ∃ t ∈ T, 4 ≤ s ∧ s < t ∧ s % p = t % p) : Tells T {n | 1 ≤ n} (Steady 4 p) := by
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
theorem periods_told : ∀ i ∈ places, ∀ p ∈ [1, 2, 3, 4], Tells {n | n ∈ sizesAt i} {n | 1 ≤ n} (Steady 4 p) := fun i hi p hp => by
  have all : ∀ i ∈ places, ∀ p ∈ [1, 2, 3, 4], (∀ n ∈ [1, 2, 3], n ∈ sizesAt i) ∧ (∀ r < p, ∃ t ∈ sizesAt i, 4 ≤ t ∧ t % p = r) ∧
      0 < p ∧ ∃ s ∈ sizesAt i, ∃ t ∈ sizesAt i, 4 ≤ s ∧ s < t ∧ s % p = t % p := by decide
  obtain ⟨small, each, pos, twice⟩ := all i hi p hp
  exact steady_told small each pos twice

/-- A period is also each of its multiples. -/
theorem steady_times {f : ℕ → ℚ} {first p : ℕ} (h : f ∈ Steady first p) (k : ℕ) : f ∈ Steady first (p * k) := by
  obtain ⟨a, h⟩ := h
  exact ⟨k * a, fun n large => steps h large k⟩

/-- With the period `p`, less a line whose slope is that of the function, what is left goes by the remainder. -/
theorem level {f : ℕ → ℚ} {p : ℕ} {a : ℚ} (h : ∀ n, 1 ≤ n → f (n + p) = f n + a) (pos : 0 < p) {n : ℕ} (hn : 1 ≤ n) :
    f n - n * (a / p) = f (n % p + p) - (n % p + p : ℕ) * (a / p) := by
  have ne : (p : ℚ) ≠ 0 := by positivity
  have one := steps h hn 1
  have many := steps h (n := n % p + p) (by omega) (n / p)
  have eq : n % p + p + p * (n / p) = n + p * 1 := by have := Nat.mod_add_div n p; omega
  rw [eq, one] at many
  have size : (n : ℚ) = (n % p : ℕ) + p * (n / p : ℕ) := by exact_mod_cast (Nat.mod_add_div n p).symm
  push_cast at many ⊢
  have : f n = f (n % p + p) + ((n / p : ℕ) : ℚ) * a - a := by linarith
  rw [this]
  conv_lhs => rw [size]
  field_simp
  ring

/-- The remainders by 3 and by 4 that the runs have at one place tie all of them together. -/
theorem tied : ∀ i ∈ places, ∀ F G : ℕ → ℚ, (∀ n ∈ sizesAt i, F (n % 3) = G (n % 4)) → ∀ n, F (n % 3) = G (n % 4) := by
  intro i hi F G h n
  have hr := Nat.mod_lt n (show 0 < 3 by decide)
  have hs := Nat.mod_lt n (show 0 < 4 by decide)
  simp only [places, List.mem_range] at hi
  interval_cases i <;> simp [sizesAt, runs] at h <;> interval_cases n % 3 <;> interval_cases n % 4 <;> linarith

theorem three_and_four {i : ℕ} (hi : i ∈ places) : ∀ f ∈ Steady 1 3, ∀ g ∈ Steady 1 4, EqOn f g {n | n ∈ sizesAt i} → EqOn f g {n | 1 ≤ n} := by
  rintro f ⟨a, hf⟩ g ⟨b, hg⟩ same n (hn : 1 ≤ n)
  have two : ∀ i ∈ places, (∀ n ∈ sizesAt i, 1 ≤ n) ∧ ∃ s ∈ sizesAt i, ∃ t ∈ sizesAt i, s < t ∧ t = s + 12 * ((t - s) / 12) := by decide
  obtain ⟨ge, s, hs, t, ht, lt, eq⟩ := two i hi
  set k := (t - s) / 12
  have slope : a / 3 = b / 4 := by
    have e := same ht
    have ef := steps hf (ge s hs) (4 * k)
    have eg := steps hg (ge s hs) (3 * k)
    rw [show s + 3 * (4 * k) = t by omega] at ef
    rw [show s + 4 * (3 * k) = t by omega] at eg
    have := same hs
    have kpos : (k : ℚ) ≠ 0 := Nat.cast_ne_zero.2 (by omega)
    push_cast at ef eg
    have : (k : ℚ) * (4 * a - 3 * b) = 0 := by linarith
    have := (mul_eq_zero.1 this).resolve_left kpos
    linarith
  have all := tied i hi (fun r => f (r + 3) - (r + 3 : ℕ) * (a / 3)) (fun r => g (r + 4) - (r + 4 : ℕ) * (b / 4)) fun m hm => by
    have := level hf (by decide) (ge m hm)
    have := level hg (by decide) (ge m hm)
    have := same hm
    simp only [Nat.cast_ofNat] at *
    rw [slope] at *
    linarith
  have := all n
  have := level hf (by decide) hn
  have := level hg (by decide) hn
  simp only [Nat.cast_ofNat] at *
  rw [slope] at *
  linarith

/-- **Two periods.** Two functions of one size that are steady from size 1 on, each with a period up to 4 of its own, agree at every size
if they agree in the runs. -/
theorem two_periods_told : ∀ i ∈ places, Tells {n | n ∈ sizesAt i} {n | 1 ≤ n} {f | ∃ p ∈ [1, 2, 3, 4], f ∈ Steady 1 p} := by
  have either {f : ℕ → ℚ} : (∃ p ∈ [1, 2, 3, 4], f ∈ Steady 1 p) → f ∈ Steady 1 3 ∨ f ∈ Steady 1 4 := by
    rintro ⟨p, hp, h⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl
    exacts [.inr (steady_times h 4), .inr (steady_times h 2), .inl h, .inr h]
  have later {f : ℕ → ℚ} {p : ℕ} : f ∈ Steady 1 p → f ∈ Steady 4 p := fun ⟨a, h⟩ => ⟨a, fun n large => h n (by omega)⟩
  intro i hi f hf g hg same
  rcases either hf with hf | hf <;> rcases either hg with hg | hg
  · exact periods_told i hi 3 (by decide) f (later hf) g (later hg) same
  · exact three_and_four hi f hf g hg same
  · exact (three_and_four hi g hg f hf same.symm).symm
  · exact periods_told i hi 4 (by decide) f (later hf) g (later hg) same

/-! ### Pairs that are joined -/

/-- Two functions of the size at place `i` that are the same in every run, and differ at the size `n`. -/
abbrev Joined {V : Type} [DecidableEq V] (i n : ℕ) (f g : ℕ → V) : Prop := (∀ m ∈ sizesAt i, f m = g m) ∧ f n ≠ g n

/-- A test that turns between two sizes of the list. -/
example : Joined 0 100 (fun n => decide (n < 100)) (fun n => decide (n < 200)) := by decide
/-- A quotient with a period of 16: no run has the remainder 8 there, the only one that tells the two apart. -/
example : Joined 0 8 (fun n => (n + 7) / 16) (fun n => (n + 8) / 16) := by decide
/-- Two sizes that are equal at times, and `false`, are no such pair: one run has them equal, and large. -/
example : ∀ i ∈ places, ∀ j ∈ places, ∃ r ∈ runs, r.2.getD i 0 = r.2.getD j 0 ∧ 4 ≤ r.2.getD i 0 := by decide

end NormalForm.Core.Sizes
