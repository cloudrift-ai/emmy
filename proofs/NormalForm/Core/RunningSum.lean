import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Int.Interval
import Mathlib.Order.SuccPred.Int
import Mathlib.Tactic.Abel
import NormalForm.Terms

/-!
# A sum over a loop as a difference of two running sums

`for k in 0..1000` and the same loop cut in two at 400 store one number, and a key that writes a loop as it finds it has two texts for it.
**So a sum from `a` to `b` is written `S b - S a`,** where `S n` is the sum of the first `n` trips. Then the cut is
`S 400 + (S 1000 - S 400)`, and the laws of sums make it `S 1000`.

*One statement serves every rule* (`runningSum_unique`): `S` is the only function that is 0 at 0 and grows by `f n` from `n` to `n + 1`. It
says so on both sides of 0, so a loop may be counted from any trip. A loop that is moved, turned or cut is this statement again.
What it asks is that the loop has no fewer than no trips: `S b - S a` for `b` below `a` is not the 0 of an empty loop (`no_trips`).

A maximum and a carried state have no such difference. What holds for them is at the end.
-/
namespace NormalForm.Core
open Finset

section Sum
variable {G : Type} [AddCommGroup G]

/-- **The running sum:** the trips from 0 up to `n`, and below 0 those from `n` up to 0 taken away. -/
def runningSum (f : ℤ → G) (n : ℤ) : G := ∑ k ∈ Ico 0 n, f k - ∑ k ∈ Ico n 0, f k

@[simp] theorem runningSum_zero (f : ℤ → G) : runningSum f 0 = 0 := by simp [runningSum]
theorem runningSum_next (f : ℤ → G) (n : ℤ) : runningSum f (n + 1) = runningSum f n + f n := by
  unfold runningSum
  rcases lt_or_ge n 0 with h | h
  · rw [← Finset.insert_Ico_add_one_left_eq_Ico h, sum_insert (by simp), Ico_eq_empty_of_le (show n + 1 ≤ 0 by omega), Ico_eq_empty_of_le h.le]
    abel
  · rw [← Finset.insert_Ico_right_eq_Ico_add_one h, sum_insert (by simp), Ico_eq_empty_of_le h, Ico_eq_empty_of_le (show 0 ≤ n + 1 by omega)]
    abel
/-- **There is one running sum.** -/
theorem runningSum_unique {f g : ℤ → G} (start : g 0 = 0) (next : ∀ n, g (n + 1) = g n + f n) (n : ℤ) : g n = runningSum f n := by
  induction n using Int.induction_on with
  | zero => simp [start]
  | succ n h => rw [next, h, runningSum_next]
  | pred n h =>
    have a := next (-n - 1); have b := runningSum_next f (-n - 1)
    rw [sub_add_cancel] at a b
    exact add_right_cancel (a.symm.trans (h.trans b))

/-- **A loop from `a` to `b` is the difference,** if `b` is not below `a`. -/
theorem loop_sum (f : ℤ → G) {a b : ℤ} (h : a ≤ b) : ∑ k ∈ Ico a b, f k = runningSum f b - runningSum f a := by
  obtain ⟨n, rfl⟩ := Int.le.dest h
  clear h
  induction n with
  | zero => simp
  | succ n ih =>
    have h : a ≤ a + n := by omega
    rw [Nat.cast_succ, ← add_assoc, ← Finset.insert_Ico_right_eq_Ico_add_one h, sum_insert (by simp), ih, runningSum_next]; abel
/-- Where `b` is below `a` the loop has no trip, and the difference takes away what lies between. A key has to know that `a ≤ b`. -/
theorem no_trips (f : ℤ → G) {a b : ℤ} (h : b ≤ a) :
    ∑ k ∈ Ico a b, f k = 0 ∧ runningSum f b - runningSum f a = -∑ k ∈ Ico b a, f k := by
  rw [loop_sum f h, Ico_eq_empty_of_le h]; exact ⟨rfl, by abel⟩

/-! ### Back from a difference to a loop

A key that has `S b - S a` does not say that `a ≤ b` was known. Nothing is lost by that. -/

/-- **With nothing known it is two loops,** the trips from `a` to `b` less those from `b` to `a`. One of them is empty. -/
theorem two_loops (f : ℤ → G) (a b : ℤ) : runningSum f b - runningSum f a = ∑ k ∈ Ico a b, f k - ∑ k ∈ Ico b a, f k := by
  rcases le_total a b with h | h
  · rw [loop_sum f h, Ico_eq_empty_of_le h]; simp
  · rw [(no_trips f h).1, (no_trips f h).2]; abel
/-- **One loop will do for every body exactly if `a ≤ b`.** So that is a fact on the two ends, and the same for all kernels with this key. -/
theorem one_loop_iff {a b : ℤ} : (∀ f : ℤ → ℤ, ∑ k ∈ Ico a b, f k = runningSum f b - runningSum f a) ↔ a ≤ b := by
  refine ⟨fun h => ?_, fun h f => loop_sum f h⟩
  by_contra n
  have := h fun _ => 1
  rw [two_loops, Ico_eq_empty_of_le (not_le.1 n).le] at this
  simp at this; omega
/-- **The body counts from `a` to `b` alone.** So it can be written in a way that is right only there. -/
theorem only_inside {f g : ℤ → G} {a b : ℤ} (h : a ≤ b) (same : ∀ k, a ≤ k → k < b → f k = g k) :
    runningSum f b - runningSum f a = runningSum g b - runningSum g a := by
  rw [← loop_sum f h, ← loop_sum g h]
  exact sum_congr rfl fun k hk => same k (mem_Ico.1 hk).1 (mem_Ico.1 hk).2

/-! ### The rules of the key, for a sum -/

/-- **Cut,** at any place and into parts in any order. It is a law of sums and no rule of its own. -/
theorem cut (f : ℤ → G) {a b c : ℤ} (h : a ≤ b) (h' : b ≤ c) :
    ∑ k ∈ Ico a b, f k + ∑ k ∈ Ico b c, f k = ∑ k ∈ Ico a c, f k := by
  rw [loop_sum f h, loop_sum f h', loop_sum f (h.trans h')]; abel
/-- **Moved:** the trips are counted from `d`. -/
theorem runningSum_moved (f : ℤ → G) (d n : ℤ) : runningSum (fun k => f (k + d)) n = runningSum f (n + d) - runningSum f d :=
  (runningSum_unique (g := fun n => runningSum f (n + d) - runningSum f d) (by simp) (fun n => by rw [add_right_comm, runningSum_next]; abel) n).symm
/-- **Turned:** the trips are counted back from `d`. -/
theorem runningSum_turned (f : ℤ → G) (d n : ℤ) : runningSum (fun k => f (d - k)) n = runningSum f (d + 1) - runningSum f (d + 1 - n) :=
  (runningSum_unique (g := fun n => runningSum f (d + 1) - runningSum f (d + 1 - n)) (by simp) (fun n => by
    have := runningSum_next f (d - n)
    rw [show d - n + 1 = d + 1 - n by ring] at this
    rw [this, show d + 1 - (n + 1) = d - n by ring]; abel) n).symm
/-- **Any rule that keeps sums goes into a loop:** a multiple, a renaming of buffers, a product with what does not read the trip. -/
theorem runningSum_map {H : Type} [AddCommGroup H] (φ : G →+ H) (f : ℤ → G) (n : ℤ) : φ (runningSum f n) = runningSum (fun k => φ (f k)) n := by
  simp only [runningSum, map_sub, map_sum]
theorem runningSum_add (f g : ℤ → G) (n : ℤ) : runningSum (fun k => f k + g k) n = runningSum f n + runningSum g n := by
  simp only [runningSum, sum_add_distrib]; abel
/-- A term that does not read the trip is taken as often as there are trips. -/
theorem runningSum_still (c : G) (n : ℤ) : runningSum (fun _ => c) n = n • c :=
  (runningSum_unique (g := fun n => n • c) (by simp) (fun n => by rw [add_smul, one_smul]) n).symm
end Sum

/-! ### A maximum, and a carried state -/

section Others
variable {M : Type} (op : M → M → M) [Std.Commutative op] [Std.Associative op] [Std.IdempotentOp op]

/-- **A maximum is told by the values it takes,** however often and in which order. So a loop of it can be moved, turned and cut, and the parts
may overlap. There is no difference: `S b` does not say what the trips from `a` on hold. -/
theorem maximum_told (least : M) {l m : Multiset M} (h : ∀ x, x ∈ l ↔ x ∈ m) : l.fold op least = m.fold op least := by
  classical rw [← Multiset.fold_dedup_idem op, ← Multiset.fold_dedup_idem op (s := m), Multiset.dedup_ext.2 h]
/-- The two parts of a cut. A part with no trip gives the least number, and that is right as well. -/
theorem maximum_cut (least : M) (l m : Multiset M) : (l + m).fold op least = op (l.fold op least) (m.fold op least) := by
  have := Multiset.fold_add (op := op) least least l m
  rwa [Std.IdempotentOp.idempotent (op := op) least] at this
/-- **A carried state:** what `n` trips from `a` on make of it. -/
def carried {σ : Type} (step : ℤ → σ → σ) (a : ℤ) (s : σ) : ℕ → σ
  | 0 => s
  | n + 1 => step (a + n) (carried step a s n)
/-- It can be moved, -/
theorem carried_moved {σ : Type} (step : ℤ → σ → σ) (a d : ℤ) (s : σ) : ∀ n, carried (fun k => step (k + d)) a s n = carried step (a + d) s n
  | 0 => rfl
  | n + 1 => by rw [carried, carried, carried_moved step a d s n, add_right_comm]
/-- and cut, where the second part goes on from the state that the first one left. -/
theorem carried_cut {σ : Type} (step : ℤ → σ → σ) (a : ℤ) (s : σ) (m : ℕ) :
    ∀ n, carried step a s (m + n) = carried step (a + m) (carried step a s m) n
  | 0 => rfl
  | n + 1 => by rw [← add_assoc, carried, carried, carried_cut step a s m n, Nat.cast_add, add_assoc]
/-- It has one direction: `s = 2 * s + k` over the trips 0 and 1, and the same turned. -/
example : let step (k s : ℤ) := 2 * s + k
    carried step 0 0 2 = 1 ∧ carried (fun k => step (1 - k)) 0 0 2 = 2 := by decide
end Others

end NormalForm.Core
