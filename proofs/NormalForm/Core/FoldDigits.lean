import NormalForm.Core.OwnFolds

/-!
# A fold that runs on across the digits of a loop

`for b in 0..4: for r in 0..16: s <- op(s, x[16 * b + r])`, where `s` is never started again, is the loop over 64 trips: the same operations in the
same order. So nothing is asked of the operation: no law, no type, no number of folds (`carried`). One statement has it (`blocks_run_on`): a loop
inside a loop is one loop if each block starts where the one ahead of it ended.

- `digits_run_on`: blocks of one length, from any first trip. `short_run_on`: the last block may be short, for a range that is no multiple.
- `nest_as_loop`: any nest as one loop, where `k / n` and `k % n` stand for the two trips. This is the way from the nest to the loop.
- `radices_run_on`: any number of digits.

`fold_of_folds` is the other spelling, a fold of folds that start again in each block. It asks that the operation has no order, so it costs the
roundings of another grouping. The examples have what goes wrong: a fold that is read between the two loops, and blocks that overlap.

`Core/FoldDigitsRun` says the same of a kernel of the opset as it runs.
-/
namespace NormalForm.Core
section
variable {σ : Type}

/-- What a loop does depends on its step at its own trips alone. -/
theorem carried_inside {step step' : ℤ → σ → σ} (a : ℤ) (s : σ) (n : ℕ) (one : ∀ k, a ≤ k → k < a + n → ∀ s, step k s = step' k s) :
    carried step a s n = carried step' a s n := carried_through id a s n one

/-- **A loop inside a loop is one loop,** if each block starts where the one ahead of it ended. `off b` is the first trip of the block `b`, and `len b`
how many it has. The trip `r` of the block `b` does what the one loop does at `off b + r`, and that is asked inside the ranges alone. -/
theorem blocks_run_on {step : ℤ → σ → σ} {inner : ℕ → ℤ → σ → σ} {off : ℕ → ℤ} {len : ℕ → ℕ} (s : σ) :
    ∀ m : ℕ, (∀ b, b + 1 < m → off (b + 1) = off b + len b) → (∀ b < m, ∀ r : ℕ, r < len b → ∀ s, inner b r s = step (off b + r) s) →
      carried (fun b s => carried (inner b.toNat) 0 s (len b.toNat)) 0 s m = carried step (off 0) s (∑ b ∈ Finset.range m, len b)
  | 0, _, _ => rfl
  | m + 1, next, same => by
    have at_ : off m = off 0 + (∑ b ∈ Finset.range m, len b : ℕ) := by
      clear same
      induction m with
      | zero => simp
      | succ m ih => rw [next m (by omega), ih fun b hb => next b (by omega), Finset.sum_range_succ]; push_cast; ring
    rw [carried, blocks_run_on s m (fun b hb => next b (by omega)) fun b hb => same b (by omega), Finset.sum_range_succ, carried_cut, ← at_]
    have whole : ((0 : ℤ) + (m : ℤ)).toNat = m := by simp
    rw [whole, carried_inside (step' := fun k => step (k + off m)) 0 _ _ fun k low high s => ?_, carried_moved, zero_add]
    obtain ⟨r, rfl⟩ := Int.eq_ofNat_of_zero_le low
    rw [same m (by omega) r (by omega), add_comm]

/-- **The loop in two digits,** from any first trip `a`. `m` and `n` are any numbers, so it holds at every size. -/
theorem digits_run_on (step : ℤ → σ → σ) (a : ℤ) (s : σ) (m n : ℕ) :
    carried (fun b s => carried (fun r => step (a + n * b + r)) 0 s n) 0 s m = carried step a s (m * n) := by
  have := blocks_run_on (step := step) (inner := fun b r => step (a + n * b + r)) (off := fun b => a + n * b) (len := fun _ => n) s m
    (fun b _ => by push_cast; ring) fun _ _ _ _ _ => rfl
  rw [Finset.sum_const, Finset.card_range, smul_eq_mul, Nat.cast_zero, mul_zero, add_zero] at this
  rw [← this]
  exact carried_inside 0 s m fun b low _ s => by rw [Int.toNat_of_nonneg low]

/-- **The last block may be short:** `t` trips in blocks of `n`. There are enough blocks, and none starts behind the end. -/
theorem short_run_on (step : ℤ → σ → σ) (a : ℤ) (s : σ) {m n t : ℕ} (enough : t ≤ n * m) (few : ∀ b < m, n * b ≤ t) :
    carried (fun b s => carried (fun r => step (a + n * b + r)) 0 s (min n (t - n * b.toNat))) 0 s m = carried step a s t := by
  have all : ∀ j ≤ m, ∑ b ∈ Finset.range j, min n (t - n * b) = min t (n * j) := fun j => by
    induction j with
    | zero => simp
    | succ j ih => intro hj; rw [Finset.sum_range_succ, ih (by omega), mul_add, mul_one]; have := few j (by omega); omega
  have := blocks_run_on (step := step) (inner := fun b r => step (a + n * b + r)) (off := fun b => a + n * b) (len := fun b => min n (t - n * b)) s m
    (fun b hb => by have := few (b + 1) hb; rw [mul_add, mul_one] at this; rw [min_eq_left (by omega)]; push_cast; ring) fun _ _ _ _ _ => rfl
  rw [all m le_rfl, min_eq_left enough, Nat.cast_zero, mul_zero, add_zero] at this
  rw [← this]
  exact carried_inside 0 s m fun b low _ s => by rw [Int.toNat_of_nonneg low]

/-- **From the nest to the loop.** Any nest of `m` blocks of `n` trips is one loop of `m * n`, with `k / n` for the outer trip and `k % n` for the inner. The
step may read the two trips in any way. -/
theorem nest_as_loop (inner : ℤ → ℤ → σ → σ) (s : σ) (m n : ℕ) :
    carried (fun b s => carried (inner b) 0 s n) 0 s m = carried (fun k => inner (k / n) (k % n)) 0 s (m * n) := by
  rw [← digits_run_on]
  refine carried_inside 0 s m fun b _ _ s => carried_inside 0 s n fun r low high s => ?_
  have ⟨q, e⟩ := (Int.ediv_emod_unique (a := 0 + n * b + r) (b := n) (r := r) (q := b) (by omega)).2 ⟨by ring, low, by omega⟩
  rw [q, e]

/-- The loops of some digits, the outermost first, where the trips around them have given `k` so far. The state runs on through all of them. -/
def running (step : ℤ → σ → σ) : List ℕ → ℤ → σ → σ
  | [], k => step k
  | n :: l, k => fun s => carried (fun b => running step l (k * n + b)) 0 s n
/-- **Any number of digits.** -/
theorem radices_run_on (step : ℤ → σ → σ) : ∀ (l : List ℕ) (k : ℤ) (s : σ), running step l k s = carried step (k * l.prod) s l.prod
  | [], k, s => by simp [running, carried]
  | n :: l, k, s => by
    simp only [running, List.prod_cons]
    rw [← digits_run_on step]
    refine carried_inside 0 s n fun b _ _ s => ?_
    have := carried_moved step 0 ((k * n + b) * l.prod) s l.prod
    rw [zero_add] at this
    rw [radices_run_on step l, ← this]
    exact congrArg (carried · 0 s _) (funext fun r => by push_cast; congr 1; ring)
end

/-- **A fold of folds,** each block started again at `e`: for an operation with no order, and a start that takes itself in, as 0 in a sum, 1 in a
product and any number in a maximum. The operations stand in other brackets, so a type that rounds can give another number. -/
theorem fold_of_folds {M : Type} (op : M → M → M) [Std.Commutative op] [Std.Associative op] {e : M} (start : op e e = e) (f : ℤ → M) (n : ℕ) :
    ∀ m : ℕ, ((Multiset.range m).map fun b : ℕ => ((Multiset.range n).map fun r : ℕ => f (n * b + r)).fold op e).fold op e =
      ((Multiset.range (m * n)).map fun k : ℕ => f k).fold op e
  | 0 => by simp
  | m + 1 => by
    have two : Multiset.range ((m + 1) * n) = Multiset.range (m * n) + (Multiset.range n).map (m * n + ·) := by
      rw [add_mul, one_mul, Multiset.range_add]
    rw [Multiset.range_succ, Multiset.map_cons, Multiset.fold_cons_left, fold_of_folds op start f n m, two, Multiset.map_add, Multiset.map_map,
      Std.Commutative.comm (op := op)]
    have := Multiset.fold_add (op := op) e e ((Multiset.range (m * n)).map fun k : ℕ => f k) ((Multiset.range n).map fun r : ℕ => f (n * m + r))
    rw [start] at this
    rw [← this]
    exact congrArg (fun l => Multiset.fold op e (_ + l)) (Multiset.map_congr rfl fun r _ => by simp [mul_comm])

/-! ### What goes wrong -/
namespace FoldDigits
/-- **The fold may not be read between the two loops.** Over 2 blocks of 2 trips, each trip adds what the fold held at the start of its block and 1, or
what it holds now and 1. -/
example : let now := carried (fun _ s => carried (fun _ s => s + (s + 1)) 0 s 2) 0 (0 : ℤ) 2
    let ahead := carried (fun _ s => let v := s; carried (fun _ s => s + (v + 1)) 0 s 2) 0 (0 : ℤ) 2
    now = 15 ∧ ahead = 8 := by decide
/-- **The steps have to be those of digits.** `3 * b + r` over 2 blocks of 4 takes the trip 3 twice. -/
example : carried (fun b s => carried (fun r s => s + (3 * b + r)) 0 s 4) 0 (0 : ℤ) 2 = 24 ∧ carried (fun k s => s + k) 0 (0 : ℤ) 8 = 28 := by decide
/-- **A fold of folds is another number where a type rounds:** here whole numbers to 8, and even ones from there on. The terms are 8, 0, 1 and 1. One loop
loses each 1, and so does the nest that runs on. With blocks of 2 that start again the two are added first. -/
example : let r (x : ℤ) := if x < 8 then x else x / 2 * 2; let x (k : ℤ) : ℤ := if k = 0 then 8 else if k = 1 then 0 else 1
    let block (b s : ℤ) := carried (fun t s => r (s + x (2 * b + t))) 0 s 2
    carried (fun k s => r (s + x k)) 0 0 4 = 8 ∧ carried block 0 0 2 = 8 ∧ carried (fun b s => r (s + block b 0)) 0 0 2 = 10 := by decide
end FoldDigits
end NormalForm.Core
