import Mathlib.Data.Int.Order.Lemmas
import Mathlib.Data.Fin.VecNotation
import NormalForm.Core.RunningSum

/-!
# A loop of several folds that read each other

A trip makes a new state of the old one: a value for each fold of the loop, computed from what the trips ahead left (`carried`). A key tells each
fold by itself. `own_folds` says what it has to tell: **what the loop leaves in a fold is told by the folds that it reads, and those that they read,**
and by none of the others. The same statement allows any numbering of them, so their order is no part of the value.

- `cut_own`: two loops, the second going on from the first, are one loop *for a fold* if the folds that it reads go on. The others may not.
- `plain_fold`, `plain_total`: a fold that only takes in terms that read no fold is a plain reduction, for any operation with no order.
- `carried_still`: a step that does not read the trip is one from any trip on.
- `twins`: two folds that start as one and make one of one are one.
- `rounded_maximum`: a maximum may be brought into its type at each trip or once, if the type keeps the order. A type that wraps does not, and a sum
  that is rounded has no such law.
-/
namespace NormalForm.Core

/-- **What a state is seen through.** If each trip can be done on what `φ` keeps of the state, so can the loop. It is asked at the trips of the loop
alone, so a step may be written in a way that is right only in the range. -/
theorem carried_through {σ τ : Type} {step : ℤ → σ → σ} {step' : ℤ → τ → τ} (φ : σ → τ) (a : ℤ) (s : σ) :
    ∀ n : ℕ, (∀ k, a ≤ k → k < a + n → ∀ s, φ (step k s) = step' k (φ s)) → φ (carried step a s n) = carried step' a (φ s) n
  | 0, _ => rfl
  | n + 1, one => by
    rw [carried, carried, one _ (by omega) (by push_cast; omega),
      carried_through φ a s n fun k low high => one k low (by push_cast; omega)]

/-- **A step that does not read the trip** is one from any trip on. So where such a loop starts is no part of what it computes, and two of them, the
second going on from the first, are one loop whatever their ranges say. -/
theorem carried_still {σ : Type} {step : ℤ → σ → σ} (still : ∀ k l s, step k s = step l s) (a b : ℤ) (s : σ) :
    ∀ n, carried step a s n = carried step b s n
  | 0 => rfl
  | n + 1 => by rw [carried, carried, carried_still still a b s n, still]

section Folds
variable {ι κ M : Type}

/-- **A total is told by its own folds.** `e` gives the folds that are kept, each its place in the loop, and `step'` is the step of those alone. So
the folds may be left out that none of the kept ones reads, and the kept ones may stand in any order. -/
theorem own_folds {step : ℤ → (ι → M) → ι → M} {step' : ℤ → (κ → M) → κ → M} (e : κ → ι) (a : ℤ) (s : ι → M) (n : ℕ)
    (one : ∀ k, a ≤ k → k < a + n → ∀ s j, step k s (e j) = step' k (s ∘ e) j) (j : κ) :
    carried step a s n (e j) = carried step' a (s ∘ e) n j :=
  congrFun (carried_through (· ∘ e) a s n fun k low high s => funext (one k low high s)) j

/-- The folds `S` read no fold but those in `S`. -/
def Closed (step : ℤ → (ι → M) → ι → M) (S : Set ι) : Prop := ∀ k s s', (∀ j ∈ S, s j = s' j) → ∀ i ∈ S, step k s i = step k s' i
/-- What the other folds start from says nothing of those in `S`. -/
theorem closed_total {step : ℤ → (ι → M) → ι → M} {S : Set ι} (closed : Closed step S) (a : ℤ) {s s' : ι → M} (same : ∀ j ∈ S, s j = s' j) :
    ∀ n, ∀ i ∈ S, carried step a s n i = carried step a s' n i
  | 0 => same
  | n + 1 => closed _ _ _ (closed_total closed a same n)
/-- **A loop that is cut is one loop for a fold if the folds that it reads go on:** each of them starts the second part from what the first part left
in it. Nothing is asked of the folds that it does not read. -/
theorem cut_own {step : ℤ → (ι → M) → ι → M} {S : Set ι} (closed : Closed step S) (a : ℤ) {s s' : ι → M} {m : ℕ}
    (goes : ∀ j ∈ S, s' j = carried step a s m j) (n : ℕ) : ∀ i ∈ S, carried step (a + m) s' n i = carried step a s (m + n) i :=
  fun i hi => (closed_total closed _ goes n i hi).trans (congrFun (carried_cut step a s m n) i).symm

/-- Two folds that start as one and make one of one are one. -/
theorem twins {step : ℤ → (ι → M) → ι → M} {i j : ι} (one : ∀ k s, s i = s j → step k s i = step k s j) (a : ℤ) {s : ι → M} (start : s i = s j) :
    ∀ n, carried step a s n i = carried step a s n j
  | 0 => start
  | n + 1 => one _ _ (twins one a start n)
end Folds

section Plain
variable {M : Type} (op : M → M → M) [Std.Commutative op] [Std.Associative op]

/-- **A fold that reads no fold is a plain reduction** of what it started from and of its terms. A sum is one too, where nothing is rounded. -/
theorem plain_fold (t : ℤ → M) (a : ℤ) (s : M) : ∀ n, carried (fun k s => op s (t k)) a s n = ((Multiset.range n).map fun k : ℕ => t (a + k)).fold op s
  | 0 => rfl
  | n + 1 => by rw [carried, plain_fold t a s n, Multiset.range_succ, Multiset.map_cons, Multiset.fold_cons_left, Std.Commutative.comm (op := op)]
/-- The same for one fold of a loop, whatever the others do. -/
theorem plain_total {ι : Type} {step : ℤ → (ι → M) → ι → M} {i : ι} {t : ℤ → M} (own : ∀ k s, step k s i = op (s i) (t k)) (a : ℤ) (s : ι → M) (n : ℕ) :
    carried step a s n i = ((Multiset.range n).map fun k : ℕ => t (a + k)).fold op (s i) :=
  (carried_through (fun s => s i) a s n fun k _ _ s => own k s).trans (plain_fold op t a (s i) n)
end Plain

/-- **A maximum may be brought into its type at each trip, or once.** `r` brings a number into the type: it keeps the order, and what is in the type
stays. -/
theorem rounded_maximum {M : Type} [LinearOrder M] {r : M → M} (order : Monotone r) (stays : ∀ x, r (r x) = r x) (t : ℤ → M) (a : ℤ) (s : M) (n : ℕ) :
    carried (fun k s => r (max s (t k))) a (r s) n = r (((Multiset.range n).map fun k : ℕ => t (a + k)).fold max s) := by
  rw [← plain_fold max t a s n]
  exact (carried_through r a s n fun k _ _ s => by rw [order.map_max, order.map_max, stays]).symm

/-! ### What goes wrong without a condition -/
namespace OwnFolds
/-- The join of partial results: fold 0 is a running maximum, and fold 1 adds the maximum so far. -/
def join (t : ℤ → ℤ) (k : ℤ) (s : Fin 2 → ℤ) : Fin 2 → ℤ := ![max (s 0) (t k), s 1 + s 0]
def terms (k : ℤ) : ℤ := if k = 0 then 5 else 1
/-- The maximum reads itself alone, and the sum reads both. -/
example (t : ℤ → ℤ) : Closed (join t) {0} := by rintro k s s' h i rfl; simp [join, h 0 rfl]
/-- **To look at the fold alone is not enough.** The sum goes on from the first part, and the maximum that it reads starts again: that is not the whole
loop, though the sum starts where it stopped. -/
example : let whole := carried (join terms) 0 ![0, 0] 4 1; let first := carried (join terms) 0 ![0, 0] 2
    whole = 15 ∧ carried (join terms) 2 first 2 1 = 15 ∧ carried (join terms) 2 ![0, first 1] 2 1 = 6 := by decide
/-- **A type that wraps does not keep the order:** 100, 200 and 0 at 8 bits. At each trip 200 is -56, and 0 is more than that. -/
example : let r (x : ℤ) := (x + 128) % 256 - 128; let t (k : ℤ) : ℤ := if k = 0 then 100 else if k = 1 then 200 else 0
    carried (fun k s => r (max s (t k))) 0 (-128) 3 = 0 ∧ r (((Multiset.range 3).map fun k : ℕ => t (0 + k)).fold max (-128)) = -56 := by decide
/-- **A sum that is rounded at each trip is not the sum rounded once:** 1 and 1 where only even numbers are in the type. -/
example : let r (x : ℤ) := x / 2 * 2
    carried (fun _ s => r (s + 1)) 0 0 2 = 0 ∧ r (((Multiset.range 2).map fun _ => (1 : ℤ)).fold (· + ·) 0) = 2 := by decide
end OwnFolds
end NormalForm.Core
