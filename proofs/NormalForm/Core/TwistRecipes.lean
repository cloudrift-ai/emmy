import Mathlib.Analysis.Complex.Exponential
import NormalForm.Core.Shift

/-!
# The two recipes: a softmax with attention, and a variance

Each is the combine that the compiler runs. The theorem of each says that its one pass gives the values of the loops that the kernel
was written in, for every list of items, in every order and grouping. An item is `none` where a part of the reduction starts empty: it
is the state that the compiler starts from, and an item like any other.
-/
namespace NormalForm.Core.Twist
open Rounding (Grouping)

/-- What the items of a grouping are, with the empty parts left out. -/
def items {α : Type} (o : Grouping (Option α)) : List α := o.leaves.reduceOption

/-- An empty part adds nothing. -/
theorem sum_items {α S : Type} [AddCommMonoid S] {f : Option α → S} (empty : f none = 0) (o : Grouping (Option α)) :
    (o.leaves.map f).sum = ((items o).map fun i => f (some i)).sum := by
  unfold items; induction o.leaves with
  | nil => rfl
  | cons i l h => cases i <;> simp [h, empty, List.reduceOption]

/-! ### Softmax and attention -/

theorem exponential_exp : Exponential Real.exp := ⟨Real.exp_add, Real.exp_zero⟩

section
variable {ι A K V : Type} [AddCommGroup A] [LinearOrder A] [Field K] [AddCommGroup V] [Module K V]
variable {E : A → K} (law : Exponential E) (low : A) (score : ι → A) (value : ι → V)

/-- An item as the kernel's reduction takes it in: its score and its value. The start has the score `low` and no value. -/
def scored : Option ι → A × V
  | none => (low, 0)
  | some i => (score i, value i)

/-- **The softmax recipe,** written down from the law of `exp`. The state is the maximum so far, and the sum of
`exp(score - maximum) * value`. A value is a vector: with the values 1 the sum is that of the weights, and with `(1, v)` it is what
attention needs. The maximum starts from `low`. -/
def softmax : Recipe (Option ι) (A × V) (A × V) :=
  (Shift.exponential law (fun i => (scored low score value i).1) fun i => (scored low score value i).2).recipe
    (fun i => (scored low score value i).1) max id 0

/-- The combine as the kernel runs it: both sums are scaled to the new maximum, and added. -/
theorem softmax_combine (x y : A × V) : (softmax law low score value).combine x y =
    let m := max x.1 y.1; (m, E (x.1 - m) • x.2 + E (y.1 - m) • y.2) := rfl

/-- No `exp` is taken of an item. -/
theorem softmax_inject : (softmax law low score value).inject = scored low score value := by
  rw [softmax, Shift.Law.recipe_inject]; funext i; simp [Shift.Law.inject, Shift.exponential, law.zero]

/-- The kernel's first loop: the maximum of the scores, from `low` on. -/
def top (l : List ι) : A := (l.map score).foldr max low
/-- The kernel's second loop, which reads the maximum. -/
def weighted (E : A → K) (l : List ι) : V := (l.map fun i => E (score i - top low score l) • value i).sum

/-- **The softmax recipe is right.** One pass gives the maximum and the sum that reads it. It is asked that some part of the reduction
starts from `low`, as the kernel's maximum does. -/
theorem softmax_right (o : Grouping (Option ι)) (starts : none ∈ o.leaves) {l : List ι} (perm : (items o).Perm l) :
    fold (softmax law low score value).combine (scored low score value) o = (top low score l, weighted low score value E l) := by
  let first (i : Option ι) := (scored low score value i).1
  have below (c : A) : fold max first o ≤ c ↔ ∀ i ∈ o.leaves, first i ≤ c := by
    clear starts perm; induction o <;> simp_all [fold, Grouping.leaves, or_imp, forall_and]
  have below' (l : List ι) (c : A) : top low score l ≤ c ↔ low ≤ c ∧ ∀ i ∈ l, score i ≤ c := by
    clear perm; induction l <;> simp_all [top, and_left_comm]
  have m : fold max first o = top low score l := eq_of_forall_ge_iff fun c => by
    rw [below, below']; simp [← perm.mem_iff, items, List.reduceOption, Option.forall, first, scored, starts]
  rw [← softmax_inject law, softmax, Shift.Law.recipe_inject]
  refine (Shift.Law.one_pass _ _ _ _ o).trans (Prod.ext m ?_)
  change (o.leaves.map fun i => E (first i - fold max first o) • (scored low score value i).2).sum = _
  rw [m, sum_items (by simp [scored]), (perm.map _).sum_eq]; rfl

/-- **The quotient stands behind the loop:** with `(1, value)` for the value, the sum has the sum of the weights, and beside it the shares. -/
theorem shares_sum (weight : ι → K) (l : List ι) :
    let d := (l.map weight).sum; let s := (l.map fun i => weight i • ((1 : K), value i)).sum
    s.1 = d ∧ d⁻¹ • s.2 = (l.map fun i => (weight i / d) • value i).sum := by
  intro d s
  simp [s, d, sum_pair, ← outside, smul_smul, div_eq_inv_mul]

/-- **Attention.** The kernel has three loops: the maximum `m`, the sum `d` of `exp(score - m)`, and the sum of
`exp(score - m) / d * value`. One pass gives all of it, with one quotient behind the loop. -/
theorem attention_right (o : Grouping (Option ι)) (starts : none ∈ o.leaves) {l : List ι} (perm : (items o).Perm l) :
    let state := fold (softmax law low score fun i => ((1 : K), value i)).combine (scored low score fun i => ((1 : K), value i)) o
    let m := top low score l; let d := (l.map fun i => E (score i - m)).sum
    state.1 = m ∧ state.2.1 = d ∧ d⁻¹ • state.2.2 = (l.map fun i => (E (score i - m) / d) • value i).sum := by
  intro state m d
  rw [show state = _ from softmax_right law low score _ o starts perm]
  exact ⟨rfl, shares_sum value (fun i => E (score i - m)) l⟩

/-- **Attention with no start.** This one does not ask that a part starts from the kernel's own low number: the maximum is that of the
items. -/
theorem attention (o : Grouping ι) :
    let L := Shift.exponential law score fun i => ((1 : K), value i)
    let state := fold (L.combine max id) (L.inject score id) o
    let m := fold max score o; let d := (o.leaves.map fun i => E (score i - m)).sum
    state.1 = m ∧ state.2.1 = d ∧ d⁻¹ • state.2.2 = (o.leaves.map fun i => (E (score i - m) / d) • value i).sum := by
  intro L state m d
  rw [show state = _ from L.one_pass _ _ _ o]
  exact ⟨rfl, shares_sum value (fun i => E (score i - m)) o.leaves⟩

end

/-! ### A variance -/

section
variable {ι K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] (x : ι → K)

/-- The count, the sum and the sum of squares of one item. -/
def moments : Option ι → ℕ × K × K
  | none => 0
  | some i => (1, x i, x i ^ 2)

omit [LinearOrder K] [IsStrictOrderedRing K] in
theorem moments_sum (o : Grouping (Option ι)) :
    fold (· + ·) (moments x) o = ((items o).length, ((items o).map x).sum, ((items o).map fun i => x i ^ 2).sum) := by
  rw [fold_sum, sum_items rfl, sum_pair, sum_pair]; simp [moments]

/-- **The variance recipe** (Welford). The state is the sum, the count, the mean, and the sum of the squared distances from the mean. The
plain state has the count, the sum and the sum of squares. The divisor is held at 1 or more, so two empty parts give an empty part. -/
def variance : Recipe (Option ι) (ℕ × K × K) (K × K × K × K) where
  lift := moments x
  plain := (· + ·)
  twist := fun (n, t, w) => (t, n, t / n, w - t ^ 2 / n)
  combine := fun (g, n, m, q) (g', n', m', q') => let d := m' - m; let c := max (n + n') 1
    (g + g', n + n', m + d * (n' / c), q + q' + d * d * (n * n' / c))
  agrees l r := by
    have empty (o : Grouping (Option ι)) (h : (items o).length = 0) :
        ((items o).map x).sum = 0 ∧ ((items o).map fun i => x i ^ 2).sum = 0 := by simp [List.length_eq_zero_iff.1 h]
    have pl := empty l; have pr := empty r
    simp only [moments_sum]
    generalize (items l).length = n, ((items l).map x).sum = t, ((items l).map fun i => x i ^ 2).sum = w at *
    generalize (items r).length = n', ((items r).map x).sum = t', ((items r).map fun i => x i ^ 2).sum = w' at *
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · obtain ⟨rfl, rfl⟩ := pl rfl
      rcases Nat.eq_zero_or_pos n' with rfl | hn'
      · obtain ⟨rfl, rfl⟩ := pr rfl; simp
      · have one : (1 : K) ≤ n' := by exact_mod_cast hn'
        have : (n' : K) ≠ 0 := by positivity
        simp [max_eq_left one, this]
    · have one : (1 : K) ≤ n := by exact_mod_cast hn
      have ne : (n : K) ≠ 0 := by positivity
      rcases Nat.eq_zero_or_pos n' with rfl | hn'
      · obtain ⟨rfl, rfl⟩ := pr rfl; simp
      · have ne' : (n' : K) ≠ 0 := by positivity
        have both : (n + n' : K) ≠ 0 := by positivity
        have large : (1 : K) ≤ n + n' := le_add_of_le_of_nonneg one (by positivity)
        simp only [Nat.cast_add, max_eq_left large, Prod.mk.injEq, true_and]
        constructor <;> field_simp <;> ring

/-- **The variance recipe is right.** The kernel has two loops: the sum `S`, and then the sum of `(x - S / N)²`, where `N` is **the number
of items folded**. One pass gives both. -/
theorem variance_right (o : Grouping (Option ι)) {l : List ι} (perm : (items o).Perm l) :
    let S := (l.map x).sum; let N : K := l.length
    fold (variance x).combine (variance x).inject o = (S, N, S / N, (l.map fun i => (x i - S / N) ^ 2).sum) := by
  intro S N
  have squares (m : K) : (l.map fun i => (x i - m) ^ 2).sum = (l.map fun i => x i ^ 2).sum - 2 * m * S + N * m ^ 2 := by
    unfold S N; clear perm S N
    induction l with
    | nil => simp
    | cons i l h => simp only [List.map_cons, List.sum_cons, List.length_cons, h]; push_cast; ring
  rw [Recipe.one_pass]
  change (variance x).twist (fold (· + ·) (moments x) o) = _
  rw [moments_sum, perm.length_eq, (perm.map _).sum_eq, (perm.map _).sum_eq, squares]
  rcases eq_or_ne N 0 with h | h
  · have : l = [] := by simpa [N] using h
    simp [this, variance, S, N]
  · refine Prod.ext rfl (Prod.ext rfl (Prod.ext rfl ?_))
    change _ - S ^ 2 / N = _
    field_simp; ring
end

/-! ### Both on rationals

`exp` has no value on rationals, so a power of two stands in for it: it has the two laws. The scores are whole numbers. -/
namespace Examples

def two (k : ℤ) : ℚ := 2 ^ k
theorem exponential_two : Exponential two := ⟨fun a b => zpow_add₀ two_ne_zero a b, zpow_zero 2⟩

/-- Scores with their values. -/
def l : List (ℤ × ℚ) := [(3, 5), (-2, 7), (4, -1), (0, 2)]
/-- They are folded in another order, in parts, and three of the parts start empty. -/
def o : Grouping (Option (ℤ × ℚ)) :=
  .two (.two (.two (.one none) (.one (some (4, -1)))) (.two (.one none) (.one none)))
    (.two (.one (some (0, 2))) (.two (.one (some (3, 5))) (.one (some (-2, 7)))))
#guard decide ((items o).Perm l) ∧ none ∈ o.leaves

/-- The softmax recipe with the value 1 beside the value of the item: attention. -/
def one : Recipe (Option (ℤ × ℚ)) (ℤ × ℚ × ℚ) (ℤ × ℚ × ℚ) := softmax exponential_two (-100) Prod.fst fun i => (1, i.2)
def enter : Option (ℤ × ℚ) → ℤ × ℚ × ℚ := scored (-100) Prod.fst fun i => (1, i.2)
def state := fold one.combine enter o
/-- The kernel's three loops. -/
def m : ℤ := (l.map Prod.fst).foldr max (-100)
def d : ℚ := (l.map fun i => two (i.1 - m)).sum
def attended : ℚ := (l.map fun i => two (i.1 - m) / d * i.2).sum
#guard state = (m, d, d * attended) ∧ m = 4 ∧ d = 101 / 64
-- The start is needed where every score is below it: the kernel's maximum is then the start.
#guard fold one.combine enter (.one (some (-200, 1))) = (-200, 1, 1)
#guard fold one.combine enter (.two (.one none) (.one (some (-200, 1)))) = (-100, two (-100), two (-100))

/-- The kernel's two loops of a variance, with any divisor. -/
def distances (N : ℚ) (l : List ℚ) : ℚ := (l.map fun x => (x - l.sum / N) ^ 2).sum
def welford (o : Grouping (Option ℚ)) := fold (variance id).combine (variance id).inject o
def few : Grouping (Option ℚ) :=
  .two (.two (.one (some 4)) (.one none)) (.two (.two (.one none) (.one none)) (.two (.one (some 1)) (.one (some (-3 / 2)))))
#guard welford few = (7 / 2, 3, 7 / 6, distances 3 [1, 4, -3 / 2])
-- The divisor has to be the number of items.
#guard welford few ≠ (7 / 2, 3, 7 / 6, distances 4 [1, 4, -3 / 2])
#guard welford (.two (.one none) (.one none)) = 0

/-- Over the real numbers, with `exp` itself and values of any width. -/
example {D : ℕ} (low : ℝ) (score : ℕ → ℝ) (value : ℕ → Fin D → ℝ) (o : Grouping (Option ℕ))
    (starts : none ∈ o.leaves) {l : List ℕ} (perm : (items o).Perm l) := attention_right exponential_exp low score value o starts perm

end Examples

end NormalForm.Core.Twist
