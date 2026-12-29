import NormalForm.Core.TwistRecipes

/-!
# A variance from its law

It is written down from the law of a square, and held against the recipe that a person wrote. Then what goes wrong when a part is held
against another number than its own result. The softmax recipe needs no such comparison: it is the one that its law gives
(`Core/TwistRecipes`).
-/
namespace NormalForm.Core.Shift
open Rounding (Grouping)
open Twist (fold fold_sum sum_pair Recipe variance)

/-! ### A variance: the values of the written recipe, in another text

With all weights 1 it is the variance, and with weights it is the weighted one. The first loop finds the sum and the weight. -/

section
variable {ι K : Type} [Field K] (w x : ι → K)

def moments (i : ι) : K × K := (w i * x i, w i)
def mean (p : K × K) : K := p.1 / p.2

theorem moments_total (o : Grouping ι) :
    fold (· + ·) (moments w x) o = ((o.leaves.map fun i => w i * x i).sum, (o.leaves.map w).sum) := by rw [fold_sum, sum_pair]; rfl

/-- **What the three members come to.** The first is the weight, which the first loop has already. **The second is always nought.** Only
the third is new, so the state is the sum, the weight and the sum of the squares. The mean is no member: it is a quotient of the first
loop. -/
theorem variance_state (o : Grouping ι) (h : (fold (· + ·) (moments w x) o).2 ≠ 0) :
    let p := fold (· + ·) (moments w x) o
    fold ((square w x).combine (· + ·) mean) ((square w x).inject (moments w x) mean) o =
      (p, p.2, 0, (o.leaves.map fun i => w i * (x i - mean p) ^ 2).sum) := by
  intro p
  have plain (c : K) (l : List ι) : (l.map fun i => w i * (x i - c)).sum = (l.map fun i => w i * x i).sum - c * (l.map w).sum := by
    induction l with | nil => simp | cons _ _ h => simp only [List.map_cons, List.sum_cons, h]; ring
  have sum : (o.leaves.map fun i => w i * x i).sum = p.1 := (congrArg Prod.fst (moments_total w x o)).symm
  have weight : (o.leaves.map w).sum = p.2 := (congrArg Prod.snd (moments_total w x o)).symm
  rw [Law.one_pass]
  refine Prod.ext rfl ((sum_pair _ _).trans (Prod.ext weight ((sum_pair _ _).trans (Prod.ext ((plain _ _).trans ?_) rfl))))
  rw [sum, weight]; exact sub_eq_zero.2 (div_mul_cancel₀ _ h).symm

/-- **The derived combine has the values of Welford's,** on the states that parts hold, where no part has weight 0. The derived one adds
`n * (mean - new mean)²` of both sides. Welford's has one correction, and it updates the mean in place of dividing again. -/
theorem variance_combine {S n q S' n' q' : K} (hn : n ≠ 0) (hn' : n' ≠ 0) (both : n + n' ≠ 0) :
    let δ := mean (S', n') - mean (S, n)
    let new := (square w x).combine (· + ·) mean ((S, n), n, 0, q) ((S', n'), n', 0, q')
    new = ((S + S', n + n'), n + n', 0, q + q' + δ * δ * (n * n' / (n + n'))) ∧ mean new.1 = mean (S, n) + δ * (n' / (n + n')) := by
  constructor
  · ext <;> simp only [Law.combine, square, mean, LinearMap.coe_mk, AddHom.coe_mk, Prod.mk_add_mk] <;> field_simp <;> ring
  · simp only [Law.combine, mean, Prod.mk_add_mk]; field_simp; ring

/-- What the variance recipe keeps of a derived state: the sum, the count, the mean and the sum of the squares. -/
def kept (s : (K × K) × K × K × K) : K × K × K × K := (s.1.1, s.1.2, mean s.1, s.2.2.2)

/-- **Item by item and part by part the derived reduction is the variance recipe,** where every weight is 1 and no part is empty. -/
theorem variance_derived [LinearOrder K] [IsStrictOrderedRing K] :
    let L := square (fun _ => 1) x
    (∀ i, kept (L.inject (moments (fun _ => 1) x) mean i) = (variance x).inject (some i)) ∧
      ∀ (S q S' q' : K) (n n' : ℕ), n ≠ 0 → n' ≠ 0 →
        kept (L.combine (· + ·) mean ((S, n), n, 0, q) ((S', n'), n', 0, q')) =
          (variance x).combine (kept ((S, n), n, 0, q)) (kept ((S', n'), n', 0, q')) := by
  refine ⟨fun i => by simp [kept, Law.inject, moments, mean, square, variance, Recipe.inject, Twist.moments],
    fun S q S' q' n n' hn hn' => ?_⟩
  have one : (1 : K) ≤ n + n' := by exact_mod_cast (Nat.one_le_iff_ne_zero.2 hn).trans (Nat.le_add_right n n')
  have ⟨state, mid⟩ := variance_combine (fun _ => 1) x (S := S) (q := q) (S' := S') (q' := q') (n := (n : K)) (n' := n')
    (by exact_mod_cast hn) (by exact_mod_cast hn') (by positivity)
  rw [kept, mid, state]
  simp [variance, kept, max_eq_left one]

end

/-! ### The choice that the numbers do not make

The kernel divides by a literal, the length of its loop. Read as that number in every part, it gives a one-pass form that is right, and
whose parts are not held against their own mean: the second member is not nought on the way, and as floats the large sums cancel at the
end. Read as the number of items of the part, it gives the form above. -/
namespace Examples

def one : ℚ → ℚ := fun _ => 1
def L := square one id
def left : Grouping ℚ := .two (.one 101) (.one 102)
def whole : Grouping ℚ := .two left (.two (.one 99) (.one 98))
/-- Each part against its own mean, and against its sum over the literal 4. -/
def own (o : Grouping ℚ) : ℚ := mean (fold (· + ·) (moments one id) o)
def literal (o : Grouping ℚ) : ℚ := (fold (· + ·) (moments one id) o).1 / 4
#guard L.held own whole = (4, 0, 10) ∧ L.held literal whole = (4, 0, 10)
#guard L.held own left = (2, 0, 1 / 2) ∧ L.held literal left = (2, 203 / 2, 41213 / 8)

/-- The entropy of a softmax, with a power of two for `exp`, on whole scores: the sum of the weights, and the sum of each times `s - m`. -/
def H := entropy Twist.Examples.exponential_two (Int.castAddHom ℚ) id
#guard fold (H.combine max id) (H.inject id id) (.two (.two (.one 1) (.one 3)) (.one 2)) = (3, 1 + 1 / 4 + 1 / 2, -2 / 4 - 1 / 2)

end Examples

end NormalForm.Core.Shift
