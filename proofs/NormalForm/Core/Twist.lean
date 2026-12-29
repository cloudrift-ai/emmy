import Mathlib.Logic.Equiv.Basic
import NormalForm.Core.RoundingStrict

/-!
# Secretly associative operations

A loop that reads the result of another loop looks as if it had to wait for it: `exp(s - m)` needs the maximum `m` of all `s`.
Some such pairs are one reduction over a richer state, and its combine may be grouped in any way. A *recipe* says how. It has a
plain state, where every part is a maximum or a sum, and a *twist*, which takes a plain state to the one that the kernel keeps.

What makes it right is one equation, `agrees`: the combine that the kernel runs does on twisted states what the plain one does on
plain states. The kernel never goes back to a plain state: for a softmax that is where it would overflow.
-/
namespace NormalForm.Core.Twist
open Rounding (Grouping)

/-- A reduction, grouped so. -/
def fold {α S : Type} (combine : S → S → S) (inject : α → S) : Grouping α → S
  | .one a => inject a
  | .two l r => combine (fold combine inject l) (fold combine inject r)

/-- A sum is that of the items, however it is grouped. -/
theorem fold_sum {α S : Type} [AddCommMonoid S] (f : α → S) (o : Grouping α) : fold (· + ·) f o = (o.leaves.map f).sum := by
  induction o <;> simp_all [fold, Grouping.leaves]

/-- **A recipe.** `agrees` is asked of the states that some items reach. -/
structure Recipe (Item Plain State : Type) where
  /-- One item as a plain state. -/
  lift : Item → Plain
  plain : Plain → Plain → Plain
  twist : Plain → State
  /-- The combine as the kernel runs it. -/
  combine : State → State → State
  agrees (l r : Grouping Item) : twist (plain (fold plain lift l) (fold plain lift r)) =
    combine (twist (fold plain lift l)) (twist (fold plain lift r))

variable {Item Plain State : Type}

/-- What one item enters the kernel's reduction as. -/
def Recipe.inject (r : Recipe Item Plain State) (i : Item) : State := r.twist (r.lift i)

/-- **One pass, however it is grouped, is the twist of the plain reduction.** -/
theorem Recipe.one_pass (r : Recipe Item Plain State) (o : Grouping Item) :
    fold r.combine r.inject o = r.twist (fold r.plain r.lift o) := by
  induction o with
  | one => rfl
  | two _ _ hl hr => rw [fold, hl, hr, fold, r.agrees]

/-- **How a recipe is found.** Take any associative combine and any bijection `ψ`. There is one combine that `ψ` takes the plain one to,
and it is associative (transport of structure). Softmax: `(m, D)` goes to `(m, D * exp(-m))`. Variance: `(n, T, W)` goes to
`(n, T / n, W - T² / n)`. A person then writes that combine so that it is stable, and `agrees` is what is left to check. -/
theorem carried {plain : Plain → Plain → Plain} [Std.Associative plain] (ψ : Plain ≃ State) {combine : State → State → State}
    (agrees : Function.Semiconj₂ ψ plain combine) :
    Std.Associative combine ∧ ∀ x y, combine x y = ψ (plain (ψ.symm x) (ψ.symm y)) :=
  ⟨agrees.isAssociative_right ψ.surjective, fun x y => by rw [agrees.eq]; simp⟩

/-- **A factor that does not move with the loop may stand outside of the sum.** Both recipes need it ahead of a match, as for
`weight * v / d`. The compiler tries it there and keeps it only where the recipe then matches: any other sum keeps its factor. It is
exact on numbers. On floats `Grouping.factor_cost` bounds it for one factor, so several are bounded one after the other. It is no law of
the table, and joins no two kernels. -/
theorem outside {K V ι : Type} [Semiring K] [AddCommMonoid V] [Module K V] (c : K) (f : ι → V) (l : List ι) :
    (l.map fun i => c • f i).sum = c • (l.map f).sum := by
  rw [List.smul_sum, List.map_map]; rfl

/-- The sum of pairs is the pair of the sums. -/
theorem sum_pair {ι S T : Type} [AddMonoid S] [AddMonoid T] (f : ι → S × T) (l : List ι) :
    (l.map f).sum = ((l.map fun i => (f i).1).sum, (l.map fun i => (f i).2).sum) := by
  induction l <;> simp_all [Prod.ext_iff]

/-- **What a recipe asks of `exp`,** as a hypothesis. No table and no pass has it, so it joins no two kernels: for the laws, and so for
which kernel it is, `exp` stays opaque. -/
structure Exponential {A K : Type} [AddMonoid A] [MulOneClass K] (E : A → K) : Prop where
  add a b : E (a + b) = E a * E b
  zero : E 0 = 1

/-! A small one: growth by `x` and then by `y` is growth by `x + y + x * y`. That is a product, seen through `p - 1`. -/

def growth : Recipe ℚ ℚ ℚ where
  lift x := x + 1
  plain := (· * ·)
  twist p := p - 1
  combine x y := x + y + x * y
  agrees _ _ := by ring

#guard let o := Grouping.two (.one (1 / 2)) (.two (.one 1) (.one (-1 / 4)))
  fold growth.combine growth.inject o = 5 / 4 ∧ (3 / 2 * 2 * (3 / 4) - 1 : ℚ) = 5 / 4

end NormalForm.Core.Twist
