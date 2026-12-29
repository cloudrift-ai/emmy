import Mathlib.LinearAlgebra.Dual.Lemmas
import NormalForm.Core.TwistRecipes

/-!
# A one-pass reduction, derived

A second loop sums `F(x, c)`, where `c` is what a first loop found: a maximum, or a mean. A *shift law* says how to go from one `c` to
another without the items. It is a family of functions of `x` and `c`, with `F` among them, and a linear map for each two values of `c`.
From a law the one-pass reduction is written down, with nothing left to search: what a part holds, what an item enters as, and the combine.
[`SECRETLY_ASSOCIATIVE.md`](../../SECRETLY_ASSOCIATIVE.md) explains it, with what is known of it elsewhere.
-/
namespace NormalForm.Core.Shift
open Rounding (Grouping)
open Twist (fold Recipe Exponential)

/-- **A shift law.** `V` holds one number for each member of the family. `move a b` takes the values at `a` to those at `b`, and it reads
no item. -/
structure Law (K Item C V : Type) [Semiring K] [AddCommMonoid V] [Module K V] where
  family : Item → C → V
  move : C → C → V →ₗ[K] V
  moved x a b : move a b (family x a) = family x b
  chain a b c v : move b c (move a b v) = move a c v
  stay a v : move a a v = v

section
variable {K Item C V P : Type} [Semiring K] [AddCommMonoid V] [Module K V] (L : Law K Item C V)

/-- What a part sums to, against one `c`. -/
def Law.total (c : C) (o : Grouping Item) : V := (o.leaves.map fun i => L.family i c).sum

theorem Law.carry (a b : C) (o : Grouping Item) : L.move a b (L.total a o) = L.total b o := by
  simp [total, map_list_sum, Function.comp_def, L.moved]

/-- One pass where each part is held against a `c` of its own, whichever `choose` picks. -/
def Law.held (choose : Grouping Item → C) : Grouping Item → V
  | .one i => L.family i (choose (.one i))
  | .two l r => L.move (choose l) (choose (.two l r)) (held choose l) + L.move (choose r) (choose (.two l r)) (held choose r)

/-- **Every choice on the way is right:** only the one for the whole decides what comes out. So numbers alone do not say which to take,
and a bad one costs every digit as floats. -/
theorem Law.any_choice (choose : Grouping Item → C) (o : Grouping Item) : L.held choose o = L.total (choose o) o := by
  induction o with
  | one => simp [held, total, Grouping.leaves]
  | two l r hl hr => rw [held, hl, hr, L.carry, L.carry]; simp [total, Grouping.leaves]

/-! ### The construction

The first loop is `join` over `enter`, and the second one reads `read` of its result. -/
variable (enter : Item → P) (join : P → P → P) (read : P → C)

def Law.inject (i : Item) : P × V := (enter i, L.family i (read (enter i)))
/-- The combine: each side is moved from its own result to that of both. -/
def Law.combine (x y : P × V) : P × V :=
  let p := join x.1 y.1
  (p, L.move (read x.1) (read p) x.2 + L.move (read y.1) (read p) y.2)

/-- From plain sums, against a fixed `c₀`, to what the kernel keeps. -/
def Law.twist (c₀ : C) (x : P × V) : P × V := (x.1, L.move c₀ (read x.1) x.2)

/-- On twisted states the combine does what the plain one does on plain states, whether items reach them or not. -/
theorem Law.agrees (c₀ : C) (x y : P × V) :
    L.twist read c₀ (join x.1 y.1, x.2 + y.2) = L.combine join read (L.twist read c₀ x) (L.twist read c₀ y) := by
  simp [twist, combine, L.chain]

/-- **The construction is a recipe,** with the twist derived too. The plain sums are taken against any one number `c₀`. -/
def Law.recipe (c₀ : C) : Recipe Item (P × V) (P × V) where
  lift i := (enter i, L.family i c₀)
  plain x y := (join x.1 y.1, x.2 + y.2)
  twist := L.twist read c₀
  combine := L.combine join read
  agrees _ _ := L.agrees join read c₀ _ _

theorem Law.recipe_inject (c₀ : C) : (L.recipe enter join read c₀).inject = L.inject enter read := by
  funext i; simp [Recipe.inject, recipe, twist, inject, L.moved]

/-- **One pass, in any grouping, gives the values of both loops.** It holds at each part too: what a part holds is what the two loops
give on the items of that part alone. That is the choice `read` of its own result. -/
theorem Law.one_pass (o : Grouping Item) :
    fold (L.combine join read) (L.inject enter read) o = (fold join enter o, L.total (read (fold join enter o)) o) := by
  have plain (c₀ : C) (o : Grouping Item) :
      fold (L.recipe enter join read c₀).plain (L.recipe enter join read c₀).lift o = (fold join enter o, L.total c₀ o) := by
    induction o with
    | one => simp [fold, recipe, total, Grouping.leaves]
    | two _ _ hl hr => rw [fold, hl, hr]; simp [fold, recipe, total, Grouping.leaves]
  let r := L.recipe enter join read (read (fold join enter o))
  have h := r.one_pass o
  rw [L.recipe_inject, plain] at h
  exact h.trans (Prod.ext rfl (L.stay _ _))

/-- The twist loses nothing: moving back undoes it. -/
theorem Law.undone (c₀ : C) (x : P × V) : L.move (read x.1) c₀ (L.twist read c₀ x).2 = x.2 := by
  simp [twist, L.chain, L.stay]

/-- Where `join` is associative, so is the combine, on all states: those that no items reach too. -/
theorem Law.associative (assoc : ∀ a b c, join (join a b) c = join a (join b c)) (x y z : P × V) :
    L.combine join read (L.combine join read x y) z = L.combine join read x (L.combine join read y z) := by
  simp [combine, L.chain, assoc, add_assoc]

/-- Where the first loop has an empty state, so has the pair: the sums are nought, whatever `read` gives there. -/
theorem Law.neutral {e : P} (left : ∀ p, join e p = p) (right : ∀ p, join p e = p) (x : P × V) :
    L.combine join read (e, 0) x = x ∧ L.combine join read x (e, 0) = x := by
  simp [combine, left, right, L.stay]

end

/-! ### Operations that have a law -/

/-- **`exp` turns a shift into a factor,** so its family is itself. The value is a vector: `1` for the weights, `(1, v)` for attention. -/
def exponential {ι A K V : Type} [AddCommGroup A] [CommSemiring K] [AddCommMonoid V] [Module K V] {E : A → K} (law : Exponential E)
    (score : ι → A) (value : ι → V) : Law K ι A V where
  family i m := E (score i - m) • value i
  move a b := E (a - b) • LinearMap.id
  moved i a b := by simp [smul_smul, ← law.add]
  chain a b c v := by simp [smul_smul, ← law.add]
  stay a v := by simp [law.zero]

/-- **A square has three members:** 1, the distance, and its square, each times the weight of the item. -/
def square {ι K : Type} [CommRing K] (w x : ι → K) : Law K ι K (K × K × K) where
  family i c := (w i, w i * (x i - c), w i * (x i - c) ^ 2)
  move a b :=
    { toFun := fun (n, z, q) => (n, z + (a - b) * n, q + 2 * (a - b) * z + (a - b) ^ 2 * n)
      map_add' := fun _ _ => by ext <;> simp <;> ring
      map_smul' := fun _ _ => by ext <;> simp <;> ring }
  moved i a b := by ext <;> simp <;> ring
  chain a b c v := by ext <;> simp <;> ring
  stay a v := by ext <;> simp

/-- **A product of the two:** `exp(s - m) * (s - m)`, for the entropy of a softmax. No recipe by hand has it. -/
def entropy {ι A K : Type} [AddCommGroup A] [CommRing K] {E : A → K} (law : Exponential E) (number : A →+ K) (s : ι → A) :
    Law K ι A (K × K) where
  family i m := (E (s i - m), E (s i - m) * number (s i - m))
  move a b :=
    { toFun := fun (d, h) => (E (a - b) * d, E (a - b) * (h + number (a - b) * d))
      map_add' := fun _ _ => by ext <;> simp <;> ring
      map_smul' := fun _ _ => by ext <;> simp <;> ring }
  moved i a b := by
    have h : E (s i - b) = E (a - b) * E (s i - a) := by rw [← law.add]; congr 1; abel
    ext <;> simp [h]; ring
  chain a b c v := by
    have h : E (a - c) = E (b - c) * E (a - b) := by rw [← law.add]; congr 1; abel
    ext <;> simp [h] <;> ring
  stay a v := by ext <;> simp [law.zero]

/-- **Every space of functions that is closed under shifts has a law.** It is of use where the space has a finite dimension: that is how
many numbers a part holds. The continuous functions in such a space are the powers, `exp`, `sin`, `cos`, and sums and products of them.
That is a classical theorem, and not proved here. -/
def translates {A K : Type} [AddCommGroup A] [CommRing K] (W : Submodule K (A → K)) (closed : ∀ f ∈ W, ∀ a, (fun x => f (x + a)) ∈ W) :
    Law K A A (Module.Dual K W) :=
  let shift (a : A) : W →ₗ[K] W :=
    { toFun := fun f => ⟨fun x => f.1 (x + a), closed f.1 f.2 a⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  { family := fun x c => (LinearMap.proj (x - c)).comp W.subtype
    move := fun a b => (shift (a - b)).dualMap
    moved := fun x a b => by ext f; simp [shift]
    chain := fun a b c v => by ext f; simp only [LinearMap.dualMap_apply]; congr 1; ext x; simp [shift, add_assoc]
    stay := fun a v => by ext f; simp only [LinearMap.dualMap_apply]; congr 1; ext x; simp [shift] }

/-- The powers up to `k`: at most `k + 1` members, for a moment of any order. -/
def powers {K : Type} [CommRing K] (k : ℕ) :
    Law K K K (Module.Dual K (Submodule.span K (Set.range fun (j : Fin (k + 1)) (x : K) => x ^ (j : ℕ)))) :=
  translates _ fun f hf a => by
    induction hf using Submodule.span_induction with
    | mem f h =>
      obtain ⟨j, rfl⟩ := h
      have : (fun x : K => (x + a) ^ (j : ℕ)) = ∑ i ∈ Finset.range (j + 1), (a ^ (j - i) * (j : ℕ).choose i) • fun x : K => x ^ i := by
        funext x; simp only [add_pow, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [this]
      exact Submodule.sum_mem _ fun i hi => Submodule.smul_mem _ _
        (Submodule.subset_span ⟨⟨i, by have := Finset.mem_range.1 hi; omega⟩, rfl⟩)
    | zero => exact Submodule.zero_mem _
    | add f g _ _ hf hg => exact Submodule.add_mem _ hf hg
    | smul c f _ hf => exact Submodule.smul_mem _ c hf

end NormalForm.Core.Shift
