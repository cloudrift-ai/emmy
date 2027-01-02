import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Algebra.MvPolynomial.Variables
import Mathlib.Data.Finsupp.Encodable
import NormalForm.Core.FreeKernel
import NormalForm.Core.OtherTrip

/-!
# Pairs of kernels that a rule for free trips can join

Of the first two, each is two kernels, and one part of the rule tells it. Both are in `one_or_two.loop`, over more trips. The last pair is joined
where two buffers have one label, and in the end is how a live buffer gets the label of a dead one.
-/
namespace NormalForm.Core.FreeTrips
open Hash MvPolynomial
open _root_.Function (update)
open NormalForm.Terms (Meaning)

instance : Countable (MvPolynomial ℕ ℤ) := AddMonoidAlgebra.coeffEquiv.injective.countable
/-- **Polynomials in the trips are such formulas.** Two of them are one where they are one polynomial, however they are written. -/
noncomputable def polynomials : Formulas (MvPolynomial ℕ ℤ) where
  at_ p e := eval e p
  reads p := p.vars
  under ν := rename ν
  right {p ν e f} h := by rw [eval_rename]; exact eval₂Hom_congr' rfl (fun a ha _ => (h a ha).symm) rfl

@[simp] theorem at_eq (p e) : polynomials.at_ p e = eval e p := rfl
@[simp] theorem reads_eq (p) : polynomials.reads p = p.vars := rfl
@[simp] theorem under_eq (ν p) : polynomials.under ν p = rename ν p := rfl

/-- A model of numbers, for any numbers that are loaded. -/
def numbers (load : Cell → ℚ) : Model ℚ where
  load; one := 1; times := (· * ·); join := max; over := (· / ·); call f x := (f.value x).getD 0
  times_comm := mul_comm
  times_assoc := mul_assoc
  times_scale q x y := by simp [mul_assoc]
  times_one := one_mul
  join_comm := max_comm
  join_assoc := max_assoc
  join_self := max_self
  join_lit p q := by simp
  over_exact x q _ := by simp [div_eq_inv_mul]
  over_lit p q _ := by simp
  zero_over := zero_div
  call_lit f p q h := by simp [h]
/-- A value in numbers. Two values are not one if some numbers tell them. -/
def on (load : Cell → ℚ) : Meaning → ℚ := Quotient.lift (numbers load).hash fun _ _ => Model.one_hash _
@[simp] theorem on_add (load x y) : on load (x + y) = on load x + on load y := by revert x y; rintro ⟨x⟩ ⟨y⟩; rfl
@[simp] theorem on_times (load x y) : on load (symbols.times x y) = on load x * on load y := by revert x y; rintro ⟨x⟩ ⟨y⟩; rfl
@[simp] theorem on_lit (load) (q : ℚ) : on load (q • 1) = q := by change (q * 1) * (1 * 1) = q; ring
@[simp] theorem on_load (load c) : on load (symbols.load c) = load c := rfl
@[simp] theorem on_zero (load) : on load 0 = 0 := by change (0 : ℚ) * 1 = 0; ring

abbrev B := Body (MvPolynomial ℕ ℤ)
/-- The sum over `n` trips of the loop `a`. -/
noncomputable def sum (n : ℤ) (a : ℕ) (x : B) : B := .fold (.all .add) (C n) a x
theorem sum_value (n a x) (e : Trips) :
    (sum n a x).value polynomials e = ((Multiset.range n.toNat).map fun k : ℕ => x.value polynomials (update e a k)).sum := by
  simp [sum, Body.value, Body.run, Fold.value, total]
/-- **A loop that is cut has the key of the whole one,** at named sizes `N` and `M` and for any body: `S M + (S N - S M)` and `S N`. -/
example (ν : ℕ → ℕ) (n m a : ℕ) (x : B) : let S (n : ℕ) : B := .fold .running (X n) a x
    (Body.add (S m) (.add (S n) (.mul (.lit (-1)) (S m)))).key polynomials ν = (S n).key polynomials ν := by
  have neg (x : Meaning) : symbols.times ((-1 : ℚ) • 1) x = -x := by
    have := symbols.times_scale (-1) symbols.one x
    rw [symbols.times_one] at this
    exact this.trans (by module)
  simp only [Body.key, neg]; abel
noncomputable def half (x : B) : B := .mul (.lit (1 / 2)) x
/-- `X[a] * Y[b]`, and with `Y` turned. -/
noncomputable def XY (a b : ℕ) : B := .mul (.load 0 [X a]) (.load 1 [X b])
noncomputable def XY' (n : ℤ) (a b : ℕ) : B := .mul (.load 0 [X a]) (.load 1 [C (n - 1) - X b])

/-- **The pair that one number for all loops joins.** The first sums `X[a] * Y[b]`. The second loads `Y[a]` and `Y[n - 1 - a]` outside the loop
over `b`, and sums a half of each product. Both are as a program reads them: the loop inside in both directions, and each summand by itself. -/
noncomputable def moves (n : ℤ) : B := sum n 0 (.add (half (sum n 1 (XY 0 1))) (half (sum n 1 (XY' n 0 1))))
noncomputable def stands (n : ℤ) : B := sum n 0 (.add (half (sum n 1 (XY 0 0))) (half (sum n 1 (XY' n 0 0))))
example (n : ℤ) : (moves n).key polynomials (fun _ => 0) = (stands n).key polynomials (fun _ => 0) := by
  simp [moves, stands, sum, half, XY, XY', Body.key]
theorem two_values : (moves 3).value polynomials 0 ≠ (stands 3).value polynomials 0 := fun h => by
  have := congrArg (on fun c => if c = ⟨0, [0]⟩ ∨ c = ⟨1, [1]⟩ then 1 else 0) h
  norm_num [moves, stands, sum_value, half, XY, XY', Body.value, Multiset.range_succ, update] at this

/-- The number of each loop: one more than those of the loops inside that depend on it. -/
def ofA (a : ℕ) : ℕ := if a = 0 then 1 else 0
def ofB (a : ℕ) : ℕ := if a = 1 then 1 else 0
/-- With right numbers they have two keys, since one key would be one value. -/
example : (moves 3).key polynomials ofA ≠ (stands 3).key polynomials ofA := fun h => two_values <| free_key polynomials (e := 0)
  (by simp [-eq_intCast, -C_sub, moves, sum, half, XY, XY', Body.Right, Body.reads, ofA])
  (by simp [-eq_intCast, -C_sub, stands, sum, half, XY, XY', Body.Right, Body.reads, ofA]) h (by simp) (by simp)

/-- `X[i, c]` over `n` trips of `a`, `m` of `b` and `k` of `c`, where `i` is `a` or `b`. -/
noncomputable def three (n m k : ℤ) (i : ℕ) : B := sum n 0 (sum m 1 (sum k 2 (.load 0 [X i, X 2])))
/-- Two folds of one key, with the numbers `i` and `j`. -/
noncomputable def leaves (n m : ℤ) (i j : ℕ) (x : Meaning) : Meaning :=
  let of (n : ℤ) (i : ℕ) (x : Meaning) : Meaning := symbols.load (cell (.fold (.all .add) (C n : MvPolynomial ℕ ℤ) i x))
  of n i (of m j x)
/-- **The pair that the first part alone joins.** Each loop has a right number, and what the folds are of is one. The keys
differ in the numbers of the two outer loops alone, -/
example (n m k : ℤ) : ∃ x, (three n m k 0).key polynomials ofA = leaves n m 1 0 x ∧ (three n m k 1).key polynomials ofB = leaves n m 0 1 x := by
  refine ⟨symbols.load (cell (.fold (.all .add) (C k : MvPolynomial ℕ ℤ) 0
    (symbols.load (cell (.load 0 [(X 1 : MvPolynomial ℕ ℤ), X 0]))))), ?_, ?_⟩ <;>
    simp [three, leaves, sum, Body.key, ofA, ofB]
example (n m k : ℤ) : (three n m k 0).Right polynomials ofA ∧ (three n m k 1).Right polynomials ofB := by
  constructor <;> simp +contextual [-eq_intCast, three, sum, Body.Right, Body.reads, ofA, ofB]
/-- and they are two kernels. -/
example : (three 3 2 2 0).value polynomials 0 ≠ (three 3 2 2 1).value polynomials 0 := fun h => by
  have := congrArg (on fun c => c.place.headD 0) h
  norm_num [three, sum_value, Body.value, Multiset.range_succ, update] at this

/-- **The names of a recurrence need numbers of their own too.** `X[i]` in the step of one that is read at step 1, under a loop of two trips. `i` is
the trip of the loop, or the step. With one number for both they have one key, -/
noncomputable def step (i : ℕ) : B := sum 2 0 (.recurrence [1] (.lit 0) (.load 0 [X i]) [C 1])
example : (step 0).key polynomials (fun _ => 0) = (step 1).key polynomials (fun _ => 0) := by simp [step, sum, Body.key]
/-- and they are two kernels. -/
example : (step 0).value polynomials 0 ≠ (step 1).value polynomials 0 := fun h => by
  have := congrArg (on fun c => c.place.headD 0) h
  norm_num [step, sum_value, walk_step, bound, Multiset.range_succ, update] at this
/-- **A step that reads the one before:** `s = s + X[t]` from 0, at step 1, is `X[0] + X[1]`. -/
example (load : Cell → ℚ) : on load ((Body.recurrence [0] (.lit 0) (.add (.before [X 0 - 1]) (.load 0 [X 0])) [C 1] : B).value polynomials 0) =
    load ⟨0, [0]⟩ + load ⟨0, [1]⟩ := by
  simp [walk_step, bound]

/-- **One label for two buffers.** `A[0] * A[1] + B[0] * B[1]` and `A[0] * B[1] + B[0] * A[1]`, each stored in one cell of a third buffer. -/
noncomputable def pairs (u v : ℕ) : List (Stored (MvPolynomial ℕ ℤ) ℕ) :=
  let at_ (b : ℕ) (i : ℤ) : B := .load b [C i]
  [⟨2, [], .add (.mul (at_ 0 0) (at_ u 1)) (.mul (at_ 1 0) (at_ v 1))⟩]
example (ν : ℕ → ℕ) (one : ℕ → ℕ) (h : one 0 = one 1) :
    kernelKey polynomials one ν (pairs 0 1) = kernelKey polynomials one ν (pairs 1 0) := by simp [pairs, kernelKey, Body.named, h]
/-- No renaming makes the one the other. -/
example (g : Equiv.Perm ℕ) : onto g '' cells polynomials id 0 (pairs 0 1) ≠ cells polynomials id 0 (pairs 1 0) := fun h => by
  have ⟨_, hs, p, _, e⟩ := h.subset ⟨_, ⟨_, List.mem_singleton_self _, [], .nil, rfl⟩, rfl⟩
  obtain rfl := List.mem_singleton.1 hs
  have := congrArg (on fun c => if g 0 = c.buffer then 1 else 0) (congrArg Prod.snd e)
  simp only [onto, ← named_value] at this
  have ne : g 0 ≠ g 1 := g.injective.ne zero_ne_one
  by_cases a : g 0 = 0 <;> simp [Body.named, Body.value, a] at this ne
  simp [ne] at this

/-- **A live buffer that looks dead.** `(P[0] - Q[0])` twice, times `B[0]` and `u[1]`, where `u` is `B` or `C`. -/
noncomputable def hidden (u : ℕ) : List (Stored (MvPolynomial ℕ ℤ) ℕ) :=
  let at_ (b : ℕ) (i : ℤ) : B := .load b [C i]
  let d : B := .add (at_ 0 0) (.mul (.lit (-1)) (at_ 1 0))
  [⟨4, [], .mul (.mul d d) (.mul (at_ 2 0) (at_ u 1))⟩]
/-- While `P` and `Q` have one label no label of `B` or `C` moves the key, -/
example (ν g h : ℕ → ℕ) (u : ℕ) (one : g 0 = g 1) (two : h 0 = h 1) (out : g 4 = h 4) :
    kernelKey polynomials g ν (hidden u) = kernelKey polynomials h ν (hidden u) := by
  have zero (x : Meaning) : x + symbols.times (-1) x = 0 := by
    rw [show (-1 : Meaning) = (-1 : ℚ) • 1 by module]
    have := symbols.times_scale (-1) symbols.one x
    rw [symbols.times_one] at this
    exact (congrArg (x + ·) this).trans (by module)
  have none (x : Meaning) : symbols.times 0 x = 0 := by
    have := symbols.times_scale 0 symbols.one x
    rwa [zero_smul, zero_smul] at this
  simp [hidden, kernelKey, Body.named, Body.key, one, two, out, zero, none]
/-- and with one label for `B` and `C`, as for two dead ones, a kernel of three buffers has one key with a kernel of four. -/
example (ν g : ℕ → ℕ) (h : g 2 = g 3) : kernelKey polynomials g ν (hidden 2) = kernelKey polynomials g ν (hidden 3) := by
  simp [hidden, kernelKey, Body.named, h]


/-! ### A body read at another trip -/

/-- A polynomial in the place of a name. -/
noncomputable def put : Puts polynomials where
  put a q := aeval (update X a q)
  at_put a q p e := by
    rw [at_eq, at_eq, map_aeval, at_eq]
    refine eval₂Hom_congr' (by ext; simp) (fun b _ _ => ?_) rfl
    by_cases h : b = a
    · subst h; simp
    · simp [h]
/-- **The condition can not be left out.** `X[b]` at the trip `a + 1` of the loop `b`, under a loop inside that is called `a`: the load follows the
loop inside, and it should stand still. Two trips, with the number of the cell for each load. -/
example : let x : B := sum 2 0 (.load 0 [X 1]); let e : Trips := fun _ => 0
    let load (c : Cell) : ℚ := (c.place.getD 0 0 : ℚ)
    on load ((x.put put 1 (X 0 + 1)).value polynomials e) = 3 ∧ on load (x.value polynomials (update e 1 (eval e (X 0 + 1)))) = 2 := by
  constructor
  · have two : constantCoeff (2 : MvPolynomial ℕ ℤ) = 2 := map_ofNat _ 2
    simp [sum, Body.put, Body.value, Body.run, Fold.value, total, put, two, Multiset.range_succ]; norm_num
  · simp [sum, Body.value, Body.run, Fold.value, total, Multiset.range_succ]; norm_num
end NormalForm.Core.FreeTrips
