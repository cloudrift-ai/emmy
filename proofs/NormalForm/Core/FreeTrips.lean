import Mathlib.Algebra.MvPolynomial.Variables
import Mathlib.Data.Rat.Encodable
import Mathlib.Logic.Equiv.List
import Mathlib.Tactic.DeriveCountable
import NormalForm.Core.KeyDecides
import NormalForm.Core.RunningSum

/-!
# A loop read once, with its trip kept free

A key of a kernel can read each loop once, with a free name for the trip. An index is then a formula of such names,
and a fold is one leaf. A program takes a random number for each name, so a formula is one number.
The names are numbers here too.

Two loops may share a number, and that is where such a rule can go wrong. `free_key` has the two parts of a right one:
- a loop never takes the number of a loop around it if its body depends on the trip of that loop (`Body.Right`),
- the leaf of a fold says which number its loop took (`Symbol.fold`).

`free_tells` is the same as a test set: one more point, where every trip is free, tells a value at all trips. So `key_decides` takes it
(`free_decides`).
-/
namespace NormalForm.Core.FreeTrips
open Hash
open _root_.Function (Injective extend update)
open NormalForm.Terms (Meaning)

instance : Std.Commutative Meaning.max := ⟨Meaning.max_comm⟩
instance : Std.Associative Meaning.max := ⟨Meaning.max_assoc⟩
/-- All trips folded. A maximum starts from its least number. -/
def total : Reduction → Multiset Meaning → Meaning
  | .add, l => l.sum
  | .maximum, l => l.fold Meaning.max (.mk (.lit maximumStart))

/-- What a loop makes of its trips: a reduction, or the running sum of `Core/RunningSum`, of which a sum is the difference of two. -/
inductive Fold
  | all (op : Reduction)
  | running
/-- A loop of `n` trips. The running sum has a value below 0 too. -/
def Fold.value : Fold → ℤ → (ℤ → Meaning) → Meaning
  | .all op, n, f => total op ((Multiset.range n.toNat).map fun k : ℕ => f k)
  | .running, n, f => runningSum f n
/-- **A sum is the running sum,** if its loop has no fewer than no trips. So the rules of `Core/RunningSum` are rules on what a key is made of. -/
theorem sum_running {n : ℤ} (h : 0 ≤ n) (f : ℤ → Meaning) : Fold.value (.all .add) n f = Fold.value .running n f := by
  obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le h
  induction n with
  | zero => simp [Fold.value, total]
  | succ n ih =>
    have := ih (by omega)
    simp only [Fold.value, total, Int.toNat_natCast, Nat.cast_succ, runningSum_next] at this ⊢
    rw [show ((n : ℤ) + 1).toNat = n + 1 by omega, Multiset.range_succ, Multiset.map_cons, Multiset.sum_cons, this, add_comm]

/-- The number that each name stands for. -/
abbrev Trips := ℕ → ℤ
/-- **Index formulas.** Any will do, as polynomials or terms with quotients in them, if they can be written with other names. `reads` has the
names that a formula depends on. It may have more. -/
structure Formulas (I : Type) where
  at_ : I → Trips → ℤ
  reads : I → Set ℕ
  under : (ℕ → ℕ) → I → I
  right {p ν e f} : (∀ a ∈ reads p, f a = e (ν a)) → at_ (under ν p) e = at_ p f

/-- A value inside a kernel, with all that it is computed from put in: a value that is loaded outside a loop stands inside it here, and so
does a subroutine that is called. Each loop has a name, and its trips are counted from 0. A test holds where its formula is positive. -/
inductive Body (I : Type)
  | lit (q : ℚ)
  | number (p : I)
  | load (buffer : ℕ) (place : List I)
  | add (x y : Body I)
  | mul (x y : Body I)
  | max (x y : Body I)
  | div (x y : Body I)
  | call (f : Function) (x : Body I)
  | choose (test : I) (yes no : Body I)
  | fold (op : Fold) (count : I) (a : ℕ) (x : Body I)

deriving instance Countable for Reduction, Fold, Function, Expr, Cell
instance : Countable Meaning := inferInstanceAs (Countable (Quotient _))
/-- What the laws know nothing of: a leaf of the key. A test that no trip settles is a function of its operands. -/
inductive Symbol (I : Type)
  | number (p : I)
  | load (buffer : ℕ) (place : List I)
  | choose (test : I) (yes no : Meaning)
  | fold (op : Fold) (count : I) (number : ℕ) (x : Meaning)
  deriving Countable

variable {I : Type} [Countable I] (F : Formulas I)
/-- Each symbol is a cell of its own, since there are no more symbols than numbers. In a program this is the hash of a leaf. -/
noncomputable def cell (s : Symbol I) : Cell := ⟨0, [(exists_injective_nat (Symbol I)).choose s]⟩
theorem cell_injective : Injective (cell (I := I)) := fun s t h =>
  (exists_injective_nat (Symbol I)).choose_spec (by simpa [cell] using h)

namespace Body
/-- What it computes, each loop over all its trips. -/
def value : Body I → Trips → Meaning
  | .lit q, _ => q • 1
  | .number p, e => (F.at_ p e : ℚ) • 1
  | .load b p, e => symbols.load ⟨b, p.map (F.at_ · e)⟩
  | .add x y, e => x.value e + y.value e
  | .mul x y, e => symbols.times (x.value e) (y.value e)
  | .max x y, e => symbols.join (x.value e) (y.value e)
  | .div x y, e => symbols.over (x.value e) (y.value e)
  | .call f x, e => symbols.call f (x.value e)
  | .choose t x y, e => if 0 < F.at_ t e then x.value e else y.value e
  | .fold op n a x, e => op.value (F.at_ n e) fun k => x.value (update e a k)
/-- **The key,** where the loop `a` takes the number `ν a`. Each operation is run once. -/
noncomputable def key (ν : ℕ → ℕ) : Body I → Meaning
  | .lit q => q • 1
  | .number p => symbols.load (cell (.number (F.under ν p)))
  | .load b p => symbols.load (cell (.load b (p.map (F.under ν))))
  | .add x y => x.key ν + y.key ν
  | .mul x y => symbols.times (x.key ν) (y.key ν)
  | .max x y => symbols.join (x.key ν) (y.key ν)
  | .div x y => symbols.over (x.key ν) (y.key ν)
  | .call f x => symbols.call f (x.key ν)
  | .choose t x y => symbols.load (cell (.choose (F.under ν t) (x.key ν) (y.key ν)))
  | .fold op n a x => symbols.load (cell (.fold op (F.under ν n) (ν a) (x.key ν)))
/-- The names that it depends on. -/
def reads : Body I → Set ℕ
  | .lit _ => ∅
  | .number p => F.reads p
  | .load _ p => {a | ∃ i ∈ p, a ∈ F.reads i}
  | .add x y | .mul x y | .max x y | .div x y => x.reads ∪ y.reads
  | .call _ x => x.reads
  | .choose t x y => F.reads t ∪ (x.reads ∪ y.reads)
  | .fold _ n a x => F.reads n ∪ x.reads \ {a}
/-- **The first part of the rule.** No name that the body of a loop depends on has the number of the loop. -/
def Right (ν : ℕ → ℕ) : Body I → Prop
  | .lit _ | .number _ | .load .. => True
  | .add x y | .mul x y | .max x y | .div x y | .choose _ x y => x.Right ν ∧ y.Right ν
  | .call _ x => x.Right ν
  | .fold _ _ a x => x.Right ν ∧ ∀ b ∈ x.reads F, b ≠ a → ν b ≠ ν a
def depth : Body I → ℕ
  | .lit _ | .number _ | .load .. => 0
  | .add x y | .mul x y | .max x y | .div x y => Max.max x.depth y.depth
  | .choose _ x y => Max.max x.depth y.depth + 1
  | .call _ x => x.depth
  | .fold _ _ _ x => x.depth + 1
end Body

/-- What a symbol says at given trips, if `inner` reads the keys in it. A fold puts its trips for *its* number. -/
def Symbol.value (inner : Trips → Meaning → Meaning) (e : Trips) : Symbol I → Meaning
  | .number p => (F.at_ p e : ℚ) • 1
  | .load b p => symbols.load ⟨b, p.map (F.at_ · e)⟩
  | .choose t x y => if 0 < F.at_ t e then inner e x else inner e y
  | .fold op n i x => op.value (F.at_ n e) fun k => inner (update e i k) x
/-- **What a key says at given trips,** down to a depth. The laws hold for any leaves, so it is one for equal keys. -/
noncomputable def read : ℕ → Trips → Meaning → Meaning
  | 0, _ => fun _ => 0
  | d + 1, e => Quotient.lift (Model.hash { symbols with load := extend cell (Symbol.value F (read d) e) 0 }) fun _ _ => Model.one_hash _

/-- A key says what the body computes. -/
theorem read_key (ν : ℕ → ℕ) : ∀ (x : Body I) {d : ℕ} {e f : Trips},
    x.Right F ν → x.depth < d → (∀ a ∈ x.reads F, f a = e (ν a)) → read F d e (x.key F ν) = x.value F f := by
  have leaf {d e} (s : Symbol I) : read F (d + 1) e (symbols.load (cell s)) = s.value F (read F d) e := cell_injective.extend_apply _ _ s
  -- the two operands of an operation, and the operation on them
  have parts {x y : Body I} {d : ℕ} {e f : Trips}
      (hx : x.Right F ν → x.depth < d → (∀ a ∈ x.reads F, f a = e (ν a)) → read F d e (x.key F ν) = x.value F f)
      (hy : y.Right F ν → y.depth < d → (∀ a ∈ y.reads F, f a = e (ν a)) → read F d e (y.key F ν) = y.value F f)
      (ok : x.Right F ν ∧ y.Right F ν) (deep : max x.depth y.depth < d) (same : ∀ a ∈ x.reads F ∪ y.reads F, f a = e (ν a)) :
      read F d e (x.key F ν) = x.value F f ∧ read F d e (y.key F ν) = y.value F f :=
    ⟨hx ok.1 (max_lt_iff.1 deep).1 fun a ha => same a (.inl ha), hy ok.2 (max_lt_iff.1 deep).2 fun a ha => same a (.inr ha)⟩
  have two {d e} {x y v w : Meaning} (g : Meaning → Meaning → Meaning)
      (hg : ∀ x y, read F (d + 1) e (g x y) = g (read F (d + 1) e x) (read F (d + 1) e y))
      (h : read F (d + 1) e x = v ∧ read F (d + 1) e y = w) : read F (d + 1) e (g x y) = g v w := by rw [hg, h.1, h.2]
  intro x
  induction x with (intro d e f ok deep same; obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_zero_of_lt deep))
  | lit q => change symbols.times (q • symbols.one) ((1 : ℚ) • symbols.one) = _; rw [one_smul, symbols.times_scale, symbols.times_one]; rfl
  | number p => exact (leaf _).trans (by simp only [Symbol.value, Body.value, F.right same])
  | load b p =>
    refine (leaf _).trans ?_
    simp only [Symbol.value, Body.value, List.map_map]
    exact congrArg (fun l => symbols.load ⟨b, l⟩) (List.map_congr_left fun i hi => F.right fun a ha => same a ⟨i, hi, ha⟩)
  | add x y hx hy => exact two (· + ·) (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | mul x y hx hy => exact two symbols.times (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | max x y hx hy => exact two symbols.join (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | div x y hx hy => exact two symbols.over (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | call g x hx =>
    have hom : ∀ m, read F (d + 1) e (symbols.call g m) = symbols.call g (read F (d + 1) e m) := by rintro ⟨x⟩; rfl
    exact (hom _).trans (congrArg _ (hx ok deep same))
  | choose t x y hx hy =>
    have ⟨kx, ky⟩ := parts hx hy ok (Nat.lt_of_succ_lt_succ deep) fun a ha => same a (.inr ha)
    exact (leaf _).trans (by simp only [Symbol.value, Body.value, F.right fun a ha => same a (.inl ha), kx, ky])
  | fold op n a x hx =>
    refine (leaf _).trans ?_
    simp only [Symbol.value, Body.value, F.right fun b hb => same b (.inl hb)]
    refine congrArg (op.value _) (funext fun k => hx ok.1 (Nat.lt_of_succ_lt_succ deep) fun b hb => ?_)
    by_cases h : b = a
    · simp [h]
    · simpa [h, ok.2 b hb h] using same b (.inr ⟨hb, h⟩)

/-- **One key, one value.** The two values may give their loops other numbers. `f` and `g` are the trips of the loops around, by the names of each
value, and `e` by the numbers. -/
theorem free_key {ν μ : ℕ → ℕ} {x y : Body I} (hx : x.Right F ν) (hy : y.Right F μ) (one : x.key F ν = y.key F μ) {e f g : Trips}
    (hf : ∀ a ∈ x.reads F, f a = e (ν a)) (hg : ∀ a ∈ y.reads F, g a = e (μ a)) : x.value F f = y.value F g :=
  (read_key F ν x hx (Nat.lt_succ_of_le (le_max_left x.depth y.depth)) hf).symm.trans
    (one ▸ read_key F μ y hy (Nat.lt_succ_of_le (le_max_right x.depth y.depth)) hg)

/-- The values that the rule reads right, over the trips of the loops around and one point more, where all trips are free. A loop around keeps its
name for a number. -/
def Read : Set (Option Trips → Meaning) :=
  {u | ∃ ν, ∃ x : Body I, x.Right F ν ∧ (∀ a ∈ x.reads F, ν a = a) ∧ u none = x.key F ν ∧ ∀ e, u (some e) = x.value F e}
/-- **The one point more is a test set.** -/
theorem free_tells : Tells {none} .univ (Read F) := by
  rintro u ⟨ν, x, hx, nx, kx, vx⟩ v ⟨μ, y, hy, ny, ky, vy⟩ same (_ | e) -
  · exact same rfl
  · rw [vx, vy]
    exact free_key F hx hy (kx.symm.trans ((same rfl).trans ky)) (fun a ha => by rw [nx a ha]) fun a ha => by rw [ny a ha]
/-- **So one hash decides,** with no load to count and no step to ask for. The hash has to tell two terms, once. -/
theorem free_decides {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) {p q : Option Trips → Term}
    (hp : (fun x => Meaning.mk (p x)) ∈ Read F) (hq : (fun x => Meaning.mk (q x)) ∈ Read F)
    (apart : A.hash (p none) = A.hash (q none) → Equal (p none) (q none)) :
    A.hash (p none) = A.hash (q none) ↔ ∀ x, Equal (p x) (q x) := by
  have := key_decides A (fun _ : Unit => free_tells F) (fun _ => Set.subset_univ _) (p := ⟨(), p⟩) (q := ⟨(), q⟩) hp hq
    (by rintro _ rfl; exact apart)
  simpa [key] using this

end NormalForm.Core.FreeTrips
