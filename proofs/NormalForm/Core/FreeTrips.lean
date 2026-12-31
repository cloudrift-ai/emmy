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

A recurrence is one leaf too: its step, run once at a free step and a free cell with the step before as a leaf, and its seed (`Symbol.recurrence`).
The names of its place are bound in it as the trip of a loop is, so it has the same two parts. `walk_step` says what a recurrence computes.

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

/-! ### A recurrence -/

/-- What a recurrence holds at each place. A place is the step, and behind it the cell. -/
abbrev State := List ℤ → Meaning
/-- The first `n` steps, where `step` is given what the steps ahead of it hold. -/
def walkFor (seed : State) (step : State → State) : ℕ → State
  | 0 => seed
  | n + 1 => fun p => if p.headD 0 < 0 then seed p else step (fun q => if q.headD 0 < p.headD 0 then walkFor seed step n q else 0) p
/-- **A recurrence.** Below step 0 it is its seed. -/
def walk (seed : State) (step : State → State) : State := fun p => walkFor seed step ((p.headD 0).toNat + 1) p
private theorem walk_long (seed : State) (step : State → State) : ∀ (n m : ℕ) (p : List ℤ), p.headD 0 < n → p.headD 0 < m →
    walkFor seed step n p = walkFor seed step m p
  | 0, 0, _, _, _ => rfl
  | 0, m + 1, p, h, _ | m + 1, 0, p, _, h => by simp only [walkFor, ite_eq_left (show p.headD 0 < 0 by exact_mod_cast h)]
  | n + 1, m + 1, p, hn, hm => by
    simp only [walkFor]
    refine ite_congr rfl (fun _ => rfl) fun _ => congrArg (step · p) (funext fun q => ite_congr rfl (fun h => ?_) fun _ => rfl)
    exact walk_long seed step n m q (by push_cast at hn; omega) (by push_cast at hm; omega)
/-- **Each step is `step` of the steps ahead of it,** any of them and at any cell. A read of a step that is not ahead has no meaning, and is 0. -/
theorem walk_step (seed : State) (step : State → State) (p : List ℤ) : walk seed step p =
    if p.headD 0 < 0 then seed p else step (fun q => if q.headD 0 < p.headD 0 then walk seed step q else 0) p := by
  rw [walk, walkFor]
  refine ite_congr rfl (fun _ => rfl) fun _ => congrArg (step · p) (funext fun q => ite_congr rfl (fun h => ?_) fun _ => rfl)
  exact walk_long seed step _ _ q (by omega) (by omega)
/-- **A recurrence that is read inside its range** has to be right there alone. `P` are the places in the range and those of the seed. A step may be
written another way, as with a test settled by the range, if the two are one inside it *whenever what they read inside it is one*. A step that reads
a place outside is not so, and a key has to refuse it. -/
theorem walk_inside {P : List ℤ → Prop} {seed seed' : State} {step step' : State → State} (start : ∀ p, P p → seed p = seed' p)
    (one : ∀ s s' : State, (∀ q, P q → s q = s' q) → ∀ p, P p → 0 ≤ p.headD 0 → step s p = step' s' p) :
    ∀ p, P p → walk seed step p = walk seed' step' p := by
  have all : ∀ n p, P p → walkFor seed step n p = walkFor seed' step' n p := by
    intro n
    induction n with
    | zero => exact start
    | succ n ih =>
      intro p hp
      simp only [walkFor]
      refine ite_congr rfl (fun _ => start p hp) fun h => one _ _ (fun q hq => ?_) p hp (not_lt.1 h)
      exact ite_congr rfl (fun _ => ih q hq) fun _ => rfl
  exact fun p hp => all _ p hp

/-! ### Values inside a kernel -/

/-- The number that each name stands for. -/
abbrev Trips := ℕ → ℤ
/-- The names `l` hold the numbers `v`, each the one at its place. -/
def bound : List ℕ → List ℤ → Trips → Trips
  | [], _, e => e
  | a :: l, v, e => update (bound l v.tail e) a (v.headD 0)
/-- **Index formulas.** Any will do, as polynomials or terms with quotients in them, if they can be written with other names. `reads` has the
names that a formula depends on. It may have more. -/
structure Formulas (I : Type) where
  at_ : I → Trips → ℤ
  reads : I → Set ℕ
  under : (ℕ → ℕ) → I → I
  right {p ν e f} : (∀ a ∈ reads p, f a = e (ν a)) → at_ (under ν p) e = at_ p f

/-- A value inside a kernel, with all that it is computed from put in: a value that is loaded outside a loop stands inside it here, and so
does a subroutine that is called. Each loop has a name, and its trips are counted from 0. A test holds where its formula is positive.

A recurrence has names for its step and for the coordinates of its cell, and it is read at a place. `before` is a read inside its step: what the
recurrence around it holds at an earlier step, and of several the innermost. -/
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
  | before (place : List I)
  | recurrence (names : List ℕ) (seed step : Body I) (place : List I)

deriving instance Countable for Reduction, Fold, Function, Expr, Cell
instance : Countable Meaning := inferInstanceAs (Countable (Quotient _))
/-- What the laws know nothing of: a leaf of the key. A test that no trip settles is a function of its operands. -/
inductive Symbol (I : Type)
  | number (p : I)
  | load (buffer : ℕ) (place : List I)
  | choose (test : I) (yes no : Meaning)
  | fold (op : Fold) (count : I) (number : ℕ) (x : Meaning)
  | before (place : List I)
  | recurrence (numbers : List ℕ) (seed step : Meaning) (place : List I)
  deriving Countable

variable {I : Type} [Countable I] (F : Formulas I)
/-- Each symbol is a cell of its own, since there are no more symbols than numbers. In a program this is the hash of a leaf. -/
noncomputable def cell (s : Symbol I) : Cell := ⟨0, [(exists_injective_nat (Symbol I)).choose s]⟩
theorem cell_injective : Injective (cell (I := I)) := fun s t h =>
  (exists_injective_nat (Symbol I)).choose_spec (by simpa [cell] using h)

namespace Body
/-- What it computes, each loop over all its trips, where `s` is what the recurrence around it holds. -/
@[simp] def run : Body I → State → Trips → Meaning
  | .lit q, _, _ => q • 1
  | .number p, _, e => (F.at_ p e : ℚ) • 1
  | .load b p, _, e => symbols.load ⟨b, p.map (F.at_ · e)⟩
  | .add x y, s, e => x.run s e + y.run s e
  | .mul x y, s, e => symbols.times (x.run s e) (y.run s e)
  | .max x y, s, e => symbols.join (x.run s e) (y.run s e)
  | .div x y, s, e => symbols.over (x.run s e) (y.run s e)
  | .call f x, s, e => symbols.call f (x.run s e)
  | .choose t x y, s, e => if 0 < F.at_ t e then x.run s e else y.run s e
  | .fold op n a x, s, e => op.value (F.at_ n e) fun k => x.run s (update e a k)
  | .before p, s, e => s (p.map (F.at_ · e))
  | .recurrence l x y p, s, e => walk (fun q => x.run s (bound l q e)) (fun s q => y.run s (bound l q e)) (p.map (F.at_ · e))
/-- What it computes with no recurrence around it. -/
abbrev value (x : Body I) : Trips → Meaning := x.run F 0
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
  | .before p => symbols.load (cell (.before (p.map (F.under ν))))
  | .recurrence l x y p => symbols.load (cell (.recurrence (l.map ν) (x.key ν) (y.key ν) (p.map (F.under ν))))
/-- The names that it depends on. -/
def reads : Body I → Set ℕ
  | .lit _ => ∅
  | .number p => F.reads p
  | .load _ p | .before p => {a | ∃ i ∈ p, a ∈ F.reads i}
  | .add x y | .mul x y | .max x y | .div x y => x.reads ∪ y.reads
  | .call _ x => x.reads
  | .choose t x y => F.reads t ∪ (x.reads ∪ y.reads)
  | .fold _ n a x => F.reads n ∪ x.reads \ {a}
  | .recurrence l x y p => {a | ∃ i ∈ p, a ∈ F.reads i} ∪ (x.reads ∪ y.reads) \ {a | a ∈ l}
/-- **The first part of the rule.** No name that the body of a loop depends on has the number of the loop, and none that a recurrence depends on
has the number of one of its own names. A recurrence that depends on nothing around it, as a subroutine does, needs numbers of its own alone. -/
def Right (ν : ℕ → ℕ) : Body I → Prop
  | .lit _ | .number _ | .load .. | .before _ => True
  | .add x y | .mul x y | .max x y | .div x y | .choose _ x y => x.Right ν ∧ y.Right ν
  | .call _ x => x.Right ν
  | .fold _ _ a x => x.Right ν ∧ ∀ b ∈ x.reads F, b ≠ a → ν b ≠ ν a
  | .recurrence l x y _ => (x.Right ν ∧ y.Right ν) ∧ ∀ a ∈ l, ∀ b ∈ x.reads F ∪ y.reads F, b ≠ a → ν b ≠ ν a
def depth : Body I → ℕ
  | .lit _ | .number _ | .load .. | .before _ => 0
  | .add x y | .mul x y | .max x y | .div x y => Max.max x.depth y.depth
  | .choose _ x y | .recurrence _ x y _ => Max.max x.depth y.depth + 1
  | .call _ x => x.depth
  | .fold _ _ _ x => x.depth + 1
end Body

/-- What a symbol says at given trips, if `inner` reads the keys in it. A fold puts its trips for *its* number, and a recurrence its places for its
numbers. -/
def Symbol.value (inner : State → Trips → Meaning → Meaning) (s : State) (e : Trips) : Symbol I → Meaning
  | .number p => (F.at_ p e : ℚ) • 1
  | .load b p => symbols.load ⟨b, p.map (F.at_ · e)⟩
  | .choose t x y => if 0 < F.at_ t e then inner s e x else inner s e y
  | .fold op n i x => op.value (F.at_ n e) fun k => inner s (update e i k) x
  | .before p => s (p.map (F.at_ · e))
  | .recurrence l x y p => walk (fun q => inner s (bound l q e) x) (fun s q => inner s (bound l q e) y) (p.map (F.at_ · e))
/-- **What a key says at given trips,** down to a depth. The laws hold for any leaves, so it is one for equal keys. -/
noncomputable def read : ℕ → State → Trips → Meaning → Meaning
  | 0, _, _ => fun _ => 0
  | d + 1, s, e => Quotient.lift (Model.hash { symbols with load := extend cell (Symbol.value F (read d) s e) 0 }) fun _ _ => Model.one_hash _

omit [Countable I] in
/-- A name has the number that its number has, if no other name of the list has that number too. -/
private theorem bound_number {ν : ℕ → ℕ} {e f : Trips} {a : ℕ} : ∀ {l : List ℕ} (v : List ℤ), (∀ b ∈ l, a ≠ b → ν a ≠ ν b) →
    (a ∉ l → f a = e (ν a)) → bound l v f a = bound (l.map ν) v e (ν a)
  | [], _, _, h => h (by simp)
  | b :: l, v, apart, h => by
    by_cases ab : a = b
    · subst ab; simp [bound]
    · have := bound_number (l := l) v.tail (fun c hc => apart c (by simp [hc])) fun hl => h (by simp [ab, hl])
      simpa [bound, ab, apart b (by simp) ab] using this

/-- A key says what the body computes. -/
theorem read_key (ν : ℕ → ℕ) : ∀ (x : Body I) {d : ℕ} {s : State} {e f : Trips},
    x.Right F ν → x.depth < d → (∀ a ∈ x.reads F, f a = e (ν a)) → read F d s e (x.key F ν) = x.run F s f := by
  have leaf {d s e} (y : Symbol I) : read F (d + 1) s e (symbols.load (cell y)) = y.value F (read F d) s e := cell_injective.extend_apply _ _ y
  have places {p : List I} {e f : Trips} (same : ∀ a, (∃ i ∈ p, a ∈ F.reads i) → f a = e (ν a)) :
      (p.map (F.under ν)).map (F.at_ · e) = p.map (F.at_ · f) := by
    rw [List.map_map]; exact List.map_congr_left fun i hi => F.right fun a ha => same a ⟨i, hi, ha⟩
  -- the two operands of an operation, and the operation on them
  have parts {x y : Body I} {d : ℕ} {s : State} {e f : Trips}
      (hx : x.Right F ν → x.depth < d → (∀ a ∈ x.reads F, f a = e (ν a)) → read F d s e (x.key F ν) = x.run F s f)
      (hy : y.Right F ν → y.depth < d → (∀ a ∈ y.reads F, f a = e (ν a)) → read F d s e (y.key F ν) = y.run F s f)
      (ok : x.Right F ν ∧ y.Right F ν) (deep : max x.depth y.depth < d) (same : ∀ a ∈ x.reads F ∪ y.reads F, f a = e (ν a)) :
      read F d s e (x.key F ν) = x.run F s f ∧ read F d s e (y.key F ν) = y.run F s f :=
    ⟨hx ok.1 (max_lt_iff.1 deep).1 fun a ha => same a (.inl ha), hy ok.2 (max_lt_iff.1 deep).2 fun a ha => same a (.inr ha)⟩
  have two {d s e} {x y v w : Meaning} (g : Meaning → Meaning → Meaning)
      (hg : ∀ x y, read F (d + 1) s e (g x y) = g (read F (d + 1) s e x) (read F (d + 1) s e y))
      (h : read F (d + 1) s e x = v ∧ read F (d + 1) s e y = w) : read F (d + 1) s e (g x y) = g v w := by rw [hg, h.1, h.2]
  intro x
  induction x with (intro d s e f ok deep same; obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_zero_of_lt deep))
  | lit q => change symbols.times (q • symbols.one) ((1 : ℚ) • symbols.one) = _; rw [one_smul, symbols.times_scale, symbols.times_one]; rfl
  | number p => exact (leaf _).trans (by simp only [Symbol.value, Body.run, F.right same])
  | load b p =>
    exact (leaf _).trans (congrArg (fun l => symbols.load ⟨b, l⟩) (places same))
  | add x y hx hy => exact two (· + ·) (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | mul x y hx hy => exact two symbols.times (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | max x y hx hy => exact two symbols.join (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | div x y hx hy => exact two symbols.over (by rintro ⟨x⟩ ⟨y⟩; rfl) (parts hx hy ok deep same)
  | call g x hx =>
    have hom : ∀ m, read F (d + 1) s e (symbols.call g m) = symbols.call g (read F (d + 1) s e m) := by rintro ⟨x⟩; rfl
    exact (hom _).trans (congrArg _ (hx ok deep same))
  | choose t x y hx hy =>
    have ⟨kx, ky⟩ := parts (s := s) hx hy ok (Nat.lt_of_succ_lt_succ deep) fun a ha => same a (.inr ha)
    exact (leaf _).trans (by simp only [Symbol.value, Body.run, F.right fun a ha => same a (.inl ha), kx, ky])
  | fold op n a x hx =>
    refine (leaf _).trans ?_
    simp only [Symbol.value, Body.run, F.right fun b hb => same b (.inl hb)]
    refine congrArg (op.value _) (funext fun k => hx ok.1 (Nat.lt_of_succ_lt_succ deep) fun b hb => ?_)
    by_cases h : b = a
    · simp [h]
    · simpa [h, ok.2 b hb h] using same b (.inr ⟨hb, h⟩)
  | before p => exact (leaf _).trans (congrArg s (places same))
  | recurrence l x y p hx hy =>
    have deep := max_lt_iff.1 (Nat.lt_of_succ_lt_succ deep)
    have inside (q : List ℤ) (b : ℕ) (hb : b ∈ x.reads F ∪ y.reads F) : bound l q f b = bound (l.map ν) q e (ν b) :=
      bound_number q (fun a ha => ok.2 a ha b hb) fun hl => same b (.inr ⟨hb, hl⟩)
    refine (leaf _).trans ?_
    simp only [Symbol.value, Body.run, places fun a ha => same a (.inl ha)]
    exact congrArg₂ (walk · · _) (funext fun q => hx ok.1.1 deep.1 fun b hb => inside q b (.inl hb))
      (funext fun s => funext fun q => hy ok.1.2 deep.2 fun b hb => inside q b (.inr hb))

/-- One key, one value, inside the step of a recurrence too: `s` is what it holds, whatever that is. -/
theorem free_run {ν μ : ℕ → ℕ} {x y : Body I} (hx : x.Right F ν) (hy : y.Right F μ) (one : x.key F ν = y.key F μ) (s : State) {e f g : Trips}
    (hf : ∀ a ∈ x.reads F, f a = e (ν a)) (hg : ∀ a ∈ y.reads F, g a = e (μ a)) : x.run F s f = y.run F s g :=
  (read_key F ν x hx (Nat.lt_succ_of_le (le_max_left x.depth y.depth)) hf).symm.trans
    (one ▸ read_key F μ y hy (Nat.lt_succ_of_le (le_max_right x.depth y.depth)) hg)
/-- **One key, one value.** The two values may give their loops other numbers. `f` and `g` are the trips of the loops around, by the names of each
value, and `e` by the numbers. -/
theorem free_key {ν μ : ℕ → ℕ} {x y : Body I} (hx : x.Right F ν) (hy : y.Right F μ) (one : x.key F ν = y.key F μ) {e f g : Trips}
    (hf : ∀ a ∈ x.reads F, f a = e (ν a)) (hg : ∀ a ∈ y.reads F, g a = e (μ a)) : x.value F f = y.value F g :=
  free_run F hx hy one 0 hf hg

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
