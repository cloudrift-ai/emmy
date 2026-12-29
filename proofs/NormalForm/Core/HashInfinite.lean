import NormalForm.Core.Hash
import NormalForm.Core.HashTyped

/-!
# Infinities, a minimum, and a product over a loop

A float type with two infinities that a kernel may spell. A loaded value is no infinity.
-/

namespace NormalForm.Core.Typed
open Hash (Model)
variable {α V : Type}

/-- One float type. The operations with an order are the functions, and `inf up`: the infinity where `up`, or its negative. -/
def float : Sig := {
  Ty := Unit, Op := Function ⊕ Bool, Lit _ := ℚ, ring _ := inferInstanceAs (CommRing ℚ), Pick _ := Unit,
  pick _ := (max : ℚ → ℚ → ℚ), Place := Sum.elim (fun _ => Unit) fun _ => Empty, takes _ _ := (), gives _ := (),
  infinite f := f.isRight, Way := Empty, holds _ _ := False, float _ := True, same _ _ := True, cast := nofun, value _ _ := none }
abbrev Float (α : Type) := Expr float α ()
def loaded (a : α) : Float α := .leaf (S := float) (t := ()) a
def num (q : ℚ) : Float α := .lit (S := float) (t := ()) q
def inf (up : Bool) : Float α := .app (S := float) (.inr up) nofun
def call (f : Function) (x : Float α) : Float α := .app (S := float) (.inl f) fun _ => x
def most (x y : Float α) : Float α := .pick (S := float) (t := ()) () x y
-- `low` is what a maximum over a loop starts from. What is computed: a function of a literal, and a function of an infinity.
variable (low : ℚ) (value : Function → ℚ → Option ℚ) (limit : Function → Bool → Option (ℚ ⊕ Bool))

/-- **What holds of an infinity and of a function of a literal.** No runner has these as rules. They follow from its numbers. -/
inductive Infinite : Laws float α
  | call_lit f p q : value f p = some q → Infinite () (call f (num p)) (num q)
  | limit f up a : limit f up = some a → Infinite () (call f (inf up)) (a.elim num inf)
  | add {x} up : x.Finite → Infinite () (.add x (inf up)) (inf up)
  | twice up : Infinite () (.add (inf up) (inf up)) (inf up)
  | scale {q} up : q ≠ 0 → Infinite () (.mul (num q) (inf up)) (inf (up == decide (0 < q)))
  | start a : Infinite () (most (num low) (loaded a)) (loaded a)
  | least {x} : x.Finite → Infinite () (most (inf false) x) x
  | greatest x : Infinite () (most (inf true) x) (inf true)

/-- **A value of the runner:** a hash, an infinity with its sign, or what is not a number. -/
inductive Value (V : Type)
  | fin (v : V) | inf (up : Bool) | nan
namespace Value
/-- A sum takes in what is finite. The two infinities together are no number. -/
def plus [Add V] : Value V → Value V → Value V
  | fin x, fin y => fin (x + y)
  | inf up, fin _ | fin _, inf up => inf up
  | inf up, inf up' => if up = up' then inf up else nan
  | nan, _ | _, nan => nan
variable [AddCommGroup V] [Module ℚ V] (A : Model V) (call : Function → V → V)
variable {R : Type} [Field R] [LinearOrder R] [IsStrictOrderedRing R] (number : V → R)

/-- The sign of the number that a hash has in this run, or none where the number is 0. -/
def sign (v : V) : Option Bool := if number v = 0 then none else some (decide (0 < number v))
def times : Value V → Value V → Value V
  | fin x, fin y => fin (A.times x y)
  | inf up, fin x | fin x, inf up => (sign number x).elim nan fun s => inf (up == s)
  | _, _ => nan
/-- The larger one. As on the card, what is not a number gives way to the other operand. -/
def larger : Value V → Value V → Value V
  | nan, x | x, nan => x
  | inf false, x | x, inf false => x
  | inf true, _ | _, inf true => inf true
  | fin x, fin y => fin (A.join x y)
-- So `max(-inf, x)` is `x` for a number and an infinity alone.
example : larger A (inf false) nan = inf false := rfl
-- **An infinity has no negative,** so `x - x` is no number there. The theorems on a `Model` have a negative for every value.
example (up : Bool) (x : Value V) : plus (inf up) x ≠ fin 0 := by rcases x with _ | (_ | _) | _ <;> cases up <;> simp [plus]
def called : Function → Value V → Value V
  | f, fin x => fin (call f x)
  | f, inf up => (limit f up).elim nan (Sum.elim (fun q => fin (q • A.one)) inf)
  | _, nan => nan
/-- **The operations of a model, with infinities.** -/
def ops : Ops float fun _ => Value V where
  lit := fun q : ℚ => fin (q • A.one)
  add := plus
  mul := times A number
  pick _ := larger A
  app | .inl f, x => called limit A call f (x ()) | .inr up, _ => inf up
  conv := nofun

/-- **The laws are kept with infinities,** where each hash has an exact number in the run: that of a literal is the literal, and
that of a product is the product. `call` is any function that gives the literals of the table `value`. -/
theorem has_laws (literal : ∀ q : ℚ, number (q • A.one) = q) (product : ∀ x y, number (A.times x y) = number x * number y)
    (table : ∀ f p q, value f p = some q → call f (p • A.one) = q • A.one) (load : α → V)
    (first : ∀ a, A.join (low • A.one) (load a) = load a) :
    (ops limit A call number).Has (fun _ a => fin (load a)) (Base ⊔ Infinite low value limit) := by
  have lit (q : ℚ) : sign number (q • A.one) = if q = 0 then none else some (decide (0 < q)) := by simp [sign, literal]
  have both x y : sign number (A.times x y) = (sign number x).bind fun s => (sign number y).map (s == ·) := by
    by_cases h : number x = 0; · simp [sign, product, h]
    by_cases k : number y = 0; · simp [sign, product, k]
    rcases lt_or_gt_of_ne h with h | h <;> rcases lt_or_gt_of_ne k with k | k <;>
      simp [sign, product, h.ne, h.ne', k.ne, k.ne', h, k, h.not_gt, k.not_gt, mul_pos_iff]
  have scale (q : ℚ) x : A.times (q • A.one) x = q • x := by rw [A.times_scale, A.times_one]
  have finite {t} (x : Expr float α t) : x.Finite → ∃ v, (ops limit A call number).eval (fun _ a => fin (load a)) x = fin v := by
    induction x with
    | lit _ | leaf _ => exact fun _ => ⟨_, rfl⟩
    | add _ _ h k | mul _ _ h k | pick _ _ _ h k =>
      rintro ⟨f, g⟩; obtain ⟨⟨v, h⟩, w, k⟩ := And.intro (h f) (k g); simp only [Ops.eval, h, k]; exact ⟨_, rfl⟩
    | app f x h =>
      rcases f with f | up; · exact fun a => (h () (a.2 ())).elim fun v h => ⟨call f v, congrArg (called limit A call f) h⟩
      exact fun a => absurd rfl a.1
    | conv c => exact c.elim
  have zero : sign number 0 = none := by simpa using lit 0
  have one : sign number A.one = some true := by simpa using lit 1
  have nil x : A.times 0 x = 0 := by simpa using scale 0 x
  have mul_comm x y : times A number x y = times A number y x := by
    rcases x with x | _ | _ <;> rcases y with y | _ | _ <;> simp [times, A.times_comm]
  have mul_assoc x y z : times A number (times A number x y) z = times A number x (times A number y z) := by
    rcases x with _ | up | _ <;> rcases y with _ | up' | _ <;> rcases z with _ | up'' | _ <;> simp only [times, both, A.times_assoc] <;> first
      | rename_i v; rcases sign number v with _ | _ | _ <;> simp; done
      | rename_i v w; rcases h : sign number v with _ | _ | _ <;> rcases k : sign number w with _ | _ | _ <;> simp [h, k]
  have add_assoc (x y z : Value V) : plus (plus x y) z = plus x (plus y z) := by
    rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> rcases z with z | (_ | _) | _ <;> simp [plus, _root_.add_assoc]
  have scale_add (q : ℚ) (x y : Value V) : times A number (fin (q • A.one)) (plus x y) =
      plus (times A number (fin (q • A.one)) x) (times A number (fin (q • A.one)) y) := by
    by_cases h : q = 0 <;> rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> by_cases k : 0 < q <;>
      simp [plus, times, scale, lit, zero, nil, h, k]
  have join_assoc x y z : larger A (larger A x y) z = larger A x (larger A y z) := by
    rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> rcases z with z | (_ | _) | _ <;> simp [larger, A.join_assoc]
  rintro t x y (h | h) <;> cases h
  any_goals first | exact mul_comm .. | exact mul_assoc .. | exact add_assoc .. | exact scale_add .. | exact join_assoc ..
  case inl.add_comm => exact (show ∀ x y : Value V, plus x y = plus y x by
    rintro (_ | (_ | _) | _) (_ | (_ | _) | _) <;> simp [plus, _root_.add_comm]) _ _
  case inl.pick_comm => exact (show ∀ x y, larger A x y = larger A y x by
    rintro (_ | (_ | _) | _) (_ | (_ | _) | _) <;> simp [larger, A.join_comm]) _ _
  case inl.add_zero => exact (show ∀ x : Value V, plus x (fin ((0 : ℚ) • A.one)) = x by rintro (_ | _ | _) <;> simp [plus]) _
  case inl.one_mul => exact (show ∀ x : Value V, times A number (fin ((1 : ℚ) • A.one)) x = x by
    rintro (_ | (_ | _) | _) <;> simp [times, one, A.times_one]) _
  case inl.pick_self => exact (show ∀ x : Value V, larger A x x = x by rintro (_ | (_ | _) | _) <;> simp [larger, A.join_self]) _
  case inl.add_lit => exact congrArg fin (add_smul (R := ℚ) ..).symm
  case inl.mul_lit => exact congrArg fin ((scale ..).trans (smul_smul (M := ℚ) ..))
  case inl.pick_lit => exact congrArg fin (A.join_lit ..)
  case inl.zero_mul h =>
    obtain ⟨v, h⟩ := finite _ h
    exact (congrArg (times A number _) h).trans (congrArg fin ((scale (0 : ℚ) v).trans ((zero_smul ℚ v).trans (zero_smul ℚ _).symm)))
  case inl.like h =>
    obtain ⟨v, h⟩ := finite _ h; have h (y) := congrArg (times A number y) h
    exact (congrArg₂ plus (h _) (h _)).trans (.trans (congrArg fin ((congrArg₂ (· + ·) (scale ..) (scale ..)).trans
      ((add_smul (R := ℚ) ..).symm.trans (scale ..).symm))) (h (fin ((_ + _ : ℚ) • A.one))).symm)
  case inr.call_lit h => exact congrArg fin (table _ _ _ h)
  case inr.add h => obtain ⟨v, h⟩ := finite _ h; exact congrArg (plus · _) h
  case inr.twice => exact ite_eq_left rfl
  case inr.scale h => exact congrArg (Option.elim · nan _) ((lit _).trans (ite_eq_right h))
  case inr.start a => exact congrArg fin (first a)
  case inr.least h => obtain ⟨v, h⟩ := finite _ h; exact (congrArg (larger A _) h).trans h.symm
  case inr.greatest => exact (show ∀ x : Value V, larger A (inf true) x = inf true by rintro (_ | (_ | _) | _) <;> rfl) _
  case inr.limit a h => rcases a with _ | _ <;> exact congrArg (Option.elim · nan _) h
end Value
/-! ### A minimum, and a product over a loop -/
variable [AddCommGroup V] [Module ℚ V]
/-- A minimum as a maximum: `min x y = -max (-x) (-y)`. -/
def least (A : Model V) (x y : V) : V := -A.join (-x) (-y)
/-- **It has the laws of a minimum at a float type,** and nothing is asked for it. The other way round it gives the maximum. -/
theorem least_laws (A : Model V) (x y z : V) (p q : ℚ) :
    least A x y = least A y x ∧ least A (least A x y) z = least A x (least A y z) ∧ least A x x = x ∧
      least A (p • A.one) (q • A.one) = min p q • A.one ∧ -least A (-x) (-y) = A.join x y ∧
      (A.join (p • A.one) (-x) = -x → least A (-p • A.one) x = x) := by
  refine ⟨by rw [least, A.join_comm, least], by simp [least, A.join_assoc], by simp [least, A.join_self], ?_, by simp [least], fun h => by simp [least, h]⟩
  rw [least, ← neg_smul, ← neg_smul, A.join_lit, ← neg_smul]; rcases le_total p q with h | h <;> simp [h]

/-- **A product over a loop** starts at 1 and takes a factor at each trip. The trips have no order, and `n` trips with one factor
`q * x` are `q ^ n` times `x` taken `n` times. No shorter form of that is a law. In a sum, `n` trips with `x` are `n * x`. -/
theorem trips (A : Model V) : (∀ l m : List V, l.Perm m → l.foldl A.times A.one = m.foldl A.times A.one) ∧
      ∀ (q : ℚ) x n, (List.replicate n (q • x)).foldl A.times A.one = q ^ n • (List.replicate n x).foldl A.times A.one ∧
        (List.replicate n x).sum = (n : ℚ) • x := by
  refine ⟨fun l m h => h.foldl_eq' (fun x _ y _ z => by rw [A.times_assoc, A.times_comm x, ← A.times_assoc]) _, fun q x n => ?_⟩
  refine ⟨?_, by rw [List.sum_replicate, Nat.cast_smul_eq_nsmul]⟩; induction n with
  | zero => simp
  | succ n h => rw [List.replicate_succ', List.replicate_succ', List.foldl_append, List.foldl_append, h]; simp only [List.foldl_cons,
      List.foldl_nil]; rw [A.times_scale, A.times_comm, A.times_scale, A.times_comm, smul_smul, pow_succ]

end NormalForm.Core.Typed
