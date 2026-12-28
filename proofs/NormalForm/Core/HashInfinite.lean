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
def float : Sig where
  Ty := Unit
  Op := Function ⊕ Bool
  Lit _ := ℚ
  ring _ := inferInstanceAs (CommRing ℚ)
  Pick _ := Unit
  pick _ := (max : ℚ → ℚ → ℚ)
  Place := Sum.elim (fun _ => Unit) fun _ => Empty
  takes _ _ := ()
  gives _ := ()
  infinite f := f.isRight

abbrev Float (α : Type) := Expr float α ()
def num (q : ℚ) : Float α := .lit (S := float) (t := ()) q
def inf (up : Bool) : Float α := .app (S := float) (.inr up) nofun
def call (f : Function) (x : Float α) : Float α := .app (S := float) (.inl f) fun _ => x
def most (x y : Float α) : Float α := .pick (S := float) (t := ()) () x y

/-- **The laws of an infinity,** and of a function of a literal. Not here: `inf - inf`, `0 * inf`, a value times `inf`. -/
inductive Infinite : Laws float α
  | call_lit f p q : f.value p = some q → Infinite () (call f (num p)) (num q)
  | add {x} up : x.Finite → Infinite () (.add x (inf up)) (inf up)
  | twice up : Infinite () (.add (inf up) (inf up)) (inf up)
  | scale {q} up : q ≠ 0 → Infinite () (.mul (num q) (inf up)) (inf (up == decide (0 < q)))
  | least x : Infinite () (most (inf false) x) x
  | greatest {x} : x.Finite → Infinite () (most (inf true) x) (inf true)
  | exp_least : Infinite () (call .exp (inf false)) (num 0)
  | exp_greatest : Infinite () (call .exp (inf true)) (inf true)

/-- **A value of the runner:** a hash, an infinity with its sign, or refused. -/
inductive Value (V : Type)
  | fin (v : V)
  | inf (up : Bool)
  | refused
  deriving DecidableEq

namespace Value
/-- A sum takes in what is finite. The two infinities together are no number. -/
def plus [Add V] : Value V → Value V → Value V
  | fin x, fin y => fin (x + y)
  | inf up, fin _ | fin _, inf up => inf up
  | inf up, inf up' => if up = up' then inf up else refused
  | refused, _ | _, refused => refused

variable [AddCommGroup V] [Module ℚ V] (A : Model V) (sign : V → Option Bool)

/-- `sign` says of a hash that is a literal other than zero whether it is above zero. An infinity times any other hash is refused. -/
def times : Value V → Value V → Value V
  | fin x, fin y => fin (A.times x y)
  | inf up, fin x | fin x, inf up => (sign x).elim refused fun s => inf (up == s)
  | _, _ => refused
def larger : Value V → Value V → Value V
  | refused, _ | _, refused => refused
  | inf false, x | x, inf false => x
  | inf true, _ | _, inf true => inf true
  | fin x, fin y => fin (A.join x y)
def called : Function → Value V → Value V
  | f, fin x => fin (A.call f x)
  | .exp, inf up => if up then inf true else fin 0
  | _, _ => refused

/-- **The operations of a model, with infinities.** -/
def ops : Ops float fun _ => Value V where
  lit := fun q : ℚ => fin (q • A.one)
  add := plus
  mul := times A sign
  pick _ := larger A
  app
    | .inl f, x => called A f (x ())
    | .inr up, _ => inf up

/-- **The laws are kept with infinities.** What is asked of `sign` beside its answer on a literal: a product of two hashes is a
literal other than zero only where both are. So what one spelling refuses, every spelling refuses. -/
theorem has_laws (lit : ∀ q : ℚ, sign (q • A.one) = if q = 0 then none else some (decide (0 < q)))
    (both : ∀ x y, sign (A.times x y) = (sign x).bind fun s => (sign y).map (s == ·)) (load : α → V) :
    (ops A sign).Has (fun _ a => fin (load a)) (Base ⊔ Infinite) := by
  have scale (q : ℚ) x : A.times (q • A.one) x = q • x := by rw [A.times_scale, A.times_one]
  have finite {t} (x : Expr float α t) : x.Finite → ∃ v, (ops A sign).eval (fun _ a => fin (load a)) x = fin v := by
    induction x with
    | lit q => exact fun _ => ⟨_, rfl⟩
    | leaf a => exact fun _ => ⟨_, rfl⟩
    | add _ _ h k | mul _ _ h k | pick _ _ _ h k =>
      rintro ⟨f, g⟩; obtain ⟨⟨v, h⟩, w, k⟩ := And.intro (h f) (k g); simp only [Ops.eval, h, k]; exact ⟨_, rfl⟩
    | app f x h =>
      rcases f with f | up; · exact fun a => (h () (a.2 ())).elim fun v h => ⟨A.call f v, congrArg (called A f) h⟩
      exact fun a => absurd rfl a.1
  have zero : sign 0 = none := by simpa using lit 0
  have one : sign A.one = some true := by simpa using lit 1
  have nil x : A.times 0 x = 0 := by simpa using scale 0 x
  have mul_comm x y : times A sign x y = times A sign y x := by
    rcases x with x | _ | _ <;> rcases y with y | _ | _ <;> simp [times, A.times_comm]
  have mul_assoc x y z : times A sign (times A sign x y) z = times A sign x (times A sign y z) := by
    rcases x with _ | up | _ <;> rcases y with _ | up' | _ <;> rcases z with _ | up'' | _ <;> simp only [times, both, A.times_assoc] <;> first
      | rename_i v; rcases sign v with _ | _ | _ <;> simp; done
      | rename_i v w; rcases h : sign v with _ | _ | _ <;> rcases k : sign w with _ | _ | _ <;> simp [h, k]
  have add_assoc (x y z : Value V) : plus (plus x y) z = plus x (plus y z) := by
    rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> rcases z with z | (_ | _) | _ <;> simp [plus, _root_.add_assoc]
  have scale_add (q : ℚ) (x y : Value V) : times A sign (fin (q • A.one)) (plus x y) =
      plus (times A sign (fin (q • A.one)) x) (times A sign (fin (q • A.one)) y) := by
    by_cases h : q = 0 <;> rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> by_cases k : 0 < q <;>
      simp [plus, times, scale, lit, zero, nil, h, k]
  have join_assoc x y z : larger A (larger A x y) z = larger A x (larger A y z) := by
    rcases x with x | (_ | _) | _ <;> rcases y with y | (_ | _) | _ <;> rcases z with z | (_ | _) | _ <;> simp [larger, A.join_assoc]
  rintro t x y (h | h) <;> cases h
  case inl.mul_comm => exact mul_comm ..
  case inl.mul_assoc => exact mul_assoc ..
  case inl.add_assoc => exact add_assoc ..
  case inl.scale_add => exact scale_add ..
  case inl.pick_assoc => exact join_assoc ..
  case inl.add_comm => exact (show ∀ x y : Value V, plus x y = plus y x by
    rintro (_ | (_ | _) | _) (_ | (_ | _) | _) <;> simp [plus, _root_.add_comm]) _ _
  case inl.pick_comm => exact (show ∀ x y, larger A x y = larger A y x by
    rintro (_ | (_ | _) | _) (_ | (_ | _) | _) <;> simp [larger, A.join_comm]) _ _
  case inl.add_zero => exact (show ∀ x : Value V, plus x (fin ((0 : ℚ) • A.one)) = x by rintro (_ | _ | _) <;> simp [plus]) _
  case inl.one_mul => exact (show ∀ x : Value V, times A sign (fin ((1 : ℚ) • A.one)) x = x by
    rintro (_ | (_ | _) | _) <;> simp [times, one, A.times_one]) _
  case inl.pick_self => exact (show ∀ x : Value V, larger A x x = x by rintro (_ | (_ | _) | _) <;> simp [larger, A.join_self]) _
  case inl.add_lit => exact congrArg fin (add_smul (R := ℚ) ..).symm
  case inl.mul_lit => exact congrArg fin ((scale ..).trans (smul_smul (M := ℚ) ..))
  case inl.pick_lit => exact congrArg fin (A.join_lit ..)
  case inl.zero_mul h =>
    obtain ⟨v, h⟩ := finite _ h
    exact (congrArg (times A sign _) h).trans (congrArg fin ((scale (0 : ℚ) v).trans ((zero_smul ℚ v).trans (zero_smul ℚ _).symm)))
  case inl.like h =>
    obtain ⟨v, h⟩ := finite _ h; have h (y) := congrArg (times A sign y) h
    exact (congrArg₂ plus (h _) (h _)).trans (.trans (congrArg fin ((congrArg₂ (· + ·) (scale ..) (scale ..)).trans
      ((add_smul (R := ℚ) ..).symm.trans (scale ..).symm))) (h (fin ((_ + _ : ℚ) • A.one))).symm)
  case inr.call_lit h => exact congrArg fin (A.call_lit _ _ _ h)
  case inr.add h => obtain ⟨v, h⟩ := finite _ h; exact congrArg (plus · _) h
  case inr.twice => exact ite_eq_left rfl
  case inr.scale h => exact congrArg (Option.elim · refused _) ((lit _).trans (ite_eq_right h))
  case inr.least => exact (show ∀ x : Value V, larger A (inf false) x = x by rintro (_ | _ | _) <;> rfl) _
  case inr.greatest h => obtain ⟨v, h⟩ := finite _ h; exact congrArg (larger A _) h
  case inr.exp_least => exact congrArg fin (zero_smul ℚ _).symm
  case inr.exp_greatest => rfl
end Value

/-! ### A minimum, and a product over a loop -/

/-- A minimum as a maximum: `min x y = -max (-x) (-y)`. -/
def least [AddCommGroup V] [Module ℚ V] (A : Model V) (x y : V) : V := -A.join (-x) (-y)

/-- **It has the laws of a minimum at a float type,** and nothing is asked for it. The other way round it gives the maximum. -/
theorem least_laws [AddCommGroup V] [Module ℚ V] (A : Model V) (x y z : V) (p q : ℚ) :
    least A x y = least A y x ∧ least A (least A x y) z = least A x (least A y z) ∧ least A x x = x ∧
      least A (p • A.one) (q • A.one) = min p q • A.one ∧ -least A (-x) (-y) = A.join x y := by
  refine ⟨by rw [least, A.join_comm, least], by simp [least, A.join_assoc], by simp [least, A.join_self], ?_, by simp [least]⟩
  rw [least, ← neg_smul, ← neg_smul, A.join_lit, ← neg_smul]; rcases le_total p q with h | h <;> simp [h]

/-- **A product over a loop** starts at 1 and takes a factor at each trip. The trips have no order, and `n` trips with one factor
`q * x` are `q ^ n` times `x` taken `n` times. No shorter form of that is a law. -/
theorem trips [AddCommGroup V] [Module ℚ V] (A : Model V) :
    (∀ l m : List V, l.Perm m → l.foldl A.times A.one = m.foldl A.times A.one) ∧
      ∀ (q : ℚ) x n, (List.replicate n (q • x)).foldl A.times A.one = q ^ n • (List.replicate n x).foldl A.times A.one := by
  refine ⟨fun l m h => h.foldl_eq' (fun x _ y _ z => by rw [A.times_assoc, A.times_comm x, ← A.times_assoc]) _, fun q x n => ?_⟩
  induction n with
  | zero => simp
  | succ n h => rw [List.replicate_succ', List.replicate_succ', List.foldl_append, List.foldl_append, h]; simp only [List.foldl_cons,
      List.foldl_nil]; rw [A.times_scale, A.times_comm, A.times_scale, A.times_comm, smul_smul, pow_succ]

end NormalForm.Core.Typed
