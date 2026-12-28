import Mathlib.Algebra.BigOperators.Group.Multiset.Basic
import Mathlib.Algebra.Ring.Defs
import NormalForm.Opset

/-!
# Fingerprints of kernels with types

`Hash` has one type of value. Here a value has a type, an operation is an operation at a type, and a conversion is an operation
from one type to another. An infinity that a kernel spells is an operation with no operand. The laws hold inside one type.
-/

namespace NormalForm.Core.Typed

/-- **The types and the operations.** The literals of a type are a ring: the rational numbers at a float type, the numbers modulo
`2 ^ n` at a whole one. `Pick` are the operations that take the larger or the lesser. Any other operation is an `Op`, whose
operands have an order: a conversion, a quotient, a power, a function, a load at a loaded index. -/
structure Sig where
  (Ty Op : Type)
  Lit : Ty → Type
  [ring : ∀ t, CommRing (Lit t)]
  Pick : Ty → Type
  pick {t : Ty} : Pick t → Lit t → Lit t → Lit t
  Place : Op → Type
  takes f : Place f → Ty
  gives : Op → Ty
  /-- The operation may give an infinity from finite operands, as an infinity that is spelled does. -/
  infinite : Op → Prop

variable {S : Sig} {α β : Type}
instance (t : S.Ty) : CommRing (S.Lit t) := S.ring t

/-- An expression of each type. `x - y` is `x + (-1) * y`, at a whole type too. -/
inductive Expr (S : Sig) (α : Type) : S.Ty → Type
  | lit {t} (q : S.Lit t) : Expr S α t
  | leaf {t} (a : α) : Expr S α t
  | add {t} (x y : Expr S α t) : Expr S α t
  | mul {t} (x y : Expr S α t) : Expr S α t
  | pick {t} (j : S.Pick t) (x y : Expr S α t) : Expr S α t
  | app (f : S.Op) (x : ∀ i, Expr S α (S.takes f i)) : Expr S α (S.gives f)

/-- No infinity is spelled in it. -/
def Expr.Finite {t : S.Ty} : Expr S α t → Prop
  | lit _ | leaf _ => True
  | add x y | mul x y | pick _ x y => x.Finite ∧ y.Finite
  | app f x => ¬ S.infinite f ∧ ∀ i, (x i).Finite

/-- The operations on values, with no law asked. -/
structure Ops (S : Sig) (V : S.Ty → Type) where
  lit {t} : S.Lit t → V t
  add {t} : V t → V t → V t
  mul {t} : V t → V t → V t
  pick {t} : S.Pick t → V t → V t → V t
  app f : (∀ i, V (S.takes f i)) → V (S.gives f)

def Ops.eval {V : S.Ty → Type} (O : Ops S V) (at_ : ∀ t, α → V t) {t : S.Ty} : Expr S α t → V t
  | .lit q => O.lit q
  | .leaf a => at_ _ a
  | .add x y => O.add (O.eval at_ x) (O.eval at_ y)
  | .mul x y => O.mul (O.eval at_ x) (O.eval at_ y)
  | .pick j x y => O.pick j (O.eval at_ x) (O.eval at_ y)
  | .app f x => O.app f fun i => O.eval at_ (x i)

/-- Which terms of each type some laws make equal. -/
abbrev Laws (S : Sig) (α : Type) := ∀ t, Expr S α t → Expr S α t → Prop

/-- **The laws that hold at every type.** The last two ask for an operand with no infinity in it. -/
inductive Base : Laws S α
  | add_comm {t} x y : Base t (.add x y) (.add y x)
  | add_assoc {t} x y z : Base t (.add (.add x y) z) (.add x (.add y z))
  | add_zero {t} x : Base t (.add x (.lit 0)) x
  | mul_comm {t} x y : Base t (.mul x y) (.mul y x)
  | mul_assoc {t} x y z : Base t (.mul (.mul x y) z) (.mul x (.mul y z))
  | one_mul {t} x : Base t (.mul (.lit 1) x) x
  | scale_add {t} q x y : Base t (.mul (.lit q) (.add x y)) (.add (.mul (.lit q) x) (.mul (.lit q) y))
  | pick_comm {t} j x y : Base t (.pick j x y) (.pick j y x)
  | pick_assoc {t} j x y z : Base t (.pick j (.pick j x y) z) (.pick j x (.pick j y z))
  | pick_self {t} j x : Base t (.pick j x x) x
  | add_lit {t} p q : Base t (.add (.lit p) (.lit q)) (.lit (p + q))
  | mul_lit {t} p q : Base t (.mul (.lit p) (.lit q)) (.lit (p * q))
  | pick_lit {t} j p q : Base t (.pick j (.lit p) (.lit q)) (.lit (S.pick j p q))
  | zero_mul {t} {x} : x.Finite → Base t (.mul (.lit 0) x) (.lit 0)
  | like {t} p q {x} : x.Finite → Base t (.add (.mul (.lit p) x) (.mul (.lit q) x)) (.mul (.lit (p + q)) x)

/-- **Equal by the laws `L`,** used anywhere inside a term. -/
inductive Same (L : Laws S α) : Laws S α
  | refl {t} x : Same L t x x
  | symm {t x y} : Same L t x y → Same L t y x
  | trans {t x y z} : Same L t x y → Same L t y z → Same L t x z
  | add {t x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.add x y) (.add x' y')
  | mul {t x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.mul x y) (.mul x' y')
  | pick {t} j {x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.pick j x y) (.pick j x' y')
  | app f {x x'} : (∀ i, Same L _ (x i) (x' i)) → Same L _ (.app f x) (.app f x')
  | law {t x y} : L t x y → Same L t x y

/-- **What a runner needs:** its operations have the laws. -/
def Ops.Has {V : S.Ty → Type} (O : Ops S V) (load : ∀ t, α → V t) (L : Laws S α) : Prop :=
  ∀ t x y, L t x y → O.eval load x = O.eval load y

/-- **One hash.** Terms that the laws call equal have one hash, under any operations with these laws. -/
theorem one_hash {V : S.Ty → Type} {O : Ops S V} {load : ∀ t, α → V t} {L : Laws S α} (has : O.Has load L) {t : S.Ty}
    {x y : Expr S α t} (h : Same L t x y) : O.eval load x = O.eval load y := by
  induction h with
  | refl => rfl
  | symm _ h => exact h.symm
  | trans _ _ h k => exact h.trans k
  | add _ _ h k | mul _ _ h k | pick _ _ _ h k => simp only [Ops.eval, h, k]
  | app _ _ h => simp only [Ops.eval, h]
  | law h => exact has _ _ _ h

/-- Terms up to the laws. -/
def setoid (L : Laws S α) (t : S.Ty) : Setoid (Expr S α t) := ⟨Same L t, .refl, .symm, .trans⟩

/-! ### A kernel -/

/-- A line of a kernel whose loops have run. A leaf is a name or a loaded cell, read at a type. A step of a reduction sets its
name to the operation on the name and the operand, and a choice on loops is the arm it takes. -/
inductive Line (S : Sig)
  | set (t : S.Ty) (v : Name) (e : Expr S (Name ⊕ Cell) t)
  | store (t : S.Ty) (c : Cell) (e : Expr S (Name ⊕ Cell) t)

/-- What the lines store, from what the names hold. A name holds one value for each type. -/
def Ops.run [DecidableEq S.Ty] {V : S.Ty → Type} (O : Ops S V) (load : ∀ t, Cell → V t) :
    (∀ t, Name → V t) → List (Line S) → List (Σ t, Cell × V t)
  | _, [] => []
  | held, .set t v e :: l =>
      O.run load (Function.update held t (Function.update (held t) v (O.eval (fun t => Sum.elim (held t) (load t)) e))) l
  | held, .store t c e :: l => ⟨t, c, O.eval (fun t => Sum.elim (held t) (load t)) e⟩ :: O.run load held l

/-- Terms as values: an operation is itself. -/
def terms (S : Sig) (α : Type) : Ops S (Expr S α) := ⟨.lit, .add, .mul, .pick, .app⟩

/-- **What a kernel computes:** each stored cell with its type and its term, up to the laws. -/
def meaning [DecidableEq S.Ty] (L : Laws S Cell) (l : List (Line S)) : Multiset (Σ t, Cell × Quotient (setoid L t)) :=
  Multiset.ofList (((terms S Cell).run (fun _ => .leaf) (fun _ _ => .lit 0) l).map fun e => ⟨e.1, e.2.1, Quotient.mk _ e.2.2⟩)

/-- The fingerprint: one value for each stored cell, made of its type, the cell and its hash, and all of them added. -/
def Ops.fingerprint [DecidableEq S.Ty] {V : S.Ty → Type} {W : Type} [AddCommMonoid W] (O : Ops S V) (load : ∀ t, Cell → V t)
    (place : ∀ t, Cell → V t → W) (l : List (Line S)) : W :=
  ((O.run load (fun _ _ => O.lit 0) l).map fun e => place e.1 e.2.1 e.2.2).sum

/-- **One meaning, one fingerprint,** under any operations with the laws. The run writes no term out. -/
theorem same_fingerprint [DecidableEq S.Ty] {V : S.Ty → Type} {W : Type} [AddCommMonoid W] {O : Ops S V}
    {load : ∀ t, Cell → V t} {L : Laws S Cell} (has : O.Has load L) (place : ∀ t, Cell → V t → W) {l m : List (Line S)}
    (h : meaning L l = meaning L m) : O.fingerprint load place l = O.fingerprint load place m := by
  have inner (held : ∀ t, Name → Expr S Cell t) {t} (e : Expr S (Name ⊕ Cell) t) :
      O.eval (fun t => Sum.elim (fun v => O.eval load (held t v)) (load t)) e =
        O.eval load ((terms S Cell).eval (fun t => Sum.elim (held t) .leaf) e) := by
    induction e with
    | leaf a => cases a <;> rfl
    | _ => simp only [terms, Ops.eval, *]
  have run (l : List (Line S)) : ∀ held : ∀ t, Name → Expr S Cell t, O.run load (fun t v => O.eval load (held t v)) l =
      ((terms S Cell).run (fun _ => .leaf) held l).map fun e => ⟨e.1, e.2.1, O.eval load e.2.2⟩ := by
    induction l with
    | nil => exact fun _ => rfl
    | cons s l ih =>
      intro held
      cases s with
      | store t c e => simp only [Ops.run, List.map_cons, inner, ih]
      | set t v e =>
        simp only [Ops.run, inner, ← ih]; congr 1; funext s w
        by_cases hs : s = t
        · subst hs; by_cases hw : w = v <;> simp [hw]
        · simp [hs]
  have read (l : List (Line S)) : O.fingerprint load place l = ((meaning L l).map fun e =>
      place e.1 e.2.1 (Quotient.lift (O.eval load) (fun _ _ => one_hash has) e.2.2)).sum := by
    rw [Ops.fingerprint, show (fun t (_ : Name) => O.lit 0) = fun t v => O.eval load (.lit 0 : Expr S Cell t) from rfl, run, meaning]
    simp [Function.comp_def]; rfl
  rw [read, h, ← read]

end NormalForm.Core.Typed
