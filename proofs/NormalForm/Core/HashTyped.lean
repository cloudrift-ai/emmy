import Mathlib.Algebra.BigOperators.Group.Multiset.Basic
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Ring
import NormalForm.Opset

/-!
# Fingerprints of kernels with types

Numbers are exact, and a type is a set of numbers with a way to bring any number into it. An operation is an operation at a
type, and only a conversion goes from one type to another. A conversion does nothing to a number that its type has.
-/
namespace NormalForm.Core.Typed

/-- **The types and the operations.** The literals of a type are a ring: the rational numbers at a float type, the numbers modulo
`2 ^ n` at a whole one. `Pick` are the operations that take the larger or the lesser. Any other operation is an `Op`, whose
operands have an order: a quotient, a power, a function, a load at a loaded index. -/
structure Sig where
  (Ty Op : Type)
  (Lit Pick : Ty → Type)
  [ring : ∀ t, CommRing (Lit t)]
  pick {t : Ty} : Pick t → Lit t → Lit t → Lit t
  Place : Op → Type
  takes f : Place f → Ty
  gives : Op → Ty
  /-- The operation may give an infinity from finite operands, as an infinity that is spelled does. -/ infinite : Op → Prop
  /-- The ways into a type: to the nearest, modulo `2 ^ n`, or cut toward zero. -/ Way : Type
  /-- The first type has every number of the second. -/ holds : Ty → Ty → Prop
  /-- A minus never rounds at such a type, and a larger or lesser of two is the same one at both types. -/
  float : Ty → Prop
  same {r t : Ty} : Pick r → Pick t → Prop
  /-- What a literal is in another type, where that is computed. -/ cast {s} (c : Way) t : Lit s → Option (Lit t)
  /-- What an operation on literals is, where that is computed. -/ value f : (∀ i, Lit (takes f i)) → Option (Lit (gives f))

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
  | conv (c : S.Way) {s} (t) (x : Expr S α s) : Expr S α t
/-- No infinity is spelled in it. -/
def Expr.Finite {t : S.Ty} : Expr S α t → Prop
  | lit _ | leaf _ => True
  | add x y | mul x y | pick _ x y => x.Finite ∧ y.Finite
  | app f x => ¬ S.infinite f ∧ ∀ i, (x i).Finite
  | conv _ _ x => x.Finite

/-- The operations on values, with no law asked. -/
structure Ops (S : Sig) (V : S.Ty → Type) where
  lit {t} : S.Lit t → V t
  add {t} : V t → V t → V t
  mul {t} : V t → V t → V t
  pick {t} : S.Pick t → V t → V t → V t
  app f : (∀ i, V (S.takes f i)) → V (S.gives f)
  conv (c : S.Way) {s} t : V s → V t
def Ops.eval {V : S.Ty → Type} (O : Ops S V) (at_ : ∀ t, α → V t) {t : S.Ty} : Expr S α t → V t
  | .lit q => O.lit q
  | .leaf a => at_ _ a
  | .add x y => O.add (O.eval at_ x) (O.eval at_ y)
  | .mul x y => O.mul (O.eval at_ x) (O.eval at_ y)
  | .pick j x y => O.pick j (O.eval at_ x) (O.eval at_ y)
  | .app f x => O.app f fun i => O.eval at_ (x i)
  | .conv c t x => O.conv c t (O.eval at_ x)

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

/-- **What holds of conversions and of literals.** The first three say of types that a number stays where it is, and the next two
that a minus and a larger or lesser of two never round. -/
inductive Facts : Laws S α
  | own c {t} x : Facts t (.conv c t x) x
  | through c d {r s} t (x : Expr S α r) : S.holds s r → Facts t (.conv c t (.conv d s x)) (.conv c t x)
  | way c d {r} t (x : Expr S α r) : S.holds t r → Facts t (.conv c t x) (.conv d t x)
  | sign c {r t} (x : Expr S α r) : S.holds t r → S.float r → S.float t →
      Facts t (.conv c t (.mul (.lit (-1)) x)) (.mul (.lit (-1)) (.conv c t x))
  | pick c {r t} j k (x y : Expr S α r) : S.holds t r → S.same j k →
      Facts t (.conv c t (.pick j x y)) (.pick k (.conv c t x) (.conv c t y))
  | cast c {s t} (p : S.Lit s) q : S.cast c t p = some q → Facts t (.conv c t (.lit p)) (.lit q)
  | value f p q : S.value f p = some q → Facts _ (.app f fun i => .lit (p i)) (.lit q)
/-- **Equal by the laws `L`,** used anywhere inside a term. -/
inductive Same (L : Laws S α) : Laws S α
  | refl {t} x : Same L t x x
  | symm {t x y} : Same L t x y → Same L t y x
  | trans {t x y z} : Same L t x y → Same L t y z → Same L t x z
  | add {t x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.add x y) (.add x' y')
  | mul {t x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.mul x y) (.mul x' y')
  | pick {t} j {x x' y y'} : Same L t x x' → Same L t y y' → Same L t (.pick j x y) (.pick j x' y')
  | app f {x x'} : (∀ i, Same L _ (x i) (x' i)) → Same L _ (.app f x) (.app f x')
  | conv c {s} t {x x'} : Same L s x x' → Same L t (.conv c t x) (.conv c t x')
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
  | app _ _ h | conv _ _ _ h => simp only [Ops.eval, h]
  | law h => exact has _ _ _ h

/-- **Exact numbers `N` beside the values of each type.** Each value is a number, and each way brings a number into a type. -/
structure Numbers (S : Sig) (V : S.Ty → Type) (N : Type) where
  number {t} : V t → N
  into (c : S.Way) t : N → V t
  /-- A number that the type has stays as it is, whatever the way. -/ stays c {t} (v : V t) : into c t (number v) = v
  holds {s r} : S.holds s r → ∀ v : V r, ∃ w : V s, number w = number v

/-- **The facts hold in the model of the owner:** a conversion is the way into its type, taken from the exact number. -/
theorem facts {V : S.Ty → Type} {N : Type} (M : Numbers S V N) {O : Ops S V} (load : ∀ t, α → V t)
    (conv : ∀ c {s} t (v : V s), O.conv c t v = M.into c t (M.number v))
    (sign : ∀ {r t}, S.float r → S.float t → ∀ (v : V r) (w : V t), M.number w = M.number v →
      M.number (O.mul (O.lit (-1)) w) = M.number (O.mul (O.lit (-1)) v))
    (pick : ∀ {r t} j k, S.same j k → ∀ (v v' : V r) (w w' : V t), M.number w = M.number v → M.number w' = M.number v' →
      M.number (O.pick k w w') = M.number (O.pick j v v'))
    (cast : ∀ c {s} t (p : S.Lit s) q, S.cast c t p = some q → M.into c t (M.number (O.lit p)) = O.lit q)
    (value : ∀ f p q, S.value f p = some q → O.app f (fun i => O.lit (p i)) = O.lit q) : O.Has load Facts := by
  rintro t _ _ (⟨c, x⟩ | ⟨c, d, _, x, h⟩ | ⟨c, d, _, x, h⟩ | ⟨c, x, h, f, g⟩ | ⟨c, j, k, x, y, h, e⟩ | ⟨c, p, q, h⟩ | ⟨f, p, q, h⟩) <;> simp only [Ops.eval, conv]
  · exact M.stays c _
  · obtain ⟨w, h⟩ := M.holds h (O.eval load x); rw [← h, M.stays]
  · obtain ⟨w, h⟩ := M.holds h (O.eval load x); rw [← h, M.stays, M.stays]
  · obtain ⟨w, h⟩ := M.holds h (O.eval load x); rw [← sign f g _ w h, M.stays, ← h, M.stays]
  · obtain ⟨⟨w, h⟩, w', h'⟩ := And.intro (M.holds h (O.eval load x)) (M.holds h (O.eval load y))
    rw [← pick j k e _ _ w w' h h', M.stays, ← h, ← h', M.stays, M.stays]
  · exact cast _ _ _ _ h
  · exact value _ _ _ h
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
def terms (S : Sig) (α : Type) : Ops S (Expr S α) := ⟨.lit, .add, .mul, .pick, .app, .conv⟩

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
    induction e with | leaf a => cases a <;> rfl | _ => simp only [terms, Ops.eval, *]
  have run (l : List (Line S)) : ∀ held : ∀ t, Name → Expr S Cell t, O.run load (fun t v => O.eval load (held t v)) l =
      ((terms S Cell).run (fun _ => .leaf) held l).map fun e => ⟨e.1, e.2.1, O.eval load e.2.2⟩ := by
    induction l with | nil => exact fun _ => rfl | cons s l ih =>
      intro held; cases s with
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
/-! ### What stays apart -/
/-- Two types: `true` has the whole numbers, and `false` the whole numbers modulo 256. A number that `false` does not have is brought
to 1 there, and does not wrap: so it matters where a value is brought to that type. -/
def bytes : Sig := {
  Ty := Bool, Op := Empty, Lit := (fun | true => ℤ | false => ZMod 256),
  ring := (fun | true => inferInstanceAs (CommRing ℤ) | false => inferInstanceAs (CommRing (ZMod 256))), Pick _ := Empty, pick := nofun,
  Place := nofun, takes := nofun, gives := nofun, infinite := nofun, Way := Unit, holds s r := s = true ∨ s = r,
  float _ := False, same := nofun, cast _ _ _ := none, value := nofun }
def leaf (t : bytes.Ty) (n : ℕ) : Expr bytes ℕ t := .leaf n
def into {s : bytes.Ty} (t : bytes.Ty) (x : Expr bytes ℕ s) : Expr bytes ℕ t := .conv (S := bytes) () t x
def whole : Numbers bytes bytes.Lit ℤ where
  number {t} := match t with | true => fun v : ℤ => v | false => fun v : ZMod 256 => (v.val : ℤ)
  into _ t n := match t with | true => n | false => if 0 ≤ n ∧ n < 256 then (n : ZMod 256) else (1 : ZMod 256)
  stays _ t v := match t with
    | true => rfl
    | false => (ite_eq_left ⟨Int.natCast_nonneg _, Int.ofNat_lt.2 (ZMod.val_lt (n := 256) v)⟩).trans <|
      (Int.cast_natCast (R := ZMod 256) _).trans (ZMod.natCast_zmod_val (n := 256) v)
  holds := by rintro _ r (rfl | rfl) v <;> exact ⟨_, rfl⟩
def run : Ops bytes bytes.Lit := ⟨id, (· + ·), (· * ·), nofun, nofun, fun c _ t v => whole.into c t (whole.number v)⟩
def loads : ∀ t, ℕ → bytes.Lit t | true, _ => (300 : ℤ) | false, n => (200 + n * n : ZMod 256)

/-- What a wide value is in this run. -/
def number (x : Expr bytes ℕ true) : ℤ := run.eval loads x
theorem run_has : run.Has loads (Base ⊔ Facts) := by
  rintro t x y (h | h)
  · cases h <;> first | (simp only [Ops.eval, run, id]; ring) | rfl | contradiction
  · exact facts whole loads (fun _ _ _ _ => rfl) nofun nofun nofun nofun _ _ _ h

/-- **Kept apart,** with every law and every fact: a value made narrower and wide again and the value, and one sum at two types. -/
theorem kept_apart : ¬ Same (Base ⊔ Facts) _ (into true (into false (leaf true 0))) (leaf true 0) ∧
    ¬ Same (Base ⊔ Facts) _ (into true (.add (leaf false 0) (leaf false 1))) (.add (into true (leaf false 0)) (into true (leaf false 1))) := by
  have no : (1 : ℤ) ≠ 300 ∧ (145 : ℤ) ≠ 401 := by decide
  exact ⟨no.1 ∘ one_hash run_has, no.2 ∘ one_hash run_has⟩

/-- **A product or a sum of three at a type, and the wide one that is made narrow at the end,** are kept apart. So are two groupings
of a product that is computed wide, with each step made narrow, and `x` added at the end: under every order `g` of the three names. Without
that `x` the second is the first with `x` and `z` changed over. -/
theorem narrow_apart : let (x, y, z) := (leaf false 0, leaf false 1, leaf false 2)
    let wide (x : Expr bytes ℕ false) := into true x; let narrow (x : Expr bytes ℕ true) := into false x
    ¬ Same (Base ⊔ Facts) _ (.mul (.mul x y) z) (narrow (.mul (.mul (wide x) (wide y)) (wide z))) ∧
    ¬ Same (Base ⊔ Facts) _ (.add (.add x y) z) (narrow (.add (.add (wide x) (wide y)) (wide z))) ∧
    ∀ g : Equiv.Perm (Fin 3), let n (i : Fin 3) := leaf false (g i)
      ¬ Same (Base ⊔ Facts) _ (.add (wide (narrow (.mul (wide (narrow (.mul (wide x) (wide y)))) (wide z)))) (wide x))
        (.add (wide (narrow (.mul (wide (n 0)) (wide (narrow (.mul (wide (n 1)) (wide (n 2)))))))) (wide (n 0))) := by
  have no : (200 * 201 * 204 : ZMod 256) ≠ 1 ∧ (200 + 201 + 204 : ZMod 256) ≠ 1 := by decide +kernel
  refine ⟨no.1 ∘ one_hash run_has, no.2 ∘ one_hash run_has, fun g => ?_⟩
  refine mt (one_hash run_has) ?_
  revert g; change ∀ g : Equiv.Perm (Fin 3), number _ ≠ number _; decide +kernel

/-- **No sum of literals may be rounded.** Let the literals of a type be added and multiplied with a rounding `r`, and let a sum
have no order. Where `r` loses an `e` beside 1 and keeps `e + e`, as `2 ^ -24` at `f32`, all values are one. -/
theorem rounded_sums {V : Type} {add mul : V → V → V} {lit : ℚ → V} {r : ℚ → ℚ}
    (assoc : ∀ x y z, add (add x y) z = add x (add y z)) (one : ∀ x, mul (lit 1) x = x) (zero : ∀ x, mul (lit 0) x = lit 0)
    (sum : ∀ p q, add (lit p) (lit q) = lit (r (p + q))) (product : ∀ p q, mul (lit p) (lit q) = lit (r (p * q)))
    {e : ℚ} (some : e ≠ 0) (lost : r (1 + e) = 1) (kept : r (1 + (e + e)) = 1 + (e + e) ∧ r (e + e) = e + e ∧ r 0 = 0 ∧ r 1 = 1)
    (x y : V) : x = y := by
  obtain ⟨k, l, m, n⟩ := kept; have h : lit 1 = lit (1 + (e + e)) := by simpa [sum, lost, k, l] using assoc (lit 1) (lit e) (lit e)
  have h := congrArg (add (lit (-1))) h; rw [sum, sum, neg_add_cancel, neg_add_cancel_left, m, l] at h
  have h := congrArg (mul (lit (e + e)⁻¹)) h; rw [product, product, mul_zero, inv_mul_cancel₀ (by simpa using some), m, n] at h
  rw [← one x, ← one y, ← h, zero, zero]

end NormalForm.Core.Typed
