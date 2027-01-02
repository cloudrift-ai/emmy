import NormalForm.Core.RoundingExamples

/-!
# Where a typed expression rounds

A statement has one operation, operands of some types, and at times a declared type. It does not compute at the declared type:
`computes` says at which. The operands go to that type, the result is rounded there, and is then converted once to the declared
type. `read` writes this as an expression with roundings, and the rule bounds its error.

This is the rule of the compiler as it is read there: `promote` and `assigned` of the IR crate, and `explicit_conversions`.
-/
namespace NormalForm.Core.Rounding

/-- The types. `whole` is every whole number, a truth value among them: exact here, as long as it does not wrap. -/
inductive Kind
  | whole | f16 | bf16 | f32 | f64
  deriving DecidableEq, Repr

/-- Whether the first type has every number of the second. No float type here has every whole number. -/
def Kind.has : Kind → Kind → Bool
  | .f64, k => k ≠ .whole
  | .f32, k => k = .f16 ∨ k = .bf16 ∨ k = .f32
  | a, b => a = b

inductive Two
  | add | sub | mul | max | div
  deriving DecidableEq, Repr

/-- An expression as the compiler types it. A literal has no type, and is a float one or a whole one. -/
inductive Typed (α : Type)
  | lit (float : Bool) (q : ℚ)
  | leaf (t : Kind) (a : α)
  | convert (t : Kind) (x : Typed α)
  | two (o : Two) (declared : Option Kind) (x y : Typed α)
  deriving DecidableEq, Repr

namespace Typed
variable {α : Type} [DecidableEq α]

/-- What operands of the given types give: whole where all are whole and the operation has a meaning there, `f16` where all are
`f16`, and `f32` for all else. There is no arithmetic at `bf16` or at `f64`. A literal gives no type, but a `float` one makes whole
operands `f32`. A `square` of `f16` values is `f32`. -/
def promoted (o : Two) (types : List Kind) (float square : Bool) : Kind :=
  if types.all (· = .whole) then if o = .div ∨ float then .f32 else .whole
  else if types.all (· = .f16) ∧ ¬ square then .f16 else .f32

def isFloat : Typed α → Bool
  | lit float _ => float
  | _ => false

/-- The type of a value: the declared one, or what the operands give. -/
def type : Typed α → List Kind
  | lit .. => []
  | leaf t _ | convert t _ | two _ (some t) _ _ => [t]
  | two o none x y => [promoted o (x.type ++ y.type) (x.isFloat || y.isFloat) (o = .mul ∧ x = y)]
/-- What the operands of an operation give it. -/
def given (o : Two) (x y : Typed α) : Kind := promoted o (x.type ++ y.type) (x.isFloat || y.isFloat) (o = .mul ∧ x = y)

/-- **The type an operation computes at.** `f16` only where the operands are and the result is: with another declared type the
operation itself is done at `f32`. A wider type over `f32` operands only widens. -/
def computes (o : Two) (declared : Option Kind) (x y : Typed α) : Kind :=
  if given o x y = .f16 ∧ declared.getD .f16 ≠ .f16 then .f32 else given o x y

variable (P : Kind → Precision ℚ)

/-- One rounding, or none where the type has the number already. A literal among whole operands is a whole number. -/
def into (goal : Kind) (held : List Kind) (e : Rounded ℚ α) : Rounded ℚ α :=
  if held.any goal.has ∨ goal = .whole ∧ held = [] then e else .round (P goal) e

def combine : Two → Rounded ℚ α → Rounded ℚ α → Rounded ℚ α
  | .add => .add | .sub => .sub | .mul => .mul | .max => .max | .div => .div

/-- **The reading.** Operands, operation and result, each with its rounding. A maximum gives one of its operands, and never
rounds, and nothing rounds at a whole type. A conversion of a float to a whole number is one more rounding: see `cut`. -/
def read : Typed α → Rounded ℚ α
  | lit _ q => .lit q
  | leaf _ a => .leaf a
  | convert t x => into P t x.type x.read
  | two o declared x y =>
    let at_ := computes o declared x y
    let done := combine o (into P at_ x.type x.read) (into P at_ y.type y.read)
    let kept := if o = .max ∨ at_ = .whole then done else .round (P at_) done
    match declared with | none => kept | some t => into P t [at_] kept

/-- The value with no type in it. -/
def value (v : α → ℚ) : Typed α → ℚ
  | lit _ q => q
  | leaf _ a => v a
  | convert _ x => x.value v
  | two .add _ x y => x.value v + y.value v
  | two .sub _ x y => x.value v - y.value v
  | two .mul _ x y => x.value v * y.value v
  | two .max _ x y => Max.max (x.value v) (y.value v)
  | two .div _ x y => x.value v / y.value v

/-- **A type only adds roundings:** the exact value of the reading is the value with no type. -/
theorem read_exact (F : Function → ℚ → ℚ) (v : α → ℚ) (e : Typed α) : (e.read P).exact F v = e.value v := by
  have skip goal held (e : Rounded ℚ α) : (into P goal held e).exact F v = e.exact F v := by unfold into; split <;> rfl
  induction e with
  | lit => simp [read, value, Rounded.exact]
  | leaf => rfl
  | convert _ _ h => simp only [read, skip, h, value]
  | two o d _ _ h k => cases o <;> cases d <;> simp [read, skip, combine, value, Rounded.exact, h, k, apply_ite (Rounded.exact F v)]

/-- **Two typed expressions with one value** differ, as computed, by at most the bounds of both readings. -/
theorem typed_rewriting (F : Function → ℚ → ℚ) (v : α → ℚ) (s t : Typed α) (same : s.value v = t.value v)
    (hs : (s.read P).Fits F v) (ht : (t.read P).Fits F v) :
    |(s.read P).computed v - (t.read P).computed v| ≤ (s.read P).error F v + (t.read P).error F v :=
  (s.read P).rewriting F v _ hs ht (by rw [read_exact, read_exact, same])

/-! ### Examples, each as the compiler prints it -/

/-- A float cut toward nought. It is off by at most the number itself, so the bound is true and says little. -/
def cut : Precision ℚ where
  apply x := if 0 ≤ x then ⌊x⌋ else ⌈x⌉
  unit := 1
  small := 0
  top := 2 ^ 31 - 1
  unit_nonneg := zero_le_one
  small_nonneg := le_rfl
  near x _ := by
    rw [add_zero, one_mul]; split_ifs with h
    · have := Int.floor_le x; have : (0 : ℚ) ≤ ⌊x⌋ := mod_cast Int.floor_nonneg.2 h
      rw [abs_of_nonneg h, abs_le]; constructor <;> linarith
    · have := Int.le_ceil x; have : (⌈x⌉ : ℚ) ≤ 0 := mod_cast Int.ceil_le.2 (by simpa using (not_le.1 h).le)
      rw [abs_of_neg (not_le.1 h), abs_le]; constructor <;> linarith

/-- The types of a card. -/
def card : Kind → Precision ℚ
  | .whole => cut | .f16 => f16 | .bf16 => bf16 | .f32 => f32 | .f64 => binary 53 (-1022) ((2 - 2 ^ (-52 : ℤ)) * 2 ^ 1023)

abbrev T := Typed (Fin 3)
def half (i : Fin 3) : T := leaf .f16 i
def wide (i : Fin 3) : T := leaf .f64 i

example : computes .add (some .f64) (wide 0) (wide 1) = .f32 := by decide
example : computes .mul (some .f32) (half 0) (half 1) = .f32 ∧ computes .mul none (half 0) (half 1) = .f16 := by decide
example : computes .mul none (half 0) (half 0) = .f32 := by decide
example : computes .add (some .bf16) (leaf .bf16 0 : T) (leaf .bf16 1) = .f32 := by decide
example : computes .add (some .f16) (leaf .whole 0 : T) (half 1) = .f32 := by decide
example : computes .mul none (lit true 2 : T) (half 1) = .f16 := by decide
example : computes .mul none (lit true (1 / 2) : T) (leaf .whole 1) = .f32 := by decide
/-- Not every whole number is an `f32`, and a cut is no conversion back. -/
example : ((convert .f32 (leaf .whole 0 : T)).read card).computed (fun _ => 2 ^ 24 + 1) = 2 ^ 24 + 2 ∧
    ((convert .whole (leaf .f32 0 : T)).read card).computed (fun _ => -27 / 10) = -2 := by decide +kernel

/-- A sum of `f64` values is the `f32` sum of the rounded values, and the last widening rounds nothing. -/
example (v : Fin 3 → ℚ) : ((two .add (some .f64) (wide 0) (wide 1)).read card).computed v =
    f32.apply (f32.apply (v 0) + f32.apply (v 1)) := rfl

/-! A sum at `f32` over products of `f16` values. A matrix product declares its products `f32`, and there the first rounding is one
of `f32`. A product with no declared type rounds at `f16`, and a tensor core that takes the same sum does not. -/

def step (declared : Option Kind) : T := two .add (some .f32) (leaf .f32 2) (two .mul declared (half 0) (half 1))
example : ((step (some .f32)).read card).growth = (1 + 2 ^ (-24 : ℤ)) ^ 2 := by decide +kernel
example : ((step none).read card).growth = (1 + 2 ^ (-11 : ℤ)) * (1 + 2 ^ (-24 : ℤ)) := by decide +kernel
/-- The square of 1025/1024, with nothing before it: the product loses its last digit at `f16`, and none at `f32`. -/
example : ((step none).read card).computed ![1 + 2 ^ (-10 : ℤ), 1 + 2 ^ (-10 : ℤ), 0] = 1 + 2 ^ (-9 : ℤ) ∧
    ((step (some .f32)).read card).computed ![1 + 2 ^ (-10 : ℤ), 1 + 2 ^ (-10 : ℤ), 0] = (1 + 2 ^ (-10 : ℤ)) ^ 2 := by
  decide +kernel

end Typed
end NormalForm.Core.Rounding
