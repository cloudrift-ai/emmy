import NormalForm.Core.OpsLaws

/-!
# The compact opset

A loop kernel of the compiler has to hold only a few of the operations of the table. Every other one is written as a text
over these, or belongs to the code of a card. `place` says which, and the theorem is that nothing is lost: an expression is
equal by the table to its compact form, and the compact form has only operations that stay.
-/
namespace NormalForm.Core.Ops
open Statement

/-- Where an operation lives. -/
inductive Place
  /-- A loop kernel holds it. -/
  | itself
  /-- A loop kernel holds a text for it. -/
  | text
  /-- It is a conversion to or from an 8-bit float: `copy` at a stated type. The core has no types, so it stands for itself. -/
  | conversion
  /-- It is picked when a loop kernel is compiled for a card. -/
  | below
  /-- The compiler has no code for it on a card. -/
  | nowhere
  deriving DecidableEq, Repr

/-- The place of a function that nothing is known of, by its name. The marks of a place are in no kernel. -/
def placeOf (name : String) : Place :=
  if name ∈ ["exp_fast", "log_fast", "sin_fast", "cos_fast", "tanh_fast", "sqrt_fast", "reciprocal_fast", "divide_fast",
    "pow_fast", "fma"] then .below
  else if name ∈ ["tan", "sinh", "cosh", "arctan", "arcsin", "arccos", "exp2", "expm1", "log2", "log10", "log1p", "sign",
    "first", "second", "third"] then .nowhere
  else if name ∈ ["from_f8e4m3", "from_f8e5m2", "to_f8e4m3", "to_f8e5m2"] then .conversion
  else .itself

/-- **The compact opset.** Five have a text and stay. At a whole type the text of a minimum wraps, and those of `//`, `%` and the
quotient rounded to zero go through a fraction. A card has one instruction for `abs`, and its text reads the operand twice. -/
def Op.place : Op → Place
  | .call (.other k) | .ordered k | .unordered k | .three k => placeOf (names.getD k "first")
  | .add | .mul | .max | .div | .call _ | .same | .min | .abs | .floorDivide | .truncDivide | .remainder => .itself
  | .sigmoidFast => .below
  | _ => .text

/-- What a loop kernel holds for an operation of the operands `x` and `y`, where it does not hold the operation. -/
def Op.write (o : Op) (x y : Extended) : Extended :=
  let less (name : String) := Extended.two (.ordered (number name))
  let minus := Extended.two .mul (.lit (-1))
  match o with
  | .greater => less "less" y x
  | .greaterEqual => less "less_equal" y x
  | .notEqual => .two .add (.lit 1) (minus (.two (.unordered (number "equal")) x y))
  | .logicalAnd => .two .min x y
  | .fmod => .two .add x (minus (.two .mul y (.two .truncDivide x y)))
  | .shiftRight k => .two .floorDivide x (.lit (2 ^ k))
  | .lowBits k => .two .remainder x (.lit (2 ^ k))
  | o => Ops.write (operands x y (.lit 0) (.lit o.held)) o.read

/-- An expression as a loop kernel holds it. -/
def compact : Extended → Extended
  | .lit q => .lit q
  | .cell c => .cell c
  | .one o x => if o.place = .text then o.write (compact x) (.lit 0) else .one o (compact x)
  | .two o x y => if o.place = .text then o.write (compact x) (compact y) else .two o (compact x) (compact y)
  | .three o x y z => if o.place = .text then o.write (compact x) (compact y) else .three o (compact x) (compact y) (compact z)

/-- Every operation of an expression has the property. -/
def Extended.Each (P : Op → Prop) : Extended → Prop
  | .lit _ | .cell _ => True
  | .one o x => P o ∧ x.Each P
  | .two o x y => P o ∧ x.Each P ∧ y.Each P
  | .three o x y z => P o ∧ x.Each P ∧ y.Each P ∧ z.Each P

theorem placeOf_text (name : String) : placeOf name ≠ .text := by unfold placeOf; split_ifs <;> simp

/-- A loop kernel can hold the operation. -/
def Op.Stays (o : Op) : Prop := o.place = .itself ∨ o.place = .conversion

theorem stays_write {o : Op} (h : o.place = .text) {x y : Extended} (hx : x.Each Op.Stays) (hy : y.Each Op.Stays) :
    (o.write x y).Each Op.Stays := by
  have held {o : Op} (h : o.place = .itself) : o.Stays := .inl h
  cases o <;> first
    | exact absurd h (placeOf_text _)
    | (cases h; done)
    | (rename_i f; cases f <;> first | exact absurd h (placeOf_text _) | (cases h; done))
    | simp only [Op.write, Ops.write, Op.read, operands, Extended.Each, Ops.minus, least, named, hx, hy, and_true, true_and]
      repeat' apply And.intro
      all_goals exact held (by decide)

/-- **Every expression is equal by the table to its compact form.** -/
theorem same_compact (t : Extended) : Same t (compact t) := by
  induction t with
  | lit | cell => exact .refl _
  | one o x h =>
    rw [compact]; split
    · exact .trans (.one o h) (by cases o <;> first | exact .reads_one .. | exact (same_equal _ _).2 (.refl _))
    · exact .one o h
  | two o x y h k =>
    rw [compact]; split
    · exact .trans (.two o h k) (by cases o <;> first | exact .reads_two .. | exact (same_equal _ _).2 (.refl _))
    · exact .two o h k
  | three o x y z h k l =>
    rw [compact]; split
    · rename_i text
      refine .trans (.three o h k l) ((same_equal _ _).2 ?_)
      cases o <;> first | exact absurd text (placeOf_text _) | (cases text; done) | exact .refl _
    · exact .three o h k l

/-- **The compact form has only operations that a loop kernel can hold,** where the expression has none that is picked for a
card or has no code. -/
theorem compact_stays {t : Extended} (h : t.Each fun o => o.place ≠ .below ∧ o.place ≠ .nowhere) : (compact t).Each Op.Stays := by
  have stays {o : Op} (h : o.place ≠ .below ∧ o.place ≠ .nowhere) (k : o.place ≠ .text) : o.Stays := by
    unfold Op.Stays; cases e : o.place <;> simp_all
  induction t with
  | lit | cell => trivial
  | one o x ih => rw [compact]; split
                  · exact stays_write ‹_› (ih h.2) trivial
                  · exact ⟨stays h.1 ‹_›, ih h.2⟩
  | two o x y ih jh => rw [compact]; split
                       · exact stays_write ‹_› (ih h.2.1) (jh h.2.2)
                       · exact ⟨stays h.1 ‹_›, ih h.2.1, jh h.2.2⟩
  | three o x y z ih jh kh => rw [compact]; split
                              · exact stays_write ‹_› (ih h.2.1) (jh h.2.2.1)
                              · exact ⟨stays h.1 ‹_›, ih h.2.1, jh h.2.2.1, kh h.2.2.2⟩

end NormalForm.Core.Ops
