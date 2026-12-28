import NormalForm.Core.OpsPassExamples

/-!
# Same computation, two results

Each pair computes one number whatever it is given, and the laws of the core do not say so. So the pass gives it two results.
A pass that gives such a pair one result knows a law that is not proved here.
-/
namespace NormalForm.Core.Ops.Examples

structure Wall where
  why : String
  /-- What the two need to be one number at a float type too. -/
  needs : String := ""
  left : Extended
  right : Extended

def walls : List Wall := [
  -- A sign is a multiple, and a multiple stays out of a quotient.
  { why := "a minus and a quotient", left := (-a) / b, right := -(a / b) },
  -- A maximum is a set of operands: nothing goes in or out.
  { why := "a multiple and a maximum", left := l 2 * max2 a b, right := max2 (l 2 * a) (l 2 * b) },
  { why := "a term and a maximum", left := max2 a b + c, right := max2 (a + c) (b + c) },
  { why := "a minimum in a maximum", left := max2 a (min2 a b), right := a },
  { why := "a clamp in its two orders", left := min2 (max2 a (l 0)) (l 1), right := max2 (min2 a (l 1)) (l 0) },
  { why := "relu as a difference", left := .one .relu a, right := a - min2 a (l 0) },
  -- No law says that a value is not below zero.
  { why := "a square is not below zero", left := .one .abs (a * a), right := a * a },
  { why := "an absolute value is not below zero", left := .one .abs (.one .abs a), right := .one .abs a },
  { why := "the square of an absolute value", left := .one .square (.one .abs a), right := a * a },
  -- Nor that one is whole.
  { why := "a floor of a whole number", left := f "floor" (f "floor" a), right := f "floor" a },
  { why := "a quotient of a quotient", left := .two .floorDivide (.two .floorDivide a (l 2)) (l 2), right := .two .floorDivide a (l 4) },
  { why := "a whole number through a floor", needs := "a is a whole number", left := f "floor" (a + l 1), right := f "floor" a + l 1 },
  -- An opaque function has no law.
  { why := "an odd function", left := e .sin (-a), right := -(e .sin a) },
  { why := "a comparison of a difference", needs := "a tiny difference is not rounded to zero",
    left := bin "less" a b, right := bin "less" (a - b) (l 0) },
  { why := "nested bits", left := com "bitwise_xor" (com "bitwise_xor" a b) c, right := com "bitwise_xor" a (com "bitwise_xor" b c) },
  { why := "not of an and", left := l 1 - .two .logicalAnd (bin "less" a b) (bin "less" b c),
    right := .two .logicalOr (l 1 - bin "less" a b) (l 1 - bin "less" b c) }]

-- Where one of these fails, the core has a new law. The pair is then one value, and moves to `together`.
#guard walls.all fun w => ¬ Same w.left w.right

end NormalForm.Core.Ops.Examples
