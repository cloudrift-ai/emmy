import NormalForm.Core.OpsPass
import NormalForm.Core.OpsExamples

/-!
# The pass at work, and what it does not find
-/
namespace NormalForm.Core.Ops.Examples

def f (name : String) (t : Extended) : Extended := .one (.call (.other (number name))) t
def e (g : Function) (t : Extended) : Extended := .one (.call g) t
def bin (name : String) (s t : Extended) : Extended := .two (.ordered (number name)) s t
def com (name : String) (s t : Extended) : Extended := .two (.unordered (number name)) s t
def max2 := Extended.two .max
def min2 := Extended.two .min

/-- Each line has texts of one value. -/
def together : List (String × List Extended) := [
  ("a sum has no order and no nesting", [(a + b) + c, a + (b + c), c + (b + a)]),
  ("a product has no order and no nesting", [(a * b) * c, a * (b * c), c * (b * a)]),
  ("a maximum has no order and no nesting, and holds an operand once", [max2 (max2 a b) c, max2 a (max2 c b), max2 a (max2 b (max2 c a))]),
  ("a neutral element goes", [a, a + l 0, l 1 * a, -(-a), .one .same a]),
  ("a difference is a sum", [a - b, a + -b, a + l (-1) * b, -(b - a)]),
  ("equal operands of a sum are a multiple", [a + a, l 2 * a, l 3 * a - a, .one (.shiftLeft 1) a]),
  ("a literal goes into a sum", [l 2 * (a + b), l 2 * a + l 2 * b, a + b + (b + a)]),
  ("a literal goes through a product", [(l 2 * a) * b, a * (l 2 * b), l 2 * (a * b)]),
  ("operations on literals", [l (3/4), l (1/2) + l (1/4), l 3 / l 4, min2 (l (3/4)) (l 1)]),
  ("nought", [l 0, a - a, l 0 * a, l 0 / a]),
  ("a square", [a * a, .one .square a, .one .secondPower a]),
  ("a square under a sign", [.one .square (-a), (-a) * (-a), a * a]),
  ("a third power", [a * a * a, .one .square a * a]),
  ("a square root as a power", [f "sqrt" a, .one .halfPower a]),
  ("a reciprocal square root as a power", [e .rsqrt a, .one .minusHalfPower a]),
  ("a quotient by a power of two", [a / l 4, l (1/4) * a]),
  ("a reciprocal", [.one .reciprocal a, l 1 / a]),
  ("a minimum", [min2 a b, min2 b a, -(max2 (-a) (-b))]),
  ("a minimum of three", [min2 (min2 a b) c, min2 a (min2 c b)]),
  ("a maximum through a minus", [max2 a b, -(min2 (-a) (-b))]),
  ("an absolute value", [.one .abs a, max2 a (-a), .one .abs (-a)]),
  ("an absolute difference", [.one .abs (a - b), .one .abs (b - a), max2 (a - b) (b - a)]),
  ("relu", [.one .relu a, max2 a (l 0), max2 (l 0) (.one .relu a)]),
  ("sigmoid", [.one .sigmoid a, l 1 / (l 1 + e .exp (-a))]),
  ("silu", [.one .silu a, a / (l 1 + e .exp (-a))]),
  ("softplus", [.one .softplus a, max2 a (l 0) + f "log" (l 1 + e .exp (-(.one .abs a)))]),
  ("gelu", [.one .gelu a, l (1/2) * a * (f "erf" (l (7071067811865475/10000000000000000) * a) + l 1)]),
  ("a comparison turned", [bin "less" a b, .two .greater b a]),
  ("equality has no order", [com "equal" a b, com "equal" b a]),
  ("inequality", [.two .notEqual a b, .two .notEqual b a, l 1 - com "equal" a b]),
  ("a remainder at a float type is written out", [a - b * f "floor" (a / b), -(f "floor" (a / b) * b) + a]),
  ("a quotient rounded up", [-(f "floor" (-a / l 8)), .one .ceil (a / l 8)]),
  ("a shift to the right", [.one (.shiftRight 4) a, .two .floorDivide a (l 16)]),
  ("the low bits", [.one (.lowBits 4) a, .two .remainder a (l 16), a - l 16 * .one (.shiftRight 4) a]),
  ("a remainder", [.two .remainder a b, a - b * .two .floorDivide a b]),
  ("a quotient and its remainder", [a, b * .two .floorDivide a b + .two .remainder a b])]

/-- Each line has two values. A pass that gives them one result writes a wrong kernel. -/
def differ : List (String × Extended × Extended) := [
  ("a quotient is rounded, and then a product", a * .one .sigmoid a, .one .silu a),
  ("a quotient is rounded, and then a product", a * .one .reciprocal b, a / b),
  ("1 / 3 is rounded", l (1/3) * a, a / l 3),
  ("a product of a sum rounds twice", a * (b + c), a * b + a * c),
  ("no law for exp", e .exp a * e .exp b, e .exp (a + b)),
  ("no law for exp", .one .sigmoid (-a), l 1 - .one .sigmoid a),
  ("an instruction of its own", e .rsqrt a, l 1 / f "sqrt" a),
  ("a function of its own", f "expm1" a, e .exp a - l 1),
  ("nan", bin "less_equal" a b, l 1 - bin "less" b a),
  -- A maximum and a minimum give the other operand where one is a nan.
  ("nan in a minimum in a maximum", max2 a (min2 a b), a),
  ("nan in a clamp in its two orders", min2 (max2 a (l 0)) (l 1), max2 (min2 a (l 1)) (l 0)),
  ("nan in relu as a difference", .one .relu a, a - min2 a (l 0)),
  ("a sum is rounded, up to a whole number too", f "floor" (a + l 1), f "floor" a + l 1),
  ("a tiny difference is rounded to zero", bin "less" a b, bin "less" (a - b) (l 0)),
  ("a float is not cut to a whole number first", .two .remainder (l (7/2)) (l 2), l 1),
  ("a float is not cut to a whole number first", .two .floorDivide (l (-1/2)) (l 1), l 0),
  ("the compiler keeps the power function", bin "pow" a (l 3), a * a * a),
  ("the compiler keeps the power function", bin "pow" a (l (-1)), .one .reciprocal a),
  ("a fused multiply-add rounds once", .three (.three (number "fma")) a b c, a * b + c),
  ("the order of the operands", bin "less" a b, bin "less" b a),
  ("the fast form of an op", f "exp_fast" a, e .exp a)]

#guard together.all fun (_, ts) => (ts.map pass).dedup.length = 1
#guard differ.all fun (_, s, t) => pass s ≠ pass t
-- A result is its own result: proved, and seen here.
#guard together.all fun (_, ts) => ts.all fun t => pass (pass t) = pass t

/-! ### What each rule writes -/

/-- An expression in the core's own operations, and what the pass writes. In the order of the rules. -/
def writes : List (Extended × Extended) := [
  (a + l 0, a), (l 1 + a + b, a + b + l 1), (l 1 * a, a), (l (-1) * a, -a), (l (-3) * a, -(l 3 * a)), (a + l (-1) * b, a - b),
  (.one .square a, a * a), (a - l 2 * b, a - l 2 * b), (-(max2 (-a) (-b)), min2 a b), (-(f "floor" (-a)), .one .ceil a),
  (max2 a (-a), .one .abs a), (max2 a (l 0), .one .relu a), (l 1 / (l 1 + e .exp (-a)), .one .sigmoid a),
  (f "reciprocal_fast" (l 1 + f "exp_fast" (-a)), .one .sigmoidFast a), (l 1 / a, .one .reciprocal a),
  (f "floor" (a / b), .two .floorDivide a b), (f "floor" (a / l 16), .two .floorDivide a (l 16)), (f "trunc" (a / b), .two .truncDivide a b),
  (a - b * f "floor" (a / b), .two .remainder a b), (a - b * .two .truncDivide a b, .two .fmod a b),
  (bin "less" a b, bin "less" a b), (com "equal" b a, com "equal" a b), (com "equal" a a, com "equal" a a),
  (.three (.three (number "where")) a b c, .three (.three (number "where")) a b c), (l 1 - com "equal" a b, .two .notEqual a b)]
#guard writes.filter (fun (s, t) => pass s ≠ t) = []
-- No rule is idle: without any one of them, some result is another.
#guard rules.all fun r => writes.any fun (s, t) => passBy ((rules.filter (·.1 ≠ r.1)).map Prod.snd) s ≠ t
-- A rule that is wrong changes no value. This one says that everything is `0`.
#guard writes.all fun (s, t) => passBy ((fun _ => [l 0]) :: rules.map Prod.snd) s = t
-- With no rule at all, equal expressions still have one result.
#guard together.all fun (_, ts) => (ts.map (passBy [])).dedup.length = 1

/-! ### Same computation, two results

Each pair computes one number whatever it is given, and the laws of the core do not say so. So the pass gives it two results.
A pass that gives such a pair one result knows a law that is not proved here. -/

structure Wall where
  why : String
  left : Extended
  right : Extended

def walls : List Wall := [
  -- A sign is a multiple, and a multiple stays out of a quotient.
  { why := "a minus and a quotient", left := (-a) / b, right := -(a / b) },
  -- A maximum is a set of operands: nothing goes in or out.
  { why := "a multiple and a maximum", left := l 2 * max2 a b, right := max2 (l 2 * a) (l 2 * b) },
  { why := "a term and a maximum", left := max2 a b + c, right := max2 (a + c) (b + c) },
  -- No law says that a value is not below zero.
  { why := "a square is not below zero", left := .one .abs (a * a), right := a * a },
  { why := "an absolute value is not below zero", left := .one .abs (.one .abs a), right := .one .abs a },
  { why := "the square of an absolute value", left := .one .square (.one .abs a), right := a * a },
  -- Nor that one is whole.
  { why := "a floor of a whole number", left := f "floor" (f "floor" a), right := f "floor" a },
  { why := "a quotient of a quotient", left := .two .floorDivide (.two .floorDivide a (l 2)) (l 2), right := .two .floorDivide a (l 4) },
  -- An opaque function has no law.
  { why := "an odd function", left := e .sin (-a), right := -(e .sin a) },
  { why := "nested bits", left := com "bitwise_xor" (com "bitwise_xor" a b) c, right := com "bitwise_xor" a (com "bitwise_xor" b c) },
  { why := "not of an and", left := l 1 - .two .logicalAnd (bin "less" a b) (bin "less" b c),
    right := .two .logicalOr (l 1 - bin "less" a b) (l 1 - bin "less" b c) }]

-- Where one of these fails, the core has a new law. The pair is then one value, and moves to `together`.
#guard walls.all fun w => ¬ Same w.left w.right

/-! ### Pairs that the compiler's own tests say are one value

The compiler stores pairs of index expressions that it has to write alike (`tests/compiler/forms/expressions/`). These are the
ones that the laws of the table decide, with `/` of an index written `//`, and each once. The rest need more than the table: what
holds of whole numbers, or the ranges of the coordinates. -/

def quot (a : Extended) (n : ℚ) : Extended := .two .floorDivide a (l n)
def rem (a : Extended) (n : ℚ) : Extended := .two .remainder a (l n)

def stored : List (Extended × Extended) := [
  ((l 3 + l 4) * l 2 - l 1, l 13), (l 1.5 + l 1, l 2.5), (.one .square (l 4095), l 16769025), (max2 (l 16777217) (l 5), l 16777217),
  (max2 (l 1) (l 2) * a, l 2 * a), (a + min2 (l 3) (l 1), a + l 1),
  (a * l 1, a), (a + l 0, a), (a + l 1 + l 2, a + l 3), (a * l 2 * l 3, a * l 6), (a - l 1, a + -(l 1)),
  -- a quotient and its remainder
  (quot a 2 * l 2 + rem a 2, a), (quot a 512 * l 512 + rem a 512, a), (quot a 64 * l 128 + rem a 64 * l 2, l 2 * a),
  (quot a 24 * l 12288 + rem a 24 * l 512, l 512 * a), (quot a 8 * l 64 + rem a 8 * l 8, l 8 * a),
  (a * l 12288 + quot b 512 * l 512 + rem b 512, b + l 12288 * a),
  (a - rem a 8, l 8 * quot a 8), (a + b - rem a 8, l 8 * quot a 8 + b), (-(l 1) * rem a 8 + a, l 8 * quot a 8),
  (l 3 * a - l 3 * rem a 4, l 12 * quot a 4), (bin "less" (a - l 4 * quot a 4) (l 2), bin "less" (rem a 4) (l 2)),
  -- a power of two that a value and its divisor share
  (rem (a * l 8) 64, l 8 * rem a 8), (rem (a * l 2) 4, l 2 * rem a 2), (rem (a * l 4) 16, l 4 * rem a 4),
  (rem (a * l 16) 128, l 16 * rem a 8), (rem (a * l 2) 8, l 2 * rem a 4), (quot (a * l 8) 64, quot a 8)]
#guard stored.all fun (s, t) => pass s = pass t

end NormalForm.Core.Ops.Examples
