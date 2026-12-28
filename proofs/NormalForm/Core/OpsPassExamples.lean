import NormalForm.Core.OpsPass
import NormalForm.Core.OpsExamples

/-!
# The pass at work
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

end NormalForm.Core.Ops.Examples
