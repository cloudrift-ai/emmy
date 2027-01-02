import NormalForm.Core.OpsPassExamples
import NormalForm.Core.TwistMatch

/-!
# The matcher at work

The spellings are from a list of 52 that the compiler was run on.
-/
namespace NormalForm.Core.Twist.MatchExamples
open Ops Ops.Examples

/-- The pivot, the sum of the weights, two values and the parts of a score. -/
def g : Extended := .cell ⟨10, []⟩
def d : Extended := .cell ⟨11, []⟩
def later : List Cell := [⟨10, []⟩, ⟨11, []⟩]
def v : Extended := .cell ⟨12, []⟩
def u : Extended := .cell ⟨13, []⟩
def exp : Extended → Extended := .one (.call .exp)
def w := exp (a - g)
def mean (N : ℚ) := g / l N

/-- A pattern, the score, the last number, a summand and the value that has to be found. -/
def matching : List (Pattern × Extended × Extended × Extended × Extended) := [
  (weights, a, d, w, l 1), (weights, a, d, exp (-(g - a)), l 1), (weights, a, d, exp (-g + a), l 1),
  -- a score that is a sum, a product or a maximum, in another order
  (weights, a + b, d, exp (a + (b - g)), l 1), (weights, l (1/2) * (a + b), d, exp (l (1/2) * a + l (1/2) * b - g), l 1),
  (weights, a * b * c, d, exp (a * (b * c) - g), l 1), (weights, .one .relu a, d, exp (max2 a (l 0) - g), l 1),
  -- a value of several factors, one with a sign, and one that is the score
  (weights, a, d, v * w, v), (weights, a, d, w * v * u, v * u), (weights, a, d, -w * v, -v), (weights, a, d, w * a, a),
  (weights, a, d, w * (v + u), v + u), (weights, a, d, w * exp v, exp v),
  (shares, a, d, w / d * v, v), (shares, a, d, w / d * v * u, v * u), (shares, a, d, l (1/2) * (w / d) * v, l (1/2) * v),
  (squares, a, l 100, (a - mean 100) * (a - mean 100), l 1), (squares, a, l 100, .one .square (a - mean 100), l 1),
  (squares, a, l 100, .one .secondPower (a - mean 100), l 1), (squares, a, l 100, .one .square (mean 100 - a), l 1),
  (squares, a, l 128, .one .square (a - g * l (1/128)), l 1), (squares, a + b, l 100, .one .square (a + (b - mean 100)), l 1)]
#guard matching.all fun (p, s, n, t, v) => ((p.find s g n later t).map pass) = some (pass v)

/-- What must not match. -/
def apart : List (Pattern × Extended × Extended × Extended) := [
  -- the value reads the pivot, or the sum of the weights: one pass has neither yet
  (weights, a, d, w * (a - g)), (weights, a, d, w * (v / d)), (weights, a, d, w * w),
  -- the maximum is of another score, or the function is another
  (weights, a, d, exp (l (1/2) * (a - g))), (weights, a, d, f "exp2" (a - g)),
  -- a law of `exp`, and a product of a sum: the table has neither
  (weights, a, d, exp a / exp g), (weights, a, d, exp (a - g + v)), (weights, a, d, w * v + w * u),
  -- a factor that does not move with the loop has to be taken out ahead of the match
  (shares, a, d, w * v / d), (weights, a, d, w * v / d), (squares, a, l 100, .one .square (a - mean 100) / l 100),
  -- a mean over another number of items, a rounded reciprocal, and other statistics
  (squares, a, l 100, .one .square (a - mean 50)), (squares, a, l 100, .one .square (a - g * l (1/100))),
  (squares, a, l 100, .one .square (a - mean 100) * v), (squares, a, l 100, (a - mean 100) * v),
  (squares, a, l 100, a * a - l 2 * a * mean 100 + mean 100 * mean 100)]
#guard apart.all fun (p, s, n, t) => p.find s g n later t = none
-- With the factor `1 / d` taken out, what is left matches.
#guard (weights.find a g d later (w * v)).map pass = some v

/-- The load `x[row, k]`. The maximum below is that of row `i`. -/
def x (row k : ℤ) : Extended := .cell ⟨0, [row, k]⟩
-- `exp(x[j, k] - g)` for the score `x[i, k]`: another row is another score, and it matches only where the two rows are one. A compiler
-- that compares the two loads and not their rows takes this for a softmax, and its kernel is wrong.
#guard weights.find (x 0 5) g d later (exp (x 1 5 - g)) = none
#guard (weights.find (x 1 5) g d later (exp (x 1 5 - g))).map pass = some (l 1)

end NormalForm.Core.Twist.MatchExamples
