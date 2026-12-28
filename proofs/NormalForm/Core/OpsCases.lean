import NormalForm.Core.OpsWalls

/-!
# Pairs that the compiler's own tests say are one value

The compiler stores pairs of index expressions that it has to write alike (`tests/compiler/forms/expressions/`). These are the
ones that the laws of the table decide, with `/` of an index written `//`, and each once. The rest need more than the table: what
holds of whole numbers, or the ranges of the coordinates.
-/
namespace NormalForm.Core.Ops.Examples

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
  (rem (a * l 16) 128, l 16 * rem a 8), (rem (a * l 2) 8, l 2 * rem a 4), (quot (a * l 8) 64, quot a 8), (rem a 8 / l 2, rem (a / l 2) 4)]
#guard stored.all fun (s, t) => pass s = pass t

end NormalForm.Core.Ops.Examples
