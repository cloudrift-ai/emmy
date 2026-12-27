import NormalForm.Core.NestedExamples
import NormalForm.Core.NestedNames

/-!
# Kernels with names

The names are the buffers after `O`, the shortest terms last. As text they are `N3`, `N4` and so on.
-/

namespace NormalForm.Core.Examples

open NormalForm.Examples Stmt

def names (F : Form) : List String := (F.names ++ F.cells).map (textStored ["A", "B", "O", "N3", "N4", "N5"])
def named (K : Kernel) : Option (List String) := ((withNames [plain, boxed]).read (NormalForm.table K)).map names

/-- `O[i, j] = (A[i] + B[i]) * A[j]`: the sum is computed in both loops, or ahead of the inner one. -/
def inBoth := kernel [3] [3] [3, 3] [.loop 0 3 none [.loop 1 3 none [load 0 0 [a 0], load 1 1 [a 0], load 2 0 [a 1],
  write 2 [a 0, a 1] ((v 0 + v 1) * v 2)]]]
def ahead := kernel [3] [3] [3, 3] [.loop 0 3 none [load 0 0 [a 0], load 1 1 [a 0], assign 3 (v 1 + v 0),
  .loop 1 3 none [load 2 0 [a 1], write 2 [a 0, a 1] (v 2 * v 3)]]]
#guard ∀ K ∈ [inBoth, ahead], K.WellFormed ∧ named K =
  some ["for i in 0..3: N3[i] = A[i] + B[i]", "for i in 0..3: for j in 0..3: O[i, j] = A[j]*N3[i]"]

/-- `O[i, 0] = A[i] * B[i]` and `O[i, 1] = A[i] * B[i] + A[i]`. A cell whose value has a name is a copy of it. -/
def copied := kernel [3] [3] [3, 2] [.loop 0 3 none [load 0 0 [a 0], load 1 1 [a 0], write 2 [a 0, 0] (v 0 * v 1),
  write 2 [a 0, 1] (v 0 * v 1 + v 0)]]
#guard named copied = some ["for i in 0..3: N3[i] = A[i]*B[i]", "for i in 0..3: for j in 0..1: O[i, j] = N3[i]",
  "for i in 0..3: for j in 1..2: O[i, j] = A[i] + N3[i]"]

/-- `O[i] = sum over j <= i of A[j] * B[j]`. The last product is used once. It is named with the others of its kind. -/
def running := kernel [3] [3] [3] [.loop 0 3 none [.loop 1 3 (some (a 0 + 1)) [load 0 0 [a 1], load 1 1 [a 1],
  accum 2 .add (v 0 * v 1) [1]], write 2 [a 0] (v 2)]]
#guard named running = some ["for i in 0..3: N3[i] = A[i]*B[i]", "for i in 0..3: O[i] = sum j in 0..1+i: N3[j]"]

/-- `O[0] = sum over i of exp(R i)` and `O[1] = sum over i of silu(R i)`, where `R i` is the sum over `j <= i` of the products
`A[at j] * B[at j]`. The text leaves out `exp` and `silu`. -/
def inCalls (at_ : Index → Index) := kernel [3] [3] [2] [.loop 0 3 none [.loop 1 3 (some (a 0 + 1)) [load 0 0 [at_ (a 1)],
  load 1 1 [at_ (a 1)], accum 2 .add (v 0 * v 1) [1]], assign 3 (.call .exp (v 2)), assign 4 (.call .silu (v 2)),
  accum 5 .add (v 3) [0], accum 6 .add (v 4) [0]], write 2 [0] (v 5), write 2 [1] (v 6)]

-- **Refused:** the sums. They all start with one product, so the cells of the first operands do not tell them apart.
#guard named (inCalls id) = some ["for i in 0..3: N3[i] = A[i]*B[i]",
  "for i in 0..1: O[i] = sum j in 0..3: sum k in 0..1+j: N3[k]", "for i in 1..2: O[i] = sum j in 0..3: sum k in 0..1+j: N3[k]"]
-- **Refused:** the sums. The one of a single product is that product, and so it is no sum to name beside the others.
#guard named (inCalls (2 - ·)) = some ["for i in 0..3: N3[i] = A[i]*B[i]",
  "for i in 0..1: O[i] = sum j in 0..3: sum k in 0..3+-1j: N3[j+k]",
  "for i in 1..2: O[i] = sum j in 0..3: sum k in 0..3+-1j: N3[j+k]"]

/-- `O[i, j] = (sum over k of A[k, i]) + B[j]`. **Refused:** the sum over `k` is a part of a sum, and no term. -/
def partOf := kernel [2, 3] [3] [3, 3] [.loop 0 3 none [.loop 1 3 none [.loop 2 2 none [load 0 0 [a 2, a 0],
  accum 1 .add (v 0) [2]], load 2 1 [a 1], write 2 [a 0, a 1] (v 1 + v 2)]]]
#guard named partOf = some ["for i in 0..3: for j in 0..3: O[i, j] = sum k in 0..2: A[k, i] + B[j]"]

end NormalForm.Core.Examples
