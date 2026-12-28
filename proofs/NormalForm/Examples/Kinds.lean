import NormalForm.Core.ClampExamples
import NormalForm.Core.ShareExamples
import NormalForm.Kinds

/-!
# Which cells one description takes

First the rule on the relation alone, with cells and descriptions as numbers. Then kernels: the cells are those of the table, and
a description is right at a cell where it says the term of the cell. There all tests on coordinates are done, so "equal only where
`row == r`" is equality of terms.
-/

namespace NormalForm.Examples.Kinds

open Stmt Core Core.Examples NormalForm.Kinds

/-- The groups, each after the cells of its kind. `rows` has the cells where each description is right, and `own` the description
of each cell. A cell where its own is not right has no answer. -/
def grouped (rows : List (List ℕ)) (own : List ℕ) : Option (List (List ℕ × List ℕ)) :=
  let right (d : Fin (rows.length + 1)) (c : Fin own.length) : Bool := c.val ∈ rows.getD d []
  let ends := (List.finRange own.length).map fun c =>
    let k := goes right (fun c => Fin.ofNat _ own[c]) c
    ((List.finRange own.length).filter (· ∈ k)).map Fin.val
  if own.zipIdx.all fun (d, c) => c ∈ rows.getD d [] then
    some (ends.eraseDups.map fun k => (k, (List.range own.length).filter fun c => ends[c]? = some k)) else none

/-! ### The relation alone -/

/-- `f` is right at 0 and 1, `g` at 1 and 2, `h` at 2. So 0 and 1 are of one kind, and 1 and 2, but no description is right at 0
and 2. The rule: `g` is right wherever `h` is, and `f` and `g` stay. -/
def triple := [[0, 1], [1, 2], [2]]
#guard grouped triple [0, 1, 2] = some [([0, 1], [0]), ([1, 2], [1, 2])]
-- the descriptions in another order, and with one more that is right at less
#guard grouped [[2], [0], [1, 2], [0, 1]] [3, 2, 0] = grouped triple [0, 1, 2]

/-- The step as it is built: the nests take turns, and each goes to the first other one that is right at all its cells. -/
def inTurns (rows : List (List ℕ)) (turns : List ℕ) : List (List ℕ) :=
  (turns.foldl (fun (nests : List (ℕ × List ℕ)) d => ((nests.find? (·.1 = d)).bind fun (_, cells) =>
    (nests.find? fun (e, _) => e ≠ d ∧ cells.all (· ∈ rows.getD e [])).map fun (e, _) =>
      (nests.filter (·.1 ≠ d)).map fun (f, l) => (f, if f = e then l ++ cells else l)).getD nests)
    ((List.range rows.length).map fun d => (d, [d]))).map Prod.snd
-- **What it leaves open:** two orders of the turns, two groupings
#guard inTurns triple [1, 2] = [[0, 1], [2]] ∧ inTurns triple [2, 1] = [[0], [1, 2]]

-- where the kinds are one in the other, the least goes to the last at once
#guard grouped [[0], [0, 1], [0, 1, 2]] [0, 1, 2] = some [([0, 1, 2], [0, 1, 2])]
-- each is right at the own cell of the next, in a circle: none is right wherever another is, and all stay
#guard grouped [[0, 1], [1, 2], [2, 0]] [0, 1, 2] = some [([0, 1], [0]), ([1, 2], [1]), ([0, 2], [2])]
-- two could take in the cell 2. The one that starts first does, though the other is right at more cells
#guard grouped [[0, 2], [1, 2, 3, 4], [2]] [0, 1, 2, 1, 1] = some [([0, 2], [0, 2]), ([1, 2, 3, 4], [1, 3, 4])]
-- a padded read: each of three parts is right at some cells, and the clamp at all. No cell has the clamp as its own
#guard grouped [[0, 1], [1, 2, 3, 4], [4, 5], [0, 1, 2, 3, 4, 5]] [0, 1, 1, 1, 1, 2] = some [([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5])]

/-! ### Kernels, with the descriptions that the readers give -/

/-- The places of each group, after what is stored there. A cell alone is read by its own nest. -/
def taken (K : Kernel) (ways : List Way := [plain, boxed]) : Option (List (String × List (List ℤ))) :=
  let T := NormalForm.table K
  let nests := (parts T).map (readStored ways)
  let has (N : Stored) (c : Cell) : Bool := c.buffer = N.buffer ∧ c.place ∈ N.places
  let rows := nests.map fun N => (T.zipIdx.filter fun ((c, t), _) => has N c ∨ c.buffer = N.buffer ∧ N.extra = 0 ∧
    Core.term (fun _ => none) (N.body.at (Trip.of N.loops c.place)) = t).map Prod.snd
  (grouped rows (T.map fun e => nests.findIdx (has · e.1))).map (·.map fun (k, g) =>
    ((nests[rows.idxOf k]?.map fun N => textBody ["A", "B", "O"] N.body).getD "?", g.filterMap (T[·]?.map (·.1.place))))

/-- `O[i] = A[i] * .. * A[3]` for `i < 2`, and `A[i]` from 2 on. The product is right at 0, 1 and 3, and `A[i]` from 2 on. Neither
is right wherever the other is, so the cell 3 stays, and no nest has a gap. -/
def endsOf (n : ℕ) := kernel [n] [] [n] [load 0 0 [0], load 1 0 [1], load 2 0 [2], load 3 0 [3], write 2 [0] (v 0 * v 1 * v 2 * v 3),
  write 2 [1] (v 1 * v 2 * v 3), .loop 0 (n - 2) none [load 4 0 [a 0 + 2], write 2 [a 0 + 2] (v 4)]]
-- **No count:** the second nest has 2, 3 and 6 cells, and the first has 2
#guard [4, 5, 8].all fun n => taken (endsOf n) =
  some [("product j in 0..4+-1i: A[i+j]", [[0], [1]]), ("A[i]", (List.range' 2 (n - 2)).map fun i : ℕ => [(i : ℤ)])]

/-- The first row of a causal sum is one operand, and no sum. It goes to the rows below it. -/
example := rows
#guard taken rows = some [("sum k in 0..1+i: A[i, k]*B[j]", [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]])]
/-- With `O[0, j] = B[j]` it stays apart. -/
example := otherRow
#guard taken otherRow = some [("B[j]", [[0, 0], [0, 1]]), ("sum k in 0..1+i: A[i, k]*B[j]", [[1, 0], [1, 1], [2, 0], [2, 1]])]

/-- `O[i] = sum over j <= i of exp A[i, j] / (sum over k <= i of exp A[i, k]) * B[j]`, the attention of a decoder layer with its
scores given. The first token has no sum in it, and goes to the others. -/
def tokens := kernel [3, 3] [3] [3] [.loop 0 3 none [.loop 1 3 (some (a 0 + 1)) [load 0 0 [a 0, a 1],
  accum 1 .add (.call .exp (v 0)) [1]], .loop 2 3 (some (a 0 + 1)) [load 2 0 [a 0, a 2], load 3 1 [a 2],
  accum 4 .add (.div (.call .exp (v 2)) (v 1) * v 3) [2]], write 2 [a 0] (v 4)]]
#guard (taken tokens).map (·.map Prod.snd) = some [[[0], [1], [2]]]

/-- `A[i] * .. * A[2]` up to 2, `A[2]` and `A[3]`, and the maximum of `A[3], .., A[i]` from 3 on. **Not the fewest groups:** the
product is right up to 2 and the maximum from 3 on, so two would do. The nest of the cells 2 and 3 does not go to two places. -/
def between := kernel [6] [] [6] [load 0 0 [0], load 1 0 [1], load 2 0 [2], load 3 0 [3], load 4 0 [4], load 5 0 [5],
  write 2 [0] (v 0 * v 1 * v 2), write 2 [1] (v 1 * v 2), write 2 [2] (v 2), write 2 [3] (v 3), write 2 [4] (.max (v 3) (v 4)),
  write 2 [5] (.max (.max (v 3) (v 4)) (v 5))]
#guard (taken between).map (·.map Prod.snd) = some [[[0], [1]], [[2], [3]], [[4], [5]]]

/-- `O[i] = A[0]` for `i < 2`, and `A[i - 2]` from 2 on: the edge of a padded read. -/
def edge := kernel [4] [] [6] [.loop 0 2 none [load 0 0 [0], write 2 [a 0] (v 0)], .loop 1 4 none [load 1 0 [a 1],
  write 2 [a 1 + 2] (v 1)]]
#guard taken edge ((clampWays (NormalForm.table edge)).headD []) =
  some [("A[max(0, -2+i)]", [[0], [1], [2], [3], [4], [5]])]

/-! ### Descriptions by hand -/

/-- The places of each group. A cell has the first description that is right there. -/
def takenBy (K : Kernel) (words : List (List ℤ → Term)) : Option (List (List (List ℤ))) :=
  let T := NormalForm.table K
  let rows := words.map fun f => (T.zipIdx.filter fun ((c, t), _) => spell (f c.place) = t).map Prod.snd
  (grouped rows ((List.range T.length).map fun i => rows.findIdx (i ∈ ·))).map (·.map (·.2.filterMap (T[·]?.map (·.1.place))))

/-- A row scatter: `B[col]` where `row == 1` and `col < 1`, `A[1, col]` where `row == 1`, and `A[row, col]` otherwise. The third is
right wherever the second is. -/
def scatter := kernel [3, 3] [3] [3, 3] [load 0 1 [0], write 2 [1, 0] (v 0), .loop 0 2 none [load 1 0 [1, a 0 + 1],
  write 2 [1, a 0 + 1] (v 1)], .loop 1 2 none [.loop 2 3 none [load 2 0 [(2 : ℤ) * a 1, a 2], write 2 [(2 : ℤ) * a 1, a 2] (v 2)]]]
def branches : List (List ℤ → Term) := [fun p => .leaf ⟨1, [p.getD 1 0]⟩, fun p => .leaf ⟨0, [1, p.getD 1 0]⟩, fun p => .leaf ⟨0, p⟩]
#guard takenBy scatter branches = some [[[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]], [[1, 0]]]
#guard takenBy scatter branches.reverse = takenBy scatter branches
-- **The rule does not ask whether a group is a nest.** These cells have a hole. The reader writes them with coordinates ahead
#guard form scatter [plain] = none ∧ (form scatter).isSome

/-! ### A number is not a kind -/

/-- `O[a, r, _] = exp s, silu s`, where `s` is `sum over k of A[64 * a + r, k]`. The three sums of a row differ in a number inside an
index. That is a cell they load, so they are one name with one coordinate more. -/
def rowSums := kernel [128, 2] [] [2, 3, 2] [.loop 0 2 none [.loop 1 3 none [.loop 2 2 none [load 0 0 [(64 : ℤ) * a 0 + a 1, a 2],
  accum 1 .add (v 0) [2]], write 2 [a 0, a 1, 0] (.call .exp (v 1)), write 2 [a 0, a 1, 1] (.call .silu (v 1))]]]
#guard (named rowSums).map (·.headD "") =
  some "for i in 0..2: for j in 0..3: for k in 64i+j..1+64i+j: N3[k] = sum l in 0..2: A[64i+j, l]"

#guard ∀ K ∈ [endsOf 5, tokens, between, edge, scatter, rowSums], K.WellFormed

end NormalForm.Examples.Kinds
