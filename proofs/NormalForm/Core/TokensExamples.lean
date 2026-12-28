import NormalForm.Core.Tokens

/-!
# Kernels with a choice on a loaded value

Token `n` is written `tn`. A number behind a term counts what it computes, where equal values are computed once.
-/

namespace NormalForm.Core.Tokens

def Term.text : Term → String
  | .plain p => p.text
  | .node k args => k.text (args.map text)
  | .choose c a b => s!"(t{c} ? {text a} : {text b})"
/-- Every operation and every choice in it, as text. -/
def Term.work : Term → List String
  | .plain p => (p.parts.filter (·.args ≠ [])).map (·.text)
  | .node k args => (Term.node k args).text :: args.flatMap work
  | .choose c a b => (Term.choose c a b).text :: (work a ++ work b)

def rows (n : ℕ) : List Row := (List.range n).foldl (fun R _ => R.flatMap fun r => [r ++ [true], r ++ [false]]) [[]]
def written (way : Place) (n : ℕ) (t : Term) : Term := ((form way (List.range n) (rows n)).read (table (rows n) t)).getD t
def text (t : Term) (n := 2) : String := (written .once n t).text
/-- What each writing computes: outward, inward, at the least node, and once. -/
def sizes (n : ℕ) (t : Term) : List ℕ :=
  (outward t.at (List.range n) (rows n) :: [.inward, .least, .once].map (written · n t)).map (·.work.dedup.length)

instance : Coe String Term := ⟨fun s => .plain (.node (.leaf s) [])⟩
def sum (args : List Term) : Term := .node .sum args
def zero : Term := .plain (.node .sum [])
def f (a b : Term) : Term := .node (.op "f") [a, b]
def g (a : Term) : Term := .node (.op "g") [a]
def t0 := Term.choose 0
def t1 := Term.choose 1

/-! ### Where a choice stands -/

#guard [t0 "X[i]" "Y[i]", t0 (sum ["a", "b"]) (sum ["a", "d"])].map text = ["(t0 ? X[i] : Y[i])", "(a + (t0 ? b : d))"]
-- Two writings of one table have one form, also with the tokens in another order.
#guard [t0 (sum ["a", "1"]) (sum ["b", "1"]), sum [t0 "a" "b", "1"]].map text = ["(1 + (t0 ? a : b))", "(1 + (t0 ? a : b))"]
#guard text (t0 (t1 "a" "b") (t1 "d" "e")) = text (t1 (t0 "a" "d") (t0 "b" "e"))
-- With nothing in both rows the choice is around the sums. Inward it pairs unrelated operands.
#guard [.once, .inward].map (fun w => (written w 1 (t0 (sum ["a", "b"]) (sum ["e", "d"]))).text) =
  ["(t0 ? (a + b) : (d + e))", "((t0 ? a : d) + (t0 ? b : e))"]
-- Gated operands of one sum. Outward and inward the size doubles with each more.
def gated (n : ℕ) : Term := sum ((List.range n).map fun i => .choose i s!"x{i}" zero)
#guard text (gated 3) 3 = "((t0 ? x0 : 0) + (t1 ? x1 : 0) + (t2 ? x2 : 0))"
#guard (sizes 3 (gated 3), sizes 4 (gated 4)) = ([11, 12, 4, 4], [26, 26, 5, 5])
-- One token in two arguments. At the least node all of `f` is there twice.
def twice : Term := f (g (t0 "x" "y")) (t0 "u" "v")
#guard (text twice, (written .least 1 twice).text) = ("f(g((t0 ? x : y)), (t0 ? u : v))", "(t0 ? f(g(x), u) : f(g(y), v))")
-- What it does badly: a token beside an operand of a sum and in it. Nothing tells which operands of two rows belong together.
def inside : Term := sum [t0 (g (sum [t0 "a" zero, t1 "b" zero])) zero, t1 (g (sum [t0 "d" zero, t1 "e" zero])) zero]
#guard (inside.work.dedup.length, sizes 2 inside) = (11, [10, 12, 10, 10])

/-! ### A gated step -/

/-- `S[t] = gate t ? f(S[t - 1], x[t]) : S[t - 1]`, where the first `free` steps have no gate. -/
def state (free : ℕ) (t : ℕ) (gate : ℕ → ℕ := id) : Term := match t with
  | 0 => "s"
  | t + 1 => let s := f (state free t gate) s!"x{t}"; if t < free then s else .choose (gate t) s (state free t gate)
/-- The term with a load of `S` wherever `v` stands. -/
def Plain.put (v : Plain) : Plain → Plain
  | .node k args => if .node k args = v then .node (.leaf "S") [] else .make k (args.map (put v))
/-- The state after 2 or 3 steps, where in each row the value that the earlier state has there is loaded first. -/
def step (free t : ℕ) (gate : ℕ → ℕ := id) : Option String := ((form .once [0, 1, 2] (rows 3)).read
  ((rows 3).map fun r => ((state free (t - 1) gate).at r).put ((state free t gate).at r))).map Term.text
#guard [step 0 2, step 0 3, step 1 2, step 1 3] = ["(t1 ? f(S, x1) : S)", "(t2 ? f(S, x2) : S)", "(t1 ? f(S, x1) : S)", "(t2 ? f(S, x2) : S)"]
-- Also where the trips run down, so that the last gate is the first token.
#guard step 0 3 (2 - ·) = "(t0 ? f(S, x2) : S)"
#guard (sizes 3 (state 0 3), sizes 4 (state 0 4), sizes 1 twice) = ([14, 6, 6, 6], [30, 8, 8, 8], [5, 4, 5, 4])
-- Without the load, where every row is an `f`, the form is right and the step is gone.
-- An exception for a skipped step would write `t1 ? f(f(s, x0), x1) : f(s, x0)` here.
#guard text (state 1 2) = "f((t1 ? f(s, x0) : s), (t1 ? x1 : x0))"
/-- Nested choices as one list of branches. -/
def Term.branches : Term → List String
  | .choose c a b => s!"t{c}: {a.text}" :: b.branches
  | t => [t.text]
-- In such a list the earlier state is no node. It is the tail.
#guard (written .once 3 (state 0 3)).branches.tail = (written .once 3 (state 0 2)).branches
-- A sum with a gate is a sum of gated operands.
#guard text (t0 (sum ["S", "x"]) "S") = "(S + (t0 ? x : 0))"

/-! ### Rows that cannot happen -/

-- `t0` is `I[i] < n` and `t1` is `I[i] < n + 1`, so `t0` implies `t1`. Then `t1` is the opposite of `t0`.
def implied : List Row := [[true, true], [false, true], [false, false]]
#guard [implied, rows 2].map (fun R => decide (table R (t0 "a" (t1 "b" "e")) = table R (t1 (t0 "a" "b") "e"))) = [true, false]
#guard table [[true, false], [false, true]] (t0 "a" "b") = table [[true, false], [false, true]] (t1 "b" "a")

/-- One cell of a row scatter for each `r`: `t0` is `row == r`, `t1` is `col < r`. An index is read in its row. -/
def scatter (row col : ℕ) : List (Row × Plain) := ((List.range 5).map fun r => ([row == r, decide (col < r)],
  .node (.leaf (if row = r ∧ col < r then "new" else if row = r then s!"S[{r},{col}]" else s!"S[{row},{col}]")) [])).dedup
-- The branches `S[r, col]` and `S[row, col]` are one row, and `col < r` is no test any more.
#guard [scatter 2 1, scatter 1 2].map (fun x => ((form .once [0, 1] (x.map (·.1))).read (x.map (·.2))).map Term.text) =
  [some "(t0 ? new : S[2,1])", some "S[1,2]"]
-- `t3` is loaded once and `ti` at trip `i`: one form at every trip, with the token of the kernel outside.
#guard (List.range 3).map (fun i => text (.choose i (.choose 3 s!"X{i}" s!"Y{i}") s!"Y{i}") 4) =
  (List.range 3).map fun i => s!"(t3 ? (t{i} ? X{i} : Y{i}) : Y{i})"

-- Tests on a named size: `i + 1 <= N` for `i < N`, `N % 4 = 0` and `N > 16`. The first is settled, so there are four rows and not eight.
def tests : List (ℕ → Bool) := [fun N => (List.range N).all (· + 1 ≤ N), (· % 4 = 0), (· > 16)]
def upTo40 : List ℕ := List.range' 1 40
#guard (upTo40.map (sizeRow tests)).dedup.length = 4 ∧ ∀ r ∈ upTo40.map (sizeRow tests), r.on 0
/-- The trips of `0..N` as one loop, and in digits by 4: whole blocks, and with a clamp in the inner range. -/
def one (N : ℕ) : Term := toString (List.range N)
def whole (N : ℕ) : Term := toString ((List.range (N / 4)).flatMap fun q => (List.range 4).map (4 * q + ·))
def clamped (N : ℕ) : Term := toString ((List.range ((N + 3) / 4)).flatMap fun q => (List.range (min 4 (N - 4 * q))).map (4 * q + ·))
-- Whole blocks are wrong in some row. A choice on the token is right in all, and so is the clamp, with no choice.
#guard [one, whole, fun N => t1 (whole N) (one N), clamped].map (fun d => decide (∀ N ∈ upTo40,
  (d N).at (sizeRow tests N) = (one N).at [])) = [true, false, true, true]
-- `X[i % 16]` repeats exactly in the rows of `N > 16`. So a name for `f(X[i % 16])` is needed there and nowhere else.
#guard ∀ N ∈ upTo40, (sizeRow tests N).on 2 = ¬ ((List.range N).map (· % 16)).Nodup

/-! ### Names and tokens -/

-- `t0` is `I[i] < n`. The name `g(X[I[i]])` is loaded where the test fails, and with its token it is not.
def guarded : Term := t0 (f (g "X[I[i]]") (g "X[I[i]]")) zero
#guard ¬ Named.right (rows 1) guarded ⟨g "X[I[i]]", fun v => t0 (f v v) zero⟩ ∧ Named.right (rows 1) guarded ⟨t0 (g "X[I[i]]") zero, fun v => t0 (f v v) zero⟩

-- `a < b`, `b > a`, `a + 16 < b + 16` and `a <= b - 1`. Then `b <= a`, the opposite, and `a + 16 < b + 17`, which is `a <= b`.
#guard [((0, [1, 0]), (0, [0, 1])), ((16, [1, 0]), (16, [0, 1])), ((0, [1, 0]), (-1 + 1, [0, 1]))].map (fun p => token p.1 p.2) =
  List.replicate 3 ((1, [1, -1]), true)
#guard token (0, [0, 1]) (1, [1, 0]) = ((1, [1, -1]), false) ∧ token (16, [1, 0]) (17, [0, 1]) = token (0, [1, 0]) (1, [0, 1])
-- On small values the token, turned or not, holds exactly where the test does.
#guard let small : List ℤ := [-3, -2, -1, 0, 1, 2, 3]; ∀ m ∈ small, ∀ k ∈ small, ∀ c ∈ small, (m, k) = (0, 0) ∨ ∀ x ∈ small, ∀ y ∈ small,
  let t := token (0, [m, 0]) (c, [0, k])
  (m * x < c + k * y ↔ (0 < t.1.1 + (List.zipWith (· * ·) t.1.2 [x, y]).sum) = !t.2)

end NormalForm.Core.Tokens
