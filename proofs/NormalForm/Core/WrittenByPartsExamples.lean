import NormalForm.Core.WrittenChoicesExamples
import NormalForm.Core.WrittenByParts

/-!
# Bodies written with no list of rows, how many joins that takes, and bodies that are large
-/

namespace NormalForm.Core.Graph.ByParts
open Choices (less exp cell x y z a b c d t u)

/-! ### A writer with every set in its order -/

/-- A text of a node, one for each node of these examples. -/
def code : Node → List ℚ
  | .cell b _ => [0, b]
  | .many q _ s => 1 :: q :: code s
  | .apply op c l =>
    2 :: (match op with | .sum => 0 | .product => 1 | .maximum => 2 | .choose .. => 3 | _ => 4) :: c :: l.length :: (l.map code).flatten
def same (s t : Node) : Bool := code s = code t
def sort (l : List Node) : List Node := l.mergeSort fun s t => decide (code s ≤ code t)
def scaled : Node → ℚ × Node | .many q .here s => (q, s) | s => (1, s)
def scale (q : ℚ) (s : Node) : Node := if q = 1 then s else .many q .here s
/-- The laws of a sum: a sum in it is opened, equal operands add up, what is zero goes, and one operand is that operand. -/
def total (c : ℚ) (l : List Node) : Node :=
  let parts := l.map fun s => match scaled s with
    | (q, .apply .sum c l) => (q * c, l.map fun s => (q * (scaled s).1, (scaled s).2))
    | s => (0, [s])
  let c := c + (parts.map (·.1)).sum
  let add (l : List (ℚ × Node)) (s : ℚ × Node) :=
    if l.any (same ·.2 s.2) then l.map fun p => if same p.2 s.2 then (p.1 + s.1, p.2) else p else l ++ [s]
  match ((parts.flatMap (·.2)).foldl add []).filter (·.1 ≠ 0) with
  | [s] => if c = 0 then scale s.1 s.2 else .apply .sum c [scale s.1 s.2]
  | l => .apply .sum c (sort (l.map fun s => scale s.1 s.2))
def laws : Node → Node
  | .cell b p => .cell b p
  | .many q r s => let s := laws s; if r = .here then total 0 [.many q r s] else .many q r s
  | .apply op c l =>
    let l := l.map laws
    match op with
    | .sum => total c l
    | .product =>
      let q := ((l.map (scaled ·)).map (·.1)).prod
      let l := (l.map (scaled ·)).flatMap fun s => match s.2 with | .apply .product _ l => l | s => [s]
      match l.filter (!same · 1) with
      | [s] => total 0 [.many q .here s]
      | l => if l.any (same · 0) then 0 else scale q (.apply .product 0 (sort l))
    | op => .apply op c l

/-! ### What the method asks, answered from the value alone, with no row -/

def finds (t : Ask) : Node → Bool
  | .cell .. => false
  | .many _ r s => r = .here && finds t s
  | .apply (.choose w is) _ [x, y, a, b] =>
    (w = t.whole && is = t.is && same x t.left && same y t.right) || finds t x || finds t y || finds t a || finds t b
  | .apply _ _ l => l.any (finds t)
/-- What a value can be once its outer tests are settled. -/
def ends : Node → List Node | .apply (.choose ..) _ [_, _, a, b] => ends a ++ ends b | s => [s]
/-- The laws do nothing to this operand in any row, but drop it where it is nothing. Two operands meet if they are one operation. -/
def fixed (ts : List Ask) : Node → Bool
  | .cell .. => true
  | .many _ r s => r ≠ .here || (fixed ts s && (ends s).all fun | .cell .. | .apply (.call _) .. => true | _ => false)
  | .apply (.choose ..) _ l | .apply (.call _) _ l => l.all (fixed ts)
  | s => !ts.any (finds · s)
def meet (s t : Node) : Bool := match (scaled s).2, (scaled t).2 with
  | .cell b _, .cell c _ => b = c
  | .cell .., .apply .. | .apply .., .cell .. => false
  | s, t => !same s 0 && !same t 0
def apart (ts : List Ask) (op : Op) (_ : ℚ) (l : List Node) : Bool :=
  let zero (s : Node) := same s 0
  match op with
  | .call _ => l.all (·.single)
  | .sum => l.all (fun s => fixed ts s && s.single &&
        (ends s).all fun e => zero e || match (scaled e).2 with | .apply .sum .. => false | _ => true) &&
      2 ≤ (l.filter fun s => !(ends s).any zero).length && ts.all (fun t => (l.filter (finds t)).length ≤ 1) &&
      (List.range l.length).all fun i => (List.range i).all fun j =>
        !(ends (l.getD i 0)).any fun e => (ends (l.getD j 0)).any (ByParts.meet e)
  | _ => false
def passes (_ : List Ask) (_ : ℚ) (s : Node) : Bool := (ends s).all fun | .cell .. | .apply (.call _) .. => true | _ => false
def rows (ts : List Ask) (s : Node) : Node := written same sort laws 20 ts (laws s)
def fast (ts : List Ask) (s : Node) : Node := quick same sort laws finds passes apart 20 ts (laws s)
/-- How many joins the method does. All rows of `k` tests take `2 ^ k - 1`. -/
def joins : ℕ → List Ask → Node → ℕ
  | _, [], _ => 0
  | n, t :: ts, s =>
    let two := fun _ : Unit => 1 + joins n ts (laws (t.set same true s)) + joins n ts (laws (t.set same false s))
    match n with
    | n + 1 => if !finds t s then joins (n + 1) ts s else match s with
      | .apply op c l => if apart (t :: ts) op c l then (l.map fun s => joins n (t :: ts) s).sum else two ()
      | .many q .here a => if passes (t :: ts) q a then joins n (t :: ts) a else two ()
      | _ => two ()
    | 0 => two ()
  termination_by n ts => (n, ts.length)

/-! ### One test at a time, on the joined value: two bodies for one computation -/

def settle (t : Ask) (s : Node) : Node := join same sort t 20 (laws (t.set same true s)) (laws (t.set same false s))
def oneAtATime (ts : List Ask) (s : Node) : Node := ts.foldr settle (laws s)
def spelled : Node := u.choose (t.choose (a + b) (a * b)) (a + c)
def byRows : Node := t.choose (a + u.choose b c) (u.choose (a * b) (a + c))
-- All rows: one body. One test at a time, in either order: each spelling stays as it is.
#guard same (rows [t, u] spelled) (laws byRows) && same (rows [t, u] byRows) (laws byRows)
#guard same (oneAtATime [t, u] spelled) (laws spelled) && same (oneAtATime [u, t] spelled) (laws spelled)
#guard same (oneAtATime [t, u] byRows) (laws byRows) && !same (laws spelled) (laws byRows)
-- The method of this file gives the body of all rows.
#guard same (fast [t, u] spelled) (laws byRows) && same (fast [t, u] byRows) (laws byRows)
-- "Only the smallest part that holds the test" misses what the laws do between the parts, with one test.
#guard same (rows [t] (x + t.choose x y)) (t.choose (.many 2 .here x) (x + y)) && same (settle t (t.choose x y)) (t.choose x y)
#guard same (fast [t] (x + t.choose x y)) (rows [t] (x + t.choose x y))

/-! ### How many joins -/

def V (b : Nat) : Node := .cell b .here
def T (b : Nat) : Ask := ⟨false, .less, V (100 + b), 1⟩
def tests (k : Nat) : List Ask := (List.range k).map T
/-- `k` choices in one sum, each on its own test, between two cells of its own; or between a cell of its own and one that all read. -/
def picks (k : Nat) : Node := .apply .sum 0 ((List.range k).map fun i => (T i).choose (V (200 + i)) (V (300 + i)))
def shared (k : Nat) : Node := .apply .sum 0 ((List.range k).map fun i => (T i).choose x (V (300 + i)))
-- Ten and forty tests: one join each. The body is what was written.
#guard joins 20 (tests 10) (laws (picks 10)) = 10 && joins 20 (tests 40) (laws (picks 40)) = 40
#guard same (fast (tests 40) (picks 40)) (laws (picks 40)) && same (fast (tests 6) (picks 6)) (rows (tests 6) (picks 6))
-- Where the arms of two operands can meet, the sum is not split: all rows are listed.
#guard (List.range 7).all fun k => joins 20 (tests k) (laws (shared k)) = 2 ^ k - 1

/-! ### How large the body is -/

partial def nodes (s : Node) (seen : List (List ℚ)) : List (List ℚ) :=
  if seen.contains (code s) then seen else match s with
    | .cell .. => seen | .many _ _ s => nodes s seen | .apply _ _ l => l.foldl (fun seen s => nodes s seen) (code s :: seen)
/-- The operations of a value, each once. -/
def size (s : Node) : Nat := (nodes s []).length
def T' (b : Nat) : Ask := ⟨false, .less, V (150 + b), 1⟩
/-- The first pair of tests that both hold. A join that merged two choices on two tests wrote 35 operations for `k = 4`. -/
def firstPair (i k : Nat) : Node := match k with
  | 0 => b | k + 1 => (T i).choose ((T' i).choose a (firstPair (i + 1) k)) (firstPair (i + 1) k)
#guard (List.range 6).all fun k => size (rows (tests k ++ (List.range k).map T') (firstPair 0 k)) ≤ size (firstPair 0 k)
/-- `m` tests say which of `2 ^ m` other tests is read. -/
def picked (m i j : Nat) : Node := match m with
  | 0 => (T' j).choose a b | m + 1 => (T i).choose (picked m (i + 1) (2 * j + 1)) (picked m (i + 1) (2 * j))
def others (m : Nat) : List Ask := (List.range (2 ^ m)).map T'
#guard (List.range 4).map (fun m => size (picked m 0 0)) = [2, 4, 8, 16]
#guard (List.range 4).map (fun m => size (rows (tests m ++ others m) (picked m 0 0))) = [2, 4, 8, 16]
#guard (List.range 4).map (fun m => size (rows (others m ++ tests m) (picked m 0 0))) = [2, 6, 30, 384]

/-! ### A sweep: every value of two levels on two tests and four atoms -/

def level (l m : List Node) : List Node := l.flatMap fun p => m.flatMap fun q =>
  [t.choose p q, u.choose p q, p + q, p * q, .apply .sum 0 [.many 2 .here p, exp q]]
def values : List Node := let atoms := [x, y, 0, 1]; level (level atoms atoms) atoms
#guard values.length = 1600 && values.all fun s => same (fast [t, u] s) (rows [t, u] s)
#guard (values.filter fun s => !same (oneAtATime [t, u] s) (rows [t, u] s)).length = 28

end NormalForm.Core.Graph.ByParts
