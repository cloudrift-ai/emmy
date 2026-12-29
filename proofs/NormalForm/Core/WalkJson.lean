import NormalForm.Core.ChoicesJson
import NormalForm.Core.OneOrTwo

/-!
# Pairs of kernels for a walk

A program that compares two kernels by a walk is held to `proofs/walk.json`. This file has the pairs, answers them and writes them in the
text of the compiler, and `Core/DataFiles` holds the two together. No answer is taken from the walk of the proofs. Every way to match the
buffers of two kernels is tried, and it is right where the tables of the two are then one.
-/
namespace NormalForm.Core.WalkPairs
open Hash Ops.File Text
open OneOrTwo (ofKernel)

/-- The buffers by their numbers. The last two are only stored, or are stored and loaded. -/
def names : List String := ["A", "B", "C", "D", "E", "F", "O", "P"]
/-- Each buffer of a kernel with the one of the other kernel. -/
abbrev Matching := List (Buffer × Buffer)
/-- A pair in the names of the file. -/
structure Pair where
  why : String
  kernels : List String × List String
  /-- Every matching that makes the first kernel the second. There is none for two kernels. -/
  matchings : List (List (String × String))
  /-- Both kernels are read. -/
  legal : Bool
def named (stored loaded : List String) (m : Matching × Matching) : List (String × String) :=
  let name (l : List String) (m : Matching) : List (String × String) := m.map fun (a, b) => (l.getD a "?", l.getD b "?")
  name stored m.1 ++ name loaded m.2

/-! ### Kernels -/

/-- What the kernel leaves in each cell. Where a cell is stored twice the last store counts, and such a kernel may load no cell that it
stores. -/
def cells (K : Kernel) : Option (List (Cell × Tree)) := do
  let T ← marks K
  let twice := !decide (T.map Prod.fst).Nodup
  if twice ∧ K.outputs.any (fun o => (K.inputs.map Prod.fst).contains o.1) then none else
  let last := T.foldr (fun e (l : Linked) => if (l.map Prod.fst).contains e.1 then l else e :: l) []
  let T := last.map fun e => (e.1, Statement.term (spell e.2))
  if ahead T then return written (endless T) last else none
/-- The buffers that are stored, and those that are loaded and not stored. -/
def used (K : Kernel) : List Buffer × List Buffer :=
  let T := (marks K).getD []
  let stored := (T.map (·.1.buffer)).dedup
  (stored, (T.flatMap fun e => (leaves e.2).map fun c => ((c.buffer : ℕ) / 2 : ℕ)).dedup.filter fun b => !stored.contains b)
/-- All ways to match two lists one for one. -/
def ways (l m : List Buffer) : List Matching := if l.length = m.length then m.permutations.map (l.zip ·) else []
/-- A buffer that is not loaded gets a name of its own. -/
def Matching.apply (m : Matching) (b : Buffer) : Buffer := (m.lookup b).getD (b + 1000 : ℕ)
/-- The matchings of what is stored and of what is only loaded. -/
def matchings (K L : Kernel) : List (Matching × Matching) :=
  let ((s, l), (s', l')) := (used K, used L)
  ((ways s s').flatMap fun m => (ways l l').map (m, ·)).filter fun (m, n) =>
    let T := cells (renameKernel (Matching.apply (m ++ n)) K); T.isSome ∧ T = cells L
def pair (why : String) (K L : Kernel) : Pair :=
  ⟨why, (ofKernel K names, ofKernel L names), (matchings K L).map (named names names), (cells K).isSome ∧ (cells L).isSome⟩

def A : Buffer := 0  def B : Buffer := 1  def C : Buffer := 2  def O : Buffer := 6  def P : Buffer := 7
/-- Buffers of one shape. `both` are stored and loaded. -/
def over (shape : List ℕ) (m : M Unit) (outputs : List Buffer := [O]) (both : List Buffer := []) (stored := shape) : Kernel :=
  kernel ([A, B, C].map (·, shape) ++ both.map (·, stored)) ((outputs ++ both).map (·, stored)) m
/-- `O[i] = f(A[i], B[i], C[i])`, or on other buffers. -/
def each (f : Expr Name → Expr Name → Expr Name → Expr Name) (a := A) (b := B) (c := C) (o := O) : Kernel :=
  over [4] (outputs := [o]) (loop 4 fun i => do
    let x ← load a [i]; let y ← load b [i]; let z ← load c [i]; emit (.write o [i] (f x y z)))
def exp (x : Expr Name) : Expr Name := .call .exp x
/-- `O[i] = the sum of m(i, k)` over the trips `k`. -/
def summed (n : ℕ) (m : Index → Index → M (Expr Name)) (range : Index → Option Index := fun _ => none) (shape := [4, 4]) : Kernel :=
  over shape (stored := [4]) (loop 4 fun i => do emit (.write O [i] (← reduce .add n (m i) (range i))))
/-- Two stores, in one loop or in two. -/
def twoStores (one : Bool) (f g : Index → M Unit) : M Unit :=
  if one then loop 4 fun i => do f i; g i else do loop 4 f; loop 4 g
def copy (a b : Buffer) (i j : Index) : M Unit := do emit (.write b [j] (← load a [i]))
/-- `O[i, j]` from a maximum over `k`, computed ahead of the loop `j` or in it. `at_ i j k` is what it loads. -/
def rows (inner : Bool) (at_ : Index → Index → Index → List Index) (f : Expr Name → Expr Name → Expr Name) : Kernel :=
  over [4, 4] <| loop 4 fun i => do
    let top j := reduce .maximum 4 fun k => load A (at_ i j k)
    if inner then loop 4 fun j => do let s ← top j; emit (.write O [i, j] (f (← load A [i, j]) s))
    else do let s ← top 0; loop 4 fun j => do emit (.write O [i, j] (f (← load A [i, j]) s))

/-- `P[i] = A[i]`, and `O[i] = exp(P[i])` from the stored cell or from its value. -/
def passedOn (value : Bool) : Kernel := over [4] (both := [P]) <|
  twoStores true (fun i => copy A P i i) fun i => do emit (.write O [i] (exp (← load (if value then A else P) [i])))
/-- `P[0]` is updated, and `O[0]` gets the value it had or the one it gets. -/
def updated (again : Bool) : Kernel := over [4] (both := [P]) do
  let x ← load P [0]; emit (.write P [0] (x + (← load A [0]))); emit (.write O [0] (← if again then load P [0] else pure x))
/-- `P[i] = P[i] + 1` and `O[i] = P[i + 1]`. -/
def nextCell (one : Bool) : Kernel := over [4] (stored := [5]) (both := [P]) <|
  twoStores one (fun i => do emit (.write P [i] ((← load P [i]) + 1))) fun i => copy P O (.add i 1) i
/-- `O[i] = A[i]` and `O[i + 1] = B[i]`. -/
def storedTwice (one : Bool) : Kernel := over [4] (stored := [5]) (twoStores one (fun i => copy A O i i) fun i => copy B O i (.add i 1))
/-- `O[i] = A[i] * exp(B[i])`, and `P[i]` is one of the two. -/
def andCopy (b : Buffer) : Kernel := over [4] (outputs := [O, P]) <|
  twoStores true (fun i => do emit (.write O [i] ((← load A [i]) * exp (← load B [i])))) fun i => copy b P i i

/-! ### Folds that are read while they run -/

/-- `O[i] = f(i, the fold of the trips up to i)`, over 4 trips. `ahead` leaves out trip `i` itself: the fold is read ahead of its update.
The model folds again at each trip, since a kernel of the proofs reads a fold behind its loops alone. -/
def running (op : Reduction) (ahead : Bool) (item : Index → M (Expr Name)) (f : Index → Expr Name → M (Expr Name)) : M Unit :=
  let start : Expr Name := match op with | .add => 0 | .maximum => .lit maximumStart
  loop 4 fun i => do
    let s ← reduce op 4 (fun k => do let y ← item k; if ahead then give (.choose · (.add k 1) i y start) else return y) (some (.add i 1))
    emit (.write O [i] (← f i s))
/-- The text of such a kernel: the lines of the trip, with the update behind them or ahead of them. -/
def runningText (update : String) (ahead : Bool) (item lines : List String) : List String :=
  "for i in 0..4:" :: (item ++ if ahead then lines ++ [update] else update :: lines).map ("  " ++ ·)
/-- `O[0] = the fold of B[i, k] over both loops`, behind another update of the same fold: over a loop of its own, or at each trip `i`. The
inner loops hand the fold on, and the text says so. -/
def handedOn (first : List Stmt) : Kernel × List String :=
  let K : Kernel := ⟨[(A, [4, 4]), (B, [4, 4])], [(O, [1])], [.loop 0 4 none (first ++
    [.loop 2 4 none [.load 4 B [.axis 0, .axis 2], .accum 5 .add (.leaf 4) [0, 2]]]), .write O [0] (.leaf 5)]⟩
  (K, (ofKernel K names).map fun l => if l.startsWith "  for" then (l.dropEnd 1).toString ++ " seed=false:" else l)
/-- A pair with the texts given beside the kernels that Lean answers for. -/
def beside (why : String) (K L : Kernel × List String) : Pair := { pair why K.1 L.1 with kernels := (K.2, L.2) }

/-! ### Values with a choice -/

def _root_.NormalForm.Core.Hash.Gated.renamed (g : Buffer → Buffer) : Gated → Gated
  | .plain t => .plain (map (fun c => ⟨g c.buffer, c.place⟩) t)
  | .apply e parts => .apply e fun i => (parts i).renamed g
  | .choose w is x y a b => .choose w is (x.renamed g) (y.renamed g) (a.renamed g) (b.renamed g)
def _root_.NormalForm.Core.Hash.Gated.reads : Gated → List Buffer
  | .plain t => (leaves t).map (·.buffer)
  | .apply _ parts => (List.ofFn fun i => (parts i).reads).flatten
  | .choose _ _ x y a b => x.reads ++ y.reads ++ a.reads ++ b.reads
/-- The buffers that are loaded, as `Core/ChoicesJson` has them, and those that are stored, one for each value. -/
def loaded : List String := (loads.map Prod.fst).map String.capitalize
def outputs : List String := ["O", "P"]
def ofValues (K : List Gated) : List String :=
  let read := ((K.flatMap (·.reads)).dedup.mergeSort (· ≤ ·)).map fun b => (loads.map Prod.fst).getD b "?"
  read.map (fun x => s!"f32 {x} = load {x.capitalize}[0]") ++
    (K.zip outputs).flatMap fun (t, o) => [s!"f32 {o.toLower} = {(saidGated false t).1}", s!"{o}[0] = {o.toLower}"]
/-- One value in every run of `agree`, for each store. The number of a stored buffer is its place in the list. -/
def matchingsOf (K L : List Gated) : List (Matching × Matching) :=
  let read K := (K.flatMap Gated.reads).dedup; let places (K : List Gated) : List Buffer := (List.range K.length).map fun n => (n : ℕ)
  ((ways (places K) (places L)).flatMap fun s => (ways (read K) (read L)).map (s, ·)).filter fun (s, m) =>
    s.all fun (k, l) => agree ((K.getD k 0).renamed m.apply) (L.getD l 0)
/-- The text of a model can be given: a model has every trip written out. -/
def choice (why : String) (K L : List Gated) (text : List String × List String := (ofValues K, ofValues L)) : Pair :=
  ⟨why, text, (matchingsOf K L).map (named outputs loaded), true⟩
def less (x y yes no : Gated) : Gated := .choose false .less x y yes no
def most (x y yes no : Gated) : Gated := .choose false .most x y yes no
def equal (x y yes no : Gated) : Gated := .choose false .equal x y yes no

/-! ### The pairs -/

/-- Names and the order of operands alone. A walk that says "not told" loses a match it has to find. -/
def same : List Pair := [
  pair "Other names, and operands in another order" (each fun x y z => x * y + z) (each (fun x y z => z + y * x) B C A P),
  pair "The product settles nothing, and the sum does" (each fun x y _ => x * y + exp x) (each fun x y _ => x * y + exp y),
  pair "A hexagon: an operand has the right partner only for some of the matchings" hexagon Walk.renamedHexagon,
  pair "Two stores in the other order" (over [4] (twoStores true (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P])
    (over [4] (twoStores true (fun i => copy B P i (.sub 3 i)) fun i => copy A O i i) [O, P]),
  pair "Two stores in one loop, or in two" (over [4] (twoStores true (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P])
    (over [4] (twoStores false (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P]),
  pair "A load ahead of a loop, or in it" (over [4] do let y ← load B [0]; loop 4 fun i => do emit (.write O [i] ((← load A [i]) * y)))
    (over [4] (loop 4 fun i => do emit (.write O [i] ((← load A [i]) * (← load B [0]))))),
  choice "The two sides of ==" [equal x (y + 1) a b] [equal (1 + y) x a b]]

/-- One kernel by a law of the proofs, or by another way to write its loops. "Not told" is no fault. -/
def law : List Pair := [
  pair "A multiple: 1 + 2 is 3" (each fun x y _ => x + 2 * x + exp y) (each fun x y _ => 3 * x + exp y),
  pair "A sum in a sum" (each fun x y z => x + exp y + 2 * z) (each fun x y z => x + (exp y + 2 * z)),
  pair "A multiple through a product" (each fun x y z => 2 * (x * y) + z) (each fun x y z => 2 * x * y + z),
  pair "A multiple through a product, and which operand has it depends on the names" (each fun x y z => (x + 2 * y) * exp z)
    (each (fun x y z => (y + .lit (1 / 2) * x) * (2 * exp z)) B A),
  pair "A difference as a sum" (each fun x y _ => x - exp y) (each fun x y _ => x + .lit (-1) * exp y),
  pair "A maximum ahead of a loop, or in it" (rows false (fun i _ k => [i, k]) (· - ·)) (rows true (fun i _ k => [i, k]) (· - ·)),
  pair "Two loops in the other order" (over [4, 4] (loop 4 fun i => loop 4 fun j => do emit (.write O [i, j] (← load A [j, i]))))
    (over [4, 4] (loop 4 fun j => loop 4 fun i => do emit (.write O [i, j] (← load A [j, i])))),
  pair "A loop turned round" (over [4] (loop 4 fun i => copy A O i i)) (over [4] (loop 4 fun i => copy A O (.sub 3 i) (.sub 3 i))),
  pair "One loop, or two for its digits" (over [4] (loop 4 fun i => copy A O i i))
    (over [4] (loop 2 fun i => loop 2 fun j => let k := .add (.mul 2 i) j; copy A O k k)),
  pair "A sum written out" (summed 2 fun i k => load A [i, k])
    (over [4, 4] (stored := [4]) (loop 4 fun i => do emit (.write O [i] ((← load A [i, 0]) + (← load A [i, 1]))))),
  pair "A stored cell loaded, or its value read" (passedOn false) (passedOn true),
  pair "A stored cell that no other store needs, loaded ahead of its store or behind it"
    (over [4] (do copy P O 0 0; copy A P 0 0) (both := [P])) (over [4] (do copy A P 0 0; copy P O 0 0) (both := [P])),
  pair "A cell updated in place, with other names"
    (over [4] (loop 4 fun i => do emit (.write P [i] ((← load P [i]) + (← load A [i])))) [] [P])
    (over [4] (loop 4 fun i => do emit (.write O [i] ((← load B [i]) + (← load O [i])))) [] [O]),
  choice "Two arms that are one value" [less x y (a + b) (b + a) + x * y] [a + b + x * y],
  choice "An operand that both arms have" [less x y (a + 1) (b + 1)] [less x y a b + 1],
  choice "Two tests, one in the other" [less x 1 (less y 1 a b) c] [less y 1 (less x 1 a c) (less x 1 b c)]]

/-- Two kernels. A walk that says "the same" is wrong, and then one runs in place of the other. -/
def two : List Pair := [
  -- the depth of a loop
  pair "A maximum of the row ahead of the loop, or of the cell in it: loops counted from outside have one name"
    (rows false (fun i _ k => [i, k]) fun x m => exp (x - m)) (rows true (fun i j _ => [i, j]) fun x m => exp (x - m)),
  pair "The same, where the loop is not around the first"
    (rows false (fun _ _ k => [k, k]) (· * ·)) (rows true (fun _ j _ => [j, j]) (· * ·)),
  pair "A load transposed" (summed 4 fun i k => load A [i, k]) (summed 4 fun i k => load A [k, i]),
  pair "Another number of trips, that the summand does not read" (summed 3 fun i _ => load A [i, 0]) (summed 4 fun i _ => load A [i, 0]),
  pair "A range, or the whole loop" (summed 4 (fun i k => load A [i, k]) fun i => some (.add i 1)) (summed 4 fun i k => load A [i, k]),
  pair "A range that grows, or one that shrinks" (summed 4 (fun i k => load A [i, k]) fun i => some (.add i 1))
    (summed 4 (fun i k => load A [i, k]) fun i => some (.sub 4 i)),
  -- the order of loads and stores
  pair "The old value of a cell that is updated, or the new one" (updated false) (updated true),
  pair "A load of the next cell in the loop of an update, or behind it" (nextCell true) (nextCell false),
  pair "A cell stored twice, in one loop or in two" (storedTwice true) (storedTwice false),
  pair "The first cell read ahead of its update, or behind it" (Hash.first false) (Hash.first true),
  pair "An update in place, or into another buffer" (Walk.place 1) (Walk.place 2),
  -- the matching
  pair "Two buffers, or one twice" (each fun x y _ => x * exp y) (each fun x _ _ => x * exp x),
  pair "A hexagon and two triangles: each product has a partner" hexagon Walk.triangles,
  pair "Two stores that each match, and not together" (andCopy A) (andCopy B),
  pair "An operand too many" (each fun x y _ => x + exp y + x * y) (each fun x y _ => x + exp y),
  -- operands with an order, and what an operation is
  pair "A difference turned round" (each fun x y _ => x * (x - y)) (each fun x y _ => x * (y - x)),
  pair "A quotient turned round" (each fun x y _ => exp x + .div x y) (each fun x y _ => exp x + .div y x),
  pair "A sum, or a product" (each fun x y _ => exp x + y) (each fun x y _ => exp x * y),
  pair "Another multiple of one operand" (each fun x y _ => x + 2 * exp y) (each fun x y _ => x + 3 * exp y),
  pair "The start of a maximum" Walk.reduced (Walk.most (some (2 * maximumStart))),
  pair "A clamp that turns at another trip" (middle 4) (middle 5),
  -- a choice
  choice "The sides of < turned round" [less x y (x + a) b] [less y x (x + a) b],
  choice "The arms turned round" [less x y (x + 1) a] [less x y a (x + 1)],
  choice "A test and its opposite: they differ at a NaN" [less x y (x + a) b] [most y x b (x + a)],
  choice "< and <=" [less x y a b] [most x y a b],
  choice "The sides of == with the arms" [equal x y (a + 1) b] [equal y x b (a + 1)],
  choice "Two tests that each match, and not together" [less x y a b, a + 1] [less x y a b, b + 1],
  let test old new := less x 1 new old
  choice "A test read once, or read again behind the store it guards" [test x y, test a y] [test x y, less (test x y) 1 y a] (
    ["f32 x = load O[0]", "f32 y = load Y[0]", "if x < 1.0:", "  O[0] = y", "if x < 1.0:", "  P[0] = y"],
    ["f32 x = load O[0]", "f32 y = load Y[0]", "if x < 1.0:", "  O[0] = y", "f32 z = load O[0]", "if z < 1.0:", "  P[0] = y"])]

/-- Two kernels as well. A walk that knows a fold only behind its loops takes the running value for something else, as a named size. -/
def folds : List Pair :=
  let trip (op : Reduction) (ahead : Bool) (square := false) (b := B) (own := false) : Kernel × List String :=
    let update := s!"s <- {match op with | .add => "add" | .maximum => "maximum"}(s, {if square then "z" else "y"}) over i"
    (over [4] (running op ahead (fun k => do let y ← load b [k]; return if square then y * y else y) fun i s => do
        if own then return (← load A [i]) + s else return exp s),
      runningText update ahead ([s!"f32 y = load {names.getD b "?"}[i]"] ++ (if square then ["f32 z = y * y"] else []) ++
        if own then ["f32 x = load A[i]"] else []) [s!"f32 t = {if own then "x + s" else "exp(s)"}", "O[i] = t"])
  let rows (op : Reduction) : Kernel × List String :=
    (over [4, 4] (stored := [4]) (running op false (fun i => reduce op 4 fun k => load B [i, k]) fun _ s => return exp s),
      ["for i in 0..4:", "  for k in 0..4 seed=false:", "    f32 y = load B[i, k]",
        s!"    s <- {match op with | .add => "add" | .maximum => "maximum"}(s, y) over i, k", "  f32 t = exp(s)", "  O[i] = t"])
  let older (K : Kernel × List String) : Kernel × List String := (⟨K.1.inputs, K.1.outputs ++ [(P, [1])], K.1.body ++
      [.loop 90 4 none [.load 91 A [.axis 90], .accum 92 .add (.leaf 91) [90]], .write P [0] (.leaf 92)]⟩,
    ["for k in 0..4:", "  f32 x = load A[k]", "  s <- add(s, x) over k", "P[0] = s"] ++ K.2)
  [beside "A running sum, of other summands" (trip .add true) (trip .add true (square := true)),
    beside "A running sum, or a running maximum" (trip .add false) (trip .maximum false),
    beside "A running sum ahead of its update, or behind it" (trip .add true) (trip .add false),
    beside "The running sum of one buffer, or of another" (trip .add true (b := A) (own := true)) (trip .add true (own := true)),
    beside "A running sum with the name of an older sum" (older (trip .add true)) (older (trip .add true (square := true))),
    choice "A test on a running sum, or on a running maximum: the third trip" [less (a + b) 1 c 2]
      [less (.plain (.max (.leaf ⟨3, [0]⟩) (.leaf ⟨4, [0]⟩))) 1 c 2] (
      runningText "s <- add(s, y) over i" true ["f32 y = load B[i]"] ["f32 t = s < 1.0 ? y : 2.0", "O[i] = t"],
      runningText "s <- maximum(s, y) over i" true ["f32 y = load B[i]"] ["f32 t = s < 1.0 ? y : 2.0", "O[i] = t"]),
    beside "A running sum over two loops, or a maximum" (rows .add) (rows .maximum),
    beside "One sum with an update in each of two loops, or the last alone" (handedOn [.loop 1 4 none
      [.load 3 A [.axis 0, .axis 1], .accum 5 .add (.leaf 3) [0, 1]]]) (handedOn []),
    beside "One sum with an update ahead of the inner loop, or without it"
      (handedOn [.load 3 A [.axis 0, .lit 0], .accum 5 .add (.leaf 3) [0]])
      (handedOn [])]

/-! ### The file -/

-- **What Lean says of each pair is what its group says,** every kernel is read, and every one has a text.
#guard (same ++ law).all (·.matchings ≠ []) ∧ (two ++ folds).all (·.matchings = []) ∧ (same ++ law ++ two ++ folds).all fun p =>
  p.legal ∧ (p.kernels.1 ++ p.kernels.2).all fun l => !(l.replace " ? " "").contains '?'

/-- How the file has to be used. -/
def replay : String := "Walk each pair both ways round. A yes on `two_kernels` is a fault. On the other two groups a yes has to give one \
of the matchings: each is a list of a buffer of the first kernel and the buffer of the second. `the_same` has to get a yes. \
On `one_by_a_law` a no is no fault: the walk may not know the law. Every buffer has the type f32."
def file : String :=
  let text (l : List String) := str ("\n".intercalate l ++ "\n")
  let matched (m : List (String × String)) := array (m.map fun (a, b) => array [str a, str b])
  let kernels (p : Pair) := [("why", str p.why), ("kernels", array [text p.kernels.1, text p.kernels.2])]
  let one (p : Pair) := object (kernels p ++ [("matchings", array (p.matchings.map matched))])
  "{\n" ++ ",\n".intercalate [s!"  \"replay\": {str replay}", lines "the_same" (same.map one), lines "one_by_a_law" (law.map one),
    lines "two_kernels" ((two ++ folds).map fun p => object (kernels p))] ++ "\n}\n"

end NormalForm.Core.WalkPairs
