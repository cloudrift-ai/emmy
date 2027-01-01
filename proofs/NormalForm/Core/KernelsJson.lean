import NormalForm.Core.ChoicesJson
import NormalForm.Core.FreeKey
import NormalForm.Core.OneOrTwo

/-!
# Pairs of kernels for a key

A program that finds a kernel by a key is held to `proofs/kernels.json`: two kernels have two keys, and a kernel written in another way has
one. This file has the pairs, answers them and writes them in the text of the compiler, and `Core/DataFiles` holds the two together.

What a pair is comes from the tables: every way to match the buffers of two kernels is tried, and it is right where the tables of the two
are then one. What a key says of it is computed beside that, by `keyOf` with every trip free, or by the second hash where a value has a
choice.
-/
namespace NormalForm.Core.KernelPairs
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
  /-- No buffer is loaded and stored. -/
  plain : Bool
  /-- No cell is loaded ahead of another statement that stores it. -/
  behind : Bool
  /-- The matchings under which the two have one key. There is no list where the key refuses one of them. -/
  joined : Option (List (List (String × String)))
def named (stored loaded : List String) (m : Matching × Matching) : List (String × String) :=
  let name (l : List String) (m : Matching) : List (String × String) := m.map fun (a, b) => (l.getD a "?", l.getD b "?")
  name stored m.1 ++ name loaded m.2

/-! ### Kernels -/

/-- `O[0]` from `X`, `Y` and `Z` with 48 cells each. -/
def long (m : M (Expr Name)) : Kernel :=
  kernel [(0, [48]), (1, [48]), (2, [48])] [(3, [1])] do loop 1 fun i => do emit (.write 3 [i] (← m))
/-- `sum over i in 0..12 of X[i] * Y[max(0, min(i - k, 3))]`. For `k` of 4 and 5 two of these differ at the trips 5 to 7 alone. -/
def middle (k : ℕ) : Kernel := long (reduce .add 12 fun i => do
  return (← load 0 [i]) * (← load 1 [.max 0 (.min (.sub i (.lit k)) 3)]))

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
/-- Every matching of what is stored and of what is only loaded. -/
def tried (K L : Kernel) : List (Matching × Matching) :=
  let ((s, l), (s', l')) := (used K, used L); (ways s s').flatMap fun m => (ways l l').map (m, ·)
/-- Those that make the first kernel the second. -/
def matchings (K L : Kernel) : List (Matching × Matching) := let U := cells L
  (tried K L).filter fun (m, n) => let T := cells (renameKernel (Matching.apply (m ++ n)) K); T.isSome ∧ T = U
/-- Those under which the two have one key. A matched buffer has the label of its partner. -/
def joined (K L : Kernel) : Option (List (Matching × Matching)) := do
  let k ← FreeTrips.keyOf K; let l := (← FreeTrips.keyOf L) (↑)
  return (tried K L).filter fun (m, n) => k (fun b => (Matching.apply (m ++ n) b : ℕ)) = l
/-- No statement loads a cell that a later one stores. A cell that is updated in place is loaded by the statement that stores it. -/
def behind (K : Kernel) : Bool := let T := (marks K).getD []
  T.all fun e => T.all fun f => f.1 = e.1 || !(leaves e.2).contains (came f.1)
def plain (K : Kernel) : Bool := let T := (marks K).getD []
  T.all fun e => T.all fun f => (leaves e.2).all fun c => (c.buffer : ℕ) / 2 ≠ (f.1.buffer : ℕ)
def pair (why : String) (K L : Kernel) : Pair := ⟨why, (ofKernel K names, ofKernel L names), (matchings K L).map (named names names),
  (cells K).isSome ∧ (cells L).isSome, plain K ∧ plain L, behind K ∧ behind L, (joined K L).map (·.map (named names names))⟩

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

/-! ### Folds of one loop that read each other -/

/-- The join of partial results over `n` trips: a maximum of `A[k]`, and beside it a sum for each buffer of `sums`, which is scaled by what the
maximum grew by. The maximum starts `again` at one trip, or at none. It gives the sums, with every trip written out. -/
def joinOver (n : ℕ) (sums : List Buffer) (again : Option ℕ := none) : M (List (Expr Name)) := do
  let start : Expr Name := .lit maximumStart
  return (← (List.range n).foldlM (fun ((m, l) : Expr Name × List (Expr Name)) (k : ℕ) => do
    let x ← load A [.lit k]; let m := if again = some k then start else m; let g := .max m x
    return (g, ← (l.zip sums).mapM fun (s, b) => do return s * exp (m - g) + (← load b [.lit k]) * exp (x - g))) (start, sums.map fun _ => 0)).2
/-- The text of one such loop. `m` is the maximum, `sums` has the name of each sum with its buffer, and `at_` tells the names of two loops apart. -/
def joinText (range m : String) (sums : List (String × String)) (at_ := "") : List String :=
  s!"for k{at_} in {range}:" :: ([s!"f32 x{at_} = load A[k{at_}]", s!"g{at_} = maximum({m}, x{at_})", s!"d{at_} = {m} - g{at_}", s!"a{at_} = exp(d{at_})",
    s!"e{at_} = x{at_} - g{at_}", s!"b{at_} = exp(e{at_})"] ++ (sums.flatMap fun (s, b) =>
      [s!"f32 {s}{at_}y = load {b}[k{at_}]", s!"{s}{at_}p = {s} * a{at_}", s!"{s}{at_}q = {s}{at_}y * b{at_}", s!"{s}{at_}r = {s}{at_}p + {s}{at_}q"]) ++
    s!"{m} <- maximum({m}, x{at_}) over k{at_}" :: sums.map fun (s, _) => s!"{s} <- add({s}, {s}{at_}r) over k{at_}").map ("  " ++ ·)
/-- The sum over 20 trips, in one loop or in two. In the second of two the sum goes on, and the maximum goes on or starts `again`. -/
def joinCut (cut again : Bool) : Kernel × List String :=
  (over [20] (stored := [1]) do emit (.write O [0] ((← joinOver 20 [B] (if again then some 10 else none)).headD 0)),
    (if cut then joinText "0..10" "m" [("s", "B")] ++ (if again then ["let f32 n = -1e30"] else []) ++
      joinText "10..20 seed=false" (if again then "n" else "m") [("s", "B")] "2" else joinText "0..20" "m" [("s", "B")]) ++ ["O[0] = s"])

/-- Two sums that read one running maximum, over 12 trips: in one loop of three folds, or each in a loop with a maximum of its own. -/
def joinBeside (apart : Bool) : Kernel × List String :=
  (over [12] (stored := [1]) do let l ← joinOver 12 [B, C]; emit (.write O [0] (.div (l.getD 1 0) (l.getD 0 0))),
    (if apart then joinText "0..12" "m" [("s", "B")] ++ joinText "0..12" "n" [("t", "C")] "2" else joinText "0..12" "m" [("s", "B"), ("t", "C")]) ++
      ["v = t / s", "O[0] = v"])

/-! ### Values with a choice -/

/-- The buffers that are loaded, as `Core/ChoicesJson` has them, and those that are stored, one for each value. -/
def loaded : List String := (loads.map Prod.fst).map String.capitalize
def outputs : List String := ["O", "P"]
def ofValues (K : List Gated) : List String :=
  let read := ((K.flatMap (·.reads)).dedup.mergeSort (· ≤ ·)).map fun b => (loads.map Prod.fst).getD b "?"
  read.map (fun x => s!"f32 {x} = load {x.capitalize}[0]") ++
    (K.zip outputs).flatMap fun (t, o) => [s!"f32 {o.toLower} = {(saidGated false t).1}", s!"{o}[0] = {o.toLower}"]
/-- The matchings under which each two stores are one by `same`. The number of a stored buffer is its place in the list. -/
def matchingsOf (same : Gated → Gated → Bool) (K L : List Gated) : List (Matching × Matching) :=
  let read K := (K.flatMap Gated.reads).dedup; let places (K : List Gated) : List Buffer := (List.range K.length).map fun n => (n : ℕ)
  ((ways (places K) (places L)).flatMap fun s => (ways (read K) (read L)).map (s, ·)).filter fun (s, m) =>
    s.all fun (k, l) => same ((K.getD k 0).renamed m.apply) (L.getD l 0)
/-- They are one where they are one value in every run of `agree`, and have one key where they have one second hash. The text of a model can
be given: a model has every trip written out. -/
def choice (why : String) (K L : List Gated) (text : List String × List String := (ofValues K, ofValues L)) : Pair :=
  let by_ same := (matchingsOf same K L).map (named outputs loaded); ⟨why, text, by_ agree, true, true, true, by_ fun s t => second s = second t⟩
def less (x y yes no : Gated) : Gated := .choose false .less x y yes no
def most (x y yes no : Gated) : Gated := .choose false .most x y yes no
def equal (x y yes no : Gated) : Gated := .choose false .equal x y yes no

-- **Kernels that a set of hashes joins** are two, whatever their buffers and outputs are called.
#guard joinedBySet.all fun (_, K, L) => matchingsOf (fun s t => second s = second t) K L = []

/-! ### The pairs -/

def renamedHexagon := pairs [(3, 0), (0, 4), (4, 1), (1, 5), (5, 2), (2, 3)]
def triangles := pairs [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
/-- The maximum of two cells, as a reduction, or written out with the start `q`. -/
def reduced : Kernel := long (reduce .maximum 2 fun i => load 0 [i])
def startsAt (q : ℚ) : Kernel := long do return .max (.lit q) (.max (← load 0 [0]) (← load 0 [1]))
/-- `B[i] + X[i]` stored in `B`, or in `C`. -/
def place (b : Buffer) : Kernel := kernel [(0, [4]), (1, [4])] [(b, [4])] do loop 4 fun i => do
  emit (.write b [i] ((← load 1 [i]) + (← load 0 [i])))

/-- One kernel, and one key. -/
def oneKey : List Pair := [
  pair "Other names, and operands in another order" (each fun x y z => x * y + z) (each (fun x y z => z + y * x) B C A P),
  pair "The product settles nothing, and the sum does" (each fun x y _ => x * y + exp x) (each fun x y _ => x * y + exp y),
  pair "A hexagon: an operand has the right partner only for some of the matchings" hexagon renamedHexagon,
  pair "Two stores in the other order" (over [4] (twoStores true (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P])
    (over [4] (twoStores true (fun i => copy B P i (.sub 3 i)) fun i => copy A O i i) [O, P]),
  pair "Two stores in one loop, or in two" (over [4] (twoStores true (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P])
    (over [4] (twoStores false (fun i => copy A O i i) fun i => copy B P i (.sub 3 i)) [O, P]),
  pair "A load ahead of a loop, or in it" (over [4] do let y ← load B [0]; loop 4 fun i => do emit (.write O [i] ((← load A [i]) * y)))
    (over [4] (loop 4 fun i => do emit (.write O [i] ((← load A [i]) * (← load B [0]))))),
  choice "The two sides of ==" [equal x (y + 1) a b] [equal (1 + y) x a b],
  pair "A multiple: 1 + 2 is 3" (each fun x y _ => x + 2 * x + exp y) (each fun x y _ => 3 * x + exp y),
  pair "A sum in a sum" (each fun x y z => x + exp y + 2 * z) (each fun x y z => x + (exp y + 2 * z)),
  pair "A multiple through a product" (each fun x y z => 2 * (x * y) + z) (each fun x y z => 2 * x * y + z),
  pair "A multiple through a product, and which operand has it depends on the names" (each fun x y z => (x + 2 * y) * exp z)
    (each (fun x y z => (y + .lit (1 / 2) * x) * (2 * exp z)) B A),
  pair "A difference as a sum" (each fun x y _ => x - exp y) (each fun x y _ => x + .lit (-1) * exp y),
  pair "A maximum ahead of a loop, or in it" (rows false (fun i _ k => [i, k]) (· - ·)) (rows true (fun i _ k => [i, k]) (· - ·)),
  pair "Two loops in the other order" (over [4, 4] (loop 4 fun i => loop 4 fun j => do emit (.write O [i, j] (← load A [j, i]))))
    (over [4, 4] (loop 4 fun j => loop 4 fun i => do emit (.write O [i, j] (← load A [j, i])))),
  choice "Two arms that are one value" [less x y (a + b) (b + a) + x * y] [a + b + x * y],
  choice "An operand that both arms have" [less x y (a + 1) (b + 1)] [less x y a b + 1],
  beside "A sum that reads the running maximum, in one loop, or in two where both go on" (joinCut false false) (joinCut true false),
  beside "Two sums that read one running maximum, in one loop of three folds or in a loop for each" (joinBeside false) (joinBeside true)]

/-- One kernel, and a key may give two: a match that is lost, and never a wrong one. With every trip free a key does not see that a loop is
turned or written out. The steps that bring the loops to one form ahead of it find that. -/
def lost : List Pair := [
  pair "A loop turned round" (over [4] (loop 4 fun i => copy A O i i)) (over [4] (loop 4 fun i => copy A O (.sub 3 i) (.sub 3 i))),
  pair "One loop, or two for its digits" (over [4] (loop 4 fun i => copy A O i i))
    (over [4] (loop 2 fun i => loop 2 fun j => let k := .add (.mul 2 i) j; copy A O k k)),
  pair "A sum written out" (summed 2 fun i k => load A [i, k])
    (over [4, 4] (stored := [4]) (loop 4 fun i => do emit (.write O [i] ((← load A [i, 0]) + (← load A [i, 1]))))),
  choice "Two tests, one in the other" [less x 1 (less y 1 a b) c] [less y 1 (less x 1 a c) (less x 1 b c)]]

/-- One kernel each, that loads a buffer it stores. The key here finds both. A reader may refuse such a kernel: a match is lost, and
nothing is joined. -/
def mayRefuse : List Pair := [
  pair "A stored cell loaded, or its value read" (passedOn false) (passedOn true),
  pair "A cell updated in place, with other names"
    (over [4] (loop 4 fun i => do emit (.write P [i] ((← load P [i]) + (← load A [i])))) [] [P])
    (over [4] (loop 4 fun i => do emit (.write O [i] ((← load B [i]) + (← load O [i])))) [] [O])]

/-- **A cell loaded ahead of its store.** A load reads the stored value wherever the store stands, and by that the two are one. Run in the
order written, the first gives `O` the old `P`. So a reader refuses the first, and one key for the two is a fault. -/
def refused : List Pair := [
  pair "A stored cell that no other store needs, loaded ahead of its store or behind it"
    (over [4] (do copy P O 0 0; copy A P 0 0) (both := [P])) (over [4] (do copy A P 0 0; copy P O 0 0) (both := [P]))]

/-- Two kernels. With one key for them one runs in place of the other. -/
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
  pair "An update in place, or into another buffer" (place 1) (place 2),
  -- the matching
  pair "Two buffers, or one twice" (each fun x y _ => x * exp y) (each fun x _ _ => x * exp x),
  pair "A hexagon and two triangles: each product has a partner" hexagon triangles,
  pair "Two stores that each match, and not together" (andCopy A) (andCopy B),
  pair "An operand too many" (each fun x y _ => x + exp y + x * y) (each fun x y _ => x + exp y),
  -- operands with an order, and what an operation is
  pair "A difference turned round" (each fun x y _ => x * (x - y)) (each fun x y _ => x * (y - x)),
  pair "A quotient turned round" (each fun x y _ => exp x + .div x y) (each fun x y _ => exp x + .div y x),
  pair "A sum, or a product" (each fun x y _ => exp x + y) (each fun x y _ => exp x * y),
  pair "Another multiple of one operand" (each fun x y _ => x + 2 * exp y) (each fun x y _ => x + 3 * exp y),
  pair "The start of a maximum" reduced (startsAt (2 * maximumStart)),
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

/-- Two kernels as well. A reader that knows a fold only behind its loops takes the running value for something else, as a named size. -/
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
    beside "A sum that goes on in a second loop, and the maximum that it reads goes on too or starts again" (joinCut true false) (joinCut true true),
    beside "One sum with an update in each of two loops, or the last alone" (handedOn [.loop 1 4 none
      [.load 3 A [.axis 0, .axis 1], .accum 5 .add (.leaf 3) [0, 1]]]) (handedOn []),
    beside "One sum with an update ahead of the inner loop, or without it"
      (handedOn [.load 3 A [.axis 0, .lit 0], .accum 5 .add (.leaf 3) [0]])
      (handedOn [])]

/-! ### The wrong matches that a search found -/

def step (name buffer seed q z : String) : List String := [s!"sub {name}(t in 0..20) -> z seed {seed}:", "  p = recur(t - 1)",
  s!"  f32 x = load {buffer}[t]", "  for k in 0..min(t, 1):", "    u = call back[](0)", "    s <- add(s, u) over k", s!"  q = {q}", s!"  z = {z}"]
/-- The first step of a recurrence, and the one with the number 15. Each step but the first reads twice the value of the first. -/
def steps (b : Buffer) (seed : ℚ) (f : Expr Name → Expr Name → Expr Name → Expr Name) : M (Expr Name × Expr Name) := do
  let first := f (.lit seed) 0 (← load b [0])
  return (first, ← (List.range 15).foldlM (fun p (t : ℕ) => do return f p (2 * first) (← load b [.lit (t + 1)])) first)
def back : List String := ["sub back(n in 0..20) -> u:", "  h = recur(n)", "  u = h * 2.0"]
/-- Two recurrences, and a call that belongs to one of them, behind both or ahead of them. -/
def twoSteps (one : Bool) (ahead := false) : Kernel × List String :=
  (kernel [(A, [20]), (B, [20])] [(O, [1]), (P, [1])] do
      let (x, a) ← steps A (1 / 2) fun p s x => p * s + x; let (y, b) ← steps B (1 / 4) fun p s x => (p + s) * x
      emit (.write O [0] (a + b)); emit (.write P [0] (2 * if one then x else y)),
    back ++ step "one" "A" "0.5" "p * s" "q + x" ++ step "two" "B" "0.25" "p + s" "q * x" ++
      let call := [s!"d = call back[](0) recur {if one then "one[A]" else "two[B]"}"]
      (if ahead then call else []) ++ ["a = call one[A](15)", "b = call two[B](15)", "c = a + b", "O[0] = c"] ++
        (if ahead then [] else call) ++ ["P[0] = d"])

/-- Two kernels each, that a compiler's key once joined. The loops are longer than the few trips that a program may run one by one. **A text
can have more than the kernels of the proofs:** a subroutine, a recurrence, a store at a loaded place. Then the kernel that Lean answers for
has it written out. Two kernels that differ where the loaded index is one given list are two. -/
def found : List Pair :=
  let short (outer : Bool) : Kernel × List String := (kernel [(A, [12])] [(O, [48])] (loop 12 fun i => loop 4 fun j => do
      emit (.write O [.add (.mul 4 i) j] (← load A [if outer then i else j]))),
    ["for i in 0..12:", "  for j in 0..4:", "    i32 k = load E[i, j]", s!"    f32 x = load A[{if outer then "i" else "j"}]", "    O[k] = x"])
  let meet (one : Bool) : Kernel × List String :=
    let f i := copy A O i i; let g i := copy B O i (.add i 1); let trip l := "for i in 0..12:" :: "  i32 k = load E[i]" :: l
    let (x, y) := (["  f32 x = load A[i]"], ["  f32 y = load B[i]"]); let (p, q) := (["  O[k] = x"], ["  O[k + 1] = y"])
    (kernel [(A, [12]), (B, [12])] [(O, [13])] (if one then loop 12 fun i => do f i; g i else do loop 12 f; loop 12 g),
      if one then trip (x ++ y ++ p ++ q) else trip (x ++ p) ++ trip (y ++ q))
  let walk (inner : Bool) : Kernel × List String :=
    (kernel [(A, [12, 12]), (B, [12])] [(O, [1])] do emit (.write O [0] (← reduce .maximum 12 fun i => do
        let u ← reduce .maximum 12 fun k => do return (← load A [i, k]) * (← load B [if inner then k else i])
        return .lit (1 / 2) * u * u * u)),
      ["sub row(i in 0..12) -> s:", "  for k in 0..12:", "    f32 x = load A[i, k]", s!"    f32 y = load B[{if inner then "k" else "i"}]",
        "    f32 v = x * y", "    s <- maximum(s, v) over k", "sub walk(t in 0..3, i in 0..12) -> z seed 0.5:", "  p = recur(t - 1, i)",
        "  u = call row[A, B](i)", "  z = p * u", "for i in 0..12:", "  w = call walk[A, B](2, i)", "  r <- maximum(r, w) over i", "O[0] = r"])
  let within (sum : Bool) : Kernel × List String :=
    (kernel [(A, [20]), (B, [1])] [(O, [1]), (P, [1])] do
        let (first, last) ← steps A (1 / 2) fun p s x => if sum then p * s + x else p * s * x
        emit (.write O [0] (last - last + (← load B [0]))); emit (.write P [0] (2 * first)),
      back ++ step "one" "A" "0.5" "p * s" (if sum then "q + x" else "q * x") ++ ["a = call one[A](15)", "b = a - a", "f32 c = load B[0]",
        "e = b + c", "O[0] = e", "d = call back[](0) recur one[A]", "P[0] = d"])
  let named (f : Expr Name → Expr Name) (text : String) : Kernel × List String :=
    (kernel [(B, [12, 10])] [(O, [1])] do emit (.write O [0] (← reduce .add 12 fun k => reduce .add 10 fun d => do return f (← load B [k, d]))),
      ["for k in 0..12:", "  for d in 0..10 seed=false:", "    f32 y = load B[k, d]", s!"    f32 w = {text}", "    s <- add(s, w) over k", "O[0] = s"])
  let number (outer : Bool) : Kernel × List String :=
    (kernel [(A, [11])] [(O, [1])] do emit (.write O [0] (← reduce .add 11 fun a => reduce .add 10 fun b => do
        let s ← reduce .add 9 fun _ => load A [if outer then a else b]; give (.choose · b a s s))),
      ["for a in 0..11:", "  for b in 0..10:", "    for c in 0..9:", s!"      f32 x = load A[{if outer then "a" else "b"}]", "      s <- add(s, x) over c",
        "    f32 z = b <= a ? s : s", "    t <- add(t, z) over b", "  r <- add(r, t) over a", "O[0] = r"])
  let itself (n : ℕ) (text : List String) : Kernel × List String :=
    (kernel [(A, [1])] [(O, [1])] do emit (.write O [0] (.lit (2 ^ n) * (← load A [0]))), "f32 s = load A[0]" :: text ++ ["O[0] = s"])
  let started (test : Bool) : Kernel × List String :=
    (kernel [(A, [14, 9]), (B, [14, 9])] [(O, [14, 9])] <| loop 9 fun i => do
        let a : Index := .add i 5; let least : Index := .mod a 3
        loop 9 (range := some (.sub 9 least)) fun k => do
          let b : Index := .add k least; let x ← load A [a, b]; let y ← load B [a, b]
          emit (.write O [a, b] (← if test then give (.choose · b 1 x y) else pure y)),
      ["for a in 5..14:", "  for b in a % 3..9:", "    f32 x = load A[a, b]", "    f32 y = load B[a, b]",
        s!"    f32 v = {if test then "b < 2 ? x : y" else "copy(y)"}", "    O[a, b] = v"])
  -- a load at a choice is the choice between two loads
  let placed (even : Bool) : Kernel × List String :=
    (kernel [(A, [12])] [(O, [12, 12])] <| loop 12 fun i => loop 12 fun k => do
        let x ← load A [if even then .mul 2 (.div i 2) else i]; let y ← load A [0]
        emit (.write O [i, k] (← give (.choose · k 3 x y))),
      ["for a0 in 0..12:", "  for a1 in 0..12:", s!"    f32 x = load A[{if even then "2 * ((a1 < 4 ? a0 : 0) / 2)" else "a1 < 4 ? a0 : 0"}]", "    O[a0, a1] = x"])
  -- the step `t` for the cell `i` reads the step before for the cell `i + 1`, also where that is past the range of the subroutine
  let next (test : Bool) : Kernel × List String :=
    (kernel [(A, [20, 40])] [(O, [12])] <| loop 12 fun i => do
        emit (.write O [i] (← (List.range 16).foldlM (fun p (t : ℕ) => do
          let cell : Index := .add i (.lit (15 - t)); let q := p * (← load A [.lit t, cell])
          if test then give (.choose · cell 11 q 0) else pure q) (.lit (1 / 2)))),
      [s!"sub walk(t in 0..20, i in 0..{if test then 12 else 40}) -> z seed 0.5:", "  p = recur(t - 1, i + 1)", "  f32 x = load A[t, i]", "  q = p * x",
        s!"  z = {if test then "i < 12 ? q : 0.0" else "copy(q)"}", "for i in 0..12:", "  w = call walk[A](15, i)", "  O[i] = w"])
  -- the range of a cell follows the step, and the step `t` reads the step before for a cell that is past its range
  let grown (test : Bool) : Kernel × List String :=
    (kernel [(A, [20, 12])] [(O, [12])] <| loop 12 fun i => do
        emit (.write O [i] (← (List.range 16).foldlM (fun p (t : ℕ) => do
          let q := p * (← load A [.lit t, i])
          if test then give (.choose · i (.lit t) q 0) else pure q) (.lit (1 / 2)))),
      ["sub walk(t in 0..20, i in 0..t + 1) -> z seed 0.5:", "  p = recur(t - 1, i)", "  f32 x = load A[t, i]", "  q = p * x",
        s!"  z = {if test then "i <= t ? q : 0.0" else "copy(q)"}", "for i in 0..12:", "  w = call walk[A](15, i)", "  O[i] = w"])
  let wide (more : ℤ) (f : Expr Name → Expr Name) : Kernel := kernel [(A, [2 ^ 61 + 12])] [(O, [12])] <|
    loop 12 fun i => do emit (.write O [i] (f (← load A [if more = 0 then i else .add i (.lit more)])))
  let sum (test : Bool) : Gated × List String :=
    let x (i : ℕ) : Gated := .plain (.leaf ⟨0, [i]⟩)
    ((List.range 9).foldl (fun s i => if test then less s 1 (s + x i) s else s + x i) 0,
      "for i in 0..9:" :: "  f32 x = load A[i]" :: (if test then ["  if s < 1.0:", "    s <- add(s, x) over i"] else ["  s <- add(s, x) over i"]) ++ ["O[0] = s"])
  [beside "A short loop around a store at a loaded place, and the loop around it" (short true) (short false),
    beside "Two stores at loaded places that meet at two trips, in one loop or in two" (meet true) (meet false),
    beside "A loop in a subroutine that a short recurrence calls, and the loop around the recurrence" (walk true) (walk false),
    beside "A call inside a step of a recurrence, and the same call behind it" (within true) (within false),
    beside "The first step of one recurrence, or of another" (twoSteps true) (twoSteps false),
    beside "An update that names another loop than the one it stands in" (named exp "exp(y)") (named id "copy(y)"),
    beside "A sum whose term names a trip and does not follow it" (number true) (number false),
    beside "A sum that takes in itself" (itself 12 ["for i in 0..12 seed=false:", "  s <- add(s, s) over i"]) (itself 0 []),
    choice "A sum under a test of itself, or under none" [(sum true).1] [(sum false).1] ((sum true).2, (sum false).2),
    beside "A test of a trip that starts at a remainder, or none" (started true) (started false),
    beside "A choice between two whole numbers in an index, rounded down to even or not" (placed true) (placed false),
    beside "A recurrence read past the range of its cell, with a test that turns there or none" (next true) (next false),
    beside "A recurrence whose range follows its step, read past it, with a test that turns there or none" (grown true) (grown false),
    -- two numbers that are one modulo the prime 2^61 - 1
    pair "A cell, or the cell 2^61 - 1 behind it" (wide 0 id) (wide (2 ^ 61 - 1) id),
    pair "A factor of 2^61, or none" (wide 0 fun x => .lit (2 ^ 61) * x) (wide 0 id),
    pair "2^61 more, or 1 more" (wide 0 fun x => x + .lit (2 ^ 61)) (wide 0 fun x => x + 1),
    pair "A maximum with the least normal number, or with 2^122 times that" (wide 0 fun x => .max x (.lit (1 / 2 ^ 126)))
      (wide 0 fun x => .max x (.lit (1 / 2 ^ 4)))]
/-- One kernel: a call behind a recurrence, or ahead of it. -/
def calledAhead : Pair := beside "A call that belongs to a recurrence, behind it or ahead of it" (twoSteps true) (twoSteps true true)

/-! ### The file -/

-- **What the tables say of each pair is what its group says,** every kernel is read, and every one has a text.
-- **The key joins no two kernels,** and gives no wrong matching. It loses the matches of `lost`. It refuses four pairs, where a buffer
-- that is stored is loaded at another place, or has two stores. No kernel of `oneKey` loads a buffer that it stores, so none may
-- be refused.
#guard let (one, lost, two) := (oneKey ++ [calledAhead], lost, two ++ folds ++ found); let all := one ++ lost ++ two
  (one ++ lost).all (·.plain) ∧
  mayRefuse.all (fun p => p.legal ∧ !p.plain ∧ p.behind ∧ p.matchings ≠ [] ∧ p.joined = some p.matchings) ∧
  refused.all (fun p => p.legal ∧ !p.behind ∧ p.matchings ≠ [] ∧ p.joined = some []) ∧
  (one ++ lost).all (·.matchings ≠ []) ∧ two.all (·.matchings = []) ∧ all.all (fun p =>
    p.legal ∧ (p.kernels.1 ++ p.kernels.2).all fun l => !(l.replace " ? " "").contains '?') ∧
  all.all (fun p => (p.joined.getD []).all (p.matchings.contains ·)) ∧
  one.all (·.joined.any (· ≠ [])) ∧ lost.all (·.joined = some []) ∧ (two.filter (·.joined.isNone)).length = 4

/-- How the file has to be used. -/
def replay : String := "Take the key of each kernel, with no name of a buffer in it. One key on `two_keys` is a fault. `one_key` has to \
  get one key. On `one_kernel_two_keys` two keys are no fault, and neither is a refusal: the match is lost. A kernel can be refused, but \
  not in `one_key`. Where a key says one, the buffers with one label have to give one of the matchings: each is a list of a buffer of \
  the first kernel and the buffer of the second. Every buffer has the type f32, but E is i32 where a line loads it so. These kernels are small, so take each key as for a \
  kernel too large to run whole too: with every trip free. A kernel that loads a cell ahead of another statement that stores it is to be \
  refused."
def file : String :=
  let text (l : List String) := str ("\n".intercalate l ++ "\n")
  let matched (m : List (String × String)) := array (m.map fun (a, b) => array [str a, str b])
  let kernels (p : Pair) := [("why", str p.why), ("kernels", array [text p.kernels.1, text p.kernels.2])]
  let one (p : Pair) := object (kernels p ++ [("matchings", array (p.matchings.map matched))])
  "{\n" ++ ",\n".intercalate [s!"  \"replay\": {str replay}", lines "one_key" ((oneKey ++ [calledAhead]).map one), lines "one_kernel_two_keys" ((lost ++ mayRefuse).map one),
    lines "two_keys" ((refused ++ two ++ folds ++ found).map fun p => object (kernels p))] ++ "\n}\n"

end NormalForm.Core.KernelPairs
