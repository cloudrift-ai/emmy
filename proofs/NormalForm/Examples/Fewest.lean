import NormalForm.Examples.Axes
import NormalForm.FewestOverAll

/-!
# The loop tree with the fewest loops, on small kernels and on one decoder layer
-/

namespace NormalForm.Examples

/-- Every order of a list, that of the list first. -/
partial def orders (l : List Char) : List (List Char) :=
  if l = [] then [[]] else l.flatMap fun x => (orders (l.erase x)).map (x :: ·)

/-- The nests in these orders. `ends` gives each loop of a nest the number of its range. A `k` where the writer has `t` is this
trip of `t` or an earlier one. -/
def inOrders (nests : List Stored) (ends : List Char → List ℕ) (order : List (List Char)) : List Nest :=
  let given := nests.zip order
  let trips (own place : String) (v w : List Char) := List.sections (v.zipIdx.map fun (l, d) => match own.toList.idxOf? l, w[d]? with
    | some _, none => [.eq]
    | some q, some r => let m := place.toList[q]!; if m = r then [.eq] else if m = 'k' ∧ r = 't' then [.lt, .eq] else [.lt, .eq, .gt]
    | none, _ => [.lt, .eq, .gt])
  given.map fun ((b, _, _, loads), w) => (b, (ends w).map toString, loads.flatMap fun (c, place) =>
    ((given.find? (·.1.1 = c)).map fun ((_, own, _), v) => (trips own place v w).map (c, ·)).getD [])

/-- Their loops at these levels, and their loops if only tied ones were shared. Where no levels are given: at those of the rule. -/
def sizes (buffers : String) (nests : List Stored) (ends : List Char → List ℕ) (order : List (List Char))
    (levels := levelsOf (inOrders nests ends order)) : ℕ × ℕ :=
  let axes := ((inOrder buffers nests).zip order).map fun ((_, l, on), w) => w.map fun x => on[l.toList.idxOf x]!
  let count {κ : Type} [DecidableEq κ] (keys : List (List κ)) :=
    ((keys.zip levels).flatMap fun (k, _, l) => (k.zip l).inits.tail).dedup.length
  (count (order.map ends), count axes)

/-- The ranges in the examples: `a b c` are 8, `h` is 16, `i j` 256, `m n` 512, and the others are numbers of their own. -/
def range (x : Char) : ℕ := (("abchijmnpqrstuvw".toList.zip [8, 8, 8, 16, 256, 256, 512, 512, 2, 3, 4, 6, 7, 18, 24, 64]).lookup x).getD 1024

/-- The nests in the order of `buffers`, and every order of every nest, the least first. -/
def allOrders (buffers : String) (nests : List Stored) : List Stored × List (List (List Char)) :=
  let names := buffers.splitOn " "
  let nests := nests.mergeSort fun a b => names.idxOf a.1 ≤ names.idxOf b.1
  let place := (names.flatMap fun b => (List.range 9).flatMap fun p => ["", "'", "''"].map (s!"{b}{p}{·}")).idxOf
  let each := (inOrder buffers nests).map fun (_, l, on) =>
    orders (((l.toList.zip on).mergeSort fun x y => place x.2 ≤ place y.2).map (·.1))
  (nests, each.reverse.sections.map (·.reverse))

/-- The pick, by trying every order of every nest: its loops, those if only tied ones were shared, in how many ways both are as
few, and each nest from the outermost loop. No theorem reads this. -/
def picked (buffers : String) (nests : List Stored) : ℕ × ℕ × ℕ × List String :=
  let (nests, all) := allOrders buffers nests
  let all := all.map fun o => (toLex (sizes buffers nests (·.map range) o), o)
  let best := (all.map (·.1)).foldr min (toLex (1000, 0))
  let found := (all.filter (·.1 = best)).map (·.2.map .ofList)
  ((ofLex best).1, (ofLex best).2, found.length, found.head!)

/-- All places in which each load finds its cell stored, depth by depth, with no number left out at a depth. -/
def placings (nests : List Nest) : List (List (List (String × ℕ))) :=
  let K := nestsOf nests
  (List.range ((nests.map (·.2.1.length)).foldl max 0 + 1)).foldl (init := [[]]) fun all d => all.flatMap fun found =>
    let here := (nests.map fun (a, loops, _) => (List.range (if d ≤ loops.length then nests.length else 1)).map (a, ·)).sections
    let level (now : List (String × ℕ)) e a := (((found ++ [now])[e]?.getD []).lookup a).getD 0
    (here.filter fun now => (List.range ((now.map (·.2)).foldl max 0)).all (now.map (·.2)).contains && K.loads.all fun l =>
      let up := if l.trip.getD d .eq = .gt ∨ ¬ K.SameLoop d l.reader l.writer then 1 else 0
      ¬ (K.Together (level now) d l.reader l.writer ∧ l.Same d) ∨ level now d l.writer + up ≤ level now d l.reader).map (found ++ [·])

/-- The pick over all legal orders: its loops, those if only tied ones were shared, and each nest with its places. With `byOrder`
the orders of the loops are compared before the places. -/
def overAll (buffers : String) (nests : List Stored) (byOrder := false) : ℕ × ℕ × List (String × List ℕ) :=
  let (nests, all) := allOrders buffers nests
  let found := all.zipIdx.flatMap fun (o, i) => (placings (inOrders nests (·.map range) o)).map fun p =>
    let levels := nests.zipIdx.map fun (n, j) => (n.1, (p.take (o[j]!.length + 1)).map fun now => now[j]!.2)
    (toLex (sizes buffers nests (·.map range) o levels), (if byOrder then [[i]] else []) ++ p.map (·.map (·.2)), o.zip levels)
  let best := found.foldl (init := (toLex (1000, 0), [], [])) fun x y => if y.1 < x.1 ∨ y.1 = x.1 ∧ y.2.1 < x.2.1 then y else x
  ((ofLex best.1).1, (ofLex best.1).2, best.2.2.map fun (o, _, l) => (.ofList o, l))

/-- The same for nests that no index ties. The last of them is listed first. -/
def free (nests : List String) : ℕ × ℕ × ℕ × List String :=
  let names := (List.range nests.length).map (s!"N{·}")
  picked (" ".intercalate names) ((names.zip nests).map fun (b, own) => (b, own, "", [])).reverse

-- **Several trees are best.** `8 x 256`, `8 x 16`, `256 x 16`: any two of the three ranges can stand outermost, in 6 trees.
#guard free ["ai", "ah", "ih"] = (5, 6, 6, ["ai", "ah", "ih"])
-- `7 x 16 x 512` beside two of `7 x 512`, with nothing tied: 512 goes outside 16, and all three share it.
#guard free ["thm", "tm", "tm"] = (3, 7, 2, ["tmh", "tm", "tm"])

/-! ### Six kernels of the golden files. All but the second are as in today's form -/

-- `512 x 8 x 2 x 512`, and two of `8 x 8 x 256`.
#guard free ["mapn"] = (4, 4, 24, ["mapn"]) ∧ free ["abi", "abi"] = (3, 6, 12, ["abi", "abi"])
-- **No cut to fit a neighbour.** `64 x 4 x 18 x 256` beside `64 x 4 x 3 x 6 x 256`. With 18 cut there would be 5 loops.
#guard free ["wrui", "wrqsi"] = (6, 9, 12, ["wriu", "wriqs"])
-- `8 x 256 x 16` beside two of `8 x 8 x 256`. The first 8 of a nest is paired with the first 8 of the other.
#guard free ["aih", "abi", "abi"] = (4, 9, 8, ["aih", "aib", "aib"])
-- Two of `256 x 24 x 256` beside `256 x 256 x 4`, and the same with `256 x 1024`.
#guard free ["ivj", "ivj", "ijr"] = (4, 9, 8, ["ijv", "ijv", "ijr"]) ∧
  free ["ivj", "ivj", "ijr", "iz"] = (5, 11, 8, ["ijv", "ijv", "ijr", "iz"])

/-! ### Ties, loads and the order of the axes -/

-- `M[a, b] = A[a, b, 0]`, `N[b, c] = A[0, b, c]`, all of 8. Two loops are enough in any order. The tie puts `b` outside.
#guard picked "A M N" [("M", "ab", "", [("A", "ab-")]), ("N", "bc", "", [("A", "-bc")])] = (2, 3, 1, ["ba", "bc"])
-- **Tied loops cannot always be at one place.** `R` has `a`, `S` has `b` and `T` has both, each of 8. `S` shares the `a` of `T`.
#guard picked "A R S T" [("R", "a", "", [("A", "a-")]), ("S", "b", "", [("A", "-b")]), ("T", "ab", "", [("A", "ab")])] =
  (2, 3, 2, ["a", "b", "ab"])
-- **The order of the axes gives 5 loops here,** since `p` is the least axis. With `q` and `r` outside there are 4.
#guard let nests := [("P", "p", "", [("A", "p--")]), ("Q", "pqr", "", [("A", "pqr")]), ("R", "qr", "", [("A", "-qr")])]
  picked "A P Q R" nests = (4, 4, 2, ["p", "qrp", "qr"]) ∧ (inOrder "A P Q R" nests).map (·.2.1) = ["p", "pqr", "qr"] ∧
    (sizes "A P Q R" nests (·.map range) ["p".toList, "pqr".toList, "qr".toList]).1 = 5
-- `T[a, b] = S[3, b]`: the load forbids to share `a`, so `b` stands outside though both loops are of 8.
#guard picked "S T" [("S", "ab", "", []), ("T", "ab", "", [("S", "-b")])] = (3, 3, 1, ["ba", "ba"])

/-! ### Over all legal orders of the nests. Beside each nest are its places, from the outermost body inwards -/

-- **A later place saves a loop.** `T` is a total of 8, `B` over 16 loads it, and `C` over 16 loads nothing. By the level rule `C`
-- stands first and alone. The first `#guard` is the pick of `Fewest`, here and below.
#guard let nests := [("T", "", "a", []), ("B", "h", "", [("T", "")]), ("C", "h", "", [])]
  picked "T B C" nests = (3, 3, 1, ["a", "h", "h"]) ∧
    overAll "T B C" nests = (2, 3, [("a", [0, 0]), ("h", [1, 0]), ("h", [1, 0])]) ∧ overAll "T B C" nests true = overAll "T B C" nests
-- `S[i, j] = X[i, j]`, `T[i, j] = S[3 - i, j]`: `j` goes outside, and the two share it.
#guard let nests := [("S", "ij", "", [("X", "ij")]), ("T", "ij", "", [("S", "-j")])]
  picked "X S T" nests = (3, 3, 1, ["ji", "ji"]) ∧ overAll "X S T" nests = (3, 3, [("ji", [0, 0, 0]), ("ji", [0, 1, 0])])
-- **Two picks with as many loops.** `U[a]`, `S[h, a] = U[a]`, `T[h, a] = S[h, 7 - a]`: `S` can share `a` with `U`, or `h` with `T`.
-- The least order says `h`, and with it first the pick is that of `Fewest`. The earliest places say `a`.
#guard let nests := [("S", "ha", "", [("U", "a")]), ("T", "ha", "", [("S", "h-")]), ("U", "a", "", [])]
  picked "S T U" nests = (4, 4, 3, ["ha", "ha", "a"]) ∧
    overAll "S T U" nests true = (4, 4, [("ha", [1, 0, 0]), ("ha", [1, 1, 0]), ("a", [0, 0])]) ∧
    overAll "S T U" nests = (4, 4, [("ah", [0, 1, 0]), ("ha", [1, 0, 0]), ("a", [0, 0])])

-- **The other way round.** To the first kernel add `D[m]`, and let `C` be over `h` and `m`. `C` shares `m` with `D`, or behind `T` it
-- shares `h` with `B`. The first is the tree of `Fewest`, and the earliest places keep it. The least order says `h`.
#guard let nests := [("T", "", "a", []), ("B", "h", "", [("T", "")]), ("C", "hm", "", []), ("D", "m", "", [])]
  picked "T B C D" nests = (4, 5, 1, ["a", "h", "mh", "m"]) ∧
    overAll "T B C D" nests true = (4, 5, [("a", [0, 0]), ("h", [1, 0]), ("hm", [1, 0, 0]), ("m", [0, 0])]) ∧
    overAll "T B C D" nests = (4, 5, [("a", [0, 0]), ("h", [1, 0]), ("mh", [0, 0, 0]), ("m", [0, 0])])

/-- The ranges of the decoder layer. A key goes up to the token around it, or a token starts at the key around it. -/
def layerEnds (w : List Char) : List ℕ := w.zipIdx.map fun (x, d) => if x = 'w' then 0 else if x = 'p' then 1 else
  if (w.take d).all fun y => y = 'w' ∨ y = 'p' then 2 else if x = 'k' then 3 else 4

-- As the nests are given, 15 loops. In the order of the axes 13. No order has fewer: that was searched outside Lean.
#guard sizes layerBuffers decoder layerEnds (decoder.map fun (_, own, more, _) => (own ++ more).toList) = (15, 17) ∧
  sizes layerBuffers decoder layerEnds ((inOrder layerBuffers decoder).map (·.2.1.toList)) = (13, 14)

end NormalForm.Examples
