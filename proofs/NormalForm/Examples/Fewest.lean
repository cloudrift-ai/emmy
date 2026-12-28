import NormalForm.Examples.Axes
import NormalForm.Fewest

/-!
# The loop tree with the fewest loops, on small kernels and on one decoder layer
-/

namespace NormalForm.Examples

/-- Every order of a list, that of the list first. -/
partial def orders (l : List Char) : List (List Char) :=
  if l = [] then [[]] else l.flatMap fun x => (orders (l.erase x)).map (x :: ·)

/-- How many loops the nests have in these orders, and how many if only tied loops were shared. `ends` gives each loop of a
nest the number of its range. A `k` where the writer has `t` is this trip of `t` or an earlier one. -/
def sizes (buffers : String) (nests : List Stored) (ends : List Char → List ℕ) (order : List (List Char)) : ℕ × ℕ :=
  let given := nests.zip order
  let trips (own place : String) (v w : List Char) := List.sections (v.zipIdx.map fun (l, d) => match own.toList.idxOf? l, w[d]? with
    | some _, none => [.eq]
    | some q, some r => let m := place.toList[q]!; if m = r then [.eq] else if m = 'k' ∧ r = 't' then [.lt, .eq] else [.lt, .eq, .gt]
    | none, _ => [.lt, .eq, .gt])
  let levels := levelsOf (given.map fun ((b, _, _, loads), w) => (b, (ends w).map toString, loads.flatMap fun (c, place) =>
    ((given.find? (·.1.1 = c)).map fun ((_, own, _), v) => (trips own place v w).map (c, ·)).getD []))
  let axes := ((inOrder buffers nests).zip order).map fun ((_, l, on), w) => w.map fun x => on[l.toList.idxOf x]!
  let count {κ : Type} [DecidableEq κ] (keys : List (List κ)) :=
    ((keys.zip levels).flatMap fun (k, _, l) => (k.zip l).inits.tail).dedup.length
  (count (order.map ends), count axes)

/-- The ranges in the examples: `a b c` are 8, `h` is 16, `i j` 256, `m n` 512, and the others are numbers of their own. -/
def range (x : Char) : ℕ := (("abchijmnpqrstuvw".toList.zip [8, 8, 8, 16, 256, 256, 512, 512, 2, 3, 4, 6, 7, 18, 24, 64]).lookup x).getD 1024

/-- The pick, by trying every order of every nest: its loops, those if only tied ones were shared, in how many ways both are as
few, and each nest from the outermost loop. The nests are listed in the order of `buffers`. No theorem reads this. -/
def picked (buffers : String) (nests : List Stored) : ℕ × ℕ × ℕ × List String :=
  let names := buffers.splitOn " "
  let nests := nests.mergeSort fun a b => names.idxOf a.1 ≤ names.idxOf b.1
  let place := (names.flatMap fun b => (List.range 9).flatMap fun p => ["", "'", "''"].map (s!"{b}{p}{·}")).idxOf
  let each := (inOrder buffers nests).map fun (_, l, on) =>
    orders (((l.toList.zip on).mergeSort fun x y => place x.2 ≤ place y.2).map (·.1))
  let all := each.reverse.sections.map (·.reverse) |>.map fun o => (toLex (sizes buffers nests (·.map range) o), o)
  let best := (all.map (·.1)).foldr min (toLex (1000, 0))
  let found := (all.filter (·.1 = best)).map (·.2.map .ofList)
  ((ofLex best).1, (ofLex best).2, found.length, found.head!)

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

/-- The ranges of the decoder layer. A key goes up to the token around it, or a token starts at the key around it. -/
def layerEnds (w : List Char) : List ℕ := w.zipIdx.map fun (x, d) => if x = 'w' then 0 else if x = 'p' then 1 else
  if (w.take d).all fun y => y = 'w' ∨ y = 'p' then 2 else if x = 'k' then 3 else 4

-- As the nests are given, 15 loops. In the order of the axes 13. No order has fewer: that was searched outside Lean.
#guard sizes layerBuffers decoder layerEnds (decoder.map fun (_, own, more, _) => (own ++ more).toList) = (15, 17) ∧
  sizes layerBuffers decoder layerEnds ((inOrder layerBuffers decoder).map (·.2.1.toList)) = (13, 14)

end NormalForm.Examples
