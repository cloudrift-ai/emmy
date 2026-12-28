import NormalForm.AxisTies
import NormalForm.Examples.Fewest
import NormalForm.Forced

/-! # Which loop trees are forced, on small kernels and on one decoder layer -/

namespace NormalForm.Examples

/-- Is `q` tied to the coordinate of `X` where `B[q, k]`, over 4 by 4, adds these cells of `X`? As `Tie` says it, on listed cells. -/
def tied (cells : ℕ → ℕ → List ℕ) : Bool := (List.range 4).all fun u => ((List.range 4).all fun k => (cells u k).contains u) &&
  (List.range 4).any fun v => (List.range 4).any fun k => !(cells v k).contains u

-- `X[q]`, a window and `X[q] + X[k]` tie `q`, and the last ties `k` too, so `B` is flagged. The next cell, a sum over all of `X`, one
-- over `0..q + 1`, and `X[q]` beside an `X[0]` that every cell loads tie nothing.
#guard [fun q _ => [q], fun q _ => [q, q + 1], fun q k => [q, k], fun q k => [k, q]].all tied
#guard [fun q _ => [q + 1], fun _ _ => [0, 1, 2, 3], fun q _ => List.range (q + 1), fun q _ => [q, 0]].all fun f => !tied f

/-- **The method, with no search,** on the axes of `inOrder`: each nest with its loops from the outermost, the number of groups, and what is
left as a decision. That is two loops of a nest on one axis, or two whose groups overlap, two nests of an axis that is not divided into
groups, and a depth where the groups cannot stand in one order. No theorem reads this. -/
def forced (buffers : String) (nests : List Stored) : List String × ℕ × List String := Id.run do
  let on := (inOrder buffers nests).map fun (b, l, axes) => (b, axes.zip l.toList)
  let of b := (on.lookup b).getD []
  let loads := (nests.flatMap fun (b, _, _, loads) => loads.flatMap fun (c, place) => ((nests.find? (·.1 = c)).map fun (_, own, _) =>
    let both := (of c).filterMap fun (x, l) => ((of b).lookup x).map (x, l, ·)
    (List.sections (both.map fun (x, l, r) => (match (own.toList.idxOf? l).map (place.toList[·]!) with
      | some m => if m = r then [Ordering.eq] else if m = 'k' ∧ r = 't' then [.lt, .eq] else [.lt, .eq, .gt]
      | none => [.lt, .eq, .gt]).map (x, ·))).map ((b, c), ·)).getD []).dedup
  let names := nests.map (·.1)
  let axes := (on.flatMap fun n => n.2.map (·.1)).dedup
  let mut may := axes.flatMap fun x => let all := names.filter fun a => ((of a).lookup x).isSome; all.map fun a => ((x, a), all)
  for _ in axes do
    let now := may
    let waits := loads.filter fun (l, trip) => trip.all fun (x, o) => o ≠ .lt ∨ ¬ ((now.lookup (x, l.1)).getD []).contains l.2
    let mut way := names.map fun a => (a, [a])
    for _ in names do way := way.map fun (a, l) => (a, (l ++ (waits.filter (l.contains ·.1.1)).map (·.1.2)).dedup)
    let past := axes.map fun x => (x, way.map fun (a, l) => (a, (waits.filter fun (w, trip) => l.contains w.1 ∧
      (trip.lookup x = some .gt ∨ trip.lookup x = none)).flatMap fun (w, _) => (way.lookup w.2).getD []))
    let barred x a := (((past.lookup x).getD []).lookup a).getD []
    may := may.map fun ((x, a), l) => ((x, a), l.filter fun b => ¬ (barred x a).contains b ∧ ¬ (barred x b).contains a)
  let groups := may
  let group x a := (groups.lookup (x, a)).getD []
  let holds x y a := (group y a).all (group x a).contains
  let split := groups.flatMap fun ((x, a), g) => (g.filter fun b => a < b ∧ group x b ≠ g).map (s!"{a} {·} on {x}")
  let pairs := on.flatMap fun (a, l) => (l.product l).filterMap fun ((x, i), y, j) => if y = x ++ "'" then some s!"{a}: {i} {j} on one axis" else
    if axes.idxOf x < axes.idxOf y ∧ ¬ holds x y a ∧ ¬ holds y x a then some s!"{a}: {i} {j}" else none
  let order := on.map fun (a, l) => (a, l.mergeSort fun x y => toLex ((group y.1 a).length, axes.idxOf x.1) ≤ toLex ((group x.1 a).length, axes.idxOf y.1))
  let down a d := (((order.lookup a).getD []).map fun (x, _) => (x, group x a)).take d
  let stuck := (List.range 5).filter fun d =>
    let here := loads.filterMap fun ((y, x), trip) => let last := (down y (d + 1))[d]?
      if down x d = down y d ∧ (down y d).all fun z => trip.lookup z.1 = some .eq then
        some (y, x, if down x (d + 1) ≠ down y (d + 1) ∨ last = none ∨ (last.bind (trip.lookup ·.1)) = some .gt then 1 else 0) else none
    let one := names.map fun a => (a, names.filter fun b => a = b ∨ d < (down a (d + 1)).length ∧ down b (d + 1) = down a (d + 1))
    let step (place : List (String × ℕ)) := one.map fun (a, g) => (a, ((here.filter (g.contains ·.1)).map fun (_, x, up) => (place.lookup x).getD 0 + up).foldl max 0)
    let place := names.foldl (fun p _ => step p) (names.map (·, 0))
    split ++ pairs = [] ∧ step place ≠ place
  return (order.map fun (_, l) => .ofList (l.map (·.2)), (groups.map fun ((x, _), g) => (x, g)).dedup.length, split ++ pairs ++ stuck.map (s!"no order in {·} loops"))

-- The shape of a layer: the tokens are over all nests. The width of `C` is a loop of its own, behind the total `s` that it waits for.
#guard forced "X A s B C" [("A", "tw", "", [("X", "tw")]), ("s", "t", "w", [("A", "tw")]), ("B", "t", "", [("s", "t")]),
  ("C", "tw", "", [("A", "tw"), ("B", "t")])] = (["tw", "tw", "t", "tw"], 3, [])
-- **The whole decoder layer is not forced.** Its tokens are outside in all 21 nests. In 8 of them two inner groups overlap.
#guard let (nests, count, open_) := forced layerBuffers decoder; nests.all (·.front = 't') ∧ count = 11 ∧
  open_.filter (!·.endsWith "axis") = ["N26: p w", "N25: p w", "N24: p w", "N23: p k", "s34: p k", "N18: k p", "N16: p w", "s42: p w"]
-- Scores `S[t, k] = X[t] * X[k]`. A norm: `s` is the sum of `X[j] ^ 2`, and `o[j]` loads it.
#guard forced "X S" [("S", "tk", "", [("X", "t"), ("X", "k")])] = (["tk"], 2, ["S: t k on one axis"]) ∧
  forced "X s o" [("s", "", "j", [("X", "j")]), ("o", "j", "", [("X", "j"), ("s", "")])] = (["j", "j"], 2, [])
-- `T[i]` loads `S[3 - i]`, and `U` neither. Then `B` waits for the total `C`, and `D` for the total `A`: each axis has one group, and not both.
#guard (forced "X S T U" [("S", "i", "", [("X", "i")]), ("T", "i", "", [("X", "i"), ("S", "-")]), ("U", "i", "", [("X", "i")])]).2.2 =
  ["S U on X0", "T U on X0"] ∧ (forced "X Y A B C D" [("A", "", "i", [("X", "i")]), ("C", "", "j", [("Y", "j")]),
    ("B", "i", "", [("X", "i"), ("C", "")]), ("D", "j", "", [("Y", "j"), ("A", "")])]).2.2 = ["no order in 0 loops"]
-- `p: {A, B}`, `q: {B, C}`: two trees of 3 loops, and to rename `A` to `C` and `p` to `q` takes one to the other.
#guard let nests := [("A", "p", "", [("X", "p-")]), ("B", "pq", "", [("X", "pq")]), ("C", "q", "", [("X", "-q")])]
  (forced "X A B C" nests).2.2 = ["B: p q"] ∧ picked "X A B C" nests = (3, 3, 2, ["p", "pq", "q"])
-- **An overlap that the count decides:** `q` and `r` outside have 4 loops, and `p` outside 5. The two trees found have `q` and `r` swapped.
#guard let nests := [("P", "p", "", [("X", "p--")]), ("Q", "pqr", "", [("X", "pqr")]), ("R", "qr", "", [("X", "-qr")])]
  (forced "X P Q R" nests).2.2 = ["Q: p q", "Q: p r"] ∧ picked "X P Q R" nests = (4, 4, 2, ["p", "qrp", "qr"])
-- **Range alone.** `i` and `j` are of 256, `m` and `n` of 512. The search puts the tied `a` inside, to share both with `C`: 4 loops for 5.
#guard let nests := [("A", "aim", "", [("X", "aim")]), ("B", "a", "", [("X", "a--")]), ("C", "jn", "", [])]
  forced "X A B C" nests = (["aim", "a", "jn"], 5, []) ∧ picked "X A B C" nests = (4, 6, 2, ["ima", "a", "jn"])
-- `B` waits for a total and `C` for nothing. The forced tree has them in one loop, as the pick over all orders. The level rule has not.
#guard let nests := [("T", "", "a", [("Z", "a")]), ("B", "h", "", [("X", "h"), ("T", "")]), ("C", "h", "", [("X", "h")])]
  forced "Z X T B C" nests = (["a", "h", "h"], 2, []) ∧ (picked "Z X T B C" nests).1 = 3 ∧ (overAll "Z X T B C" nests).1 = 2
-- **One group, and the order is not free:** `T[i, j]` loads `S[i - 1, 3 - j]`. With `i` outside both loops are shared, with `j` none.
#guard Gives [("S", ["i", "j"], []), ("T", ["i", "j"], [("S", [.lt, .lt]), ("S", [.lt, .gt])])] [("S", [0, 0, 0]), ("T", [0, 0, 0])] ∧
  Gives [("S", ["j", "i"], []), ("T", ["j", "i"], [("S", [.lt, .lt]), ("S", [.gt, .lt])])] [("S", [0, 0, 0]), ("T", [1, 0, 0])]

end NormalForm.Examples
