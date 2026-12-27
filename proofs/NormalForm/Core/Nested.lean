import NormalForm.Core.Box
import NormalForm.Core.Clamp
import NormalForm.Rebuild

/-!
# A kernel read as nests of loops

What a kernel says is its table: each stored cell with its term. Here the table is read as nests. The loops around a store
are the coordinates of the stored cell, so nothing is searched for there. The loops of a reduction have no stored cell.
They are read off the cells that its operands load, one coordinate at a time: where a coordinate takes several values,
its runs are the trips of a loop. Every integer is a whole-number sum of the loops around it, and so is every range, or a
clamp of such sums where a way allows one.

A *way* puts computed coordinates ahead of those of the cell: the steps along the sides of a box here, digits in
`NestedDigits`. The reader does not change with the ways.
-/

namespace NormalForm.Core

/-! ### The description -/

/-- The trip `x` with one loop more, at `j`. -/
def Trip.more {n : ℕ} (x : Trip n) (j : ℤ) : Trip (n + 1) := (x, j)

mutual

/-- An expression inside `n` loops. -/
inductive Body : ℕ → Type
  | cell {n : ℕ} (buffer : Buffer) (place : List (Clamp n)) : Body n
  | apply {n : ℕ} (head : Head) (groups : Groups n) : Body n

/-- The groups of like operands of an operation. -/
inductive Groups : ℕ → Type
  | none {n : ℕ} : Groups n
  | more {n : ℕ} (first : Loops n) (rest : Groups n) : Groups n

/-- Like operands: one, or a loop `for a in 0..count` over more of them. -/
inductive Loops : ℕ → Type
  | one {n : ℕ} (body : Body n) : Loops n
  | loop {n : ℕ} (count : Clamp n) (inside : Loops (n + 1)) : Loops n

end

mutual

def Body.at : {n : ℕ} → Body n → Trip n → Tree
  | _, .cell b place, x => .cell b (place.map (·.at x))
  | _, .apply h groups, x => .apply h (groups.at x)

/-- The operands of an operation have no order, and the table has them in that of their codes. -/
def Groups.at : {n : ℕ} → Groups n → Trip n → List (List Tree)
  | _, .none, _ => []
  | _, .more first rest, x => sortBy Tree.code (first.at x) :: rest.at x

def Loops.at : {n : ℕ} → Loops n → Trip n → List Tree
  | _, .one b, x => [b.at x]
  | _, .loop count l, x => (List.range (count.at x).toNat).flatMap fun a : ℕ => l.at (x.more a)

end

def Trip.list : {n : ℕ} → Trip n → List ℤ
  | 0, _ => []
  | _ + 1, (x, j) => Trip.list x ++ [j]

def Trip.of : (n : ℕ) → List ℤ → Trip n
  | 0, _ => ()
  | n + 1, k => (Trip.of n k).more (k.getD n 0)

def Ends.list : {n : ℕ} → Ends n → List (Trip n)
  | 0, _ => [()]
  | _ + 1, (outer, s, t) => outer.list.flatMap fun x => (List.range (t.at x - s.at x).toNat).map fun a : ℕ => x.more (s.at x + a)

/-- `for x in nest: buffer[x] = body`. The index of the store is the loop variables themselves, past the first `extra` of
them: these are the coordinates of a way. -/
structure Stored where
  buffer : Buffer
  extra : ℕ
  loops : ℕ
  nest : Ends loops
  body : Body loops

/-- What is stored at a trip. -/
def Stored.entry (n : Stored) (x : Trip n.loops) : Cell × Tree := (⟨n.buffer, x.list.drop n.extra⟩, n.body.at x)

def Stored.entries (n : Stored) : List (Cell × Tree) := n.nest.list.map n.entry

/-- What nests say: their table. -/
def said (nests : List Stored) : List (Cell × Tree) :=
  sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) (nests.flatMap Stored.entries)

/-! ### The coordinates -/

/-- The integers of the cells that an operand loads, of each reduction in it those of the first operand. -/
def _root_.NormalForm.Tree.key : Tree → List ℤ
  | .cell _ place => place
  | .apply _ groups => ofGroups groups
where
  ofGroups : List (List Tree) → List ℤ
    | [] => []
    | g :: rest => ofFirst g ++ ofGroups rest
  ofFirst : List Tree → List ℤ
    | [] => []
    | t :: _ => t.key

/-- Coordinates to put ahead of those of a tuple, computed from all the tuples and from the one. A range is a clamp
of no more than `range` sums, and an index of no more than the largest `index` of the reader's ways. -/
structure Way where
  ahead : List (List ℤ) → List ℤ → List ℤ
  range : ℕ := 1
  index : ℕ := 1

instance : CoeFun Way fun _ => List (List ℤ) → List ℤ → List ℤ := ⟨Way.ahead⟩

/-- The coordinates of the cells and no others. -/
def plain : Way := ⟨fun _ _ => [], 1, 1⟩

/-- How many steps along each side of the box `S` lead to the cell `p`, the last side first. -/
def stepsTo (S : Finset ℤ) : List (ℤ × ℕ) → ℤ → List ℤ
  | [], _ => []
  | (v, n) :: sides, p =>
    let rest := {q ∈ S | q - v ∉ S}
    let a := ((List.range n).find? fun a => p - a * v ∈ rest).getD 0
    stepsTo rest sides (p - a * v) ++ [(a : ℤ)]

/-- A tuple as one number: a flat index with a weight so large that it keeps the order and the differences of `all`. -/
def flatIn (all : List (List ℤ)) (k : List ℤ) : ℤ :=
  let weight := 1 + 4 * (all.flatten.map Int.natAbs).foldr max 0
  k.foldl (fun s c => s * weight + c) 0

/-- The steps along the sides of the box that the reader of `Box` finds. -/
def boxed : Way where
  ahead all k := let S := (all.map (flatIn all)).toFinset; stepsTo S (readBox S).2 (flatIn all k)

/-- The tuples are a box. -/
def boxes (all : List (List ℤ)) : Bool :=
  let S := (all.map (flatIn all)).toFinset
  cells (readBox S).1 (readBox S).2 = S

/-! ### The reader

A *family* is a list of trips, with what stands at each. -/

section Read

variable {α : Type} {n : ℕ}

/-- The trips of a family. -/
def points (F : List (Trip n × α)) : Finset (Trip n) := (F.map Prod.fst).toFinset

/-- The sum that the family is, or the clamp. -/
def readAt (most : ℕ) (F : List (Trip n × ℤ)) : Clamp n := solve most (points F) fun x => ((F.find? (·.1 = x)).map Prod.snd).getD 0

/-- One loop more: its trips are the positions in the lists. -/
def opened (F : List (Trip n × List α)) : List (Trip (n + 1) × α) :=
  F.flatMap fun p => p.2.mapIdx fun a b => (p.1.more a, b)

/-- A loop over the lists, or none where each holds one thing. -/
def level (most : ℕ) (F : List (Trip n × List α)) (next : ∀ {m}, List (Trip m × α) → Loops m) : Loops n :=
  if ∀ p ∈ F, p.2.length = 1 then next (F.flatMap fun p => p.2.map (p.1, ·))
  else .loop (readAt most (F.map fun p => (p.1, (p.2.length : ℤ)))) (next (opened F))

/-- The operands that follow each other with one value of the first coordinate. That coordinate is then done. -/
def runs (l : List (List ℤ × Tree)) : List (List (List ℤ × Tree)) :=
  (l.splitBy fun s t => s.1.headD 0 = t.1.headD 0).map (·.map fun s => (s.1.tail, s.2))

/-- The loops of a reduction: at each coordinate one over the runs, and at the end one over operands that are the same. -/
def readLoops (most : ℕ) (body : ∀ {m}, List (Trip m × Tree) → Body m) :
    ℕ → {n : ℕ} → List (Trip n × List (List ℤ × Tree)) → Loops n
  | 0, _, F => level most F fun G => .one (body (G.map fun p => (p.1, p.2.2)))
  | c + 1, _, F => level most (F.map fun p => (p.1, runs p.2)) (readLoops most body c)

/-- An operand with its coordinates, among the operands `ts`. -/
def Way.key (w : Way) (ts : List Tree) (t : Tree) : List ℤ := w (ts.map Tree.key) t.key ++ t.key

/-- The operands in the order of their coordinates. -/
def Way.keyed (w : Way) (ts : List Tree) : List (List ℤ × Tree) := sortBy Prod.fst (ts.map fun t => (w.key ts t, t))

/-- The first guess that is right, one for each of the `ways`, or `none_`. -/
def firstRight {ι β : Type} (ways : List ι) (guess : ι → β) (right : β → Prop) [DecidablePred right] (none_ : β) : β :=
  (ways.findSome? fun w => let g := guess w; if right g then some g else none).getD none_

variable (ways : List Way)

mutual

/-- The expression of a family of trees that have the kind of the first argument. -/
def readBody : Tree → {n : ℕ} → List (Trip n × Tree) → Body n
  | .cell b place, _, F => .cell b ((List.range place.length).map fun i =>
      readAt ((ways.map (·.index)).foldr max 1) (F.map fun p => (p.1, p.2.place.getD i 0)))
  | .apply h groups, _, F => .apply h (readGroups groups (F.map fun p => (p.1, p.2.groups)))

def readGroups : List (List Tree) → {n : ℕ} → List (Trip n × List (List Tree)) → Groups n
  | [], _, _ => .none
  | g :: rest, _, F => .more (readGroup g (F.map fun p => (p.1, p.2.headD []))) (readGroups rest (F.map fun p => (p.1, p.2.tail)))

/-- The first way that gives loops with the operands at every trip. Where none does, the cell without a place. -/
def readGroup : List Tree → {n : ℕ} → List (Trip n × List Tree) → Loops n
  | [], _, _ => .one (.cell 0 [])
  | t :: _, _, F => firstRight ways (fun w =>
      let G := F.map fun p => (p.1, w.keyed p.2)
      readLoops w.range (fun F => readBody t F) (((G.head?.bind (·.2.head?)).map (·.1.length)).getD 0) G)
    (fun l => ∀ p ∈ F, sortBy Tree.code (l.at p.1) = p.2) (.one (.cell 0 []))

end

/-- The trip of a stored cell, with the coordinates of a way. -/
def tripOf (w : Way) (p : List (Cell × Tree)) (n : ℕ) (e : Cell × Tree) : Trip n :=
  Trip.of n (w (p.map (·.1.place)) e.1.place ++ e.1.place)

/-- The nest of `n` loops for the cells `p`, where the way puts `extra` coordinates ahead. -/
def nestOf (w : Way) (p : List (Cell × Tree)) (extra n : ℕ) : Stored :=
  ⟨(p.head?.map (·.1.buffer)).getD 0, extra, n, readEnds w.range n (p.map (tripOf w p n)).toFinset,
    readBody ways ((p.head?.map (·.2)).getD (.lit 0)) (p.map fun e => (tripOf w p n e, e.2))⟩

/-- The nest of the cells of one computation, by the first way that gives them. -/
def readStored (p : List (Cell × Tree)) : Stored :=
  firstRight ways (fun w =>
    let first := (p.head?.map (·.1.place)).getD []
    let extra := (w (p.map (·.1.place)) first).length
    nestOf ways w p extra (extra + first.length)) (·.entries.Perm p) ⟨0, 0, 0, (), .cell 0 []⟩

/-- The cells of each computation of a table. -/
def parts (T : List (Cell × Tree)) : List (List (Cell × Tree)) :=
  (sortBy id (T.map computationOf).dedup).map fun c => T.filter (computationOf · = c)

/-- **The nested form of a table.** -/
def nested : Reader said := .first said fun T => [(parts T).map (readStored ways)]

end Read
end NormalForm.Core
