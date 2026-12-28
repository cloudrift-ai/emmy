import NormalForm.Core.NestedShare

/-!
# Kernels with a state

A recurrence is a description like any other: a nest whose body loads cells of the buffer that it stores, from earlier trips.
What it says is the table, with each load of a stored cell written out. So it is guessed, and then checked.

The guess is a second table, with loads in it. **A value that a stored cell holds is loaded from that cell**: where it stands in
another value as a term, and where all its operands are operands of a longer sum, product or maximum. The later cells of a
state show its step, and the first ones join where the step is right there too. For that a state may have a cell more, its
seed, ahead of the first. The second table is read by `joined`, which knows nothing of states.
-/

namespace NormalForm.Core

/-! ### What a table with loads says -/

/-- What stands in a cell. -/
def look (T : Cells) (c : Cell) : Option Tree := (T.find? (·.1 = c)).map Prod.snd

/-- The table with each load of a cell of `T` written out, so many times. -/
def writeOut (T : Cells) : ℕ → Cells → Cells
  | 0, U => U
  | n + 1, U => if ∀ e ∈ U, ∀ t ∈ places e.2, ∀ d ∈ T, t ≠ .cell d.1.buffer d.1.place then U else
      writeOut T n (U.map fun e => (e.1, term (look T) e.2))

/-- The values of the cells of a table in which cells load each other. -/
def values' (T : Cells) : Cells := writeOut T T.length T

/-! ### A value inside another one -/

/-- A sum of one operand is that operand. -/
def bare (t : Tree) : Tree := t.once?.getD t

/-- The operands of a sum, a product or a maximum. The constant of a sum is one of them. -/
def operands : Tree → Option (Head × List (ℚ × Tree))
  | .apply (.sum cs c) groups => some (.sum [] 0,
      ((Tree.apply (.sum cs c) groups).asSum.1.map fun p => (p.1, bare p.2)) ++ if c = 0 then [] else [(c, .lit 1)])
  | .apply .product groups => some (.product, groups.flatten.map (1, bare ·))
  | .apply .maximum groups => some (.maximum, groups.flatten.map (1, bare ·))
  | _ => none

/-- All operands of `u`, which are two or more, are operands of `t`. -/
def PartOf (u t : Tree) : Prop := match operands u, operands t with
  | some (h, l), some (k, m) => h = k ∧ 2 ≤ l.length ∧ l.diff m = []
  | _, _ => False

instance (u t : Tree) : Decidable (PartOf u t) := by unfold PartOf; split <;> infer_instance

/-- The tree with a load of the cell `d` for its value, where it is that value or has it as a part. -/
def loadIn (t : Tree) (d : Cell × Tree) : Tree :=
  let load := Tree.cell d.1.buffer d.1.place
  if d.2 = t then load else if PartOf d.2 t then
    match operands t, operands d.2 with
    | some (h, l), some (_, m) =>
      let rest := l.diff m ++ [(1, load)]
      match h with
      | .sum .. => .apply (.sum (rest.map Prod.fst) 0) (rest.map fun p => [p.2])
      | h => .apply h [rest.map Prod.snd]
    | _, _ => t
  else t

/-- The same in all that is inside. -/
def loadAll (held : Cells) : ℕ → Tree → Tree
  | 0, t => t
  | n + 1, t => match held.foldl loadIn t with
    | .cell b place => .cell b place
    | .apply h groups => .apply h (groups.map (·.map (loadAll held n)))

/-- The cells that compute something, each value once and the longest first. -/
def held (T : Cells) : Cells :=
  let first := T.filter fun e => works (bare e.2) ∧ (T.find? (·.2 = e.2)).map Prod.fst = some e.1
  sortBy (fun e => [-(((operands e.2).map (·.2.length)).getD 0 : ℤ)]) (first.map fun e => (e.1, bare e.2) : Cells)

/-- Each value of a stored cell loaded from there. -/
def fold (T : Cells) : Cells :=
  T.map fun e => (e.1, term (fun _ => none) (loadAll ((held T).filter (·.1 ≠ e.1)) e.2.code.length e.2))

/-! ### The first steps, and the seed -/

/-- The loads of a value that are of cells in the buffers of `U`. -/
def loadsIn (U : Cells) (t : Tree) : List Cell := (places t).filterMap fun
  | .cell b place => if U.any (·.1.buffer = b) then some ⟨b, place⟩ else none
  | _ => none

/-- `U` has each cell once, and each cell of `T` with its value, computed from the values of the cells it loads. A cell is as in
`T'`, or it loads one. -/
def Agrees (T T' U : Cells) : Prop := (U.map Prod.fst).Nodup ∧ (∀ e ∈ T, (look U e.1).map (term (look (T ++ U))) = some e.2) ∧
  ∀ e ∈ T', look U e.1 = some e.2 ∨ (look U e.1).map (loadsIn T) ≠ some []

instance (T T' U : Cells) : Decidable (Agrees T T' U) := inferInstanceAs (Decidable (_ ∧ (∀ _ ∈ _, _) ∧ ∀ _ ∈ _, _))

/-- The form where it agrees with the table `T`. A load of a cell that is not there is one of a seed. All seeds are the same
part of the value that is computed from them, or all are 0, or 1. -/
def seeded (T T' : Cells) (F : Form) : Option Form :=
  let U := F.tells
  let missing := U.flatMap fun e => (places e.2).filterMap fun
    | .cell b place => if (∃ d ∈ T, d.1.buffer = b) ∧ (look U ⟨b, place⟩).isNone ∧ ∀ d ∈ T, .cell b place ∉ places d.2 then
        some ((⟨b, place⟩ : Cell), [.lit 0, .lit 1] ++ (((look T e.1).map places).getD []).reverse) else none
    | _ => none
  let missing := (missing.filter fun m => (missing.find? (·.1 = m.1)).map Prod.snd = some m.2).dedup
  let guesses := (List.range ((missing.map (·.2.length)).foldr max 0)).map fun k =>
    missing.map fun m => (m.1, term (fun _ => none) (m.2.getD k (.lit 0)))
  (([] :: guesses).find? fun seeds => Agrees T T' (U ++ seeds)).map fun seeds =>
    { F with cells := F.cells ++ (parts seeds).map (readStored [plain]) }

/-- The table with loads, in which the first cells of a state are steps like the others. -/
def started (ways : List Way) (T : Cells) : Cells :=
  let U := fold T
  let F : Form := ⟨[], (parts U).map (readStored ways)⟩
  if Agrees T U F.tells then ((widen (seeded T U))^[2] F).tells else U

/-! ### A state that no buffer stores -/

/-- These trees and all that is in them, level by level and each once on a level. -/
def subterms : ℕ → List Tree → List Tree
  | 0, l => l
  | n + 1, l => if l = [] then [] else
      l ++ subterms n (l.flatMap fun | .apply _ groups => groups.flatten | _ => []).dedup

/-- What is around `v` in `u`. -/
def context (u v : Tree) : List ℤ := (term (fun _ => none) (put (fun t => if t = v then some (.apply .maximum []) else none) u)).kind

/-- The values from `u` down, each with `around` around the next. `terms` are those to take them from, each with its size, and
each value is smaller than the last by `step`. -/
def descend (terms : List (Tree × ℕ)) (around : List ℤ) (step : ℕ) : ℕ → Tree × ℕ → List Tree
  | 0, u => [u.1]
  | n + 1, u => match terms.find? fun v => v.2 + step = u.2 ∧ v.1 ∈ places u.1 ∧ context u.1 v.1 = around with
    | some v => u.1 :: descend terms around step n v
    | none => [u.1]

/-- The values of a state that is only inside the cells of `U`, in the buffer `b`: in each cell the chain of two steps or more
that starts with the smallest value, and of these the longest, so the one with the shortest step. A chain that is inside a
longer one is part of that. The values start at cell 1, since cell 0 is for the seed. -/
def chains (U : Cells) (b : Buffer) : Cells :=
  let longest (e : Cell × Tree) : List Tree :=
    let terms := (subterms e.2.code.length [e.2]).dedup.map fun t => (t, (places t).length)
    let values := terms.filter (works ·.1)
    let all := values.flatMap fun u => values.flatMap fun v =>
      if v.2 < u.2 ∧ (∃ w ∈ terms, w.2 + (u.2 - v.2) = v.2) ∧ v.1 ∈ places u.1 then
        [descend terms (context u.1 v.1) (u.2 - v.2) terms.length u] else []
    (sortBy (fun l => [((l.getLastD (.lit 0)).code.length : ℤ), -(l.length : ℤ)]) (all.filter (3 ≤ ·.length))).headD []
  let found := (sortBy (fun p => [-(p.2.length : ℤ)]) (U.map fun e => (e.1.place, longest e))).flatMap fun p =>
    p.2.dropLast.reverse.mapIdx fun k t => ((⟨b, (k + 1) :: p.1⟩ : Cell), term (fun _ => none) t)
  let found := found.filter fun e => (found.find? (·.2 = e.2)).map Prod.fst = some e.1
  let kept := coordinates (found.map (·.1.place.tail))
  found.map fun e => (⟨b, e.1.place.headD 0 :: kept.map (e.1.place.tail.getD · 0)⟩, e.2)

/-! ### Steps from 0 -/

/-- The cells of states, each with a load in it from which the way along loads leads back to its buffer. -/
def turns (U : Cells) : List (Cell × Cell) :=
  let edges := (U.flatMap fun e => (loadsIn U e.2).map (e.1, ·)).dedup
  let next (bs : List Buffer) : List Buffer := (bs ++ (edges.filter (·.1.buffer ∈ bs)).map (·.2.buffer)).dedup
  let ahead := (edges.map (·.2.buffer)).dedup.map fun b => (b, next^[edges.length] [b])
  edges.filter fun e => ahead.any fun a => a.1 = e.2.buffer ∧ e.1.buffer ∈ a.2

/-- The names that are computed from themselves, as cells like the others. -/
def withTurning (ways : List Way) (U : Cells) : Cells :=
  let N := naming ways U
  let all := N.named.flatten ++ N.cells
  let (own, others) := N.named.partition fun C => (turns all).any fun e => C.any (·.1 = e.1)
  if own = [] then U else writeOut others.flatten N.named.length (own.flatten ++ N.cells)

/-- How far each buffer of a state is moved, so that its first step is step 0. The steps are along the coordinates in which
a cell and one that it loads are not alike. -/
def moves (U : Cells) : List (Buffer × List ℤ) :=
  let turns := turns U
  (turns.map (·.1.buffer)).dedup.map fun b =>
    let rank := ((turns.find? (·.1.buffer = b)).map (·.1.place.length)).getD 0
    (b, (List.range rank).map fun i =>
    if turns.any fun e => e.1.place.getD i 0 ≠ e.2.place.getD i 0 then
      (((turns.filter (·.1.buffer = b)).map (·.1.place.getD i 0)).min?).getD 0 else 0)

/-- The table with its buffers moved, forward for `way = 1` and back for `-1`. -/
def move (moved : List (Buffer × List ℤ)) (way : ℤ) (U : Cells) : Cells :=
  let to_ (c : Cell) : Cell :=
    let by_ := ((moved.find? (·.1 = c.buffer)).map Prod.snd).getD []
    ⟨c.buffer, c.place.mapIdx fun i p => p + way * by_.getD i 0⟩
  sortBy (fun e => (e.1.buffer : ℤ) :: e.1.place) <| U.map fun e =>
    (to_ e.1, term (fun _ => none) (put (fun | .cell b place => some (.cell b (to_ ⟨b, place⟩).place) | _ => none) e.2))

/-! ### The description and its reader -/

/-- Nests that may load what they store. `moved` says which cell of its buffer the cell 0 of each state is, and `seeds` what
the kernel does not store: the seeds, and values that only the steps read. A seed below 0 or past the last cell of
a kernel's buffer has no cell there: the first step reads it where the others read the cell of the step before. -/
structure Folded where
  moved : List (Buffer × List ℤ)
  seeds : List Cell
  form : Joined ⊕ Form

/-- The cells with what is stored there, the loads of stored cells as they stand and those of names written out. -/
def Folded.table (D : Folded) : Cells := move D.moved 1 (D.form.elim (·.form.tells) Form.says)

def Folded.says (D : Folded) : Cells := (values' D.table).filter (·.1 ∉ D.seeds)

/-- What the term `t` computes where the cells have the values `V`: its own value, and its operation on the values of its
operands. The operands of a sum in it are not merged with those of the sum itself. -/
def computed (V : Cells) (t : Tree) : Tree × Tree := (bare (term (look V) t), match t with
  | .apply h groups => .apply h (groups.map (·.map (term (look V))))
  | t => t)

/-- In the table `U` with the values `V`, no cell computes the value `u` of another cell that computes one: not as a value in
it, and not on the way to one, where all operands of `u` are among its operands. -/
def Apart (U V : Cells) : Prop :=
  ∀ e ∈ U, ∀ p ∈ ((places e.2).filter works).map (computed V), ∀ d ∈ U, works (bare d.2) ∧ d.1 ≠ e.1 →
    ∀ u ∈ look V d.1, p.1 ≠ bare u ∧ ¬ PartOf (bare u) p.2

/-- No cell computes what another one computes, whether the kernel stores them or not. -/
def Folded.Once (D : Folded) : Prop := Apart D.table (values' D.table)

instance (U V : Cells) : Decidable (Apart U V) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, ∀ _ ∈ _, ∀ _ ∈ _, _ → ∀ _ ∈ _, _))
instance (D : Folded) : Decidable D.Once := inferInstanceAs (Decidable (Apart ..))

variable (ways : List Way)

/-- The table with loads that is read, for the cells of a kernel and the `more` cells that it does not store. A seed that is
found and computes something is one more such cell, which others may load. -/
def guessed (T more : Cells) : Cells :=
  let U := started ways (more ++ T)
  let seeds := U.filter fun e => (look (more ++ T) e.1).isNone ∧ works (bare e.2)
  withTurning ways (if seeds = [] then U else started ways (seeds ++ more ++ T))

/-- **The form with states.** Where no stored value is loaded, or the guess is not right, it is the form without. -/
def folded : Reader (Sum.elim Folded.says (Sum.elim (fun J : Joined => J.form.tells) Form.says)) := .first _ fun T =>
  let more := chains (fold T) (1 + (T.flatMap fun e => e.1.buffer :: (places e.2).map fun | .cell b _ => b | _ => 0).foldr max 0)
  let guesses := (if more = [] then [] else [guessed ways T more]) ++ if fold T = T then [] else [guessed ways T []]
  (guesses.flatMap fun U => ((joined ways).read (move (moves U) (-1) U)).toList.flatMap fun F =>
    let D : Folded := ⟨moves U, (U.map Prod.fst).filter fun c => (look T c).isNone, F⟩
    if D.Once then [.inl D] else []) ++ ((joined ways).read T).toList.map .inr

variable {ways} {T : Cells}

/-- **No form is lost.** -/
theorem folded_keeps {F : Joined ⊕ Form} (h : (joined ways).read T = some F) : ((folded ways).read T).isSome := by
  refine List.find?_isSome.2 ⟨.inr F, ?_, decide_eq_true ((joined ways).sound h)⟩
  simp [h]

/-- **One step for each trip.** In a form with states no cell computes what another cell of the kernel holds, whole or on the
way to its own value: it loads that. And its nests are a form of `joined`, so all that is proved of those holds. -/
theorem folded_once {D : Folded} (h : (folded ways).read T = some (.inl D)) :
    D.Once ∧ ∃ U, (joined ways).read U = some D.form := by
  have mem := List.mem_of_find?_eq_some h
  simp only [List.mem_append, List.mem_flatMap, List.mem_map, reduceCtorEq, and_false, exists_false, or_false,
    Option.mem_toList] at mem
  obtain ⟨U, _, F, hF, mem⟩ := mem
  split_ifs at mem with once
  · cases List.mem_singleton.1 mem; exact ⟨once, _, hF⟩
  · cases mem

end NormalForm.Core
