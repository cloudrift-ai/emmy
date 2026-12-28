import NormalForm.Core.NestedNames
import NormalForm.ShareLevels

/-!
# Nests that share their loops

Nests of the form with names that have the same loop on one level are here under one loop, by the rule of `ShareLevels`. Four
steps make the guess, and none is trusted: what comes out is checked against the table. A nest takes in the cells beside it
where its description is right there too. A name is laid out by what it loads. A reduction is a statement, and shares a loop
like any other. The levels say which nests share, and in which order the statements stand.
-/

namespace NormalForm.Core

/-! ### What a form says, each operation in its one spelling -/

mutual
/-- The term of a tree. A load of a name says what `held` has, and a sum of one operand is that operand. -/
def term (held : Cell → Option Tree) : Tree → Tree
  | .cell b place => (held ⟨b, place⟩).getD (.once (.cell b place))
  | .apply h groups => match h, termGroups held groups with
    | .sum cs c, gs =>
      let parts := (cs.zip gs).flatMap fun (q, g) => g.map fun t : Tree => (t.scale q).asSum
      .ofSum (parts.flatMap Prod.fst) (c + (parts.map Prod.snd).sum)
    | .product, gs => gs.flatten.foldl .mul (.lit 1)
    | .maximum, gs => .maximum (gs.flatten.flatMap Tree.asMaximum)
    | .divide, [[s], [t]] => s.divide t
    | .call f, [[t]] => t.function f
    | h, gs => .apply h gs
def termGroups (held : Cell → Option Tree) : List (List Tree) → List (List Tree)
  | [] => []
  | g :: rest => termAll held g :: termGroups held rest
def termAll (held : Cell → Option Tree) : List Tree → List Tree
  | [] => []
  | t :: rest => term held t :: termAll held rest
end

/-- The table of a form: its names one after the other, and then its cells. -/
def Form.tells (F : Form) : Cells :=
  let terms (held T : Cells) : Cells := T.map fun e => (e.1, term (fun c => (held.find? (·.1 = c)).map Prod.snd) e.2)
  terms (F.names.foldl (fun held N => held ++ terms held N.entries) []) (said F.cells)

/-! ### A nest takes in the cells beside it -/

def Stored.places (N : Stored) : List (List ℤ) := N.entries.map (·.1.place)

/-- The nest with more cells, its body as it is. Only the ranges are read again. -/
def Stored.wider (N : Stored) (more : List (List ℤ)) : Stored :=
  if N.extra = 0 then { N with nest := readEnds 2 N.loops (N.nest.list ++ more.map (Trip.of N.loops)).toFinset } else N

/-- The nests of names with all cells that are loaded, and without those of which none is. A cell that no nest of its name
has goes to the first one. -/
def cover (names cells : List Stored) : List Stored :=
  names.foldr (fun N kept =>
    let same := names.filter (·.buffer = N.buffer)
    let need := ((kept ++ cells).flatMap Stored.entries).flatMap fun e => (NormalForm.Core.places e.2).filterMap fun
      | .cell c place => if c = N.buffer ∧ (place ∈ N.places ∨ (same.head?.map Stored.places = some N.places ∧
          ∀ M ∈ same, place ∉ M.places)) then some place else none
      | _ => none
    if need = [] then kept else N.wider need :: kept) []

/-- **A nest goes where another one of its buffer is right at all its cells.** Where several are, it goes to the one that starts
first. A cell never leaves a nest that stays. `right` has the form as it is taken, where it is right. -/
def widen (right : Form → Option Form) (F : Form) : Form :=
  (F.names ++ F.cells : List Stored).foldl (fun F N =>
    let nests : List Stored := sortBy (·.places.headD []) ((F.names ++ F.cells).filter (·.buffer = N.buffer))
    -- the nest as it is now: it may have taken in others
    let own : List (List ℤ) := ((nests.find? fun M => N.places.headD [] ∈ M.places).map Stored.places).getD []
    (nests.findSome? fun M : Stored =>
      let join (Ns : List Stored) : List Stored := (Ns.filter fun L => L.buffer ≠ N.buffer ∨ L.places ≠ own).map fun L =>
        if L.buffer = N.buffer ∧ L.places = M.places then M.wider own else L
      let G : Form := ⟨cover (join F.names) (join F.cells), join F.cells⟩
      if M.places ≠ own then right G else none).getD F) F

/-! ### The order of the coordinates of a name -/

def Sum.moves : {n : ℕ} → Sum n → ℕ → Bool
  | 0, _, _ => false
  | n + 1, (e, c), i => if i = n then c ≠ 0 else e.moves i

mutual
/-- The indices of all loads. -/
def Body.loads : {n : ℕ} → Body n → List (List (ℕ → Bool))
  | _, .cell _ place => [place.map (·.sum.moves)]
  | _, .apply _ groups => groups.loads
def Groups.loads : {n : ℕ} → Groups n → List (List (ℕ → Bool))
  | _, .none => []
  | _, .more first rest => first.loads ++ rest.loads
def Loops.loads : {n : ℕ} → Loops n → List (List (ℕ → Bool))
  | _, .one b => b.loads
  | _, .loop _ l => l.loads
end

variable (ways : List Way)

/-- A form with the coordinates of the name `b` in the order of the innermost place that each has in a load of that name's
nests. Where two have the same place, their order stays. -/
def layOut (b : Buffer) (N : Names) : Names :=
  let own := (N.named.filter (·.any (·.1.buffer = b))).flatMap fun T => (parts T).map (readStored ways)
  let place (i : ℕ) : ℕ := (own.flatMap fun M => M.body.loads.map fun p =>
    if p.any (· (i + M.extra)) then p.findIdx (· (i + M.extra)) else 0).foldr max 0
  let order := sortBy (fun i => [(place i : ℤ)]) (List.range ((own.head?.map fun M => M.loops - M.extra).getD 0))
  let moved (c : Cell) : Cell := if c.buffer = b then ⟨b, order.map (c.place.getD · 0)⟩ else c
  let cut (T : Cells) : Cells := T.map fun e => (moved e.1, put (fun
    | .cell c p => if c = b then some (.cell b (moved ⟨b, p⟩).place) else none
    | _ => none) e.2)
  ⟨N.named.map cut, cut N.cells, N.refused⟩

/-- All names, those ahead of their uses first. -/
def laidOut (F : Form) : Form :=
  let names := (F.names.map (·.buffer)).dedup
  (names.foldl (fun N b => layOut ways b N)
    ⟨names.map fun b => (F.names.filter (·.buffer = b)).flatMap Stored.entries, said F.cells, []⟩).form ways

/-! ### A reduction is a statement -/

def Ends.more {n : ℕ} (E : Ends n) (count : Clamp n) : Ends (n + 1) := (E, (Sum.ofCode n [] : Sum n), count)

/-- The loop loopIndices. -/
def loopIndices : (n : ℕ) → List (Sum n)
  | 0 => []
  | n + 1 => (loopIndices n).map (·, 0) ++ [(Sum.ofCode n [], 1)]

/-- The loops of the reduction that a body is, where it is one and nothing else. -/
def Body.fold? {n : ℕ} : Body n → Option (Head × Clamp n × Loops (n + 1))
  | .apply (.sum [q] c) (.more (.loop count l) .none) => if q = 1 ∧ c = 0 then some (.sum [1] 0, count, l) else none
  | .apply (.sum ..) _ => none
  | .apply h (.more (.loop count l) .none) => some (h, count, l)
  | _ => none

mutual
/-- The body with a load for each reduction in it. The state has the nests so far, and the
buffers from `free` on are those of reductions. A loop over an operand that does not
move with it, as in a square, stays. -/
def Body.outline (free : Buffer) {n : ℕ} (E : Ends n) : Body n → StateM (List Stored) (Body n)
  | .cell b place => pure (.cell b place)
  | .apply h groups => return .apply h (← groups.outline free E h)
def Groups.outline (free : Buffer) {n : ℕ} (E : Ends n) (h : Head) : Groups n → StateM (List Stored) (Groups n)
  | .none => pure .none
  | .more (.one b) rest => return .more (.one (← b.outline free E)) (← rest.outline free E h)
  | .more (.loop count l) rest => do
    if ¬ l.loads.any (·.any (· n)) then return .more (.loop count l) (← rest.outline free E h)
    let l ← l.outline free (E.more count)
    let nests ← get
    let new : Stored := ⟨free + nests.length, 0, n, E,
      .apply (match h with | .sum .. => .sum [1] 0 | h => h) (.more (.loop count l) .none)⟩
    let same := nests.find? fun N => free ≤ N.buffer ∧ N.entries.map (fun e => (e.1.place, e.2)) = new.entries.map fun e => (e.1.place, e.2)
    if same.isNone then set (nests ++ [new])
    return .more (.one (.cell (same.getD new).buffer ((loopIndices n).map (↑)))) (← rest.outline free E h)
def Loops.outline (free : Buffer) {n : ℕ} (E : Ends n) : Loops n → StateM (List Stored) (Loops n)
  | .one b => return .one (← b.outline free E)
  | .loop count l => return .loop count (← l.outline free (E.more count))
end

/-- Each reduction in a nest of its own, ahead of its uses. -/
def Form.outline (F : Form) : Form :=
  let free := 1 + ((F.names ++ F.cells).map (·.buffer)).foldr max 0
  let apart (nests : List Stored) (N : Stored) : List Stored :=
    let (body, nests) := (match N.body.fold? with
      | some (h, count, l) => return .apply h (.more (.loop count (← l.outline free (N.nest.more count))) .none)
      | none => N.body.outline free N.nest : StateM (List Stored) (Body N.loops)).run nests
    nests ++ [{ N with body }]
  let nests := (F.names ++ F.cells).foldl apart []
  let isCell (N : Stored) : Bool := F.cells.any (·.buffer = N.buffer)
  ⟨nests.filter (¬ isCell ·), nests.filter isCell⟩

/-! ### Loops and loads, as the level rule reads them -/

def Loops.whole {n : ℕ} (E : Ends n) : Loops n → Σ m, Ends m × Body m
  | .one b => ⟨n, E, b⟩
  | .loop count l => l.whole (E.more count)

/-- All loops of a statement, those of a reduction too, and what it computes inside them. -/
def Stored.whole (N : Stored) : Σ m, Ends m × Body m := match N.body.fold? with
  | some (_, count, l) => l.whole (N.nest.more count)
  | none => ⟨_, N.nest, N.body⟩

/-- A loop is its two ends. Two loops at one depth are the same where these are. -/
abbrev Key := List (List ℤ)

def Ends.keys : {n : ℕ} → Ends n → List Key
  | 0, _ => []
  | _ + 1, (outer, s, t) => outer.keys ++ [(code s) ++ (code t)]
where code {n : ℕ} (c : Clamp n) : Key := [(c.low.map Sum.code).getD [], c.sum.code, (c.high.map Sum.code).getD []]

/-- The nests by their numbers. A load is there for each way in which a trip of the writer at that cell lies to the trip of
the reader. A reduction writes its cell at every trip, so a reader in the same loop is met by later ones. -/
def nestsOf (Ns : List Stored) : Nests Key ℕ :=
  let keys := Ns.map (·.whole.2.1.keys)
  let writes := Ns.zipIdx.flatMap fun (N, a) => N.whole.2.1.list.map fun x =>
    ((⟨N.buffer, (x.list.take N.loops).drop N.extra⟩ : Cell), a, x.list)
  { loops := fun a => keys.getD a []
    loads := (Ns.zipIdx.flatMap fun (N, a) => N.whole.2.1.list.flatMap fun x =>
      (NormalForm.Core.places (N.whole.2.2.at x)).flatMap fun
        | .cell b place => (writes.filter (·.1 = ⟨b, place⟩)).map fun w => (a, w.2.1, List.zipWith compare w.2.2 x.list)
        | _ => []).dedup.map fun l => ⟨l.1, l.2.1, l.2.2⟩ }

instance {K : Nests Key ℕ} {d a b} : Decidable (K.SameLoop d a b) := inferInstanceAs (Decidable (_ ∧ _))
instance {K : Nests Key ℕ} {level d a b} : Decidable (K.Together level d a b) := Nat.decidableBallLT _ _
instance {l : Load ℕ} {d} : Decidable (l.Same d) := Nat.decidableBallLT _ _

/-- The loads that count inside `d` shared loops, each with what it raises the level by. -/
def rises (K : Nests Key ℕ) (level : ℕ → ℕ → ℕ) (d : ℕ) : List (ℕ × ℕ × ℕ) :=
  (K.loads.filter fun l => K.Together level d l.reader l.writer ∧ l.Same d).map fun l =>
    (l.reader, l.writer, if l.trip.getD d .eq = .gt ∨ ¬ K.SameLoop d l.reader l.writer then 1 else 0)

/-- The levels of `n` nests from 0 up, raised `n` times where a load asks for it. -/
def climb (n : ℕ) (loads : List (ℕ × ℕ × ℕ)) : List ℕ :=
  (fun now : List ℕ => (List.range n).map fun a =>
    ((loads.filter (·.1 = a)).map fun l => now.getD l.2.1 0 + l.2.2).foldr max 0)^[n] []

/-! ### The description and its reader -/

/-- The nests, and the level of each at each depth. -/
structure Joined where
  form : Form
  rows : List (List ℕ)

namespace Joined

variable (J : Joined)

def all : List Stored := J.form.names ++ J.form.cells
def level (d a : ℕ) : ℕ := (J.rows.getD d []).getD a 0
def nests : Nests Key ℕ := nestsOf J.all

/-- A store with its loops, put into a body: into the loop with its key where there is one, and else behind all. -/
def insert {κ α : Type} [DecidableEq κ] (a : α) : List κ → NormalForm.Body κ α → NormalForm.Body κ α
  | [], F => F.then_ (.store a .done)
  | k :: ks, .done => .loop k (insert a ks .done) .done
  | k :: ks, .store b rest => .store b (insert a (k :: ks) rest)
  | k :: ks, .loop l inside rest =>
    if k = l then .loop l (insert a ks inside) rest else .loop l inside (insert a (k :: ks) rest)

/-- **The shared body.** Its stores are the numbers of the nests. Statements stand by their level, and on one level in the
order of the form: a name ahead of its uses, and the cells last. -/
def body : NormalForm.Body (Key × ℕ) ℕ :=
  let K := J.nests
  let levels (a : ℕ) : List ℤ := (List.range ((K.loops a).length + 1)).map fun d => (J.level d a : ℤ)
  (sortBy levels (List.range J.all.length)).foldl (fun F a => insert a (K.path J.level a) F) .done

/-- The levels are those of the rule, and the body has every nest once and shares every loop. -/
def Fits : Prop := let K := J.nests
  (∀ l ∈ K.loads, (K.loops l.reader).length < J.rows.length) ∧
    (∀ d < J.rows.length, let loads := rises K J.level d
      J.rows.getD d [] = climb J.all.length loads ∧ ∀ l ∈ loads, J.level d l.2.1 + l.2.2 ≤ J.level d l.1) ∧
    J.body.Shared ∧ J.body.nests.Perm ((List.range J.all.length).map fun a => (K.path J.level a, a))

instance : Decidable J.Fits := inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

/-- The nests of a form with their levels, one depth after the other. -/
def of (F : Form) : Joined :=
  let K := nestsOf (F.names ++ F.cells)
  let n := (F.names ++ F.cells).length
  let depth := ((List.range n).map fun a => (K.loops a).length).foldr max 0
  ⟨F, (List.range (depth + 1)).foldl (fun rows d => rows ++ [climb n (rises K (level ⟨F, rows⟩) d)]) []⟩

end Joined

/-- **The form with shared loops.** Where the guess is not right, or has no levels, the form with names stays. -/
def joined : Reader (Sum.elim (fun J : Joined => J.form.tells) Form.says) := .first _ fun T =>
  ((withNames ways).read T).toList.flatMap fun F =>
    let J := Joined.of (laidOut ways (widen (fun G => if G.tells = T then some G else none) F)).outline
    (if J.Fits then [.inl J] else []) ++ [.inr F]

variable {ways} {T : Cells}

/-- **No form is lost.** -/
theorem joined_keeps {F : Form} (h : (withNames ways).read T = some F) : ((joined ways).read T).isSome := by
  refine List.find?_isSome.2 ⟨.inr F, ?_, decide_eq_true ((withNames ways).sound h)⟩
  simp [h]

/-- Levels that respect the loads are nowhere below those that are climbed to. -/
lemma climb_least {n : ℕ} {loads : List (ℕ × ℕ × ℕ)} {p : ℕ → ℕ} (h : ∀ l ∈ loads, p l.2.1 + l.2.2 ≤ p l.1) (a : ℕ) :
    (climb n loads).getD a 0 ≤ p a := by
  refine Function.Iterate.rec (fun now : List ℕ => ∀ a, now.getD a 0 ≤ p a) (by simp) (fun now below a => ?_) n a
  rcases lt_or_ge a n with lt | ge
  · simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range lt, Option.map_some, Option.getD_some]
    refine List.foldrRecOn _ _ (motive := (· ≤ p a)) (Nat.zero_le _) fun m hm v hv => max_le ?_ hm
    obtain ⟨l, hl, rfl⟩ := List.mem_map.1 hv
    obtain ⟨hl, e⟩ := List.mem_filter.1 hl
    exact of_decide_eq_true e ▸ (Nat.add_le_add_right (below l.2.1) _).trans (h l hl)
  · simp [ge]

/-- To respect the loads is to rise along each as it asks. -/
lemma respects_rises {K : Nests Key ℕ} {level : ℕ → ℕ → ℕ} {d : ℕ} {p : ℕ → ℕ} :
    p ∈ K.At level d ↔ ∀ l ∈ rises K level d, p l.2.1 + l.2.2 ≤ p l.1 := by
  simp only [rises, List.forall_mem_map, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨le, lt⟩ l ⟨hl, t, s⟩
    split_ifs with no
    · exact lt _ _ ⟨t, l, hl, rfl, rfl, s, no⟩
    · exact le _ _ ⟨t, l, hl, rfl, rfl, s⟩
  · refine fun h => ⟨?_, ?_⟩
    · rintro _ _ ⟨t, l, hl, rfl, rfl, s⟩
      exact le_of_add_le_left (h l ⟨hl, t, s⟩)
    · rintro _ _ ⟨t, l, hl, rfl, rfl, s, no⟩
      have := h l ⟨hl, t, s⟩
      rwa [ite_eq_left no] at this

/-- **What is returned follows the level rule.** Its levels are the least that respect the loads. So every load is behind its
store: in an earlier statement, or at an earlier trip of a loop that both share. And the body has each nest once, and no two
loops with one key and one level in the same body. -/
theorem joined_by_rule {J : Joined} (h : (joined ways).read T = some (.inl J)) :
    J.nests.Rule J.level ∧
      (∀ l ∈ J.nests.loads, ∃ d, J.nests.Together J.level d l.reader l.writer ∧ l.Same d ∧
        (J.level d l.writer < J.level d l.reader ∨
          J.nests.Together J.level (d + 1) l.reader l.writer ∧ l.trip.getD d .eq = .lt)) ∧
      J.body.Shared ∧ J.body.nests.Perm ((List.range J.all.length).map fun a => (J.nests.path J.level a, a)) := by
  obtain ⟨short, levels, shared, whole⟩ : J.Fits := by
    have mem := List.mem_of_find?_eq_some h
    simp only [List.mem_flatMap, List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at mem
    obtain ⟨F, _, mem⟩ := mem
    split_ifs at mem with fits
    · cases List.mem_singleton.1 mem; exact fits
    · cases mem
  have rule : J.nests.Rule J.level := fun d => by
    rcases lt_or_ge d J.rows.length with lt | ge
    · obtain ⟨row, up⟩ := levels d lt
      refine ⟨respects_rises.2 up, fun p hp a => ?_⟩
      rw [Joined.level, row]
      exact climb_least (respects_rises.1 hp) a
    · have none : rises J.nests J.level d = [] := by
        simp only [rises, List.map_eq_nil_iff, List.filter_eq_nil_iff, decide_eq_true_eq, not_and]
        intro l hl t
        have := short l hl
        have := (t (d - 1) (by omega)).1.1
        omega
      exact ⟨respects_rises.2 (by simp [none]), fun p _ a => by simp [Joined.level, ge]⟩
  exact ⟨rule, levels_legal _ _ _ _ fun d => (rule d).1, shared, whole⟩

end NormalForm.Core
