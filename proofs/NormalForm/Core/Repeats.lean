import Batteries.Tactic.OpenPrivate
import NormalForm.Core.HashNests
import NormalForm.Core.NestedNames
import NormalForm.Core.Steps
import NormalForm.Core.Walk

/-!
# Repeated work found by a fingerprint, and a body written from it

A value that a kernel computes at two places has one hash at both, however it is spelled there. So a run on hashes finds what
repeats, and a walk through the two confirms it. What gets a name follows from the values and their uses alone.
-/

namespace NormalForm.Core.Repeats
open Hash Walk
open NormalForm.Statement (term)
open Terms (Meaning)
open private stores stores_entries stores_alike body_values from NormalForm.Core.Walk

-- the order of codes is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

variable {V : Type} [AddCommGroup V] [Module ℚ V]

/-! ### One hash at two places -/

/-- **Repeated work:** two places whose values are equal by the laws. A place is anything that has a value: an operand in one trip, a trip
of a loop, a stored cell. So the three kinds of repeated work are this one with other places. -/
def Repeated {ι : Type} (value : ι → Term) (i j : ι) : Prop := i ≠ j ∧ Equal (value i) (value j)

/-- **Found by the hash.** Two places repeat exactly where they have one hash in every run. So no run misses a repeat. In one run two other
values can have one hash too, by chance. -/
theorem repeats_hash {ι : Type} (value : ι → Term) (i j : ι) : Repeated value i j ↔
    i ≠ j ∧ ∀ (V : Type) [AddCommGroup V] [Module ℚ V] (A : Model V), A.hash (value i) = A.hash (value j) :=
  and_congr_right fun _ => ⟨fun h _ _ _ A => A.one_hash h, fun h => (symbols_exact _ _).1 (h _ symbols)⟩

/-- **A value that a loop repeats** at all its trips stands outside the loop, as `out_of_loop` says. -/
theorem repeats_loop {ι : Type} {U : Finset ι} {x y : ι → Term} {k : ι} (hk : k ∈ U)
    (one : ∀ i ∈ U, ∀ j ∈ U, i ≠ j → Repeated y i j) :
    ∑ i ∈ U, Meaning.mk (.add (x i) (y i)) = ∑ i ∈ U, .mk (x i) + (U.card : ℚ) • .mk (y k) ∧
      ∏ i ∈ U, Meaning.mk (.mul (x i) (y i)) = (∏ i ∈ U, .mk (x i)) * .mk (y k) ^ U.card :=
  out_of_loop fun i hi => (eq_or_ne i k).elim (fun e => e ▸ .refl _) fun e => (one i hi k hk e).2

/-! ### What gets a name

The values are those of the table. Of a sum of three operands the sum of two is none, though a run can compute it on the way. -/

/-- **A value without its multiple.** Of a sum it is the one in which the first operand has the multiple 1, so `x + y` for `2 * x + 2 * y`,
and that operand itself where there is no other. The first operand is found without its multiple, as for the factor of a product. -/
def core (t : Tree) : Tree := if t.isSum then let one := t.scale t.leading⁻¹; one.once?.getD one else t
/-- What an operation reads. A factor taken twice is one operand, but both sides of a quotient count. -/
def operands : Tree → List Tree
  | .cell .. => []
  | .apply _ groups => (groups.flatMap List.dedup).map core
/-- What the table computes, each value once. A load, a number and a multiple are no work. -/
def distinct (T : Cells) : List Tree := (((T.flatMap fun e => places e.2).map core).filter works).dedup
/-- **The uses of values:** by a stored cell, and by each other value once, however often that one is computed. So what stands inside a
repeated value is counted once there, as it is where the largest are named first. -/
def uses (T : Cells) : List Tree := T.map (core ·.2) ++ (distinct T).flatMap operands
/-- **The rule:** a value with two uses gets a name, and so do all of its kind. No order of the values is in it. A kind is refused where the
cells that its values load do not tell two of them apart. -/
def named (T : Cells) : List Tree :=
  let all := distinct T
  let read := uses T
  all.filter fun t => let like := all.filter (·.kind = t.kind); (∃ s ∈ like, 2 ≤ read.count s) ∧ (like.map Tree.key).Nodup

private theorem mem_places {s : Tree} : ∀ {t : Tree}, s ∈ places t ↔ s = t ∨ ∃ g ∈ t.groups, ∃ u ∈ g, s ∈ places u := by
  have all (g : List Tree) : s ∈ placesAll g ↔ ∃ u ∈ g, s ∈ places u := by
    induction g with
    | nil => simp [placesAll]
    | cons u g ih => rw [placesAll, List.mem_append, ih]; split <;> simp_all; exact fun h => ⟨_, ‹_›, h⟩
  have groups (l : List (List Tree)) : s ∈ placesGroups l ↔ ∃ g ∈ l, ∃ u ∈ g, s ∈ places u := by
    induction l <;> simp_all [placesGroups]
  rintro (_ | ⟨h, l⟩) <;> simp [places, Tree.groups, groups]
private theorem places_spelled {s : Tree} (t : Tree) : Spelled t → s ∈ places t → Spelled s := by
  induction t using Terms.Tree.induct with
  | cell => intro h hs; simp only [places, List.mem_singleton] at hs; exact hs ▸ h
  | apply h gs ih =>
    intro sp hs
    rcases mem_places.1 hs with rfl | ⟨g, hg, u, hu, hs⟩; · exact sp
    exact ih g hg u hu ((Terms.spelled_apply.1 sp).2 g hg u hu) hs
private theorem bare {u : Tree} (h : u.isSum = false) : u.once? = none := by
  rcases u with _ | ⟨_ | _, _⟩ <;> first | rfl | simp [Tree.isSum] at h
private theorem core_spelled {t : Tree} (h : Spelled t) : Spelled (core t) ∧ (core t).once? = none := by
  unfold core
  split_ifs with sum
  · have h := Terms.scale_spelling t.leading⁻¹ ⟨sum, h⟩
    dsimp only
    cases e : (t.scale t.leading⁻¹).once? with
    | none => exact ⟨h.2, e⟩
    | some u =>
      rw [Terms.eq_once e] at h
      exact ⟨(Terms.spelled_of_once h).1, bare (Terms.spelled_of_once h).2⟩
  · exact ⟨h, bare (by simpa using sum)⟩
private theorem same_tree {s t : Tree} (hs : Spelled s ∧ s.once? = none) (ht : Spelled t ∧ t.once? = none)
    (e : Equal (term s) (term t)) : s = t := by
  have := Terms.spell_congr e
  rw [Terms.spell_term s hs.1, Terms.spell_term t ht.1, Tree.asOperand, Tree.asOperand] at this
  split at this <;> split at this
  · exact this
  · exact absurd hs.2 (by simp [this])
  · exact absurd ht.2 (by simp [← this])
  · simpa [Tree.once] using this
private theorem distinct_spelled {T : Cells} (h : ∀ e ∈ T, Spelled e.2) : ∀ s ∈ distinct T, Spelled s := by
  intro s hs
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 (List.mem_filter.1 (List.mem_dedup.1 hs)).1
  obtain ⟨e, he, hp⟩ := List.mem_flatMap.1 hp
  exact (core_spelled (places_spelled _ (h e he) hp)).1
private theorem uses_spelled {T : Cells} (h : ∀ e ∈ T, Spelled e.2) : ∀ s ∈ uses T, Spelled s ∧ s.once? = none := by
  intro s hs
  rcases List.mem_append.1 hs with hs | hs
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hs; exact core_spelled (h e he)
  · obtain ⟨u, hu, hs⟩ := List.mem_flatMap.1 hs
    have hu := distinct_spelled h u hu
    rcases u with _ | ⟨k, gs⟩; · simp [operands] at hs
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hs
    obtain ⟨g, hg, hv⟩ := List.mem_flatMap.1 hv
    exact core_spelled ((Terms.spelled_apply.1 hu).2 g hg v (List.mem_dedup.1 hv))

/-- **The rule can be asked of hashes.** The uses of a hash are never fewer than those of the value, so no name is missed. They are as many
where no two of these values collide. -/
theorem found_by_hash {T : Cells} (h : ∀ e ∈ T, Spelled e.2) (A : Model V) [DecidableEq V] :
    let hash (t : Tree) := A.hash (term t)
    (∀ s, (uses T).count s ≤ ((uses T).map hash).count (hash s)) ∧
      ((∀ s ∈ uses T, ∀ t ∈ uses T, hash s = hash t → Equal (term s) (term t)) →
        ∀ s ∈ uses T, (uses T).count s = ((uses T).map hash).count (hash s)) := by
  intro hash
  refine ⟨fun s => List.count_le_count_map, fun exact_ s hs => ?_⟩
  rw [List.count, List.count, List.countP_map]
  refine List.countP_congr fun t ht => ?_
  simp only [beq_iff_eq, Function.comp]
  exact ⟨fun e => e ▸ rfl, fun e => same_tree (uses_spelled h t ht) (uses_spelled h s hs) (exact_ t ht s hs e)⟩

/-- **What a name holds is a function of the value.** Two terms that are no number have one core exactly where one is a multiple of the
other, by a number that is not zero. -/
theorem one_core {s t : Term} (hs : (spell s).literal? = none) (ht : (spell t).literal? = none) :
    core (spell s) = core (spell t) ↔ ∃ q : ℚ, q ≠ 0 ∧ Equal s (.mul (.lit q) t) := by
  have a := Terms.spell_spelling s
  have b := Terms.spell_spelling t
  have na := Terms.leading_ne_zero a hs
  have nb := Terms.leading_ne_zero b ht
  constructor
  · intro e
    have e : (spell s).scale (spell s).leading⁻¹ = (spell t).scale (spell t).leading⁻¹ := by
      have a := Terms.scale_spelling (spell s).leading⁻¹ a
      have b := Terms.scale_spelling (spell t).leading⁻¹ b
      simp only [core, (Terms.spell_spelling s).1, (Terms.spell_spelling t).1, ite_true] at e
      generalize (spell s).scale _ = u at a e ⊢
      generalize (spell t).scale _ = v at b e ⊢
      cases hu : u.once? <;> cases hv : v.once? <;> simp only [hu, hv, Option.getD_none, Option.getD_some] at e
      · exact e
      · rw [Terms.eq_once hv] at b; exact absurd a.1 (by simp [e, (Terms.spelled_of_once b).2])
      · rw [Terms.eq_once hu] at a; exact absurd b.1 (by simp [← e, (Terms.spelled_of_once a).2])
      · rw [Terms.eq_once hu, Terms.eq_once hv, e]
    refine ⟨(spell s).leading * (spell t).leading⁻¹, by simp [na, nb], Meaning.mk_eq.1 ?_⟩
    have := congrArg ((spell s).leading • Terms.meaning ·) e
    simp only [Terms.meaning_scale _ a, Terms.meaning_scale _ b, Terms.meaning_spell, smul_smul, mul_inv_cancel₀ na, one_smul] at this
    exact this
  · rintro ⟨q, hq, e⟩
    have e : spell s = (spell t).scale q := (Terms.spell_congr e).trans (Terms.lit_mul q _)
    have : (spell s).scale (spell s).leading⁻¹ = (spell t).scale (spell t).leading⁻¹ := by
      rw [e, Terms.leading_scale b ht hq, Terms.scale_scale _ _ b, mul_inv_rev, mul_assoc, inv_mul_cancel₀ hq, mul_one]
    simp only [core, a.1, b.1, ite_true, this]

/-- **And hashes can ask it.** One value is `q` times another exactly where its hash is so in every run. So divide each hash by a number
`lead` that is read off it and goes with its multiples, as its first number that is not zero: then two hashes are one exactly where one is
a multiple of the other. -/
theorem multiples_hash (q : ℚ) (s t : Term) :
    (Equal s (.mul (.lit q) t) ↔ ∀ (V : Type) [AddCommGroup V] [Module ℚ V] (A : Model V), A.hash s = q • A.hash t) ∧
      ∀ {lead : V → ℚ} (_ : ∀ (q : ℚ) v, lead (q • v) = q * lead v) {v w : V}, lead v ≠ 0 → lead w ≠ 0 →
        ((lead v)⁻¹ • v = (lead w)⁻¹ • w ↔ ∃ q : ℚ, q ≠ 0 ∧ v = q • w) := by
  have times {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) : A.hash (.mul (.lit q) t) = q • A.hash t := by
    simp only [Model.hash, Model.eval, A.times_scale, A.times_one]
  refine ⟨⟨fun h _ _ _ A => (A.one_hash h).trans (times A), fun h => (symbols_exact _ _).1 ((h _ symbols).trans (times symbols).symm)⟩,
    fun {lead} goes {v w} hv hw => ⟨fun e => ⟨lead v * (lead w)⁻¹, by simp [hv, hw], ?_⟩, ?_⟩⟩
  · rw [mul_smul, ← e, smul_smul, mul_inv_cancel₀ hv, one_smul]
  · rintro ⟨q, hq, rfl⟩
    rw [goes, smul_smul, mul_inv_rev, mul_assoc, inv_mul_cancel₀ hq, mul_one]

/-! ### The writer -/

/-- **The one order of every set:** by fingerprint, `mark`, and where two are one by what is written, `code`. Two members with one fingerprint
need not be one, so the second comparison stays behind the first. -/
def ordered {α : Type} (mark : α → ℤ) (code : α → List ℤ) : List α → List α := sortBy fun a => mark a :: code a

/-- A value that gets a name is a load of its cell, a sum with its multiple. -/
def asLoad (N : Tree → Bool) (cell : Tree → Cell) (t : Tree) : Option Tree :=
  let load : Tree := .cell (cell (core t)).buffer (cell (core t)).place
  if N (core t) then some (if t.isSum then .apply (.sum [t.leading] 0) [[load]] else load) else none
/-- What a name holds: its operation, with the operands that have names as loads. -/
def inside (f : Tree → Option Tree) : Tree → Tree
  | .cell b p => .cell b p
  | .apply h groups => .apply h (putGroups f groups)
/-- The level of a kind: 0 where it reads no other one, and else one more than the highest that it reads. No chain is longer than `fuel`. -/
def depth (reads : List ℤ → List (List ℤ)) : (fuel : ℕ) → List ℤ → ℕ
  | 0, _ => 0
  | fuel + 1, k => ((reads k).map fun l => depth reads fuel l + 1).foldr max 0
/-- **The names in their order.** A kind stands on the first level behind all that it reads, so a name is ahead of its uses. The kinds of one
level are a set, in the one order. `mark` is the fingerprint of the values of a kind. -/
def inLevels (mark : List Tree → ℤ) (named : List Tree) : List (List ℤ) :=
  let all := (named.map Tree.kind).dedup
  let holds (k : List ℤ) := named.filter (·.kind = k)
  let reads (k : List ℤ) := all.filter fun l => l ≠ k ∧ ∃ t ∈ holds k, ∃ s ∈ places t, core s ∈ named ∧ (core s).kind = l
  let level := depth reads all.length
  (List.range (all.length + 1)).flatMap fun n => ordered (fun k => mark (holds k)) id (all.filter (level · = n))
/-- No name is dropped by the levels, and none stands there twice. -/
theorem all_named (mark : List Tree → ℤ) (named : List Tree) : (inLevels mark named).Perm (named.map Tree.kind).dedup := by
  have low (reads : List ℤ → List (List ℤ)) : ∀ fuel k, depth reads fuel k ≤ fuel := by
    intro fuel
    induction fuel with
    | zero => exact fun _ => le_rfl
    | succ fuel ih =>
      intro k; rw [depth]
      generalize reads k = l
      induction l with
      | nil => simp
      | cons a l h => simpa using ⟨ih a, h⟩
  unfold inLevels
  dsimp only
  refine (List.Perm.flatMap_left _ fun n _ => Terms.sortBy_perm _ _).trans (List.perm_iff_count.2 fun a => ?_)
  rw [List.count_flatMap]
  generalize (named.map Tree.kind).dedup = all
  generalize hf : depth _ all.length = f
  have hn : f a ∈ List.range (all.length + 1) := by simpa [← hf, Nat.lt_succ_iff] using low _ _ a
  rw [List.sum_map_eq_nsmul_single (f a) _ fun n ne _ => ?_, List.count_eq_one_of_mem List.nodup_range hn, one_smul]
  · simp [List.count_filter]
  · exact List.count_eq_zero.2 fun h => ne (by simpa [eq_comm] using (List.mem_filter.1 h).2)
/-- **The table with names.** It takes no text of a body and no order of statements. Each kind has one buffer, in the order of `inLevels`. The
coordinates are those that tell its values apart, as in `NestedNames`. -/
def write (mark : List Tree → ℤ) (T : Cells) : NormalForm.Core.Names :=
  let named := named T
  let kinds := inLevels mark named
  let first := 1 + (T.flatMap fun e => e.1.buffer :: (places e.2).map fun | .cell b _ => b | _ => 0).foldr max 0
  let kept := kinds.map fun k => coordinates ((named.filter (·.kind = k)).map Tree.key)
  let cell (t : Tree) : Cell := let n := kinds.idxOf t.kind; ⟨first + n, (kept.getD n []).map (t.key.getD · 0)⟩
  let load := asLoad (· ∈ named) cell
  ⟨kinds.map fun k => (named.filter (·.kind = k)).map fun t => (cell t, inside load t), T.map fun e => (e.1, put load e.2), []⟩
/-- **The body:** its nests, or those without names where these do not say the table. This check is `checked` with symbols for numbers. -/
def body (mark : List Tree → ℤ) (ways : List Way) (T : Cells) : NormalForm.Core.Form :=
  let F := (write mark T).form ways
  if F.says.map (fun e => (e.1, spell (term e.2))) = T then F else ⟨[], (parts T).map (readStored ways)⟩
/-- All nests of a body, as the graph that is walked. -/
def nestsOf (F : NormalForm.Core.Form) : Node := graph (F.names ++ F.cells)

/-- **The check that holds the writer.** Where each cell has one hash in what a body says and in the table of the kernel, the two are one
table by the laws, unless two of their values collide. So a writer may guess. But a run is blind to what it proposed itself: put a value
`g a` for `a` in any text `t`, because the two have one hash under these numbers and at this trip (`hash`), and `t` keeps its hash. So the
check takes other numbers and other trips. -/
theorem checked (A : Model V) :
    (∀ {S T : Cells}, (∀ s ∈ S, ∀ t ∈ T, A.hash (term s.2) = A.hash (term t.2) → Equal (term s.2) (term t.2)) →
      S.map (fun e => (e.1, A.hash (term e.2))) = T.map (fun e => (e.1, A.hash (term e.2))) →
        S.map (fun e => (e.1, spell (term e.2))) = T.map fun e => (e.1, spell (term e.2))) ∧
    ∀ {α : Type} (hash : α → V) (g : α → α) (t : Expr α), (∀ a, hash (g a) = hash a) → A.eval hash (Hash.map g t) = A.eval hash t := by
  refine ⟨fun {S} => ?_, fun hash g t h => by induction t <;> simp only [Hash.map, fill, Model.eval, *]⟩
  induction S with
  | nil => intro T _ e; cases T <;> simp_all
  | cons s S ih =>
    rintro (_ | ⟨t, T⟩) no e
    · simp at e
    · simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at e ⊢
      exact ⟨⟨e.1.1, Terms.spell_congr (no s (by simp) t (by simp) e.1.2)⟩,
        ih (fun s h t h' => no s (by simp [h]) t (by simp [h'])) e.2⟩

/-! ### One body, read twice -/

/-- No operand has the multiple zero. -/
inductive Whole : Node → Prop
  | cell (b p) : Whole (.cell b p)
  | many {q r s} : q ≠ 0 → Whole s → Whole (.many q r s)
  | apply {op c l} : (∀ s ∈ l, Whole s) → Whole (.apply op c l)
private theorem alike_self {s : Node} (h : Whole s) : Alike id 1 s s := by
  induction h with
  | cell b p => exact .cell b p
  | @many q r s ne _ ih => simpa [ne] using Alike.many (q := q) (r := r) ne ih
  | @apply op c l _ ih =>
    have := Alike.apply (g := id) (op := op) (c := c) (d := c) (r := 1) (l := l) (l.map fun s => (1, s, s)) (by simpa using ih)
      (by cases op <;> cases l <;> simp [ratio, Function.comp_def]) (by simpa [Function.comp_def] using Fits.refl l)
    simpa [Function.comp_def] using this

/-- **A body is found the same as itself,** with every name as it is, whatever guides the walk. It needs no law. The walk says no
where an operand has the multiple zero, so there is none in it. -/
theorem found_itself {s : Node} (h : Whole s) {near : Node → Node → Bool} (yes : ∀ r s t, Alike id r s t → near s t) :
    ∃ m : Walk.Names, (m, 1) ∈ walk near s s [] ∧ m.Of id :=
  walk_complete Function.injective_id yes (alike_self h) [] (by simp [Names.Of])

/-! ### The walk confirms, and gives the arguments -/

/-- **One subroutine.** A yes for two values, from any names that are matched already, says that the first with its buffers renamed is the
second at every trip. The renaming is the list of arguments. With the names as they are the two are one value, so one can be a load
of the other. The last part is what a table holds. -/
theorem call_right {n : ℕ} {near : Node → Node → Bool} {b c : Body n} {m₀ m : Walk.Names} (found : (m, 1) ∈ walk near (ofBody b) (ofBody c) m₀)
    {g : Buffer → Buffer} (of : m.Of g) (x : Trip n) :
    (∀ A : Model V, (Hash.seeded A g).hash (term (b.at x)) = A.hash (term (c.at x))) ∧
      spell (Hash.map (fun l => ⟨g l.buffer, l.place⟩) (term (b.at x))) = spell (term (c.at x)) := by
  have al := (walk_sound _ _ _ _ found).2.2 g of
  have all {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) : (Hash.seeded A g).hash (term (b.at x)) = A.hash (term (c.at x)) := by
    simpa [body_values] using alike_gives A never Text.trips (fun _ _ _ => rfl) (fun _ => rfl) al ⟨n, x⟩
  refine ⟨all, Terms.spell_congr ((symbols_exact _ _).1 (.trans ?_ (all symbols)))⟩
  generalize term (b.at x) = t
  unfold Model.hash; induction t <;> simp_all [Hash.map, fill, Model.eval, Hash.seeded]

/-- **The fingerprint that proposes it** reads no name of a buffer: then two such values have one, on whatever trips are kept. -/
theorem proposed {n : ℕ} {b c : Body n} {g : Buffer → Buffer} (al : Alike g 1 (ofBody b) (ofBody c)) (A : Model V)
    {ask : Bool → Compare → V → V → Bool} (even : Fair ask) (trips : Text → Point → List Point) (here : ∀ x, trips .here x = [x])
    (nameless : ∀ b c p, A.load ⟨b, p⟩ = A.load ⟨c, p⟩) (x : Point) :
    (gives A ask trips (ofBody b) x).Perm (gives A ask trips (ofBody c) x) := by
  have : Hash.seeded A g = A := by unfold Hash.seeded; congr; exact funext fun c => nameless _ _ _
  simpa [this] using alike_gives A ask trips even here al x

/-! ### The trips that are kept -/

/-- **The first two trips stand for the loop,** where each index is a whole-number sum: two loads that read one cell there read one at every
trip. An index moved by a trip is such a sum too, so this also says whether a value repeats from one trip to the next. -/
theorem ends_stand {n : ℕ} (N : Nest n) (full : Full N) {f g : List (Sum n)} (len : f.length = g.length)
    (same : ∀ x ∈ firstTrips 2 N, f.map (·.at x) = g.map (·.at x)) : ∀ x ∈ N.trips, f.map (·.at x) = g.map (·.at x) := fun x hx =>
  List.ext_getElem (by simpa) fun i hi hi' => by
    simp only [List.length_map] at hi hi'
    simpa using two_trips N full f[i] g[i] (fun y hy => by simpa [hi, hi'] using congrArg (·[i]?) (same y hy)) x hx

end NormalForm.Core.Repeats
