import Mathlib.Data.List.Lex
import Mathlib.Data.List.Perm.Basic
import NormalForm.Index
import NormalForm.Terms

/-!
# Steps 3 to 5. The reductions, the ranges and the nests are fixed

The proofs of steps 3 to 5 of `Statements`.
-/

namespace NormalForm

-- the order of lists is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

/-! ### The list of all operands

`ahead t` is how many operands stand ahead of those of trip `t`. -/

/-- Every position of the list is an operand of some trip. -/
theorem covered {ahead : ℕ → ℕ} (zero : ahead 0 = 0) :
    ∀ {n x : ℕ}, x < ahead n → ∃ t < n, ∃ k < ahead (t + 1) - ahead t, ahead t + k = x
  | 0, x, h => by omega
  | n + 1, x, h => by
    by_cases before : x < ahead n
    · obtain ⟨t, ht, rest⟩ := covered zero before
      exact ⟨t, by omega, rest⟩
    · exact ⟨n, by omega, x - ahead n, by omega, by omega⟩

/-- An operand of a trip is a position of the list. -/
theorem position_lt {ahead : ℕ → ℕ} {n : ℕ} (up : ∀ t < n, ahead t ≤ ahead (t + 1)) {t k : ℕ} (ht : t < n)
    (hk : k < ahead (t + 1) - ahead t) : ahead t + k < ahead n := by
  have : ∀ m ≤ n, t < m → ahead (t + 1) ≤ ahead m := fun m hm h => by
    induction m with
    | zero => omega
    | succ m ih =>
      rcases Nat.lt_succ_iff_lt_or_eq.1 h with h | rfl
      · exact (ih (by omega) h).trans (up m (by omega))
      · exact le_rfl
  have := this n le_rfl ht
  omega

/-- The rows of all the trips as one list `whole`, with how many operands are ahead of each trip. -/
theorem flatten_rows {α : Type} [Inhabited α] (rows : ℕ → List α) : ∃ ahead : ℕ → ℕ, ahead 0 = 0 ∧
    (∀ t, ahead (t + 1) = ahead t + (rows t).length) ∧
    ∀ n, ∃ whole : ℕ → α, ∀ t < n, (List.range (rows t).length).map (fun k => whole (ahead t + k)) = rows t := by
  let ahead (t : ℕ) := ((List.range t).map fun i => (rows i).length).sum
  have step : ∀ t, ahead (t + 1) = ahead t + (rows t).length := fun t => by simp [ahead, List.range_succ]
  refine ⟨ahead, rfl, step, fun n => ?_⟩
  induction n with
  | zero => exact ⟨fun _ => default, by simp⟩
  | succ n ih =>
    obtain ⟨whole, eq⟩ := ih
    refine ⟨fun x => if x < ahead n then whole x else (rows n).getD (x - ahead n) default, fun t ht => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | rfl
    · refine .trans (List.map_congr_left fun k hk => ite_eq_left ?_) (eq t ht)
      exact position_lt (fun t _ => by have := step t; omega) ht (by have := step t; have := List.mem_range.1 hk; omega)
    · exact List.ext_getElem (by simp) fun k _ hk => by simp [hk]

/-- What `Fits` says of `ahead`, as natural numbers. -/
theorem ahead_nat {ahead : Affine} {trips : ℕ} (zero : ahead.at_ 0 = 0)
    (up : ∀ t < trips, ahead.at_ t < ahead.at_ (t + 1)) :
    (∀ t ≤ trips, ((ahead.at_ t).toNat : ℤ) = ahead.at_ t) ∧
      ∀ t < trips, (ahead.at_ t).toNat < (ahead.at_ (t + 1)).toNat := by
  have pos : ∀ t ≤ trips, 0 ≤ ahead.at_ t := fun t ht => by
    induction t with
    | zero => omega
    | succ t ih => have := ih (by omega); have := up t (by omega); omega
  exact ⟨fun t ht => Int.toNat_of_nonneg (pos t ht), fun t ht => by have := pos t ht.le; have := up t ht; omega⟩

/-! ### Two expressions with the same trees are one -/

/-- Two rows of indices that agree at every trip are one. -/
theorem places_unique {trips : ℕ} (pos : 0 < trips) :
    ∀ a b : List Affine, (∀ x ∈ a, x.Fits trips) → (∀ x ∈ b, x.Fits trips) →
      (∀ t < trips, a.map (·.at_ t) = b.map (·.at_ t)) → a = b
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h | _ :: _, [], _, _, h => by simpa using h 0 pos
  | x :: a, y :: b, ha, hb, h => by
    simp only [List.map_cons, List.cons.injEq, List.forall_mem_cons] at h ha hb
    rw [index_unique _ x y pos ha.1 hb.1 fun t ht => (h t ht).1,
      places_unique pos a b ha.2 hb.2 fun t ht => (h t ht).2]

mutual

theorem value_unique : Statement.value_unique
  | .cell b place, .cell c place', trips, pos, hv, hw, h => by
    simp only [Value.at_, Tree.cell.injEq] at h
    rw [(h 0 pos).1, places_unique pos place place' hv hw fun t ht => (h t ht).2]
  | .cell .., .apply .., _, pos, _, _, h | .apply .., .cell .., _, pos, _, _, h => by
    simpa [Value.at_] using h 0 pos
  | .apply k l, .apply k' m, trips, pos, hv, hw, h => by
    simp only [Value.at_, Tree.apply.injEq] at h
    rw [(h 0 pos).1, groups_unique l m trips pos hv hw fun t ht => (h t ht).2]

/-- The same for the reductions of an operation. How many operands each trip has fixes how many are ahead of it, and the
operand at every position is one of some trip. -/
theorem groups_unique : ∀ (l m : List (Affine × Value)) (trips : ℕ), 0 < trips → Value.Fits.ofGroups l trips →
    Value.Fits.ofGroups m trips → (∀ t < trips, Value.at_.ofGroups l t = Value.at_.ofGroups m t) → l = m
  | [], [], _, _, _, _, _ => rfl
  | [], _ :: _, _, pos, _, _, h | _ :: _, [], _, pos, _, _, h => by simpa [Value.at_.ofGroups] using h 0 pos
  | (a, v) :: l, (b, w) :: m, trips, pos, ⟨fa, a0, aup, fv, hl⟩, ⟨fb, b0, bup, fw, hm⟩, h => by
    simp only [Value.at_.ofGroups, List.cons.injEq] at h
    obtain ⟨anat, aup'⟩ := ahead_nat a0 aup
    obtain ⟨bnat, bup'⟩ := ahead_nat b0 bup
    have same : ∀ t ≤ trips, a.at_ t = b.at_ t := fun t ht => by
      induction t with
      | zero => rw [a0, b0]
      | succ t ih =>
        have := ih (by omega)
        have length := congrArg List.length (h t ht).1
        simp only [List.length_map, List.length_range] at length
        have := aup' t ht; have := bup' t ht; have := anat _ ht; have := bnat _ ht
        omega
    obtain rfl := index_unique _ a b (by omega) fa fb fun t ht => same t (by omega)
    have some : 0 < (a.at_ trips).toNat := by
      have := position_lt (fun t ht => (aup' t ht).le) pos (k := 0) (by have := aup' 0 pos; omega)
      omega
    have body : v = w := value_unique v w _ some fv fw fun x hx => by
      obtain ⟨t, ht, k, hk, rfl⟩ := covered (ahead := fun t => (a.at_ t).toNat) (by simp [a0]) hx
      exact List.map_inj_left.1 (h t ht).1 k (List.mem_range.2 hk)
    rw [body, groups_unique l m trips pos hl hm fun t ht => (h t ht).2]

end

/-! ### An expression gives one kind -/

mutual

theorem kind_fixed : Statement.kind_fixed
  | .cell b place, _, _, s, _, t, _ => by simp [Value.at_, Tree.kind]
  | .apply h l, trips, hv, s, hs, t, ht => by
    have length : ∀ t, (Value.at_.ofGroups l t).length = l.length := fun t => by
      clear hv
      induction l with
      | nil => rfl
      | cons g l ih => obtain ⟨a, v⟩ := g; simp [Value.at_.ofGroups, ih]
    simp only [Value.at_, Tree.kind, length, groups_kind l trips hv s hs t ht]

/-- The same for the reductions of an operation. The kind of a reduction is that of its first operand. -/
theorem groups_kind : ∀ (l : List (Affine × Value)) (trips : ℕ), Value.Fits.ofGroups l trips →
    ∀ s < trips, ∀ t < trips,
      Tree.kind.ofGroups (Value.at_.ofGroups l s) = Tree.kind.ofGroups (Value.at_.ofGroups l t)
  | [], _, _, _, _, _, _ => rfl
  | (a, v) :: l, trips, ⟨_, a0, aup, fv, hl⟩, s, hs, t, ht => by
    obtain ⟨_, up⟩ := ahead_nat a0 aup
    have first : ∀ t < trips, (a.at_ t).toNat < (a.at_ trips).toNat ∧ Tree.kind.ofFirst ((List.range
        ((a.at_ (t + 1)).toNat - (a.at_ t).toNat)).map fun k => v.at_ ((a.at_ t).toNat + k)) =
        (v.at_ (a.at_ t).toNat).kind := fun t ht => by
      have := up t ht
      obtain ⟨n, hn⟩ : ∃ n, (a.at_ (t + 1)).toNat - (a.at_ t).toNat = n + 1 :=
        ⟨(a.at_ (t + 1)).toNat - (a.at_ t).toNat - 1, by omega⟩
      exact ⟨position_lt (fun t ht => (up t ht).le) ht (k := 0) (by omega),
        by simp [hn, List.range_succ_eq_map, Tree.kind.ofFirst]⟩
    simp only [Value.at_.ofGroups, Tree.kind.ofGroups, (first s hs).2, (first t ht).2,
      kind_fixed v _ fv _ (first s hs).1 _ (first t ht).1, groups_kind l trips hl s hs t ht]

end

/-! ### Trees of one kind have an expression -/

/-- Rows of as many integers have a row of indices. -/
theorem places_exist {trips : ℕ} (pos : 0 < trips) : ∀ (m : ℕ) (rows : ℕ → List ℤ), (∀ t < trips, (rows t).length = m) →
    ∃ a : List Affine, (∀ x ∈ a, x.Fits trips) ∧ ∀ t < trips, a.map (·.at_ t) = rows t
  | 0, rows, h => ⟨[], by simp, fun t ht => (List.length_eq_zero_iff.1 (h t ht)).symm⟩
  | m + 1, rows, h => by
    obtain ⟨x, fits, eq⟩ := index_exists trips (fun t => (rows t).headD 0) pos
    obtain ⟨a, fits', eq'⟩ := places_exist pos m (fun t => (rows t).tail) fun t ht => by simp [h t ht]
    refine ⟨x :: a, List.forall_mem_cons.2 ⟨fits, fits'⟩, fun t ht => ?_⟩
    obtain ⟨i, row, e⟩ := List.exists_cons_of_length_eq_add_one (h t ht)
    simp [eq t ht, eq' t ht, e]

instance : Inhabited Tree := ⟨.lit 0⟩

/-- Trees of the kind of `s` have an expression. -/
def Rolls (s : Tree) : Prop := ∀ (trips : ℕ) (family : ℕ → Tree), 0 < trips →
  (∀ t < trips, Spelled (family t) ∧ (family t).kind = s.kind) → ∃ v : Value, v.Fits trips ∧ ∀ t < trips, v.at_ t = family t

/-- Groups of the kinds of `first` at every trip are the reductions of one operation. -/
theorem groups_exist {trips : ℕ} (pos : 0 < trips) : ∀ (first : List (List Tree)) (rows : ℕ → List (List Tree)),
    (∀ g ∈ first, g ≠ [] ∧ ∀ s ∈ g, Spelled s ∧ Rolls s) →
    (∀ t < trips, ∀ g ∈ rows t, g ≠ [] ∧ ∀ s ∈ g, Spelled s ∧ s.kind = Tree.kind.ofFirst g) →
    (∀ t < trips, (rows t).length = first.length) →
    (∀ t < trips, Tree.kind.ofGroups (rows t) = Tree.kind.ofGroups first) →
    ∃ l, Value.Fits.ofGroups l trips ∧ ∀ t < trips, Value.at_.ofGroups l t = rows t
  | [], rows, _, _, length, _ => ⟨[], trivial, fun t ht => (List.length_eq_zero_iff.1 (length t ht)).symm⟩
  | [] :: _, _, hfirst, _, _, _ => absurd rfl (hfirst _ List.mem_cons_self).1
  | (s :: g) :: first, rows, hfirst, hrows, length, kind => by
    rw [List.forall_mem_cons] at hfirst
    obtain ⟨spelled, rolls⟩ := hfirst.1.2 s List.mem_cons_self
    -- the first group of every trip is of the kind of `s`, and the other groups are of the kinds of `first`
    have split : ∀ t < trips, ∃ r rest, rows t = r :: rest ∧ r ≠ [] ∧ (∀ u ∈ r, Spelled u ∧ u.kind = s.kind) ∧
        Tree.kind.ofGroups rest = Tree.kind.ofGroups first := fun t ht => by
      obtain ⟨r, rest, e⟩ := List.exists_cons_of_length_eq_add_one (length t ht)
      obtain ⟨ne, hr⟩ := hrows t ht r (by simp [e])
      obtain ⟨u, r, rfl⟩ := List.exists_cons_of_ne_nil ne
      have k := kind t ht
      rw [e] at k
      obtain ⟨same, others⟩ := Terms.kind_append u (hr u List.mem_cons_self).1 s spelled _ _ k
      exact ⟨_, rest, e, ne, fun w hw => ⟨(hr w hw).1, (hr w hw).2.trans same⟩, others⟩
    obtain ⟨l, fits, eq⟩ := groups_exist pos first (fun t => (rows t).tail) hfirst.2
      (fun t ht g hg => hrows t ht g (List.mem_of_mem_tail hg)) (fun t ht => by simp [length t ht])
      fun t ht => by obtain ⟨r, rest, e, _, _, k⟩ := split t ht; simpa [e] using k
    obtain ⟨ahead, zero, step, whole⟩ := flatten_rows fun t => (rows t).headD []
    obtain ⟨whole, eqw⟩ := whole trips
    obtain ⟨a, fa, eqa⟩ := index_exists (trips + 1) (fun t => ahead t) (by omega)
    have nat : ∀ t ≤ trips, (a.at_ t).toNat = ahead t := fun t ht => by simp [eqa t (by omega)]
    have up : ∀ t < trips, ahead t < ahead (t + 1) := fun t ht => by
      obtain ⟨r, rest, e, ne, _⟩ := split t ht
      have := List.length_pos_iff.2 ne
      simp only [step, e, List.headD_cons]; omega
    have some : 0 < ahead trips := by
      have := position_lt (fun t ht => (up t ht).le) pos (k := 0) (by have := up 0 pos; omega)
      omega
    obtain ⟨v, fv, eqv⟩ := rolls (ahead trips) whole some fun x hx => by
      obtain ⟨t, ht, k, hk, rfl⟩ := covered zero hx
      obtain ⟨r, rest, e, _, hr, _⟩ := split t ht
      refine hr _ ?_
      have := eqw t ht
      simp only [e, List.headD_cons] at this
      rw [← this]
      exact List.mem_map_of_mem (f := fun k => whole (ahead t + k)) (List.mem_range.2 (by
        have := step t; simp only [e, List.headD_cons] at this; omega))
    refine ⟨(a, v) :: l, ⟨fa, by simp [eqa 0 (by omega), zero], fun t ht => ?_, ?_, fits⟩, fun t ht => ?_⟩
    · rw [eqa t (by omega), eqa (t + 1) (by omega)]; exact_mod_cast up t ht
    · rwa [nat trips le_rfl]
    · obtain ⟨r, rest, e, _, _, _⟩ := split t ht
      have row := eqw t ht
      have := step t
      simp only [e, List.headD_cons] at row this
      rw [Value.at_.ofGroups, eq t ht, nat t ht.le, nat (t + 1) ht, e, List.tail_cons, List.cons.injEq]
      refine ⟨.trans ?_ row, rfl⟩
      rw [show ahead (t + 1) - ahead t = r.length by omega]
      refine List.map_congr_left fun k hk => eqv _ (position_lt (fun t ht => (up t ht).le) ht ?_)
      have := List.mem_range.1 hk
      omega

theorem rolls (s : Tree) : Spelled s → Rolls s := by
  induction s using Terms.Tree.induct with
  | cell b place =>
    intro _ trips family pos h
    have cells : ∀ t < trips, ∃ p, family t = .cell b p ∧ p.length = place.length := fun t ht => by
      have kind := (h t ht).2
      rcases e : family t with ⟨c, p⟩ | ⟨k, l⟩ <;> simp [e, Tree.kind] at kind
      exact ⟨p, by rw [kind.1], kind.2⟩
    obtain ⟨a, fits, eq⟩ := places_exist pos place.length
      (fun t => match family t with | .cell _ p => p | .apply .. => [])
      fun t ht => by obtain ⟨p, e, len⟩ := cells t ht; simp [e, len]
    exact ⟨.cell b a, fits, fun t ht => by
      obtain ⟨p, e, _⟩ := cells t ht
      rw [Value.at_, eq t ht, e]⟩
  | apply k groups ih =>
    intro hs trips family pos h
    rw [Terms.spelled_apply] at hs
    have applies : ∀ t < trips, ∃ l, family t = .apply k l ∧ l.length = groups.length ∧
        Tree.kind.ofGroups l = Tree.kind.ofGroups groups := fun t ht => by
      have kind := (h t ht).2
      rcases e : family t with ⟨c, p⟩ | ⟨k', l⟩
      · simp [e, Tree.kind] at kind
      · simp only [e, Tree.kind, List.cons_append, List.cons.injEq, true_and] at kind
        obtain ⟨rfl, same⟩ := Terms.Head.code_append kind
        exact ⟨l, rfl, by simpa using same⟩
    let rows (t : ℕ) : List (List Tree) := match family t with | .cell .. => [] | .apply _ l => l
    have eqr : ∀ t < trips, family t = .apply k (rows t) := fun t ht => by
      obtain ⟨l, e, _⟩ := applies t ht
      simp [rows, e]
    obtain ⟨l, fits, eq⟩ := groups_exist pos groups rows
      (fun g hg => ⟨(hs.1.1 g hg).1, fun s hs' => ⟨hs.2 g hg s hs', ih g hg s hs' (hs.2 g hg s hs')⟩⟩)
      (fun t ht g hg => by
        have sp := (h t ht).1
        rw [eqr t ht, Terms.spelled_apply] at sp
        exact ⟨(sp.1.1 g hg).1, fun s hs' => ⟨sp.2 g hg s hs', (Terms.ofFirst_eq (sp.1.1 g hg).2 hs').symm⟩⟩)
      (fun t ht => by obtain ⟨l, e, n, _⟩ := applies t ht; simpa [rows, e] using n)
      (fun t ht => by obtain ⟨l, e, _, n⟩ := applies t ht; simpa [rows, e] using n)
    exact ⟨.apply k l, fits, fun t ht => by rw [Value.at_, eq t ht, eqr t ht]⟩

theorem value_exists : Statement.value_exists := fun trips family pos spelled kind =>
  rolls (family 0) (spelled 0 pos) trips family pos fun t ht => ⟨spelled t ht, kind t ht⟩

/-! ### The nests of a table -/

/-- What a nest needs for its cells to fix it: conditions 2 and 4 of `IsNormal`. -/
def Nest.Sound (n : Nest) : Prop :=
  (0 < n.trips ∧ n.entries.Pairwise fun d e => d.1.place < e.1.place) ∧
    (∀ a ∈ n.place, a.Fits n.trips) ∧ n.value.Fits n.trips

/-- The cells of a nest are one computation. -/
theorem Nest.Sound.computation {n : Nest} (h : n.Sound) {e : Cell × Tree} (he : e ∈ n.entries) :
    computationOf e = computationOf (n.entry 0) := by
  simp only [Nest.entries, List.mem_map, List.mem_range] at he
  obtain ⟨t, ht, rfl⟩ := he
  simp only [computationOf, Nest.entry, kind_fixed _ _ h.2.2 t ht 0 h.1.1]

theorem cell_ext {c d : Cell} (buffer : c.buffer = d.buffer) (place : c.place = d.place) : c = d := by
  cases c; cases d; simp_all

/-- A list in the order of the places is fixed by its entries. -/
theorem places_sorted_unique {l m : List (Cell × Tree)} (hl : l.Pairwise fun d e => d.1.place < e.1.place)
    (hm : m.Pairwise fun d e => d.1.place < e.1.place) (h : ∀ e, e ∈ l ↔ e ∈ m) : l = m := by
  have nodup : ∀ {l : List (Cell × Tree)}, (l.Pairwise fun d e => d.1.place < e.1.place) → l.Nodup := fun h =>
    h.imp fun lt e => by subst e; exact List.lt_irrefl _ lt
  exact ((List.perm_ext_iff_of_nodup (nodup hl) (nodup hm)).2 h).eq_of_pairwise
    (fun _ _ _ _ h h' => absurd (List.lt_trans h h') (List.lt_irrefl _)) hl hm

/-- Two nests with the same entries are one. -/
theorem Nest.Sound.unique {n m : Nest} (hn : n.Sound) (hm : m.Sound) (h : ∀ e, e ∈ n.entries ↔ e ∈ m.entries) :
    n = m := by
  have same := places_sorted_unique hn.1.2 hm.1.2 h
  obtain ⟨b, r, p, v⟩ := n
  obtain ⟨c, s, q, w⟩ := m
  obtain ⟨⟨pos, _⟩, fp, fv⟩ := hn
  obtain ⟨_, fq, fw⟩ := hm
  obtain rfl : r = s := by simpa [Nest.entries] using congrArg List.length same
  have at_ : ∀ t < r, (b = c ∧ p.map (·.at_ t) = q.map (·.at_ t)) ∧ v.at_ t = w.at_ t := fun t ht => by
    simpa [Nest.entry] using List.map_inj_left.1 same t (List.mem_range.2 ht)
  rw [(at_ 0 pos).1.1, places_unique pos p q fp fq fun t ht => (at_ t ht).1.2,
    value_unique v w r pos fv fw fun t ht => (at_ t ht).2]

theorem mem_table {F : NormalKernel} {e : Cell × Tree} : e ∈ F.table ↔ ∃ n ∈ F.nests, e ∈ n.entries := by
  simp [NormalKernel.table, sortBy]

theorem IsNormal.sound {F : NormalKernel} (h : IsNormal F) {n : Nest} (hn : n ∈ F.nests) : n.Sound :=
  ⟨h.trips n hn, h.indices n hn⟩

/-- Every nest has an entry. -/
theorem Nest.Sound.exists_entry {n : Nest} (h : n.Sound) : ∃ e, e ∈ n.entries :=
  ⟨_, List.mem_map_of_mem (List.mem_range.2 h.1.1)⟩

/-- A nest of a normal kernel holds all the cells that are its computation. -/
theorem IsNormal.mem_entries {F : NormalKernel} (h : IsNormal F) {n : Nest} (hn : n ∈ F.nests) {e : Cell × Tree} :
    e ∈ n.entries ↔ e ∈ F.table ∧ computationOf e = computationOf (n.entry 0) := by
  refine ⟨fun he => ⟨mem_table.2 ⟨n, hn, he⟩, (h.sound hn).computation he⟩, fun ⟨he, same⟩ => ?_⟩
  obtain ⟨m, hm, he⟩ := mem_table.1 he
  have apart : (F.nests.map fun n => computationOf (n.entry 0)).Nodup :=
    (List.pairwise_map.2 h.apart).imp fun lt e => by rw [e] at lt; exact List.lt_irrefl _ lt
  exact List.inj_on_of_nodup_map apart hm hn (((h.sound hm).computation he).symm.trans same) ▸ he

/-- With one table, every nest of one kernel is a nest of the other. -/
theorem nests_subset {F G : NormalKernel} (hF : IsNormal F) (hG : IsNormal G) (table : F.table = G.table)
    {n : Nest} (hn : n ∈ F.nests) : n ∈ G.nests := by
  obtain ⟨e, he⟩ := (hF.sound hn).exists_entry
  obtain ⟨m, hm, he'⟩ := mem_table.1 (table ▸ mem_table.2 ⟨n, hn, he⟩)
  have same := ((hF.sound hn).computation he).symm.trans ((hG.sound hm).computation he')
  rwa [(hF.sound hn).unique (hG.sound hm) fun e => by rw [hF.mem_entries hn, hG.mem_entries hm, table, same]]

theorem nests_unique : Statement.nests_unique := by
  intro F G hF hG table
  have nodup : ∀ {F : NormalKernel}, IsNormal F → F.nests.Nodup := fun h =>
    h.apart.imp fun lt e => by subst e; exact List.lt_irrefl _ lt
  refine List.Perm.eq_of_pairwise (fun n m _ _ h h' => absurd (List.lt_trans h h') (List.lt_irrefl _))
    hF.apart hG.apart ?_
  exact (List.perm_ext_iff_of_nodup (nodup hF) (nodup hG)).2 fun n =>
    ⟨nests_subset hF hG table, nests_subset hG hF table.symm⟩

/-! ### The nests exist -/

theorem placesOf_nodup : ∀ sizes : List ℕ, (placesOf sizes).Nodup
  | [] => by simp [placesOf]
  | n :: sizes => by
    refine List.nodup_flatMap.2 ⟨fun i _ => (placesOf_nodup sizes).map fun _ _ h => (List.cons.inj h).2, ?_⟩
    refine List.nodup_range.imp fun {i j} ne p hp hq => ?_
    simp only [List.mem_map] at hp hq
    obtain ⟨_, _, rfl⟩ := hp
    obtain ⟨_, _, h⟩ := hq
    exact ne (by simpa using (List.cons.inj h).1.symm)

/-- No output cell stands twice in the list of them. -/
theorem outputCells_nodup {K : Kernel} (h : K.WellFormed) : K.outputCells.Nodup := by
  have buffers := h.buffers
  rw [List.map_append] at buffers
  refine List.nodup_flatMap.2 ⟨fun o _ => (placesOf_nodup _).map fun _ _ h => (Cell.mk.inj h).2, ?_⟩
  refine (List.pairwise_map.1 buffers.of_append_right).imp fun ne c hc hd => ?_
  simp only [List.mem_map] at hc hd
  obtain ⟨_, _, rfl⟩ := hc
  obtain ⟨_, _, h⟩ := hd
  exact ne (Cell.mk.inj h).1.symm

/-- The table of a well-formed kernel holds every output cell, each with the spelling of a term. -/
theorem table_cells {K : Kernel} (h : K.WellFormed) :
    ((table K).map Prod.fst).Perm K.outputCells ∧ ∀ e ∈ table K, ∃ t, e.2 = spell t := by
  obtain ⟨stored, run, cells⟩ := h.runs
  have run : K.run = some stored := run
  have perm : (table K).Perm (stored.map fun (c, t) => (c, spell t)) := by
    simpa [table, run, inOrder, sortBy] using List.mergeSort_perm _ _
  refine ⟨(perm.map _).trans (by simpa [Function.comp_def] using cells), fun e he => ?_⟩
  obtain ⟨⟨c, t⟩, _, rfl⟩ := List.mem_map.1 (perm.mem_iff.1 he)
  exact ⟨t, rfl⟩

/-- Every cell of an output buffer has a place of as many integers. -/
theorem place_length {K : Kernel} (h : K.WellFormed) {c d : Cell} (hc : c ∈ K.outputCells) (hd : d ∈ K.outputCells)
    (same : c.buffer = d.buffer) : c.place.length = d.place.length := by
  have buffers := h.buffers
  rw [List.map_append] at buffers
  have length : ∀ sizes : List ℕ, ∀ p ∈ placesOf sizes, p.length = sizes.length := fun sizes => by
    induction sizes with
    | nil => simp [placesOf]
    | cons n sizes ih =>
      simp only [placesOf, List.mem_flatMap, List.mem_map]
      rintro _ ⟨_, _, p, hp, rfl⟩
      simp [ih p hp]
  simp only [Kernel.outputCells, List.mem_flatMap, List.mem_map] at hc hd
  obtain ⟨o, ho, p, hp, rfl⟩ := hc
  obtain ⟨o', ho', q, hq, rfl⟩ := hd
  obtain rfl := List.inj_on_of_nodup_map buffers.of_append_right ho ho' same
  exact (length _ p hp).trans (length _ q hq).symm

/-- A list is its parts by a key, one after the other. -/
theorem parts_perm {α β : Type} [DecidableEq β] {l : List α} (nodup : l.Nodup) (key : α → β) :
    ((l.map key).dedup.flatMap fun k => l.filter (key · = k)).Perm l := by
  refine (List.perm_ext_iff_of_nodup (List.nodup_flatMap.2 ⟨fun _ _ => nodup.filter _, ?_⟩) nodup).2 fun a => ?_
  · refine (List.nodup_dedup _).imp fun ne a ha hb => ne ?_
    simp only [List.mem_filter, decide_eq_true_eq] at ha hb
    exact ha.2.symm.trans hb.2
  · simp only [List.mem_flatMap, List.mem_dedup, List.mem_map, List.mem_filter, decide_eq_true_eq]
    exact ⟨fun ⟨_, _, h, _⟩ => h, fun h => ⟨_, ⟨a, h, rfl⟩, h, rfl⟩⟩

/-- The cells of one computation, in the order of their places, are the entries of a nest. -/
theorem nest_exists {l : List (Cell × Tree)} (ne : l ≠ []) (sorted : l.Pairwise fun d e => d.1.place < e.1.place)
    (spelled : ∀ e ∈ l, Spelled e.2) (same : ∀ d ∈ l, ∀ e ∈ l, computationOf d = computationOf e)
    (length : ∀ d ∈ l, ∀ e ∈ l, d.1.place.length = e.1.place.length) : ∃ n : Nest, n.Sound ∧ n.entries = l := by
  have pos := List.length_pos_iff.2 ne
  let entry (t : ℕ) : Cell × Tree := l.getD t (l.head ne)
  have mem : ∀ t < l.length, entry t ∈ l := fun t ht => by simp [entry, ht]
  have all : (List.range l.length).map entry = l := List.ext_getElem (by simp) fun t _ ht => by simp [entry, ht]
  have split : ∀ t < l.length, (entry t).1.buffer = (entry 0).1.buffer ∧ (entry t).2.kind = (entry 0).2.kind :=
    fun t ht => by simpa [computationOf] using same _ (mem t ht) _ (mem 0 pos)
  obtain ⟨p, fp, eqp⟩ := places_exist pos _ (fun t => (entry t).1.place) fun t ht => length _ (mem t ht) _ (mem 0 pos)
  obtain ⟨v, fv, eqv⟩ := value_exists l.length (fun t => (entry t).2) pos (fun t ht => spelled _ (mem t ht))
    fun t ht => (split t ht).2
  have entries : Nest.entries ⟨(entry 0).1.buffer, l.length, p, v⟩ = l :=
    .trans (List.map_congr_left fun t ht => by
      have ht := List.mem_range.1 ht
      simp only [Nest.entry, eqp t ht, eqv t ht, ← (split t ht).1]) all
  exact ⟨_, ⟨⟨pos, by simpa only [entries] using sorted⟩, fp, fv⟩, entries⟩

theorem nests_exist : Statement.nests_exist := by
  intro K wf
  obtain ⟨cells, spells⟩ := table_cells wf
  have nodup : ((table K).map Prod.fst).Nodup := cells.nodup_iff.2 (outputCells_nodup wf)
  have one : ∀ {d e}, d ∈ table K → e ∈ table K → d.1 = e.1 → d = e := fun hd he h =>
    List.inj_on_of_nodup_map nodup hd he h
  have sorted : (table K).Pairwise fun d e => (d.1.buffer : ℤ) :: d.1.place ≤ e.1.buffer :: e.1.place :=
    Terms.sortBy_sorted _ _
  -- the cells of one computation are the entries of one nest
  have nest : ∀ k ∈ ((table K).map computationOf).dedup, ∃ n : Nest, n.Sound ∧ computationOf (n.entry 0) = k ∧
      n.entries = (table K).filter (computationOf · = k) := fun k hk => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 (List.mem_dedup.1 hk)
    have mem : ∀ {d}, d ∈ (table K).filter (computationOf · = computationOf e) ↔ d ∈ table K ∧ computationOf d = computationOf e :=
      by simp
    have cell : ∀ {d}, d ∈ table K → d.1 ∈ K.outputCells := fun hd => cells.mem_iff.1 (List.mem_map_of_mem hd)
    have buffer : ∀ {d d' : Cell × Tree}, computationOf d = computationOf d' → d.1.buffer = d'.1.buffer := fun h => by
      simpa using (List.cons.inj h).1
    obtain ⟨n, sound, entries⟩ := nest_exists (List.ne_nil_of_mem (mem.2 ⟨he, rfl⟩))
      (((sorted.and nodup.of_map).filter _).imp_of_mem fun {a b} ha hb ⟨le, ne⟩ => by
        obtain ⟨ha, ha'⟩ := mem.1 ha
        obtain ⟨hb, hb'⟩ := mem.1 hb
        have same := buffer (ha'.trans hb'.symm)
        rw [same] at le
        refine Std.lt_of_le_of_ne (by simpa [List.cons_le_cons_iff] using le) fun e => ne (one ha hb ?_)
        exact cell_ext same e)
      (fun d hd => by
        obtain ⟨t, ht⟩ := spells d (mem.1 hd).1
        exact ht ▸ (spell_spelled t).2)
      (fun d hd d' hd' => (mem.1 hd).2.trans (mem.1 hd').2.symm)
      fun d hd d' hd' => place_length wf (cell (mem.1 hd).1) (cell (mem.1 hd').1)
        (buffer ((mem.1 hd).2.trans (mem.1 hd').2.symm))
    exact ⟨n, sound, ((sound.computation (entries ▸ mem.2 ⟨he, rfl⟩)).symm), entries⟩
  have : Inhabited Nest := ⟨⟨0, 0, [], .cell 0 []⟩⟩
  choose! f sound computation' entries using nest
  let nests := (sortBy id ((table K).map computationOf).dedup).map f
  have perm : (sortBy id ((table K).map computationOf).dedup).Perm _ := Terms.sortBy_perm _ _
  have mem : ∀ {n}, n ∈ nests → ∃ k ∈ ((table K).map computationOf).dedup, f k = n := fun hn => by
    obtain ⟨k, hk, e⟩ := List.mem_map.1 hn
    exact ⟨k, perm.mem_iff.1 hk, e⟩
  -- the nests hold the table
  have all : (nests.flatMap Nest.entries).Perm (table K) := by
    refine .trans ?_ (parts_perm nodup.of_map computationOf)
    rw [List.flatMap_map]
    exact (perm.flatMap_right _).trans (List.Perm.flatMap_left _ fun k hk => .of_eq (entries k hk))
  refine ⟨nests, ⟨(all.map _).trans cells, List.pairwise_map.2 ?_, fun n hn => ?_, fun n hn t ht => ?_, fun n hn => ?_⟩, ?_⟩
  · refine ((Terms.sortBy_sorted id _).and (perm.nodup_iff.2 (List.nodup_dedup _))).imp_of_mem
      fun {k l} hk hl ⟨le, ne⟩ => ?_
    rw [computation' k (perm.mem_iff.1 hk), computation' l (perm.mem_iff.1 hl)]
    exact Std.lt_of_le_of_ne le ne
  · obtain ⟨k, hk, rfl⟩ := mem hn; exact (sound k hk).1
  · obtain ⟨s, hs⟩ := spells _ (all.mem_iff.1 (List.mem_flatMap.2 ⟨n, hn, List.mem_map_of_mem (List.mem_range.2 ht)⟩))
    exact (show n.value.at_ t = spell s from hs) ▸ spell_spelled s
  · obtain ⟨k, hk, rfl⟩ := mem hn; exact (sound k hk).2
  · refine List.Perm.eq_of_pairwise (fun a b ha hb h h' => ?_) (Terms.sortBy_sorted _ _) sorted
      ((Terms.sortBy_perm _ _).trans all)
    have ha := all.mem_iff.1 ((Terms.sortBy_perm _ _).mem_iff.1 ha)
    have e := List.cons.inj (List.le_antisymm h h')
    exact one ha hb (cell_ext (by simpa using e.1) e.2)

end NormalForm
