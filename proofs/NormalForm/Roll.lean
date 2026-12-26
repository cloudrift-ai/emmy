import Mathlib.Data.List.Perm.Basic
import NormalForm.Index
import NormalForm.Terms

/-!
# Steps 3 to 5. The reductions, the ranges and the nests are fixed

The proofs of steps 3 to 5 of `Statements`.
-/

namespace NormalForm

open Statement (Full)

-- the order of lists is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

/-! ### Two expressions with the same trees are one -/

/-- Two integers that agree at every point are one. -/
theorem integer_eq {n : ℕ} {points : List (List ℕ)} (full : Full n points) {i j : Integer} (hi : i.Fits points)
    (hj : j.Fits points) (h : ∀ x ∈ points, i.at_ points x = j.at_ points x) : i = j :=
  (integer_unique n points (j.at_ points) full).unique ⟨hi, h⟩ ⟨hj, fun _ _ => rfl⟩

/-- Two rows of integers that agree at every point are one. -/
theorem places_unique {n : ℕ} {points : List (List ℕ)} (full : Full n points) :
    ∀ a b : List Integer, (∀ i ∈ a, i.Fits points) → (∀ i ∈ b, i.Fits points) →
      (∀ x ∈ points, a.map (·.at_ points x) = b.map (·.at_ points x)) → a = b
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h | _ :: _, [], _, _, h => by simpa using h _ (zero_mem full)
  | i :: a, j :: b, ha, hb, h => by
    simp only [List.map_cons, List.cons.injEq, List.forall_mem_cons] at h ha hb
    rw [integer_eq full ha.1 hb.1 fun x hx => (h x hx).1, places_unique full a b ha.2 hb.2 fun x hx => (h x hx).2]

/-- A reduction takes a trip at every point. -/
theorem trips_pos {points : List (List ℕ)} {count : Integer} (pos : ∀ x ∈ points, 0 < count.at_ points x) :
    ∀ x ∈ points, 0 < count.trips points x := fun x hx => by
  have := pos x hx
  simp only [Integer.trips]; omega

mutual

theorem value_unique : Statement.value_unique
  | .cell b place, .cell c place', _, _, full, hv, hw, h => by
    simp only [Value.at_, Tree.cell.injEq] at h
    rw [(h _ (zero_mem full)).1, places_unique full place place' hv hw fun x hx => (h x hx).2]
  | .cell .., .apply .., _, _, full, _, _, h | .apply .., .cell .., _, _, full, _, _, h => by
    simpa [Value.at_] using h _ (zero_mem full)
  | .apply k l, .apply k' m, n, points, full, hv, hw, h => by
    simp only [Value.at_, Tree.apply.injEq] at h
    rw [(h _ (zero_mem full)).1, groups_unique l m n points full hv hw fun x hx => (h x hx).2]

/-- The same for the reductions of an operation. How many operands each point has fixes the range, and the operand at
every point inside is one of those. -/
theorem groups_unique : ∀ (l m : List (Integer × Value)) (n : ℕ) (points : List (List ℕ)), Full n points →
    Value.Fits.ofGroups l points → Value.Fits.ofGroups m points →
    (∀ x ∈ points, Value.at_.ofGroups l points x = Value.at_.ofGroups m points x) → l = m
  | [], [], _, _, _, _, _, _ => rfl
  | [], _ :: _, _, _, full, _, _, h | _ :: _, [], _, _, full, _, _, h => by
    simpa [Value.at_.ofGroups] using h _ (zero_mem full)
  | (a, v) :: l, (b, w) :: m, n, points, full, ⟨fa, apos, fv, hl⟩, ⟨fb, bpos, fw, hm⟩, h => by
    simp only [Value.at_.ofGroups, List.cons.injEq] at h
    obtain rfl := integer_eq full fa fb fun x hx => by
      have length := congrArg List.length (h x hx).1
      simp only [List.length_map, List.length_range, Integer.trips] at length
      have := apos x hx; have := bpos x hx
      omega
    have body : v = w := value_unique v w (n + 1) _ (full_within n points _ full (trips_pos apos)) fv fw fun y hy => by
      obtain ⟨x, hx, k, hk, rfl⟩ := mem_within.1 hy
      exact List.map_inj_left.1 (h x hx).1 k (List.mem_range.2 hk)
    rw [body, groups_unique l m n points full hl hm fun x hx => (h x hx).2]

end

/-! ### An expression gives one kind -/

mutual

theorem kind_fixed : Statement.kind_fixed
  | .cell b place, _, _, x, _, y, _ => by simp [Value.at_, Tree.kind]
  | .apply h l, points, hv, x, hx, y, hy => by
    have length : ∀ x, (Value.at_.ofGroups l points x).length = l.length := fun x => by
      clear hv
      induction l with
      | nil => rfl
      | cons g l ih => obtain ⟨a, v⟩ := g; simp [Value.at_.ofGroups, ih]
    simp only [Value.at_, Tree.kind, length, groups_kind l points hv x hx y hy]

/-- The same for the reductions of an operation. The kind of a reduction is that of its first operand. -/
theorem groups_kind : ∀ (l : List (Integer × Value)) (points : List (List ℕ)), Value.Fits.ofGroups l points →
    ∀ x ∈ points, ∀ y ∈ points,
      Tree.kind.ofGroups (Value.at_.ofGroups l points x) = Tree.kind.ofGroups (Value.at_.ofGroups l points y)
  | [], _, _, _, _, _, _ => rfl
  | (a, v) :: l, points, ⟨_, apos, fv, hl⟩, x, hx, y, hy => by
    let inner := within points (a.trips points)
    have first : ∀ x ∈ points, x ++ [0] ∈ inner ∧
        Tree.kind.ofFirst ((List.range (a.trips points x)).map fun k => v.at_ inner (x ++ [k])) =
          (v.at_ inner (x ++ [0])).kind := fun x hx => by
      have pos := trips_pos apos x hx
      obtain ⟨n, hn⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
      exact ⟨mem_within.2 ⟨x, hx, 0, pos, rfl⟩, by simp [hn, List.range_succ_eq_map, Tree.kind.ofFirst]⟩
    simp only [Value.at_.ofGroups, Tree.kind.ofGroups]
    rw [(first x hx).2, (first y hy).2, kind_fixed v _ fv _ (first x hx).1 _ (first y hy).1,
      groups_kind l points hl x hx y hy]

end

/-! ### Trees of one kind have an expression -/

/-- Rows of as many integers have a row of spellings. -/
theorem places_exist {n : ℕ} {points : List (List ℕ)} (full : Full n points) : ∀ (m : ℕ) (rows : List ℕ → List ℤ),
    (∀ x ∈ points, (rows x).length = m) →
    ∃ a : List Integer, (∀ i ∈ a, i.Fits points) ∧ ∀ x ∈ points, a.map (·.at_ points x) = rows x
  | 0, rows, h => ⟨[], by simp, fun x hx => (List.length_eq_zero_iff.1 (h x hx)).symm⟩
  | m + 1, rows, h => by
    obtain ⟨i, ⟨fits, eq⟩, _⟩ := integer_unique n points (fun x => (rows x).headD 0) full
    obtain ⟨a, fits', eq'⟩ := places_exist full m (fun x => (rows x).tail) fun x hx => by simp [h x hx]
    refine ⟨i :: a, List.forall_mem_cons.2 ⟨fits, fits'⟩, fun x hx => ?_⟩
    obtain ⟨j, row, e⟩ := List.exists_cons_of_length_eq_add_one (h x hx)
    simp [eq x hx, eq' x hx, e]

instance : Inhabited Tree := ⟨.lit 0⟩

/-- Trees of the kind of `s` have an expression. -/
def Rolls (s : Tree) : Prop := ∀ (n : ℕ) (points : List (List ℕ)) (family : List ℕ → Tree), Full n points →
  (∀ x ∈ points, Spelled (family x) ∧ (family x).kind = s.kind) →
    ∃ v : Value, v.Fits points ∧ ∀ x ∈ points, v.at_ points x = family x

/-- Groups of the kinds of `first` at every point are the reductions of one operation. -/
theorem groups_exist {n : ℕ} {points : List (List ℕ)} (full : Full n points) :
    ∀ (first : List (List Tree)) (rows : List ℕ → List (List Tree)),
    (∀ g ∈ first, g ≠ [] ∧ ∀ s ∈ g, Spelled s ∧ Rolls s) →
    (∀ x ∈ points, ∀ g ∈ rows x, g ≠ [] ∧ ∀ s ∈ g, Spelled s ∧ s.kind = Tree.kind.ofFirst g) →
    (∀ x ∈ points, (rows x).length = first.length) →
    (∀ x ∈ points, Tree.kind.ofGroups (rows x) = Tree.kind.ofGroups first) →
    ∃ l, Value.Fits.ofGroups l points ∧ ∀ x ∈ points, Value.at_.ofGroups l points x = rows x
  | [], rows, _, _, length, _ => ⟨[], trivial, fun x hx => (List.length_eq_zero_iff.1 (length x hx)).symm⟩
  | [] :: _, _, hfirst, _, _, _ => absurd rfl (hfirst _ List.mem_cons_self).1
  | (s :: g) :: first, rows, hfirst, hrows, length, kind => by
    rw [List.forall_mem_cons] at hfirst
    obtain ⟨spelled, rolls⟩ := hfirst.1.2 s List.mem_cons_self
    -- the first group at every point is of the kind of `s`, and the other groups are of the kinds of `first`
    have split : ∀ x ∈ points, ∃ r rest, rows x = r :: rest ∧ r ≠ [] ∧ (∀ u ∈ r, Spelled u ∧ u.kind = s.kind) ∧
        Tree.kind.ofGroups rest = Tree.kind.ofGroups first := fun x hx => by
      obtain ⟨r, rest, e⟩ := List.exists_cons_of_length_eq_add_one (length x hx)
      obtain ⟨ne, hr⟩ := hrows x hx r (by simp [e])
      obtain ⟨u, r, rfl⟩ := List.exists_cons_of_ne_nil ne
      have k := kind x hx
      rw [e] at k
      obtain ⟨same, others⟩ := Terms.kind_append u (hr u List.mem_cons_self).1 s spelled _ _ k
      exact ⟨_, rest, e, ne, fun w hw => ⟨(hr w hw).1, (hr w hw).2.trans same⟩, others⟩
    obtain ⟨l, fits, eq⟩ := groups_exist full first (fun x => (rows x).tail) hfirst.2
      (fun x hx g hg => hrows x hx g (List.mem_of_mem_tail hg)) (fun x hx => by simp [length x hx])
      fun x hx => by obtain ⟨r, rest, e, _, _, k⟩ := split x hx; simpa [e] using k
    -- the range is how many operands a point has
    let row (x : List ℕ) : List Tree := (rows x).headD []
    obtain ⟨a, ⟨fa, eqa⟩, _⟩ := integer_unique n points (fun x => (row x).length) full
    have trips : ∀ x ∈ points, a.trips points x = (row x).length := fun x hx => by simp [Integer.trips, eqa x hx]
    have pos : ∀ x ∈ points, 0 < a.at_ points x := fun x hx => by
      obtain ⟨r, rest, e, ne, _⟩ := split x hx
      rw [eqa x hx]
      exact_mod_cast List.length_pos_iff.2 (by simpa [row, e] using ne)
    -- the operand at trip `k` is the one at position `k`
    let operand (y : List ℕ) : Tree := (row y.dropLast).getD (y.getLastD 0) default
    have operand_eq : ∀ x k, operand (x ++ [k]) = (row x).getD k default := fun x k => by simp [operand]
    obtain ⟨v, fv, eqv⟩ := rolls (n + 1) _ operand (full_within n points _ full (trips_pos pos)) fun y hy => by
      obtain ⟨x, hx, k, hk, rfl⟩ := mem_within.1 hy
      rw [trips x hx] at hk
      obtain ⟨r, rest, e, _, hr, _⟩ := split x hx
      rw [operand_eq, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]
      exact hr _ (by simp only [Option.getD_some]; simp [row, e])
    refine ⟨(a, v) :: l, ⟨fa, pos, fv, fits⟩, fun x hx => ?_⟩
    obtain ⟨r, rest, e, _, _, _⟩ := split x hx
    rw [Value.at_.ofGroups, eq x hx, e, List.tail_cons, List.cons.injEq]
    refine ⟨.trans (List.map_congr_left fun k hk =>
      eqv _ (mem_within.2 ⟨x, hx, k, List.mem_range.1 hk, rfl⟩)) ?_, rfl⟩
    rw [trips x hx, show r = row x by simp [row, e]]
    exact List.ext_getElem (by simp) fun k _ hk => by simp [operand_eq, List.getD_eq_getElem?_getD, hk]

theorem rolls (s : Tree) : Spelled s → Rolls s := by
  induction s using Terms.Tree.induct with
  | cell b place =>
    intro _ n points family full h
    have cells : ∀ x ∈ points, ∃ p, family x = .cell b p ∧ p.length = place.length := fun x hx => by
      have kind := (h x hx).2
      rcases e : family x with ⟨c, p⟩ | ⟨k, l⟩ <;> simp [e, Tree.kind] at kind
      exact ⟨p, by rw [kind.1], kind.2⟩
    obtain ⟨a, fits, eq⟩ := places_exist full place.length
      (fun x => match family x with | .cell _ p => p | .apply .. => [])
      fun x hx => by obtain ⟨p, e, len⟩ := cells x hx; simp [e, len]
    exact ⟨.cell b a, fits, fun x hx => by
      obtain ⟨p, e, _⟩ := cells x hx
      rw [Value.at_, eq x hx, e]⟩
  | apply k groups ih =>
    intro hs n points family full h
    rw [Terms.spelled_apply] at hs
    have applies : ∀ x ∈ points, ∃ l, family x = .apply k l ∧ l.length = groups.length ∧
        Tree.kind.ofGroups l = Tree.kind.ofGroups groups := fun x hx => by
      have kind := (h x hx).2
      rcases e : family x with ⟨c, p⟩ | ⟨k', l⟩
      · simp [e, Tree.kind] at kind
      · simp only [e, Tree.kind, List.cons_append, List.cons.injEq, true_and] at kind
        obtain ⟨rfl, same⟩ := Terms.Head.code_append kind
        exact ⟨l, rfl, by simpa using same⟩
    let rows (x : List ℕ) : List (List Tree) := match family x with | .cell .. => [] | .apply _ l => l
    have eqr : ∀ x ∈ points, family x = .apply k (rows x) := fun x hx => by
      obtain ⟨l, e, _⟩ := applies x hx
      simp [rows, e]
    obtain ⟨l, fits, eq⟩ := groups_exist full groups rows
      (fun g hg => ⟨(hs.1.1 g hg).1, fun s hs' => ⟨hs.2 g hg s hs', ih g hg s hs' (hs.2 g hg s hs')⟩⟩)
      (fun x hx g hg => by
        have sp := (h x hx).1
        rw [eqr x hx, Terms.spelled_apply] at sp
        exact ⟨(sp.1.1 g hg).1, fun s hs' => ⟨sp.2 g hg s hs', (Terms.ofFirst_eq (sp.1.1 g hg).2 hs').symm⟩⟩)
      (fun x hx => by obtain ⟨l, e, n, _⟩ := applies x hx; simpa [rows, e] using n)
      (fun x hx => by obtain ⟨l, e, _, n⟩ := applies x hx; simpa [rows, e] using n)
    exact ⟨.apply k l, fits, fun x hx => by rw [Value.at_, eq x hx, eqr x hx]⟩

theorem value_exists : Statement.value_exists := fun n points family full spelled kind => by
  have first := zero_mem full
  exact rolls _ (spelled _ first) n points family full fun x hx => ⟨spelled x hx, kind x hx _ first⟩

/-! ### The nests of a table -/

/-- What a nest needs for its cells to fix it: conditions 2 and 4 of `IsNormal`. -/
def Nest.Sound (n : Nest) : Prop :=
  (0 < n.trips ∧ n.entries.Pairwise fun d e => d.1.place < e.1.place) ∧
    (∀ i ∈ n.place, i.Fits (line n.trips)) ∧ n.value.Fits (line n.trips)

theorem mem_line {trips t : ℕ} (h : t < trips) : [t] ∈ line trips := List.mem_map_of_mem (List.mem_range.2 h)

/-- What holds at every trip of a nest holds at every point of it. -/
theorem forall_line {trips : ℕ} {P : List ℕ → Prop} (h : ∀ t < trips, P [t]) : ∀ x ∈ line trips, P x := fun x hx => by
  simp only [line, List.mem_map, List.mem_range] at hx
  obtain ⟨t, ht, rfl⟩ := hx
  exact h t ht

/-- The cells of a nest are one computation. -/
theorem Nest.Sound.computation {n : Nest} (h : n.Sound) {e : Cell × Tree} (he : e ∈ n.entries) :
    computationOf e = computationOf (n.entry 0) := by
  simp only [Nest.entries, List.mem_map, List.mem_range] at he
  obtain ⟨t, ht, rfl⟩ := he
  simp only [computationOf, Nest.entry, kind_fixed _ _ h.2.2 _ (mem_line ht) _ (mem_line h.1.1)]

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
  have at_ : ∀ t < r, (b = c ∧ p.map (·.at_ (line r) [t]) = q.map (·.at_ (line r) [t])) ∧
      v.at_ (line r) [t] = w.at_ (line r) [t] := fun t ht => by
    simpa [Nest.entry] using List.map_inj_left.1 same t (List.mem_range.2 ht)
  have full := full_line r pos
  rw [(at_ 0 pos).1.1, places_unique full p q fp fq (forall_line fun t ht => (at_ t ht).1.2),
    value_unique v w 1 _ full fv fw (forall_line fun t ht => (at_ t ht).2)]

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
  have full := full_line l.length pos
  obtain ⟨p, fp, eqp⟩ := places_exist full _ (fun x => (entry (x.headD 0)).1.place)
    (forall_line fun t ht => length _ (mem t ht) _ (mem 0 pos))
  obtain ⟨v, fv, eqv⟩ := value_exists 1 _ (fun x => (entry (x.headD 0)).2) full (forall_line fun t ht => spelled _ (mem t ht))
    (forall_line fun s hs => forall_line fun t ht => (split s hs).2.trans (split t ht).2.symm)
  have entries : Nest.entries ⟨(entry 0).1.buffer, l.length, p, v⟩ = l :=
    .trans (List.map_congr_left fun t ht => by
      have ht := List.mem_range.1 ht
      simp only [Nest.entry, eqp _ (mem_line ht), eqv _ (mem_line ht), List.headD_cons, ← (split t ht).1]) all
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
    exact (show (n.entry t).2 = spell s from hs) ▸ spell_spelled s
  · obtain ⟨k, hk, rfl⟩ := mem hn; exact (sound k hk).2
  · refine List.Perm.eq_of_pairwise (fun a b ha hb h h' => ?_) (Terms.sortBy_sorted _ _) sorted
      ((Terms.sortBy_perm _ _).trans all)
    have ha := all.mem_iff.1 ((Terms.sortBy_perm _ _).mem_iff.1 ha)
    have e := List.cons.inj (List.le_antisymm h h')
    exact one ha hb (cell_ext (by simpa using e.1) e.2)

end NormalForm
