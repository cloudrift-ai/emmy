import Mathlib.Data.List.Lex
import Mathlib.Data.List.Perm.Basic
import NormalForm.Index
import NormalForm.Terms

/-!
# Steps 3 to 5. The reductions, the ranges and the nests are fixed

The proofs of steps 3 to 5 of `Statements`.
-/

namespace NormalForm

open Statement (Reached)

-- the order of lists is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

/-! ### Points -/

theorem mem_extend_iff {points : List (List ℕ)} {count : List ℕ → ℕ} {q : List ℕ} :
    q ∈ extend points count ↔ ∃ p ∈ points, ∃ k < count p, p ++ [k] = q := by
  simp [extend]

/-- Only the counts at the points matter. -/
theorem extend_congr {points : List (List ℕ)} {c d : List ℕ → ℕ} (h : ∀ p ∈ points, c p = d p) :
    extend points c = extend points d := by
  unfold extend
  rw [List.flatMap_def, List.flatMap_def, List.map_congr_left fun p hp => by rw [h p hp]]

/-- Loops that each take a trip have a point. -/
theorem Reached.exists_point {extents : List ℕ} {points : List (List ℕ)} (r : Reached extents points) :
    ∃ p, p ∈ points := by
  cases r with
  | none => exact ⟨[], by simp⟩
  | loop extent count _ bounds full =>
    obtain ⟨p, hp, _⟩ := full
    exact ⟨p ++ [0], mem_extend_iff.2 ⟨p, hp, 0, (bounds p hp).1, rfl⟩⟩

/-- A reduction of an expression that fits adds one loop to the points. -/
theorem Reached.inside {extents : List ℕ} {points : List (List ℕ)} {extent : ℕ} {count : Affine}
    (r : Reached extents points) (bounds : ∀ p ∈ points, 1 ≤ count.at_ p ∧ count.at_ p ≤ extent)
    (full : ∃ p ∈ points, count.at_ p = extent) :
    Reached (extents ++ [extent]) (extend points fun p => (count.at_ p).toNat) := by
  refine .loop _ _ r (fun p hp => ?_) ?_
  · have := bounds p hp; omega
  · obtain ⟨p, hp, h⟩ := full; exact ⟨p, hp, by omega⟩

/-! ### Two expressions with the same trees are one -/

/-- Two rows of indices that agree at every point are one. -/
theorem places_unique {extents : List ℕ} {points : List (List ℕ)} (r : Reached extents points) :
    ∀ a b : List Affine, (∀ x ∈ a, x.Fits extents) → (∀ x ∈ b, x.Fits extents) →
      (∀ p ∈ points, a.map (·.at_ p) = b.map (·.at_ p)) → a = b
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h | _ :: _, [], _, _, h => by
    obtain ⟨p, hp⟩ := Reached.exists_point r
    simpa using h p hp
  | x :: a, y :: b, ha, hb, h => by
    simp only [List.map_cons, List.cons.injEq, List.forall_mem_cons] at h ha hb
    rw [index_unique _ _ x y r ha.1 hb.1 fun p hp => (h p hp).1,
      places_unique r a b ha.2 hb.2 fun p hp => (h p hp).2]

mutual

theorem value_unique : Statement.value_unique
  | .cell b place, .cell c place', extents, points, r, hv, hw, h => by
    simp only [Value.at_, Tree.cell.injEq] at h
    obtain ⟨p, hp⟩ := Reached.exists_point r
    rw [(h p hp).1, places_unique r place place' hv hw fun p hp => (h p hp).2]
  | .cell .., .apply .., _, _, r, _, _, h | .apply .., .cell .., _, _, r, _, _, h => by
    obtain ⟨p, hp⟩ := Reached.exists_point r
    simpa [Value.at_] using h p hp
  | .apply k l, .apply k' m, extents, points, r, hv, hw, h => by
    simp only [Value.at_, Tree.apply.injEq] at h
    obtain ⟨p, hp⟩ := Reached.exists_point r
    rw [(h p hp).1, groups_unique l m extents points r hv hw fun p hp => (h p hp).2]

/-- The same for the reductions of an operation. The number of operands fixes the range, and the most operands at any
point is the extent. -/
theorem groups_unique : ∀ (l m : List (ℕ × Affine × Value)) (extents : List ℕ) (points : List (List ℕ)),
    Reached extents points → Value.Fits.ofGroups l extents points → Value.Fits.ofGroups m extents points →
    (∀ p ∈ points, Value.at_.ofGroups p l = Value.at_.ofGroups p m) → l = m
  | [], [], _, _, _, _, _, _ => rfl
  | [], _ :: _, _, _, r, _, _, h | _ :: _, [], _, _, r, _, _, h => by
    obtain ⟨p, hp⟩ := Reached.exists_point r
    simpa [Value.at_.ofGroups] using h p hp
  | (n, c, v) :: l, (n', c', w) :: m, extents, points, r, hl, hm, h => by
    simp only [Value.at_.ofGroups, List.cons.injEq] at h
    obtain ⟨fc, bounds, full, fv, hl⟩ := hl
    obtain ⟨fc', bounds', full', fw, hm⟩ := hm
    have count : ∀ p ∈ points, c.at_ p = c'.at_ p := fun p hp => by
      have := congrArg List.length (h p hp).1
      have := bounds p hp
      have := bounds' p hp
      simp at *
      omega
    obtain rfl := index_unique _ _ c c' r fc fc' count
    obtain rfl : n = n' := by
      obtain ⟨p, hp, e⟩ := full
      obtain ⟨q, hq, e'⟩ := full'
      have := bounds q hq
      have := bounds' p hp
      omega
    have body : v = w := by
      refine value_unique v w _ _ (Reached.inside r bounds full) fv fw fun q hq => ?_
      obtain ⟨p, hp, k, hk, rfl⟩ := mem_extend_iff.1 hq
      exact List.map_inj_left.1 (h p hp).1 k (List.mem_range.2 hk)
    rw [body, groups_unique l m extents points r hl hm fun p hp => (h p hp).2]

end

/-! ### An expression gives one kind -/

mutual

theorem kind_fixed : Statement.kind_fixed
  | .cell b place, _, _, _, _, p, _, q, _ => by simp [Value.at_, Tree.kind]
  | .apply h l, extents, points, r, hv, p, hp, q, hq => by
    have length : ∀ p, (Value.at_.ofGroups p l).length = l.length := fun p => by
      induction l with
      | nil => rfl
      | cons g l ih => obtain ⟨n, c, v⟩ := g; simp [Value.at_.ofGroups, ih hv.2.2.2.2]
    simp only [Value.at_, Tree.kind, length, groups_kind l extents points r hv p hp q hq]

/-- The same for the reductions of an operation. The kind of a reduction is that of its first trip. -/
theorem groups_kind : ∀ (l : List (ℕ × Affine × Value)) (extents : List ℕ) (points : List (List ℕ)),
    Reached extents points → Value.Fits.ofGroups l extents points → ∀ p ∈ points, ∀ q ∈ points,
    Tree.kind.ofGroups (Value.at_.ofGroups p l) = Tree.kind.ofGroups (Value.at_.ofGroups q l)
  | [], _, _, _, _, _, _, _, _ => rfl
  | (n, c, v) :: l, extents, points, r, ⟨_, bounds, full, fv, hl⟩, p, hp, q, hq => by
    have first : ∀ p ∈ points, Tree.kind.ofFirst ((List.range (c.at_ p).toNat).map fun k => v.at_ (p ++ [k])) =
        (v.at_ (p ++ [0])).kind := fun p hp => by
      obtain ⟨t, ht⟩ : ∃ t, (c.at_ p).toNat = t + 1 := ⟨(c.at_ p).toNat - 1, by have := bounds p hp; omega⟩
      simp [ht, List.range_succ_eq_map, Tree.kind.ofFirst]
    have inside : ∀ p ∈ points, p ++ [0] ∈ extend points fun p => (c.at_ p).toNat := fun p hp =>
      mem_extend_iff.2 ⟨p, hp, 0, by have := bounds p hp; omega, rfl⟩
    simp only [Value.at_.ofGroups, Tree.kind.ofGroups, first p hp, first q hq,
      kind_fixed v _ _ (Reached.inside r bounds full) fv _ (inside p hp) _ (inside q hq),
      groups_kind l extents points r hl p hp q hq]

end

/-! ### Trees that split have an expression -/

/-- Some point of a list has the most trips. -/
theorem exists_most (f : List ℕ → ℕ) : ∀ points : List (List ℕ), (∃ p, p ∈ points) →
    ∃ p ∈ points, ∀ q ∈ points, f q ≤ f p
  | [], h => by simp at h
  | [p], _ => ⟨p, by simp⟩
  | p :: p' :: rest, _ => by
    obtain ⟨m, hm, most⟩ := exists_most f (p' :: rest) ⟨p', by simp⟩
    rcases le_total (f p) (f m) with h | h
    · exact ⟨m, .tail _ hm, List.forall_mem_cons.2 ⟨h, most⟩⟩
    · exact ⟨p, by simp, List.forall_mem_cons.2 ⟨le_rfl, fun q hq => (most q hq).trans h⟩⟩

theorem spelled_ofGroup : ∀ {g : List Tree}, Spelled.ofGroup g → ∀ t ∈ g, Spelled t
  | [], _ => by simp
  | _ :: _, h => List.forall_mem_cons.2 ⟨h.1, spelled_ofGroup h.2⟩

/-- Every operand of a tree in the one spelling is in the one spelling. -/
theorem spelled_ofGroups : ∀ {groups : List (List Tree)}, Spelled.ofGroups groups → ∀ g ∈ groups, ∀ t ∈ g, Spelled t
  | [], _ => by simp
  | _ :: _, h => List.forall_mem_cons.2 ⟨spelled_ofGroup h.1, spelled_ofGroups h.2⟩

/-- A row of integers that separate has a row of indices. -/
theorem places_exist {extents : List ℕ} {points : List (List ℕ)} (r : Reached extents points) :
    ∀ place : List (List ℕ → ℤ), (∀ f ∈ place, Separates points f) →
      ∃ a : List Affine, (∀ x ∈ a, x.Fits extents) ∧ ∀ p ∈ points, a.map (·.at_ p) = place.map (· p)
  | [], _ => ⟨[], by simp⟩
  | f :: place, h => by
    obtain ⟨hf, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨x, fits, eq⟩ := index_exists _ _ f r hf
    obtain ⟨a, fits', eq'⟩ := places_exist r place h
    exact ⟨x :: a, List.forall_mem_cons.2 ⟨fits, fits'⟩, fun p hp => by simp [eq p hp, eq' p hp]⟩

/-- Groups whose counts and operands each have an expression are the reductions of one operation. -/
theorem groups_exist {extents : List ℕ} {points : List (List ℕ)} (r : Reached extents points) :
    ∀ groups : List ((List ℕ → ℕ) × (List ℕ → Tree)),
      (∀ g ∈ groups, Separates points fun p => g.1 p) → (∀ g ∈ groups, ∀ p ∈ points, 1 ≤ g.1 p) →
      (∀ g ∈ groups, ∀ inner, Reached inner (extend points g.1) →
        ∃ v : Value, v.Fits inner (extend points g.1) ∧ ∀ q ∈ extend points g.1, v.at_ q = g.2 q) →
      ∃ l, Value.Fits.ofGroups l extents points ∧ ∀ p ∈ points,
        Value.at_.ofGroups p l = groups.map fun g => (List.range (g.1 p)).map fun k => g.2 (p ++ [k])
  | [], _, _, _ => ⟨[], trivial, fun _ _ => rfl⟩
  | g :: groups, separates, trips, bodies => by
    rw [List.forall_mem_cons] at separates trips bodies
    obtain ⟨l, fits, eq⟩ := groups_exist r groups separates.2 trips.2 bodies.2
    obtain ⟨c, fc, count⟩ := index_exists _ _ _ r separates.1
    obtain ⟨m, hm, most⟩ := exists_most g.1 points (Reached.exists_point r)
    have same : extend points (fun p => (c.at_ p).toNat) = extend points g.1 :=
      extend_congr fun p hp => by simp [count p hp]
    have bounds : ∀ p ∈ points, 1 ≤ c.at_ p ∧ c.at_ p ≤ (g.1 m : ℕ) := fun p hp => by
      have := trips.1 p hp
      have := most p hp
      rw [count p hp]
      omega
    have inside := Reached.inside r bounds ⟨m, hm, count m hm⟩
    rw [same] at inside
    obtain ⟨v, fv, trees⟩ := bodies.1 _ inside
    refine ⟨(g.1 m, c, v) :: l, ⟨fc, bounds, ⟨m, hm, count m hm⟩, same ▸ fv, fits⟩, fun p hp => ?_⟩
    simp only [Value.at_.ofGroups, count p hp, Int.toNat_natCast, eq p hp, List.map_cons, List.cons.injEq, and_true]
    exact List.map_congr_left fun k hk => trees _ (mem_extend_iff.2 ⟨p, hp, k, List.mem_range.1 hk, rfl⟩)

theorem value_exists : Statement.value_exists := by
  intro extents points family r splits spelled
  induction splits generalizing extents with
  | cell b place separates eq =>
    obtain ⟨a, fits, eq'⟩ := places_exist r place separates
    exact ⟨.cell b a, fits, fun p hp => by rw [eq p hp, Value.at_, eq' p hp]⟩
  | @apply points family h groups separates _ eq bodies =>
    have trips : ∀ g ∈ groups, ∀ p ∈ points, 1 ≤ g.1 p := fun g hg p hp => by
      have := spelled p hp
      rw [eq p hp] at this
      have := (this.1.1 _ (List.mem_map_of_mem hg)).1
      simp at this
      omega
    obtain ⟨l, fits, eq'⟩ := groups_exist r groups separates trips fun g hg inner r' =>
      bodies g hg inner r' fun q hq => by
        obtain ⟨p, hp, k, hk, rfl⟩ := mem_extend_iff.1 hq
        have := spelled p hp
        rw [eq p hp] at this
        exact spelled_ofGroups this.2 _ (List.mem_map_of_mem hg) _ (List.mem_map_of_mem (List.mem_range.2 hk))
    exact ⟨.apply h l, fits, fun p hp => by rw [eq p hp, Value.at_, eq' p hp]⟩

/-! ### The cells of a nest -/

theorem mem_box : ∀ {sizes p : List ℕ}, p ∈ box sizes ↔ List.Forall₂ (· < ·) p sizes
  | [], p => by simp [box]
  | n :: sizes, p => by
    simp only [box, List.mem_flatMap, List.mem_range, List.mem_map, List.forall₂_cons_right_iff, mem_box]
    constructor
    · rintro ⟨k, hk, q, hq, rfl⟩; exact ⟨k, q, hk, hq, rfl⟩
    · rintro ⟨k, q, hk, hq, rfl⟩; exact ⟨k, hk, q, hq, rfl⟩

/-- The first point of a box. -/
theorem first_mem_box : ∀ {sizes : List ℕ}, 0 ∉ sizes → sizes.map (fun _ => 0) ∈ box sizes
  | [], _ => by simp [box]
  | n :: sizes, h => by
    simp only [List.mem_cons, not_or] at h
    exact mem_box.2 (.cons (Nat.pos_of_ne_zero (Ne.symm h.1)) (mem_box.1 (first_mem_box h.2)))

/-- The last point of a box. -/
theorem last_mem_box : ∀ {sizes : List ℕ}, 0 ∉ sizes → sizes.map (· - 1) ∈ box sizes
  | [], _ => by simp [box]
  | n :: sizes, h => by
    simp only [List.mem_cons, not_or] at h
    exact mem_box.2 (.cons (by dsimp only; omega) (mem_box.1 (last_mem_box h.2)))

/-- A box with a point has no size zero. -/
theorem no_empty_size : ∀ {sizes p : List ℕ}, p ∈ box sizes → 0 ∉ sizes
  | [], _, _ => by simp
  | n :: sizes, p, h => by
    obtain ⟨k, q, hk, hq, rfl⟩ := List.forall₂_cons_right_iff.1 (mem_box.1 h)
    simp only [List.mem_cons, not_or]
    exact ⟨by omega, no_empty_size (mem_box.2 hq)⟩

/-- The place of a point of a nest in its buffer. -/
abbrev placeOf (corner point : List ℕ) : List ℤ := List.zipWith (fun c p => ((c + p : ℕ) : ℤ)) corner point

/-- Two points of a box at one place are one point. -/
theorem place_injective : ∀ {corner p q : List ℕ}, p.length = corner.length → q.length = corner.length →
    placeOf corner p = placeOf corner q → p = q
  | [], [], [], _, _, _ => rfl
  | _ :: _, _ :: _, _ :: _, hp, hq, h => by
    simp only [placeOf, List.zipWith_cons_cons, List.cons.injEq] at h
    rw [place_injective (Nat.succ.inj hp) (Nat.succ.inj hq) h.2]
    congr 1; omega

/-- Two boxes are one where the first and the last cell of each are in the other. -/
theorem box_unique : ∀ {c s d t a b a' b' : List ℕ}, c.length = s.length → d.length = t.length → 0 ∉ s → 0 ∉ t →
    List.Forall₂ (· < ·) a t → List.Forall₂ (· < ·) b t → List.Forall₂ (· < ·) a' s → List.Forall₂ (· < ·) b' s →
    placeOf d a = placeOf c (s.map fun _ => 0) →
    placeOf d b = placeOf c (s.map (· - 1)) →
    placeOf c a' = placeOf d (t.map fun _ => 0) →
    placeOf c b' = placeOf d (t.map (· - 1)) →
    c = d ∧ s = t
  | [], [], [], [], _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => ⟨rfl, rfl⟩
  | [], [], _ :: _, _ :: _, _, _, _, _, _, _, _, _, ha, _, _, _, h, _, _, _ => by cases ha; simp at h
  | _ :: _, _ :: _, [], [], _, _, _, _, _, _, _, _, _, _, ha', _, _, _, h, _ => by cases ha'; simp at h
  | _ :: _, _ :: _, _ :: _, _ :: _, _, _, _, _, hc, hd, hs, ht, .cons a as, .cons b bs, .cons a' as', .cons b' bs',
      h₁, h₂, h₃, h₄ => by
    simp only [placeOf, List.map_cons, List.zipWith_cons_cons, List.cons.injEq, List.mem_cons, not_or]
      at h₁ h₂ h₃ h₄ hs ht
    obtain ⟨rfl, rfl⟩ := box_unique (Nat.succ.inj hc) (Nat.succ.inj hd) hs.2 ht.2 as bs as' bs' h₁.2 h₂.2 h₃.2 h₄.2
    exact ⟨by congr 1; omega, by congr 1; omega⟩

/-- What a nest needs for its cells to fix it: its loops are the dimensions of its box, and its indices fit. -/
def Nest.Sound (n : Nest) : Prop :=
  (n.corner.length = n.sizes.length ∧ 0 ∉ n.sizes) ∧ n.value.Fits n.sizes (box n.sizes)

theorem Nest.mem_entries {n : Nest} {e : Cell × Tree} :
    e ∈ n.entries ↔ ∃ p ∈ box n.sizes, (cellOf n.buffer n.corner p, n.value.at_ p) = e := by simp [Nest.entries]

/-- The cells of a nest are one computation of one buffer. -/
theorem Nest.Sound.computation {n : Nest} (h : n.Sound) {e : Cell × Tree} (he : e ∈ n.entries) :
    e.1.buffer = n.buffer ∧ e.2.kind = n.kind := by
  obtain ⟨p, hp, rfl⟩ := Nest.mem_entries.1 he
  exact ⟨rfl, kind_fixed _ _ _ (box_reached _ h.1.2) h.2 _ hp _ (first_mem_box h.1.2)⟩

/-- The entry of a nest at its corner. -/
theorem Nest.Sound.first {n : Nest} (h : n.Sound) :
    (cellOf n.buffer n.corner (n.sizes.map fun _ => 0), n.value.at_ (n.sizes.map fun _ => 0)) ∈ n.entries :=
  Nest.mem_entries.2 ⟨_, first_mem_box h.1.2, rfl⟩

/-- Two nests with the same entries are one. -/
theorem Nest.Sound.unique {n m : Nest} (hn : n.Sound) (hm : m.Sound) (h : ∀ e, e ∈ n.entries ↔ e ∈ m.entries) :
    n = m := by
  obtain ⟨b, c, s, v⟩ := n
  obtain ⟨b', d, t, w⟩ := m
  -- the point of one nest at a cell of the other
  have there : ∀ p ∈ box s, ∃ q ∈ box t, cellOf b' d q = cellOf b c p ∧ w.at_ q = v.at_ p := fun p hp => by
    obtain ⟨q, hq, e⟩ := Nest.mem_entries.1 ((h _).1 (Nest.mem_entries.2 ⟨p, hp, rfl⟩))
    exact ⟨q, hq, Prod.mk.inj e⟩
  have back : ∀ p ∈ box t, ∃ q ∈ box s, cellOf b c q = cellOf b' d p ∧ v.at_ q = w.at_ p := fun p hp => by
    obtain ⟨q, hq, e⟩ := Nest.mem_entries.1 ((h _).2 (Nest.mem_entries.2 ⟨p, hp, rfl⟩))
    exact ⟨q, hq, Prod.mk.inj e⟩
  obtain ⟨⟨hc, hs⟩, fv⟩ := hn
  obtain ⟨⟨hd, ht⟩, fw⟩ := hm
  dsimp only at hc hs fv hd ht fw
  obtain ⟨a₁, h₁, e₁, -⟩ := there _ (first_mem_box hs)
  obtain ⟨a₂, h₂, e₂, -⟩ := there _ (last_mem_box hs)
  obtain ⟨a₃, h₃, e₃, -⟩ := back _ (first_mem_box ht)
  obtain ⟨a₄, h₄, e₄, -⟩ := back _ (last_mem_box ht)
  simp only [cellOf, Cell.mk.injEq] at e₁ e₂ e₃ e₄
  obtain ⟨rfl, rfl⟩ := box_unique hc hd hs ht (mem_box.1 h₁) (mem_box.1 h₂) (mem_box.1 h₃) (mem_box.1 h₄)
    e₁.2 e₂.2 e₃.2 e₄.2
  obtain rfl := e₁.1
  rw [value_unique v w s (box s) (box_reached s hs) fv fw fun p hp => ?_]
  obtain ⟨q, hq, cell, tree⟩ := there p hp
  have length : ∀ {p}, p ∈ box s → p.length = c.length := fun hp => (mem_box.1 hp).length_eq.trans hc.symm
  rw [← tree, place_injective (length hq) (length hp) (Cell.mk.inj cell).2]

/-! ### The nests of a table -/

theorem mem_table {F : NormalKernel} {e : Cell × Tree} : e ∈ F.table ↔ ∃ n ∈ F.nests, e ∈ n.entries := by
  simp [NormalKernel.table, sortBy]

theorem IsNormal.sound {F : NormalKernel} (h : IsNormal F) {n : Nest} (hn : n ∈ F.nests) : n.Sound :=
  ⟨h.loops n hn, h.indices n hn⟩

/-- A nest of a normal kernel holds all the cells of its buffer that are its computation. -/
theorem IsNormal.mem_entries {F : NormalKernel} (h : IsNormal F) {n : Nest} (hn : n ∈ F.nests) {e : Cell × Tree} :
    e ∈ n.entries ↔ e ∈ F.table ∧ e.1.buffer = n.buffer ∧ e.2.kind = n.kind := by
  refine ⟨fun he => ⟨mem_table.2 ⟨n, hn, he⟩, (h.sound hn).computation he⟩, fun ⟨he, buffer, kind⟩ => ?_⟩
  obtain ⟨m, hm, he⟩ := mem_table.1 he
  obtain ⟨buffer', kind'⟩ := (h.sound hm).computation he
  by_cases same : m = n
  · exact same ▸ he
  · have apart := h.apart.imp (S := fun n m => ¬(n.buffer = m.buffer ∧ n.kind = m.kind)) fun h e => h e.1 e.2
    have : Std.Symm fun n m : Nest => ¬(n.buffer = m.buffer ∧ n.kind = m.kind) :=
      ⟨fun _ _ h e => h ⟨e.1.symm, e.2.symm⟩⟩
    exact absurd ⟨buffer'.symm.trans buffer, kind'.symm.trans kind⟩ (apart.forall hm hn same)

/-- With one table, every nest of one kernel is a nest of the other. -/
theorem nests_subset {F G : NormalKernel} (hF : IsNormal F) (hG : IsNormal G) (table : F.table = G.table)
    {n : Nest} (hn : n ∈ F.nests) : n ∈ G.nests := by
  have first := (hF.sound hn).first
  obtain ⟨m, hm, he⟩ := mem_table.1 (table ▸ mem_table.2 ⟨n, hn, first⟩)
  obtain ⟨buffer, kind⟩ := (hF.sound hn).computation first
  obtain ⟨buffer', kind'⟩ := (hG.sound hm).computation he
  rwa [(hF.sound hn).unique (hG.sound hm) fun e => by
    rw [hF.mem_entries hn, hG.mem_entries hm, table, ← buffer, ← kind, ← buffer', ← kind']]

theorem nests_unique : Statement.nests_unique := by
  intro F G hF hG _ table
  have nodup : ∀ {F : NormalKernel}, IsNormal F → F.nests.Nodup := fun h =>
    h.order.imp fun lt e => by subst e; exact List.lt_irrefl _ lt
  refine List.Perm.eq_of_pairwise (fun n m _ _ h h' => absurd (List.lt_trans h h') (List.lt_irrefl _))
    hF.order hG.order ?_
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

theorem sortBy_perm {α : Type} (code : α → List ℤ) (l : List α) : (sortBy code l).Perm l := List.mergeSort_perm _ _

/-- What is sorted by a code stands in the order of the codes. -/
theorem sorted_pairwise {α β : Type} [LinearOrder β] (code : α → List β) (l : List α) :
    (l.mergeSort fun a b => code a ≤ code b).Pairwise fun a b => code a ≤ code b := by
  simpa using List.pairwise_mergeSort (le := fun a b => decide (code a ≤ code b))
    (fun a b c h h' => by simp only [decide_eq_true_eq] at *; exact List.le_trans h h')
    (fun a b => by simpa using List.le_total _ _) l

/-- A list is its parts by a key, one after the other. -/
theorem parts_perm {α β : Type} [DecidableEq β] {l : List α} (nodup : l.Nodup) (key : α → β) :
    ((l.map key).dedup.flatMap fun k => l.filter (key · = k)).Perm l := by
  refine (List.perm_ext_iff_of_nodup (List.nodup_flatMap.2 ⟨fun _ _ => nodup.filter _, ?_⟩) nodup).2 fun a => ?_
  · refine (List.nodup_dedup _).imp fun ne a ha hb => ne ?_
    simp only [List.mem_filter, decide_eq_true_eq] at ha hb
    exact ha.2.symm.trans hb.2
  · simp only [List.mem_flatMap, List.mem_dedup, List.mem_map, List.mem_filter, decide_eq_true_eq]
    exact ⟨fun ⟨_, _, h, _⟩ => h, fun h => ⟨_, ⟨a, h, rfl⟩, h, rfl⟩⟩

theorem nests_exist : Statement.nests_exist := by
  intro K wf scope
  obtain ⟨cells, spells⟩ := table_cells wf
  have nodup : ((table K).map Prod.fst).Nodup := cells.nodup_iff.2 (outputCells_nodup wf)
  have one : ∀ {d e}, d ∈ table K → e ∈ table K → d.1 = e.1 → d = e := fun hd he h =>
    List.inj_on_of_nodup_map nodup hd he h
  let key (e : Cell × Tree) := (e.1.buffer, e.2.kind)
  -- the cells of one computation are the entries of one nest
  have nest : ∀ k ∈ ((table K).map key).dedup, ∃ n : Nest, n.Sound ∧ n.buffer = k.1 ∧
      ((table K).filter (key · = k)).Perm n.entries := fun k hk => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 (List.mem_dedup.1 hk)
    obtain ⟨corner, sizes, family, length, splits, perm⟩ := scope e he
    have perm : ((table K).filter (key · = key e)).Perm
        ((box sizes).map fun p => (cellOf e.1.buffer corner p, family p)) := by simpa [key] using perm
    have sizes_pos : 0 ∉ sizes := by
      obtain ⟨p, hp, _⟩ := List.mem_map.1 (perm.mem_iff.1 (List.mem_filter.2 ⟨he, by simp⟩))
      exact no_empty_size hp
    obtain ⟨v, fits, eq⟩ := value_exists sizes (box sizes) family (box_reached _ sizes_pos) splits fun p hp => by
      obtain ⟨t, ht⟩ := spells _ (List.mem_of_mem_filter (perm.mem_iff.2 (List.mem_map_of_mem hp)))
      exact (show family p = spell t from ht) ▸ (spell_spelled t).2
    refine ⟨⟨e.1.buffer, corner, sizes, v⟩, ⟨⟨length, sizes_pos⟩, fits⟩, rfl, ?_⟩
    rwa [Nest.entries, List.map_congr_left fun p hp => by rw [eq p hp]]
  have : Inhabited Nest := ⟨⟨0, [], [], .cell 0 []⟩⟩
  choose! f sound buffer entries using nest
  have kind : ∀ k ∈ ((table K).map key).dedup, (f k).kind = k.2 := fun k hk => by
    have first := (sound k hk).first
    have same := of_decide_eq_true (List.mem_filter.1 ((entries k hk).mem_iff.2 first)).2
    exact ((sound k hk).computation first).2.symm.trans (congrArg Prod.snd same)
  let code (n : Nest) : List ℕ := n.buffer :: n.corner
  let nests := (((table K).map key).dedup.map f).mergeSort fun n m => code n ≤ code m
  have perm : nests.Perm (((table K).map key).dedup.map f) := List.mergeSort_perm _ _
  have mem : ∀ {n}, n ∈ nests → ∃ k ∈ ((table K).map key).dedup, f k = n := fun hn =>
    List.mem_map.1 (perm.mem_iff.1 hn)
  -- the nests hold the table
  have all : (nests.flatMap Nest.entries).Perm (table K) := by
    refine (perm.flatMap_right _).trans (.trans ?_ (parts_perm nodup.of_map key))
    rw [List.flatMap_map]
    exact List.Perm.flatMap_left _ fun k hk => (entries k hk).symm
  have inside : ∀ {n}, n ∈ nests → ∀ e ∈ n.entries, e ∈ table K := fun hn e he =>
    all.mem_iff.1 (List.mem_flatMap.2 ⟨_, hn, he⟩)
  -- two nests are two computations, so they are at two corners
  have apart : nests.Pairwise fun n m => ¬(n.buffer = m.buffer ∧ n.kind = m.kind) := by
    refine (perm.pairwise_iff fun h e => h ⟨e.1.symm, e.2.symm⟩).2 (List.pairwise_map.2 ?_)
    refine (List.nodup_dedup _).imp_of_mem fun {k l} hk hl ne e => ne ?_
    rw [buffer k hk, buffer l hl, kind k hk, kind l hl] at e
    exact Prod.ext e.1 e.2
  have sorted : nests.Pairwise fun n m => code n ≤ code m := sorted_pairwise code _
  have sound' : ∀ {n}, n ∈ nests → n.Sound := fun hn => by obtain ⟨k, hk, rfl⟩ := mem hn; exact sound k hk
  refine ⟨nests, ⟨fun n hn => (sound' hn).1, (all.map _).trans cells, apart.imp fun h e e' => h ⟨e, e'⟩, ?_,
    fun n hn p hp => ?_, fun n hn => (sound' hn).2⟩, ?_⟩
  · refine (sorted.and apart).imp_of_mem fun {n m} hn hm ⟨le, ne⟩ => Std.lt_of_le_of_ne le fun e => ne ?_
    have hn' := (sound' hn).first
    have hm' := (sound' hm).first
    obtain ⟨b, c⟩ := List.cons.inj e
    have length : n.sizes.map (fun _ => 0) = m.sizes.map fun _ => 0 := by
      simp only [List.map_const', ← (sound' hn).1.1, ← (sound' hm).1.1, c]
    have same := one (inside hn _ hn') (inside hm _ hm') (by simp only [b, c, length])
    exact ⟨b, by rw [← ((sound' hn).computation hn').2, ← ((sound' hm).computation hm').2, same]⟩
  · obtain ⟨t, ht⟩ := spells _ (inside hn _ (Nest.mem_entries.2 ⟨p, hp, rfl⟩))
    exact (show n.value.at_ p = spell t from ht) ▸ spell_spelled t
  · refine List.Perm.eq_of_pairwise (fun a b ha hb h h' => ?_) (sorted_pairwise _ _) (sorted_pairwise _ _)
      ((sortBy_perm _ _).trans all)
    have ha := all.mem_iff.1 ((sortBy_perm _ _).mem_iff.1 ha)
    have e := List.cons.inj (List.le_antisymm h h')
    obtain ⟨⟨_, _⟩, _⟩ := a
    obtain ⟨⟨_, _⟩, _⟩ := b
    exact one ha hb (by simpa using e)

end NormalForm
