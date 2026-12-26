import NormalForm.Index
import NormalForm.Terms

/-!
# Steps 3 to 5. The reductions, the ranges and the nests are fixed

The proofs of steps 3 to 5 of `Statements`.
-/

namespace NormalForm

open Statement (Reached)

/-! ### Points -/

theorem mem_extend {points : List (List ℕ)} {count : List ℕ → ℕ} {q : List ℕ} :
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
    exact ⟨p ++ [0], mem_extend.2 ⟨p, hp, 0, (bounds p hp).1, rfl⟩⟩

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
      obtain ⟨p, hp, k, hk, rfl⟩ := mem_extend.1 hq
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
      mem_extend.2 ⟨p, hp, 0, by have := bounds p hp; omega, rfl⟩
    simp only [Value.at_.ofGroups, Tree.kind.ofGroups, first p hp, first q hq,
      kind_fixed v _ _ (Reached.inside r bounds full) fv _ (inside p hp) _ (inside q hq),
      groups_kind l extents points r hl p hp q hq]

end

theorem value_exists : Statement.value_exists := sorry

theorem nests_unique : Statement.nests_unique := sorry

theorem nests_exist : Statement.nests_exist := sorry

end NormalForm
