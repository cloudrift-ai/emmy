import NormalForm.Roll

/-!
# The theorems

The proofs of uniqueness and of existence. Each is the last link from step 5: a normal kernel is its buffers and its
nests, a normal form has the buffers of its kernel, and step 5 gives the nests. Uniqueness by the laws is uniqueness
with step 1: two tables are the same exactly when the terms of every cell are equal by the laws.
-/

namespace NormalForm

-- the order of codes is that of Lean, as in the definitions, and not Mathlib's
attribute [-instance] List.LE' List.instLinearOrder

/-- Two normal kernels over the same buffers with one table are one kernel: their nests are the same (step 5). -/
theorem normal_unique {F G : NormalKernel} (hF : IsNormal F) (hG : IsNormal G) (inputs : F.inputs = G.inputs)
    (outputs : F.outputs = G.outputs) (table : F.table = G.table) : F = G := by
  have nests := nests_unique F G hF hG table
  cases F
  cases G
  simp_all

/-- Two kernels compute the same thing exactly when their normal forms are the same. -/
theorem uniqueness : Statement.uniqueness := by
  intro K L F G hF hG
  constructor
  · -- a normal form has the buffers and the table of its kernel, so `F` and `G` agree on both
    rintro ⟨inputs, outputs, table⟩
    exact normal_unique hF.normal hG.normal (by rw [hF.inputs, hG.inputs, inputs])
      (by rw [hF.outputs, hG.outputs, outputs]) (by rw [hF.table, hG.table, table])
  · -- one normal form gives both kernels its buffers and its table
    rintro rfl
    exact ⟨hF.inputs.symm.trans hG.inputs, hF.outputs.symm.trans hG.outputs, hF.table.symm.trans hG.table⟩

/-- Every well-formed kernel has a normal form, the nests of step 5 over its buffers, and no other. -/
theorem existence : Statement.existence := by
  intro K wellFormed
  obtain ⟨nests, normal, table⟩ := nests_exist K wellFormed
  have form : NormalOf K ⟨K.inputs, K.outputs, nests⟩ := ⟨normal, rfl, rfl, table⟩
  exact ⟨_, form, fun F hF => (uniqueness K K F _ hF form).1 ⟨rfl, rfl, rfl⟩⟩

/-- Two well-formed kernels over the same output buffers have one table exactly when the terms of every output cell are
equal by the laws. -/
theorem table_iff {K L : Kernel} (hK : K.WellFormed) (hL : L.WellFormed) (outputs : K.outputs = L.outputs) :
    (∀ k ∈ K.run, ∀ l ∈ L.run, ∀ c x y, (c, x) ∈ k → (c, y) ∈ l → Equal x y) ↔ table K = table L := by
  obtain ⟨k, runK, cellsK⟩ := hK.runs
  obtain ⟨l, runL, cellsL⟩ := hL.runs
  have cells : (k.map Prod.fst).Perm (l.map Prod.fst) :=
    cellsK.trans (by simpa only [Kernel.outputCells, outputs] using cellsL.symm)
  have nodupK : (k.map Prod.fst).Nodup := cellsK.nodup_iff.2 (outputCells_nodup hK)
  have nodupL : (l.map Prod.fst).Nodup := cellsL.nodup_iff.2 (outputCells_nodup hL)
  let spelled (e : Cell × Term) : Cell × Tree := (e.1, spell e.2)
  have tableK : table K = inOrder k := by simp [table, Option.mem_def.1 runK]
  have tableL : table L = inOrder l := by simp [table, Option.mem_def.1 runL]
  have permK : (inOrder k).Perm (k.map spelled) := Terms.sortBy_perm _ _
  have permL : (inOrder l).Perm (l.map spelled) := Terms.sortBy_perm _ _
  rw [tableK, tableL]
  constructor
  · intro equal
    have equal := equal k runK l runL
    -- both hold the same cells, once each, with one spelling
    have perm : (k.map spelled).Perm (l.map spelled) := by
      have nodup : ∀ {m : List (Cell × Term)}, (m.map Prod.fst).Nodup → (m.map spelled).Nodup := fun h =>
        .of_map Prod.fst (by simpa [spelled, Function.comp_def] using h)
      refine (List.perm_ext_iff_of_nodup (nodup nodupK) (nodup nodupL)).2 fun e => ?_
      simp only [List.mem_map]
      constructor
      · rintro ⟨⟨c, x⟩, hx, rfl⟩
        obtain ⟨⟨_, y⟩, hy, rfl⟩ := List.mem_map.1 (cells.mem_iff.1 (List.mem_map_of_mem hx))
        exact ⟨_, hy, Prod.ext rfl ((spell_iff _ _).1 (equal _ _ _ hx hy)).symm⟩
      · rintro ⟨⟨c, y⟩, hy, rfl⟩
        obtain ⟨⟨_, x⟩, hx, rfl⟩ := List.mem_map.1 (cells.mem_iff.2 (List.mem_map_of_mem hy))
        exact ⟨_, hx, Prod.ext rfl ((spell_iff _ _).1 (equal _ _ _ hx hy))⟩
    -- and the order of the cells is fixed
    refine Terms.sortBy_unique (permL.trans perm.symm) (Terms.sortBy_sorted _ _) fun a ha b hb e => ?_
    have e := List.cons.inj e
    refine List.inj_on_of_nodup_map (f := Prod.fst) (by simpa [spelled, Function.comp_def] using nodupK) ha hb ?_
    obtain ⟨⟨_, _⟩, _⟩ := a
    obtain ⟨⟨_, _⟩, _⟩ := b
    simpa using e
  · -- a cell stands once in `l`, so the entry of `x` in the one table is that of `y`
    intro same k' hk l' hl c x y hx hy
    obtain rfl := Option.mem_unique runK hk
    obtain rfl := Option.mem_unique runL hl
    have mem : spelled (c, x) ∈ l.map spelled := permL.mem_iff.1 (same ▸ permK.mem_iff.2 (List.mem_map_of_mem hx))
    obtain ⟨⟨c', y'⟩, hy', e⟩ := List.mem_map.1 mem
    obtain ⟨rfl, e⟩ := Prod.mk.inj e
    obtain ⟨-, rfl⟩ := Prod.mk.inj (List.inj_on_of_nodup_map nodupL hy' hy rfl)
    exact (spell_iff _ _).2 e.symm

/-- The terms of every output cell are equal by the laws exactly when the normal forms are the same. -/
theorem uniqueness_by_laws : Statement.uniqueness_by_laws := fun K L F G hK hL inputs outputs hF hG =>
  (table_iff hK hL outputs).trans
    (.trans ⟨fun table => ⟨inputs, outputs, table⟩, fun same => same.2.2⟩ (uniqueness K L F G hF hG))

end NormalForm
