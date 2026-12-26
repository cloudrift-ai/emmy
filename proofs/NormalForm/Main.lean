import NormalForm.Roll

/-!
# The two theorems

The proofs of uniqueness and of existence. Each is the last link from step 5: a normal kernel is its buffers and its
nests, a normal form has the buffers of its kernel, and step 5 gives the nests.
-/

namespace NormalForm

/-- Two normal kernels over the same buffers with one table are one kernel: their nests are the same (step 5). -/
theorem normal_unique {F G : NormalKernel} (hF : IsNormal F) (hG : IsNormal G) (inputs : F.inputs = G.inputs)
    (outputs : F.outputs = G.outputs) (table : F.table = G.table) : F = G := by
  have nests := nests_unique F G hF hG outputs table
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

/-- Every kernel in scope has a normal form: the nests of step 5 over the buffers of the kernel. -/
theorem existence : Statement.existence := by
  intro K wellFormed inScope
  obtain ⟨nests, normal, table⟩ := nests_exist K wellFormed inScope
  exact ⟨⟨K.inputs, K.outputs, nests⟩, normal, rfl, rfl, table⟩

end NormalForm
