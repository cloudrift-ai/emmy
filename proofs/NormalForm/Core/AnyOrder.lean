import Mathlib.Logic.Function.Basic
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.List.Nodup

/-!
# A body runs in the order written, and computes its table

A machine runs the stores of a body one after another, and a load of a stored cell reads what is there by then. If each load
stands behind the store of its cell, that is the stored value. So every such order leaves one table.
-/

namespace NormalForm.Core

variable {σ C V : Type}

/-- The table after a run. Each step stores its value, computed from the table as it is by then. A step is a store at one trip of
each loop around it. -/
def run [DecidableEq C] (cell : σ → C) (value : σ → (C → V) → V) (steps : List σ) (T : C → V) : C → V :=
  steps.foldl (fun T x => Function.update T (cell x) (value x T)) T

/-- **Every load is behind its store:** no step loads a cell that the step itself or a later one stores. -/
def Behind (cell : σ → C) (loads : σ → C → Prop) (steps : List σ) : Prop :=
  ∀ x later, x :: later <:+ steps → ∀ c, loads x c → c ∉ (x :: later).map cell

section
variable [DecidableEq C] {cell : σ → C} {value : σ → (C → V) → V} {loads : σ → C → Prop}

theorem run_off {c : C} : ∀ {L : List σ} (T : C → V), c ∉ L.map cell → run cell value L T c = T c
  | [], _, _ => rfl
  | _ :: L, _, h => (run_off (L := L) _ (List.not_mem_of_not_mem_cons h)).trans
    (Function.update_of_ne (List.ne_of_not_mem_cons h) _ _)

variable (reads : ∀ x T U, (∀ c, loads x c → T c = U c) → value x T = value x U)
include reads

/-- **The table of a run solves the equations of its steps:** each cell holds the value that its step has in that table. -/
theorem run_solves : ∀ {L : List σ} (T : C → V), (L.map cell).Nodup → Behind cell loads L →
    ∀ x ∈ L, run cell value L T (cell x) = value x (run cell value L T)
  | y :: L, T, once, behind, x, hx => by
    rcases List.mem_cons.1 hx with rfl | hx
    · exact (run_off (L := L) _ (List.nodup_cons.1 once).1).trans ((Function.update_self ..).trans
        (reads _ _ _ fun c hc => (run_off (L := x :: L) T (behind x L List.suffix_rfl c hc)).symm))
    · exact run_solves (L := L) _ (List.nodup_cons.1 once).2 (fun x L' h => behind x L' (h.trans (List.suffix_cons ..))) x hx

/-- The equations have one solution. -/
theorem solves_once {T U : C → V} : ∀ {L : List σ}, Behind cell loads L →
    (∀ c ∉ L.map cell, T c = U c) → (∀ x ∈ L, T (cell x) = value x T) → (∀ x ∈ L, U (cell x) = value x U) → T = U
  | [], _, off, _, _ => funext fun c => off c (by simp)
  | y :: L, behind, off, hT, hU => by
    have here : T (cell y) = U (cell y) := by
      rw [hT y List.mem_cons_self, hU y List.mem_cons_self, reads _ _ _ fun c hc => off c (behind y L List.suffix_rfl c hc)]
    refine solves_once (L := L) (fun x L' h => behind x L' (h.trans (List.suffix_cons ..))) (fun c hc => ?_)
      (fun x hx => hT x (List.mem_cons_of_mem _ hx)) fun x hx => hU x (List.mem_cons_of_mem _ hx)
    by_cases e : c = cell y
    exacts [e ▸ here, off c (by simp [e, hc])]

/-- **Any order in which every load is behind its store computes one table.** No two steps store one cell, and `loads` has every cell
that a value reads. -/
theorem any_order {L M : List σ} (same : L.Perm M) (once : (L.map cell).Nodup) (hL : Behind cell loads L) (hM : Behind cell loads M) :
    run cell value L = run cell value M := funext fun T => by
  have cells c : c ∈ M.map cell ↔ c ∈ L.map cell := (same.map cell).mem_iff.symm
  refine solves_once reads hL (fun c hc => ?_) (run_solves reads T once hL) fun x hx =>
    run_solves reads T ((same.map cell).nodup_iff.1 once) hM x (same.mem_iff.1 hx)
  rw [run_off T hc, run_off T ((cells c).not.2 hc)]

end

end NormalForm.Core
