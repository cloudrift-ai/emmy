import Mathlib.Order.Setoid.Basic
import Mathlib.Data.Set.Function
import Mathlib.Data.Int.ModEq
import Mathlib.Tactic.Ring

/-!
# What the arguments of a value say

`S` is the set of trips, and `f` takes a trip to its arguments. All that the arguments say of the trip is which trips they
do not tell apart. That is a partition of the trips, the kernel of `f` on `S`. Parameters are any names for its classes.
Work does not repeat exactly when every class is one trip, `S.InjOn f`. So "is it repeated work" asks whether the set of
pairs `x ≠ y` with `f x = f y` is empty.
-/

namespace NormalForm.Core

variable {α β γ : Type}

/-- The partition of the trips `S` that the arguments `f` make. -/
abbrev partition (S : Set α) (f : α → β) : Setoid S := Setoid.ker (S.domRestrict f)

lemma partition_eq {S : Set α} {f : α → β} {g : α → γ} :
    partition S f = partition S g ↔ ∀ x ∈ S, ∀ y ∈ S, f x = f y ↔ g x = g y := by
  simp [Setoid.ext_iff, Setoid.ker_def]

/-- **Parameters.** Two families of arguments make one partition exactly when each is computed from the other. -/
theorem same_partition [Nonempty β] [Nonempty γ] {S : Set α} {f : α → β} {g : α → γ} :
    partition S f = partition S g ↔ (∃ u : γ → β, S.EqOn (u ∘ g) f) ∧ ∃ v : β → γ, S.EqOn (v ∘ f) g := by
  have back {β γ : Type} [Nonempty γ] {f : α → β} {g : α → γ} :
      (∃ v : β → γ, S.EqOn (v ∘ f) g) ↔ ∀ x ∈ S, ∀ y ∈ S, f x = f y → g x = g y := by
    refine Iff.trans ?_ ((Function.factorsThrough_iff (f := S.domRestrict f) (S.domRestrict g)).symm.trans ?_)
    · exact exists_congr fun v => ⟨fun h => funext fun x => (h x.2).symm, fun h x hx => (congrFun h ⟨x, hx⟩).symm⟩
    · simp [Function.FactorsThrough]
  simp only [partition_eq, back, ← forall_and, ← iff_def']

/-- So arguments may be replaced, and whether work repeats stays. -/
theorem injOn_of_partition {S : Set α} {f : α → β} {g : α → γ} (h : partition S f = partition S g) :
    S.InjOn f ↔ S.InjOn g :=
  forall₂_congr fun x hx => forall₂_congr fun y hy => by rw [partition_eq.1 h x hx y hy]

/-- **Coordinates that no argument reads together are asked one by one,** each over its own set. -/
theorem injOn_pi {ι : Type} {A B : ι → Type} {S : ∀ i, Set (A i)} (some : (Set.univ.pi S).Nonempty)
    (f : ∀ i, A i → B i) : (Set.univ.pi S).InjOn (fun x i => f i (x i)) ↔ ∀ i, (S i).InjOn (f i) := by
  classical
  refine ⟨fun h i x hx y hy same => ?_, fun h x hx y hy same =>
    funext fun i => h i (hx i trivial) (hy i trivial) (congrFun same i)⟩
  obtain ⟨z, hz⟩ := some
  have mem {w} (hw : w ∈ S i) : Function.update z i w ∈ Set.univ.pi S := (Set.update_mem_pi_iff_of_mem hz).2 fun _ => hw
  simpa using congrFun (h (mem hx) (mem hy) (funext fun j => by
    obtain rfl | ne := eq_or_ne j i
    · simpa using same
    · simp [ne])) i

/-! ### Four uses -/

theorem line_injective {a : ℤ} (b : ℤ) (h : a ≠ 0) : (fun v => a * v + b).Injective :=
  (add_left_injective b).comp (mul_right_injective₀ h)

theorem quotient_injective (D : ℤ) : (fun v : ℤ => (v / D, v % D)).Injective :=
  Function.LeftInverse.injective (g := fun p => D * p.1 + p.2) fun v => Int.mul_ediv_add_emod v D

/-- A flat index of two parts, the second below its range. A flat index of more parts is this again. -/
theorem flat_injOn (D : ℤ) : {p : ℤ × ℤ | 0 ≤ p.2 ∧ p.2 < D}.InjOn fun p => D * p.1 + p.2 :=
  Set.LeftInvOn.injOn (f₁' := fun v => (v / D, v % D)) fun _ ⟨low, high⟩ =>
    Prod.ext_iff.2 ((Int.ediv_emod_unique (low.trans_lt high)).2 ⟨add_comm _ _, low, high⟩)

/-- The digits of a number to the bases of the list, the lowest first, and then what is left above them. -/
def digits : List ℤ → ℤ → List ℤ
  | [], v => [v]
  | D :: more, v => v % D :: digits more (v / D)

theorem digits_injective : ∀ bases, (digits bases).Injective
  | [] => fun v w h => by simpa [digits] using h
  | D :: more => fun v w h => by
    obtain ⟨low, high⟩ := List.cons.inj h
    exact quotient_injective D (Prod.ext (digits_injective more high) low)

end NormalForm.Core
