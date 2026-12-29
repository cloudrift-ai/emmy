import NormalForm.Core.Hash
import NormalForm.Core.TestSets

/-!
# When a key decides for a value inside a kernel

A value inside a kernel is a function of the coordinates that no loop of it binds. At each point of them it is a term: every operand is
put in and every trip of its folds is written out. Two such values stand in one kernel, so a name means the same in both, and nothing has
to be matched. The key has these coordinates, by their names, and the hash of the term at a few points.

`key_decides` is `one_key` of `Core/TestSets` for that. It does not say which points are taken: `Tells` is what is asked of them.
-/
namespace NormalForm.Core.Hash
open Set
open NormalForm.Terms (Meaning)
variable {X D V : Type} [AddCommGroup V] [Module ℚ V]

/-- **Equal keys, one value.** `cut` holds the free coordinates by their names, and all that the points are chosen by. The points have to be
a test set for the class of the two values, and the hash has to tell the two terms at each point: a chance, where values are numbers. -/
theorem key_decides (A : Model V) {T S : D → Set X} {C : D → Set (X → Meaning)} (tells : ∀ d, Tells (T d) (S d) (C d))
    (inside : ∀ d, T d ⊆ S d)
    {p q : Reading X Term D} (hp : (fun x => Meaning.mk (p.value x)) ∈ C p.cut) (hq : (fun x => Meaning.mk (q.value x)) ∈ C q.cut)
    (apart : ∀ x ∈ T p.cut, A.hash (p.value x) = A.hash (q.value x) → Equal (p.value x) (q.value x)) :
    key id T (fun _ => A.hash) p = key id T (fun _ => A.hash) q ↔ p.cut = q.cut ∧ ∀ x ∈ S p.cut, Equal (p.value x) (q.value x) := by
  obtain ⟨d, f⟩ := p
  obtain ⟨e, g⟩ := q
  by_cases h : d = e
  · subst h
    have := one_key (mark := id) (T := T) (S := S) (hash := fun _ => Quotient.lift A.hash fun _ _ => A.one_hash)
      (C := fun _ => {u | u ∈ C d ∧ (u = (fun x => Meaning.mk (f x)) ∨ u = fun x => Meaning.mk (g x))})
      (allowed := {d}) (fun _ _ _ _ h _ => h)
      (by rintro _ rfl u hu v hv; exact tells _ u hu.1 v hv.1) (fun _ _ => inside _)
      (by
        rintro _ rfl u ⟨-, rfl | rfl⟩ v ⟨-, rfl | rfl⟩ x hx same
        exacts [rfl, Meaning.mk_eq.2 (apart x hx same), (Meaning.mk_eq.2 (apart x hx same.symm)).symm, rfl])
      (p := ⟨d, fun x => Meaning.mk (f x)⟩) (q := ⟨d, fun x => Meaning.mk (g x)⟩) ⟨rfl, hp, .inl rfl⟩ ⟨rfl, hq, .inr rfl⟩
    exact this.trans (and_congr_right fun _ => forall₂_congr fun _ _ => Meaning.mk_eq)
  · exact iff_of_false (fun same => h (congrArg Prod.fst same)) fun same => h same.1

/-- **With every point taken and symbols for values, a key is exact,** and nothing is asked of the two values. -/
theorem every_point (S : D → Set X) (p q : Reading X Term D) :
    key id S (fun _ => symbols.hash) p = key id S (fun _ => symbols.hash) q ↔
      p.cut = q.cut ∧ ∀ x ∈ S p.cut, Equal (p.value x) (q.value x) :=
  key_decides symbols (C := fun _ => univ) (fun _ _ _ _ _ h => h) (fun _ => Subset.rfl) trivial trivial fun _ _ => (symbols_exact _ _).1

/-- **So one stands for the other** in every larger value, as an operand does in a function. -/
theorem put_in {α : Type} {f g : α → Term} (one : ∀ a, Equal (f a) (g a)) (e : Expr α) : Equal (fill f e) (fill g e) := by
  rw [← symbols_exact, Model.hash, Model.eval_fill, Model.eval_fill]
  exact congrArg (symbols.eval · e) (funext fun a => (symbols_exact _ _).2 (one a))

end NormalForm.Core.Hash
