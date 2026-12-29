import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.Linarith

/-!
# When a key of a few values tells two functions apart

A fingerprint runs a kernel at a few places and hashes what it finds. Here that is stated once, for any function. A kernel is
read as a **cut**, which says how its domain falls into pieces, and a **value** at each point. The key has a mark of the cut,
and the hashed values at the places that the cut asks for. `one_key` says when that is enough.

A trip of a loop is no input of the function that a kernel computes, since a sum binds it. So a key that reads the trips of a loop
reads the text. Two spellings of one function with two cuts have two keys, which is a lost match
and never a wrong one.
-/

namespace NormalForm.Core

open Set

variable {X V D M H : Type*}

/-- `T` is a test set on `S` for the functions `C`: two of them that agree on `T` agree on `S`. -/
def Tells (T S : Set X) (C : Set (X → V)) : Prop := ∀ f ∈ C, ∀ g ∈ C, EqOn f g T → EqOn f g S

/-- A kernel as it is read. -/
structure Reading (X V D : Type*) where
  cut : D
  value : X → V

/-- The key: the mark of the cut, and each place with the hash of the value there. -/
def key (mark : D → M) (places : D → Set X) (hash : X → V → H) (r : Reading X V D) : M × Set (X × H) :=
  (mark r.cut, (fun x => (x, hash x (r.value x))) '' places r.cut)

/-- **The general theorem.** Two readings have one key exactly where they have one cut and one function on its domain. -/
theorem one_key {mark : D → M} {T S : D → Set X} {hash : X → V → H} {C : D → Set (X → V)} {allowed : Set D}
    (cuts : ∀ d ∈ allowed, ∀ e ∈ allowed, mark d = mark e → T d = T e → d = e)
    (tells : ∀ d ∈ allowed, Tells (T d) (S d) (C d)) (inside : ∀ d ∈ allowed, T d ⊆ S d)
    (apart : ∀ d ∈ allowed, ∀ f ∈ C d, ∀ g ∈ C d, ∀ x ∈ T d, hash x (f x) = hash x (g x) → f x = g x)
    {p q : Reading X V D} (hp : p.cut ∈ allowed ∧ p.value ∈ C p.cut) (hq : q.cut ∈ allowed ∧ q.value ∈ C q.cut) :
    key mark T hash p = key mark T hash q ↔ p.cut = q.cut ∧ EqOn p.value q.value (S p.cut) := by
  obtain ⟨d, f⟩ := p
  obtain ⟨e, g⟩ := q
  simp only [key, Prod.mk.injEq]
  constructor
  · rintro ⟨marks, same⟩
    have places : T d = T e := by simpa only [image_image, image_id'] using congrArg (Prod.fst '' ·) same
    obtain rfl := cuts d hp.1 e hq.1 marks places
    refine ⟨rfl, tells d hp.1 f hp.2 g hq.2 fun x hx => ?_⟩
    obtain ⟨y, hy, eq⟩ := same ▸ mem_image_of_mem _ hx
    obtain ⟨rfl, eq⟩ := Prod.mk.inj eq
    exact apart d hp.1 f hp.2 g hq.2 y hx eq.symm
  · rintro ⟨rfl, same⟩
    exact ⟨rfl, image_congr fun x hx => by rw [same (inside d hp.1 hx)]⟩

/-- **A fixed set of places does not do.** Places that are the same for every threshold tell all thresholds only if every
point is one of the places. -/
theorem fixed_misses {T S : Set ℤ} {u v : V} (ne : u ≠ v) :
    Tells T S (range fun (c x : ℤ) => if x < c then u else v) ↔ S ⊆ T := by
  refine ⟨fun tells x hx => by_contra fun no => ?_, fun sub f _ g _ same => same.mono sub⟩
  refine ne ?_
  have := tells _ ⟨x + 1, rfl⟩ _ ⟨x, rfl⟩ (fun y hy => ?_) hx
  · simpa using this
  · have : y ≠ x := fun h => no (h ▸ hy)
    exact if_congr (by omega) rfl rfl

end NormalForm.Core
