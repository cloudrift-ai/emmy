import Mathlib.Data.Set.Lattice.Image
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
# When a key of a few values tells two functions apart

A fingerprint runs a kernel at a few places and hashes what it finds. Here that is stated once, for any function. A kernel is
read as a **cut**, which says how its domain falls into pieces, and a **value** at each point. The key has a mark of the cut,
and the hashed values at the places that the cut asks for. `one_key` says when that is enough.

A trip of a loop is no input of the function that a kernel computes, since a sum binds it. So a key that takes some trips, or
that cuts a loop by its tests, reads the text. Two spellings of one function with two cuts have two keys, which is a lost match
and never a wrong one.
-/

namespace NormalForm.Core

open Set

variable {X V D M H ι : Type*}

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

/-- **Pieces.** Places that tell the functions of each piece tell the functions that are made of such pieces. -/
theorem pieces_tell {T S : ι → Set X} {C : ι → Set (X → V)} (tells : ∀ i, Tells (T i) (S i) (C i))
    (inside : ∀ i, T i ⊆ S i) :
    Tells (⋃ i, T i) (⋃ i, S i) {f | ∀ i, ∃ g ∈ C i, EqOn f g (S i)} := by
  intro f hf g hg same x hx
  obtain ⟨i, hi⟩ := mem_iUnion.1 hx
  obtain ⟨f', hf', ef⟩ := hf i
  obtain ⟨g', hg', eg⟩ := hg i
  exact (ef hi).trans ((tells i f' hf' g' hg' (fun y hy => (ef (inside i hy)).symm.trans
    ((same (mem_iUnion.2 ⟨i, hy⟩)).trans (eg (inside i hy)))) hi).trans (eg hi).symm)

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

/-! ## A small kernel with one test

`a < c ? X[f a] : X[g a]` over 40 trips, where both indices are lines. The value at a trip is the index. -/

namespace OneTest

/-- The indices that are a line. -/
def lines : Set (ℤ → ℤ) := {f | ∃ s c, ∀ x, f x = s * x + c}

/-- Two places tell a line. -/
theorem two_tell_lines {a b : ℤ} (ne : a ≠ b) (S : Set ℤ) : Tells {a, b} S lines := by
  rintro f ⟨s, c, hf⟩ g ⟨s', c', hg⟩ same x -
  have ha := same (mem_insert a {b})
  have hb := same (mem_insert_of_mem a rfl)
  rw [hf, hg] at ha hb ⊢
  obtain rfl : s = s' := mul_right_cancel₀ (sub_ne_zero.2 ne) (by linear_combination ha - hb)
  linarith

/-- The two pieces of the trips, and the ends of each. -/
def side (c : ℤ) (left : Bool) : Set ℤ := if left then Ico 0 c else Ico c 40
def ends (c : ℤ) (left : Bool) : Set ℤ := if left then {0, c - 1} else {c, 39}

/-- The key: the index at the ends of the two pieces. It has no mark. -/
abbrev atEnds (c : ℤ) (f : ℤ → ℤ) := key (fun _ => ()) (fun c => ⋃ i, ends c i) (fun _ v => v) ⟨c, f⟩

/-- **One threshold, taken at the ends of its pieces.** Its places alone tell the threshold. -/
theorem threshold_told {c d : ℤ} (hc : c ∈ Icc 2 38) (hd : d ∈ Icc 2 38) {f g : ℤ → ℤ}
    (hf : ∀ i, ∃ l ∈ lines, EqOn f l (side c i)) (hg : ∀ i, ∃ l ∈ lines, EqOn g l (side d i)) :
    atEnds c f = atEnds d g ↔ c = d ∧ EqOn f g (Ico 0 40) := by
  have within : ∀ c ∈ Icc (2 : ℤ) 38, ∀ i, ends c i ⊆ side c i := by
    rintro c ⟨h, h'⟩ (_ | _) x hx <;> simp only [ends, side] at hx ⊢ <;> simp at hx ⊢ <;> omega
  have whole : ∀ c ∈ Icc (2 : ℤ) 38, ⋃ i, side c i = Ico 0 40 := by
    rintro c ⟨h, h'⟩
    ext x
    simp [side, mem_iUnion]
    omega
  rw [one_key (S := fun c => ⋃ i, side c i) (C := fun c => {f | ∀ i, ∃ l ∈ lines, EqOn f l (side c i)})
    (allowed := Icc 2 38)
    ?_ (fun c hc => pieces_tell (fun i => ?_) (within c hc)) (fun c hc => iUnion_mono (within c hc))
    (fun _ _ _ _ _ _ _ _ h => h)
    ⟨hc, hf⟩ ⟨hd, hg⟩, whole c hc]
  · rintro c ⟨h, h'⟩ d ⟨k, k'⟩ - same
    have h1 := Set.ext_iff.1 same c
    have h2 := Set.ext_iff.1 same (c - 1)
    simp [ends, mem_iUnion] at h1 h2
    omega
  · obtain ⟨h, h'⟩ := hc
    cases i <;> exact two_tell_lines (by omega) _

/-- `a < c ? X[a] : X[2 * a]`. -/
def picked (c a : ℤ) : ℤ := if a < c then a else 2 * a

/-- **The threshold moved by one.** The two kernels differ at trip 18. Their keys differ too, and the first two and the last two
trips alone do not tell them apart. -/
example : atEnds 18 (picked 18) ≠ atEnds 19 (picked 19) ∧
    picked 18 18 ≠ picked 19 18 ∧ EqOn (picked 18) (picked 19) {0, 1, 38, 39} := by
  have made (c : ℤ) : ∀ i, ∃ l ∈ lines, EqOn (picked c) l (side c i) := by
    rintro (_ | _)
    · exact ⟨(2 * ·), ⟨2, 0, fun x => by ring⟩, fun x hx => ite_eq_right (by simp [side] at hx; omega)⟩
    · exact ⟨id, ⟨1, 0, fun x => by simp⟩, fun x hx => ite_eq_left (by simp [side] at hx; omega)⟩
  refine ⟨fun same => ?_, by decide, fun x hx => ?_⟩
  · have := ((threshold_told (by decide) (by decide) (made 18) (made 19)).1 same).1
    omega
  · simp at hx
    rcases hx with rfl | rfl | rfl | rfl <;> decide

end OneTest

end NormalForm.Core
