import NormalForm.Core.Listed
import NormalForm.OnRange
import NormalForm.Straight

/-!
# A range has one writing

A fingerprint reads a range as it is written. So a range with the same trips has to have the same text. One statement for each
kind of end: a sum of loops (`ends_one`), the least of several sums (`min_one`), and a number that reads a size alone
(`size_one`). A size beside loops is one more loop, around everything.
-/

namespace NormalForm.Core

/-! ### Numbers that are functions of a size

The form of a function with no size is the one way to write such a number. The sizes start at 1, so a number is read at `N + 1` for each
`N` from 0 on. -/

/-- **Two numbers are equal at every size exactly when their forms are the same.** -/
theorem same_sizes {f g : ℕ → ℤ} {F G : Form} (hF : FormOf (fun N => f (N + 1)) F) (hG : FormOf (fun N => g (N + 1)) G) :
    (∀ N ≥ 1, f N = g N) ↔ F = G := by
  constructor
  · intro h
    exact hF.unique (by simpa only [h _ (Nat.le_add_left 1 _)] using hG)
  · rintro rfl N hN
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
    exact (form_says _ _ hF k).symm.trans (form_says _ _ hG k)

/-- **Equal at all large sizes is less than equal.** `N` and `max(N, 3)` differ at 1 and 2. They are two numbers and have
two forms. -/
example : (Formula.add .var (.lit 1)).form ≠ (Formula.max (.add .var (.lit 1)) (.lit 3)).form := by decide +kernel

/-! ### The ends of a range -/

open Finset

variable {n : ℕ}

/-- **Ends that are sums.** Each sum reads a loop only where that loop takes two trips in a row, and no range is empty. -/
theorem ends_one {E F : Ends n} (hE : E.Plain) (hF : F.Plain) : E.trips = F.trips ↔ E = F :=
  ⟨fun h => (readEnds_back (most := 1) hE).2.symm.trans (h ▸ (readEnds_back hF).2), fun h => h ▸ rfl⟩

/-- The trip `x`, and one step from it to each side in each loop. -/
def around : {n : ℕ} → Trip n → List (Trip n)
  | 0, _ => [()]
  | _ + 1, (x, j) => (x, j - 1) :: (x, j + 1) :: (around x).map (·, j)

lemma mem_around : ∀ {n : ℕ} (x : Trip n), x ∈ around x
  | 0, _ => List.mem_singleton_self _
  | _ + 1, (x, _) => .tail _ (.tail _ (List.mem_map_of_mem (f := (·, _)) (mem_around x)))

/-- A sum that touches another from below, with room on both sides in each loop, is that sum. -/
lemma touch : ∀ {n : ℕ} {s t : Sum n} {x : Trip n}, (∀ y ∈ around x, s.at y ≤ t.at y) → s.at x = t.at x → s = t
  | 0, _, _, _, _, h => h
  | n + 1, (e, a), (e', a'), (x, j), below, h => by
    have down := below (x, j - 1) (.head _)
    have up := below (x, j + 1) (.tail _ (.head _))
    simp only [Sum.at] at down up h
    obtain rfl : a = a' := by linarith
    refine Prod.ext (touch (x := x) (fun y hy => ?_) (by linarith)) rfl
    have := below (y, j) (.tail _ (.tail _ (List.mem_map_of_mem (f := (·, j)) hy)))
    simpa [Sum.at] using this

/-- **The ranges are long enough for the sums `A`:** each is the least of them at some trip and one step around it. -/
def Needed (U : Finset (Trip n)) (A : Finset (Sum n)) : Prop := ∀ s ∈ A, ∃ x, ∀ y ∈ around x, y ∈ U ∧ ∀ t ∈ A, s.at y ≤ t.at y

/-- **An end that is the least of sums.** Where the ranges are long enough for both, two such ends with the same values are the
same set of sums. The greatest of sums is this with every sign turned. -/
theorem min_one {U : Finset (Trip n)} {A B : Finset (Sum n)} (hA : A.Nonempty) (hB : B.Nonempty) (needA : Needed U A)
    (needB : Needed U B) (same : ∀ x ∈ U, A.inf' hA (·.at x) = B.inf' hB (·.at x)) : A = B := by
  have half {A B : Finset (Sum n)} (hA : A.Nonempty) (hB : B.Nonempty) (need : Needed U A)
      (same : ∀ x ∈ U, A.inf' hA (·.at x) = B.inf' hB (·.at x)) : A ⊆ B := fun s hs => by
    obtain ⟨x, room⟩ := need s hs
    have least y (hy : y ∈ around x) : A.inf' hA (·.at y) = s.at y :=
      (inf'_le _ hs).antisymm (le_inf' _ _ (room y hy).2)
    obtain ⟨t, ht, e⟩ := exists_mem_eq_inf' hB (·.at x)
    have here := mem_around x
    have : s = t := touch (fun y hy => (least y hy).ge.trans ((same y (room y hy).1).trans_le (inf'_le _ ht)))
      ((least x here).symm.trans ((same x (room x here).1).trans e))
    exact this ▸ ht
  exact (half hA hB needA same).antisymm (half hB hA needB fun x hx => (same x hx).symm)

/-- **Too few trips give one end two writings.** `min(2i, 5)` and `min(2i, i + 2)` agree below 4, and not at 4. -/
example : (∀ i ∈ Ico (0 : ℤ) 4, min (2 * i) 5 = min (2 * i) (i + 2)) ∧ min (2 * 4 : ℤ) 5 ≠ min (2 * 4) (4 + 2) := by decide

/-- **Ends that read a size alone.** `S` to `T'` are their forms, read at `N + 1`: a size is at least 1. -/
theorem size_one {s t s' t' : ℕ → ℤ} {S T S' T' : Form} (hS : FormOf (fun N => s (N + 1)) S) (hT : FormOf (fun N => t (N + 1)) T)
    (hS' : FormOf (fun N => s' (N + 1)) S') (hT' : FormOf (fun N => t' (N + 1)) T') (some : ∀ N ≥ 1, s N < t N) :
    (∀ N ≥ 1, Ico (s N) (t N) = Ico (s' N) (t' N)) ↔ S = S' ∧ T = T' := by
  rw [← same_sizes hS hS', ← same_sizes hT hT', ← forall₂_and]
  refine forall₂_congr fun N hN => ⟨fun h => ?_, fun h => by rw [h.1, h.2]⟩
  have := (Ico_subset_Ico_iff (some N hN)).1 h.le
  have := (Ico_subset_Ico_iff (by have := some N hN; omega)).1 h.ge
  omega

end NormalForm.Core
