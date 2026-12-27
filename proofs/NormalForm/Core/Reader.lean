import Mathlib.Data.List.Basic
import Mathlib.Data.Set.Function

/-!
# A form is read off the meaning

A description says something: a box says a set of cells, a nest says a set of trips, a table with a period says the values
of a function. Many descriptions say the same. A **reader** goes back: from what is said to one description of it, or to
none. It is given the meaning and never the description it came from. That alone makes the form unique.

How often a reader finds a description is another question. A miss costs a longer form, and never a second one.
-/

namespace NormalForm.Core

variable {M D : Type}

/-- A reader for descriptions with the meaning `mean`. What it reads is right. -/
structure Reader (mean : D → M) where
  read : M → Option D
  sound : ∀ {x d}, read x = some d → mean d = x

namespace Reader

variable {mean : D → M}

/-- **One form.** Where a meaning is read as `d`, another meaning is read as `d` exactly when it is the same. -/
theorem one_form (r : Reader mean) {x y : M} {d : D} (h : r.read x = some d) : r.read y = some d ↔ x = y :=
  ⟨fun h' => (r.sound h).symm.trans (r.sound h'), fun e => e ▸ h⟩

/-- Descriptions that are read back as they stand are the only ones of their kind. -/
theorem unique (r : Reader mean) {good : Set D} (finds : ∀ d ∈ good, r.read (mean d) = some d) : good.InjOn mean :=
  fun d hd e he h => Option.some_inj.1 ((finds d hd).symm.trans (h ▸ finds e he))

/-- **Guess and check.** `guesses` lists what `x` might be read as, and the first that says `x` is taken. -/
def first [DecidableEq M] (mean : D → M) (guesses : M → List D) : Reader mean where
  read x := (guesses x).find? fun d => mean d = x
  sound h := by simpa using List.find?_some h

variable [DecidableEq M] {guesses : M → List D}

/-- It finds one exactly when one of the guesses is right. -/
theorem first_finds {x : M} : ((first mean guesses).read x).isSome ↔ ∃ d ∈ guesses x, mean d = x := by
  simp [first, List.find?_isSome]

/-- **More kinds of description after the old ones change no old form.** -/
theorem first_grows (more : M → List D) {x : M} {d : D} (h : (first mean guesses).read x = some d) :
    (first mean fun x => guesses x ++ more x).read x = some d := by
  simp only [first] at h ⊢
  rw [List.find?_append, h, Option.some_or]

/-- With one guess. -/
theorem first_one {guess : M → D} {x : M} (h : mean (guess x) = x) :
    (first mean fun x => [guess x]).read x = some (guess x) := by simp [first, h]

end Reader
end NormalForm.Core
