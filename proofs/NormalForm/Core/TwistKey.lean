import NormalForm.Core.FreeTrips
import NormalForm.Core.TwistMatch

/-!
# A weight found by its key

The matcher takes the weight out of a product by the laws. A program reads the summand as a product and looks for the factor that has the key
of the weight. `find_key`: then the matcher finds the same value, so all that is proved of a match holds.

The pivot and the last number stay loads of their cells here, as in a pattern. With the loop of the pivot put in for it, the terms name no
such cell, and whether the value waits for it could not be asked.
-/
namespace NormalForm.Core.Twist
open Ops Terms Hash
open NormalForm.Terms (Meaning)
variable {I : Type} [Countable I] {F : FreeTrips.Formulas I}

/-- **A weight may be found by its key.** `f` is a factor of the summand and `w` is the pattern with its holes filled, as values inside the
kernel. `v` is what is left of the product without one `f`, at the same trips. -/
theorem find_key {p : Pattern} {score pivot last t v : Extended} {later : List Cell} (value : p.value)
    (one : IsFactor (spell (expand (p.filled score pivot last)))) (free : Free later (expand v))
    {f w : FreeTrips.Body I} {ν μ : ℕ → ℕ} {e a b : FreeTrips.Trips} (hf : f.Right F ν) (hw : w.Right F μ)
    (key : f.key F ν = w.key F μ) (ha : ∀ i ∈ f.reads F, a i = e (ν i)) (hb : ∀ i ∈ w.reads F, b i = e (μ i))
    (weight : w.value F b = Meaning.mk (expand (p.filled score pivot last)))
    (product : Meaning.mk (expand t) = symbols.times (f.value F a) (Meaning.mk (expand v))) :
    ∃ u, p.find score pivot last later t = some u ∧ Same u v :=
  find_all value one ((same_equal _ _).2 (Meaning.mk_eq.1 (by
    rw [product, FreeTrips.free_key F hf hw key ha hb, weight]; rfl))) free

end NormalForm.Core.Twist
