import NormalForm.Check
import NormalForm.Core.AnyOrder
import NormalForm.Core.Box
import NormalForm.Core.ChoicesJson
import NormalForm.Core.Clamp
import NormalForm.Core.Corners
import NormalForm.Core.DataFiles
import NormalForm.Core.FreeKernel
import NormalForm.Core.FreeKey
import NormalForm.Core.FreeTrips
import NormalForm.Core.FreeTripsExamples
import NormalForm.Core.Graph
import NormalForm.Core.Halving
import NormalForm.Core.Hash
import NormalForm.Core.HashCorners
import NormalForm.Core.HashCornersExamples
import NormalForm.Core.HashExamples
import NormalForm.Core.HashInfinite
import NormalForm.Core.HashInputs
import NormalForm.Core.HashInputsExamples
import NormalForm.Core.HashLabels
import NormalForm.Core.HashLimits
import NormalForm.Core.HashLoads
import NormalForm.Core.HashLoadsExamples
import NormalForm.Core.HashNests
import NormalForm.Core.HashNestsExamples
import NormalForm.Core.HashTests
import NormalForm.Core.HashTestsExamples
import NormalForm.Core.HashTyped
import NormalForm.Core.KeptTrips
import NormalForm.Core.KernelsJson
import NormalForm.Core.KeyDecides
import NormalForm.Core.Leaves
import NormalForm.Core.Listed
import NormalForm.Core.Nest
import NormalForm.Core.Nested
import NormalForm.Core.NestedExamples
import NormalForm.Core.NestedFinds
import NormalForm.Core.OneForm
import NormalForm.Core.OneOrTwo
import NormalForm.Core.Ops
import NormalForm.Core.OpsExamples
import NormalForm.Core.OpsCompact
import NormalForm.Core.OpsJson
import NormalForm.Core.OpsLaws
import NormalForm.Core.OpsPass
import NormalForm.Core.OpsPassExamples
import NormalForm.Core.Outcomes
import NormalForm.Core.Partition
import NormalForm.Core.Reader
import NormalForm.Core.Repeats
import NormalForm.Core.RepeatsExamples
import NormalForm.Core.RightSteps
import NormalForm.Core.Roll
import NormalForm.Core.RollExamples
import NormalForm.Core.Rounding
import NormalForm.Core.RoundingExamples
import NormalForm.Core.RoundingRelaxed
import NormalForm.Core.RoundingRelaxedExamples
import NormalForm.Core.RoundingSoftmax
import NormalForm.Core.RoundingStrict
import NormalForm.Core.RoundingStrictExamples
import NormalForm.Core.RoundingTypes
import NormalForm.Core.SampledLoops
import NormalForm.Core.SampledLoopsExamples
import NormalForm.Core.Shift
import NormalForm.Core.ShiftLimits
import NormalForm.Core.ShiftRecipes
import NormalForm.Core.Siblings
import NormalForm.Core.SizeRuns
import NormalForm.Core.SizesTold
import NormalForm.Core.Solve
import NormalForm.Core.Steps
import NormalForm.Core.Stretches
import NormalForm.Core.StretchesJson
import NormalForm.Core.StretchesRead
import NormalForm.Core.TestSets
import NormalForm.Core.Text
import NormalForm.Core.Ties
import NormalForm.Core.Twist
import NormalForm.Core.TwistKey
import NormalForm.Core.TwistMatch
import NormalForm.Core.TwistMatchExamples
import NormalForm.Core.TwistRecipes
import NormalForm.Core.ValuesJson
import NormalForm.Core.Writing
import NormalForm.Core.WrittenByParts
import NormalForm.Core.WrittenByPartsExamples
import NormalForm.Core.WrittenChoices
import NormalForm.Core.WrittenChoicesExamples
import NormalForm.Difference
import NormalForm.Examples.Attention
import NormalForm.Examples.Choices
import NormalForm.Examples.Differences
import NormalForm.Examples.Flat
import NormalForm.Examples.Irregular
import NormalForm.Examples.Kernels
import NormalForm.Examples.Notation
import NormalForm.Examples.OneVariable
import NormalForm.Examples.Several
import NormalForm.Examples.ShareLevels
import NormalForm.Examples.Work
import NormalForm.Flat
import NormalForm.Formula
import NormalForm.Grid
import NormalForm.Index
import NormalForm.LeastWriting
import NormalForm.Main
import NormalForm.Meaning
import NormalForm.Normal
import NormalForm.OnRange
import NormalForm.OneToOne
import NormalForm.Opset
import NormalForm.Parts
import NormalForm.Range
import NormalForm.Rebuild
import NormalForm.Roll
import NormalForm.Several
import NormalForm.ShareLevels
import NormalForm.Statements
import NormalForm.Straight
import NormalForm.Terms
import NormalForm.Tightest
import NormalForm.Work

/-!
# Every file, and what the theorems rest on

A file that is not in the list above is not built. A new one adds its line here.

Each statement of the namespace `NormalForm.Statement` has a theorem of the same name in `NormalForm`. The build fails
here where one has none, where the theorem is not what the statement says, and where it rests on anything but the three
axioms of Lean's own logic. In `NormalForm.Core` a theorem states itself, and nothing there may rest on more either. A
`sorry` anywhere under a theorem is one more axiom, `sorryAx`. No file declares an axiom.
-/

namespace NormalForm

open Lean in
run_cmd
  let env ← getEnv
  let only name := do
    for used in ← collectAxioms name do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains used do throwError "{name} rests on {used}"
  for (file, content) in env.header.moduleNames.zip env.header.moduleData do
    if (`NormalForm).isPrefixOf file then
      for name in content.constNames do
        let some statement := env.find? name | continue
        if statement matches .axiomInfo _ then throwError "{name} is a new axiom"
        if (`NormalForm.Core).isPrefixOf file then only name
        if name.getPrefix == `NormalForm.Statement && statement.type.isProp then
          let proof := name.replacePrefix `NormalForm.Statement `NormalForm
          let some found := env.find? proof | throwError "nothing proves {name}"
          unless found.type == .const name [] do throwError "{proof} is not declared as a proof of {name}"
          only proof

/-! The three theorems on the normal form itself, once more and by name. -/

example : Statement.uniqueness := uniqueness
example : Statement.existence := existence
example : Statement.uniqueness_by_laws := uniqueness_by_laws

/-- info: 'NormalForm.uniqueness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms uniqueness

/-- info: 'NormalForm.existence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms existence

/-- info: 'NormalForm.uniqueness_by_laws' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms uniqueness_by_laws

end NormalForm
