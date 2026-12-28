import NormalForm.Axes
import NormalForm.AxisTies
import NormalForm.Bends
import NormalForm.Bent
import NormalForm.Box
import NormalForm.ByPieces
import NormalForm.Check
import NormalForm.Core.Box
import NormalForm.Core.Clamp
import NormalForm.Core.ClampExamples
import NormalForm.Core.Corners
import NormalForm.Core.Examples
import NormalForm.Core.FoldExamples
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
import NormalForm.Core.Listed
import NormalForm.Core.NamesExamples
import NormalForm.Core.Nest
import NormalForm.Core.Nested
import NormalForm.Core.NestedDigits
import NormalForm.Core.NestedExamples
import NormalForm.Core.NestedFinds
import NormalForm.Core.NestedFold
import NormalForm.Core.NestedNames
import NormalForm.Core.NestedShare
import NormalForm.Core.OneSize
import NormalForm.Core.Partition
import NormalForm.Core.Parts
import NormalForm.Core.Reader
import NormalForm.Core.Repeats
import NormalForm.Core.RepeatsExamples
import NormalForm.Core.Roll
import NormalForm.Core.RollExamples
import NormalForm.Core.ShareExamples
import NormalForm.Core.Sizes
import NormalForm.Core.Solve
import NormalForm.Core.Steps
import NormalForm.Core.Ties
import NormalForm.Core.Tokens
import NormalForm.Core.TokensExamples
import NormalForm.Core.Values
import NormalForm.Core.Walk
import NormalForm.Core.WalkChoices
import NormalForm.Core.WalkChoicesExamples
import NormalForm.Core.WalkExamples
import NormalForm.Core.WalkJoin
import NormalForm.Core.WalkJoinExamples
import NormalForm.Core.Writing
import NormalForm.Cover
import NormalForm.Difference
import NormalForm.Digits
import NormalForm.Edges
import NormalForm.Examples.Attention
import NormalForm.Examples.Axes
import NormalForm.Examples.Bends
import NormalForm.Examples.Boxes
import NormalForm.Examples.Choices
import NormalForm.Examples.Differences
import NormalForm.Examples.Digits
import NormalForm.Examples.Fewest
import NormalForm.Examples.Flat
import NormalForm.Examples.Forced
import NormalForm.Examples.Irregular
import NormalForm.Examples.Kernels
import NormalForm.Examples.Kinds
import NormalForm.Examples.LevelSets
import NormalForm.Examples.Notation
import NormalForm.Examples.OneVariable
import NormalForm.Examples.Places
import NormalForm.Examples.Rules
import NormalForm.Examples.Several
import NormalForm.Examples.Share
import NormalForm.Examples.ShareLevels
import NormalForm.Examples.Siblings
import NormalForm.Examples.Work
import NormalForm.Facts
import NormalForm.Fewest
import NormalForm.FewestOverAll
import NormalForm.Flat
import NormalForm.Forced
import NormalForm.Formula
import NormalForm.InDigits
import NormalForm.Index
import NormalForm.Kinds
import NormalForm.LeastWriting
import NormalForm.LevelSets
import NormalForm.Main
import NormalForm.Meaning
import NormalForm.Merge
import NormalForm.Normal
import NormalForm.OnRange
import NormalForm.OneLoop
import NormalForm.OnePlace
import NormalForm.OneToOne
import NormalForm.Opset
import NormalForm.Parts
import NormalForm.Pieces
import NormalForm.Place
import NormalForm.Range
import NormalForm.Rebuild
import NormalForm.Roll
import NormalForm.Rules
import NormalForm.SameCells
import NormalForm.Several
import NormalForm.Share
import NormalForm.ShareLevels
import NormalForm.Split
import NormalForm.Statements
import NormalForm.Straight
import NormalForm.Terms
import NormalForm.Tied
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
