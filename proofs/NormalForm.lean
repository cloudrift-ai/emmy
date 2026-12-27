import NormalForm.Bends
import NormalForm.Bent
import NormalForm.Box
import NormalForm.ByPieces
import NormalForm.Check
import NormalForm.Core.Box
import NormalForm.Core.Clamp
import NormalForm.Core.ClampExamples
import NormalForm.Core.Examples
import NormalForm.Core.Named
import NormalForm.Core.NamesExamples
import NormalForm.Core.Nest
import NormalForm.Core.Nested
import NormalForm.Core.NestedDigits
import NormalForm.Core.NestedExamples
import NormalForm.Core.NestedFinds
import NormalForm.Core.NestedNames
import NormalForm.Core.OneSize
import NormalForm.Core.Partition
import NormalForm.Core.Parts
import NormalForm.Core.Reader
import NormalForm.Core.Sizes
import NormalForm.Core.Ties
import NormalForm.Core.Values
import NormalForm.Cover
import NormalForm.Cut
import NormalForm.Deeper
import NormalForm.Difference
import NormalForm.Digits
import NormalForm.Directions
import NormalForm.Edges
import NormalForm.Emptied
import NormalForm.Examples.Attention
import NormalForm.Examples.Bends
import NormalForm.Examples.Boxes
import NormalForm.Examples.Choices
import NormalForm.Examples.Deeper
import NormalForm.Examples.Differences
import NormalForm.Examples.Digits
import NormalForm.Examples.Directions
import NormalForm.Examples.Emptied
import NormalForm.Examples.Flat
import NormalForm.Examples.Irregular
import NormalForm.Examples.Kernels
import NormalForm.Examples.Notation
import NormalForm.Examples.OneVariable
import NormalForm.Examples.Places
import NormalForm.Examples.Rules
import NormalForm.Examples.Several
import NormalForm.Examples.Share
import NormalForm.Examples.Siblings
import NormalForm.Examples.Stairs
import NormalForm.Examples.Work
import NormalForm.Facts
import NormalForm.Flat
import NormalForm.Formula
import NormalForm.FullParts
import NormalForm.InDigits
import NormalForm.Index
import NormalForm.Levels
import NormalForm.Main
import NormalForm.Meaning
import NormalForm.Merge
import NormalForm.Normal
import NormalForm.OnRange
import NormalForm.OneBox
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
import NormalForm.Rows
import NormalForm.Rules
import NormalForm.SameCells
import NormalForm.Several
import NormalForm.Share
import NormalForm.Split
import NormalForm.Stairs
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
axioms of Lean's own logic. A `sorry` anywhere under a theorem is one more axiom, `sorryAx`. No file declares an axiom.
-/

namespace NormalForm

open Lean in
run_cmd
  let env ← getEnv
  for (file, content) in env.header.moduleNames.zip env.header.moduleData do
    if (`NormalForm).isPrefixOf file then
      for name in content.constNames do
        let some statement := env.find? name | continue
        if statement matches .axiomInfo _ then throwError "{name} is a new axiom"
        if name.getPrefix == `NormalForm.Statement && statement.type.isProp then
          let proof := name.replacePrefix `NormalForm.Statement `NormalForm
          let some found := env.find? proof | throwError "nothing proves {name}"
          unless found.type == .const name [] do throwError "{proof} is not declared as a proof of {name}"
          for used in ← collectAxioms proof do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains used do throwError "{proof} rests on {used}"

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
