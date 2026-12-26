import NormalForm.Edges
import NormalForm.Main

/-!
# What the theorems rest on

The build fails here where a theorem is not the one `Statements` states, or rests on anything but the three axioms of
Lean's own logic. A `sorry` anywhere under a theorem is one more axiom, `sorryAx`.
-/

namespace NormalForm

example : Statement.uniqueness := uniqueness
example : Statement.existence := existence
example : Statement.uniqueness_by_laws := uniqueness_by_laws
example : Statement.box_unique := box_unique
example : Statement.box_exists := box_exists

/-- info: 'NormalForm.uniqueness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms uniqueness

/-- info: 'NormalForm.existence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms existence

/-- info: 'NormalForm.uniqueness_by_laws' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms uniqueness_by_laws

/-- info: 'NormalForm.box_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_unique

/-- info: 'NormalForm.box_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_exists

end NormalForm
