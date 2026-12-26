import NormalForm.Main

/-!
# What the two theorems rest on

The build fails here where a theorem is not the one `Statements` states, or rests on anything but the three axioms of
Lean's own logic. A `sorry` anywhere under a theorem is one more axiom, `sorryAx`.
-/

namespace NormalForm

example : Statement.uniqueness := uniqueness
example : Statement.existence := existence

/-- info: 'NormalForm.uniqueness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms uniqueness

/-- info: 'NormalForm.existence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms existence

end NormalForm
