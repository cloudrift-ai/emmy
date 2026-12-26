import NormalForm.Cut
import NormalForm.Facts
import NormalForm.Main
import NormalForm.Merge
import NormalForm.Straight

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
example : Statement.cut_unique := cut_unique
example : Statement.cut_partition := cut_partition
example : Statement.cut_pieces := cut_pieces
example : Statement.cut_box := cut_box
example : Statement.cut_corners := cut_corners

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

/-- info: 'NormalForm.cut_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cut_unique

/-- info: 'NormalForm.cut_partition' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cut_partition

/-- info: 'NormalForm.cut_pieces' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cut_pieces

/-- info: 'NormalForm.cut_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cut_box

/-- info: 'NormalForm.cut_corners' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cut_corners

/-! ### Sharing loops -/

example : Statement.merge_nests := merge_nests
example : Statement.merge_loops := merge_loops
example : Statement.merge_done := merge_done
example : Statement.merge_one_result := merge_one_result
example : Statement.shared_unique := shared_unique
example : Statement.shared_exists := shared_exists
example : Statement.relation_two_results := relation_two_results

/-- info: 'NormalForm.merge_nests' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms merge_nests

/-- info: 'NormalForm.merge_loops' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms merge_loops

/-- info: 'NormalForm.merge_done' depends on axioms: [propext] -/
#guard_msgs in
#print axioms merge_done

/-- info: 'NormalForm.merge_one_result' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms merge_one_result

/-- info: 'NormalForm.shared_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms shared_unique

/-- info: 'NormalForm.shared_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms shared_exists

/-- info: 'NormalForm.relation_two_results' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms relation_two_results

/-! ### Facts about joining and sharing -/

example : Statement.box_sides := box_sides
example : Statement.box_corner := box_corner
example : Statement.stores_fill := stores_fill
example : Statement.ignores_image := ignores_image
example : Statement.bend_sides := bend_sides
example : Statement.bend_diagonal := bend_diagonal
example : Statement.legal_outward := legal_outward
example : Statement.legal_depths := legal_depths

/-- info: 'NormalForm.box_sides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_sides

/-- info: 'NormalForm.box_corner' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_corner

/-- info: 'NormalForm.stores_fill' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms stores_fill

/-- info: 'NormalForm.ignores_image' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms ignores_image

/-- info: 'NormalForm.bend_sides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bend_sides

/-- info: 'NormalForm.bend_diagonal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bend_diagonal

/-- info: 'NormalForm.legal_outward' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms legal_outward

/-- info: 'NormalForm.legal_depths' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms legal_depths

/-! ### Integer expressions of one loop variable -/

example : Statement.index_is_formula := index_is_formula
example : Statement.formula_straight := formula_straight
example : Statement.test_repeats := test_repeats
example : Statement.agree_everywhere := agree_everywhere
example : Statement.formula_by_values := formula_by_values
example : Statement.test_by_values := test_by_values
example : Statement.form_exists := form_exists
example : Statement.form_unique := form_unique
example : Statement.form_computed := form_computed
example : Statement.form_shapes := form_shapes
example : Statement.form_says := form_says
example : Statement.form_on_range := form_on_range
example : Statement.form_bounds := form_bounds
example : Statement.form_lit := form_lit
example : Statement.form_var := form_var
example : Statement.form_div := form_div
example : Statement.form_mod := form_mod
example : Statement.form_clamp := form_clamp

/-- info: 'NormalForm.index_is_formula' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms index_is_formula

/-- info: 'NormalForm.formula_straight' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms formula_straight

/-- info: 'NormalForm.test_repeats' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms test_repeats

/-- info: 'NormalForm.agree_everywhere' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms agree_everywhere

/-- info: 'NormalForm.formula_by_values' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms formula_by_values

/-- info: 'NormalForm.test_by_values' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms test_by_values

/-- info: 'NormalForm.form_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_exists

/-- info: 'NormalForm.form_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_unique

/-- info: 'NormalForm.form_computed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_computed

/-- info: 'NormalForm.form_shapes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_shapes

/-- info: 'NormalForm.form_says' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_says

/-- info: 'NormalForm.form_on_range' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_on_range

/-- info: 'NormalForm.form_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_bounds

/-- info: 'NormalForm.form_lit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_lit

/-- info: 'NormalForm.form_var' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_var

/-- info: 'NormalForm.form_div' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_div

/-- info: 'NormalForm.form_mod' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_mod

/-- info: 'NormalForm.form_clamp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms form_clamp

end NormalForm
