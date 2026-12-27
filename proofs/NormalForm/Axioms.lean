import NormalForm.Bends
import NormalForm.ByPieces
import NormalForm.Cut
import NormalForm.Facts
import NormalForm.FullParts
import NormalForm.InDigits
import NormalForm.Levels
import NormalForm.Main
import NormalForm.Merge
import NormalForm.OnRange
import NormalForm.OneBox
import NormalForm.OneLoop
import NormalForm.OnePlace
import NormalForm.OneToOne
import NormalForm.Parts
import NormalForm.Rows
import NormalForm.SameCells
import NormalForm.Split
import NormalForm.Tied
import NormalForm.Tightest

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

example : Statement.range_exists := range_exists
example : Statement.range_computed := range_computed
example : Statement.range_unique := range_unique
example : Statement.range_says := range_says
example : Statement.range_shorter := range_shorter
example : Statement.range_settles := range_settles
example : Statement.range_clamp := range_clamp
example : Statement.range_choice := range_choice
example : Statement.range_grows := range_grows
example : Statement.range_next := range_next
example : Statement.range_test := range_test

/-- info: 'NormalForm.range_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_exists

/-- info: 'NormalForm.range_computed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_computed

/-- info: 'NormalForm.range_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_unique

/-- info: 'NormalForm.range_says' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_says

/-- info: 'NormalForm.range_shorter' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_shorter

/-- info: 'NormalForm.range_settles' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_settles

/-- info: 'NormalForm.range_clamp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_clamp

/-- info: 'NormalForm.range_choice' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_choice

/-- info: 'NormalForm.range_grows' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_grows

/-- info: 'NormalForm.range_next' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_next

/-- info: 'NormalForm.range_test' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms range_test

example : Statement.along_eval := along_eval
example : Statement.split_unique := split_unique
example : Statement.part_eval := part_eval
example : Statement.splits_iff := splits_iff
example : Statement.split_form_exists := split_form_exists
example : Statement.split_form_computed := split_form_computed
example : Statement.split_form_unique := split_form_unique
example : Statement.split_by_axes := split_by_axes
example : Statement.same_by_axes := same_by_axes
example : Statement.multi_straight := multi_straight
example : Statement.grid_fixes := grid_fixes
example : Statement.same_by_grid := same_by_grid
example : Statement.splits_by_grid := splits_by_grid
example : Statement.min_mixes := min_mixes
example : Statement.box_split_unique := box_split_unique
example : Statement.box_splits_iff := box_splits_iff
example : Statement.box_form_exists := box_form_exists
example : Statement.box_form_computed := box_form_computed
example : Statement.box_form_unique := box_form_unique
example : Statement.box_form_settles := box_form_settles

/-- info: 'NormalForm.along_eval' depends on axioms: [propext] -/
#guard_msgs in
#print axioms along_eval

/-- info: 'NormalForm.split_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms split_unique

/-- info: 'NormalForm.part_eval' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms part_eval

/-- info: 'NormalForm.splits_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms splits_iff

/-- info: 'NormalForm.split_form_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms split_form_exists

/-- info: 'NormalForm.split_form_computed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms split_form_computed

/-- info: 'NormalForm.split_form_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms split_form_unique

/-- info: 'NormalForm.split_by_axes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms split_by_axes

/-- info: 'NormalForm.same_by_axes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_by_axes

/-- info: 'NormalForm.multi_straight' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms multi_straight

/-- info: 'NormalForm.grid_fixes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms grid_fixes

/-- info: 'NormalForm.same_by_grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_by_grid

/-- info: 'NormalForm.splits_by_grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms splits_by_grid

/-- info: 'NormalForm.min_mixes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms min_mixes

/-- info: 'NormalForm.box_split_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_split_unique

/-- info: 'NormalForm.box_splits_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_splits_iff

/-- info: 'NormalForm.box_form_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_form_exists

/-- info: 'NormalForm.box_form_computed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_form_computed

/-- info: 'NormalForm.box_form_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_form_unique

/-- info: 'NormalForm.box_form_settles' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_form_settles

example : Statement.work_by_count := work_by_count
example : Statement.work_by_groups := work_by_groups
example : Statement.work_unread := work_unread
example : Statement.work_no_trip := work_no_trip
example : Statement.reads_one := reads_one
example : Statement.work_by_coordinates := work_by_coordinates
example : Statement.work_free_coordinate := work_free_coordinate
example : Statement.coordinate_by_values := coordinate_by_values
example : Statement.coordinate_back := coordinate_back
example : Statement.coordinate_settled := coordinate_settled
example : Statement.coordinate_line := coordinate_line
example : Statement.coordinate_quotient := coordinate_quotient
example : Statement.coordinate_digits := coordinate_digits
example : Statement.work_inside := work_inside
example : Statement.work_of_sums := work_of_sums
example : Statement.work_flat_index := work_flat_index
example : Statement.work_two_weights := work_two_weights
example : Statement.work_independent := work_independent

/-- info: 'NormalForm.work_by_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_by_count

/-- info: 'NormalForm.work_by_groups' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_by_groups

/-- info: 'NormalForm.work_unread' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms work_unread

/-- info: 'NormalForm.work_no_trip' depends on axioms: [propext] -/
#guard_msgs in
#print axioms work_no_trip

/-- info: 'NormalForm.reads_one' does not depend on any axioms -/
#guard_msgs in
#print axioms reads_one

/-- info: 'NormalForm.work_by_coordinates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_by_coordinates

/-- info: 'NormalForm.work_free_coordinate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_free_coordinate

/-- info: 'NormalForm.coordinate_by_values' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coordinate_by_values

/-- info: 'NormalForm.coordinate_back' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coordinate_back

/-- info: 'NormalForm.coordinate_settled' does not depend on any axioms -/
#guard_msgs in
#print axioms coordinate_settled

/-- info: 'NormalForm.coordinate_line' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coordinate_line

/-- info: 'NormalForm.coordinate_quotient' depends on axioms: [propext] -/
#guard_msgs in
#print axioms coordinate_quotient

/-- info: 'NormalForm.coordinate_digits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coordinate_digits

/-- info: 'NormalForm.work_inside' does not depend on any axioms -/
#guard_msgs in
#print axioms work_inside

/-- info: 'NormalForm.work_of_sums' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_of_sums

/-- info: 'NormalForm.work_flat_index' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_flat_index

/-- info: 'NormalForm.work_two_weights' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_two_weights

/-- info: 'NormalForm.work_independent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_independent

/-- info: 'NormalForm.RepeatsBelow.decidable' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms RepeatsBelow.decidable

/-- info: 'NormalForm.WorkRepeats.decidable' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms WorkRepeats.decidable

/-! ### Arguments written over digits -/

example : Statement.together_work := together_work
example : Statement.together_beside := together_beside
example : Statement.together_values := together_values
example : Statement.together_computed := together_computed
example : Statement.flat_two := flat_two
example : Statement.flat_parts := flat_parts
example : Statement.flat_two_together := flat_two_together
example : Statement.flat_together := flat_together
example : Statement.work_by_parts := work_by_parts
example : Statement.work_parts_by_coordinates := work_parts_by_coordinates
example : Statement.flat_weights := flat_weights
example : Statement.flat_quotient := flat_quotient
example : Statement.flat_remainder := flat_remainder
example : Statement.flat_digit := flat_digit
example : Statement.quotient_of_sum := quotient_of_sum
example : Statement.number_together := number_together
example : Statement.quotient_together := quotient_together
example : Statement.digits_sum := digits_sum
example : Statement.digits_together := digits_together
example : Statement.bounds_hold := bounds_hold
example : Statement.written_together := written_together

/-- info: 'NormalForm.together_work' does not depend on any axioms -/
#guard_msgs in
#print axioms together_work

/-- info: 'NormalForm.together_beside' depends on axioms: [propext] -/
#guard_msgs in
#print axioms together_beside

/-- info: 'NormalForm.together_values' does not depend on any axioms -/
#guard_msgs in
#print axioms together_values

/-- info: 'NormalForm.together_computed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms together_computed

/-- info: 'NormalForm.flat_two' depends on axioms: [propext] -/
#guard_msgs in
#print axioms flat_two

/-- info: 'NormalForm.flat_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_parts

/-- info: 'NormalForm.flat_two_together' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_two_together

/-- info: 'NormalForm.flat_together' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_together

/-- info: 'NormalForm.work_by_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_by_parts

/-- info: 'NormalForm.work_parts_by_coordinates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms work_parts_by_coordinates

/-- info: 'NormalForm.flat_weights' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_weights

/-- info: 'NormalForm.flat_quotient' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_quotient

/-- info: 'NormalForm.flat_remainder' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_remainder

/-- info: 'NormalForm.flat_digit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms flat_digit

/-- info: 'NormalForm.quotient_of_sum' depends on axioms: [propext] -/
#guard_msgs in
#print axioms quotient_of_sum

/-- info: 'NormalForm.number_together' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms number_together

/-- info: 'NormalForm.quotient_together' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms quotient_together

/-- info: 'NormalForm.digits_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digits_sum

/-- info: 'NormalForm.digits_together' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digits_together

/-- info: 'NormalForm.bounds_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bounds_hold

/-- info: 'NormalForm.written_together' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms written_together

/-! ### Comparisons of two loop coordinates and a number -/

example : Statement.solvable_iff := solvable_iff
example : Statement.solvable_computed := solvable_computed
example : Statement.derives_complete := derives_complete
example : Statement.closure_bounds := closure_bounds
example : Statement.closure_reached := closure_reached
example : Statement.implies_iff := implies_iff
example : Statement.closure_unique := closure_unique
example : Statement.solutions_unique := solutions_unique
example : Statement.test_cases := test_cases
example : Statement.test_decided := test_decided
example : Statement.test_mixed := test_mixed
example : Statement.nest_points := nest_points
example : Statement.nest_unique := nest_unique

/-- info: 'NormalForm.solvable_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms solvable_iff

/-- info: 'NormalForm.solvable_computed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms solvable_computed

/-- info: 'NormalForm.derives_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms derives_complete

/-- info: 'NormalForm.closure_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms closure_bounds

/-- info: 'NormalForm.closure_reached' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms closure_reached

/-- info: 'NormalForm.implies_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms implies_iff

/-- info: 'NormalForm.closure_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms closure_unique

/-- info: 'NormalForm.solutions_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms solutions_unique

/-- info: 'NormalForm.test_cases' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms test_cases

/-- info: 'NormalForm.test_decided' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms test_decided

/-- info: 'NormalForm.test_mixed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms test_mixed

/-- info: 'NormalForm.nest_points' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_points

/-- info: 'NormalForm.nest_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_unique

/-! ### A function of one loop variable in its digits -/

example : Statement.digit_lines := digit_lines
example : Statement.digit_lines_at := digit_lines_at
example : Statement.digit_slopes := digit_slopes
example : Statement.digit_table := digit_table
example : Statement.formula_slope := formula_slope
example : Statement.digit_least := digit_least
example : Statement.digit_least_slope := digit_least_slope
example : Statement.digit_none := digit_none
example : Statement.form_line := form_line
example : Statement.digit_box := digit_box
example : Statement.digit_parts := digit_parts
example : Statement.digit_splits := digit_splits
example : Statement.digit_choice := digit_choice
example : Statement.digit_threshold := digit_threshold
example : Statement.digit_short := digit_short
example : Statement.digit_no_box := digit_no_box
example : Statement.digit_shift := digit_shift
example : Statement.digit_chain := digit_chain
example : Statement.digit_last := digit_last

/-- info: 'NormalForm.digit_lines' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_lines

/-- info: 'NormalForm.digit_lines_at' depends on axioms: [propext] -/
#guard_msgs in
#print axioms digit_lines_at

/-- info: 'NormalForm.digit_slopes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_slopes

/-- info: 'NormalForm.digit_table' depends on axioms: [propext] -/
#guard_msgs in
#print axioms digit_table

/-- info: 'NormalForm.formula_slope' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms formula_slope

/-- info: 'NormalForm.digit_least' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_least

/-- info: 'NormalForm.digit_least_slope' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_least_slope

/-- info: 'NormalForm.digit_none' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_none

/-- info: 'NormalForm.form_line' depends on axioms: [propext] -/
#guard_msgs in
#print axioms form_line

/-- info: 'NormalForm.digit_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_box

/-- info: 'NormalForm.digit_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_parts

/-- info: 'NormalForm.digit_splits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_splits

/-- info: 'NormalForm.digit_choice' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_choice

/-- info: 'NormalForm.digit_threshold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_threshold

/-- info: 'NormalForm.digit_short' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_short

/-- info: 'NormalForm.digit_no_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_no_box

/-- info: 'NormalForm.digit_shift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_shift

/-- info: 'NormalForm.digit_chain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_chain

/-- info: 'NormalForm.digit_last' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms digit_last

/-! ### Places whose cell is a whole-number sum of the loops -/

example : Statement.place_box := place_box
example : Statement.place_proper := place_proper
example : Statement.place_injective := place_injective
example : Statement.box_spelling := box_spelling
example : Statement.same_cells := same_cells
example : Statement.same_cells_link := same_cells_link
example : Statement.same_reads := same_reads
example : Statement.reads_times := reads_times
example : Statement.same_reads_times := same_reads_times
example : Statement.box_order := box_order
example : Statement.box_end_to_end := box_end_to_end
example : Statement.box_new_side := box_new_side
example : Statement.box_interleaved := box_interleaved
example : Statement.box_row_new := box_row_new
example : Statement.box_row_end := box_row_end
example : Statement.box_only := box_only
example : Statement.box_only_union := box_only_union
example : Statement.tie_exists := tie_exists
example : Statement.tie_unique := tie_unique
example : Statement.sum_ends := sum_ends
example : Statement.tie_check := tie_check
example : Statement.tie_solved := tie_solved
example : Statement.same_loop := same_loop
example : Statement.tie_dependences := tie_dependences
example : Statement.share_back := share_back
example : Statement.share_ahead := share_ahead

/-- info: 'NormalForm.place_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms place_box

/-- info: 'NormalForm.place_proper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms place_proper

/-- info: 'NormalForm.place_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms place_injective

/-- info: 'NormalForm.box_spelling' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_spelling

/-- info: 'NormalForm.same_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_cells

/-- info: 'NormalForm.same_cells_link' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_cells_link

/-- info: 'NormalForm.same_reads' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_reads

/-- info: 'NormalForm.reads_times' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reads_times

/-- info: 'NormalForm.same_reads_times' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_reads_times

/-- info: 'NormalForm.box_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_order

/-- info: 'NormalForm.box_end_to_end' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_end_to_end

/-- info: 'NormalForm.box_new_side' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_new_side

/-- info: 'NormalForm.box_interleaved' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_interleaved

/-- info: 'NormalForm.box_row_new' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_row_new

/-- info: 'NormalForm.box_row_end' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_row_end

/-- info: 'NormalForm.box_only' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_only

/-- info: 'NormalForm.box_only_union' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_only_union

/-- info: 'NormalForm.tie_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tie_exists

/-- info: 'NormalForm.tie_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tie_unique

/-- info: 'NormalForm.sum_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sum_ends

/-- info: 'NormalForm.tie_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tie_check

/-- info: 'NormalForm.tie_solved' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tie_solved

/-- info: 'NormalForm.same_loop' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms same_loop

/-- info: 'NormalForm.tie_dependences' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tie_dependences

/-- info: 'NormalForm.share_back' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms share_back

/-- info: 'NormalForm.share_ahead' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms share_ahead

/-! ### Places with a threshold in a coordinate -/

example : Statement.short_line := short_line
example : Statement.coarsest_unique := coarsest_unique
example : Statement.coarsest_fewest := coarsest_fewest
example : Statement.coarsest_line := coarsest_line
example : Statement.coarsest_values := coarsest_values
example : Statement.place_one_piece := place_one_piece
example : Statement.coarsest_fixed := coarsest_fixed
example : Statement.pieces_number := pieces_number
example : Statement.bent_trips := bent_trips
example : Statement.bent_cells := bent_cells
example : Statement.bent_reads := bent_reads
example : Statement.bent_repeats := bent_repeats
example : Statement.place_repeats := place_repeats
example : Statement.pieces_meet := pieces_meet
example : Statement.pieces_meet_alone := pieces_meet_alone
example : Statement.bent_tie := bent_tie
example : Statement.bent_tie_trip := bent_tie_trip
example : Statement.bent_dependences := bent_dependences
example : Statement.bent_share := bent_share
example : Statement.piece_dependences := piece_dependences
example : Statement.piece_share_back := piece_share_back
example : Statement.bent_share_ahead := bent_share_ahead
example : Statement.pieces_of_expressions := pieces_of_expressions
example : Statement.threshold_pieces := threshold_pieces

/-- info: 'NormalForm.short_line' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms short_line

/-- info: 'NormalForm.coarsest_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coarsest_unique

/-- info: 'NormalForm.coarsest_fewest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coarsest_fewest

/-- info: 'NormalForm.coarsest_line' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coarsest_line

/-- info: 'NormalForm.coarsest_values' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coarsest_values

/-- info: 'NormalForm.place_one_piece' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms place_one_piece

/-- info: 'NormalForm.coarsest_fixed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coarsest_fixed

/-- info: 'NormalForm.pieces_number' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pieces_number

/-- info: 'NormalForm.bent_trips' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_trips

/-- info: 'NormalForm.bent_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_cells

/-- info: 'NormalForm.bent_reads' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_reads

/-- info: 'NormalForm.bent_repeats' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_repeats

/-- info: 'NormalForm.place_repeats' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms place_repeats

/-- info: 'NormalForm.pieces_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pieces_meet

/-- info: 'NormalForm.pieces_meet_alone' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pieces_meet_alone

/-- info: 'NormalForm.bent_tie' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_tie

/-- info: 'NormalForm.bent_tie_trip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_tie_trip

/-- info: 'NormalForm.bent_dependences' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_dependences

/-- info: 'NormalForm.bent_share' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_share

/-- info: 'NormalForm.piece_dependences' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms piece_dependences

/-- info: 'NormalForm.piece_share_back' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms piece_share_back

/-- info: 'NormalForm.bent_share_ahead' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bent_share_ahead

/-- info: 'NormalForm.pieces_of_expressions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pieces_of_expressions

/-- info: 'NormalForm.threshold_pieces' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms threshold_pieces

/-! ### Sibling loops of one index map -/

example : Statement.cover_count := cover_count
example : Statement.cover_count_apart := cover_count_apart
example : Statement.cover_around := cover_around
example : Statement.cover_only := cover_only
example : Statement.cover_judges := cover_judges
example : Statement.cover_order := cover_order
example : Statement.cover_groups := cover_groups
example : Statement.cover_cells := cover_cells
example : Statement.cover_place := cover_place
example : Statement.cover_one_loop := cover_one_loop
example : Statement.one_map := one_map
example : Statement.one_map_shift := one_map_shift
example : Statement.one_map_part := one_map_part
example : Statement.trip_boxes_meet := trip_boxes_meet
example : Statement.trip_box_count := trip_box_count
example : Statement.trip_ends := trip_ends
example : Statement.inner_count := inner_count
example : Statement.triangle_count := triangle_count

/-- info: 'NormalForm.cover_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_count

/-- info: 'NormalForm.cover_count_apart' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_count_apart

/-- info: 'NormalForm.cover_around' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_around

/-- info: 'NormalForm.cover_only' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_only

/-- info: 'NormalForm.cover_judges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_judges

/-- info: 'NormalForm.cover_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_order

/-- info: 'NormalForm.cover_groups' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_groups

/-- info: 'NormalForm.cover_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_cells

/-- info: 'NormalForm.cover_place' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_place

/-- info: 'NormalForm.cover_one_loop' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cover_one_loop

/-- info: 'NormalForm.one_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_map

/-- info: 'NormalForm.one_map_shift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_map_shift

/-- info: 'NormalForm.one_map_part' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_map_part

/-- info: 'NormalForm.trip_boxes_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trip_boxes_meet

/-- info: 'NormalForm.trip_box_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trip_box_count

/-- info: 'NormalForm.trip_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trip_ends

/-- info: 'NormalForm.inner_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms inner_count

/-- info: 'NormalForm.triangle_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms triangle_count

/-! ### The box that a set of cells must be -/

example : Statement.leads_out := leads_out
example : Statement.next_edge := next_edge
example : Statement.directions_of_box := directions_of_box
example : Statement.nest_of_set := nest_of_set
example : Statement.nest_proper := nest_proper
example : Statement.nest_reaches := nest_reaches
example : Statement.nest_finds := nest_finds
example : Statement.nest_decides := nest_decides
example : Statement.nest_count := nest_count
example : Statement.nest_fill_cover := nest_fill_cover
example : Statement.box_count := box_count
example : Statement.box_least_outside := box_least_outside
example : Statement.marks_enough := marks_enough
example : Statement.one_nest := one_nest
example : Statement.one_nest_is := one_nest_is

/-- info: 'NormalForm.leads_out' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms leads_out

/-- info: 'NormalForm.next_edge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms next_edge

/-- info: 'NormalForm.directions_of_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms directions_of_box

/-- info: 'NormalForm.nest_of_set' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_of_set

/-- info: 'NormalForm.nest_proper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_proper

/-- info: 'NormalForm.nest_reaches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_reaches

/-- info: 'NormalForm.nest_finds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_finds

/-- info: 'NormalForm.nest_decides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_decides

/-- info: 'NormalForm.nest_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_count

/-- info: 'NormalForm.nest_fill_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nest_fill_cover

/-- info: 'NormalForm.box_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_count

/-- info: 'NormalForm.box_least_outside' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_least_outside

/-- info: 'NormalForm.marks_enough' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms marks_enough

/-- info: 'NormalForm.one_nest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_nest

/-- info: 'NormalForm.one_nest_is' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_nest_is

/-! ### Sibling loops whose ranges read the loop around them -/

example : Statement.stairs_rows := stairs_rows
example : Statement.stairs_ends := stairs_ends
example : Statement.stairs_count := stairs_count
example : Statement.stairs_never_cross := stairs_never_cross
example : Statement.stairs_meet := stairs_meet
example : Statement.nests_meet := nests_meet
example : Statement.stairs_loops := stairs_loops
example : Statement.stairs_comparisons := stairs_comparisons
example : Statement.stairs_box := stairs_box
example : Statement.stairs_fill := stairs_fill
example : Statement.stairs_around := stairs_around
example : Statement.stairs_fill_box := stairs_fill_box
example : Statement.stairs_join := stairs_join
example : Statement.row_cover_around := row_cover_around
example : Statement.row_cover_count := row_cover_count
example : Statement.row_cover_only := row_cover_only
example : Statement.row_cover_stairs := row_cover_stairs
example : Statement.shared_loops := shared_loops
example : Statement.stairs_marks := stairs_marks
example : Statement.stairs_one_nest := stairs_one_nest

/-- info: 'NormalForm.stairs_rows' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_rows

/-- info: 'NormalForm.stairs_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_ends

/-- info: 'NormalForm.stairs_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_count

/-- info: 'NormalForm.stairs_never_cross' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_never_cross

/-- info: 'NormalForm.stairs_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_meet

/-- info: 'NormalForm.nests_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nests_meet

/-- info: 'NormalForm.stairs_loops' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_loops

/-- info: 'NormalForm.stairs_comparisons' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_comparisons

/-- info: 'NormalForm.stairs_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_box

/-- info: 'NormalForm.stairs_fill' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_fill

/-- info: 'NormalForm.stairs_around' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_around

/-- info: 'NormalForm.stairs_fill_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_fill_box

/-- info: 'NormalForm.stairs_join' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_join

/-- info: 'NormalForm.row_cover_around' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms row_cover_around

/-- info: 'NormalForm.row_cover_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms row_cover_count

/-- info: 'NormalForm.row_cover_only' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms row_cover_only

/-- info: 'NormalForm.row_cover_stairs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms row_cover_stairs

/-- info: 'NormalForm.shared_loops' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms shared_loops

/-- info: 'NormalForm.stairs_marks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_marks

/-- info: 'NormalForm.stairs_one_nest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_one_nest

/-! ### Guards, and ranges that read several loops -/

example : Statement.guard_parts := guard_parts
example : Statement.guards_parts := guards_parts
example : Statement.loops_far := loops_far
example : Statement.loops_ends := loops_ends
example : Statement.loops_long := loops_long
example : Statement.loops_box := loops_box
example : Statement.box_inner_count := box_inner_count
example : Statement.loops_count := loops_count
example : Statement.loops_count_slices := loops_count_slices
example : Statement.loops_apart := loops_apart
example : Statement.loops_meet := loops_meet
example : Statement.loops_meet_slices := loops_meet_slices
example : Statement.loops_level := loops_level
example : Statement.loops_around := loops_around
example : Statement.loops_fill := loops_fill
example : Statement.stairs_nest := stairs_nest

/-- info: 'NormalForm.guard_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms guard_parts

/-- info: 'NormalForm.guards_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms guards_parts

/-- info: 'NormalForm.loops_far' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_far

/-- info: 'NormalForm.loops_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_ends

/-- info: 'NormalForm.loops_long' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_long

/-- info: 'NormalForm.loops_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_box

/-- info: 'NormalForm.box_inner_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms box_inner_count

/-- info: 'NormalForm.loops_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_count

/-- info: 'NormalForm.loops_count_slices' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_count_slices

/-- info: 'NormalForm.loops_apart' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_apart

/-- info: 'NormalForm.loops_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_meet

/-- info: 'NormalForm.loops_meet_slices' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_meet_slices

/-- info: 'NormalForm.loops_level' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_level

/-- info: 'NormalForm.loops_around' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_around

/-- info: 'NormalForm.loops_fill' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_fill

/-- info: 'NormalForm.stairs_nest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms stairs_nest

/-! ### A nest with empty ranges, cut into full nests -/

example : Statement.loops_keep := loops_keep
example : Statement.loops_keep_length := loops_keep_length
example : Statement.loops_cut := loops_cut
example : Statement.loops_cut_none := loops_cut_none
example : Statement.loops_cut_length := loops_cut_length
example : Statement.loops_cut_two := loops_cut_two
example : Statement.loops_cut_three := loops_cut_three
example : Statement.loops_fill_cuts := loops_fill_cuts
example : Statement.loops_joined := loops_joined
example : Statement.loops_join := loops_join
example : Statement.loops_join_same := loops_join_same
example : Statement.loops_form := loops_form

/-- info: 'NormalForm.loops_keep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_keep

/-- info: 'NormalForm.loops_keep_length' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_keep_length

/-- info: 'NormalForm.loops_cut' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_cut

/-- info: 'NormalForm.loops_cut_none' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_cut_none

/-- info: 'NormalForm.loops_cut_length' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_cut_length

/-- info: 'NormalForm.loops_cut_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_cut_two

/-- info: 'NormalForm.loops_cut_three' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_cut_three

/-- info: 'NormalForm.loops_fill_cuts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_fill_cuts

/-- info: 'NormalForm.loops_joined' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_joined

/-- info: 'NormalForm.loops_join' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_join

/-- info: 'NormalForm.loops_join_same' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_join_same

/-- info: 'NormalForm.loops_form' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms loops_form

end NormalForm
