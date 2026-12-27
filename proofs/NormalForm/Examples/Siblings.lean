import NormalForm.OneLoop
import NormalForm.Examples.Places

/-!
# Sibling loops of one index map

A box of trips is written by its first trip and the one past its last, in each coordinate.
-/

namespace NormalForm.Examples

/-- `O[i]`, whatever the range of the loop: the parts say where it runs. Then `O[i, j]`. -/
def lineMap : Place 1 1 := ⟨![4], point1 0, ![point1 1]⟩
def planeMap : Place 2 2 := ⟨![4, 4], point 0 0, ![point 1 0, point 0 1]⟩

/-- A proper place whose loops all take two trips or more has independent columns. -/
theorem all_independent {n m : ℕ} {P : Place n m} (proper : P.Proper) (long : ∀ i, 2 ≤ P.range i) :
    LinearIndependent ℤ P.column :=
  ((place_proper _ _ P).1 proper).2.comp (fun i => ⟨i, long i⟩) fun _ _ h => congrArg Subtype.val h

theorem lineMap_independent : LinearIndependent ℤ lineMap.column := all_independent (by decide) (by decide)
theorem planeMap_independent : LinearIndependent ℤ planeMap.column := all_independent (by decide) (by decide)

/-- The rows `0..4` and `4..8`. -/
def twoRows : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![4], tripBox ![4] ![8]]

/-- `O[i + 4]` over `0..4`. -/
def lineFrom4 : Place 1 1 := { lineMap with corner := point1 4 }

-- Beside `O[i]` over `0..4` it is the trips `4..8` of that map, and 4 is the only shift. Then the two are one loop.
example : lineFrom4.cells = (tripBox ![4] ![8]).image lineMap.cell := by
  rw [(one_map_part _ _ lineMap lineFrom4 ![4] rfl (by decide)).2]
  exact congrArg (Finset.image _) (by decide)
example (k : Fin 1 → ℤ) (h : ∀ x, lineFrom4.cell x = lineMap.cell (x + k)) : k = ![4] :=
  one_map_shift _ _ lineMap lineFrom4 lineMap_independent 0 0 k ![4] rfl (h 0) (by decide)
example : lineMap.cells ∪ lineFrom4.cells = (lineMap.over twoRows).cells := by decide

/-- Five boxes laid as a pinwheel: 1 by 2, 2 by 1, 1 by 2, 2 by 1, and the trip in the middle. -/
def pinwheel : List (Finset (Fin 2 → ℤ)) :=
  [tripBox ![0, 0] ![1, 2], tripBox ![0, 2] ![2, 3], tripBox ![2, 1] ![3, 3], tripBox ![1, 0] ![3, 1],
    tripBox ![1, 1] ![2, 2]]

-- Together they are 3 by 3, and no two of them are a box. So joining two at a time does not find it.
example : FillCover pinwheel ∧ cover pinwheel = tripBox ![0, 0] ![3, 3] := by decide
example : pinwheel.Pairwise fun S T => ¬ FillCover [S, T] := by decide

/-- `j in 0..i + 1` and `j in i + 1..4`, both under `i in 0..4`. -/
def triangles : List (Finset (Fin 2 → ℤ)) :=
  [withInner (tripBox ![0] ![4]) (fun _ => 0) fun x => x 0 + 1,
    withInner (tripBox ![0] ![4]) (fun x => x 0 + 1) fun _ => 4]

-- That no two parts share a trip has to be asked beside the count. `{0, 1}`, `{1, 2}` and `{4}` have 5 trips, as `0..5`
-- has. They are not `0..5`, since they share the trip 1 and miss the trip 3.
def shared : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![2], tripBox ![1] ![3], tripBox ![4] ![5]]
example : cover shared = tripBox ![0] ![5] ∧ countOf shared = (cover shared).card ∧ ¬ FillCover shared ∧
    together shared ≠ cover shared := by decide

-- The rows `0..4` and `5..9` share no trip, and have 8 trips for a cover of 9.
def apart : List (Finset (Fin 1 → ℤ)) := [tripBox ![0] ![4], tripBox ![5] ![9]]
example : apart.Pairwise Disjoint ∧ countOf apart = 8 ∧ (cover apart).card = 9 ∧ ¬ FillCover apart := by decide

-- A part beside itself, joined into one group, is that part. So the groups fill their cover and the parts do not.
example : FillCover ([[tripBox ![0] ![2], tripBox ![0] ![(2 : ℤ)]]].map together) ∧
    ¬ FillCover [tripBox ![0] ![2], tripBox ![0] ![(2 : ℤ)]] := by decide

-- Boxes are judged by their ends alone, so the sizes cost nothing: 8 million trips here.
example : FillCover [tripBox ![0, 0] ![1000, 4096], tripBox ![1000, 0] ![1999, (4096 : ℤ)]] := by
  have ends := (trip_ends 2).1
  have some {lo hi : Fin 2 → ℤ} (h : ∀ i, lo i < hi i) : (tripBox lo hi).Nonempty :=
    ⟨lo, mem_tripBox.2 fun i => ⟨le_rfl, h i⟩⟩
  have h := some (lo := ![0, 0]) (hi := ![1000, 4096]) (by decide)
  have h' := some (lo := ![1000, 0]) (hi := ![1999, 4096]) (by decide)
  have low := funext fun i => ((trip_ends 2).2 _ _ h h' i).1
  have high := funext fun i => ((trip_ends 2).2 _ _ h h' i).2
  rw [(ends _ _ h).1, (ends _ _ h').1] at low
  rw [(ends _ _ h).2, (ends _ _ h').2] at high
  refine ⟨List.pairwise_pair.2 (not_not.1 (mt (trip_boxes_meet _ _ _ _ _).1 (by decide))), ?_⟩
  rw [cover, together_cons, together_cons, together_nil, Finset.union_empty, low, high, countOf_cons, countOf_cons,
    countOf_nil, trip_box_count, trip_box_count, trip_box_count]
  decide

/-! Where the rule stops: a nest in another direction than the loops. -/

/-- The trips `(a, 0)` and `(a + 1, 1)`, for `a` in `0..4`. -/
def slanted : List (Finset (Fin 2 → ℤ)) := [tripBox ![0, 0] ![4, 1], tripBox ![1, 1] ![5, 2]]

/-- Yet their cells are one proper box, with the sides `(1, 1)` by 2 and `(1, 0)` by 4: each row starts one further
on. -/
def slantedBox : Box 2 := ⟨point 0 0, [(point 1 1, 2), (point 1 0, 4)]⟩

example : slantedBox.Proper ∧
    slantedBox.MadeOf [⟨point 0 0, [(point 1 0, 4)]⟩, ⟨point 1 1, [(point 1 0, 4)]⟩] := by
  have := box_new_side 2 (point 0 0) (point 1 1) [(point 1 0, 4)] (by decide)
  rw [show point 1 1 - point 0 0 = point 1 1 by decide] at this
  exact ⟨by decide, this.2 (by decide)⟩
example : slanted.map (Finset.image planeMap.cell) =
    [(Box.mk (point 0 0) [(point 1 0, 4)]).cells, (Box.mk (point 1 1) [(point 1 0, 4)]).cells] := by decide

end NormalForm.Examples
