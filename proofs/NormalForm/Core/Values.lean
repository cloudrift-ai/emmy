import Mathlib.Data.List.Range
import Mathlib.Data.List.Pairwise
import Mathlib.Data.List.Flatten
import NormalForm.Core.Reader

/-!
# A function on a range, read off its values

A function of one loop variable on `0..n` is the list of its `n` values. A shorter description is the values ahead of
some place and a period past it, on each class of which the function is a line. The reader tries these from the shortest
on, and the list itself is the last guess. So it always finds one, whatever the function is.
-/

namespace NormalForm.Core

/-- The first values of a function on `0..size`. From `past` on each class of `period` is the line through its first two
values. -/
structure Table where
  size : ℕ
  past : ℕ
  period : ℕ
  first : List ℤ
deriving DecidableEq

def Table.at (T : Table) (x : ℕ) : ℤ :=
  if x < T.past then T.first.getD x 0
  else
    let y := T.past + (x - T.past) % T.period
    T.first.getD y 0 + ((x - T.past) / T.period : ℕ) * (T.first.getD (y + T.period) 0 - T.first.getD y 0)

/-- The values it says. -/
def Table.values (T : Table) : List ℤ := (List.range T.size).map T.at

/-- The table that keeps `count` values of the list, with two for each class of the period. -/
def Table.keep (values : List ℤ) (count period : ℕ) : Table :=
  ⟨values.length, count - 2 * period, period, values.take count⟩

/-- The tables to try: by how many values they keep, then by the period, and at last the whole list. -/
def tables (values : List ℤ) : List Table :=
  ((List.range values.length).flatMap fun count => (List.range (count / 2)).map fun p => .keep values count (p + 1)) ++
    [⟨values.length, values.length, 1, values⟩]

/-- The form of a function on a range. -/
def table : Reader Table.values := .first _ tables

lemma list_right (values : List ℤ) : (Table.mk values.length values.length 1 values).values = values := by
  refine List.ext_getElem (by simp [Table.values]) fun i h _ => ?_
  have : i < values.length := by simpa [Table.values] using h
  simp [Table.values, Table.at, this]

/-- **Every function on a range has a form.** -/
theorem table_total (values : List ℤ) : (table.read values).isSome :=
  Reader.first_finds.2 ⟨_, List.mem_append_right _ (List.mem_singleton_self _), list_right values⟩

/-- **No right table keeps fewer values.** -/
theorem table_short {values : List ℤ} {T : Table} (h : table.read values = some T) {count period : ℕ} (pos : 0 < period)
    (two : 2 * period ≤ count) (le : count ≤ values.length) (right : (Table.keep values count period).values = values) :
    T.first.length ≤ count := by
  have most : ∀ S ∈ tables values, S.first.length ≤ values.length := by
    simp only [tables, Table.keep, List.mem_append, List.mem_flatMap, List.mem_map, List.mem_singleton]
    rintro S (⟨c, _, p, _, rfl⟩ | rfl) <;> simp
  have sorted : (tables values).Pairwise fun S T => S.first.length ≤ T.first.length := by
    refine List.pairwise_append.2 ⟨List.pairwise_flatMap.2 ⟨fun c _ => ?_, ?_⟩, by simp, fun S hS T hT => ?_⟩
    · exact List.pairwise_map.2 (List.pairwise_of_forall fun _ _ => le_rfl)
    · refine List.pairwise_lt_range.imp fun lt S hS T hT => ?_
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hS
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hT
      simp only [Table.keep, List.length_take]
      omega
    · rw [List.mem_singleton.1 hT]
      exact most S (List.mem_append_left _ hS)
  obtain ⟨_, before, after, split, wrong⟩ := List.find?_eq_some_iff_append.1 h
  obtain rfl | lt := le.eq_or_lt
  · exact most T (split ▸ by simp)
  · have mem : Table.keep values count period ∈ before ++ T :: after := split ▸ List.mem_append_left _
      (List.mem_flatMap.2 ⟨count, List.mem_range.2 lt, List.mem_map.2 ⟨period - 1, by simp; omega, by
        rw [Nat.sub_add_cancel pos]⟩⟩)
    have len : (Table.keep values count period).first.length = count := by simp [Table.keep, le]
    obtain mem | mem := List.mem_append.1 mem
    · simpa [right] using wrong _ mem
    · obtain rfl | mem := List.mem_cons.1 mem
      · exact len.le
      · exact ((List.pairwise_cons.1 (List.pairwise_append.1 (split ▸ sorted)).2.1).1 _ mem).trans len.le

end NormalForm.Core
