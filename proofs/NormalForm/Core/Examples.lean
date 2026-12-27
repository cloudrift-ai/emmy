import NormalForm.Core.Box
import NormalForm.Core.Nest
import NormalForm.Core.Values

/-!
# What the readers do, on small sets
-/

namespace NormalForm.Core

/-! A box of cells. The directions are found, also where they depend on each other and no two trips share a cell. -/

example : (box (G := ℤ)).read (cells 7 [(6, 2), (2, 3)]) = some (7, [(2, 6)]) := by decide +kernel
example : (box (G := ℤ)).read (cells 0 [(3, 2), (2, 2)]) = some (0, [(2, 2), (3, 2)]) := by decide +kernel
/-- Two sets that the compiler gave two forms on 2026-12-27, by how their parts were written. Each is one box. -/
example : (box (G := ℤ)).read {0, 1, 2, 3, 4, 5} = some (0, [(1, 6)]) ∧
    (box (G := ℤ)).read {0, 2, 3, 4, 5, 7} = some (0, [(2, 3), (3, 2)]) := by decide +kernel
example : (box (G := ℤ)).read {0, 1, 3} = none := by decide +kernel

/-! A nest. `for i in 0..5: for j in i..3` has two empty rows, and is read as the triangle it is. -/

def triangle (past : ℤ) : Nest 2 := (((), (0 : ℤ), past), ((0 : ℤ), 1), ((3 : ℤ), 0))

example : (nest 2).read (triangle 5).trips = some (triangle 3) := by decide +kernel

/-- **Where it breaks.** `for i in 0..6: for j in (i + 1) / 2 ..= i / 2` has a row for even `i` alone. Its rows have no
gap, and its outer trips do. So with quotients as ends a guard still may leave no nest. -/
example : let U := inside (Finset.Ico (0 : ℤ) 6) (fun i => (i + 1) / 2) fun i => i / 2 + 1
    outer U = {0, 2, 4} := by decide +kernel

/-! A function on a range: `max(x - 3, 0)`, `x % 2`, and one with no short form. -/

example : table.read [0, 0, 0, 0, 1, 2, 3, 4] = some ⟨8, 3, 1, [0, 0, 0, 0, 1]⟩ := by decide +kernel
example : table.read [0, 1, 0, 1, 0, 1] = some ⟨6, 0, 2, [0, 1, 0, 1]⟩ := by decide +kernel
example : table.read [3, 1, 4, 1] = some ⟨4, 4, 1, [3, 1, 4, 1]⟩ := by decide +kernel

end NormalForm.Core
