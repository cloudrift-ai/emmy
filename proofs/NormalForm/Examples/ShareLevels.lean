import NormalForm.ShareLevels

/-!
# The level rule on the kernels of the form tests, reduced by hand and with the loops of all nests in one order
-/

namespace NormalForm.Examples

/-- A nest: its store, its loops, and the stores it loads, each with the writer's trip against its own. No input. -/
abbrev Nest := String × List String × List (String × List Ordering)

instance {K : Nests String String} {d a b} : Decidable (K.SameLoop d a b) := inferInstanceAs (Decidable (_ ∧ _))
instance {K : Nests String String} {p d a b} : Decidable (K.Together p d a b) := Nat.decidableBallLT _ _
instance {l : Load String} {d} : Decidable (l.Same d) := Nat.decidableBallLT _ _

def nestsOf (nests : List Nest) : Nests String String := ⟨fun a => ((nests.lookup a).map (·.1)).getD [],
  nests.flatMap fun (a, _, loads) => loads.map fun (b, trip) => ⟨a, b, trip⟩⟩

/-- The levels of each nest: one for each loop, and that of the store among the statements around it. At each depth they
start at 0 and rise only where a load asks for it, as often as there are nests. No theorem reads this program. -/
def levelsOf (nests : List Nest) : List (String × List ℕ) := Id.run do
  let K := nestsOf nests
  let mut found : List ((ℕ × String) × ℕ) := []
  for d in List.range 5 do
    for _ in nests do
      for l in K.loads do
        let level d a := (found.lookup (d, a)).getD 0
        if K.Together level d l.reader l.writer ∧ l.Same d then
          let up := if l.trip.getD d .eq = .gt ∨ ¬ K.SameLoop d l.reader l.writer then 1 else 0
          found := ((d, l.reader), max (level d l.reader) (level d l.writer + up)) :: found
  return nests.map fun (a, loops, _) => (a, (List.range (loops.length + 1)).map fun d => (found.lookup (d, a)).getD 0)

/-- Given in either order, the nests get these levels. -/
def Gives (nests : List Nest) (levels : List (String × List ℕ)) : Bool :=
  levelsOf nests = levels ∧ levelsOf nests.reverse = levels.reverse

-- `two_stores_share_their_loops`: one nest.
#guard Gives [("A", ["i", "j"], []), ("B", ["i", "j"], [])] [("A", [0, 0, 0]), ("B", [0, 0, 0])]

-- `fold_beside_store`: the fold `m` and the store of `W` share both loops, and `Y` stands behind the inner one.
#guard Gives [("W", ["i", "k"], []), ("m", ["i", "k"], [("m", [.eq, .lt])]), ("Y", ["i"], [("m", [])])]
  [("W", [0, 0, 0]), ("m", [0, 0, 0]), ("Y", [0, 1])]

-- `ring_of_a_state_and_three_values`: the first state `s0`, and behind it one loop of steps with all four stores. `s`
-- loads the `one` of its own trip, and that loads the `s` of the trip before.
#guard Gives [("s0", ["i"], []), ("s", ["i", "t"], [("one", []), ("one", [.eq, .lt]), ("s", [.eq, .lt]), ("s0", [])]),
    ("two", ["i", "t"], [("s", [.eq, .lt]), ("s0", [])]), ("one", ["i", "t"], [("s", [.eq, .lt]), ("s0", [])]),
    ("out", ["i", "t"], [("two", []), ("one", [])])]
  [("s0", [0, 0]), ("s", [0, 1, 1]), ("two", [0, 1, 0]), ("one", [0, 1, 0]), ("out", [0, 1, 1])]

-- `step_and_value_that_wait_under_shared_loops`: `S` loads the fold `c` of `K`, and `K` the fold `v` of the `S` before.
-- All share `h`, and all but `O` share `t`. `c` shares the loop `j` of `K` too: a fold's loop is no exception.
#guard Gives [("c", ["h", "t", "j"], [("K", []), ("c", [.eq, .eq, .lt])]),
    ("S", ["h", "t", "n"], [("c", []), ("S", [.eq, .lt])]),
    ("v", ["h", "t", "j", "n"], [("S", [.eq, .lt]), ("v", [.eq, .eq, .eq, .lt])]),
    ("K", ["h", "t", "j"], [("v", [])]), ("O", ["h", "n"], [("S", [])])]
  [("c", [0, 0, 0, 2]), ("S", [0, 0, 1, 0]), ("v", [0, 0, 0, 0, 0]), ("K", [0, 0, 0, 1]), ("O", [0, 1, 0])]

-- `state_and_reader_of_each_step`: one nest, the reader behind the state in each trip.
#guard Gives [("s", ["t", "i"], [("s", [.lt])]), ("out", ["t", "i"], [("s", [])])]
  [("s", [0, 0, 0]), ("out", [0, 0, 1])]

-- What the rule gives up. `S[i] = X[i]`, `T[i] = S[3 - i]`, `U[i] = Y[i]`: `U` could share with either, and shares with
-- `S`. Where only `S` has another loop, `U` could still share with `T`, and shares with nothing.
#guard Gives [("S", ["i"], []), ("T", ["i"], [("S", [.lt]), ("S", [.gt])]), ("U", ["i"], [])]
  [("S", [0, 0]), ("T", [1, 0]), ("U", [0, 0])]
#guard Gives [("S", ["j"], []), ("T", ["i"], [("S", [])]), ("U", ["i"], [])]
  [("S", [0, 0]), ("T", [1, 0]), ("U", [0, 0])]

-- **The order of the loops is given, and matters.** `S[i, j] = X[i, j]`, `T[i, j] = S[3 - i, j]`, `U[i] = T[3 - i, 0]`: each loads later
-- trips of `i`, so with `i` outside nothing is shared. With `j` outside, `S` and `T` share it.
#guard Gives [("S", ["i", "j"], []), ("T", ["i", "j"], [("S", [.lt, .eq]), ("S", [.gt, .eq])]),
  ("U", ["i"], [("T", [.lt]), ("T", [.gt])])] [("S", [0, 0, 0]), ("T", [1, 0, 0]), ("U", [2, 0])]
#guard Gives [("S", ["j", "i"], []), ("T", ["j", "i"], [("S", [.eq, .lt]), ("S", [.eq, .gt])]),
  ("U", ["i"], [("T", [])])] [("S", [0, 0, 0]), ("T", [0, 1, 0]), ("U", [1, 0])]

end NormalForm.Examples
