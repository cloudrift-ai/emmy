# One fusion path: core loop fusion does the job of the sibling merge

Two pieces of code join loop nests today: core loop fusion, and the merge of sibling nests in the normal form. This plan
makes them one. It is part of the work of `subroutine-form.md` and follows that plan's rules for every PR.

Every decision below is the user's and is settled. A session does not reopen one; it builds it. A session that finds a
decision cannot be built reports the smallest kernel that shows why and waits. Each session updates the sections of its
own work in its own PRs.

## The design, decided

1. **One path.** Core loop fusion finds loops to merge and fuses them by inlining the producer into the consumer. The
   inlining stops being required: two nests whose loop extents align are merged, with or without a producer to inline.
   The user: "We need to stop requiring the inlining, just merge if loop extents align in this case."
2. **A join needs a map between the loops of two nests.** It comes from a buffer between them (the indices of the store
   and the load), or from extents alone. One of the two is enough. The core is one function; kernel fusion calls it with
   the buffer to join along, and the joining of nests with no buffer between them calls it with none.
3. **With no buffer, loops pair by extent.** A loop pairs with the first free loop of equal extent, in the order of the
   stored index.
4. **Maximal fusion, smallest form.** Nests share every loop they may share. Sharing that adds work is still taken; a
   later cut in Tile IR removes the work where evidence says so. No size, cost or count decides a form.
5. **The body is a set of definitions.** A kernel stores each cell once, and a load of a buffer the kernel stores reads
   what the kernel stores there. The order of the text says nothing.

## The forms, decided

Each has a case in the test set (see "The test set"). The numbers are the ones used in the discussion with the user.

| # | Case | The form |
| --- | --- | --- |
| 1 | One loop against several loops over the same cells (`T[h]` over 6, `T[3*a+b]` over 2 and 3) | A map between loop extents takes a group of loops for one loop. A coordinate is cut only where a read needs it; loops read only together are one loop |
| 2 | A recurrence's parameters, one per coordinate or one per part | The same rule: a parameter is a coordinate |
| 3 | A loop read by a quotient or a remainder | The loop is cut into the loops of its digits and every index is affine. Where the divisors do not nest it is still cut, by one stable rule: smaller divisors first. The read by the divisor not taken keeps a quotient |
| 4 | Two updates of one fold in one block, in either order | One order. The updates do not depend on each other, and the normal form places each statement as far out as what it reads allows |
| 5 | A reader of a step of a state, written inside the loop of steps or after it | The reader shares the loop of steps |
| 6 | Sharing a loop makes a value be computed more often | The loop is shared. Not a problem of the form |
| 7 | A fold beside a store over the same loop | One loop. A fold's loop is a loop like any other |

Cases 1, 2 and 3 are one rule, the coordinate rule, built as one step that reads the cuts a body needs once and writes
the loops from that. It was tried as two steps, a split and a join, and the join left 8 stored forms not final.

The spelling of a split coordinate is a contract with the tile's side (#1618): a loop `h` of extent `n` read by `h / d`
or `h % d`, `d` dividing `n`, is loops `q in 0..n/d` outside and `r in 0..d` inside, and `h` is `d*q + r`.

## What the code does today

Found by reading main; a session verifies before relying on it.

- Core fusion's join turns each stored value of a region into a subroutine whose parameters are the producer's loops,
  and each load of it into a call at the load's index. The kept stores stay side by side as root nests.
- Building the kernel then normalizes the body. The expansion of calls puts the value in place of each call and places
  every statement at the outermost loop that binds what it reads.
- The merge of sibling nests then pairs the loops of the root nests that are left and writes them as one nest. It is the
  only code that puts two stores under one loop. It also runs for the storing kernel of a recurrence, for the merge of
  copies and for a kernel's identity.
- Since #1610 core fusion puts kernels with no data path between them into one region, and leaves their joining to the
  merge.

So the two are not the same code doing one job twice: one inlines, the other pairs loops. The decision is that the
pairing becomes part of the first, with the inlining optional, and the second is no longer a path of its own.

## Open: what the one path must still answer

These have no decided solution. A session that reaches one reports the smallest kernel and what the path lacks.

- **A fold's own loop.** It is inside the producer, not one of its parameters, so the inlining does not see it. The
  form is decided (case 7); how the one path pairs that loop is not.
- **A load of an earlier round.** It cannot be replaced by a value. Only the 42 storing kernels of recurrences hold a
  store and a load of one buffer in one body, and one writer makes them. Either the one path treats the loop of steps as
  an ordinary shared loop that keeps its order, or that writer writes the shared loops itself.
- **The check that sharing is legal.** Sharing a loop across data is legal where each round reads only what that round
  or an earlier one stores. One check, written once.

Core fusion's inlining refuses three things today. None is decided:

- A store whose index is not plain loop names, such as `T[3*a + b]`. The coordinate rule covers digits only.
- A buffer stored in parts by two stores, such as a seed slot and the slots of the steps, or a concatenation.
- A reader of a store that holds a running fold.

Forms nobody decided, so no test holds them: loops of 8 and of 6 over one buffer (two nests today); a store and its
reader where the buffer is also an output (main keeps the load of the cell just stored); a reader at two cells of what a
sibling stores.

## The work

| Work | Where | State |
| --- | --- | --- |
| Kernels with no data path between them are one region | #1610 | on main |
| The test set of the forms above | session `fusion-form-cases` | being written; goes to main first |
| The one path: core fusion merges by extent with no inlining | session `one-fusion-path` | prototype |
| The coordinate rule (cases 1, 2, 3) | #1600 to #1613, session `split-coordinates` | prototype stack |
| The order of a fold's updates (case 4) | #1620, session `fold-updates-one-order` | a PR for main |
| The tile's reading of a split coordinate | #1618 | in the main plan |
| A smaller merge of sibling nests | #1614, #1616 | parked: the merge is to go, not to shrink |

What the parked stack found stays useful: only the storing kernels of recurrences hold a store and a load of one buffer
in one body; and the merge's reading of states can be one fact, whether a loop runs its rounds in order.

Order: the test set lands; the one path is built against it; the coordinate rule is built against it; then the Tile lift
reads the forms the new rules write. Until lowering reads them, no prototype goes to main.

## The test set

Loop IR in, the expected Loop IR out, compared by structure. A case may hold several spellings of one computation that
must all give the one form. A case the compiler does not meet yet is marked as an expected failure, and a marked case
that starts to pass fails the run until its mark is taken off. A mark is never added to make a red case green.

## Checks every PR reports

- Which cases of the test set it turns green.
- Stored kernels whose form changes, of 596; how many share fewer loops and how many more; how many forms are not
  final. None may be not final. The 506 stored programs still give 596 kernels.
- For a kernel that holds a store and a load of one buffer: the same answers as main on the CPU runner, at a size the
  runner finishes, infinities compared exactly.
- Time to lower the 506 stored programs, against main measured the same day. Core fusion must not get significantly
  heavier. 8:21 on main when this was written.
- Lines added, and lines of the old merge no longer reached.
- Each rule attacked with kernels written to break it, by a reader who knows the rule's statement and not its code.
- What broke in lowering, written down and not fixed while the form is being settled.

## What it costs, to weigh before anything goes to main

- Every kernel whose form changes is re-keyed, and its measurements stop counting until a card measures it again. The
  last PR of `subroutine-form.md` owns that restamp and record.
- After the coordinate rule, 181 stored kernels fold over more than one loop, which the Tile lift does not read yet.
- On the parked stack, 134 of 596 stored kernels shared fewer loops than on main. The one path must not lose them:
  maximal fusion is the rule.
