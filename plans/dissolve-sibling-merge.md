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
2. **One core, two callers.** The user: "Normalization should do loop fusion. The common loop fusion core can be re-used
   in normalization and kernel fusion. In case of kernel fusion we just supply the optional buffer along which to fuse."
   The join is a step of the normal form, so a body written as two nests reaches the same form as two kernels joined.
   Kernel fusion puts the bodies together and names the buffer between them where there is one.
3. **A join needs a map between the loops of two nests, and one source of it is enough.** The user: "Our merge
   algorithm requires two things: loop extents map, producer-consumer edge. This merge just requires one of those
   conditions." The sources, in this order:
   - A buffer one nest stores and the other loads. The indices of the store and the load give the map, and the load is
     replaced by the value.
   - A buffer both nests read. The indices of the two loads give the map, and nothing is inlined. So `P[i, j]` and
     `Q[j, i]`, both reading `X[i, j]`, share their loops with one load of `X`.
   - Extents alone. A loop pairs with a free loop of equal extent whatever the depth either stands at; the order of the
     stored index only breaks a tie between loops of one extent. Shared loops stand outermost.

   Which map is taken where several align is a heuristic, and a session may replace it. The user: "any heuristic is
   fine as long as it fulfills our design requirements." Those are: one final form however the body was written, every
   loop shared that may be, the smallest form, read from the body alone with no size, cost or count, and fusion not
   significantly heavier. The order above is main's today, not a decision.
   The join does not cut a loop to meet a sibling's loops by extent alone. The user, 2026-12-22, on the measurements:
   "Take it out." A loop is cut to meet a sibling's loops only where a buffer both nests touch is indexed by the one
   loop here and by a digit sum of several loops there. With the cut by extent, lowering took 1.34 times main's time
   for the one path alone (1.01 without), 11 of 251 changed forms were not final (3 of 207 without), 4 stored kernels
   did 2.4 to 10.6 times main's work (none without), and 10 shared fewer loops than main (none without). Given up: 409
   pairs of stores sharing a loop main never shared, and one form for nests related by extents only.
4. **Along a store and a load the value is inlined, whatever the index.** A reader may load the producer at a window or
   at several cells. The value is then computed at each read, and the loops do not map one to one. That stays as it is.
5. **Every pair of kernels with no data path between them is a candidate.** Measured in #1610: all 506 stored programs
   still give 596 kernels. Only pairs that share an input would split 11 programs.
6. **Maximal fusion, smallest form.** Nests share every loop they may share. Sharing that adds work is still taken; a
   later cut in Tile IR removes the work where evidence says so. No size, cost or count decides a form.
7. **The body is a set of definitions.** A kernel stores each cell once, and a load of a buffer the kernel stores reads
   what the kernel stores there. The order of the text says nothing.

## The forms, decided

Each has a case in the test set (see "The test set"). The numbers are the ones used in the discussion with the user.

| # | Case | The form |
| --- | --- | --- |
| 1 | One loop against several loops over the same cells (`T[h]` over 6, `T[3*a+b]` over 2 and 3) | A map between loop extents takes a group of loops for one loop. A coordinate is cut only where a read needs it; loops read only together are one loop |
| 2 | A recurrence's parameters, one per coordinate or one per part | The same rule: a parameter is a coordinate |
| 3 | A loop read by a quotient or a remainder | The loop is cut into the loops of its digits and every index is affine. Where the divisors do not nest it is still cut, by one stable rule: smaller divisors first. The read by the divisor not taken keeps a quotient |
| 4 | Two updates of one fold in one block, in either order | One order. Updates of one accumulator by one commutative and associative combine, each term of the accumulator's type, with no read of the running value between them, do not depend on each other. The inner loop stands before the plain update, by the normal form's own order of statements (a block without a side effect first). Built in #1620. Two updates at one depth that only their buffers tell apart take one order too: to the value numbering a run of such updates is a set, as a commutative operation's operands are, and the buffers' names break the tie (#1633) |
| 5 | A reader of a step of a state, written inside the loop of steps or after it | The reader shares the loop of steps |
| 6 | Sharing a loop makes a value be computed more often | The loop is shared. Not a problem of the form |
| 7 | A fold beside a store over the same loop | One loop. A fold's loop is a loop like any other |
| 8 | A reader of a state that needs its loop cut (`y[u / 4]`) and shares the loop of steps | Both are cut: the loop of steps is walked by the same digits in order, the reader shares them, and no quotient is kept. Indices are affine everywhere (`s[4*a + b]`, the step before `s[4*a + b - 1]`). The recurrence keeps its one step parameter; only the loops that walk it are cut |

Case 8 was decided on the principle behind case 3. The user: "We try to eliminate / and % and express them as affine
indexing expressions", and "we wanted to express statements as affine form ... It is easier to work with". It needs
three things: the join may cut a loop of steps to meet a reader's digits (rounds in row-major order over the digits are
the same rounds); the check that sharing is legal compares rounds across a digit boundary, on the flat coordinate; and
lowering reads steps walked by several loops. No stored kernel has this shape.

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

So today one piece inlines and the other pairs loops, each with its own reading of a body's nests, of the data between
them and of what is legal. The decision is one core that takes two nests and an optional buffer, finds the map, and
merges; the merge of sibling nests as it stands is not kept beside it.

## What the parked stack lost, and the rule that keeps it

An agent sorted the 134 stored kernels that share fewer loops on #1614 than on main. Two facts explain all of them, and
both follow from decisions above.

- **74 kernels: a loop of equal extent stands at another depth.** In one nest the loop is inside a loop the other nest
  has no partner for. Main moves the shared loop outward past it; #1614 kept the order of the nest's stored index, so it
  shared a loop only when every loop outside it was shared too. The rule, from maximal fusion (case 6 is the same
  move): the loops of a nest that carries nothing between its rounds are a set, not a sequence. Loops pair by extent
  whatever their depth, and the shared loops stand outermost. The order of the stored index only breaks a tie between
  loops of one extent.

  ```
  for i in 0..4:                 for a0 in 0..8:
    for j in 0..8:                 for a1 in 0..3:
      A[i, j] = X[i, j]              B[a0 + 8 * a1] = Y[a0 + 8 * a1]
  for k in 0..8:                   for a2 in 0..4:
    for l in 0..3:                   A[a2, a0] = X[a2, a0]
      B[k + 8 * l] = Y[k + 8 * l]
  ```

- **60 kernels: a loop must be cut into digits to meet the other nest's loop.** A loop of 2560 read as `a / 8` and
  `a % 8` beside a loop of 320. Main finds the cut only through an input both nests load. The coordinate rule cuts the
  loop from its own reads, with no other nest in view, and the digits then pair by extent. Checked by cutting the loops
  by hand, not with the split stack: 51 of 63 then equal main's form, 9 share as much or more, and 3 need the first
  rule as well.

No kernel of the 134 turned on a fold's loop, a reader of a step, a tie broken by content, or a buffer both nests read.

## Answered by the one-path prototype

#1625 is a draft and none of this is on main yet. What the plan had as open, and the prototype's answer:

- **A fold's own loop.** A fold at the end of a nest's loops pairs with the next loop of its extent in a nest that
  stands in those loops. A fold beside a store shares its loop, and the form case passes.
- **A load of an earlier round.** A body that loads what it stores goes through the same join. No second path is kept
  for the storing kernel of a recurrence.
- **The check that sharing is legal.** One check: along the loops two nests share, outermost first, a load reads a cell
  its store fills in the same round or an earlier one. Where a shared loop breaks that, those two loops are kept apart
  and the map is built again.

The check also reads the loads inside a call of a recurrence, and compares rounds across a digit boundary (case 8). Open
there: the map that cuts a loop to meet a sibling's loop from extents alone is built and breaks things (below).

Left in the lowering (#1630's session):

- **Two loops over one range that one thread walks in turn.** Since #1663 a scan beside a plain store is two loops, and
  with one thread a row it reads its input twice: 628.5 us on a card, 232.4 us as one loop. Where a schedule leaves two
  such loops one after the other, and the second reads nothing the first stores at another round, the optimizing steps
  of Kernel IR can walk them as one and load the input once. It removes work and adds none, so it needs no knob, and it
  serves main's two-loop form of case 7 as well. The mixed kernel is its test, and its card lines are the measure. A PR
  of its own, after the lift's reading of digits as one axis.
- **What the two spellings of one identity still do not share.** The lift reads a plain store of a fold's loop as a loop
  beside the fold (#1663), so where the store stands decides nothing. Three things the normal form settles still do.
  Which folds share a loop: a store that shares one with the second of two folds keeps the first in a loop apart, where
  main gives the two folds one loop (`scaled-row` of the lift's tests). The order of the loops around a store: the
  store of `gdn-recurrence-state-kv` reads the state transposed in the fold's loop, and main swaps its two loops. And
  the seams of the cut, which reads the kernel's loops and not the lifted term: a value the fold and the store both read
  is a seam in main's form, where two loops repeat it, and none in the one-loop form.
- **A running sum whose loop stores more than its state.** The lift could read it as a scan, and keeps it a recurrence,
  as main does. As a scan it is offered the serial reduce and the one-warp lanes alone, and loses the launch once a
  step, a block over the cells, and the reduce schedules of its step's products: 9 schedules for 124 where two FP8
  products stand beside the sum. The condition goes when a scan is offered those too.
- **A recurrence's steps walked by several loops (case 8).** Where the kernel runs its steps in one launch, the lift
  reads the hand-written shape today, in order. A running sum is no exception: a call at the digits of a step is not
  read as a scan, so it stays a recurrence too. Two things are left. The launch once a step needs the steps as one
  serial axis over the product, each digit read off it; asked for it today, the lift raises an error. The two slots of a
  state, and the one slot of #1642, need the step read as the store's expression, not as one loop's name; until then the
  state keeps every slot, which is right and larger.

Core fusion's inlining refuses three things today. None is decided:

- A store whose index is not plain loop names, such as `T[3*a + b]`. The coordinate rule covers digits only.
- A buffer stored in parts by two stores, such as a seed slot and the slots of the steps, or a concatenation.
- A reader of a store that holds a running fold.

Forms nobody decided, so no test holds them: loops of 8 and of 6 over one buffer (two nests today); a store and its
reader where the buffer is also an output (main keeps the load of the cell just stored); a reader at two cells of what a
sibling stores.

## The one path, as built (#1625)

A prototype on main's test set. Its numbers are in #1625; what follows is what the next session needs.

- **Where it lives.** `normalize::join` in the IR crate. `shared(body)` is the join with no buffer: the normal form
  calls it each round, where the merge of sibling nests was. `join(nests, along, kept)` is kernel fusion's call: it
  names the buffers between the kernels, reads each load of one as the value stored there, and calls `shared`. The merge
  of sibling nests is deleted; `nests.rs` keeps the nest record, its storage order, the digits the argument spelling
  reads, and the affine helpers.
- **The map, as built.** Per nest, in storage order, a loop pairs with a loop of a nest taken before it: first the loop
  that, at the same index position, walks a buffer one nest stores and the other loads; then one two loads (or two
  stores) of a buffer, or two calls of one subroutine, walk there; then the first free loop of equal extent, whatever
  its depth, but only where no buffer gives the loop's map: a loop whose buffer pairing was kept apart is a loop of its
  own. The loop more nests hold stands outside; on a tie, a loop along which a nest reads back its own store; then the
  loop made first. A loop a nest shares with no other stands in the order of its stored index. A joined loop keeps the
  window either nest gives it. A fold's loop pairs like any loop (below). Against main: no stored kernel shares more
  loops, 99 share fewer, and all 99 are the coordinate rule's (a loop read by a quotient and a remainder that main cuts
  through an input both nests load). None is the depth kind. 10 more share as many in another form: in 8 rotary kernels
  the token loop stands outside and the position is computed once, not as a subroutine; in 2 a scalar total read in two
  places becomes a subroutine. By the plan's rules the rotary form is smaller (4 loops either way, the position computed
  64 times, not 16,384, and no subroutine). The scalar total ties (5 loops either way, each value computed once); the
  branch spells it as the rule for a value that goes into two computations says.
- **A fold's own loop.** A fold at the end of a nest's loops pairs with the next loop of its extent in a nest that
  stands in those loops, where the fold reads every loop of its nest. Case 7 (`fold_beside_store`) holds as one loop,
  both orders; its form now writes its two inner statements in the compiler's order, and its marks are gone. It moves no
  stored kernel; #1626 moves 5 by the same count (its report says 6). In two of them (a100 385 `sub_3`, rtx5090 434
  `sub_1`) the total is read in two places, so the normal form makes it a subroutine and its loop is in no nest.
  Smallest kernel, where main and #1626 keep the fold a loop and the branch a call:

  ```
  for i in 0..8:
    m <- add(m, X[i]) over i
  for j in 0..8:
    Y[j] = Z[j] * m
  for k in 0..8:
    W[k] = X[k] * 2.0
  T[0] = m
  ```

- **A load of an earlier round.** The loop of steps is an ordinary shared loop; the writer of the storing kernels is
  unchanged. The 596 stored kernels never reach this path (no lowered body loads what it stores).
- **The check that sharing is legal**, once (`read_after_stored`): for each store and load of one buffer not provably of
  other cells, along the loops the two nests share, outermost first, no round of the store that fills the cell a load
  reads may be later than the load's (`Rounds`, the exact integer test over the loops of both rounds). Strictly earlier
  needs no order; equal puts the store first in the round. A shared loop that breaks it is kept apart and the map is
  built again. Where a nest's own load breaks at a loop, the first later loop, or the digits of one, along which it
  reads an earlier round is the loop of steps: the breaking loop stands inside it, and the rest of the nest is free
  (main's forms of the shared carry, the carried cut and the delta rule's split need this). Only where that fails does
  the nest keep its given order; so do nests that wait on each other. Taken from #1626: its five crate tests (a fold
  beside a store, a store reading a fold's total, a reader of a step inside or behind the steps, two states that read
  each other in one loop or two). Its third-nest rule and its up-front join of the nests of a loop of steps were not
  needed: the hand-written chunked gated delta rule settles.
- **No cut by extent** (the user's decision, 2026-12-22). The cut of a loop to meet a sibling's free loops from extents
  alone (`digits_meeting`) is deleted with what only it used. A loop is cut into digits only where a buffer both nests
  touch spells them (`cut_into_digits`), and that now reads the digits a fold's own loop spells too
  (`maximum_over_a_block_of_stored_cells`). Two forms by decision where only extents relate the nests:
  `block_maximum_beside_a_copy` and `fold_of_a_value_that_reads_no_loop` mark the spellings written apart, and
  `fold_beside_loops_of_its_digits` gives the two sums apart from every spelling, so that is its one form. Main's
  `loops_pair_whatever_their_depth/kernels-1` passes here; the join half marks it when its one loop of 24 lands.
- **Count operations, not shared loops only.** A value computed again per trip does not show in the loops two stores
  share; the operations a kernel runs written out do show it. They led to three faults, fixed: a cut in one of two nests
  that share a loop, a buffer pairing loops of different multiples, and a pair by extent made before the buffers had
  paired theirs (`block_maximum_beside_a_copy`). The count reads each kernel written out by its own tree's compiler,
  which is what the Tile lift reads: the stored kernels of the `pad` below cost the same on main and the landing tree,
  and the landing tree writes main's stored kernel out at 2.56 times too.
- **The cut half lands first.** The join has no cut of a loop read by a quotient (`c / 8`); the cut half gives it. On
  this branch alone 61 kernels run over twice main's operations and 71 share fewer loops than main, most for want of it;
  on the landing tree none shares fewer and 2 run over 1.01 times (the `pad` below). The merge that needs care: the cut
  half's check of a store's index belongs in `_checked_store`, or 173 programs do not lower.
- **The folds of one scope** (`siblings.rs`) get their loops from the same map, and are final by construction: each
  total is read in a nest of its own, over loops no two of which are read only together, and the loops are cut and
  joined again from there in one fixed order (smallest extent first, then the place in the chain of dependences), never
  patched from what was given. The inner loops are named by place, since the fixed point compares names. The order of a
  fold's own loops (4 x 8 against 8 x 4 for `Q[b, a]`) is kept as written, on main too: still two forms.
- **A sum folds at any depth.** `Loop::is_reduce` sees an update in the loop alone; the join and the folds ask
  `folds`, which sees one in an inner loop too, and a loop that folds and stores is read in its parts. Without it a
  sum over two loops beside a store's loop was joined one round and taken apart the next
  (`fold_over_two_loops_beside_a_store_loop`).
- **Every fold of a nest shares the loop of a store beside it**, unless one fold waits on the other. Given to one fold
  only, the loop went to whichever total the last round put first, and the join never settled
  (`folds_beside_a_store_loop`).
- **A fold stays inside every loop it folds over**, read there or not: main's since #1652. The case stays
  (`fold_of_a_value_that_reads_no_loop`).
- **The group map and the join half of the coordinate rule need each other.** On this branch alone about 0.5% of
  random kernels of two sums are not final: two equal totals over several loops merge only with the split stack's change
  in `congruent.rs`. With its join half on top all are one form.
- **Known two-form gaps of the map.** A sum beside a sum whose loop also stores its running value shares its loop or not
  by the spelling: one form on main, two here, two crate tests red (`a_store_shares_its_loop_with_what_it_reads_alone`,
  the third pair of `a_reduction_stands_outside_the_loops_it_does_not_read_and_in_the_first_it_could`). A sum over 32
  (or 4 x 8) beside a STORE over 4 x 8 shares nothing. A loop over a range of another loop (`for k in 0..i + 1 of 2`) is
  no loop of a nest, so it joins no other nest's loop: written apart, a fold and a store over one window stay apart
  (`window_minimum_beside_the_store_of_its_terms`, marked).
- **What it costs in time.** Processor seconds against main in the same run, all 506 programs: this branch alone 0.98,
  the landing tree 1.42 (2,894 s against 2,042 s). The slowest are A100 434 and 435 (1.7 times) and the Qwen3.6 FP8
  programs 78 and 79 (1.8 and 1.5 times), not traced. Program 78 did not lower at all until the cut from a buffer read
  each nest's own loops once a round, not once a pair of indices.
- **A loop of steps cut with its reader** (case 8). The digits map applies where the buffer is the state, at an index a
  constant past its loop too (`s[t + 1]`), and needs no cut by extent. A recurrence keeps its one step parameter and is
  called at `4*a + b`. The check first compared two indices in one round, which is wrong for a cut loop of steps: 221
  of 600 random kernels computed other values; none with the exact test. The join does it, and the CPU runner gives
  the values the nests give apart (`test_carried_state.py`). Refused in lowering: `State.step` in the Tile
  lift reads the step off the state's store as one name, and `carries` looks for the one loop of that name.
- **What the check reads.** Every load and store of a nest, those under a guard as if the guard always held, and
  the loads a call makes: its subroutine's, its nested calls' and the recurrence a value of a step reads, at the call's
  arguments (`a_call_of_a_recurrence_loads_no_step_past_the_one_it_names` errors again). A load and a store of one
  nest that stand in different loops of it (a load written outside the inner loop its store stands in) must meet only
  across an earlier round of the loops both stand in; else the join raises. Where two buffers give a loop different
  pairings, the pairing more buffers give wins, then the loop made first.
- **Tried to break it.** Three agents wrote 218 kernels from the rules' statements, run against a plain line-by-line
  reading. At #1625's head none gives a wrong answer that main does not. Four kinds were wrong and are fixed: a guarded
  load or store unseen by the check, a tie of buffer pairings that never settled, a load outside its store's inner loop.
  Main refuses 16 of the kernels the branch takes, each right. Wrong on main and the branch alike: a load of a cell a
  later nest or round overwrites reads the new value (`for i: P[i] = q[i]` then `for j: q[j] = X[j]`, the join stores
  first), a max fold of all `-inf` gives `-1e30`, and `4 * (x * 1e38 - y * 1e38)` folds to `4e38 * x - ...`, which
  overflows f32. Two forms on the branch, no general fix in sight: a reversed loop (`U[7 - j] = T[7 - j]` beside `U[j] =
  T[j]`, main too), a fold that stores its running value beside a reader of it (the fold pairing skips a fold that
  stores, and any body that loads what it stores), and a state that reads its own later round, which keeps its given
  loop order (main refuses it).
- **Tried again on the base with #1652**, two agents. Two wrong answers, both this branch's, fixed: a load and a store
  in one loop of a sum were read as one round of it (`state_that_stores_inside_its_own_sum`), and an order a store and a
  load of one round need was dropped where the nests had none (`store_before_the_load_of_its_round`). Also fixed: a
  sum's own loop had no bounds in the check, so sums over blocks of stored cells were refused
  (`maximum_over_a_block_of_stored_cells`); two sums that wait on each other's loops
  (`totals_that_wait_across_two_loops`); a load of a cell no store fills (`load_of_a_cell_no_store_fills`,
  `sum_over_a_row_no_store_fills`). 9,400 random states since: none wrong, none unsettled, 4 refused.
- **Tried a third time, at 27019ce4b**, three agents, one per rule, from the rules' statements alone: the pairing
  by a buffer, the cut from a buffer, and the map and order. 252 kernels, each in two or more spellings, on the CPU
  runner against the raw body, infinities compared exactly. None wrong, no error the rules do not ask for, none not
  final. One loss against main, fixed: two copies with nothing in common and a reader of one transposed gave four
  loops where main gives one nest of two. By extent alone the second copy paired as it is stored, and the reader could
  follow one copy only. The map now takes the next nest from those a buffer ties to a nest it has taken, and the given
  order only where none is (`two_copies_a_reader_ties_transposed`). Every other two-form or unshared case they found
  gives main's form too; they are under the known faults below. Two more are this branch's alone and gone on the
  landing tree: a loop cut into the digits of a reader that then shares nothing stays cut, one loop more than main.
  The kernels: `join-attack-3` in the plan's notes.
- **The order of loops reads no loop's direction.** A buffer pairs two loops where both walk one position of it alike:
  the first and the last cell the index covers over the loops inside move by the same multiples with the two loops
  (`walked_by`). A window turned around inside a loop covers the same cells; with no loop inside, both multiples are
  the old one. Before, the pairing read the multiple in the index as written, which the direction step changes by the
  names of the loops around a window, and on 46488261 the join and the normal form undid each other each round.
- **A round that loads a cell another round stores runs in order, a fixed cell too.** The join may put the loop over
  a state's columns outermost, beside the store of the first slot (`_reads_column_0` of `test_roll_recurrence.py`).
  `Loop.reads_back` read a round's load as another round's only where its index reads the loop, so the Tile lift ran
  each column in a block of its own while each step loads column 0: a wrong kernel. It now also holds for a load at
  a cell the loop does not walk where the rest of its index can meet the store's (equal, or reading a loop inside).
  Main never puts that loop outermost, so it never met it.
- **The Tile cases of a store beside a fold** (`test_fold_loop_stores.py`, #1663) took main's form as given: the
  written-out form puts a plain store in a loop apart from its fold. Here it stays in the fold's loop, so the premise
  is gone; the lift reads both spellings alike all the same, and `scaled-row`'s two spellings now nest alike.
- **A tie of loops takes the one buffers pair outside**, as main does (`two_taps_of_two_outputs`,
  `two_taps_with_one_test`).
- **Open: which of two tied buffers gives the map.** Two nests that read `X` one transposed and `Y` both plain take
  `Y`'s pairing by the loop made first; four spellings give the one form, but nothing decided it.
- **Open with the halves on top:** a state beside neighbours cut by 2 and by 4 never settles; `U[h]` read at `h / 2`
  beside `V[h]` read at `h / 4` has two forms, on the halves alone too; a total may become a subroutine by how the
  store beside it is spelled.
- **The layers, one run on 25c01c2f0** (2026-12-22): main 1.00, + the cut half (23afc7849) 1.10, + the join half on it
  (62ab85a5e) 1.28, + this branch on the cut half 1.20, all four 1.37. On top of this branch the join half changes no
  stored kernel. The join half's four forms not final (`view_6`, A100 426 to 429) are final with this branch. The
  landing tree's 3 not final are the `add_89`, final on the cut half alone by its fix for a fold over several loops
  (6d6136627), which is in the merge of sibling nests this branch replaces: this branch needs its own.
- **The `pad` kernel is case 6, and its seam is missing.** The per-row value is a subroutine (one head's RMS-norm
  factor, called per group of 16, 8 times per head), but no seam: it reads values a recurrence computes, and a
  subroutine that calls a recurrence runs inside the step. No cut computes it once yet.
- **On today's main** (a3a484419, 2026-12-22): the landing tree with the cut half at e727b3277 and the join half at
  ebc57bdab gives final forms for the four `view_6` and the three `add_89`. Main's #1674 moves a state's steps outside
  a column loop in the lift; here the join shares that loop with the seed's store, and the lift's check refuses it (two
  tests of `test_roll_recurrence.py`). The form stays (it is the maximal one); the check is the lift's, on the main
  plan's side, handed over with its smallest kernel in the shared notes (`lift-and-seam-gaps`).
- **The `pad` kernels' repeated work has no seam.** Programs 7 and 8 do 1.67 and 2.56 times main's work written out
  (case 6). The repeated value is a subroutine, one head's RMS-norm factor called once per group of 16, but it calls
  a recurrence, and the seam rule leaves such a value out: no cut or keep takes the work back today. A gap in the cut,
  on the main plan's side, handed over in the same note.
- **Before finalization**, by owner: the cut half lands under this branch (the split session); the lift's check and
  the seam for a value that calls a recurrence (the main plan); the heads test (this branch); the full recount of the
  landing tree on today's main, about 45 minutes of a box (waits for compute); then finalization itself.
- **Window loops in the stored kernels** (`for k in 0..i + 1 of 4`): 3 kernel bodies on main (the causal attention of
  A100 155 to 157), 5 on this branch (and the two `pad`), and 17 to 19 kernels with one inside a subroutine only. No
  kernel body holds two of one size side by side. Convolution and pooling write a window as a full loop at `i + k`.
- **What is not final, by cause.** None of the 95 changed forms of this branch alone. On the landing tree 3 of 214,
  `add_89` of A100 434, 435 and the GPTQ program, the halves' own: the second pass adds a copy of a product with its two
  sides swapped where the first calls it.
- **A loop beside the digits of its extent** (case 1's group map). Where a nest walks a buffer at one position by a loop
  alone and another nest walks it there by a sum of its loops that spells the digits of that loop's extent, the join
  cuts the loop into those digits in every nest standing in it, in the split stack's spelling, before the map; the map
  then pairs digit with loop (`cut_into_digits`). `loop_beside_digits_a_store_reads` passes. Open, the cost of it: in
  the `pad` kernel of the Qwen3.8 27B NVFP4 programs 7 and 8, the quantize nest reads the state's last coordinate as `16
  * g + j` beside the update's loop of 128. The update's loop is cut into 8 x 16 and the loop of 8 joins the quantize
  nest's group loop; a shared loop stands outside the loops one nest has alone, so the quantize nest's per-row work,
  which reads no group, runs once per group: 2.56 and 1.67 times main's operations on the landing tree, 18.6 on this
  branch alone. Within one path it is a bound on the cut, which the fusion invariant forbids, or the cut pass's to take
  apart by evidence.
- **What broke past Loop IR.** On `tests/compiler/passes/` and `test_carried_state.py` (main 1,641 pass) the prototype
  failed 17 at 526cea119 and fails 8 now, none from its form: the heads and four `test_cut_pieces` nodes (the
  coordinate rule's), the shared-memory `[every value kept]` (a test pin, #1634), and two stopped at the Tile lift's
  "a per-step store may only observe the carried state" (PR 1630).
- **The full CPU suite** at e03e46501, this branch alone (the rented box, `-n 24`): 19 fail. Stale stored corpus files
  10 (the restamp); the halves 2 (the digit-loop step passes on the landing tree; a coordinate walked by its digits
  fails on the halves alone); the heads test 1, which passes on main and fails here and on the landing tree, not traced;
  this branch 2 (the ring over the sweep, a stage offer that does not cover the scores kernel's shared row loop; a piece
  a new program lowers to whole runs past 25 minutes and passes on main); the box 4 (the RTX 5090 golden deploy test
  passes alone: 28 minutes on main, 30 here).
- **The coordinate rule's branch** (`claude/comparison-of-digits`) splits a loop read by a quotient or a remainder in
  the first layer, before the join, so the two compose. Text conflicts: `nests.rs` (it edits the old merge, which #1625
  deletes: take #1625's), `assembly.py`'s check of a stored cell (both edit it) and the tune DB version. One conflict
  is not in the text: #1625 calls that check from `joined` too, and both callers must take the branch's looser check,
  or 173 programs fail in fusion. Put together that way on kenshin: 596 kernels, no error; against the branch alone,
  12 kernels change form and none shares fewer loops (the rotary and scalar-total kinds above); against main, 31 share
  more and none fewer. The heads test passes, and `quotient_and_remainder`'s marked node turns green (that trial
  predates the group map above). The cut half lands first; #1625 rebases onto it.

## The work

| Work | Where | State |
| --- | --- | --- |
| Kernels with no data path between them are one region | #1610 | on main |
| The test set of the forms above | session `fusion-form-cases` | being written; goes to main first |
| The one path: core fusion merges by extent with no inlining | #1625, session `one-fusion-path` | prototype; the old merge is deleted |
| The coordinate rule (cases 1, 2, 3) | #1600 to #1613, session `split-coordinates` | prototype stack |
| The order of a fold's updates (case 4) | #1620, #1633, session `fold-updates-one-order` | #1620 on main: the case's pair has one form. #1633 a PR for main: two updates at one depth have one form too (the forms case `two_updates_at_one_depth`) |
| The tile's reading of a split coordinate | #1618 | in the main plan |
| The Tile lift reads a store in a fold's loop that does not read the fold's value (case 7 needs it) | #1630, branch `feature/fold-loop-holds-stores` | a PR for main, ahead of the form change: the fold's observer is the stores of its loop, binding what the lift binds and the state; a scan is the observer that reads the state. No stored kernel and no corpus case moves |
| The Tile lift reads a fold over several loops as one reduction over the product of their ranges (the coordinate rule needs it) | #1647, branch `feature/fold-over-several-loops` | a PR for main. The lift reads the digit loops back as their one flat coordinate, so the Tile IR and the schedules stay as they are. Tried on #1613's stack: all 181 kernels lift |
| A fold beside a store is offered the same schedules in one loop as in two | #1663, branch `feature/fold-loop-reduce-catalog` | a PR for main, after the two above. The lift reads a store that reads no running state as a loop beside the fold, so a fold's observer is a scan's stores alone again, as before #1630. Case 7's one-loop form is offered main's 95 schedules, 9 before, and each builds main's kernel |
| A lifted kernel written back as loops stores each cell once | branch `feature/lifted-stores-once` | a PR for main, after #1663. A term's stores stand at its own scope alone; a reader deeper in gets a definition and no store. 70 stored kernels and 143 kernels of programs, all NVFP4 block scales, take the identity of their own loops; each stored one builds the same Kernel IR and PTX |
| A running sum that stores more than its state is a scan | the same session, a fourth PR | after #1663. A scan is offered the launch once a step, and with it the reduce schedules of its step's products; then the condition that keeps such a sum a recurrence goes |
| A smaller merge of sibling nests | #1614, #1616 | parked: the merge is to go, not to shrink |

What the parked stack found stays useful: only the storing kernels of recurrences hold a store and a load of one buffer
in one body; and the merge's reading of states can be one fact, whether a loop runs its rounds in order.

Order of landing, set after the coordinate rule was first built as one step (#1636):

1. The cut half of the coordinate rule: a loop or a cell read by a quotient or a remainder is cut into digits. It must
   be final on every stored form, lower all 506 programs and turn no unmarked form case red.
2. The one path (#1625), with its map from a buffer and from equal extents.
3. The join half of the coordinate rule: loops and cells read only together are one. Measured on top of the one path
   with no cut by extent: no stored kernel shares fewer loops than main, since a buffer both nests touch still gives the
   map. Two forms by decision remain where only extents relate the nests: a loop of 24 beside a loop of 8, and a sum
   over 32 beside a sum over 4 x 8. They are marked cases.
4. The Tile lift reads the forms these write (the main plan's sessions). Until lowering reads them, nothing above goes
   to main.

Heuristics chosen so far, any of which a session may replace under the requirements of point 3 of the design:

- The order a coordinate's divisors are taken in: a store's first, then ascending. With ascending alone a reshape's
  store kept a quotient and 4 stored programs stopped lowering, since a store's index must be plain loops.

State of the coordinate rule, after it was cut in two:

- The cut half is final on all 194 forms it changes, lowers all 506 programs, and leaves no store with a quotient (35
  kernels keep one in a read, main 233). It does not land yet for its weight: lowering the stored programs took 516 s
  against 358 s on main in one run. Where the weight was looked for, in order: two faults of the stack's own in the
  value numbering (a fold's loops, and an argument's terms, were read by loop name, so two copies of one value got two
  numbers), fixed on the stack; repeated work in the subroutine rule on main's form, fixed on main in #1645 with no
  form changed; and what is left, writing a kernel out for fusion's join on the cut form (`written_out`, 84% of the
  slowest program after both fixes). A session of the main plan diagnoses that next and sorts it by owner.
- The join half is not final on 16 stored forms, and the cause is not the subroutine rule: one computation has two
  final forms. A sum over a loop of 32 stands beside a sibling's loops of 4 x 8, or shares them as `X[8*a + b]`. As a
  subroutine the sum stands alone and its loops join into 32; written out again nothing cuts them to meet the sibling.
  The shared form is the decided one, so the join must cut a loop into several digits to meet the free loops of
  another nest whose extents multiply to a divisor of its own, with no buffer in common. The one path has that map now
  (#1625): with the join half on top all 16 are final, and all 506 programs lower. (A change to how the subroutine
  rule compares values was tried and dropped: it left the same 16 not final.)

## The one path's weight and what its forms cost on a card

Measured on #1625 by its session, 2026-12-21, on main with #1654.

- The 16 forms the join half left not final are final with the one path, with or without its cut by extent.
- The weight is no longer in the subroutine rule since #1654. The numbers are under "The one path, as built".
- Three stored kernels take the one-loop form of a fold beside a store. On a card that kernel, tuned, takes 5.34 us
  against 1.39 us on main, and its untuned pick is a serial reduce at 316 us against 2.2 us. With #1663 the one-loop
  form is offered main's schedules, and each builds main's kernel. Measured again on the RTX 5090 on main aa5a3bb6a,
  the sum beside a store over 64 x 4096 (`(x.sum(-1), x * 2)`): the branch picks one kernel, `t256 coop`, at 1.39 us
  untuned and tuned; main picks two kernels at 1.81 us, and tuning does not move it.
- In none of those kernels do the sum and the store read one value (the sum's loop is a digit of 160 channels, the
  store's a digit of the hidden index), so no stored cut decision names a seam the one-loop form hides. Where one
  does, the cut could take the seam from the value two statements read, not from the loops; that is not built.
- A scan beside a plain store, when its schedule is one thread a row, walks the row twice since #1663: the store has a
  loop of its own and reads the input again. On a card that untuned pick takes 628.5 us, 232.4 us before, and the
  cooperative one 5.8 us against 5.9 us. No stored program has the shape. Where one takes it, the record run has to
  measure the cooperative and the wide arms, so that evidence and not the prior decides.
- The five kernels main's merge never settles (cause F of the scan) settle on the join in one final form, with the
  kernel's values, and are form cases. The fifth (seed 46488261) settled only once the order of loops read no loop's
  direction (under "The one path, as built").
- A kernel whose form changes can keep its exact identity while its schedule space changes. A golden's row would then
  join the new kernel with a schedule the new form may not offer, so the restamp has to realize every such row.

## Where it stands, 2026-12-21, on main with the new subroutine rule (#1654)

The sessions' own numbers. This section replaces the weight figures above it where they differ.

- **Weight is no longer what holds either stack.** The new subroutine rule forms no kernel per candidate site. The cut
  half of the coordinate rule (#1640) lowers the stored programs in 2,553 s against 2,387 s on main, 7% more. The one
  path (#1625) on top of the cut half takes 1.18 times main's processor time without its cut of a loop to meet a
  sibling's loops by extent, and 1.44 times with it (an earlier figure of 9% here was wall time read as processor
  time, and is withdrawn).
- **What holds both is finality on top of the new subroutine rule.** The cut half leaves 5 stored forms not final
  (`slice_1` in two programs: one sum stands twice with two parameters swapped, a row `subroutines-by-comparison.md`
  lists as open; `add_89` in three: a row's norm inside a subroutine in one pass, one of its own in the next). The one
  path leaves 22 of 156 changed forms not final there, and its join is final by itself: both passes written out are
  one body. The fix is in the subroutine rule, which is that plan's.
- **Decided: the join does not cut a loop by extent alone** (see point 3 of the design). With the coordinate rule's
  join half on top and the cut off: 0 of 596 stored kernels share fewer loops than main, 23 share more.
- **Past Loop IR the cut half is not refused.** 584 of the 596 kernels reached Kernel IR, none refused, the rest
  running. Nothing ran on a card. Picks change where the placement prior, fitted on main's pieces, prices the cut
  kernels' arms, so the priors are refitted with the stored files.
- **The cut half changes the form of 232 stored kernels.** Their measured rows stop counting until the restamp, which
  the user holds.

## Where it stands, 2026-12-22

The sessions' own numbers, on main with the subroutine rule's rewrite and the Tile lift's fixes. This section is the
current one; the dated section above it is kept for the record.

- **The cut half of the coordinate rule (#1640, the whole split stack as one landing).** All 197 forms it changes are
  final. The 13 that were not were its own: it counts the outer loop of a sum over two loops as a reduce loop, and a
  fold over several loops was not taken apart where a fold over one loop is, so a merge acted on the second pass only.
  Lowering the stored programs takes 5% more than main (median of three runs side by side, 1.3% to 5.9%). Left: the
  Tile lift reading the free axes of a product walked by digit loops (the main plan's Tile session; its fix for a
  store written twice is on main, #1670), then finalization, then the user's go, since it changes the form of 232
  stored kernels.
- **The one path (#1625).** The cut by extent is deleted. Without it the branch alone costs 1.01 times main's time and
  no stored kernel on the landing tree does more work than on main. The join settles the five generator kernels main's
  merge never settles; the one that cycled was fixed by pairing loops on the multiples of the first and last cell an
  index covers, which no later step moves. On a card the one-loop form of a sum beside a store runs at 1.39 us as one
  kernel against main's 1.81 us as two (#1663). Left: the recount on the landing tree, the tie-break matching main's
  order of free loops, a recurrence's call in the cell check, an attempt to break the join, finalization.
- **The join half of the coordinate rule (#1636).** 193 of 197 forms final; it waits on the one path.

## Other work in the same code

`plans/subroutines-by-comparison.md` (the user's, first PR #1654) replaces the subroutine rule's own matcher: the rule
finds its values with the value numbering, with constants as arguments. It touches this work in three places. The value
numbering is where the split stack's two numbering fixes are. The subroutine rule's code is where the weight of the cut
half was first looked for, and where the fault "a value the subroutine rule decides on too early" (below) waits. And it
keeps marked cases of its own in the forms set, which the cut and the one path may turn. Whoever lands second merges
main and follows the set's rule for marks.

## Known faults of the form that nobody owns yet

Kept here so they are not lost. None touches a stored kernel. Each has a smallest kernel in the notes named.

- **Found by the third attack on the join, main's forms too.** A fold over two loops pairs its outer loop only, so a
  store beside it over the same cells keeps its inner loop apart, and written fused the two stay fused (two forms). A
  store written over the digits of a flat index (`T[4 * a + b]`) is not merged back into one loop, where a sum over
  them is; on the landing tree the halves merge it. Two calls of one subroutine at two loops do not pair those loops.
  A prefix sum's call never shares the loop that stores what it reads, though each round reads only cells stored
  before it. Which of two tied loops stands outside can follow the arithmetic (`* 3` against `* 2`), not a buffer. A
  value stored and loaded back gives another form than the value used directly. The kernels: `join-attack-3` in the
  plan's notes (`g19`, `k47`, `m03`, `r110`, `r15`, `d05`).
- **A loop walked backwards.** `T[1 - h] = X[h]` and `T[h] = X[1 - h]` are two final forms of one computation, on main
  too. No stored kernel indexes a loop backwards. Note: the split stack's `split-form-stack.md`.
- **A value the subroutine rule decides on too early.** A fold whose select never holds in the loop's range is a
  total of 0. On main the first pass still makes it a subroutine, whose body then folds to 0; the second pass writes
  the call out and stores 0, and only that form is final. The rule decides before the value has taken what its range
  says of it. From a generator seed; note: the end of `rules-design.md` in the main plan's notes. The session that
  changes the subroutine rule's cost (#1645) is in that code, so a fix waits for it.
- **A quotient and a remainder of a shifted loop variable in one sum.** A body that holds `a0`, `(a0 + 1) / 2` and
  `(a0 + 1) % 2` together does not settle, on main and on the coordinate rule alike: each is the others' sum, and
  turning a loop moves the simplifier between those bases every round. The cut does not reach it, since the digits of
  `a0 + 1` are not the digits of `a0`. No stored kernel has the shape: of 596, none holds a quotient or a remainder of
  a loop variable plus a constant. Two rules would settle it and neither is built: digit loops with a start, so the
  shifted coordinate is cut (inside the coordinate rule, new machinery), or a sum that never holds both `x / m` and
  `x % m` (exact, but it puts quotients back and moves every form with a remainder). Which, if any, is the user's.
  Kernel: `unsettled-25/forms-case-quotient-and-remainder-in-one-sum.loop` in the main plan's notes. It is no form
  case, since no form is decided.
- **A window loop is no loop of a nest.** A loop whose range reads another loop joins no other nest's loop, so a
  minimum and a store written in one window loop stay together and written in two stay apart: two forms. Not built:
  three stored kernels hold a window loop on main (the causal attention of A100 programs 155 to 157), none holds two
  of one size side by side, and convolution and pooling write a window as a full loop. It stays a marked case.
- **A repeated value with no seam.** In the `pad` kernel of two stored programs the one path shares a loop of 8
  groups, so one head's norm factor is computed 8 times a head (1.67 and 2.56 times main's work, written out). The form
  is decided case 6, but the cut's seam rule leaves out a subroutine that calls a recurrence, so no cut takes the work
  back today. Handed to the main plan's side.
- **The lift's move of a state's steps out of a column loop refuses the one path's form.** The join puts the seed's
  store inside the column loop with the steps, since a buffer pairs them, and the move (#1674) refuses a loop that
  also stores the state's first step. Handed to the main plan's side; the form stays.

## The test set

`tests/compiler/forms/`: one file per case under `cases/`, one runner, and its `ARCHITECTURE.md`. A case holds the
spellings of one computation in Loop IR, each read as one body (the normal form) or as kernels (kernel fusion), and the
one form they must all give: compared by the text of the normal form with names by place, and final. A spelling's
header that ends in `xfail: <reason>` is a strict expected failure of that spelling alone; a marked spelling that starts
to pass fails the run until the PR that made it pass removes its mark. A mark is never added to make a red case green.

## Checks every PR reports

- Which spellings of the test set it turns green, their marks removed in the PR, and that no unmarked one turns red.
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
- After the coordinate rule, 181 stored kernels fold over more than one loop: 152 plain kernels whose reduction loop is
  cut into digits, 29 storing kernels. With #1647 the Tile lift reads all of them, as the fold over the flat
  coordinate. For 114 that is the term it forms from main's form; the others keep free loops or shared reductions of
  the split form. On that stack 16 programs do
  more arithmetic after the cut, the worst about 10 times; a later cut removes it.
- The lowering breaks of the one-path prototype (#1625) are sorted; the user gave them to the main plan's sessions.
  Three are symptoms of the prototype's form and go back to its session: its tie rule puts the loop of steps outside the
  batch, so a state's seed and steps share no loop and the lift has no grid (this also explains "a cut finds no
  subroutine ahead of the loop"); the join drops a loop's window, so the delta rule splits into 5 kernels where main has
  3; and a call of a recurrence is read as no read of the state's cells, so a kept value pairs the wrong loop. One is a
  fault on main: a tile over a sweep that holds a loop on neither side of the tile binds no loop for it, fixed in #1618.
  Two failures wait on the Tile lift reading a store in a fold's loop (#1630).
- On the parked stack, 134 of 596 stored kernels shared fewer loops than on main. The one path must not lose them;
  "What the parked stack lost" below says what each needs.
