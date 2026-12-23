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

8. **The measured slowdown is accepted.** The user, 2026-12-22, on the status that gave lowering time against main as
   1.05 for the cut half of the coordinate rule, 0.98 for the one path alone, and about 1.15 more for the join half on
   top of the one path: "I approve the slowdonw". So weight no longer holds any of the three pieces at those numbers,
   and no session spends more time making them faster before they land. A piece that gets heavier than its number
   above is not covered: it reports the new number first.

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
or `h % d`, `d` dividing `n`, is loops `q in 0..n/d` outside and `r in 0..d` inside, and `h` is `d*q + r`. Several
divisors are taken in one order: those of a store's index first, then those of the reads, each smaller first. One that
does not nest with those taken cuts nothing, and a read by it keeps its quotient. A store never keeps one.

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

Still open there: the check does not read the loads inside a call of a recurrence, so a call that reads a step past the
one it names is not refused; and the map that cuts a loop to meet a sibling's loop from extents alone is being built.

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
- **A running sum whose loop stores more than its state stays a recurrence.** Kept by the plan's orchestrator on
  2026-12-23, on the measurements below; the user has not ruled on it. A store that reads more than the carried state
  is no scan's observer, so its sum is a recurrence (`_unobserved`). Since #1663 a scan's
  observer reads the state alone, so the lift could not read such a sum as a scan anyway. The sums it holds are
  refused nothing: as recurrences they are offered the kernel that runs its steps and the one launched once a step.
  They lack only the scan's prefix rows. On the stored kernels it holds back none of 237. On the traced programs lowered
  fresh it holds back 1 of 185 kernels that call a recurrence, RTX 5090 hardware golden program 434 (a `cumsum - 1`).
  #1630's general observer would make that one a scan with warp-prefix rows. It costs what #1663 removed, about 55
  lines in the crates and 16 under `emmy/`, and is not built; the user can ask for it.
- **A scan is not offered the kernel launched once a step (built and measured, #1708, closed).** #1708 offered it the
  way a recurrence is offered it, through the same code path, with the state's port added at the lift: 9 rows became
  116 on `cumsum(x @ w)` at 128 × 512 × 256, 107 of them launched, most with cooperative reduces of the product. No
  stored kernel re-keyed, and the corpus's scan rows built main's code. On an RTX 5090 the launched rows lose to the
  cooperative scan main already offers, by ten times:

  | row | µs |
  | --- | --- |
  | Eager PyTorch | 24 |
  | scan in one launch, `WORK=` (main's default pick, no evidence) | 877 |
  | scan, `WORK=t32` coop | 24.8 |
  | scan, `WORK=t8` coop | 33.8 |
  | scan, `WORK=t16` coop | 34.1 |
  | launched, `WORK=t32x4`, `REDUCE=coop/v4` (best launched) | 240 |
  | launched, `WORK=t128`, `REDUCE=coop/v4` | 337 |

  A cooperative scan splits the steps over a warp's lanes, so it holds at least the parallelism of the launched form
  without a launch a step, and where the products are too long for that, the cut between the product and the scan is
  offered. No repository golden has a measured row on a scan kernel. So the launched form is not built until a program
  is found where it wins. The mispricing the bench found is PR 14's in `plans/subroutine-form.md`.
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

## The work

| Work | Where | State |
| --- | --- | --- |
| Kernels with no data path between them are one region | #1610 | on main |
| The test set of the forms above | session `fusion-form-cases` | being written; goes to main first |
| The one path: core fusion merges by extent with no inlining | session `one-fusion-path` | prototype |
| The coordinate rule, the cut half | #1640, which closes #1600, #1604, #1611, #1612 and #1613; session `split-coordinates` | finalized as one landing; all 197 forms it changes are final; lands on the user's go, after their word on the card check |
| The coordinate rule, the join half | #1636, on top of #1640 | prototype; 4 forms of its own not final and 2 roll tests that do not settle; waits for the one path |
| The order of a fold's updates (case 4) | #1620, #1633, session `fold-updates-one-order` | #1620 on main: the case's pair has one form. #1633 a PR for main: two updates at one depth have one form too (the forms case `two_updates_at_one_depth`) |
| The tile's reading of a split coordinate | #1618 | in the main plan |
| The Tile lift reads a store in a fold's loop that does not read the fold's value (case 7 needs it) | #1630, branch `feature/fold-loop-holds-stores` | a PR for main, ahead of the form change: the fold's observer is the stores of its loop, binding what the lift binds and the state; a scan is the observer that reads the state. No stored kernel and no corpus case moves |
| The Tile lift reads a fold over several loops as one reduction over the product of their ranges (the coordinate rule needs it) | #1647, branch `feature/fold-over-several-loops` | a PR for main. The lift reads the digit loops back as their one flat coordinate, so the Tile IR and the schedules stay as they are. Tried on #1613's stack: all 181 kernels lift |
| A fold beside a store is offered the same schedules in one loop as in two | #1663, branch `feature/fold-loop-reduce-catalog` | a PR for main, after the two above. The lift reads a store that reads no running state as a loop beside the fold, so a fold's observer is a scan's stores alone again, as before #1630. Case 7's one-loop form is offered main's 95 schedules, 9 before, and each builds main's kernel |
| A lifted kernel written back as loops stores each cell once | branch `feature/lifted-stores-once` | a PR for main, after #1663. A term's stores stand at its own scope alone; a reader deeper in gets a definition and no store. 70 stored kernels and 143 kernels of programs, all NVFP4 block scales, take the identity of their own loops; each stored one builds the same Kernel IR and PTX |
| A running sum that stores more than its state is a scan | #1708, closed | not built: a scan offered the launch once a step lost ten times to the cooperative scan main offers. The plan's orchestrator kept the condition, with its structural reason (above); the user has not ruled on it |
| A smaller merge of sibling nests | #1614, #1616 | parked: the merge is to go, not to shrink |

What the parked stack found stays useful: only the storing kernels of recurrences hold a store and a load of one buffer
in one body; and the merge's reading of states can be one fact, whether a loop runs its rounds in order.

Order of landing, set after the coordinate rule was first built as one step (#1636):

1. The cut half of the coordinate rule: a loop or a cell read by a quotient or a remainder is cut into digits. It must
   be final on every stored form, lower all 506 programs and turn no unmarked form case red. Done in #1640, which
   lands on the user's go.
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

- The cut half lowers all 506 programs and leaves no store with a quotient (35 kernels keep one in a read, main 233).
  Lowering the stored programs takes about the time main takes: between 4% less and 7% more in four runs, 4% more on
  #1659. It was 1.7 times.
  Three causes were the stack's own and are fixed on it: a fold listed its loops by name, an argument kept its terms in
  the order the outer loops' names gave, and the storage order gave the high digit of a coordinate no place, so the
  merge of sibling nests put the loops in another order and every operation ran again. What is left is in the largest
  bodies.
- 194 of the 197 forms the cut half changes are final on #1659, which closed both `slice_1` (the RTX 5090's 35B programs
  78 and 79). Three are left, `add_89` of A100 434 and 435 and of the V100 GPTQ program 0; their second pass is final.
  The step of the recurrence that inverts a triangular matrix reads one value of 64 columns at columns 1 to 63. The
  first pass keeps that read a call of the value; the second gives it a copy of its own over 63 columns. The subroutine
  rule decides it, which is that plan's; main's own forms of the three are final.
- Eight kernels keep a loop cut for a read that has gone, the hyper-connection ones: one sum stands both over 16384 and
  over 4 x 4096 read only as `4096*a + b`. The join half leaves none.
- **A fold of a fold is no longer read as one fold (#1612's rule is out).** It read the kernel written out, where every
  reader has a copy of the inner fold, so it never saw that the fold is shared, and it computed one twice. It changed
  no stored kernel and no form case. The pair the user decided on (`subroutine-form.md`: a sum of sums and one fold over
  both are one computation) is open again and held as the marked case `sum_of_sums`.
- **The full suite on the cut half (#1659 below it) fails 15 tests main passes.** Two are `add_89`. Seven wait for the
  lift, below. Six are one corpus case, `gdn-conv-join-in-place-name`: the lift writes one store twice when a value
  stored over two loops is read inside them too. Main's lift does the same given the same loops; the cut only brings
  it there. The first run found a wrong answer of the stack's own, a chain whose cut loop lost its cell. It was in no
  stored kernel, and it is fixed.
- **What the lift needs before the cut half can land: the digits of one coordinate read as one axis of a product's
  side.** Main's form left a free loop whole where a program wrote it whole, so a product had its columns as one axis.
  Cut, 2048 columns are 128 x 16 as soon as a block scale reads the high digit alone, and the lift joins two loops only
  where nothing reads one alone. 99 of the 596 stored kernels show a product other axes than on main. Every one still
  reaches Kernel IR, which is why the earlier check did not show it. Joining every pair that something reads whole is
  not the rule: it leaves 47 kernels apart, and it joins a grouped attention's heads with their group, which one side
  needs apart. #1618 decides it per side for the axes of a sweep; the grid's axes and a stored output need the same.
- The placement prior does not price the cut kernels' pieces wrongly, as this plan said. The lift's joined axis came
  apart when a kernel was formed of it, and the prior saw 32 x 4096 for 131072. With that repaired, 19 of the 20 kernels
  of one text that took another pick take main's again (A100 program 84 takes 17 kernels for 14).
- The join half adds 8 stored forms that are not final, the hyper-connection kernels: one computation has two final
  forms. A sum over a loop of 32 stands beside a sibling's loops of 4 x 8, or shares them as `X[8*a + b]`. As a
  subroutine the sum stands alone and its loops join into 32; written out again nothing cuts them to meet the sibling.
  The shared form is the decided one, so the join must cut a loop into several digits to meet the free loops of another
  nest whose extents multiply to a divisor of its own, with no buffer in common. The one path builds that map; the join
  half waits behind it. (A change to how the subroutine rule compares values was tried and dropped: it made no stored
  form final.)

## The one path's weight and what its forms cost on a card

Measured on #1625 by its session, 2026-12-21. Open until the numbers with #1645 in are back.

- With the cut of a loop to meet a sibling's loops, the 16 forms the coordinate rule's join half left not final are all
  final. That cut is what makes step 3 of the order of landing possible.
- The same cut about doubles lowering time on large programs, and up to four times on one. The time is not in the
  join: it is the subroutine rule forming a recurrence's kernel once per candidate site, and a cut recurrence has about
  twenty times the sites (284 kernels formed on one program on main, 5,560 with the cut). That breaks the condition on
  weight until the subroutine rule stops paying per site: #1645 removes repeated work there and
  `subroutines-by-comparison.md` replaces the matcher.
- Three stored kernels take the one-loop form of a fold beside a store. On a card that kernel, tuned, takes 5.34 us
  against 1.39 us on main, and its untuned pick is a serial reduce at 316 us against 2.2 us. With #1663 the one-loop
  form is offered main's schedules, and each builds main's kernel.
- A scan beside a plain store, when its schedule is one thread a row, walks the row twice since #1663: the store has a
  loop of its own and reads the input again. On a card that untuned pick takes 628.5 us, 232.4 us before, and the
  cooperative one 5.8 us against 5.9 us. No stored program has the shape. Where one takes it, the record run has to
  measure the cooperative and the wide arms, so that evidence and not the prior decides.
- The Tile lift reads a coordinate the output shares with an operand as one axis, as long as each side of every
  product keeps a free axis of its own: a tile is laid over one free axis of each side. On main's programs it moves 12
  kernels, the one-row per-head attentions, to the grouped spelling's group and row. On the cut half it brings 232 of
  the 250 kernels of the hardware goldens' programs whose free axes differ from main's back to main's; the 18 left are
  those attentions and one join of two batch axes. 96 kernels (15 distinct) keep main's free axes but read a product's
  own axes otherwise, among them gated-delta kernels that read 48 value heads as 16 key heads x 3: the lift refuses the
  join where a reduction inside reads only the key head, and past the join something keeps the digits, not yet found.
- A kernel whose form changes can keep its exact identity while its schedule space changes. A golden's row would then
  join the new kernel with a schedule the new form may not offer, so the restamp has to realize every such row.

## Where it stands, 2026-12-21, on main with the new subroutine rule (#1654)

The sessions' own numbers. This section replaces the weight figures above it where they differ.

- **Weight is no longer what holds either stack.** The new subroutine rule forms no kernel per candidate site. On main
  25c01c2f0, three runs of main, the cut half without the fold fix and with it, lowered at once on one box (summed over
  programs; load 26 to 50 in the first two, 47 to 70 in the third): the cut half takes 1.3%, 5.3% and 5.9% more than
  main, a median of 5%, and the fold fix itself costs nothing measurable (-4.3%, +1.0%, -4.1% against the cut without
  it). Its first version cost 11 to 18%: it took apart every inner loop that folds, at every call, and renamed the
  body after it, though most such loops fold one sum. The join half (#1636) took 39% more than main in one run. The
  one path (#1625) on top of the cut half takes 1.18 times main's processor time without its cut of a loop to meet a
  sibling's loops by extent, and 1.44 times with it.
- **Every form of the cut half is final.** The 13 that were not final on #1665 (`add_89` in three programs, a row norm
  over two digit loops in ten) were the cut half's own, not the subroutine rule's: the stack counts the outer loop of a
  fold over several loops as a reduce loop, so the merge of sibling reduce loops joined two such folds into one nest,
  and nothing could take that nest apart again, so placement could not move a fold out of a loop it does not read.
  Now a fold over several loops is taken apart wherever a fold over one loop is: 197 of the 197 changed forms are
  final, and only those 13 kernels change. The join half leaves 4 not final (`view_6`, A100 programs 426 to 429).
- **Decided: the join does not cut a loop by extent alone** (see point 3 of the design). With the coordinate rule's
  join half on top and the cut off: 0 of 596 stored kernels share fewer loops than main, 23 share more.
- **The cut half waits for the Tile lift too.** 99 of the 596 stored kernels show a product other axes than on main.
- **The cut that meets several loops stays.** A cut that meets one loop only gives one form too, but shares less in 14
  stored kernels and leaves 15 forms not final where the kept one leaves 2.
- **Past Loop IR the cut half is not refused.** All 596 kernels reached Kernel IR under one schedule each. Nothing ran on
  a card.
- **The cut half changes the form of 232 stored kernels.** Their measured rows stop counting until the restamp, which
  the user holds.

## Where it stands, 2026-12-22

The sessions' own numbers, on main with the subroutine rule's rewrite and the Tile lift's fixes. This section is the
current one; the dated section above it is kept for the record.

- **The cut half of the coordinate rule (#1640, the whole split stack as one landing).** All 197 forms it changes are
  final. The 13 that were not were its own: it counts the outer loop of a sum over two loops as a reduce loop, and a
  fold over several loops was not taken apart where a fold over one loop is, so a merge acted on the second pass only.
  Lowering the stored programs takes 5% more than main (median of three runs side by side, 1.3% to 5.9%), which the
  user accepted. Its full suite on main 9fd50501f fails only the two tests main fails on the same
  box. Left: the user's word on the card check below and their go, since it changes the form of 232 stored kernels.
- **The one path (#1625).** The cut by extent is deleted. Without it the branch alone costs 1.01 times main's time and
  no stored kernel on the landing tree does more work than on main. The join settles the five generator kernels main's
  merge never settles; the one that cycled was fixed by pairing loops on the multiples of the first and last cell an
  index covers, which no later step moves. On a card the one-loop form of a sum beside a store runs at 1.39 us as one
  kernel against main's 1.81 us as two (#1663). Left: the recount on the landing tree, the tie-break matching main's
  order of free loops, a recurrence's call in the cell check, an attempt to break the join, finalization. It is next
  in the order of landing, rebased onto main once the cut half is there.
- **The join half of the coordinate rule (#1636).** 193 of 197 forms final; it waits on the one path. Rebased on the
  cut half, its full suite fails six tests main passes: the form gates of RTX 5090 programs 428 to 431 (`view_6`) and
  two roll tests where the merge of sibling nests does not settle in 256 rounds, which the one path removes.
- **The answer check of the cut half's recurrence kernels.** 10 of 31 are bit-equal with main on the CPU. The other 24
  cannot be checked on a card today, on main or on the branch: main itself cannot run their programs, because their
  measured cuts no longer apply to it. Program 154 of the RTX 5090 hardware golden has had no measured row since
  #1539's restamp; with no evidence the compile keeps the maximal kernel and the watchdog stops it. A restamp onto
  today's main of the files from before #1539 keeps 4 of the 145 cuts recorded for the 24 programs (26 no longer
  apply to the re-keyed parent, 115 go with a cut or a kernel above them), and the cut half re-keys more. So only a
  record run on the card gives those programs cuts again, and that run checks each answer against torch. Whether the
  cut half lands before that record run or after it is the user's decision, not yet taken. `--program N --pin-route`
  (#1693) compiles a stored program under every cut its file records, for the day the cuts exist.
- **Since #1690 the card check is open for six of the 24.** A value that calls a recurrence is a cut seam, so the
  default pick from the priors, with no evidence in scope, ends in pieces that get a grid: RTX 5090 golden programs
  154 and 155 run on main and pass the answer check against eager (702 us and 140 us). On the cut half the same seams
  are there (77 of about 80 the same) and the pick has no one-block kernel either. The check of the six programs
  #1690 opens (154, 155, 101, 102, 426, 427), main beside the cut half, is prepared and waits for the user's word on
  their card. The other 18 stay unchecked on both trees until the record run.
- **Measured rows the cut half can no longer realize.** Of the measured rows whose kernel changes form on the cut half
  and keeps its identity there (366 over all cards), 8 realize on main and not on the cut half: 2 on the RTX 5090 and
  6 on the V100 SXM2, all decode-attention copies whose row pins `TILE@map.1/inner`, a site the kernel's new tile does
  not have. Until a restamp such a row still wins its fork and the compile deploys another schedule than the one
  measured, with no message: the evidence pick checks only the knobs a branch decided, and `--strict-evidence` fires
  only where no row vouches. That gap is the pipeline's, on main too, and is handed to the main plan's side. The cut
  half's restamp demotes all 8 to proposals. 51 more of the 366 fail on both trees and are main's own.

## Other work in the same code

`plans/subroutines-by-comparison.md` (the user's, first PR #1654) replaces the subroutine rule's own matcher: the rule
finds its values with the value numbering, with constants as arguments. It touches this work in three places. The value
numbering is where the split stack's two numbering fixes are. The subroutine rule's code is where the weight of the cut
half was first looked for, and where the fault "a value the subroutine rule decides on too early" (below) waits. And it
keeps marked cases of its own in the forms set, which the cut and the one path may turn. Whoever lands second merges
main and follows the set's rule for marks.

## Known faults of the form that nobody owns yet

Kept here so they are not lost. None touches a stored kernel. Each has a smallest kernel in the notes named.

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
