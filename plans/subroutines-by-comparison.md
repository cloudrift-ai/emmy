# The subroutine rule finds its values with the value numbering, and its own matcher goes

Written 2026-12-20 on main `9a5985c9c`. It is part of the work of `subroutine-form.md` and follows that plan's rules for
every PR; where this file says something else, this file holds for its own PRs.

The rule for what is a subroutine has to know which values of a kernel are one computation. Today it finds that with
code of its own: it builds a subroutine from each candidate value and compares the subroutines, and it solves for the
place where one value is another. The user calls this code the CSE. The value numbering already compares bodies for loop
fusion and for kernel identity. This plan widens that one comparison until the rule can read its values off it, and
deletes the rule's own matching.

**How this file is kept.** Sessions change it while they work, each in its own PRs: the state column of "The work", the
table "Unsolved", the counts under "Measured", and "Open" as points close or appear. A point under "The design, decided"
is the user's. A session does not reopen one: where it cannot be built, the session reports the smallest kernel that
shows why. A point under "Open" is not decided, and a session does not decide it either.

## The design, decided

The user's words, 2026-12-20:

- "The goal is to dissolve the currently CSE and replace it with a simple algorithm that we have prototyped."
- "We already have body matcher, so we extend the matcher to be more general, e.g. treat constants as arguments and
  solve for mapping. This should give us a general enough body comparison function that we can base the CSE on."
- "The hash is set-based, so it is to an extent invariant to the order of inputs and consequently order of statements.
  We quickly compare hashes, if they match, we run the solver and prove that two blocks are equivalent, so we can lift
  the block into a subroutine."
- "Maybe we should treat all constants in the body as arguments? Then our body equality comparison should be able to
  find a mapping. Either arguments will become constants or stay parameters."
- "Prioritize simplicity and compactness."
- "It should replace the current matcher."
- "Agents should be maintaining the test set. If a case solved - unxfail. If we encounter a new problem, add a case,
  xfail, add to the plan for the next iteration to solve."

The user's words, 2026-12-21:

- "So in general we can run normalization once parameter values are assigned, and normalizer should equalize both even
  if they're spelled differently and prove equality?"
- "Would it make sense for solver to solve for input buffer mapping and index mapping? So we just feed buffers, load and
  store indexing expressions and ask it to find a set of parameters and mapping to match them? If there is a match, we
  substitute, run normalizer. If we get same bodies, then we've proven that blocks are equal."
- "Yes, merge them into one iteration and update the plan. Schedule this for execution after previous steps are
  merged."
- "Why do we need numbering at all?" The answer reached with the orchestrator: correctness never needs the numbering
  with arguments apart. The solver finds the mapping and the normalizer proves it. The plain numbering stays (the
  normal form, fusion and kernel identity use it). Iteration 2 deletes the mode with arguments apart; the comparison
  set is answered by the solve and the proof.
- "It tends to be overly cautious and we need to cull the code aggressively." A device stays only where a named case of
  the forms set, the comparison set or the crate tests goes red without it, or lowering the stored programs gets more
  than 2% slower without it, measured.
- "After this PR is merged, run an agent to audit the code and apply additional cuts. Regressions are ok, just more
  texts and xfail marks."

What follows from them:

1. **One comparison.** The value numbering says whether two values are one computation, for the subroutine rule as for
   loop fusion and kernel identity. The rule keeps no matcher of its own.
2. **Constants are arguments.** What stands at a place of an index, a coordinate expression or a constant, is left out
   of a value's number and listed beside it, one argument a place. `X[i, k]` and `X[7, k]` have one number. The first
   passes `i` and the second passes `7`.
3. **Two steps: the number, then the mapping.** Values of one number are found with one table per body. For those
   values the mapping is read argument by argument. An argument at which every value passes the same constant stays
   that constant. Arguments at which every value passes the same thing are one parameter. Every other argument is a
   parameter of its own. The equal numbers and the mapping are the proof that the values are calls of one value.
4. **The subroutine is read off the mapping.** Its parameters are the mapping's, and a call passes what its value
   passes.
5. **The algorithm stays simple, and what it does not reach is a case.** A decided form the simple algorithm does not
   give is a marked case and a line of "Unsolved", not a special case in the code.
6. **The work goes in iterations.** Each is one PR. See "How an iteration goes".
7. **Finding and proving are two jobs.** The mapping is found from the accesses alone, by a solver. The normalizer
   proves it: the general value at the mapping, normalized, is the other value. The proof never needs to know how the
   mapping was found, and a wrong mapping only fails it.
8. **No number is needed to find a call.** Since iteration 2 decided points 2 and 3 hold only as history: values are
   asked by the buffers they read, the solver finds the mapping and the normalizer proves it.

## How an iteration goes

1. The session takes its items from "The work" and "Unsolved".
2. It builds them and runs both test sets (see "The test sets").
3. **A case it solved loses its mark in the same PR.** A marked case that passes fails the run until then.
4. **A problem it meets and does not solve becomes a case with a mark,** with the reason in one line, and a row of
   "Unsolved" that says which iteration is to take it. It does not grow the algorithm to hide the problem.
5. It updates this file in the same PR and reports the unsolved cases to the orchestrator, which reports them to the
   user.

Two things are never a marked case. A kernel that computes another answer is a bug and is fixed where it is found. A
form nobody decided earns no case: it goes under "Open" as a question for the user.

## Open, the user's call

Until the user decides one of these, a session builds what the decided forms say today.

1. **Copies at constants only.** `exp(X[0, a])` and `exp(X[1, a])`, with no copy at any row beside them. The decided
   forms make no subroutine of them (`value_at_two_rows_is_no_place`, `rows_of_one_number_beside_the_next`). The wide
   comparison calls them two calls of one value. 190 of the 1,237 bodies measured have such a pair.
2. **A tie between a value's arguments.** One copy reads a head with the group that head is in, another reads a head
   with another group. By place they are one value with free arguments. The decided forms call them another computation
   (`part_of_another_group`, `window_over_another_history`, `two_taps_with_one_test`).
3. **What a parameter is.** A place of an index, as the mapping gives it, or a digit of a coordinate, as the rule's
   parameters are built today. The answer decides how much of the code that builds parameters goes.
4. **Folded copies: done in iteration 2.** Where the simplifier folds a copy at a constant, its operations change and
   no number is shared: the test of a window at one token becomes an equality and the branches swap. Iteration 2 asks
   values by the buffers they read, finds the mapping from the accesses and lets the normalizer prove it.
5. **One mode or two.** The roll's step proof and the merge of copies number a body with its coordinate integers apart.
   The mode with arguments apart that iteration 1 added beside it is gone in iteration 2; the plain numbering and the
   integers apart are left.
6. **How far the dissolve goes.** The matching is about a quarter of the rule's code. The rest says which values are
   repeated work, keeps recurrences in place and writes the subroutines. What of that goes is decided as the iterations
   show what the mapping gives.
7. **A value at a row between the rows of a stepped parameter.** `exp(X[2 * j, a])` and `exp(X[1, a])`: main keeps them
   apart, since its solver keeps the parameter's step of 2; iteration 1 makes the second a call of the first over rows
   0 to 2, which is exact (2 bodies of `sums::tests::a_body_that_reads_a_row_twice_is_final_after_one_reading`). No
   forms case decides it.
8. **Which of two nested shares is named.** In `selects::tests::copies_merge_where_the_select_alone_reads_two_of_them`
   main names the products of a sum and an `exp`, iteration 1 the sums and the `exp`s, called at offsets: both exact.
   No forms case decides it.
9. **What the comparison costs.** Lowering the stored programs takes 7.7% longer than on main (see "Measured"). The
   calls are 43 s of the 115 s more. Most of the rest is that every value now needs its site: the search pairs the
   accesses of one buffer only, so a value over other buffers is found through its shape, and a shape needs the site
   of every value, whose arguments are ordered by their roles, a numbering of the cone for each computation not seen
   before (on RTX 5090 program 433, 7.7 s of 35 s, where main takes 24 to 27 s for the whole program). Main built
   sites only for values whose number another value shared. Ways to lower it: the search finds the buffer mapping as
   well as the index mapping (the owner's ask), so no shape is needed and the roles are read once per subroutine
   instead of once per value; roles that cost less; or a number with every buffer and argument unnamed says again
   which values get a site (iteration 1's key). Whether this PR merges with the cost is the owner's call. Since 2b
   (#1665) the search pairs the buffers and only values that share a key get a site: lowering is faster than main again
   (see "Measured").

10. **What the three conditions on values over other buffers are for** (#1671, on main `9b427921a`, each switched
    off alone; the last rows of "What stayed" say what holds each). The rule groups its values once, asks which groups
    are repeated work, and makes the subroutines last, each buffer going with itself. A group the making refuses
    sends nothing back. Each condition keeps the grouping from promising one subroutine where the making gives two
    names, or none:
    - **The state.** The solver answers right without it: it pairs the buffers one to one. The read-one-way shortcut
      does not ask the solver, and its key leaves every buffer unnamed, so `A * S + B` and `A * S + S` are read one
      way. With every pair sent to the solver the condition is not needed. The shortcut stays all the same: it is
      what joins copies neither of which is the general value (rows `2 * j` and `2 * j + 1`; forms
      `two_columns_of_a_pair`, `two_taps_of_two_outputs` and one crate test are red without it). No condition stops
      the same key where no state is read: the sum of `X[i, k] * X[j, k]` beside the sum of `X[i, k] * Y[j, k]` is
      read as a reduction over two weights, and main makes two subroutines of two names, each called once. Eight
      kernels of the pass tests and the realization corpus hold such a pair, each a state update that folds `k * k`
      beside `k * v`. Proposed, not built: a hit of the shortcut over other buffers asks the solver for the pairing
      of the buffers, or the key spells each buffer so that one read twice is not two.
    - **One box.** The solver finds a right mapping, `X` to `Y` and row to row. The box check then reads the two
      buffers as one, so two rows of `X` beside four of `Y` pass. Proposed, not built: the box check asks the calls
      of each binding apart.
    - **The copies of each set of buffers asked apart.** No part of the comparison: it says which values count
      together as repeated work.

    With no pairing of buffers at all, forms `gate_over_two_weights`, `one_content_over_other_buffers` and
    `one_reduction_over_two_weights`, one crate test and two corpus cases at `realized` are red, and no pass test.
    The seams of the three cases keep their names: the cut makes every reduction a subroutine itself.

The check the first iteration builds for points 1 and 2 is a proposal, not a decision: the values of one number are one
subroutine only where one of them is the general value and every other one is a call of it. The places give what each
value passes, so nothing is solved for: substitute, simplify, compare.

## What the comparison is today

Read on main; a session verifies before relying on it.

- A value's number is of what it computes: its operation and the numbers of its operands, hashed from a key tree. The
  order of the statements is not in it.
- The operands of a commutative operation enter in the order of their content, so the order they were written in is not
  in it either.
- **Where that stops.** Operands of one commutative operation that share a number have no order by content. The
  numbering takes the order whose key is least, by a search over every order up to 7! of them, and past that an order
  built position by position. With constants as arguments many more operands share a number: the two loads of
  `X[0, a] * X[1, a]`, the taps of a window sum. Two copies can then list their arguments in two orders, and the
  mapping fails. So the mapping step has one real job: pair the operands of one number between two values so that the
  arguments agree. That is the solver of the user's sketch.
- A plain number holds the constants of an index, and a coordinate expression is a parameter. The mode the roll reads
  takes the integer a coordinate expression adds apart; a bare constant and a coordinate still key differently there.
- **What the rule asks since iteration 2.** Values of one type, over loops of the same extents (`normalize/repeated.rs`;
  before 2b, that read the same buffers), are asked which is a call of which; no number takes part, and a value no other
  value shares that with gets no site. Each pair is asked once, and a value that is no call of another answers for every
  value read as it is (`Way`). The mapping (`normalize/mapping.rs`) pairs a buffer both values read with itself and the
  others in the order the two first read them (while the rule groups; the outline pairs each buffer with itself), and
  the accesses of a buffer one by one, depth first; the loops of the two values go with one another in order. Each
  parameter of the general value, or its one digit, is an unknown with its range; an affine entry is an equation (since
  2b a choice gives none, and a parameter left free is no call). The search visits a state of the equalities once at
  each access. The proof is the normal form of the two storing kernels over the other's parameters. **Where that
  stops:** the pairings are searched, so a value whose accesses agree many ways costs one proof each, and values that
  read one computation in loops of another order or number are no call of each other.

## What the code does today

Lines outside the test modules, read on an older main (`f164ff8f8`) and rounded. A session measures again.

| Piece | Where | Lines | In this plan |
| --- | --- | --- | --- |
| The rule: which values are repeated work | `normalize/repeated.rs` | 700 | stays and reads the table; its grouping and prefilter go |
| A value at one place matched with the value at any place, and its solver | `normalize/outline.rs` | 350 | goes |
| A value's cone and arguments, taken out and ordered to be compared | `normalize/outline.rs` | 400 | goes where only the comparing needs it |
| Parameters and the box | `normalize/arguments.rs`, `outline.rs` | 850 | open point 3 |
| Recurrences in place | `normalize/in_place.rs` | 420 | open point 6 |
| The canonical subroutine, one object per content | `normalize/subroutines.rs` | 330 | stays: a subroutine's name is its content's |
| Writing subroutines and calls back | `normalize/outline.rs` | 250 | stays |

## Measured

Over the bodies the rule reads in the crate's tests and the forms cases. Numbers are the sessions'; the orchestrator
recounted the second prototype's logs and got the same picture within a few bodies.

**First prototype** (branch `feature/subroutines-from-numbering`, not pushed, on `f164ff8f8`). The rule's groups read
off the plain numbering's table, with the rule's check on loops kept: the same groups as main on 1,138 of 1,172 bodies.
The table took 1.2 s where the rule's grouping took 18.4 s (debug build). The code shrank by 15 lines only, since the
builder still took each value's cone and arguments. Grouping alone does not shrink the code.

**Second prototype** (branch `feature/comparison-constants-as-arguments`, on `ecf9dbb34`): the numbering with arguments
apart.

| Of 1,237 bodies | Plain numbering | Arguments apart |
| --- | --- | --- |
| The same groups as main | 1,202 | 1,011 |
| Misses a join main makes | 25 | 7 |
| Joins more than main and misses none | 9 | 215 |

- Of the 25 bodies the plain table misses, 19 close: a constant at a place of an index 11, what an index adds to the
  coordinate a reduction folds 5, parameters shared in another way 2, an index of a folded coordinate and a quotient 1.
- 208 bodies get a join main does not make: 190 are open point 1, the rest open point 2 and mixtures.
- The numbering grew by about 126 lines of code and has three modes. The table took 2.0 s, the rule 19.2 s.

**Iteration 1** (#1654). Over 1,264 bodies the crate's tests and the forms cases give both main and the branch, the rule
names the same values on 1,254. Of the 10 others, 7 are held by marked cases (see "Unsolved") and 3 are open points 7
and 8. Two changes late in the iteration brought back what the first check lost: the state read inside its step (row 5)
and a window read at another token through a test on the token and the tap, which the realization corpus case
`gdn-conv-cut-inside-contraction` holds (every part of a folded index that reads no folded coordinate is an argument).
That case is no folded copy: the token stood inside the index the sum folds over. The crate's code outside tests,
against the main it was cut from: the rule's −197 lines (+130 −327), the numbering's +186 (+273 −87), together −11;
under `emmy/` documentation only.

The stored programs (the 537 unique programs of the 34 golden files, lowered on main and on the branch the same day, 16
at a time on one 64-core host): 20 of their 627 kernels change form, no identity changes, and every kernel is final
(the form gates off the default lane, 1,013 nodes, pass on both). By file: 11 of each of the a100, h100, rtx4090,
rtx5090 and rtxpro6000_se hardware goldens and 8 of v100_sxm2; of the recipes, Qwen3.6-35B-A3B-FP8 3,
Qwen3.8-27B-AWQ-INT4 6 and 2, Qwen3.8-27B-FP8 2 in each of five files, Qwen3.8-27B-GPTQ-Int4 1,
Qwen3.8-27B-NVFP4-NVIDIA 3 and Qwen3.8-27B-NVFP4 1. On the RTX 5090 they are programs 127, 128, 156, 412, 413, 414,
418, 419, 425, 432 and 433; the six chunk kernels 101, 102, 154, 155, 426 and 427 do not change. The causes, from
sampled pairs main joins and the branch does not:

- A parameter read only inside a sum of digits (one number, no call read off): programs 127, 128, 412–414 and 425,
  most pairs of the Qwen3.6 and Qwen3.8 AWQ layers, and part of 432 and 433. Iteration 2 takes it.
- Two numbers, cause not found by sampling: 418 and 419, two pairs inside the recurrences' steps of 156 and of two
  Qwen3.8 FP8 layers, and part of 432 and 433. No row takes these yet; iteration 2 counts them again.

Lowering the 537 programs took 1,500.5 s on main and 1,516.6 s on the branch, the compile totals summed (+1.1%).

**Iteration 2** (#1659). The rule asks values that read the same buffers, of one type and over loops of the same
extents; the mapping is solved from their accesses and the normal form proves it; the mode with arguments apart is gone.
The forms set loses the 7 marks of iteration 1 and gains none; the comparison set holds 2 marked verdicts (see
"Unsolved"). The cut of 2026-12-21 (one key, one search, one proof) made lowering the stored programs exponential: 16
of the 537 programs ran past 18 minutes, which take seconds on main, and the 407 that finished took 578.7 s against
main's 414.5 s. What came back, each because the 17 heaviest kernels of the stored programs, lowered by hand under a
two-minute limit, run far slower without it:

| What came back | Lines | Without it |
| --- | --- | --- |
| The search visits a state of the equalities once at each access | 6 | 3 of the 17 finish |
| The values asked together also share the type and the extents of their cones' loops | 13 | 211 s instead of 170 s |
| Each pair is asked once | 7 | 13 of the 17 finish |
| A value that is no call of another answers for every value read as it is | 13 | 13 of the 17 finish |
| How far each value reads is computed once, not at each box check | 20 | 1 of the 17 finishes |
| The first value that takes every other one ends the round | 6 | with the skip below also gone, one group of program 433 takes 47 s instead of 1.2 s |

Left out, since lowering the stored programs is less than 2% slower without them: the skip of a value already taken into
the largest group (1.9%; with it the proofs are 7,516 instead of 12,204), and the check that a sum's divisor divides its
constant, which the stronger key made unneeded.

The stored programs, lowered on main and on the branch the same day on one 64-core host, 16 at a time: 27 of their 627
kernels change form against main, 24 against main before #1654, none changes identity, and every kernel is final (the
form gates, 1,013 nodes, pass). On the RTX 5090 the changed programs are 100, 103, 127, 128, 186, 412, 413, 414, 418,
419, 425, 432 and 433; the six chunk kernels 101, 102, 154, 155, 426 and 427 keep main's form, their per-token query
path a loop over the tokens with calls at `a0 + a5`. By file: 13 of each of the a100, h100, rtx4090, rtx5090 and
rtxpro6000_se hardware goldens and 8 of v100_sxm2; of the recipes, Qwen3.6-35B-A3B-FP8 3, Qwen3.8-27B-AWQ-INT4 6 and
2, Qwen3.8-27B-FP8 2, 2, 2, 3 and 3, Qwen3.8-27B-GPTQ-Int4 1, Qwen3.8-27B-NVFP4-NVIDIA 6, Qwen3.8-27B-NVFP4 1 and
Qwen3.8-27B 2. Over the 537 programs the rule asks 32,313 pairs, the search visits 164,528 states and the normal form
proves 8,706 calls in 12,204 proofs: 42.5 s summed, 40.0 s of it in the proofs.

Lowering the 537 programs took 1,499.0 s on main and 1,613.8 s on the branch (+7.7%; open point 9). The cause iteration
1 could not find by sampling is the mode with arguments apart: it ties the arguments of two operands where they read one
statement and not where they read two equal statements, so in programs 418 and 419, where one copy holds the normalized
token's projections in one loop and the other in loops at two depths, the two had two numbers. The comparison set holds
it as `operands_that_read_one_value`. The crate's code outside tests, against main: +533 −371, the solver and its
equalities 256 of the added lines; under `emmy/` documentation only.

**The audit, row 2b** (#1665). Each cut was lowered on its own on the 64-core host, 16 programs at a time, and replayed
against the crate's tests, the comparison set and the forms set (the cuts of the rule against main `1cd3d69e7`, 1,619.8
s, the compile totals of the 537 programs summed; the branch with them 1,553.5 s). What went:

- The site for every value: values are keyed by their type and the extents of the loops that fold what they read; a
  value no other value shares a key with gets no site. The buffers take no part in the key: keyed by their kinds,
  1,559.3 s, and by their number, 1,559.5 s, against 1,544.7 s without them (+0.3% and +1.0%).
- The shape of a group over other buffers (`Shape`, `shape`, the grouping by shape): the solver pairs the buffers too, a
  buffer both values read with itself and the others in the order the two first read them, and the proof renames them.
  While the rule groups, a way of reading leaves the buffers unnamed; the outline pairs each buffer with itself.
- `Equalities` beside the integer polyhedron: the solver keeps each parameter's sum itself, and an equation that holds
  its parameters at larger coefficients only contradicts at once.
- The plainness of the arguments as a tiebreak of the value the others are calls of.
- Four pieces of the parameters (five forms cases and one comparison verdict marked): the sides of a box for the
  multiples and the part of each (`boxed`), a row read only as quotients read as its quotient, the join of a quotient and
  its remainder in `terms`, the expression and offset among the tiebreaks of the roles.
- Two pieces of the solver (four forms cases and two comparison verdicts marked): the choice in an index giving the
  equations of its two values, and the pinning of a parameter left free by the range of one it moves
  (`8 * b + i == 19`). Lowering without them took 1,536.2 s against 1,554.1 s with them.
- Pieces no case held: the topological order of the groups (`ordered`), two values of one computation that each go
  into another computation counting as repeated work, the refusal of a call over a symbolic axis, the solver's refusal
  of an entry whose loops do not cancel, the ranges of the unknowns, the order of `by_value`'s groups, and the one-value
  case of the read-one-way key. Lowering 1,596.9 s against 1,600.6 s before them. The second of them changes which
  values are subroutines in many stored kernels, so the corpus's stored derived halves were regenerated
  (`make test-corpus-regen`, 39 cases restamped, none refused); with them restamped, the corpus and the pass tests hold
  but for `test_cut_forks.py::test_a_cut_of_an_operand_read_at_a_divided_row_computes_the_kernel[8]` and `[2]`, marked
  (see "Unsolved").

What stayed, each with what keeps it:

| Kept | Without it |
| --- | --- |
| The order of a site's arguments by their roles | one Gated DeltaNet kernel (`656519ab`) took 76 s instead of 28 s |
| The roles kept per content | 1,686.3 s (+8.5%) |
| The read-one-way shortcut | 4,886.7 s for the 533 programs that finished; four stopped after 5 to 8 minutes |
| A value that is no call answering for every value read as it is | 2,739.9 s (+76%) |
| Each pair asked once | 1,734.8 s (+11.7%) |
| The first value that takes every other one ends the round | 1,616.5 s (+4.1%) |
| How far each value reads, computed once | 4,414.9 s (+184%) |
| The search visiting a state of its equations once at each access | programs past 18 minutes |
| The loop extents in the key | 1,647.0 s against 1,566.2 s (+5.2%, measured before the shape's conditions went) |
| A parameter's offset moved to its first read (`settled`) | 3,592.9 s (+131%) |
| A test read as the difference of its sides (`levelled`) | 1,743.1 s (+12.2%); reading an equality at an end as a bound leaves a kernel whose normal form is not its own (`random::a_kernel_and_its_normal_form_give_one_answer`) |
| The digits of the arguments (`made_of`) | each argument whole gives a wrong answer (`random::the_reviewed_kernels_give_one_answer`) |
| A non-affine expression read as a coordinate, the grouping of digits read together, the order of parameters by first read, the step of a box, the buffers among the tiebreaks of the roles, the step a single-digit unknown keeps | each turns a crate test red, which cannot be marked |
| A recurrence's state going with no other buffer (`is_state`) | `test_kept_value.py` (four tests, the walk whose kernel reads the state beside the value of a step) and forms `sum_in_a_step_and_sum_with_its_state`: the value of the step is no subroutine, and its seam is gone |
| One box for values over other buffers (`over_one_box`) | `test_splice_twisted.py` (three), `ir/loop/test_splicer.py`, the corpus case `attention/rmsnorm-gqa-b-cut` at `realized`, forms `value_under_other_loops` and `sums_of_other_buffers_over_other_rows`: subroutines of two names, each called once |
| The copies of each set of buffers asked apart, those in a recurrence's step apart from the rest (`Reads::is_one`, `in_its_step`) | forms `reduction_of_a_step_and_of_its_state` and `value_over_another_buffer_read_once` alone: no pass test and no corpus case |
| The refusal of a value computed from the other | `random::a_kernel_and_its_normal_form_give_one_answer` overflows its stack |
| The box check (`within`) | no test red, but a cut that stores a subroutine over its box would read rows no call reads, past the buffer (`call_past_the_rows_read`) |
| A digit of a symbolic axis read as it is | not tried: a box over it would be sized by a hint |

At the head of #1665, merged with main `5f9f1f5b3` and lowered the same day as it on one host, the 537 programs took
1,492.8 s against main's 1,520.9 s (-1.8%). 244 of their 627 kernels change form against main, none changes identity,
and none fails. The crate's code outside tests, against the merge base: +320 -548 (net -228); `expr/polyhedron.rs` +2
-69, `normalize/arguments.rs` +13 -84, `in_place.rs` +5 -0, `mapping.rs` +101 -94, `outline.rs` +82 -164,
`repeated.rs` +117 -137. At the head, the full suite passes (7,893 passed, 911 expected failures) and so do the
form gates off the default lane (1,013 nodes).

Before it settled on the check it ships, iteration 1 replayed the forms set against the crate with five ways to match.
Each line is a way, and the decided forms besides the seven pairs' that it changed:

| Way to match | Other forms that change |
| --- | --- |
| The comparison's places pair the arguments, `taken_apart` takes each apart, the canonical subroutine proves it; the old grouping loop | `two_rows_of_a_block_swapped`: its two products' operands are one number, and the call swaps them |
| The same, the general value first instead of the old loop that tries both directions | and `flat_index_of_no_whole_rows` |
| The old solver, the comparison's table with buffers named as the prefilter | `gate_over_two_weights`, `one_content_over_other_buffers`, `one_reduction_over_two_weights`: values over other buffers never reach the shape check |
| The old solver without its test reading, the table with buffers unnamed as the prefilter | none, but the reading search and `taken_apart` stay and the code grows |
| Shipped: each parameter read off where it is read as it is, nothing solved for, the canonical subroutine proves it | `flat_index_one_site_writes_whole`, `part_of_a_parameter`, `two_rows_of_a_block_swapped` (see "Unsolved") |

## Unsolved

One row per marked case or per group of them. A session adds a row when it marks a case and removes it when the mark
goes.

| Problem | Bodies | Cases | Taken by |
| --- | --- | --- | --- |
| Two copies at constants only, with no value at any row beside them: the mapping invents no parameter, so neither is a call of the other | 0 | comparison `two_taps_of_a_window` | open point 1 |
| One computation read through loops of another number or order: one value holds two sums in one loop, the other in two loops at two depths, so the loops do not go with one another in order (the Gated DeltaNet layers of the stored programs give such pairs) | 0 | comparison `operands_that_read_one_value` | no row: the audit (2b) did not take it |
| The box of a parameter is one run from the least to the greatest value the calls read: rows at a multiple and a few rows after each (the first three of every 64) give a box over every row between | not counted | forms `box_of_three_rows`, `box_of_three_rows_across_blocks`, `two_rows_read_alike_far_on` | the later phase (row 3); cut by 2b in `af9361d8d` (`boxed`) |
| A row read only as quotients is cut into digits, and not read as its quotient by the divisor the quotients share; a cut that stores such an operand stores it at every row, not once per quotient | not counted | forms `row_read_as_two_quotients`; pass test `test_cut_forks.py::test_a_cut_of_an_operand_read_at_a_divided_row_computes_the_kernel[8]`, `[2]` | the later phase (row 3); cut by 2b in `af9361d8d` |
| Arguments the roles and the buffers do not tell apart stand in the order the kernel states them, so two copies can give one parameter two offsets and the subroutine reads them the other way round | not counted | forms `two_rows_of_a_block_swapped`, comparison `two_rows_of_a_block_swapped` | the later phase (row 3); cut by 2b in `af9361d8d` (the tiebreaks of `by_role`) |
| A parameter left free by the equations is not pinned by the range of a parameter it moves (`8 * b + i == 19` with `i` below 8): a flat index whose row is read only beside its column is no call | not counted | forms `flat_index_one_site_writes_whole`, comparison `flat_index_beside_its_row_and_column` | the later phase (row 3); cut by 2b in `490f68ac3` (the pinning by range in `mapping.rs`) |
| A choice in an index gives no equation, so a window clamped at one token (its test an equality, its branches swapped) is no call of the window at any token | not counted | forms `window_at_one_token`, `window_over_another_history`, `two_taps_of_a_window_as_one_sum` (first body), comparison `window_at_one_token` | a later phase; cut by 2b in `490f68ac3` (the choice in `Solving::equate`) |

## The test sets

- **The forms set**, `tests/compiler/forms/`: 91 cases on main since #1638, 56 with a subroutine in the form; 92 with
  #1654; 96 with #1671, which adds three for the conditions on values over other buffers. It holds
  what the whole normal form gives. 17 cases carry the sentence "a value at one place is a call of the value at any
  place", so one search finds the decisions the old matcher made.
- **The comparison set**, `tests/compiler/numbering/`, since #1654: 25 cases; 26 with #1659, which adds
  `operands_that_read_one_value` and `signed_zeros` (a literal read by its bits: the suite found the proof taking `0.0`
  and `-0.0` as one) and drops `fold_on_another_step` (folds the rule never asks, whose decision the numbering's own
  test holds). Since #1659 a case is a body and what the rule's comparison says of some of its values:
  calls of one of them, with what each passes for its parameters, or no call of one another. The crate test
  `normalize::cases::the_comparison_cases_hold` replays it. #1671 adds a verdict asked as the rule groups its values,
  a buffer going with another (`over other buffers`), and the case `other_buffers_over_other_boxes`.

Both sets use the same marks: a header that ends in `xfail: <reason>` is a strict expected failure. The sessions keep
both sets, by the rules of "How an iteration goes".

## The work

| # | Work | Where | State |
| --- | --- | --- | --- |
| 0 | The subroutine decisions as forms cases | #1638 | on main |
| 1 | The numbering with arguments apart and its mapping; the comparison set; the rule's grouping and its match of a value at one place replaced by them, and the old matcher deleted | session `index-arguments`, branch `feature/comparison-constants-as-arguments`, #1654 | done: the old matcher is gone but for what the list under this table keeps; 7 forms cases marked |
| 2 | The mapping is solved from the accesses (see "Iteration 2"), and the numbering with arguments apart deleted | session `mapping-from-accesses`, branch `feature/subroutine-mapping-from-accesses`, #1659 | done: the reading by place and the mode are gone; the 7 forms marks of iteration 1 removed; the comparison set answered by the solve and the proof; lowering 7.7% slower than main (open point 9) |
| 2b | An agent audits the rule's code and the solver and cuts further; a cut may turn a decided case red, and each becomes a marked case with a row in "Unsolved" | session `subroutine-rule-cuts`, branch `feature/subroutine-rule-cuts`, #1665 | done: no site per value, the buffers paired by the solver, the shape and its conditions gone, the solver's equalities its own, pieces of the parameters, of the solver and of the rule cut; the conditions the shape held cut and brought back for the pass tests; the corpus's derived halves regenerated; 9 forms cases, 3 comparison verdicts and 2 parameters of a pass test marked; what stayed has its number or its test under "Measured" |
| 3 | A subroutine's parameters and a call's arguments come off the mapping, and the code that builds parameters to compare goes | later phase | 2b cut the pieces only decided cases held and left the rest; see "Later phase (row 3)" under this table for what stops it |
| 4 | One mode for the roll's step proof, the merge of copies and the rule | in part by #1659 | the rule reads no mode; the roll's integers apart and the plain numbering are left (open point 5) |
| 5 | A recurrence's state read inside its step | #1654 | done; since #1659 no number takes part, and the cones the proof compares hold no store |
| 6 | The stored files: restamp, record, refit | PR 14 of `subroutine-form.md` | the last PR of the stack |

**Later phase (row 3), a division by a constant as two unknowns of the solver.** The owner's proposal of 2026-12-21;
nothing of it is built or measured.

1. **The rule:** every division of a sum by a constant in an index gets a pair of unknowns of its own, the quotient `q`
   and the remainder `r`, with one equation, `sum == c * q + r`, and the range of `r`, `0..c`, whether or not the case
   ends up needing them. One set of simplifications then says what is a parameter (the owner's proposal; the four steps
   are a sketch, not checked):
   - a pair the equations give from another pair is written over that pair and goes: with `i = 2 * q + r`, `(i + 5) / 2`
     is `q + 2 + (r + 1) / 2`, and no second parameter appears;
   - a remainder that is divided again is cut again by the same rule, so divisors that nest give digits (`i / 2` beside
     `i / 4`);
   - a quotient and a remainder that every entry reads only together, as `c * q + r`, are one unknown again: a flat index
     of rows and columns is one parameter until something reads its row;
   - of two pairs that each give the other, divisors that do not nest, the pair of the smaller divisor stays and the
     other quotient is computed in the body from it, as forms `divisors_that_do_not_nest` decides (`X[(2 * a + b) / 3]`).

   A parameter of the subroutine is an unknown these leave. This is what the digits are today, built by hand in
   `normalize/arguments.rs`: a kernel that reads `X[k / 2] + X[k]` has the form `load X[p0]`, `load X[2 * p0 + p1]`,
   with `p0 = k / 2` and `p1 = k % 2`.
2. **What stops a plain swap:** with the digits replaced by each argument whole, the reviewed kernel "a ranged loop read
   at several places past its axis" (seed 8402370) reads `X[0] + X[p0]`, and `O15[2, 0]` is 1.1605 where it should be
   1.436; "a quotient beside the quotient of its low digit" fails the same way. The boxes, the ranges and the call rely
   on parameters that do not depend on one another, so those are rewritten together with the digits.
3. **What is still to settle:** the offset and the step of a parameter (each is moved so that its first reader has
   none, and tests and loop ranges move with it), and the time: `settled` and `levelled` are kept today for 12% to 2.3x
   of the lowering time, and nothing of this rule is built or timed.

**Iteration 2, the mapping solved from the accesses.**

1. **The question is one-way:** is B a call of A? The solver looks only for values of A's own parameters. It invents no
   parameter, so two copies at constants with no general copy beside them stay apart, and open point 1 is not touched.
2. **What it reads:** the accesses of the two values, each a buffer and its index expressions. A value has no store.
   The same solver may later give loop fusion its map between two nests from a store and a load; that is a thought, not
   checked, and not in this iteration.
3. **What it finds:** which access of A goes with which of B, the buffers with them, and a value for each parameter
   of A.
4. **How:** an affine index entry of A set equal to the entry of B is a linear equation over integers with known
   ranges, so `8 * b + i = 19` with `i` below 8 has one answer. An entry that is not affine gives no equation and is
   left out. The integer polyhedron code is where such answers come from today.
5. **Then the proof as now,** and the box check stays.
6. **Which pairs it is asked about** is the cost question: the numbering with arguments apart for pairs of one shape,
   and a coarser key, such as the buffers read, for folded pairs. A solve is cheap and a proof is a normalization, so
   the iteration counts solves and proofs on the stored programs and compares the lowering time with iteration 1.
   Decided by the owner: one key, the buffers read, with no number; the type and the loops' extents joined it as the
   measurements asked, and the cost is open point 9.
7. **It must not** try every value of a parameter's range, or use any limit on a size, a cost or a count: a limit
   would let a size decide the form, which AGENTS.md rules out.
8. **It replaces** the reading by place that iteration 1 added in `Site::call`, where it covers it, so one way of
   getting a mapping is left. Whether the numbering with arguments apart is then still needed as more than a prefilter
   goes to row 4.
9. **It leaves marked** a copy where folding removed every access that carries the parameter.
10. **It reports** the marks it removes (the four folded forms cases, the three on a sum of digits, the comparison cases
    with them); whether the six Gated DeltaNet chunk kernels of the RTX 5090 golden (programs 101, 102, 154, 155, 426,
    427) get their per-token query path as calls; the cost; and the line balance. Its session sets the list of names
    that must be gone before it starts.

The names iteration 2 sets to be gone, checked with grep when it finishes: in `normalize/outline.rs` the field
`Site::places` and the reading by place in `Site::call` (the loop that took each parameter from the place the other
value passes it at); in `numbering/block.rs` `arguments_in`, which built those places. With the owner's question of
2026-12-21, the mode itself: `Parameters` with `Parameters::Arguments`, `argument_of`, `Numbering::arguments`, the
`ARGUMENT` mark, `Context::summed` and `Context::folded` of the numbering, the replay's own mapping `calls` and `Calls`
(the replay moves to `normalize/cases.rs`), and `InPlace::is_state`, which only the mode's key read.

Iteration 1 is row 1. What went, checked with grep: in `normalize/outline.rs` the match `placed_at` with `solved`,
`taken_apart`, `quotient`, `joined`, `bounds`, `Site::tests` and `Site::readings`; in `normalize/repeated.rs` the
prefilter `sketches` and the grouping through `by_subroutine`; `Parameter::step`. What stays, and who takes it: `Way`,
the values read one way (`placed_at` refused a symbolic extent, and so does `Site::call`), row 3; `arguments.rs`,
`by_role` and `parameters_of`, which build a subroutine's parameters and calls, row 3 and open point 3; `within`, the
box check, which no row takes yet: without it a call past the rows of the general value widens the box over rows no
value reads, and a cut that stores the subroutine over its box reads them (forms case `call_past_the_rows_read`). Each
later iteration sets its own list before it starts.

## Checks every PR reports

- Marks removed, marks added, and the row of "Unsolved" for each added one. No unmarked case of either set is red.
- Over the bodies of the crate's tests and the forms cases: on how many the rule names the same values as main, and for
  every other body the case that holds the difference.
- Stored kernels whose form changes, of the 596 the 506 stored programs give, by card and model. None may be not final.
- Time to lower the 506 stored programs, against main measured the same day.
- Lines added and removed under `emmy/` and the crates, outside tests. The two together do not grow, and an iteration
  that deletes a matcher shrinks them.
- What a second reader found, who knows the rules of this file and not the code.

## What it costs

- **Kernels are re-keyed.** A folded copy is the first steps of a causal convolution, which the Gated DeltaNet models
  trace, and every card's golden holds such kernels. Where the copy is no longer a call, the kernel's form changes and
  spells the window once more per folded step. Its measurements stop counting until a card measures it again. The count
  is not known; iteration 1 reports it.
- **No golden or candidate file is touched before the last PR of the stack,** as `subroutine-form.md` rules. The tests
  that hold those files are on the list of expected failures already. A PR that re-keys a kernel moves the tune DB's
  version and regenerates the realization corpus.
- **"Nothing is spelled twice" loses where a pair is unsolved.** Each row of "Unsolved" is such a loss, kept in view
  here until an iteration takes it.

## Other work in the same code

- #1645, branch `feature/subroutine-rule-normalizes-once`: the cost of the rule on main, in `normalize/subroutines.rs`
  and `normalize/nests.rs`. Whoever lands second merges main.
- The one-path stack of `dissolve-sibling-merge.md` changes forms the rule reads. Its known fault "a value the
  subroutine rule decides on too early" is in the rule's code and waits there.

## Who does what

Each iteration is a session of its own, Opus, with a worktree and a branch. It builds the PR, finalizes it and reports.
The orchestrator is the session that started them. It writes the briefs, reads the diffs, checks a report against the
branch before passing it on, and reports the unsolved cases to the user after each iteration. The user merges.

The dev box takes small runs only: a named test, under two minutes. The suite, the form gates and every Python test of
a changed crate run on berserk, with no rented host. The user, 2026-12-10: "Use berserk for full suite".

## Where the notes are

On the dev box, in the orchestrator's notes folder, which every session it starts can read:
`~/.config/Claude/side-session-notes/local_fb4e7bdc-ee15-459f-8ce0-ebb6b9ca2600/`.

- `subroutines-from-numbering.md`: the first prototype's result.
- `comparison-constants-as-arguments.md`: the second prototype's result and its tools.
- `subroutine-form-cases.md`: how the forms cases were moved.

The second prototype's logs and scripts are under `/fast/dikobraz/scratch/emmy-comparison-constants/`, which is scratch
and may be cleaned.

## Risks

- **The check for open points 1 and 2 may need what the old code does.** If telling a general value from a tie between
  arguments takes the reading of digits that builds parameters today, iteration 1 deletes less than hoped. It then
  marks the cases and the question goes to the user.
- **Operands of one number may have no cheap pairing.** The numbering's search over orders already stops at 7!.
- **The count of stored kernels that change may be large.** It decides how much the last PR of the stack records again.
- **Three modes of one numbering** is the opposite of what the plan is for. Row 4 has to end with fewer.
