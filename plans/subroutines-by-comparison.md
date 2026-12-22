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
6. **A special case an iteration would need is brought to the owner with its kernel, and no iteration writes it:** a
   branch for one shape of index, a tiebreak by a name, an order or a size, a limit on a count, a second path beside
   the rule. The session stops that piece, reduces the kernel to the smallest Loop IR that shows it, and says what the
   rule gives and what is wanted.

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
   parameters are built today. The answer decides how much of the code that builds parameters goes. Since row 3 a
   digit is a name the solver's pair makes of a division; what reads the digits together, moves their offset and
   orders them is still the rule's own.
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
   0 to 2, which is exact (2 bodies of `sums::tests::a_body_that_reads_a_row_twice_is_final_after_one_reading`).
   Decided with #1676: the finest parameter of an argument is sought whole, so the second is a call of the first,
   over the rows the two read between them (the owner, asked whether the solver should match spans: "Yes,
   prototype").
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
10. **Decided, row 3c: a coordinate read by divisors that do not nest.** The solver stays affine, an expression it
    cannot write as a sum is a parameter of its own, and a later step eliminates a parameter that is a function of the
    others, the functions taken from what the calls pass. See "Row 3c" in "The work".
11. **Two gaps of one width in a box's remainders** (row 3). The owner decided the widest gap; of two as wide, the
    start that is the least remainder is taken, which is the orchestrator's reading. The kernel is under "Row 3".
12. **Decided: what the choice in an index costs** (row 3). The owner, asked "Accept about 2% slower lowering in PR
    1668 until the cheaper proof lands?": "Yes, accept". The choice rule stays in #1668. See "Measured" for the
    times, and "Row 3b" for what the proof by numbers does and does not give back.
13. **Decided: a box may hold cells no call is at, and the cut masks them** (row 3). The owner, 2026-12-22, asked in
    the session `subroutine-other-buffers` "May a subroutine's box hold cells that no call reads?": "I think yes, we
    can do masking", and, offered a small step first or the mask at once: "Go straight to the mask". PR 1676, stacked
    on #1668, builds it: the cut stores a subroutine at the cells the kernel's calls read. #1668 has no mask, so it
    still splits a box only where it reaches no further than the values read, and its case stays marked; PR 1676
    takes that condition out and unmarks the case. See "Row 3" in "The work".
14. **What the three conditions on values over other buffers are for** (#1671 on main `9b427921a`, each switched
    off alone; the last rows of "What stayed" say what holds each). The rule groups its values once, asks which groups
    are repeated work, and makes the subroutines last, each buffer going with itself. A group the making refuses
    sends nothing back. Each condition keeps the grouping from promising one subroutine where the making gives two
    names, or none:
    - **The state: open.** With row 3b the shortcut and its key are gone, and the condition is all that keeps the
      steps of two recurrences apart: open point 18. As it stood before row 3b:
      the solver answers right without it: it pairs the buffers one to one. The read-one-way
      shortcut does not ask the solver, and its key leaves every buffer unnamed, so `A * S + B` and `A * S + S` are
      read one way. No condition stops the same key where no state is read: the sum of `X[i, k] * X[j, k]` beside
      the sum of `X[i, k] * Y[j, k]` is read as a reduction over two weights, and main makes two subroutines of two
      names, each called once. Eight kernels of the pass tests and the realization corpus hold such a pair, each a
      state update that folds `k * k` beside `k * v`. The shortcut stays for its time (see "Measured", #1676).
      Proposed, not built: a hit of the shortcut over other buffers asks the solver for the pairing of the buffers,
      or the key spells each buffer so that one read twice is not two. Which form the pair of sums takes, no
      subroutine or one bound to `[X, X]` and `[X, Y]`, is the owner's.
    - **One box: decided, it stays.** With the cut's mask (open point 13) the condition could go, and #1676 tried it:
      the values of every set of buffers got one box. The smaller set then gets the larger box: RoPE's q and k
      projections (32 and 16 columns) became one subroutine over 32, the k workspace doubled and its piece computed
      32 columns. The owner: "Yes, revert it and keep one box per set of buffers". Putting the two in one kernel is
      the cut's choice already: cut together, their pieces are one kernel, each of its own size.
    - **The copies of each set of buffers asked apart.** No part of the comparison: it says which values count
      together as repeated work.

    With no pairing of buffers at all, forms `gate_over_two_weights`, `one_content_over_other_buffers` and
    `one_reduction_over_two_weights`, one crate test and two corpus cases at `realized` are red, and no pass test.
    The seams of the three cases keep their names: the cut makes every reduction a subroutine itself.

15. **The box check and the mask** (row 3b, PR 1685). Three decided forms ask three things of one rule.
    `box_of_three_rows_across_blocks` wants a box that holds cells no call is at, which the cut masks (open point 13).
    `call_past_the_rows_read` and `flat_index_of_no_whole_rows` want no such box (`within`). On main the first came from
    the read-one-way path, which asked no box check, and the other two from the solver's path, which asks it. With one
    path the rule built is: values of one number that are calls of one another join with no box check, and a call of a
    more general value is checked. That keeps the first two and turns `flat_index_of_no_whole_rows`: the value over rows
    and columns and the flat one are calls of one another, so the form is the 4 by 8 box, which holds one cell no call
    is at, where the decided form is the flat 31 cells. The case is red and not marked. The choices: no box check at
    all, since the cut masks (then `call_past_the_rows_read` is one subroutine over rows 0 to 10 as well, and `within`,
    `reached` and about 60 lines go); the check on every join (then `box_of_three_rows_across_blocks` is two rows a
    block and one value left out); or the rule built.

    **Decided, and held.** The owner was asked "Drop the box check entirely, now that the cut masks unread cells?" and
    answered "Yes, drop it". The deletion is 54 lines of the crate, written and not committed, because the mask does
    not cover the case he was shown. The mask (`read_cells`) is exact where each argument of a call is a multiple of
    one coordinate and a number; any other argument is held to its integer range. The flat call of
    `flat_index_of_no_whole_rows` passes `(a1 / 8, a1 % 8)` with `a1` in 0..31. The ranges are 0..3 and 0..7, the whole
    box, so the piece gets no mask and stores cell (3, 7): it loads row 31 of `A`, a buffer of 31 rows. The head of PR
    1685 has this already, since the rule built gives that box. Each kernel below was formed with the check deleted and
    its subroutine stored as the cut stores it, the cells the piece loads held against the cells the kernel loads:

    | Kernel | With no box check | The cut's piece |
    | --- | --- | --- |
    | forms `flat_index_of_no_whole_rows` | the 4 by 8 box, as at the head | no mask: loads row 31 of 31 |
    | forms `call_past_the_rows_read` | one subroutine `(p0 in 0..4, p1 in 0..11)`, called at `(0, 10)` | mask exact |
    | forms `part_of_another_group` | one subroutine `(p0 in 0..4, p1 in 0..12, p2 in 0..3)` | mask exact |
    | forms `box_of_three_rows_across_blocks` | as it is | mask exact |
    | crate test `a_term_another_statement_reads_stays_a_term` | rows 0, 1 and 5 are one subroutine over 2 by 2 | mask exact |

    The second reader is the kernel that keeps a value (`kept_kernel`): it stores the value over its whole box with no
    mask. A value of a step called at rows 0, 1 and 5 of each block of six is stored at all six, and the kept kernel
    loads rows 2, 3 and 4, which no call reads. Today those lie between rows that are read; with no box check nothing
    holds them there. The other readers are safe: a workspace has the size of the box and a masked cell holds a copy;
    the Tile lift and the host runner read the kernel written out, each call at its arguments; a recurrence's piece
    stores its whole box, which comes from the merge of copies and its own check, not from this one.

    The stored kernels do not show it: with the check deleted the 263 kernels of the realization corpus and the 26
    heaviest stored kernels form as at the head (the 26 in 186.2 s for 191.9 s, on a loaded box). Of the corpus
    kernels' 441 subroutines over a static box, 376 pieces compute only cells a call is at, none computes another, and
    65 are too large to count this way. Three forms and one crate test move (the table); `part_of_another_group` says
    "another computation, and the two stay apart", which the box check alone held.

    What it needs before the deletion lands: a mask that is exact for a quotient and a remainder of one coordinate,
    the kept kernel under the mask, and the owner's word that `part_of_another_group` joins. Decided: asked "Make the
    mask exact for quotients first, as a small phase, then drop the box check?", the owner answered "Yes, mask first".
    That phase is another session's, on `feature/cut-mask-for-quotients`, Python only. The deletion stays written and
    not committed until it is merged; then main is merged in here and the deletion lands, the cases it moves listed.
    Until then the head of PR 1685 is known wrong for this one case, and its body says so at the top. Tried on the host
    with the deletion applied: the three forms cases are all that moves among the pass tests, the corpus and the forms
    set (under "Measured").

    **Written, tried, and taken out again: it lands after the clamp.** With the mask in main (#1697, `36516e667`) the
    deletion was committed on the branch and not pushed: `within`, `reached` and the range helper they alone read,
    58 lines, with `call_past_the_rows_read`, `part_of_another_group` and the crate test
    `a_term_another_statement_reads_stays_a_term` re-decided. On the host the pass tests, the corpus and the forms set
    held it. Then a gap showed. The mask is exact where the arguments of a call read each loop as one number in
    digits; where two arguments read one loop it takes every pair of what each is at. With no box check the rule
    gives such a call and its box:

    ```
    for i in 0..2:
      for j in 0..2:
        s = the sum over k of A[i - j + 1, k] * B[i, k] * C[j, k]     # rows 0 to 2 of A
    for m in 0..4:
      t = the sum over k of A[1, k] * B[m, k] * C[m, k]               # s at (m, m)
    ```

    One subroutine `(p0 in 0..4, p1 in 0..4)` reading `A[p1 - p0 + 1]`, called at `(m, m)` and at `(j, i)`: through
    the cut pass the kernel loads rows 0 to 2 of `A` and the piece rows -2 to 4. With the box check both sums stay in
    the kernel. Shown this and asked "Clamp a stored piece's loads to their buffers, as a small phase, and keep the
    box check until then?", the owner answered "Yes, clamp". So the order is: the clamp, Python in the cut pass, in a
    PR of its own; then a small PR with the deletion, the patch kept as it was written, with those two forms cases
    and the crate test re-decided then. In PR 1685 the box check stays.

    `flat_index_of_no_whole_rows` is re-decided in PR 1685 all the same: the rule built gives its 4 by 8 box with the
    check or without, the owner decided that a box may hold a cell no call is at, and since #1697 the mask is exact
    for that call: the piece loads rows 0 to 30.

    **Which joins ask the box check on PR 1685, and the kernel that waits for the clamp.** A value joins the value
    called without the check where the two are of one class: values of one number that are calls of one another, each
    the other at a place. Every other join asks it: a value of another number, or of the same number that is a call
    one way alone. Main's joins without the check were the values read one way, each the other at its parameters and
    a number; the class is wider, since a place may mix the parameters. There the mask is not exact, and the box may
    hold a cell whose loads leave a buffer:

    ```
    for i in 0..4:
      for j in 0..4:
        s = the sum over k of X[i + j, k] * Y[j, k] * Z[i + 1, k]         # rows 1 to 4 of Z
    for u in 0..2:
      for v in 0..2:
        t = the sum over k of X[u, k] * Y[v, k] * Z[u - v + 1, k]         # rows 0 to 2 of Z: s at (u - v, v)
    ```

    On PR 1685, the box check in: one subroutine `(p0 in 0..7, p1 in 0..4)` reading `X[p0]`, `Y[-p1 + 3]` and `Z[p0 +
    p1 - 2]`, called at `(u, -v + 3)` and at `(i + j, -j + 3)`, where `j` stands in two arguments. Through the cut
    pass the kernel loads rows 0 to 4 of `Z` and the piece rows -2 to 7. Main gives the product of `X` and `Y` alone
    as the subroutine, and nothing leaves a buffer. So PR 1685 waits for the clamp. The other way, tried and not
    built: the check on every join, one condition less. Then this kernel takes main's form and
    `flat_index_of_no_whole_rows` its form on main, with no re-decision, and `box_of_three_rows_across_blocks` loses
    its box (two rows a block, the third left in the kernel) until the deletion lands. A ranged loop and a stepped
    loop through a division were not tried on such a join.
16. **The pieces that decide a form** (row 3b). Each was switched off alone on PR 1685, and each changes a decided form,
    so each stays until the owner says which form holds. The digits read together as one parameter (`runs`): forms
    `half_of_a_row_beside_the_row` is one parameter over 32 rows, and without the grouping `(p0 in 0..5, p1 in 0..8)`
    reading `A[8 * p0 + p1 - 4]`, a box of 40 rows for 32; forms `two_rows_read_alike_far_on` and the crate test
    `roll::tests::a_step_whose_reads_are_alike_moves_each_to_the_one_it_was_checked_against` change too. The direction
    of a parameter that a test reads first (`level`): forms `test_that_sometimes_holds` and two comparison verdicts,
    whose parameter then runs the other way. An equality at an end read as a bound (`levelled`): forms
    `test_that_sometimes_holds`, and `random::a_kernel_and_its_normal_form_give_one_answer`, where a form is then not
    its own normal form. The order of the parameters by their roles (`by_role`) and an expression with no affine form
    read as a coordinate (`Reading::closed`) were not touched.

    **Decided: all three stay in PR 1685.** On the two that read a test the owner proposed a rule himself: "Maybe we
    just introduce a normalization such that expressions are always of the form EXPR < 0 or EXPR > 0 ?" It becomes a
    rule of the normal form of the operations: every integer test is a difference against zero with its leading term
    positive, an equality at an end of the range is its bound, and float comparisons are untouched. Asked "Make it a
    rule of the normal form, in a phase of its own, and accept the re-keyed kernels?", he answered "Yes, own phase".
    That phase is another session's (branch `feature/normal-form-of-tests`); it keeps out of the files of the
    subroutine rule until PR 1685 is merged, and deletes `levelled` and the direction of a parameter afterwards. `runs`
    stays: it is one of the simplifications of his own rule for a quotient and a remainder, and he did not ask for it to
    go.
17. **The order of a subroutine's parameters** (row 3b, measured on PR 1685, not built). The roles (`by_role`) order
    them: one more numbering per argument, kept per number, 6.6 s of the heaviest kernel's 25 s. The number the roles
    are kept by reads the arguments in an order of its own. With that order and no roles the heaviest kernel keeps its
    54 subroutines and 607 lines, the crate's 602 tests pass, every form is its own normal form, and six forms cases
    are the same subroutines and calls with the parameters in another order (`clamped_group_given_by_head_and_row`,
    `clamp_of_a_quotient`, `part_of_a_parameter`, `two_columns_of_a_pair`, `two_rows_of_a_block_swapped`,
    `value_read_at_a_quotient`). `part_of_a_parameter` is `s(p0 in 0..3, p1 in 0..4, p2 in 0..6)` reading `X[6 * p1 +
    p2, p0] * W[p0, p1]`, where the roles give `s(p0 in 0..4, p1 in 0..6, p2 in 0..3)` reading `X[6 * p0 + p1, p2] *
    W[p2, p0]`. It buys time more than lines: `by_role` and the kept roles go, about 30 lines, and reading the order off
    the number comes, about 15. Every kernel with a subroutine of two parameters or more is re-keyed. One gap: inside
    one index the number orders two arguments as the cone states them, so 6 of 16,496 calls fall from the numbers to
    the normal form; the multiple of each would have to order them.

    **Decided: a phase of its own, after PR 1685 is merged.** Asked "Order parameters by the value number and drop the
    roles, as its own phase?", the owner answered "Yes, own phase". What that session starts from:

    - **Where the number's order comes from.** A value's arguments are named `_q0`, `_q1` and on in the order the
      statements of its cone first read them. The value is numbered over them as loops, every buffer unnamed
      (`value_in`), and its number keeps its parameters in the order its key first reads them: the entries of a
      load's index in their order, the operands of an operation that does not commute in theirs, and the operands of
      one that commutes, or the terms of a sum, in the order of what they compute (`by_content`). The order of the
      arguments is the order those parameters first read them.
    - **It follows the order of the statements in two places.** Two operands of a commutative operation, or two terms
      of a sum, that compute one thing but for the argument each reads are ordered by their parameters, and a
      parameter spells an argument by its binding depth, which is its place in the order the statements first read
      the arguments: `X[_q0, k] * X[_q1, k]`, and with the buffers unnamed `A[_q0, k] * B[_q1, k]` as well. The roles
      tell such a pair apart where anything else in the value reads the two arguments unlike; where nothing does, they
      tie and the stated order decides under the roles too. And inside one index the multiples of two arguments stand
      by binding depth. No name decides: every buffer is unnamed. This is read off the code and agrees with the
      counts below; the calls were not traced one by one.
    - **What it costs today.** On the heaviest kernel, a loaded box: 19.3 s under the number's order against 27.0 s
      under the roles, and 71 calls for the old proof against 70. With a constant of an index as an argument (open
      point 19) a value has more arguments and more such ties: on the 26 kernels 959 calls need the old proof under the
      number's order against 18 under the roles.
    - **Buffers named do not help.** With the order read off the number that names its buffers, the heaviest kernel
      has the same 71 calls, and 14 forms cases change, values over other buffers among them (`gate_over_two_weights`,
      `one_reduction_over_two_weights`): a name would then decide.
    - **The forms that change their order:** the six named above, each the same subroutines and calls.

    The phase must end with an order that reads the computation alone: two operands that tie but for their arguments
    have to be told apart by what the rest of the value reads of each argument, in the one numbering.
18. **A step shared between two recurrences** (row 3b; deleted on PR 1685 in `55039dc4c`, then put back). The
    condition that a recurrence's state goes with no other buffer (`is_state`) is the last thing that keeps the steps
    of two recurrences apart. Without it the two chains of Sinkhorn (corpus case
    `reduce/sinkhorn-two-chains-sm70.json`, kernel 0 of its nine) share their step. Main, and the rule with the
    condition, write the step into both recurrences:

    ```
    sub s_46071b92d547(p0 in 0..2, p1 in 0..4, p2 in 0..4) -> v4 seed s_199518c67d61[x]:
      for a0 in 0..4:
        v0 = recur(p0 - 1, p1, a0)
        acc0 <- add(acc0, v0) over a0
      v1 = acc0 + 9.999999974752427e-07
      v2 = reciprocal(v1)
      v3 = recur(p0 - 1, p1, p2)
      v4 = v2 * v3
    sub s_d51be329868c(p0 in 0..2, p1 in 0..4, p2 in 0..4) -> v4 seed s_1bb3dbbd1ff6[x]:
      ... the same six lines
    ```

    Without the condition the step is one subroutine, and each recurrence is one call of it:

    ```
    sub s_6deebc880357(p0 in 0..4, p1 in 0..4, p2 in 0..2) -> v4:
      ... the six lines, reading recur(p2 - 1, p1, a0) and recur(p2 - 1, p1, p0)
    sub s_2b9c07a570ee(p0 in 0..2, p1 in 0..4, p2 in 0..4) -> v0 seed s_199518c67d61[x]:
      v0 = call s_6deebc880357[](p2, p1, p0)
    sub s_307e95d1cf9e(p0 in 0..2, p1 in 0..4, p2 in 0..4) -> v0 seed s_e1a0a9b3f621[x]:
      v0 = call s_6deebc880357[](p2, p1, p0)
    ```

    The shared step has no seed: it reads the state of whichever recurrence calls it, and its call names no buffer. No
    stored kernel has had that shape. The form is 36 lines for 40. Checked with the crate alone: written out it is the
    kernel it was, with the same exact identity, it is its own normal form, and it reads back from its text. CI on
    `29788b005`, without the condition: no pass test is red, so `test_kept_value.py` no longer needs the condition,
    and that one corpus case is stale. Nothing downstream has run on the shape. Before the deletion can land: the
    owner's decision that a step may be shared between recurrences; the regen of that corpus case on a host, with
    whether its pinned cut (`PLACE@s_e769815e9d2c=cut`) still lands; and a run that shows the Tile lift and the host
    runner compute the same numbers on the new shape. The deletion is 14 lines of the crate.

    **Decided: shared through a buffer, in a phase of its own.** Shown the two chains, the form that came out without
    the condition (a step that reads the state of whoever calls it) and the general form (the step takes the state as
    a bound buffer, `step[S]`, each recurrence calling `step` bound to its own state), and asked "Leave a recurrence's
    step unshared and close this point?", the owner chose the other option: "Share via a buffer". A session of its own
    (branch `feature/recurrence-step-shared`) does the design first and builds after PR 1685 is merged, and adds its
    design under this point. In PR 1685 the condition on a recurrence's state stays as it is.
19. **The calls only the normal form proves** (row 3b, counted on PR 1685; nothing deleted). On the 26 heaviest stored
    kernels the numbers prove 143,674 calls and the normal form 274: 0.2%. What serves those alone is the pairing of
    accesses with its search (`mappings`, `Solving::search`, the loops of the two values), the proof by the normal form
    of the two kernels in `Site::call`, and the refusal by class: 132 lines of the crate outside tests, counted by
    deleting them (`mapping.rs` 98, `outline.rs` 34). The solver stays either way: the numbers ask it where the
    arguments agree. Of the 274 calls, 258 are a value at a constant where the value called holds a parameter. The
    smallest kernel is forms `value_at_one_row`, which holds the decision:

    ```
    for i in 0..8:
      for j in 0..8:
        s = the sum over k of X[i, k] * Y[j, k]
        t = the sum over k of X[7, k] * Y[j, k]
        out[i, j] = s - t
    ```

    The rule gives one subroutine over the two rows, called at `(i, j)` and at `(7, j)`. The numbers do not see it: `t`
    has one argument where `s` has two. The other 16 calls have as many arguments and are not sorted further; among the
    decided forms a window at one token is the same kind, with the value folded at the constant. Without the normal
    form `t` is no call of `s`: 12 decided forms turn (`value_at_one_row`, `value_at_rows_of_one_number`,
    `value_at_the_row_after_the_last`, `value_of_one_row_at_one_row`, `value_of_a_step_read_beside_it`,
    `window_at_one_token`, `window_over_another_history`, `two_taps_of_a_window_as_one_sum`, `part_of_a_parameter`,
    `two_rows_of_a_block_swapped`, `test_that_sometimes_holds`, `sum_in_a_step_and_sum_with_its_state`), and the
    heaviest kernel is 629 lines for 607, with 56 subroutines for 54. Its proofs are 0.2 s of its 25 s. The choices:
    keep the proof, as built; give up the decision that a value at one place is a call of the value at any place, and
    delete the 132 lines; or make each constant of an index an argument, so that the numbers prove these too, which
    is the numbering with arguments apart in another place and makes a parameter of every constant an index holds.

    **Tried: a constant entry of an index as an argument.** Asked "Make a constant in an index an open argument, so the
    old proof can go?", the owner answered "Yes, try it". Built locally and not committed: a number that is an entry of
    a load's index is an argument of the value, like any expression of the coordinates outside it, so `X[7, k]` has the
    number of `X[i, k]` and the solver gives `i = 7`. It is 9 lines and one numbering, and the called value must hold a
    parameter there, since a constant solves for none. The old proof cannot go for it. On the 26 kernels, a loaded box:

    | | The head | Constants, the roles' order | Constants, the number's order |
    | --- | --- | --- | --- |
    | Calls the old proof proves | 274 | 18 | 959 |
    | The 26 kernels formed | 191.9 s | 252.5 s | 150.0 s |
    | A chain of 100 loads at constant rows | 0.46 s | 3.75 s | 0.68 s |
    | Stored kernels of the 26 whose form changes | | 22 | 26 |

    Each constant is one more argument, and the roles take one numbering an argument. Under the roles the kernels form
    a third slower, and the crate test of a chain of 300 such loads
    (`a_chain_of_products_from_zero_is_zero_at_any_length`) overflows its stack; it does so under the number's order
    too, in a debug build. Main pays the same today for a chain read at an offset of an outside coordinate, `X[i + k,
    j]` over 100 `k`: 6.5 s, and 300 do not end in two minutes. The order the number reads its arguments in (open point
    17) costs nothing an argument, and then 959 calls need the old proof: two values of one computation name their
    arguments in two orders, and their numbers differ.

    What the old proof still proves under the roles, on the 26 kernels: 16 calls where two arguments of one role are
    stated in another order (12 are RoPE's sine and cosine products, `cos * q[a] + sin * q[b]` beside `cos * q[b'] +
    sin * q[a']`), and 2 where a test holds at every cell of the place, so the value there has no select (`exp(H[63, j]
    - H[r, j])` as a call of `r < c ? exp(H[c, j] - H[r, j]) : 0`). With the old proof off as well, four decided forms
    hold by numbers that did not (`value_at_one_row`, `value_at_the_row_after_the_last`, `value_of_one_row_at_one_row`,
    `part_of_a_parameter`) and eight still turn: `value_at_rows_of_one_number` (two arguments that are one coordinate),
    `window_at_one_token`, `window_over_another_history` and `two_taps_of_a_window_as_one_sum` (an integer beside the
    value's own loop, zero included), `two_rows_of_a_block_swapped`, `test_that_sometimes_holds`,
    `sum_in_a_step_and_sum_with_its_state` and `value_of_a_step_read_beside_it`; the kinds in brackets are read off the
    bodies, not measured. `one_content_over_other_buffers` gets two parameters in the other order.

    Both changes wait for one thing: an order of a value's arguments that is the same for two values of one
    computation and costs one numbering, not one an argument. The roles are the first and not the second; the
    number's order is the second and not the first.
20. **A form main decided that this branch settles elsewhere** (row 3b; forms `subroutine_settled_on_a_second_pass`,
    added on main by #1694, red and not marked). The case holds main's second pass as the form. Its body node is
    marked on main and stays so here: the first pass is the same on both and is not final. Its form node is red
    here: formed again, the stated form is not itself. Main's form has two subroutines that share nothing:

    ```
    sub s_a44de7c2c77b(p0 in 0..3) -> acc0:
      for a0 in 0..p0 of 2:
        for a1 in 0..2 * p0 - a0 - 2 of 2:
          for a2 in 0..a1 - p0 + 3 of 2:
            acc2 <- add(acc2, in0) over a2
          acc1 <- add(acc1, acc2) over a1
        acc0 <- add(acc0, acc1) over a0
    sub s_a8161cbe3ea4(p0 in 0..2, p1 in 0..3) -> acc0:
      for a0 in 0..p0 + p1 - 1 of 2:
        for a1 in 0..p0 - a0 + 1 of 2:
          acc1 <- add(acc1, in0) over a1
        acc0 <- add(acc0, acc1) over a0
    ```

    This branch gives, from the body's second pass and from main's form alike, a form that formed again is itself:

    ```
    sub s_0d221eff6085(p0 in 0..4, p1 in 0..3) -> acc0:
      for a0 in 0..p0 + p1 - 3 of 2:
        for a1 in 0..a0 - p1 + 3 of 2:
          acc1 <- add(acc1, in0) over a1
        acc0 <- add(acc0, acc1) over a0
    sub s_9aaa7213b551(p0 in 0..3) -> acc0:
      for a0 in 0..p0 of 2:
        v0 = call s_0d221eff6085[X](a0 + 2, p0)
        acc0 <- add(acc0, v0) over a0
    ```

    The inner sum of the first subroutine is a call of the second, which the numbers prove; the kernel calls the
    second at `(-a1 + 3, a0)`. Run on the host runner, the form stores what the body stores. Its first parameter is
    over 0..4 where the calls pass 2 and 3, which was not traced. It is so with the box check and without. The
    choices: re-decide the case to this form; or say which of the two values may not be a call of the other.
21. **The kernels #1694 marks for the subroutine rule, on PR 1685.** Main holds each kernel it gets wrong to a marked
    case (`tests/compiler/ir/stmt/implementation/settles/`, and two forms cases). What follows is read off the first
    and the second form of each on this branch; the code was not traced for the last four.

    - **Two no longer fail, and their marks are off:** `divide_by_zero_dividing_a_coefficient` and
      `divide_by_zero_dividing_the_constant`. A parameter over a loop of no trip has an empty range. With no other
      name sought the solver read it as a remainder by a multiple of 0 and divided by it (`mapping::pair`). On this
      branch the two kernels did not reach that step, but the step was open: a solver test reached it. Closed where
      the rule states it, a remainder is by a multiple above zero, and held by that test. The form of each is final
      and stores what the body stores. The test's helper gave a shape only to a buffer some loop reads; it now gives
      every buffer the body loads one.
    - **One cannot run as written:** `subroutine_parameters_in_spelling_order`. Its form is final here, but the body
      loads `X` at one index and at two, so no array is its input. Its mark stays; the case needs another body.
    - `sum_of_a_choice_that_never_holds`: the sum is made a subroutine from the kernel as written out, and only the
      subroutine's own simplification, under its parameters' ranges, folds the choice away and leaves 0.0; nothing asks
      again whether what is left is work. The rule that would make the first form final: a value whose subroutine
      folds to a number is that number at its place. A phase of its own, small.
    - `subroutine_box_one_too_wide`: the box of a parameter is the hull of what the calls pass, read off the range
      the simplifier holds for the loop as the body spells it (`k6` in `i2 / 1..2`), one wider than the same loop
      spelled from zero gives. The rule: a parameter's box is the values its calls pass, whatever the spelling of the
      loop. A phase of its own, with the next.
    - `subroutine_range_under_its_box`: the box holds 0 where the calls pass 1 and 2. The first pass simplifies the
      subroutine's range under the box and keeps `maximum(0, p0 - 1)`; the second simplifies it under what the call
      passes and drops it. The rule is the one above: with the box exact both passes read one range.
    - forms `padded_product_read_twice`: the product is read in the seed, inside the step's sum and beside that sum.
      Here the seed's is one subroutine, the one inside the sum another, called at `p0 + 1`, and the one beside the
      sum is written out; the form is final. Inside the sum one row's own sum stands outside the loop and the other's
      inside it, so the three are not asked as one value. The rule: a value is asked with every part it reads, where
      placement left it or not. A phase of its own, near the one on a recurrence's step (open point 18).

    None of the four is the order of the parameters.

The check the first iteration builds for points 1 and 2 is a proposal, not a decision: the values of one number are one
subroutine only where one of them is the general value and every other one is a call of it. The places give what each
value passes, so nothing is solved for: substitute, simplify, compare.

### Open point 18, as built: the step of two recurrences is one value of a step (PR 1695)

Session `recurrence-step-shared`, 2026-12-22, branch `feature/recurrence-step-shared`, stacked on PR 1685. The notes
file `recurrence-step-shared.md` has the kernels and the tools.

**On whose word.** The owner, asked by the orchestrating session "Leave a recurrence's step unshared and close this
point?", chose "Share via a buffer". Shown the design in this session and asked "Bind a state read outside its step
the same way, as one subroutine bound to each state?", he answered "Yes, full form"; the other answer offered was
"Step only". The full form was built on an estimate of 150 lines and cost 477 added and 149 deleted in the crate
outside its tests. Shown that, and that the step alone needs about 10, and asked "Keep the full form at 328 lines
net, or rebuild as the step only at about 10?", he answered "Step only". The build started before PR 1685 merged, on
top of its branch: that was this session's call, not his.

**What is built.** The condition that a state pairs with no other buffer is narrowed, not deleted: the state of a
recurrence goes with another buffer in a value of its own step, and nowhere else. A value of a step is the one thing
in the IR that takes a state from its call, so the rule asks for nothing the IR cannot write. The predicate that says
whether a buffer goes with another takes the value that reads it too (`by_value`, `Site::call`). The crate outside
its tests: 24 lines added and 19 deleted.

```
main                                           now
sub A(p0 in 0..3, p1 in 0..4) -> v2 seed 1.0:  sub step(p0 in 0..3, p1 in 0..4) -> v2:
  for a0 in 0..4:                                for a0 in 0..4:
    v0 = recur(p0 - 1, a0)                         v0 = recur(p0 - 1, a0)
    acc0 <- add(acc0, v0) over a0                  acc0 <- add(acc0, v0) over a0
  v1 = recur(p0 - 1, p1)                         v1 = recur(p0 - 1, p1)
  v2 = v1 / acc0                                 v2 = v1 / acc0
sub B(p0 in 0..3, p1 in 0..4) -> v2 seed 2.0:  sub A(p0 in 0..3, p1 in 0..4) -> v0 seed 1.0:
  ... the same five lines                        v0 = call step[](p0, p1)
                                               sub B(p0 in 0..3, p1 in 0..4) -> v0 seed 2.0:
                                                 v0 = call step[](p0, p1)
```

Each call reads the state of the step that holds it, as every value of a step does. Main wrote this form already
where the kernel reads the shared value too, with the condition on. A step that folds nothing is not shared, by the
rule every buffer has: an operation on other buffers is another operation.

**What does not change.** No decided forms case, in form or in text. No name of a seam and no text of a call. Every
reader past the normal form takes the kernel written out or with the values of its steps written out, where the step
is back in each recurrence: the lift, the host runner, the seeding of a state, the cut and the kept kernel read what
they read before. One stored kernel of the 263 of the corpus changes its text, kernel 0 of the Sinkhorn case, 36
lines for 40; its identity, its pinned cut `PLACE@s_e769815e9d2c=cut` and the case's rows are as they were. On PR
1685's CI with the condition deleted no RTX 5090 golden changed; the other cards' goldens were not run.

**Outside its step a state still pairs with nothing.** The two recurrences above, and the kernel folds the last state
of each against one weight: two reductions in the kernel, as on main. With the condition deleted, as PR 1685 tried,
the rule asks for one subroutine bound to each state, the IR writes the recurrence into the subroutine, and the form
is two subroutines of two names, each called once. Forms `fold_over_two_states` holds that it is not.

**Two conditions about a state are left in the rule**, and what each would take to go:

- **A state outside its own step.** It goes with the full form, which was built and taken out: a call's brackets
  hold states (`call fold[A[], W](a0)`, `call step[recur](p0, p1)`), and one definition bound to two states, or to a
  state and a buffer, is one subroutine. Binding a state is a substitution of statements, not the renaming the buffer
  machinery does, since a state is read by a call of its recurrence or by `recur`. The pieces: binding a subroutine to
  other sources 130 lines, what a call binds 84, a named call inside a subroutine 20, the canonical form and the name
  over a buffer for each state 50, the text 117, in all 477 added and 149 deleted. It moved the name of every
  subroutine that reads a state it does not own and the text of four decided forms cases, and it gave three forms no
  stored kernel has. The patch is `full-form/full-form.patch` in the session's scratch folder.
- **A value in a step counts with no value outside one** (`in_step` in `Reads::is_one`). The design said it would go
  with the full form. It does not: without it `reduction_of_a_step_and_of_its_state` gives two subroutines of two
  names, each called once, and the cause is no state. Two folds over other buffers at shifted rows do the same for
  plain buffers on main today:

  ```
  s <- add(s, W[i, k] * X[t, k, r])          gives   v0 = call one[W, X](a1, a2, a0)
  u <- add(u, Q[i, k] * Y[t + 1, k, r])              v1 = call other[Y, Q](a1, a2, a0)
  ```

  Read at `Y[t, k, r]` the two are one subroutine bound to each. Each set of buffers gets a box of its own, and the
  body holds where the box starts (`Y[p2 + 1, ..]` over `p2 in 0..3`), so the two contents differ. A step reads its
  state one step back and the kernel reads it at the step, so the fold of a step and the fold of the kernel are such
  a pair. For the condition to go the call would have to pass where a box starts, which re-spells every subroutine
  whose values start off zero; how many stored kernels that is was not counted. Open for the owner: what two folds
  over other buffers at shifted rows are.

**Found while the full form was on the branch, and not in this PR.**

- A restamp does not re-spell a decision that keeps a value: it finds a moved cut by its pieces, and a keep has
  none. One such decision is stored anywhere, in the corpus case `scan/recurrence-mma-tile-over-the-sweep`, and no
  name moves here, so nothing is stale. The fix was about 20 lines in `golden/restamp.py`: try the values the fresh
  parent can keep and take the one whose kernel is the stored one. It is in the patch.
- The crate's tests and the forms set hold no body with a type where it matters. A change to how a subroutine's form
  is taken passed them and broke `test_the_traced_chunk_rule_is_the_body_written_by_hand` on the host.

**Checked on the host** (`subroutines-cpu-1222`, own checkout, 16 workers).

- `make test-corpus-regen`: one case restamped, the Sinkhorn case.
- At `4d6d9803f`, the pass tests, the realization corpus, the IR tests, the forms set and the comparison set: 4,815
  passed and 2 failed, the two nodes of forms `flat_index_of_no_whole_rows`, which are red on PR 1685 (open point
  15).
- The full suite at `4d6d9803f`, alone in the checkout: 8,238 passed and the same 2 failed.
- The form gates off the default lane, at `4d6d9803f`: 1,013 passed.
- A first run of the full suite failed `test_a_worker_takes_the_longest_tests_first` too. Another pytest run in the
  same checkout ended meanwhile and wrote its test times into the checkout's pytest cache, and that test reads the
  cache again after the order was taken. Nothing of the change: run the full suite alone in its checkout.
- The Tile lift and the host runner: pass test `test_two_recurrences_of_one_step_share_it` traces two walks from
  PyTorch, finds them calling one value of a step, and holds the numpy reference, the host runner and the lifted
  kernel to PyTorch.
- New: forms `step_of_two_recurrences` and `fold_over_two_states`, a crate test, and that pass test.

Not measured: the lowering time of the stored programs. The normal form of the 263 corpus kernels takes 3.6 s on the
dev box for 3.7 s before.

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
  before 2b, that read the same buffers), are asked which is a call of which, and a value no other value shares that
  with gets no site. Each pair is asked once. Since row 3b a value's number over its arguments is taken once: two
  values of one number are solved from their arguments and proved by the numbers, and values of one number that are
  calls of one another are one value at their places, the first of them asked for all. Where the numbers differ, the
  mapping (`normalize/mapping.rs`) pairs a buffer both values read with itself and the
  others in the order the two first read them (while the rule groups; the outline pairs each buffer with itself), and
  the accesses of a buffer one by one, depth first; the loops of the two values go with one another in order. Each
  parameter of the general value, or its one digit, is an unknown with its range; an entry is a sum of names and an
  equation. Since row 3 every sum an entry divides by a constant is a quotient and a remainder of its own on both
  values, an equation whose parameter stays below a multiple is read as that pair, and two entries that hold a choice
  say what their values say, each against the same of the other. The search visits a state of the equalities once at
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

**Row 3, the division as a quotient and a remainder** (#1668). Each step was replayed against the crate's tests, the
comparison set and the forms set, and lowered on the 64-core host, 16 programs at a time, against main `34aa678f5`
lowered the same day, three times: 1,500.6 s, 1,504.9 s and, last, 1,581.2 s, the compile totals of the 537 programs
summed.

| Step | Marks it took off | Lowering |
| --- | --- | --- |
| The pair in the solver, on both values | forms `flat_index_one_site_writes_whole`, comparison `flat_index_beside_its_row_and_column` | 1,504.7 s |
| The pair in a value's own parameters | forms `row_read_as_two_quotients`; the pass test `test_a_cut_of_an_operand_read_at_a_divided_row_computes_the_kernel[8]`, `[2]` | 1,504.9 s |
| The pair in the box, and in an equation the other way | forms `box_of_three_rows`, `two_rows_read_alike_far_on`, `two_rows_of_a_block_swapped`, comparison `two_rows_of_a_block_swapped` | 1,502.0 s |
| Two entries that hold a choice, value against value | forms `window_at_one_token`, `window_over_another_history`, `two_taps_of_a_window_as_one_sum`, comparison `window_at_one_token` | 1,513.5 s and 1,528.4 s |
| The pair written once, the remainders of a box from the widest gap | forms `box_of_three_rows_across_blocks`, marked again once its box was seen to reach outside the buffer | 1,532.1 s, and at the head `f26fd3375` 1,542.8 s, right after main's 1,581.2 s |

- **Against main.** Lowering is up to about 2% slower: 1,528.4 s and 1,532.1 s against main's 1,500.6 s and 1,504.9
  s. The owner accepted about 2% until the proof by numbers (open point 12). The last pair, lowered one after the
  other when the host had slowed, does not show it: main 1,581.2 s, the head 1,542.8 s. What is steady in every pair
  is 1 to 2 s more in each of four Gated DeltaNet programs whose kernels change form (Qwen3.8-27B-GPTQ-Int4 0,
  Qwen3.8-27B-AWQ-INT4 1 and 2, a100 435). On the heaviest such kernel (`656519ab`) the rule asks 2,191 pairs where
  main asks 1,708 and proves 1,364 calls in 1,580 proofs, and the kernel's form is 607 lines where main's is 648: the
  time is the proofs of the calls the choice finds.
- **A choice tried as each of its values** against every value of the other's entry, each answer kept, took 1,763.2 s
  (+17.5%): the three heaviest programs ran about 200 s where main takes 105 s. Asking instead that some value of the
  one be a value of the other lost forms `window_at_one_token`, whose window at token 2 reads its history once, at a
  constant. One pass, value against the same value, is what ships.
- **Stored kernels:** 8 of the 627 change form against main, none changes identity, none fails; the split of a box
  only where it reaches no further than the values read changes none of them. By file: 2 of each of
  the a100, h100, rtx4090, rtx5090 and rtxpro6000_se hardware goldens, and of the recipes Qwen3.6-35B-A3B-FP8 2,
  Qwen3.8-27B-AWQ-INT4 2 and 2, Qwen3.8-27B-GPTQ-Int4 1, Qwen3.8-27B-NVFP4-NVIDIA 1. The corpus's derived halves
  are not stale.
- **Re-spelled, the decision kept:** forms and comparison `two_rows_of_a_block_swapped`. The two products are one
  subroutine called at its rows swapped, as decided; the subroutine the compiler writes is the second product, and the
  comparison's column parameter is `c + 4`, the first read in the order the body states.
- **A rule tried and taken back:** an expression read as a coordinate of its own only where nothing beside it reads
  what it reads (see "Row 3").
- **Cut:** the buffers among the tiebreaks of the roles (`indexed`, `Sites::ranks`), which 2b kept for a crate test,
  and the cut's taking of a pair whose quotient the arguments read no more: no case needs either.
- **Lines:** the crate's code outside tests grows by 324 against main (+606 -282): `mapping.rs` +322, `arguments.rs`
  +27, `outline.rs` -25. Under `emmy/`, documentation only. The pair written once is not shorter than the three writings
  it replaced: `arguments.rs` is as long as before it, and `mapping.rs` holds the pair, the start, the names made for a
  value's arguments and their refusal.
- **The suite and the gates:** on the host, the full suite passes at `f26fd3375` (7,926 passed, 892 expected failures,
  none failed, 13.4 minutes), at the merge with main `814eca27b` (8,216 passed) and at `0cb9fb915`, with the box split
  only where it reaches no further than the values read (8,214 passed, 896 expected failures, none failed), and the form
  gates off the default lane pass at each of the three (1,013 nodes). The suite's time found one fault on the way: the
  start of a box's remainders was asked once for every call of a parameter and searched by comparing every run with
  every other, cubic in the calls of one parameter; the suite passed but took 21.5 minutes, all of it in
  `test_evidence.py::test_the_rtx_5090_hardware_golden_deploys_from_the_db`, which takes 9.8 minutes alone on main. The
  lowering of the stored programs did not show it. Neither the suite nor the lowering shows a box that reaches outside a
  buffer: another session's cut of the across-blocks case did (see "Row 3").

Before it settled on the check it ships, iteration 1 replayed the forms set against the crate with five ways to match.
Each line is a way, and the decided forms besides the seven pairs' that it changed:

| Way to match | Other forms that change |
| --- | --- |
| The comparison's places pair the arguments, `taken_apart` takes each apart, the canonical subroutine proves it; the old grouping loop | `two_rows_of_a_block_swapped`: its two products' operands are one number, and the call swaps them |
| The same, the general value first instead of the old loop that tries both directions | and `flat_index_of_no_whole_rows` |
| The old solver, the comparison's table with buffers named as the prefilter | `gate_over_two_weights`, `one_content_over_other_buffers`, `one_reduction_over_two_weights`: values over other buffers never reach the shape check |
| The old solver without its test reading, the table with buffers unnamed as the prefilter | none, but the reading search and `taken_apart` stay and the code grows |
| Shipped: each parameter read off where it is read as it is, nothing solved for, the canonical subroutine proves it | `flat_index_one_site_writes_whole`, `part_of_a_parameter`, `two_rows_of_a_block_swapped` (see "Unsolved") |

**Row 3d, the step and the mask** (#1676, on #1668 at `1432b82c4`). Lowering the 537 stored programs on a quiet
64-core host, 16 at a time, back to back: 1,651.0 s with a parameter of one digit sought with its step and 1,637.5 s
with the finest parameter sought whole, against 1,621.3 s on the base, all inside the spread; no program fails and no
kernel changes identity, and the step rule changes the form of no stored kernel. With the read-one-way shortcut off
the same programs take 6,230.6 s and four run past ten minutes, so the shortcut stays; on the forms set and the
crate's tests the solver gives what the shortcut gives. One box for every set of buffers, tried and reverted, changed
the form of 203 of the 627 stored kernels and turned five pass tests and three corpus cases at `realized` red. No
corpus case is stale at the head: `make test-corpus-regen` writes nothing.

**Row 3b, the proof by value numbers** (PR 1685, on main `24a2b37e5`). There is no host, so the lowering of the 537
stored programs is not timed: every number is the 26 heaviest stored kernels, formed one after another by a release
build on the dev box, each run under two minutes. The same kernels take 188.8 s at `24a2b37e5`.

| Step | The 26 kernels | Forms against the base |
| --- | --- | --- |
| The numbers and the new grouping, no read-one-way key | 176.6 s (-6.4%) | 24 the same, 2 with a smaller box |
| and no move of the offset to its first read (`settled`) | 177.5 s (-6.0%) | the same 24 and 2 |

- **The pairs.** Over the 26 kernels the rule asks 150,956 calls: the numbers prove 143,285, 3,673 go on to the
  accesses, and 3,086 proofs reach the normal form, of which 1,515 prove a call. On the heaviest kernel (`656519ab`,
  25.2 s against 27.8 s) the numbers prove 16,496 calls and 446 proofs reach the normal form, where main asks 2,191
  pairs and takes 1,580 proofs.
- **What the numbers do not settle.** With the number check added and the read-one-way key still on, the numbers settle
  49 of the 1,580 proofs of that kernel. Of the 1,315 others that prove a call, 234 are a copy at a constant where the
  value called holds a parameter (`X[62, 0, ..]` against `X[62, q, ..]`): a plain number holds the constant. The other
  1,081 hold an offset that stays in the value beside a term with no affine form (`a / 8 + q + 256` against `a / 8 +
  q`). The first kind takes the constants of an index as arguments, which is the numbering with arguments apart that
  #1659 deleted, and is not built. The second took less and is built: the next point.
- **The offset beside a term with no affine form goes with its argument** (built on the review of the phase's own
  code; decided: shown `X[a / 2 + q]` beside `X[a / 2 + q + 4]`, the drop to 274 calls and the two kernels that change
  form, and asked "Approve keeping an index's offset with its argument in every sum?", the owner answered "Yes,
  approve"). The cone took the outside terms of a sum and its integer as one argument only where the sum was affine in
  the cone's own names; now it does in every sum, so `a / 8 + q + 256` and `a / 8 + q` are one number at two arguments. On
  the 26 kernels the normal form now proves 274 calls for 1,515 (258 a constant for a parameter, 16 others) and fails
  1,395 times for 1,571; the numbers prove 143,674. Timed back to back on a loaded box, the heaviest kernel takes 28.8
  s and 28.4 s with the rule against 29.5 s and 29.7 s without, and the first of the three sets 57.0 s against 60.8 s.
  The heaviest kernel keeps main's form. Two more stored kernels change form, `bc5a1c44` and `f7abacd0` (Gated
  DeltaNet slice kernels): three subroutines and eight calls fewer each, 442 lines for 466 and 429 for 453, and each
  written out is the kernel it was. The 263 stored kernels of the realization corpus form as they did, and the forms
  set and the crate's tests hold.
- **The two forms that change** (`31a1fbef`, `dac38cd3`, Gated DeltaNet chunk kernels): one subroutine has one parameter
  less, `(p0 in 0..16, p1 in 0..64, p2 in 0..64, p3 in 0..16)` called at `64 * p0 + p1` where main has `(p0 in 0..16, p1
  in 0..2, p2 in 0..65, p3 in 0..64, p4 in 0..16)` called at `64 * p0 + p1 + p3`. The subroutines and the calls are as
  many, and each form written out is the kernel it was.
- **Kept for its time, each switched off alone on the heaviest kernel:** the roles kept per content, 33.3 s against 25.2
  s; the refusal by class, now the class of values that are calls of one another, 52.8 s.
- **What one numbering could carry of those two,** counted on the heaviest kernel (25.0 s, 4,110 values). Both are a
  few lines that keep an answer; what costs is what each stands in front of. The roles: 3,290 values hold two or more
  arguments, of 238 numbers. The kept roles save 13,312 of 15,224 role numberings; the 1,912 left take 5.9 s, and the
  number they are kept by 0.7 s. That number reads the arguments in the roles' order at 863 of the 3,290 values, so one
  numbering carries the order only as another order of the parameters: open point 17. The refusal: the 4,110 values are
  228 numbers and 233 classes. 568 pairs of classes are refused, 564 of them of two numbers, and they skip 115,660
  asks. Two numbers do not say no call: with the normal form asked nowhere the kernel forms in 23.9 s and loses calls
  (58 subroutines, 129 calls and 694 lines for 54, 115 and 607), and 12 decided forms turn, the `value_at_*` and
  `window_*` cases among them. So the refusal goes only with the normal-form proof. That needs the constants of an
  index as arguments first, and then still proves a window at one token, which the simplifier folded.
- **The state condition was deleted and put back** (`55039dc4c` and its revert; open point 18). Without it CI on
  `29788b005` is red in one stale corpus case, the two chains of Sinkhorn, which then share their step as one
  subroutine, and in no pass test: the four tests of `test_kept_value.py` hold without it.
- **Lines.** The crate's code outside tests against `24a2b37e5`: see the PR body, which is kept current. The replacement
  is larger than the key and the offset move it deletes; what would make the crate smaller is under open points 15 and
  16.
- **The stored programs, on a host** (64 cores, the machine to this run alone, 16 jobs; main `a4cc2c87d`, the head
  `5331ada07`, which holds it; the order main, head, head, main). All 537 programs lower on both. Compile time summed:
  1,525.7 s and 1,527.5 s for the head against 1,552.4 s and 1,542.1 s for main, 1.3% less. None of the 627 kernels
  changes identity, and six change form:

  | Stored kernel | What changes |
  | --- | --- |
  | `31a1fbef`, `dac38cd3`, `32fc952d` (Gated DeltaNet chunks) | one subroutine has one parameter less |
  | `bc5a1c44`, `f7abacd0` (Gated DeltaNet slices) | three subroutines and eight calls fewer each, by the sum rule |
  | `fda8df88` (RoPE on a V100, the tokens of symbolic extent) | one subroutine fewer, 85 lines for 93 |

  The 26 kernels formed locally held four of the six. In `fda8df88` the norm's statistic over the k block, a value at
  one place, is a call of the statistic over the six q blocks, and the box grows to seven blocks, each of them called:

  ```
  for t in 0..num_tokens~8:
    for h in 0..6:
      r = rsqrt(the sum over a of qkv[t, 512 * h + a] ** 2)     # read by the q heads
    z = rsqrt(the sum over b of qkv[t, b + 3072] ** 2)          # read by the k head: r at h = 6
  ```

  Main keeps `z` in the kernel here and makes it a call where the tokens have a static extent; why it differs between
  the two was not traced. The head gives the one subroutine at both.
- **The tests on the host, at `5331ada07`:** the pass tests, the realization corpus and the forms set, 2,932 passed and
  2 failed, the two nodes of `flat_index_of_no_whole_rows`; the full suite as `make test` runs it, with 32 workers,
  8,232 passed, 894 expected failures and the same 2 failed; the form gates off the default lane, 1,013 passed.
- **The box check's deletion, tried on the host before it was committed** (the patch over `5331ada07`, 16 lines in
  and 73 out with the comparison replay's): the pass tests, the corpus and the forms set, 2,928 passed and 6 failed,
  the two nodes each of `flat_index_of_no_whole_rows`, `call_past_the_rows_read` and `part_of_another_group`. No pass
  test and no corpus case moves.
- **Division by zero in the solver** (open point 21): closed in `Solving::hold`, one condition; the crate's 605 tests
  pass, the forms set and the 263 stored kernels of the corpus are as before it, and the settles and forms tests in
  Python give 217 passed and the one known red node, with two marks off.
- **The box check's deletion, as written and kept for after the clamp** (over the merge of main at `36516e667`; the
  patch is in the session's notes folder): the crate's 604 tests with the comparison replay; the forms set, red in
  the form node of `subroutine_settled_on_a_second_pass` alone; the 263 stored kernels of the realization corpus, as
  they were; on the host the pass tests, the corpus and the forms set, 2,938 passed and that one node failed. It
  takes 58 lines out of the crate.

## Unsolved

One row per marked case or per group of them. A session adds a row when it marks a case and removes it when the mark
goes.

| Problem | Bodies | Cases | Taken by |
| --- | --- | --- | --- |
| Two copies at constants only, with no value at any row beside them: the mapping invents no parameter, so neither is a call of the other | 0 | comparison `two_taps_of_a_window` | open point 1 |
| The form main decided for a kernel that settles on a second pass is not final on PR 1685: the inner sum of one subroutine is a call of the other (red, not marked: reported with both forms, the owner's to decide) | 1 | forms `subroutine_settled_on_a_second_pass`, its form node | open point 20 |
| One computation read through loops of another number or order: one value holds two sums in one loop, the other in two loops at two depths, so the loops do not go with one another in order (the Gated DeltaNet layers of the stored programs give such pairs) | 0 | comparison `operands_that_read_one_value` | no row: the audit (2b) did not take it |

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
  `normalize::cases::the_comparison_cases_hold` replays it. 27 with #1668, which adds `row_past_its_block` (a row
  over two blocks is no remainder of the flat row). #1671 adds a verdict asked as the rule groups its values, a buffer
  going with another (`over other buffers`), and the case `other_buffers_over_other_boxes`. #1676 adds no case to
  either set; the pass test `test_a_piece_stores_a_value_at_the_cells_the_calls_read` holds the mask.

Both sets use the same marks: a header that ends in `xfail: <reason>` is a strict expected failure. The sessions keep
both sets, by the rules of "How an iteration goes".

## The work

| # | Work | Where | State |
| --- | --- | --- | --- |
| 0 | The subroutine decisions as forms cases | #1638 | on main |
| 1 | The numbering with arguments apart and its mapping; the comparison set; the rule's grouping and its match of a value at one place replaced by them, and the old matcher deleted | session `index-arguments`, branch `feature/comparison-constants-as-arguments`, #1654 | done: the old matcher is gone but for what the list under this table keeps; 7 forms cases marked |
| 2 | The mapping is solved from the accesses (see "Iteration 2"), and the numbering with arguments apart deleted | session `mapping-from-accesses`, branch `feature/subroutine-mapping-from-accesses`, #1659 | done: the reading by place and the mode are gone; the 7 forms marks of iteration 1 removed; the comparison set answered by the solve and the proof; lowering 7.7% slower than main (open point 9) |
| 2b | An agent audits the rule's code and the solver and cuts further; a cut may turn a decided case red, and each becomes a marked case with a row in "Unsolved" | session `subroutine-rule-cuts`, branch `feature/subroutine-rule-cuts`, #1665 | done: no site per value, the buffers paired by the solver, the shape and its conditions gone, the solver's equalities its own, pieces of the parameters, of the solver and of the rule cut; the conditions the shape held cut and brought back for the pass tests; the corpus's derived halves regenerated; 9 forms cases, 3 comparison verdicts and 2 parameters of a pass test marked; what stayed has its number or its test under "Measured" |
| 3 | A division by a constant in an index is a quotient and a remainder of its own: one pair, read by the solver on both values and the other way in an equation, by a value's own parameters, and by the box of a parameter, whose remainders start after the widest gap | session `subroutine-divisions-in-solver`, branch `feature/subroutine-divisions-in-solver`, #1668 | done as far as the pair carries: 8 of the 9 forms cases, the 3 comparison verdicts and the 2 parameters of a pass test that #1665 marked pass again, and one forms case is marked again until PR 1676 (a box that holds cells no call is at, which the cut is to mask, open point 13); lowering is up to about 2% slower than main, which the owner accepted until row 3b; the code that keeps two values read one way (`settled`, `levelled`, `runs`, `by_role`, `closed`, `parameters_of`) did not go and is row 3b's, and a coordinate read by divisors that do not nest is row 3c's; see "Row 3" under this table |
| 3b | The proof by value numbers: after the solver's answer the two values are compared by their plain numbers, and the normal form proves only where the numbers differ; then what keeps two values read one way without a proof goes, one piece at a time and each measured | session `proof-by-numbers`, branch `feature/subroutine-proof-by-numbers`, PR 1685 (draft) | in work: a value's number is taken once, values of one number are solved from their arguments and proved by the numbers, and the read-one-way key and the move of an offset to its first read are gone; an offset beside a term with no affine form goes with its argument, and the normal form proves 274 calls of the 26 kernels for 1,515; `levelled`, the digits read together, the roles kept per content and the refusal by class stay, each for a test or a number, and the condition on a recurrence's state stays for a host (open point 18); the owner's points are open points 15 to 21: the box check stays until the cut clamps a stored piece's loads, and its deletion is written and kept for a small PR after that; PR 1685 itself waits for the clamp, since a join it makes without the box check gives a box whose piece loads past a buffer (open point 15); a form main added settles elsewhere here and is red (open point 20); the three pieces that decide a form stay (open point 16), the order of the parameters by the number and a step shared through a buffer are phases of their own after this PR (open points 17 and 18), and a constant of an index as an argument was tried and does not let the old proof go (open point 19); the 537 stored programs lower in 1.3% less time than on main with no identity moved; see "Row 3b as built" under this table |
| 3d | The finest parameter of an argument is sought at any place, and a cut stores a subroutine at the cells the kernel's calls read | session `subroutine-other-buffers`, branch `feature/subroutine-span-matching`, #1676, stacked on #1668 | done: the row sum at `2 * j + 1` is a call of the one at `2 * j` by the solver; a box may hold cells no call is at, and the piece that stores it takes a read cell again there; the bound #1668 put on a box's split is gone and `box_of_three_rows_across_blocks` is unmarked; one box per set of buffers stays (open point 14) |
| 3e | Two recurrences with one step share it as one value of a step: the condition that a state pairs with no other buffer is narrowed to "only in a value of its own step" | session `recurrence-step-shared`, branch `feature/recurrence-step-shared`, PR 1695, stacked on PR 1685 | built: 24 lines added and 19 deleted in the crate; no decided forms case changes, one corpus kernel changes its text, no name of a seam moves. The full form, a state between a call's brackets, was built first at 477 lines added and 149 deleted and taken out when the owner saw the size ("Step only"). Two conditions about a state are left: outside its own step a state pairs with nothing, and a value in a step counts with no value outside one, which waits on what two folds over other buffers at shifted rows are (the owner's); see "Open point 18, as built" |
| 3c | A parameter that is a function of the others is eliminated and computed in the body, the functions tried taken from what the calls pass | a later phase, after row 3b | decided by the owner, not built; see "Row 3c" under this table |
| 4 | One mode for the roll's step proof, the merge of copies and the rule | in part by #1659 | the rule reads no mode; the roll's integers apart and the plain numbering are left (open point 5) |
| 5 | A recurrence's state read inside its step | #1654 | done; since #1659 no number takes part, and the cones the proof compares hold no store |
| 6 | The stored files: restamp, record, refit | PR 14 of `subroutine-form.md` | the last PR of the stack |

**Row 3, a division by a constant as a quotient and a remainder** (#1668). The owner's rule of 2026-12-21: every
division of a sum by a constant in an index gets a quotient `q` and a remainder `r` of its own, with the one equation
`sum == c * q + r`, whether or not the case ends up needing them.

**The pair is written once** (`pair` in `normalize/mapping.rs`): what `c` divides of a sum of names, and the rest,
with the value `s` the remainders start from, `r` in `s..s + c`. A rest that stays within one `c` of `s` is the
remainder and needs no name. It has three readers:

1. **The solver, on both values** (`Sums`). A rest that does not stay within one `c` gets a quotient and a remainder
   of its own, and one name of it is `c * q + r` less the others wherever it is read. So a pair another pair gives is a
   sum of that pair (`(i + 5) / 2` with `i = 2 * q + r` is `q + 2` and the quotient of `r + 1`). The value called need
   not read whole digits: the solver only finds, and the normal form proves. In an equation it reads the pair the other
   way: in `8 * b + i == m` with `i` below 8, `b` and `i` are the quotient and the remainder of `m`, the remainder from
   the least value of `i`. That is what the pinning by range was.
2. **A value's own parameters** (`Reading::cut` in `normalize/arguments.rs`). The digits of a value's arguments are the
   names `Sums` makes of their divisions, one division at a time. A pair is taken where it stands for one coordinate
   and what the arguments then read of the two is every value of each.
3. **The box of a parameter** (`boxed`). A parameter is a sum of multiples of named digits, and its box is the pair of
   what each call passes: a side for the multiples and a side for the remainders.

Beside the pair, two entries that hold a choice say what their values say, each of the one against the same of the
other, where that contradicts nothing.

**Where a box's remainders start: after the widest gap.** The owner, asked "Should a remainder start after the widest
gap in the rows the calls read?": "Yes, widest gap". The remainders the calls read lie on a circle of the divisor, and
the remainders start right after the widest gap between them (`start`). With every remainder read, or one run from 0,
the start is 0. It is a rule on the values read. Three rows across the end of every block, `64 * b + 63`, `64 * b + 64`
and `64 * b + 65`, are 1, 1 and 62 apart, the remainders start at 63, and the subroutine is over eight blocks and three
rows, `A[64 * p0 + p1 + 63]`, every cell of its box a call.

**The owner's own example does not fit a box, and is marked again** (forms `box_of_three_rows_across_blocks`). Blocks
that read `64 * b`, `64 * b + 1` and `64 * b + 63` give, from the widest gap, nine blocks of three rows reading `A[64 *
p0 + p1 - 1]`. Three cells of that box are no call: the row before the first block, -1, and the two past the last, 512
and 513. A cut that stores the subroutine over its box loads them, outside a buffer of 512 rows; the session
`subroutine-other-buffers` found it on the host, on this branch. Values read one way get no box check (`within` is asked
only of a call), and before the sides a box was one run between the least and the greatest value read, which cannot
reach past them. So a box is split into sides only where the sides together reach no further than the values read; the
example is then one run of 512 rows again, as on main, and the case carries its mark. The owner has since decided that a
box may hold cells no call is at and that the cut masks them (open point 13). The mask is PR 1676's, stacked on this
one: there the cut stores a subroutine at the cells its calls read, this condition goes and the case is unmarked. In
#1668, which has no mask, the condition and the mark stay.

Not decided by the owner: two gaps of one width. The start that is the least remainder is taken, 0 where 0 is one,
which reads the values alone; this is the orchestrator's reading. The smallest kernel with a tie reads rows `8 * b`,
`8 * b + 1`, `8 * b + 4` and `8 * b + 5` of each block: the gaps after 1 and after 5 are both 3. From 0 the box is
four blocks of six rows, `A[8 * p0 + p1]` called at `(b, 0)`, `(b, 1)`, `(b, 4)`, `(b, 5)`; from 4 it would be five
blocks of six rows.

```
for b in 0..4:
  for k in 0..8:
    x = load A[8 * b, k]
    a <- add(a, x) over k
    y = load A[8 * b + 1, k]
    c <- add(c, y) over k
    z = load A[8 * b + 4, k]
    d <- add(d, z) over k
    u = load A[8 * b + 5, k]
    e <- add(e, u) over k
  p = a * c
  q = d * e
  r = p * q
  out[b] = r
```

**Row 3c, a later phase: a parameter that is a function of the others is eliminated.** The owner's design, for the
case of a coordinate read by divisors that do not nest; nothing of it is built in #1668, and forms
`divisors_that_do_not_nest` stays marked as it is on main. The decided forms case cuts a loop of 6 read as `h / 3` and
`h / 2` by the smaller divisor and computes the other quotient in the body from the two (`X[(2 * a + b) / 3]`), with no
new coordinate. For a subroutine's parameters the build of #1668 gives the coordinate as it is:

```
for h in 0..6:
  for j in 0..4:
    for k in 0..8:
      x = load X[h / 3, k]
      y = load Y[h / 2, k]
      p = x * y
      s <- add(s, p) over k
    w = load W[h, j]
    o = s * w
    out[h, j] = o
```

- **Wanted, by the decided form:** `(p0 in 0..3, p1 in 0..2)`, reading `Y[p0]` and `X[(2 * p0 + p1) / 3]`, called at
  `(h / 2, h % 2)`.
- **#1668 gives:** `(p0 in 0..6)`, reading `Y[p0 / 2]` and `X[p0 / 3]`, called at `(h)`, as main does.

The owner's words, 2026-12-22. On the extra parameter a leftover quotient becomes: "So we have an extra parameter,
what's the problem?" None for a call; a cut that stores the value over its box stores every combination of the
parameters, 60,000 cells where about 400 pairs are passed for `X[h / 3] + Y[h / 2]` over 600. Then: "I think we can
keep the solver affine, but afterwards try a few non-linear mappings between parameters to see if we can eliminate
some." Asked "Take the mappings to try from what the calls pass, with no fixed list of shapes?": "Yes, from the calls".

The design:

1. **The solver stays affine.** An expression it cannot write as a sum is a parameter of its own, as `Reading::closed`
   makes a clamp one today.
2. **A step afterwards eliminates a parameter that is a function of the others,** and that function is then computed
   in the body.
3. **The functions to try come from the calls,** not from a list of shapes: the expression one call passes for the
   parameter, written over what that call passes for the others and the digits it cut. The parameter goes only where
   every call passes the same function. Here the parameters are `a = h / 2`, `b = h % 2` and `e = h / 3`; every call
   passes `e` as `(2 * a + b) / 3`, so `e` goes and the form is the decided one. Two taps `X[min(i + 1, n)]` and
   `X[min(i + 2, n)]` pass two functions of `i`, so that parameter stays, as on main.
4. **Nothing is inverted.** The cut's own equation, `h = 2 * a + b`, is substituted into what the call passes, so
   `e = h / 3` becomes `(2 * a + b) / 3`. The direction is always the parameter that is no sum written over the plain
   coordinates or their digits, never the other way. The parameters kept must determine the coordinate, so a digit
   nothing else reads (`b` here) stays a parameter, and `e` is traded for it.

What #1668's build says of it:

- The cut's test "no division then reads the quotient and the remainder together" exists only for this case: without
  it the leftover quotient is read as a coordinate beside `a`, `(p0 in 0..3, p1 in 0..2)` reading `Y[p0]` and `X[p1]`,
  six cells of which the six values of `h` reach four. Once such a parameter can be eliminated the test goes.
- Today the step that reads an expression as a coordinate drops the digit it alone read: after it `b` is no
  coordinate any more. The trade of `e` for `b` has to be made where what each parameter is of the coordinates is
  still known, in the reading of one value's arguments.
- Tried in #1668 and taken back: `closed` taking an expression only where nothing beside it reads what it reads. It
  gives the wanted form here, but the corpus case `fused/gdn-conv-cut-inside-contraction` then went stale and
  `test_cut_unread_component.py` red: its two clamps under one test, `a1 < 4 ? a1 : 0` and `a1 < 4 ? a0 : 0`, each read
  `a1`, so neither was a coordinate and the subroutine stood over 64 rows where main's stands over 4. Under the design
  above both stay parameters, since neither is a function of the other.

**The conditions that decide a form,** each with the smallest kernel where it decides and what the rule gives without
it (kernels in the PR body):

| Condition | Where it decides | Without it |
| --- | --- | --- |
| The cut: the two cut the coordinate into whole digits | `m` in 0..10 read as `X[m / 4]` and `Z[m]` in a value a loop repeats (forms `flat_index_of_no_whole_rows`): a value over the 10 rows, `X[p0 / 4]` and `Z[p0]` | a value over `(p0 in 0..3, p1 in 0..4)` reading `Z[4 * p0 + p1]`: 12 rows of a buffer of 10 |
| The cut: or the arguments read the remainder no more | `m` in 0..10 read as `X[m / 4]` and `Y[m / 8]` (forms `row_read_as_two_quotients`): a value over `m / 4`, 3 rows | a value over the 10 rows, both quotients in the body |
| The cut: no division then reads the two together ("apart") | the kernel of row 3c, divisors that do not nest | a box of six cells for four places. Shaped for that case, and goes with row 3c |
| The box: the remainders are more than one value | every box of a parameter whose calls pass one remainder (`X[8 * b]` alone) | a side of one value, and the multiples are split off again without end |
| The box: remainders that take every value within one `by` are one run with the multiples | a flat index of whole rows, `A[8 * h + d]` with `d` in 0..8 (forms `half_of_a_row_beside_the_row`, `two_columns_of_a_pair`, `value_at_a_row_in_two_digits`): one parameter over 32 columns | `(p0 in 0..4, p1 in 0..8)` reading `A[8 * p0 + p1]`: the same cells as two parameters |
| The box: the two sides reach no further than the values read (#1668; gone on #1676, where the cut masks the cells no call is at) | blocks that read `64 * b`, `64 * b + 1` and `64 * b + 63` (forms `box_of_three_rows_across_blocks`): one run of 512 rows | nine blocks of three rows that hold rows -1, 512 and 513, outside the buffer when a cut stores the whole box |
| The solver: an equation is read as the pair | `8 * b + i == m` with `i` in 0..8 (forms `two_rows_of_a_block_swapped`): `b` is the quotient | `i` is `m - 8 * b` and `b` is left free: no call, the two products written out |
| The solver: only where the name's ends are less than a multiple apart | `X[8 * b + i]` with `i` in 0..16 beside `Y[b]`, called at `X[8 * c + j + 8]` and `Y[c]` (comparison `row_past_its_block`, added): a call at `i = j + 8` | read as a remainder, `i` is `j` and `b` is `c + 1`, the read of `Y` contradicts it, and there is no call |
| The solver: a part that is no sum is a name | two entries that hold the same clamp: the names cancel and the rest is an equation | no equation from an entry that holds a clamp. The name is keyed by the expression, not its text |

One branch went in this pass: a pair whose quotient the arguments read no more. A remainder nothing else reads is an
expression read as a coordinate of its own already, and no case moved.

**What did not go, and why.** The pair replaced the cut into digits by nesting divisors, the pinning by range, the
reading of a row as its quotient, the sides of a box with their search for a start, and two tiebreaks of the roles. It
does not reach what keeps two values read one way equal without a proof, which is most of `arguments.rs`:

| Kept | What holds it |
| --- | --- |
| An expression with no affine form read as a coordinate (`Reading::closed`), by main's rule | forms `value_read_through_a_clamp`, `half_of_a_row_beside_the_row`; the stricter rule was tried and taken back (row 3c) |
| The order of a site's arguments by their roles (`by_role`) | ten forms cases change their parameters' order without it |
| A test read as a difference, an equality at an end as a bound (`levelled`) | without the second, forms `test_that_sometimes_holds`, a comparison verdict and `random::a_kernel_and_its_normal_form_give_one_answer` are red |
| The offset moved to the first read (`settled`), the digits read together (`runs`), `parameters_of` | not tried again: 2b measured `settled` at +131% of the lowering time, since values at an offset are then no longer read one way and each pair costs a proof |

All of these but the first two are row 3b's to take, with the proof by value numbers; `closed` and `by_role` decide a
form and go to the owner case by case (rows 3b and 3c).

**Row 3b, the next phase: the proof by value numbers.** The owner, asked "Should the next phase compare by value
numbers so the hand-built code can go?": "Yes, next phase". It is not built in #1668; a new session takes it after
#1668 merges.

1. After the solver's answer is substituted and the buffers renamed, the two cones are compared by their plain value
   numbers.
2. The proof by normal form runs only where the numbers differ.
3. Then what makes two values read one way without a proof goes, one piece at a time and each measured: the
   read-one-way shortcut and its devices, `settled`, `levelled`, `runs`, the roles kept per content.
4. What decides a form (`by_role`'s order of the parameters, `Reading::closed`) goes to the owner case by case, with
   the kernel.

Counted in #1668 on the heaviest stored kernel (`656519ab`, 30 s to form), where the rule asks 2,191 pairs and the
normal form proves 1,364 calls in 1,580 proofs:

| The two cones numbered | Numbers equal, proved | Numbers differ, proved | Numbers differ, not proved | Numbers equal, not proved |
| --- | --- | --- | --- | --- |
| as they stand after the substitution | 272 | 1,092 | 216 | 0 |
| every index expression spelled as one sum first | 1,364 | 0 | 216 | 0 |

- **The numbers decide every one of these proofs, once the indices are spelled.** The substitution leaves an index as
  `-(-(-_k0 + 447) + 3) + a8` where the other value has `-(_k0 - 444) + a4`; as they stand the numbers settle 17% of
  the proofs, and with each index in the one spelling of a sum all 1,580, in both directions. An estimate for the
  other kernels, not a count: most proofs are settled the same way, and what is left for the normal form is a copy the
  simplifier folded (a window at one token, its test an equality and its branches swapped), of which this kernel has
  none among its proofs.
- **Numbering a pair is not cheaper than proving it.** Spelling and numbering both cones took 0.78 s for the 1,580
  pairs; the proofs take 0.63 s, since the normal form of a cone is kept and found again. So the numbers do not give
  back what the choice rule costs, and numbering every pair anew would not carry the pairs the shortcut saves today
  (without it 2b measured 4,886.7 s against 1,553.5 s). What can: each value numbered once, its cone with the
  arguments left out, which the read-one-way key already holds, and a pair then compared by its arguments under the
  solver's answer alone. That is a point for the phase to settle before it deletes.
- **One thing the numbers do not settle:** a parameter that keeps its step (`X[8 * b]` is sought as `8 * d`) makes
  `X[8 * b + 1]` no call of it, and the two are one subroutine today only because they are read one way (forms
  `box_of_three_rows`); sought whole, a value at a row between the steps becomes a call, which is open point 7.
  #1676 settles it: the finest parameter of an argument is sought whole.

**Row 3b as built** (PR 1685).

1. **A value's number is taken once.** It is the plain number of the value's cone with its arguments as coordinates
   (`value_in`), each buffer by its name. No pair is numbered.
2. **Two values of one number are solved from their arguments.** The number says which argument of the one is which of
   the other, so the equations are the arguments set equal, position by position (`solved`): no access is paired and no
   cone is substituted. The call is proved where the arguments agree under the answer. Accesses alone cannot give this:
   a parameter a value reads only as a number (a shift by `4 * (a % 8)`) or only in a test stands in no access.
3. **Where the numbers differ, the accesses are paired and the normal form proves,** as before.
4. **The grouping reads no key.** Values of one number that are calls of one another are one value at their places. The
   first of them left, over the same buffers and one box, is tried as the value called, and a value that is no call of
   another answers for all it is one with. The one-box condition for other buffers is asked where a value joins a group.

What the solver gained, so that it finds what the key joined, each a rule on every value:

- The test of a choice says what it compares, the one side less the other under the name of its comparison, so two tests
  say something of one another only where they compare alike. A parameter read only in the test of a clamp (`p < 0 ? q :
  0`) is found.
- The quotient of a choice that reads a sought name is sought with it.
- An axis of symbolic extent is sought whole and passed whole: a call passes it as it is, and no box is made over it.
- In a sum, the terms that read the coordinates outside the value are one argument with the integer the sum adds,
  whatever the other terms are. Before, a sum with a quotient of the value's own loop kept its integer in the value,
  and the value one offset on was another number.
- **A parameter is sought whole where the arguments give the parameters beside it** (`Site::given`): an argument that is
  a sum of parameters gives the one it reads alone or beside parameters given already. The step of a parameter tells it
  from the finer ones beside it only where nothing else does. This widens the rule of #1676 (the finest sought whole).
  Decided: shown `X[8 * a + c] * W[c]` beside `X[8 * a + c + 4] * W[c]`, where the step kept leaves no whole `a'` and
  `c`, pinned by `W`, leaves the block's place as the one unknown (`p = 8 * a + 4`), and asked "Approve seeking a block
  at any place when the other loads pin the rest?", the owner answered "Yes, approve". The kernel it is for:

```
for a in 0..16:
  for h in 0..2:
    for c in 0..18:
      x = load X[72 * a + 18 * h + c + 36]
      w = load W[h, c]
      u = x * w
      y = load X[72 * a + 18 * h + c]
      z = load W[h, c]
      v = y * z
      ...
```

  Main reads the two products one way: one subroutine `(p0 in 0..2, p1 in 0..18, p2 in 0..32)` reading `X[18 * p0 + p1 +
  36 * p2]`, called at `2 * a` and `2 * a + 1`. With the step of 72 kept, `72 * d == 72 * a - 36` has no answer and
  there is no subroutine; RoPE's sine and cosine products of two stored kernels are such a pair. Sought whole, since `h`
  and `c` are read apart, the form is main's. Every parameter sought whole is not the rule:
  `two_rows_of_a_block_swapped` then finds no call, since nothing but its step tells a block from the row in it.

What went: `Way` and the classes by it; `settled`, with four verdicts of the comparison set re-spelled, each a call it
was with a parameter counted from its coordinate and not from where the value first reads it
(`select_written_the_other_way_round`, `test_that_sometimes_holds`, `two_rows_of_a_block_swapped`,
`window_at_one_token`; the commit lists each before and after); `Site::over_one_box` as a part of the call. With the
key gone the pair of open point 14, the sum of `X[i, k] * X[j, k]` beside the sum of `X[i, k] * Y[j, k]`, is no
subroutine, where main makes two subroutines of two names, each called once: the numbers pair the buffers one to one.
What stayed, and what holds each, is under open points 16 and 18 and under "Measured".

**What #1676 leaves this phase** (row 3d, measured at its head on #1668 `1432b82c4`).

- **The shortcut stays, for its time alone.** With it off the 537 stored programs take 6,230.6 s against 1,637.5 s,
  and four run past ten minutes (the Gated DeltaNet kernels). With the finest parameter sought whole the solver gives
  what the shortcut gives on the forms set and the crate's tests but for one form: the box of
  `box_of_three_rows_across_blocks` comes from the shortcut's path, since `within` refuses it on the solver's. So the
  phase has the shortcut's time to win back, not its forms.
- **The shortcut's key is still wrong over other buffers.** It leaves every buffer unnamed, so one buffer read twice
  is read as two: the condition on a recurrence's state stays for it, and the pair of open point 14 is still joined.
  A proof on a hit of the shortcut over other buffers would close both.
- **Not to be undone.** `Site::finest` and the `whole` of `Parameter::sought`: a parameter of one digit keeps its step
  only where a finer parameter stands beside it in an argument. `Site::over_one_box`: one box per set of buffers is
  the owner's decision (open point 14). `boxed` splits a box with no bound by what the values read, and `within` is
  asked on the solver's path alone: a box may hold cells no call is at, because the cut stores a subroutine at the
  cells its calls read (`read_cells` in `ir/loop/assembly.py`). A phase that makes a box wider than its calls needs
  nothing more; one that stores a subroutine anywhere but through `storing_value` has to mask there too.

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
