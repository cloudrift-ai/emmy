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
4. **Folded copies: planned, row 7.** Where the simplifier folds a copy at a constant, its operations change and no
   mapping exists: the test of a window at one token becomes an equality and the branches swap. The user, 2026-12-21:
   "So in general we can run normalization once parameter values are assigned, and normalizer should equalize both even
   if they're spelled differently and prove equality?", and "So should we add it as a next phase in the plan?"; the
   orchestrator answered yes to both. Row 7 says how.
5. **One mode or two.** The roll's step proof and the merge of copies number a body with its coordinate integers apart.
   The prototype added a further mode beside it. Whether the new one can do the work of the old is not known.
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

**Iteration 1** (#1654). Over 1,263 bodies the crate's tests and the forms cases give both main and the branch, the rule
names the same values on 1,251. Of the 12 others, 9 are held by marked cases (see "Unsolved") and 3 are open points 7
and 8. The crate's code outside tests: the rule's −211 lines (+119 −330), the numbering's +139 (+226 −87), together
−72; nothing under `emmy/`.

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
| A folded copy: the test became an equality and the branches swapped | 4 | forms `window_at_one_token`, `window_over_another_history`, `test_that_sometimes_holds`, the first body of `two_taps_of_a_window_as_one_sum`; comparison `window_at_one_token`, `select_written_the_other_way_round` | open point 4 |
| A recurrence's state read inside its step does not match the same read outside: the step reads it ahead of its store, the kernel behind | 2 | forms `value_of_a_step_read_beside_it`; crate test `a_value_a_step_and_the_rest_of_the_kernel_read_is_one_subroutine` (`should_panic`); comparison `state_read_in_its_step` | row 5 |
| Operands of one number listed in two orders in two copies (checked: a variant whose products sort alike puts the selects in one bucket) | 1 | comparison `operands_in_another_order`, and `test_that_sometimes_holds`, its sums spelled as the forms case writes them, which get four parameters where two would do | iteration 2, the solver |
| A tie between a value's arguments: by place, two values the forms cases call another computation are one number. The rule keeps them apart, since no call is proved, so no form changes | 0 | comparison `part_of_another_group`, `window_over_another_history`, `two_taps_with_one_test` | open point 2 |
| A parameter read only inside a sum of digits (`8 * b + i`, the parts of a head) is given by no argument, so no call is read off. The smallest body: `x = load X[8 * i + j]`, `w = load W[i]`, `e = x * w` beside `y = load X[13]`, `u = load W[1]`, `f = y * u`; main calls `e`'s subroutine at `(1, 5)` | 2, and 1 whose values are the same but whose subroutine is over the flat cell | forms `flat_index_one_site_writes_whole`, `part_of_a_parameter`, `two_rows_of_a_block_swapped` (which also needs the operands of one number paired, row 2) | open point 3, what a parameter is; row 3 |

## The test sets

- **The forms set**, `tests/compiler/forms/`: 91 cases on main since #1638, 56 with a subroutine in the form; 92 with
  #1654. It holds
  what the whole normal form gives. 17 cases carry the sentence "a value at one place is a call of the value at any
  place", so one search finds the decisions the old matcher made.
- **The comparison set**, `tests/compiler/numbering/`, since #1654: 25 cases. A case is a body
  and what the numbering must say of some of its values: one value, with what each passes, or values apart. A crate
  test replays it; a pytest replay needs the numbering bound in the extension.

Both sets use the same marks: a header that ends in `xfail: <reason>` is a strict expected failure. The sessions keep
both sets, by the rules of "How an iteration goes".

## The work

| # | Work | Where | State |
| --- | --- | --- | --- |
| 0 | The subroutine decisions as forms cases | #1638 | on main |
| 1 | The numbering with arguments apart and its mapping; the comparison set; the rule's grouping and its match of a value at one place replaced by them, and the old matcher deleted | session `index-arguments`, branch `feature/comparison-constants-as-arguments`, #1654 | being finalized: the old matcher is gone but for what the list under this table keeps; 8 forms cases and 1 crate test marked; the stored kernels are being counted |
| 2 | The mapping pairs operands of one number, so two copies list their arguments alike | not started | after 1 |
| 3 | A subroutine's parameters and a call's arguments are read off the mapping, and the code that builds them to compare goes | not started | waits on open point 3 |
| 4 | One mode for the roll's step proof, the merge of copies and the rule | not started | after 1; open point 5 |
| 5 | A recurrence's state read inside its step | not started | not assigned |
| 6 | The stored files: restamp, record, refit | PR 14 of `subroutine-form.md` | the last PR of the stack |
| 7 | A folded copy is a call: the pair to try and its values found from the body | not started | next after 1, unless the count of stored kernels shows another cause touches more (see below) |

**Row 7, folded copies.** A folded copy already passes the proof: the general value at the copy's place, normalized, is
the copy. What is missing is the pair to try and the values, since the numbers differ and the places do not line up.
The iteration finds them from the body: where two values load one buffer, and at one place of that buffer's index the
general value has a bare parameter and the other a constant, the constant is a candidate for that parameter. Every
parameter of the general value needs a candidate, or the same coordinate expression on both sides. Then the proof as
today, and the box check.

- It does not try every value of a parameter's range. That was suggested to the user and withdrawn: a limit on the
  range would let a size decide the form, which AGENTS.md rules out.
- It leaves a copy that spells no constant at such a place, like row 0 of a flat index. That stays marked, with the
  row of a parameter read only inside a sum of digits.
- It reports the marks it removes from the four folded forms cases; its cost, as the pairs it proves on the stored
  programs and the time to lower them against the iteration before; and whether the six Gated DeltaNet chunk kernels of
  the RTX 5090 golden (programs 101, 102, 154, 155, 426, 427) become calls. In those, the query path's convolution is
  written once per token at a fixed token beside the keys' and values' convolution over the tokens.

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
