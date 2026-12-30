# The rebuild of the normal form and the identity

The working plan of the rebuild on `prototype/subroutine-three-steps`. The owner, 2026-12-27, in the solver
session: "Yes, rebuild here. Merge the deletion when its pull request is ready, then rebuild from its worklist".
Done is "green CI", with "full restamp, refit and rebuild" of the goldens, the priors and the stores.

The design below is as the proofs session sent it, at the owner's word there ("send this design to solver
session"). His words are in quotes. **It is relayed, and waits for his word here as the thing to build to.** What was
measured on this branch is in `plans/solver.md`; the readers' order in `plans/straight-line.md`.

## Where the fingerprint stands (2026-12-28, evening)

**No key of the kept cells names a kernel yet.** The proofs' sessions ran the sample and the second run as they
were built that day and found each joining different kernels; both are mended as far as their notes ask
(`tests/second-run-breaks.md` and `corners/stretches.md` in the proofs session's notes), but the statements
behind the mends are argued and not on `main`, and the corners session writes: "I would not name a kernel by such
a key until the walk is there". The counts below are counts of kernels the run ends on and tells apart from the
others in the golden, not of kernels told for good. No compile calls the fingerprint.

| Of the 1,642 stored kernels of the RTX 5090 golden | |
| --- | ---: |
| Read over every cell | 174 |
| Read by kept cells alone | 919 |
| Read in all | 1,093 |

The same count stood at 1,316 before the sample was held to what the proofs' sessions found by running it, at 817
with the refusals alone, and at 972 with a range cut at its tests. What the sample still refuses by name: 96
kernels load one buffer at a trip more than three times by different steps; 88 use a trip as a number in a value
or a test; 26 are cut into more than 64 stretches; 24 test what a test cuts; 9 test a trip against another loop;
23 are too long on their kept cells too. On the 156 read both ways the short and the full key give the same 156
groups. A run of the kept cells of a too long kernel: median 0.01 s, 95th percentile 3 s, worst 39 s; its key:
95th percentile 23 s, worst 135 s, and seven kernels do not answer in 150 s.

**The proofs' pairs are replayed by a crate test** (`crates/emmy-ir/tests/proofs.rs`, on the files Lean writes
under `proofs/`, which the merge of `main` brought in). No pair of two kernels has one key: the choices 9 of 9,
the stretches 22 of 22, "one or two" 15 of 15 with one refused. Of 13 spellings of one kernel there, 8 are found
as one, 4 get two keys and 1 is refused. Three pairs are left out with the reason in the test: they are two
kernels only by an operation at f64, and Loop IR computes a float operation at f32 unless every operand is f16
(`dtype::promote`), so here they are one kernel. Put to the proofs session.

Two groups share a key and both are right joins: one f16 matmul over differently named sizes (24, 962, 1615), and
one f16 linear written two ways (748, 1614). The three rotary kernels that were joined wrongly are refused.

## The time of a key, cut (2026-12-28, night)

**Decided, by the proofs session on the owner's leave** ("Decide all three", his words to it): take the three
measured cuts of the timing session (`fingerprint-time/report.md` in the proofs session's notes, prototype on
`claude/fp-time-8535b2`), in order. Not taken: a buffer named by its place, a run over many cells at once, any cut
to the table of sixteen sizes. After the cuts the lookup asks the kernel's own row, then the shape, then the key
where the kernel has one, then the walk; a pair the walk calls the same with two keys is refused and logged.

**The first cut is built: the same key with less work.** A product of the model takes one inverse where it took
three, by a chain of 69 products and not 119. Where every buffer moved when it was marked, the first round of
labels uses those runs again. A round of labels where no two labels are one is not taken, and one named size takes
no run to label it. A run over every cell that is sure to pass its limit, by a count of the loops that walk their
whole extent, is not started. Left out of the prototype's first row, as not worth its code: what a run reads off
the kernel held from run to run by its place in memory, and tables that hash by words (a fifth of the time there).

| The 1,640 stored kernels both ways answer in 300 s, as a key is taken | Before | After |
| --- | ---: | ---: |
| Keys | 955 | 955, each equal |
| Refused | 685 | 685 |
| Total | 5,315 s | 1,610 s |
| Median | 1,539 ms | 1.9 ms |
| 95th percentile | 10.3 s | 4.1 s |
| Worst | 110 s | 52 s |

Asked over every cell alone and over the kept cells alone, the keys are equal too (174 and 936), and every refusal
has the reason it had. As a key is taken, 91 of the 685 refusals now name another reason: the run over every cell
that named the first one is not started, and the kept cells name theirs. No kernel gained a key by that here; the
rule does change by this much, that a kernel sure to pass the limit is asked over its kept cells whatever the long
run would have refused it by. Two kernels that did not answer in 300 s are refused at once. The times are of 24
at once on the VM, the Python start left out; what is left is the runs over every cell that end under the limit.

**The second cut is built: no long run over every cell.** A run over every cell is for a kernel of at most
10,000 statements (`SHORT`); a longer one is run over its kept cells, under the caller's limit, and is not asked
over every cell again.

| The 1,642 stored kernels, as a key is taken | First cut | Second cut |
| --- | ---: | ---: |
| Keys | 955 | 940 |
| of them the key they had | | 811 |
| of them now the key of their kept cells | | 129 |
| Lost a key | | 15 |
| Total | 1,610 s | 975 s |
| Median | 1.9 ms | 1.4 ms |
| 95th percentile | 3.9 s | 1.0 s |
| Worst | 51 s | 45 s |

The 15 that lose a key: 12 have a test of what a test cuts, 2 a store under a test, 1 a store at an index that is
no sum of its loops. The 940 keys are 937 groups, the two right joins and no other. The proofs' pairs replay as
before. In the crate's form cases, four more forms are refused on their kept cells (`sum_of_sums_of_a_row`,
`two_halves_of_a_row`, `two_rows_of_a_block_swapped`, `value_read_at_a_quotient`), in tests that were red.

**The time that is left is not where the timing report has it.** 1,558 kernels answer in under a second, 42 s
together. 84 take longer and 29 of them over ten seconds, 746 s together: whole layers with a named size, whose
kept cells are about a million statements a run, taken for each of the sixteen rows of sizes and again for the
labels. The report's set had none of them: it got 882 keys where this branch gets 955, and its 140 kernels with a
named size took 0.8 s together. What cuts these is fewer kept cells or fewer runs of them, not the three cuts.

**The third cut is built in part: only buffers that tie take a run for a label.** A buffer alone under its first
label, the type it is declared at and whether the kernel stores it, takes no run, and a round marks only the
buffers that share a label. On the stored kernels: the same 940 keys in the same 937 groups, the same refusals;
663 keys have a new number. Total 889 s where it was 975 s, 95th percentile 0.7 s; the 29 kernels over ten seconds
stand, since their time is the sixteen rows of sizes over a million statements each and not the labels.

Two parts of the report's third row are not taken, with the reason:

- *The declared shape in the first label.* A shape with a named size holds that name, and a key follows no name.
  The first label stays the type and whether the buffer is stored, so no new condition falls on the walk; the
  lookup compares type and shape of the buffers a walk matches already.
- *One run for a kernel with no named size.* Tried as "one run where the first meets no test on loaded values": it
  breaks a law the fingerprint has, that a choice of one value on both sides is that value, since the kernel with
  the test and the one without take other runs and get two numbers. One run for every kernel would keep the law
  and answer each test on loaded values one way only. Left at three; these kernels are not where the time is.

**The key is in the lookup, behind the walk.** `SearchDB.same_as` asks the kernel's own row, then the stored
kernels of its shape, then the walk, and holds a walk's yes to the keys of the two where both have one: two keys
and nothing is taken, logged and counted. The proofs session put the key ahead of the walk; it is asked behind it
here, of a confirmed pair alone, since a key can cost seconds and the walk does not, and what is taken is the same
either way. No key is stored, so the store's version stands.

| A fresh lowering of the RTX 5090 golden's programs, each kernel looked up in the golden | Kernels |
| --- | ---: |
| Its own row, by exact identity | 9 |
| A stored kernel by the walk, the two with one key | 117 |
| A stored kernel by the walk, a side with no key | 7 |
| The walk says the same, two keys | 0 |
| The same kernel with its buffers in other roles, nothing taken | 30 |
| A stored kernel of its shape that the walk does not tell | 0 |
| No stored kernel of its shape | 322 |
| All | 485 |

That is 425 of the 439 traced programs at their sizes; 14 did not finish lowering in 20 minutes, which is the
fusion of whole layers on this branch and not the lookup. The 485 lookups take 2.6 s together, the worst 0.19 s.
The key decided none of them: where the walk says yes the keys agree. The walk finds 124 stored kernels where the
exact identity finds 9.

**Checked, the whole suite on the three cuts and the lookup:** of 17,456 tests both runs finished, 1,233 red
before and 1,246 now. The 13 more: 12 nodes of the form cases, all by the second cut, and one test at the 240 s
limit. The 12 are 8 cases (`step_at_the_edge_of_a_walk`, `sum_of_sums_of_a_row`, `two_halves_of_a_row`,
`two_rows_of_a_block_swapped`, `value_read_at_a_quotient`, `value_read_through_a_clamp`,
`walk_from_a_step_without_its_loop`, `walk_of_two_states_a_step`) whose kernels are longer than 10,000 statements:
the run over every cell told them, and their kept cells refuse them, most by a test of what a test cuts. Not
marked and not rewritten. What brings them back is one of: the kept cells reading a test of what a test cuts; the
form cases asking the walk; or the report's middle rule, every cell again where the kept cells refuse, which loses
no key and costs the long run for each kernel the kept cells refuse.

**The 12 form-case nodes, ruled by the proofs session** (its decision; the second cut was its own): the form cases
ask over every cell where the fingerprint as a lookup takes it refuses a kernel. A case's kernels are small enough
to run whole and that run is the exact answer; the lookup and the stored keys stay on kept cells. It is the
caller's choice of cells, in the two harnesses alone (`tests/compiler/forms/test_forms.py` and the crate's replay
of the cases); the key has no switch for it. Built: the 12 nodes pass again, the form cases' red nodes are the 43
of before the cuts and one that had not finished in the last two runs and was red in the three before them
(`clamped_group_given_by_head_and_row/form`, too long for every cell and refused by its kept cells), and the crate's
replay lists the rows it did before the second cut. Not built, by the same ruling: the kept cells reading a test
of what a test cuts, which waits for the key with every trip free.

**Accepted by the proofs session as built** (its decision, by the owner's "Decide all three"): the shape stays out
of the first label; three runs stay for a kernel with no named size; the key stands behind the walk in the lookup,
and the count of "the walk says the same, two keys" stays in the log as the alarm. The times above correct what it
had told the owner from the report. It passes two rows of the lookup's table to the owner as they stand: the 30
kernels with their buffers in other roles, and the 322 with no stored kernel of their shape.

## Lambdas: the key decides, and the cuts (the owner, 2026-12-29, relayed)

His words, to the proofs session and the analysis session, relayed by them: "Why not use fingerprint for lambdas
then?", "I think it allows removing a bunch of code, no?", "Yes, plan on it, let's do the cuts", and "Yes, just
send the cutting plan to solver fixes so it can start working on it after finishing current task". This replaces
"no key in front of the comparison of lambdas", which stood for an hour. It holds for values inside a kernel; for
a whole stored kernel the fingerprint still proposes and the walk decides.

The plan is the first section of `plans/lambdas-by-the-walk.md` on `claude/ir-against-theory-e67024`. Its steps:
the key of a term and `same`, called by no compile; the count at every place that compares two terms, in three
columns (today's answer, the key's, `same`'s), with the share of terms keyed and refused and the times; the
switch; the cuts of the canonical forms, of the workarounds of spelling one at a time, of the order of statements
at a lambda's construction, and of `numbering/` and what only it reads.

Two conditions of his stand. The count is put to him in this window before anything changes; if a fusion is lost
or most terms are refused a key, the work stops there for his word. And the key decides only in the class the
proofs state (`key_decides`, #1867, with `walk/key-decides.md` in the proofs session's notes): every trip run where
the term is small; four words of 61 bits kept through the run and no less than 128 bits compared; the reader of a
term hands the key a buffer the kernel also stores, a recipe or an observer on a fold, and a fold's seed that is no
literal, or refuses; and a constant factor moved out of a sum stays a step of its own, since the key does not find
it.

**Step 1, built in the crate: the comparison of two terms and the key of a term.** No compile calls either.

- `emmy_pure::same::same` compares two terms with every name fixed: a parameter of a lift is the operand it is
  bound to, a coordinate, a buffer and a size are matched to themselves but for the axes two folds bind, operands
  with no order take the first partner that is the same, and a sum or product inside one of the same stated type
  is one collection. Nothing is searched and no term is lowered.
- `Fold::key` is the names of the free coordinates and of the sizes, and the fingerprint of the term lowered with
  a loop for each free coordinate and a store of each result, buffers seeded by name, every trip run where the
  term is short. It refuses by name the three things the body does not hold: a fold with a recipe or an observer,
  a fold that starts at another value than its operation's own, and a load of a buffer the kernel stores.

| `proofs/walk_terms.json`, 42 pairs | `same`, both ways round | The key |
| --- | --- | --- |
| `one_value`, 11 | 22 of 22 yes | 11 of 11 one key |
| `one_key`, 7 | 12 of 14 yes | 7 of 7 one key |
| `one_by_a_law`, 2 | 0 of 4 yes | 2 of 2 one key |
| `two_values`, 22 | 0 of 44 yes | 0 of 22 one key, none refused |

The pair of `one_key` that `same` does not find is an operand a maximum has twice. A crate test of its own holds
the key's three refusals. Still to do of step 1: both through the Python extension, and held to the kernels of the
fix (#1853), which are Python tests. A term of the file names the values of every lift alike, and the lowering
takes a kernel's names to be its own, so the test gives each lift names of its own.

**Step 1, the rest.** `Fold::score_asked` gives, for each value of a fold's lift a fusion onto a pivot asks about,
today's answer, the comparison's (`same_values`, the two axes paired) and the keys' (each value as a term of its
own, the fold's axis a free coordinate); `Fold.same`, `Fold.key` and `Fold.score_asked` are in the Python
extension. Held to the kernels of the fix (#1853) in the spelling the lift reads: ten kernels, the three answers
equal on every question and none refused. The count's first run found a fault of mine there: the term of a value
kept every operand of the fold, so its coordinates were the fold's; mended, with a kernel that shows it.

**Step 2, the count** (2026-12-29). An instrument, kept as a patch in the scratch folder and never committed,
asked the three ways at each place that compares two terms: on a fresh lowering of the RTX 5090 golden's programs
(419 of 439; 20 did not finish in 10 minutes) and on one run of the suite. Limits of the count: a key's run was
held to 200,000 statements; the key was not given the declared types of buffers nor the buffers a kernel stores;
at the lift's argument edges the axis table is not at hand, so 44% of the terms there were not asked for a key;
a map of more than 120 terms was skipped (38 and 256 maps).

*Whether a value is the score of a pivot (`fuse`), distinct questions:*

| Today | `same` | Key | Golden's programs | Suite |
| --- | --- | --- | ---: | ---: |
| no | no | no | 38,294 | 34,659 |
| no | no | refused | 29,211 | 18,788 |
| yes | yes | yes | 40 | 460 |
| yes | yes | refused | 34 | 225 |
| no | yes | yes | 14 | 18 |
| no | yes | refused | 54 | 20 |
| no | no | **yes** | 0 | 287 |
| **yes** | **no** | refused | 0 | 3 |
| no | yes | no | 0 | 1 |
| All | | | 67,647 | 54,461 |

- *The key is refused for 43% of the questions of the golden's programs and 35% of the suite's*, and for 34 of
  the 74 the golden answers yes today. Of the 187,052 refusals as asked on the golden, 182,427 are one rule of the
  kept cells: a loop that loads one buffer at its trip more than three times by different steps, which is what a
  softmax does. Where the key tells, it never says no to a yes of today or of `same`, but for one pair whose two
  keys were taken over other cells (one term short enough for every trip, the other not).
- *A fusion would be lost:* three questions of the suite, one kernel (attention over a cache, under a mask). The
  two values are one by a law, `1.0 * m - s` then `+ 0.0625 * t` in two statements against the one sum; today's
  canonical form finds it, `same` knows no law, and the key is refused there (a trip used as a number in a test).
- *`same` finds what today misses:* 68 questions of the golden and 38 of the suite; where the key tells there, it
  agrees. Whether a fusion follows is not counted: the pattern has to click too.
- *The key alone says yes* in 287 questions of the suite and none of the golden. Those read are one test kernel
  whose two values are nought everywhere.
- *Time, as asked on the golden:* today 336 s, `same` 109 s, the key 3,393 s; medians 0.5 ms, 0.4 ms and 8 ms; the
  key's worst 1.6 s.

*A recipe's pattern:* 114 comparisons on the golden and 5,144 in the suite, by today's answer alone; the search
with holes is not built.

*The two map lookups:*

| | Terms of a tree, golden | suite | Argument edges, golden | suite |
| --- | ---: | ---: | ---: | ---: |
| Terms | 18,194 | 197,967 | 15,618 | 48,523 |
| with a key | 13,001 (71%) | 129,934 (66%) | 4,720 | 24,855 |
| of them every trip, kept cells | 2,789, 10,212 | 75,813, 54,121 | 89, 4,631 | 17,425, 7,430 |
| Pairs one today | 615 | 534 | 9 | 1,055 |
| of them one by `same` | 615 | 534 | 9 | 1,055 |
| of them one key, key refused | 592, 23 | 176, 358 | 9, 0 | 400, 655 |
| One by `same`, not today, neither inside the other | 4,808 | 19,716 | 0 | 0 |
| of them apart today by result names alone | 4,244 | 10,023 | | |
| One by `same`, one term inside the other | 586 | 7,566 | | |
| One key, not by `same` | 20 | 179 | 0 | 0 |
| Time: canonical forms, keys, `same` on every pair | 0.5 s, 339 s, 39 s | 5 s, 1,711 s, 300 s | 10 s, 323 s, 2 s | 20 s, 333 s, 33 s |

- A tree's refusals on the golden: 1,738 a loop cut into more than 64 stretches, 1,334 a conversion from a packed
  4-bit type to a whole number, 1,175 the softmax rule above, 276 the count's own limit, 217 a trip as a number,
  201 a test of what a test cuts, 130 a recipe or an observer. In the suite 36,813 of 68,033 are a loop over a
  window.
- A term and a pass-through around it are one value to `same`. A map by value must not join the two.
- The keys of a tree cost 700 times its canonical forms.

**Where this leaves the plan.** Both of the owner's conditions for going on are unmet, so nothing is switched:
a fusion would be lost, and the key is refused for a third to a half of what is asked, the softmax's own loads
first among the reasons. `same` loses nothing of today's but those three questions and is cheaper than today's
comparison. Put to the owner in the rebuild session's window.

## The key of the kept cells joins different kernels, and is to be replaced (2026-12-29)

**The fault** (found by the timing session, shown on this branch): the key over the kept cells gives one key to
two pairs of different kernels. A sum and a product of one loop, `s <- add(s, x)` and `s <- multiply(s, x)`; and
`X[a / h, b / h]` against `X[b / h, b / h]` stored at `O[n * b + a]`. On this branch each is told apart while the
kernel is short enough for a run over every cell and joined from there on: from 5,000 trips (told at 4,900), and
from 80 by 80 (told at 70 by 70). Before the cuts the first was joined from about 1,100,000 trips. **So the second
cut, mine, brought the wrong join from kernels of over two million statements down to kernels of over ten
thousand.** The cause in the kept cells was not looked for. A crate test holds the two pairs and is red
(`two_kernels_too_long_for_every_cell_do_not_share_a_key`).

**What reads that key today, and what was done.**

- *The lookup:* the key stands behind the walk and can only refuse. Unchanged.
- *The form cases:* they asked as a lookup asks, so since the second cut a case of more than 10,000 statements
  was judged by a key that can join different kernels, and a test that asks "one computation" could have passed
  wrongly. Mended: both harnesses ask every cell first, under their own limit of 2,000,000, and the kept cells
  only past it, as before the cuts. The red nodes are the same 44, and the crate's replay lists the rows it did
  before the cuts. This replaces the ruling of earlier that night (every cell where the kept cells refuse).
- *The key of a term* (step 1 of the lambdas' plan): it takes the kept cells for a term of more than 10,000
  statements; in the count 10,212 of 13,001 keys of the golden's trees were such. No compile reads it. The
  analysis session's correction: where the key decides for a term it is the key over every trip, and a longer
  term is "not told" and falls to `same`. Not changed yet.

**Decided by the owner** (to the proofs session, relayed with his words): asked "Should the free-trip key replace
the sampled key on the solver's branch?", he said **"Yes, replace it"**. The rule: one random number in place of
each trip and one run of the body; every choice a symbol of its test and its two sides; a loop never takes the
number of a loop around it if its body depends on that loop's trip; the hash of a fold states which number its
loop took; loops of up to 8 trips run whole (`test-sets/corners-by-dimension.md` in the proofs session's notes;
`free_key` in `Core/FreeTrips`, #1869; prototype on `claude/fp-time-8535b2` at `82a1cf9d1`, wider than what is
proved, to be held to pairs).

- *Stays:* the table of sixteen sizes; the refusal of an update in place; the first cut's cheaper arithmetic.
- *Goes:* the kept cells and what serves them only (the choice and count of kept trips, the stretches by
  halving, the count of loads by steps, the run over every cell tried and thrown away, the refusals that exist
  by sampling), and with them the second and third cuts.
- *One key for both uses:* a whole kernel's key, which proposes, and the key of a value inside a kernel, which
  decides. The store's version moves once.
- *Tests first:* the two pairs above, the pair that broke the first wording of the rule (`one_or_two.loop`, 39
  new lines), then every file of `proofs/` replayed.

Not started: the order among what is queued is the owner's, in the rebuild session's window.

**Asked of the report when the new key is in** (the proofs session): the count of step 2 again, first of all
(refused at a fusion and in a tree; against a yes of today and of `same`; the key alone saying yes; the 3
questions `same` loses); the time of a key on a term by the same measure; and how many questions a compile asks
in all and how many are left after `same` has answered. Its coverage table says the new key gives a key to nearly
every stored kernel each of the count's leading refusals stood for. The open point it puts to the owner is cost:
8 ms a key against 0.5 ms today and 0.4 ms for `same`; if the key stays dear, "`same` first, the key where
`same` does not tell" cuts the spelling workarounds and not `same`.

## The lambdas' switch, to the comparison alone (the owner, 2026-12-29)

**Decided by the owner, in this session's window:** "Lambda switch first. Switch lambdas to the plain comparison
now; the new key comes after". He had the count, and the analysis session's advice to wait for the new key.

**Built.** No key decides anything; a refusal of the comparison keeps two values apart.

- *The one law the comparison lacked, first:* a sum is its summands with their signs, however it is cut into
  operations and statements, and a product by a literal one is its other factor. That is the fusion the count
  showed lost (`1.0 * m - s` then `0.0625 * t + that`). A crate test holds the pair, and holds a subtraction turned
  round, a summand of the other sign and another multiple to be two values.
- *A fusion's question* (`fuse`): whether a value of the lift is the pivot's score is `same_values`, the two axes
  paired; the same where two copies of a dependent would add one state. The cones lowered and compared by
  canonical text are removed, and the canonical value in the identity that served them.
- *A recipe's pattern:* two lambdas compared parameter for parameter (`same_lambdas`). No search with holes was
  needed: the pattern's parameters are in role order today, and stay so.
- *A tree's shared terms* (`share_common_cones`): the first term that leaves the same values under the same names.
  A term is never replaced by one of its own parts. No axis table is at hand there, so two folds are one only
  where they name one axis; that is what the canonical form did.
- *The lift's argument edges:* a list of survivors, each new edge compared with them.

`Lambda::canonical`, `alpha_eq` and `Fold::canonical` are no longer read by a compile. They stand, with their
tests, for the cut that is the plan's next step. The crates lose 98 lines by the switch.

**Checked.**

- The tests of terms, lifts and twisted rewrites: nothing newly red, and three tests of the fix (#1853) that
  were red by a loop's name and a copy pass (`softmax-one-row`, `softmax-computed-scores-one-row`,
  `variance-one-row`).
- A fresh lowering of the RTX 5090 golden's programs, before and after, by the exact identity of each kernel: of
  423 programs lowered both ways, 409 give the same kernels and 14 give another kernel, one for one. The two read
  (an attention over a cache, and a whole layer) are fusions gained: a softmax pass that was computed beside the
  maximum is one fold with it. The 14 kernels were not run on numbers. Lowering those 423 programs took 1,288 s
  where it took 1,935 s.
- The whole suite: of 17,459 tests both runs finished, 1,219 red before and 1,202 now, none newly red. The 17
  that pass: the 12 nodes of the form cases, the three tests of the fix, and two that stood at a limit. 43 tests
  red now had not finished in the earlier run, so they are not compared; they are the slow tail.

**The owner's job for the night (2026-12-29, in this window):** "remove the walk, simplify the opset, integrate
new key, make as many tests green as possible. Lean session will communicate exact designs. You're free to make
decisions on your own."

## The night of 2026-12-29: the new key, the walk, the opset

The owner, in this window: "remove the walk, simplify the opset, integrate new key, make as many tests green as
possible. Lean session will communicate exact designs. You're free to make decisions on your own", and then
"Delegate build tasks to opus sub-agents to save tokens". So the building goes to sub-agents with a brief each;
the designs, the checks against the proofs' pairs and the reports stay with this session.

**The new key, first state** (`9a6fa326e`, local). The timing session's `free.rs` and `nest.rs` are in as they
stand, hooked into this branch's run by hand, and a key is asked with every trip free whatever the kernel's
length.

- The two pairs of different kernels the sampled key joined have two keys.
- The proofs' files replay with no pair of two kernels under one key. As taken: stretches 28 of 28 and 18 of 18
  two keys, none refused; `one_or_two.loop` 21 of 25 two keys and 4 refused; choices 9 of 9.
- Stored kernels: 1,612 of 1,642 with a key where the sampled key gave 940, none lost, the same two groups. The
  30 refused: 20 pass the limit of statements, 5 store a cell twice, 3 spell an infinity, 2 hold a number `f16`
  does not. The whole layers with a named size that took 45 s take 0.05 to 0.16 s.
- Not right yet: all keys take 288 s together, with two kernels over a minute, where the prototype's report has
  22 s and 1,632 keys. The prototype ran one run for a kernel with no named size, and its own run holds memos
  this branch's does not.

Handed to a sub-agent: close that gap, settle the eight tests of the fingerprint that speak of the kept cells,
remove the kept cells and what serves them only, and make the two files ours. A second sub-agent sorts the red
tests of the suite by cause, for the list of what can go green.

**The walk goes: the owner, to the proofs session** (relayed with his words): "Let's drop the walk altogether
then: from proofs and from the code. It is not particularly useful. Let's focus on the key." It agrees with his
word in this window ("remove the walk"). The design, from the proofs session, with what this session decides:

- `fingerprint/walk.rs` goes with its tests, the shape column of the store and the lookup's use of both. The key
  decides for a whole kernel.
- *The lookup:* the kernel's own row by exact identity, then the key. The store holds each kernel's key and the
  label the key's search gave each of its buffers and sizes. A live kernel is a stored one where the keys are
  equal and no two buffers of either share a label; its buffers are then matched by label (`free_kernel`, #1871:
  one key and no shared label means the second is the first with its buffers renamed). Where two buffers share a
  label at the end the key only proposes: nothing is taken, and it is counted. Types, shapes and roles of the
  matched buffers are compared as today.
- *Behind the key, now that no walk is:* the proofs' pair files replayed against the key (`walk.json` and
  `walk_terms.json` stay as files of pairs), the red-first test of the two pairs the sampled key joined, a search
  aimed at the key's reader. The check of a written body on real numbers at a sample of its cells is the
  owner's to place; not built.
- *Decided here, against the proofs session's reading:* `same` on terms stays and decides for lambdas. It is not
  the walk; the owner switched lambdas to it tonight with "the new key comes after"; and his condition for a key
  on terms was the count, which has to be taken again with the new key (the share refused and the cost). Then it
  is put to him.

Order: the new key first (the sub-agent has it), then the walk out and the lookup by key, in the same files.

**Rulings of the proofs session for the key, now that nothing stands behind it** (its own, under the owner's leave):

- In the label search's second run every buffer gets a label of its own. Without it
  `(P[0] - Q[0]) * (P[0] - Q[0]) * (B[0] * C[1])` and the same with `B[0] * B[1]` get one key.
- A test or a clamp is settled only where every size settles it: on a trip (`a < 13000000 ? X[a] : Y[a]` over
  `0..N` against `X[a]`; the table's largest size is 12,472,320) and on a named size (the 12 pairs of
  `one_or_two.loop` marked `apart or one key` must now have two keys or a refusal). A row of the table may compute
  a size's value; it may not settle such a test. The cost is lost matches between two spellings of one test on
  sizes, never a join.
- A stored cell loaded ahead of its store is refused, as the owner's requirement on a body says.
- The pair files are renamed on `main` (#1876): `walk.json` to `kernels.json` (`one_key` 18,
  `one_kernel_two_keys` 5, `two_keys` 37), `walk_terms.json` to `values.json` (`one_key` 18, `one_value_two_keys`
  2, `two_keys` 22). One key on `two_keys` is a fault and a refusal is fine; on `one_key` two keys or a refusal is
  a fault; in `kernels.json` the labels must give a listed matching.

All four are with the sub-agent that finishes the key, each as a red test first.

**For the lambdas, when the key decides there** (the analysis session; `plans/lambdas-by-the-key.md` on
`claude/ir-against-theory-e67024`, "The two placements are confirmed"; `find_key`, #1873): a recipe's pattern is
matched by taking out of the summand the ONE factor whose key is the key of the recipe's weight, the score and the
pivot put in; what is left is the value. The reader has to: take out one copy and not every copy (`W * W` is
refused, its value reads the pivot); check that the value reads neither the pivot nor, for attention, the sum of
the weights, looking inside the value's own loops and choices; keep the pivot and the sum of the weights as loads
of their cells in both keys; flatten the product first, signs and constants in front; run the pivot's check on
the normal form. Three pairs for the crate's own tests before that matcher decides: `W * W`, a value that reads
the sum of the weights inside a choice, a pivot put in as a value where the other key has a load. Not built; the
plain comparison decides for lambdas until the count is taken again.

**The red tests, sorted by cause** (a sub-agent, read-only, on the suite run of the lambdas' switch): 1,245
distinct red tests. Its diagnoses are leads from in-memory probes, not facts.

| Cause | Tests | What it is |
| --- | ---: | --- |
| Stored corpus kernels no longer match | 560 | Stale stored data: the one restamp at the end. 129 of them also wait on a gap below |
| The cut finds no seam, or the wrong ones | 160 | A gap: the cut's reading names only the outermost reduction |
| A test reads old text, names or order | 81 | Tests to rewrite |
| A recurrence kernel is not seen as one launch a step | 64 | A gap: a state's loop nest is not joined with its reader's |
| A test expects the writer to split a store from its fold | 52 | Tests to rewrite (about 44), 8 wait on the kernel optimizer |
| Form cases | 44 | Mixed: about 24 "not told", 8 loads ahead of their store |
| A traced chain of steps is not rolled | 34 | A gap: the roll, not built |
| Over 240 s | 31 | Timeouts, repeatable |
| "One form per computation" | 27 | Tests of a requirement the owner dropped |
| A Loop IR value computed twice | 19 | Tests of the old writer |
| A copy hides a load from the chunk tier | 18 | A gap |
| A loop and its digits are not one axis | 18 | A gap |
| Kept values, other | 18 | Unknown |
| A softmax kernel holds two folds, not one | 13 | A gap |
| The value of a step is not written out | 9 | A crash: `steps_written_out` returns its input |
| The lift expects a sum to add a name | 5 | A crash |
| A literal with no type | 2 | A crash |
| Single failures | 90 | Mostly not opened |

Of the 265 corpus cases, a restamp in memory left 234 realized with their rows, 4 with a row's knobs changed, 16
with every row lost because their cut is gone, 8 no longer realized, 2 refused, 1 over the probe's limit. So the
restamp comes after the cut's gap is closed, or those 16 lose their rows.

A sub-agent in a worktree of its own has five of the gaps: the recurrence as one launch a step, the lift reading
a sum of an expression, the literal with no type, the copy that hides a load, and the value of a step. The cut's
reading of nested reductions is the largest (up to 160 tests, and it unblocks 85 corpus tests) and goes to a
sub-agent next.

**The new key is in** (`e31fa3cd0`, built by a sub-agent on a brief, checked here; local until the walk is out).

| The 1,642 stored kernels of the RTX 5090 golden | Sampled key, after the cuts | Key with free trips |
| --- | ---: | ---: |
| With a key | 940 | 1,632 |
| Groups | 937 | 1,629, the same two joins and no other |
| Refused | 702 | 10: 5 store a cell twice, 3 spell an infinity, 2 hold a number `f16` does not |
| Time for all, 24 at once | 889 s | 82 s |
| Median, 95th percentile, worst | 1.1 ms, 0.7 s, 44 s | 2.4 ms, 83 ms, 10 s |

- What went: `Cells::Kept` and all that served it; 790 lines in, 1,248 out.
- What the sub-agent added beyond the prototype: a loop that only folds is run once for each set of values its
  names hold, and what a run reads off the body is held across the runs of one key. That is what gave the 20
  largest kernels a key; the prototype's own code refuses the same texts.
- A kernel with named sizes takes one run ahead of the sixteen with each size a free number, where a test is
  settled only by bounds in symbols. The sub-agent notes that with that run alone every pair of the proofs answers
  as with the table, but for a kernel that divides by `N - M`; the table is kept, as ruled.
- Lost by the rule for sizes: `min(2N, 100)` against `min(min(2N, N + 95), 100)`, one equal pair.
- Fragile, by the sub-agent's reading, with no failing pair: the memo of calls leaves out which recurrence is
  being run; bounds stop at `2^44`, so a test against a larger number is settled. The stretches (about 120
  lines) and the second direction (about 100) are still in, for the timing session's one-run commit.
- `in_digits` is not called by the key.

The walk's removal and the lookup by key are with a sub-agent; `main` is merged with the renamed pair files.

**The one run, from the timing session** (`bd7f93120` on `claude/fp-time-8535b2`): three switches, off by default
there: a test of a trip cuts its loop or is a symbol; a fold is read from both ends, from one, or once; short
loops are run whole. The decided key is: a test of a trip is a symbol, a fold is read once, short loops whole.
That becomes the only way here, and the stretches and the second direction are deleted, after the walk's removal
lands (the same files). What it loses against the wider build is read off this branch's own replay; it should
show in the group of `stretches.json` a key may give two, and nowhere as a join. After it: loops read in their
digits ahead of the key (`in_digits`), which found 397 of 445 spellings of the form cases where the key alone
found 282, switched on and counted. And a bound: a test against a number past `2^44` stays a symbol (with the
sub-agent that removes the walk).

The timing session's own numbers for it (its build, a busy machine): the one run is `free_cuts: false`,
`free_turns: Turns::Once`, short loops whole at 8. Stored kernels keyed 1,632 either way, the same two groups;
9.6 s in all for the one run against 121 s for the wider build and 29 s with loops read in digits first. Of the
445 spellings of the form cases: 397 with one key on the wider build, 281 on the one run, 397 on the one run with
loops in digits first. So every match the wider build finds beyond the one run is found by digits, and the
stretches and the second direction go with nothing lost. Digits are a call on the body ahead of the key
(`fingerprint::in_digits`), no setting; the proofs session advises to put the call in, and to count with and
without.

**The compact opset, steps 1 and 2** (a sub-agent in a worktree of its own; branch `compact-opset-steps-1-2`, two
commits on `e0a9b847e`; to be merged here after the walk's removal, since that work has the checkout). The design
and plan are `opset/compact.md` and `opset/compact-plan.md` in the proofs session's notes.

- *The table:* 14 second names are aliases (`sum sub prod true_divide mod amax fmax fmin absolute fabs round power
  positive pad`), the twelve functions with no card code are gone, a column says where an operation lives (`Loop`,
  `Index`, `Text`, `Below`). Whether a name is elementwise is asked before the alias, so a traced `prod` is
  refused and is no multiply. The host's maximum and minimum follow the card at a NaN.
- *One rule writes the texts:* one frontend pass (`020_operation_texts.py`, 91 lines) replaces five (305 lines),
  and the lift refuses an operation outside the set. `logical_and` and `logical_or` got texts too; `square` is
  written `copy(x * x)` to keep its rounding; `bitwise_not` is `-1 - x`.
- 472 lines in, 989 out over `crates/` and `emmy/`.
- Checked by the sub-agent, on the CPU: `gelu(-3)` and `softplus(-5)` at `f16` and `bf16` match torch; over every
  half from -8 to 8, `gelu`, `gelu_tanh`, `sigmoid` and `silu` equal torch, `softplus` differs by one unit at 26
  `f16` values and 1 `bf16` value. The PTX of `sigmoid` under FAST_MATH, of `silu`, of `gelu` and `softplus` at
  `f32` and of `square` is the one of before. `!=` takes one more instruction, `fmod` two more, `ceil` two
  negations and its small test kernel lost a 4-wide load, cause not found. Of 109 Python test files, none newly
  red against a clean copy of the start. Nothing ran on a card.
- *Left for step 3,* since the fingerprint was another's to edit: the fingerprint still names `Sum`, `Prod`,
  `Sub`, `TrueDivide`, `Mod`, `Absolute`, `Fabs` (kept as constants under an allow), and `square`, `silu`, `fmod`
  keep rows marked `Text`.
- *Goes stale until the restamp:* all 7 hardware goldens and their candidate files, 15 recipe goldens, 5 serving
  goldens, 22 corpus cases; a stored body with `sigmoid`, `relu`, `square`, `reciprocal` or `bitwise_not` cannot be
  compiled until then. The priors' features move (`S_pw_sigmoid` and five more no longer occur), so a refit.

**The walk is out and the lookup goes by the key** (`d1e58e397`, a sub-agent on a brief, checked here; the opset's
first two steps merged on top, `28c70c19f`).

- `walk.rs`, `shape_of` and the two Python bindings are gone: 638 lines in, 1,828 out.
- `fingerprint::labelled` gives the key with the label of each buffer (none for a buffer no stored cell depends
  on) and the named sizes in the key's order. The store holds key, labels and sizes for each kernel in place of
  the shape; version 62. The lookup: own row, else the stored kernels of the same key, buffers by label and sizes
  by order, taken where types, shapes and roles agree; every other outcome counted by its reason (`db.matched`:
  `taken`, `no key`, `a buffer with no label`, `other roles`, `another count of sizes`, `another type or shape of
  a buffer`).
- A test against a number past the bound of what is known stays a symbol (an unknown end is a value that stays
  unknown through sums, products and quotients).
- `proofs/kernels.json` against the key: `one_key` 18 pairs, 16 one key and 2 refused; `one_kernel_two_keys` 5
  pairs, 3 one key, 1 two, 1 refused; `two_keys` 37 pairs, 31 two keys, 6 refused, none one key. Every matching
  the labels give is one the file lists. The two refused pairs of `one_key` are "A stored cell loaded, or its
  value read" and "A cell updated in place, with other names", both by "a kernel that loads a cell it stores";
  the replay is left red on them, for the proofs' file to move.
- `proofs/values.json`: the key of a term answers every pair as the file says (18 and 2 one key, 22 two keys).
  The comparison of terms: 0 of 44 yes on two values, 34 of 36 on `one_key` (not found: an operand a maximum has
  twice), 0 of 4 on the middle group.
- Known costs, by the sub-agent: an import computes keys (on an older 5090 golden, identities 30 s and keys 53 s
  on one process); where two buffers can be exchanged, any numbering is allowed, so a true match may be counted
  `other roles`.

With a sub-agent now, in the same files: the one run as the only way and the wider code deleted; loops read in
their digits ahead of the key, counted with and without; and the code part of the opset's step 3 (the key's arms
for named composites, the left-over constants, the strict list of the operations test, which the merge of `main`
and of the opset turned red in three tests).

**The suite on the walk's removal, the new key and the opset's first two steps** (`28c70c19f`): of 17,453 tests
both runs finished, 1,199 red before and 1,215 now. The 27 newly red are stored bodies that name `square` or
`relu`, which the opset's rule no longer lets through to the code generator (24 corpus tests, 3 that hold a stored
text): stale stored data until the restamp, as the opset's sub-agent said. 11 pass that did not. Nothing is newly
red by the walk's removal or the key. Pushed at `47b8e9d7d`.

**The lookup by key, on a fresh lowering of the RTX 5090 golden's programs** (423 programs, 479 kernels; the key
before the one run and digits):

| | By the walk, before | By the key |
| --- | ---: | ---: |
| Its own row | 9 | 7 |
| A stored kernel taken | 124 | 157 |
| The same kernel, its buffers in other roles | 30 | 60 |
| The live kernel has no key | | 81 |
| No stored kernel of its shape, or of its key | 322 | 174 |

The import with keys took 81 s (90 s with the walk's shape). The 479 lookups took 52 s together where the walk's
took 2.6 s, the worst 15 s: the price of a live kernel's key. Of the fresh kernels, 87 have no key: 45 store a cell
twice, 40 store at a coordinate of loops that are no digits, 2 load a cell they store. The stored kernels have 10
such in 1,642, so this is the fresh lowering of this branch writing its stores another way; to be counted again
with digits read ahead of the key.

**The one run, digits, and the opset's step 3** (`13531175e`, a sub-agent on a brief, checked here).

- The decided key is the only way; the stretches and the second direction are deleted (`free.rs` 226 lines in,
  514 out; 484 in and 777 out in all).
- **Four wrong joins found and mended**, by comparing the key with the run over every cell on random small
  kernels (short loops made free for the search): 248 in 60,000 before, none in 400,000 after. A sum did not say
  which number its loop took (the prototype's setting had this); an update that names another loop inside a loop
  that does not seed was dropped; a fold that takes in itself was read as nothing; a short loop that stores at a
  loaded place shared its number with the loop around it. Each has a crate test. The search held no named sizes
  and no stores at loaded places.
- A key is taken of the body read in its digits, in one place (`Kernel::read`); where that reading refuses, of
  the body as it stands. Form cases: 397 of 445 spellings have the key of their form with it, 281 without. No
  line of the proofs' replays moves.
- Lost against the wider key, all where either answer is allowed: six pairs of the stretches (five turned loops
  and a loop with a test, turned).
- The opset in the key: the arms and rows for `square`, `silu`, `fmod` and the second names are gone; `abs` is a
  maximum of a value and its negation, a quotient by a number is a symbol of the ratio, a remainder is what the
  quotient leaves. 128 of 131 groups of one result have one key; all 21 pairs of two values keep two. The strict
  list has a reason for each line but three: the bitwise operations are not marked as having no order.
- Stored kernels with the final key: 1,632 of 1,642, the same groups, 66 s in all, median 1.8 ms, 95th
  percentile 66 ms, worst 9.8 s.
- Open, by the sub-agent: reading in digits makes one large kernel ten times dearer (676: 0.37 s to 3.7 s; its
  digit loops are short, so each nested one runs whole); a store on each side of a test of a trip in a long loop
  should now be refused where the stretches told the two apart (read off the code, not run).

**Five gaps closed** (a sub-agent in a worktree, merged at the same tip): a state's loop nest and its reader's run
as one loop where they have equal trips, both walk a state's steps or neither does, and every load stays behind
its store; the lift names each operation of a summed expression; a stride that comes to a number is written where
it is read; the lift reads through a copy with no type; the value of a step is written out where it is read
(`steps_written_out`). By its count 76 tests of the last suite run turn green. Still red there, by its reading: a
recurrence is named by a hash of its text with the load types in it, and one path types the loads where another
does not, so pins miss their state (258 stored form files hold such names; not touched); traced chains not rolled.

**The table of sixteen sizes leaves the key** (the proofs session's ruling, under the owner's leave to change
earlier decisions; `test-sets/sizes-free.md` in its notes). Each kind of row has a pair no other row tells, and
the run with each size a free number tells every one; on 9,600 random kernels the table gave one key to two
different kernels 223 times and the free run never. So the key of a kernel with named sizes is the free-size run
alone, the store's version moves, and the table stays as a test: two kernels with one free key must agree in all
sixteen runs, over the proofs' files and a random search. With a sub-agent, in the main checkout.

Also with sub-agents, each in a worktree of its own: the tests that assert the old writer's output or the dropped
"one body per computation" (five files, about 100 red tests), to be rewritten to ask one key and right values; and
the two names of one recurrence, with the brief to take the smallest right fix and to stop for the owner if only
naming a recurrence by its key would do.

**The suite on the one run, digits, the opset's step 3 and the five gaps** (`57931d138`): of 17,543 tests both
runs finished, 1,216 red before and 1,125 now; 94 pass that did not (the recurrence as one launch a step, the copy
that hid a load, the value of a step, the lift's sum, 21 corpus tests). Three newly red: two at the 240 s limit, and
**one wrong value**: the join of two side-by-side loops ran `b[j] = x[j]` and `b[7 - k] = y[k]` as one loop, so half
the cells held the wrong store. The join asked that every load stays behind its store and did not ask about two
stores of one buffer. Mended: two loops that store a buffer in common stay two (`8ddf593b5`).

**The cut's reading** (a sub-agent in a worktree; merged at `8ddf593b5`, pushed). The old reading put a whole outer
reduction into one subroutine and never looked inside; a value that is repeated and no reduction was never named;
parameters were loops and not the index expressions the body reads; and two copies with their statements in
another order got two names. The new reading (`normalize/outline.rs`) names every reduction at any depth, every
value a loop repeats and every value two computations share, over the fewest parameters its reads name. It is the
cut's reading only: `normalize_body`, `written_out` and `steps_written_out` are unchanged and no identity moves.

- By the sub-agent's runs: `test_golden_file_replay` 60 red to 5, `test_cut_forks` 56 to 16, `test_cut_pieces` 20
  to 3, `test_subroutine_seams` 8 to 4, `test_placement_routing` 4 to 1, `test_cpu_backend` 3 to 0;
  `test_carried_cut` stays at 8. Nothing newly red in what it ran. A separate old fault the new seams reached is
  mended too: a load at a computed address was placed ahead of that address in a pointwise strip.
- Same values: of 271 distinct stored corpus kernels outlined and written out again, 235 keep their fingerprint,
  19 more give equal numbers when run (the fingerprint tells 5 of those apart, cause not found), 17 could not be
  checked.
- **Its size is for the owner to weigh:** 1,340 lines in the new file, about 1,020 of code, against 185 taken out
  of `plain.rs`. The brief said to stop near 300 and ask; it did not. Taken onto the branch because it is the
  largest group of red tests and what the restamp of the corpus waits on; it can be cut back or redone smaller.
- **Open, for the owner:** is a row operand that only computes (`y[i, j] = sigmoid(x[i]) * z[j]`) a seam? Built as
  "no", by the rule that a value placement can move out of the loop is no repeated work. An earlier commit
  records his "yes" from when a nest was one loop. "Yes" turns 2 tests green and 2 red and offers a cut for the
  scale of every norm.
- `AGENTS.md` still says `reductions_outlined` makes "every reduction a subroutine"; to be brought up to date.

**One recurrence, one name** (a sub-agent in a worktree; merged here). Two faults in the name.

- *The stated type of a load.* The loop pass that writes each buffer's type on its loads did not run for a
  pipeline that starts at the lift, so one recurrence had a typed and an untyped text, two names, and a pin by
  the typed name missed the state. It also bore on stored evidence: before the fix none of the 8 kernels of the
  RTX 4080 golden and 9 of 22 sampled from the H100 golden had the identity the whole pipeline gives them; after
  it, all 8 and all 22. Mended where the paths part: the lift types the loads first, and the two splits type the
  loads of the buffers they add.
- *A word of the text taken for a name.* With a buffer called `seed`, the word `seed` of the text was renamed
  with it; a value named as its own subroutine had the like. Mended in the identity's reading of a text.
- Not taken: dropping a load's type from the name (a subroutine does not know its buffers' types, and an f16 and
  an f32 version in one kernel would share a name), and naming a recurrence by its key (not needed here).
- By the sub-agent's runs: 7 tests green (the pairwise splits of `test_carry_split`, the last of
  `test_carried_state`), none newly red in 72 files. 12 stored bodies in 7 files get another name or identity; no
  form case moves. Still red in those files and not about names: steps written out one after another with no
  recurrence to pin (7), a masked step that keeps its clamp (5), a column with no free axis (1).
- Seen by reading and left: after `call ... recur Y[...]` the identity does not treat the buffers in the brackets
  as buffers.

**The table of sizes is out of the key** (`568d6f740`, a sub-agent on a brief, checked here; pushed).

- The key of a kernel with named sizes is the run with each size a free number, alone. A size's number comes from
  its label, as a load's from its buffer's; one label search tells buffers and sizes apart. The sixteen runs, the
  numbering of sizes of its own and the limit of six named sizes are gone. Store version 63.
- The table is a test: two kernels with one key must agree in all sixteen runs, over the proofs' pairs with named
  sizes (21 with a key on both sides, 5 with one key) and 2,000 random kernels (1,460 with a key, 509 sharing a
  key with a kernel of another text, 9,766 runs compared), every cell run at the three small rows. It goes red
  when a size is wrongly taken as 2 or more, and when sizes are ordered by name.
- A quotient or a remainder by a whole number of sizes and trips that the bounds do not show to be other than
  nought is refused by name; a symbol could fall out of a product with nought.
- Found by the search and mended: a clamp settled or not by which operand's hash came first, which matched sizes
  wrongly; a 64-bit overflow in the bounds at the large rows; a common factor in a test is taken out.
- Every line of the proofs' replays is as before. Stored kernels: 1,632 with a key, the same 1,629 groups; 62 s
  in all, median 1.4 ms, 95th percentile 48 ms, worst 9.2 s.
- Open: in a search of 6 seeds of 150,000 kernels, 5 pairs still disagree with a row of the table; each read is
  one kernel with two buffers changed over, where the row leaves a constant test open in one spelling. No
  disagreement in 330,000 pairs run over every cell at sizes up to 13.

**The suite on the cut's reading, the recurrence's one name, the sizes free and the mended join** (`568d6f740`):
of 17,545 tests both runs finished, 1,124 red before and 977 now, **none newly red**, 147 pass that did not (53
replay tests, 37 of `test_cut_forks`, 17 of `test_cut_pieces`, 6 of the golden command, the store-order test).
Distinct red tests in the run: 1,011, where the night began at 1,245.

**The tests that asked for one written body** (a sub-agent in a worktree; merged, not yet in a suite run). Five
files, 98 red before, 16 red now and 1 not finished. They ask "one computation" by the exact run over every cell
(`told` in `tests/compiler/helpers.py`) and "one key" separately (`key`), so a gap of the key is a red test of its
own. Left red on purpose: 7 tests that a default kernel walks a row once (the plan keeps that requirement, for the
pass that writes such pairs), and the gaps of the key below. One choice to weigh: the chains of respellings in
`test_one_table_one_form` leave out by name a respeller both runs refuse (a maximum with minus infinity), with a
red test of its own for it.

What the rewrite found of the key; in each the exact run says one computation:

1. A fold beside a store in one loop against the two loops apart: two keys from extents of 9 (one key at 4 and
   8, where loops run whole). Fusion writes the first, a stored kernel may hold the second.
2. A range of 9 written in parts (two loops over `0..4` and `4..9`; a select with a load a row): two keys.
   Expected with no stretches.
3. A spelled infinity is refused by the key and by the run over every cell.
4. A false refusal: a loop of one trip that no index reads, around a store, is "a cell stored twice".

**The tests that compared a written body with a fixed text** (a sub-agent in a worktree; merged, not yet in a
suite run). 19 files, 89 red before and 10 after; no test deleted, no mark added. They ask the computation by the
key with buffers told by name (`same_computation` in `tests/compiler/helpers.py`) and the values by a run.

Real faults it found and left red:

1. `LoopOp` refuses a name bound twice, or read ahead of its definition (`y = exp(x); y = negative(y)`; `a = x + b`
   ahead of `b = exp(x)`), which the plan says are read by value: the writer leaves the body as given and
   `_validate` raises. Three tests.
2. The bound on writing a region out is gone: 16 loops that each read the one before at two cells splice to
   262,143 lines in 2.7 s and raise nothing; the IR `ARCHITECTURE.md` still promises an `UnfusableStmt`. Two tests,
   and the crate's `a_chain_of_subroutines_each_read_at_two_cells_is_not_written_out`.
3. `floor`, `ceil` and `trunc` of an `i64` value do not compile ("no PTX rule for the integer operation floor").
   Three tests; red before the opset's work too.
4. Two projections of one operand, `(x @ wg) * (x @ wu)`, lift to two folds and nothing joins them into one
   reduction with two states. One test; the two-channel NVFP4 tests may share the cause.

Of the key: refused, a spelled infinity; refused, a choice of whole numbers under a stated type (`let i64 c = at <
0 ? at + 16 : at`, "a conversion from f32 to i64": the choice seems typed f32); refused, the block of a split
reduction ("a loop over a window"); two keys for `floor(x)` of an `i64` `x` against `x`. No pair of different
kernels with one key. No test it touched checks any more that shared work is computed once in a Loop IR text.

**The tune DB of this Mac was emptied by that sub-agent, by accident.** It ran `emmy compile` in-process outside
pytest with no `EMMY_TUNE_DB` set; the command opened `~/.cache/emmy/autotune.db`, found tables of another
version and re-created them empty, as the store does by design. What rows it held was not looked at first. A copy
of the file as it was right after is kept beside it (`autotune-after-recreate-2026-12-29.db`); its free pages
still hold about 18,000 rows that `sqlite3 .recover` finds. Told to the owner.

**The tests that compared a written body with a fixed text** (a sub-agent in a worktree; merged, not yet in a
suite run). 19 files, 89 red before and 10 after; no test deleted, no mark added. They ask the computation by the
key with buffers told by name (`same_computation` in `tests/compiler/helpers.py`) and the values by a run.

Real faults it found and left red:

1. `LoopOp` refuses a name bound twice, or read ahead of its definition (`y = exp(x); y = negative(y)`; `a = x + b`
   ahead of `b = exp(x)`), which the plan says are read by value: the writer leaves the body as given and
   `_validate` raises. Three tests.
2. The bound on writing a region out is gone: 16 loops that each read the one before at two cells splice to
   262,143 lines in 2.7 s and raise nothing; the IR `ARCHITECTURE.md` still promises an `UnfusableStmt`. Two tests,
   and the crate's `a_chain_of_subroutines_each_read_at_two_cells_is_not_written_out`.
3. `floor`, `ceil` and `trunc` of an `i64` value do not compile ("no PTX rule for the integer operation floor").
   Three tests; red before the opset's work too.
4. Two projections of one operand, `(x @ wg) * (x @ wu)`, lift to two folds and nothing joins them into one
   reduction with two states. One test; the two-channel NVFP4 tests may share the cause.

Of the key: refused, a spelled infinity; refused, a choice of whole numbers under a stated type (`let i64 c = at <
0 ? at + 16 : at`, "a conversion from f32 to i64": the choice seems typed f32); refused, the block of a split
reduction ("a loop over a window"); two keys for `floor(x)` of an `i64` `x` against `x`. No pair of different
kernels with one key. No test it touched checks any more that shared work is computed once in a Loop IR text.

**The tune DB of this Mac was emptied by that sub-agent, by accident.** It ran `emmy compile` in-process outside
pytest with no `EMMY_TUNE_DB` set; the command opened `~/.cache/emmy/autotune.db`, found tables of another
version and re-created them empty, as the store does by design. What rows it held was not looked at first. A copy
of the file as it was right after is kept beside it (`autotune-after-recreate-2026-12-29.db`); its free pages
still hold about 18,000 rows that `sqlite3 .recover` finds. Told to the owner.

**A miscompile in the Tile lift, found by the audit of fusion** (`fusion-audit/report.md` in the proofs session's
notes; shown on Kernel IR, not run on a card). Fusion stands its nests side by side and leaves two loops with one
name and two extents, which Loop IR allows. The lift renames a repeated loop only beside its siblings, and its
table of axes holds one extent for a name, the last one: the kernel for a card walks the wrong trips. An ordinary
graph shows it (`S = silu(H)`, `O = X * S` over 8 by 40, `P = Y * S` over 8 by 12): the kernel stores 96 of the 320
cells of `O`. Of the 479 freshly lowered kernels of the golden's programs, 83 store some buffer at fewer or more
trips than fusion wrote. The CPU backend cuts the two apart and gives right values, so the suite does not show it.
**Until it is mended no number from a card on this branch is to be trusted.** With a sub-agent: a test first that
counts the cells stored, then every loop of a kernel a name of its own before the lift reads it.

- It is also why 40 fresh kernels have no key ("a store at a coordinate of loops that are no digits"): the body
  the lift derives has a wrong extent, and the refusal is right. The other 45 are a loop of one trip that nothing
  reads, being mended in the key. The text fusion itself wrote has a key for all 479.
- Two wrong joins of the key the audit names, to be checked on the tip, each as a red test first: a sum updated
  inside a loop it does not name, where what is summed was never read (`X[a0, a1]` against `X[0, 0]`); and a
  number with no stated type (`let d = 0`, `e = d - 1`, `w = e / 2` is -0.5 when run, and the key takes -1).
- For the owner to rule, not built: fusion on this branch inlines producers and no longer joins, turns or cuts a
  loop, so almost no respelling of a nest comes to one form by fusion. Of 5,723 exact respellings of 400 stored
  kernels, one key for 2,285 on the branch, 3,186 with digits and both directions read ahead, 5,286 with the old
  joining form and digits. The audit recommends reading a sum's loop one way ahead of the key (from nought,
  forwards, as one loop, adjacent pieces joined, stores of adjacent boxes joined), which recovers 1,349 of 1,444
  pairs, and numbering a loop for each fold by what that fold reads.

**The miscompile is mended** (a sub-agent in a worktree; `ca619ed73`, merged). Reproduced on `(x * silu(h), y *
silu(h))` with `h` 8 by 1, `x` 8 by 40, `y` 8 by 12: the lifted kernel's table held `a1 12` for both nests and its
body stored 96 of the 320 cells of the wide output; with the 12 first the narrow output was stored past its end.
It also gave wrong values: two sums over 40 and 12 both came out over 12.

- The mend: `loops_apart` in `ir/loop/assembly.py` gives a loop a new name where a loop around it has its name,
  where a loop of another extent ahead of it has its name, and where it folds nothing and a loop beside it has
  its name. It runs where the lift peels the outer loops. In the lift and not in fusion's join, because steps
  after fusion bring a clash back, stored kernels go straight to the lift, and the exact identity of a Loop IR
  body does move with which loops share a name (at the lift none of 482 fresh identities moved by the rename
  alone).
- The host runner had the same fault with symbolic sizes (two loops `a in 0..n` and `a in 0..m` both run at
  `n`); mended with the same function.
- On 482 fresh kernels of 424 programs of the golden: kernels that store some buffer at other trips than fusion
  wrote, 110 before and 2 after (programs 434 and 436, an extra state buffer of their own; every output right);
  refused by the key for "loops that are no digits", 40 before and none after; kernels whose key is the key of
  fusion's own text, 320 before and 406 after.
- A new test file, 16 tests: ten programs each run by the lifted kernel's own body from outputs of NaN, the cells
  a card's Kernel IR stores, three hand-written kernels, the symbolic case. 12 fail on the tree before. In nine
  groups of test files the red ids are the same before and after. Nothing ran on a card.
- **Stored evidence:** 109 of the 482 fresh lifted kernels change identity, and none of them stored the right
  trips before. Of the 1,642 stored kernels of the RTX 5090 golden, 5 lift to another identity on this branch
  (1621, 1623, 1625, 1639, 1641). **Their measured rows are sound** (corrected: the sub-agent, and this plan after
  it, said they were of a wrong kernel). The audit checked `main`, whose compiler measured them: there each of the
  five stores every declared output at the count of cells Loop IR says, every loop has a name of its own, and the
  small graph stores 40 of 40 and 12 of 12 columns. `main` is safe because its written-out form names every loop
  of a kernel apart ahead of the lift; its lift has the same weak renaming. So the fault was this branch's own
  lift, the other identity is that lift having been wrong before the mend, and no row is to be measured again for
  it. The audit is running the same check over every card's hardware golden.
- Two other faults it found, not mended: two nests that define a value under one name are lifted wrongly (`x =
  load X; O = x` beside `x = load Y; P = x` writes `Y` into `O`; only hand-written kernels, none of the fresh or
  stored ones); stored kernels 1597 and 1600 change identity from run to run, on the tree before too, so their
  rows can miss at random.

**Five faults of the key, found by the search of the session that broke the walk** (`walk/key-search.md` in the
proofs session's notes, pairs in `walk/key-search/p*.txt`, a mend for A to D in `mends2.diff`; shown on this
branch's tip, judged by the run over every cell and by real numbers). To be mended next, each pair a crate test
red first, by a sub-agent once the one in the key's files has reported:

| | What goes wrong |
| --- | --- |
| A | The memo of calls leaves out which recurrence is run |
| B | A loop inside a subroutine that a short recurrence calls shares its number with the loop around it |
| C | Two stores at loaded places in one loop |
| D | A test of a trip that starts at a remainder is settled wrongly (`for a in 5..N: for b in a % 3..M: v = b < 2 ? x : y` has the key of the kernel that stores `y`); `N..2 * N` does it too |
| E | A number that is a multiple of `2^61 - 1`, the prime of the hash, counts as nought |

B and D came in with the one run and the settling by bounds. Also ruled by the proofs session: a value bound to
the name of a fold in its loop is refused, as a name bound twice. Its search's generator goes into the crate at a
small size beside the one built here, since each found what the other could not.

The symbolic key is finished as a prototype (`claude/symbolic-key-2aee17`): 3.0 s for the 1,632 stored kernels
against 13.5 s for numbers on the same machine, the same two groups, a size as a symbol and no table of sizes, the
key a text with a hash to find candidates. Whether it replaces the numeric key is the owner's; nothing is built
on it here.

**The key reads a loop of one trip, a spelled infinity and a number with no stated type** (`2b71aadd8`, a
sub-agent on a brief, checked here; pushed).

- A loop of one trip is its body at that trip. All 12 saved examples of "a cell stored twice" were that one shape.
  The 12 of "loops that are no digits" were the lift's wrong extent, a right refusal; nothing was built for them.
- A spelled infinity is a literal that stands for a number growing past every other; each value records which
  infinities it may be, and what has no limit is refused by name. The run over every cell follows the same rules.
  The three stored kernels refused for it have a key. A body that spells one is not read in its digits (the
  simplifier turns `z - z` into nought), so a loop and its nest may get two keys there.
- A number with no stated type divides as a float; a quotient that reads a coordinate stays whole, as the form
  cases say.
- An old wrong join found and mended: `maximum(1.0, b + maximum(24.0 - b, 24.0 - b))` had the key of `1.0`.
- Its searches (kept in the scratch folder, not the crate): 840,307 kernels with stores against the run over
  every cell, 802,834 with infinities against real floats, about 161,000 with quotients against exact fractions;
  no wrong join. No key of a stored kernel moved; 3 gained one, 7 stay refused. Store version 64.
- For the owner or the proofs to settle: the form cases call `v = i / 3` with a coordinate whole, and by the
  sub-agent's reading of the type rules a real run makes it a float (not run); the key follows the cases. And the
  simplifier writes `//` as `/` in a computed value, which loses the type. Left alone: a kernel that reuses a loop
  name and stores at `i - i` gets a key though it stores a cell twice.

With a sub-agent now, in the key's files: the five faults A to E and the refusal of a value bound to a fold's
name, each pair a test red first; and a random search in the crate's own tests at a small size, with the other
session's generator beside one of the kind used here.

**Why two loops came under one name here and not on `main`** (the audit corrected its reason; a sub-agent then
found the cause; nothing changed). No step of this branch's lift is wrong. On `main` the last step of the normal
form names every loop of a body in sequence (`rename_ssa_sequential`), so whatever the steps before it did, the
lift saw each loop under a name of its own. This branch's `written_out` keeps the names it is given. Two places
then bring two loops of other extents under one name:

- fusion's `joined` stands two nests side by side and renames their values apart, not their loops (the small
  graph: `a1` over 40 and `a1` over 12);
- `storing_nests` expands each nest by a call of its own, and each expansion counts its new names from one
  (`a0__c269` over 5120 in the nest that stores a state, and over 128 in the rest; the five stored kernels).
  `main`'s `storing_nests` has the same text and clashes too, on a kernel with two recurrences; the rename hides
  it.

`loops_apart` sits behind both, ahead of the one reader that keeps one extent a name, so it stays the mend and no
second one is added. To know: `stepped_at` in `assembly.py` also looks a loop up by its name and asks for exactly
one, so a second nest that reuses a name could make a cut be refused (read, not shown); and the small graph peels
to no free axis here where `main` peels its shared outer loop of 8.

**The whole suite on `2b71aadd8`** (run s65: both rewrites of tests, the lift's mend, the key's reading of one
trip, an infinity and an untyped number). On the tests both runs finished, 943 red in the run before and 834 now:
110 newly green and 1 newly red, a timeout (`test_classic_schedule_domains.py`). Distinct red tests in the run:
1,011 before, **847 now** (the night began at 1,245). Where the 847 are: 468 in the realization corpus and 58 in
the PTX corpus (stored kernels the compiler no longer writes: the restamp), 44 form cases, 41 the roll of a
recurrence, 17 kept values, 17 forks of a cut, 13 classic schedules, and under 12 a file in 64 more files.

The stored kernels of the RTX 5090 golden on that tip: 1,635 of 1,642 with a key (3 gained, the spelled
infinities), 1,632 groups, the same two joins, no key moved; 81 s in all at 24 at once (62 s before), median
1.7 ms, the worst 11.4 s.

**Fresh kernels with a key, on that tip:** of the 479 kernels a fresh lowering of 423 programs of the golden
gives, **477 have a key** (392 before the lift's mend and the loop of one trip). The two left load a cell they
store, a right refusal.

**Three rulings of the proofs session on what the key's worker raised** (passed to the sub-agent in the key's
files, each a red test first):

- `/` and `//` are two operations, two values and two keys: `/` of two whole numbers is the true quotient, a
  float; `//` is the whole one. First a run of `v = i / 3` says what comes out. If the float, the key follows the
  type rule and the form case `quotient_in_a_value_whose_coordinate_cancels` is corrected to spell `//` where it
  means the whole quotient. If a whole number, nothing changes and the run and the type rules disagree: a fault
  of its own, to report.
- The simplifier writing `//` as `/` in a computed value is a fault of the writer, to mend there; the key's
  guard (the type written on the statement first) stays.
- A kernel that reuses a loop name and stores at `i - i` stores a cell twice and is refused: the loops of a body
  get names of their own before the key reads it.

Also from it: `stepped_at` is the next place that looks a loop up by its name. And **no restamp is committed
tonight**: the one restamp comes after the key is settled, and the owner has the choice of the symbolic key open.
The trial restamp of the realization corpus on the VM is to say what it refuses, by reason.

**The key after two searches** (`ecb49d472`, a sub-agent on a brief, checked here; pushed). Faults A to E and W1
all showed on the tip; each is mended with a crate test that was red first.

- A: the memo of calls holds which recurrences are being run. B: "no loop" looks into what a step calls and into
  its seed. C: two stores at loaded places are told apart only by two starts that are plain numbers, else
  refused. D: a test of a trip is settled only by what holds at every trip (the difference of the two sides is a
  sum of free numbers with bounds; settled if an end of that sum settles it, with each trip put at the end of its
  range, innermost first, forgetting any bound that held that trip); in the search's `p11.txt` 66 wrong joins are
  gone and the 26 right ones stay. E was wider than the pairs: any two whole numbers the prime apart joined, and
  with `2^61 - 1` a power `2^61` counted as one (`x * 2^61` had the key of `x`). Whole numbers from 9e15 on are
  refused and the prime is another. W1 is refused as a name bound twice.
- Found beside them and mended: a name bound a trip and folded in an inner loop, read behind the outer loop, had
  the key of a sum; a maximum that goes on from a value took in its start number.
- The rulings: a loop that moves the cell of a store through no sum is run at a second number and refused where
  the cell is the same (one plain loop with `O[i - i]` had a key too, so names were not the whole cause); loops
  nested under one name get names of their own first. The simplifier keeps `//` and `/` of a computed value as
  given. **`v = i / 3` is not changed:** the run over every cell gives 0, 0, 1 at 1, 2, 4 (it floors a quotient
  that reads a coordinate), the type rule says float, and the PTX compiler refuses the statement as it stands;
  the run shares the key's own reading, so it is weak evidence. Back to the proofs session.
- A random search is in the crate's tests (`fingerprint/search.rs`): four generators (three ported from the other
  session's Python, one of nests of one to three loops), each kernel drawn beside five that differ in one choice,
  two judges (the run over every cell; a plain run on small whole numbers in the order written). At a large
  count 1.85 million kernels and 408,228 pairs with one key: no wrong join. With each mend taken out it finds A,
  B, C, D, the seed and the maximum again. 15 s in a debug build.
- The pairs of the proofs answer line for line as before. The crate: 237 pass, the six old red. Store version 65.
- Left: a range that starts below nought (`a - 3..37`) still gets a wrong key, and nothing refuses such a loop;
  a loaded whole number times literals whose product passes 2^61; two stores whose starts differ by a named size
  beside a scatter loop are refused though they never meet.

**The lookup on a fresh lowering, on `2b71aadd8`** (485 kernels of 425 programs; import 78 s, lookups 75 s):

| | Before the lift's mend | Now |
| --- | --- | --- |
| Its own row | 7 | 121 |
| Taken by the key | 157 | 42 |
| A stored kernel of its key, in other roles | 60 | 146 |
| No stored kernel of its key | 174 | 174 |
| No key | 81 | 2 |

The lift's mend brought 114 kernels back to the exact identity of a stored kernel. **All 142 mismatches of roles
looked at are the same buffers under the same labels in another order:** the kernel is the stored kernel, written
with its statements in another order (the fresh body loads q, k, v; the stored one k, v, q), and the roles follow
the order of the body. A stored row names buffers by role and loops by their order, so it does not apply as
spelled. With those taken, 305 of 485 fresh kernels would have a stored kernel. Not built; for the owner: the
restamp makes the stored body the fresh one (and today a re-keyed row loses its microseconds, where the key says
it is the same kernel); or roles follow the key's labels and the key says which loop is which; or a kernel found
by its key is lowered from the stored body with its buffers renamed, which makes a wrong join a wrong kernel.

**The replay of the proofs after their #1877** (`6f2857884`): their two files as `main` has them, the new marks
read; all five tests pass, the one left red is green. `one_or_two.loop`: 39 pairs of two kernels, none one key,
29 two keys, 10 refused (a size read in a value or in a test of a value: "a name nothing binds that is read as a
value"); 13 of one kernel, 9 one key; 4 a key may tell apart. `kernels.json`: `one_key` 16 of 16, `two_keys` 38
with none one key. The four quotients of sizes the proofs named each get two keys, none refused.

**Rulings of the proofs session, with the sub-agent in the key's files now:**

- `v = i / 3` in a value is the float quotient. The run, the key and the form case change together; an index, a
  range and a test keep the whole quotient for `/` of whole numbers; the form case spells `//`.
- A range that starts below nought is refused by the key under a name of its own, until the one check on a body
  holds it.

**The lookup: the theory supports lowering from the stored body, and it is the owner's design; to be put to him,
not built.** `free_match` (Lean, #1872; with named sizes free since #1877): of two kernels with one key, the stored
one with each buffer replaced by the live buffer of its label stores what the live one stores in every cell. So
the stored body under the live buffers and sizes is the live kernel, and its rows apply as spelled. Nothing gives
a correspondence of loops between two bodies of one key, so a row cannot be respelled, by a restamp or at a
lookup. The guard it needs, since a wrong join would then be a wrong kernel: on a hit that is not the kernel's
own row, the stored body under the live buffers and the live body are run on a few cells with real numbers on the
host, and the stored body is taken only where they agree; a disagreement is logged with both texts. Its cost a
lookup is to be measured when built.

**A quotient in a value is the float quotient; a loop that may start below nought has no key** (`a20308f15`, a
sub-agent on a brief, checked here; pushed).

- `v = i / 3` gives 1/3, 2/3, 4/3 in the run over every cell (the mend is in the one place both the run and the
  key apply an operation of a value; an index is untouched). `i / 3` and `i // 3` are two keys, in a value and in
  a fold; `i / 2` still meets `0.5 * i` and `i // 3 // 2` still meets `i // 6`. A value divided by a trip that may
  be nought is refused. The simplifier no longer folds a `/` in a value as a whole quotient, so `(6 * i) / 3` no
  longer folds to `2 * i`.
- Two form cases meant the whole quotient and spell `//` now (`quotient_in_a_value_whose_coordinate_cancels`,
  `quotient_of_a_flat_index_in_a_value`); their forms stand and all 450 spellings answer as before by their keys;
  the form cases in Python: the same 44 red. In `expressions/quotients.txt` the comment "A quotient of
  coordinates is an index's anywhere" is now too broad (its row still holds: it tests the simplifier of an
  expression, which a test and a `let` still use).
- Open, for the proofs: in a test that is itself a value (`t = i / 3 < 2`) the quotient stays whole where it reads
  a coordinate, and a float where it reads a loaded number.
- "a loop that may start below nought": the lowest value the start can take, from the bounds of the trips and
  sizes it reads; refused where below nought and where it cannot be told (a loaded start, `N - M..N`,
  `N - 2..N`). Of 1,460 random kernels of the proofs' sizes test 42 lose their key to it.
- No key of a stored kernel moved (5,160 texts, 4,110 groups, 83 refused, before and after). The search at a
  large count, now drawing quotients in values and such starts: 850,210 kernels, 176,886 pairs, no wrong join.
  Store version 66.

**On `ecb49d472` (the five faults mended), on the VM:** the whole suite (s66) has 844 distinct red tests; against
the run before, none newly red and none newly green. The stored kernels: 1,635 of 1,642 with a key, 1,632 groups,
the same two joins, none gained or lost; 61 s in all. Fresh kernels: 477 of 479 with a key.

**A trial restamp of the realization corpus** (on the VM in a copy of the tree at `2b71aadd8`; nothing of it is
committed): 13 minutes; 243 case files restamped, 22 refused. 16 are refused because the restamped case no longer
realizes where its name says it does (two softmax and sinkhorn cases for sm_70, three recurrence cases, the
gate/up cases, two GDN convolution cases, two NVFP4 requant cuts, a packed block scales case, a fused norm with an
escaping residual, a rowless grouped pair), and 6 because a schedule key names no site of the fresh kernel (three
GDN recurrence joins, two head-major views, a recurrence step convolution). Those 22 are findings about the
compiler, not about the files.

On the restamped copy the two corpora have **105 red nodes where the suite has 526**: 421 cleared by the restamp
alone. Of the 105, 20 are of one test (no corpus row is of a kernel the compile never forms) and the rest are the
22 refused cases, two or three nodes a case. So with the restamp the suite would stand near 420 red.

**Rulings of the proofs session on what is above:**

- A quotient in a test that is itself a value: the line is by the types of its operands. In a test, as in an
  index and a range, `/` of two whole numbers is the whole quotient (a coordinate, a size, a loaded whole number
  alike); with a float operand it is the float quotient. The loaded whole number is made to follow it, three
  tests (with the sub-agent in the key's files). For later, with the restamp: a writer that spells the whole
  quotient `//` in an index and a test too, so `/` has one meaning; it moves texts and no keys.
- The 16 cases of the trial restamp that no longer realize are read one by one before any restamp is committed: a
  case that stops realizing is a lost capability, not a stale file. The 6 whose schedule key names no site of the
  fresh kernel are the correspondence of loops again, and go with lowering from the stored body. A sub-agent in a
  worktree is reading all 22 by root cause.

**From the proofs session, on the lookup from the stored body and on `main`:**

- The wrong extent is not on `main` in anything checked: two loops of one name and two extents in the body the
  lift receives, none in 8,101 kernels of the ten hardware goldens nor in 1,754 of the 24 recipe goldens. The
  stored rows stand. Not covered: 352 stored kernels that are pieces of a parent's tile and never lifted
  themselves, and a model with no golden.
- **No key can say which loop is which: one-to-one is false.** Of 113 of the 146 pairs of other roles it
  reproduced, 79 have a different number of loops (the stored body sums k and v in one loop, the fresh one in a
  loop each). So respelling a row is out and the stored body is the way.
- **A cheap gain first:** rows name a place in the tree of folds (`TILE@map.1/inner`), not a loop. In 22 of the
  113 pairs every fold is at the same place and a tile takes the same two loops; a row applies there as it stands
  and the check of roles turns the pair away for nothing.
- **What decides how much the stored body buys: most of the evidence is cuts.** 82 of the 113 stored kernels have
  one and 83 of their 93 rows hold no schedule. Of 39 smaller kernels with cuts, none of the stored bodies offers
  all its own cut names on this branch. So "found by the key" is not yet "its rows apply": 305 of 485 found is not
  305 with evidence, until the cut's names are matched again (the cut's reading, `normalize/outline.rs`, is where
  that lives). To be counted before the lookup is built.
- On `main` normalization refuses a kernel that reads the loop variable as a value (`v = i / 3`, `v = i // 2`):
  "a fusion subroutine must define its result". This branch takes them (the form case passes).
- Stretches and turns on the decided key add nothing; digits add 116 matches. The proofs drop their statements
  about kept trips, stretches and halving; `stretches.json` and its 57 pairs stay.

**A quotient in a test goes by the types of its two sides** (`46a5f8026`, pushed): in a test, an index and a range
`/` of two whole numbers is the whole quotient and the same operation as `//` (a loaded whole number made it a
symbol of its own before, so `n / 2 < 2` did not meet `n // 2 < 2`, nor `X[n / 2]` `X[n // 2]`; and `i / 3 < 2`
had another key than `i // 3 < 2`, though both were read whole). With a float side, and in a value, the float
quotient. No key of a stored kernel moved. Store version 67.

**On `a20308f15` (the float quotient and the start below nought), on the VM:** the whole suite (s67) has 843
distinct red tests, none newly red, one newly green. No stored or fresh kernel loses a key to the refusal of a
start below nought: stored 1,635 of 1,642 with a key, the same 1,632 groups, no key moved; fresh 480 of 482.

**The 22 cases the trial restamp refused, read by root cause** (a sub-agent in a worktree; its one mend is merged,
`5033a4908`). All 22 realize on `main` (checked at the merge base), so each is a capability this branch lost.

| Cause | Cases | State |
| --- | --- | --- |
| 1a. The nests of two outputs stand side by side, so the lift finds no loop around all of them and no grid (`place.free` empty; only `WORK` offered where `main` offered `REDUCE`) | fused-add-rms-norm-escaping-residual, bf16-rowless-grouped-pair; a part of 9 more | **mended**: `lift_kernel` runs the nests as one over the loops they share before it picks the free axes (the join a state's nests already took); a kernel with a recurrence is left out |
| 1b. Two folds over one range in one cell stay two folds (`(x @ wg) * (x @ wu)`: `main` lifted one fold with two states, here two folds and no mma tile) | three gate-up, computed-a-gate-up, fp4-tma-w4a4-two-channel, mma-fp4-packed-block-scales, both nvfp4-gate-up-requant | not mended; a prototype of 35 lines (a monkeypatch in the scratch folder) clears these 8 and 7 red tests of the suite, nothing newly red in 15 test files |
| 1c. The binder builds around the first term that is no slab; `main` put reductions ahead of the sweeps, here the source order stands | both head-major-views (with 1a and 1b they realize with no key dropped), the three gdn-recurrence | not mended |
| 1d. gdn-recurrence only: its size-one row is not bound here, and 1a pairs loops by position | the three gdn-recurrence | not found which decides |
| 2. The restamp takes the first cut whose pieces read and write alike, a wrong one, and drops the rows | softmax-pair-join-sm70 | not mended; with the right arm by hand and 1a, 1b it realizes, its two rows respelled |
| 3. One value at a fixed cell is another subroutine in the cut's reading (`outline.rs`); a `select: x when true` is not simplified; a workspace's type moved to after its rounding | both gdn-conv | not mended |
| 4. The roll is not built | sinkhorn-two-chains-sm70, recurrence-mma-tile-over-the-sweep, recurrence-step-convolution, and by its stored body recurrence-solve-launched-once-a-step (its restamp did not finish in 170 s) | known |

The six of the second group do realize once their keys are dropped, but for five the sites are gone because the
kernel lost its grid: restamping them away would hide a lost schedule. The mend of 1a moves the identity of lifted
kernels with two outputs (not counted over the golden; the lookup is run again on it).

**For the owner: 1b is a join of sibling folds, in the lift's reading.** `main` had it in the normal form
(`merge_sibling_reduce_loops`), which his design took out with every rule of a sibling loop. The lift still needs
one fold with two states for a tile of two products of one operand. Built as the prototype it is a rule with its
own conditions (two fold loops of one extent, neither stores, what the second reads between them moved ahead), in
the lift and not in the normal form. Not built.

**On `0e1d52a20` (the lift's grid mended, the quotient in a test), on the VM:** the whole suite (s68) has 840
distinct red tests, none newly red, two newly green. The lookup on 485 fresh kernels: its own row 125 (121), taken
by the key 43 (42), a stored kernel of its key in other roles 141 (146), no stored kernel of its key 171 (174), no
key 5 (2).

**A fault of the lift's grid mend, found by the key: one kernel reads a name out of its scope.** Program 155 (a
GDN layer, 52,460 lines) had a key before the mend and is refused with it: "a name with no value". In its lifted
body a statement inside one loop reads a value that is bound inside the sibling loop after it. So the join of the
nests wrote a wrong body for that kernel. Back with the sub-agent that made the mend: the cause, a small red test
(every name a statement of a lifted body reads is bound in scope ahead of it), then the mend or a narrower one.
Until it is in, a lifted kernel with two outputs is not to be trusted on this branch.

**Rulings and advice of the proofs session on the above:**

- The four `# same` pairs of `one_or_two.loop` that get two keys become `# same or two keys`: a quotient of a
  quotient of a loaded number; a value that no longer carries that it fits f16 once a sum ran over it; a round
  trip of an i16 through f32; a rounding that does not move through a minus or a maximum. Lost matches, no join.
  No law is added now; the first one wanted is the round trip through a type that holds every value of the first.
- The check that every name a statement of a lifted body reads is bound in scope is run by the lift on every body
  it writes, not only in a test (with the sub-agent).
- **Two folds as one fold with two states.** Legality (Lean): a fold of several values over one range is the list
  of the folds of each, with the one condition that neither reads the other's running value. The key needs
  neither form: it reads each fold apart, so one fold with two states and two folds have one key, and the join is
  no step of the normal form. Which form a kernel is lowered from is the owner's fusion design, which already
  answers it: nests share every loop they may share, a join needs a map between loops and extents are a source
  of it, no size or cost decides, a later cut removes work a sharing adds. So the build is not the prototype's
  rule with its own conditions but **the general join of loops of equal extent, to fixpoint, legality the only
  test, in the lift's reading**, with the scope check run on its output and the key left reading each fold apart.
  For the owner to confirm. If too large for one step, the 8 cases stay red with their cause; the narrow rule is
  not landed.

**Decided by the owner, 2026-12-29: "Build general join".** The general join of loops of equal extent, to
fixpoint, legality the only test, in the Tile lift's reading; the prototype's narrow rule is not landed. With the
sub-agent that read the refused cases, after its mend of the scope fault: one mechanism with the join of the
nests, the scope check run on the joined body, tests red first (pairs that must join, pairs that must not), and
the join kept a reading for the grid, the placement and the tiles so that a kernel's exact identity and key do not
move with it; where that is not clean, the counts of what moves.

**Decided by the owner, 2026-12-29, in the proofs session's window and relayed: "Use symbolic key".** The
symbolic key replaces the numeric one. The design, from the proofs session (`symbolic-key/report.md` in its notes;
prototype `origin/claude/symbolic-key-2aee17` at `31cad39b5`):

- A value is a symbol in one canonical form: a sum of terms with exact rational coefficients, a term a product
  of sorted factors, a product of sums not multiplied out; an atom is a trip, a size, a carried state, a load at
  symbolic coordinates, a quotient, a maximum over a set, an opaque operation, a rounding to a type, or a fold.
- A colour for each buffer and size spreads through the values and back until none comes apart; buffers still
  tied are tried and the least text is the key; buffers are numbered in that order.
- The key is the text of what the kernel stores; a 128-bit hash finds candidates and the texts decide. A size is
  a symbol: one run, no table of sizes.
- Four rules on a sum's loop go inside the key and rewrite no body: shifted, turned, cut, two loops changed over
  (a sum from `a` to `b` is `S(b) - S(a)`). Not in: taking the last trips off a sum; digits of a sum's loop.
- Digits of a store's loops stay a step ahead of the key. Short loops are written out up to 8 trips.
- Every mend and test of the numeric key carries over, since the reader is shared. What goes with the numbers:
  the prime of the hash, the refusal of whole numbers past 9e15, the four words, the run ahead with sizes free.
- Tests first: the proofs' files by their marks, the crate's search with both judges, the stored kernels' groups
  (the same 1,632 or each difference read), the form cases by key. Pairs of one kernel that had two keys and now
  get one are reported so the proofs' files move them.
- The restamp comes after this key is in, once. The lookup from the stored body and the general join in the lift
  are not changed by it.

With a sub-agent in a worktree (branch `symbolic-key-port`): a port by hand onto this branch's reader, in stages
that each leave the crate green; the store keeps the hash in its key column and a text column decides on a hit.

**The lookup: the owner left the choice here ("Pick some decision", 2026-12-29). Taken: count first.** How many
fresh kernels get measured rows that apply, by stage of the lookup: the sites of a stored kernel's perf rows and
the arms of its routing rows, asked of the fresh kernel as it stands, and of the stored body lowered today. A
sub-agent writes the script (it changes nothing in the tree); the run is on the VM. What is built next follows the
count: the pairs in another order whose rows apply as spelled, then the stored body with its numeric guard, then
the cut's names.

**Decided by the owner, 2026-12-29, in the proofs session's window and relayed: "Yes, tell solver to put it
back"**, on his geometric algorithm for joining loops. It corrects how the general join is built: not a new joiner
and not the narrow rule for two folds, but the algorithm that was deleted on 12-27 and 12-28 with the steps that
served one written body.

- What comes back: the cover and the count for the parts of a loop (`normalize/cover.rs` as of `a1c3c772b^`), all
  or nothing; the loop tree (`normalize/levels.rs` as of `0eba232ce^`; it gave the old form's loops on 1,948 of
  2,060 golden kernels); and the part never built, the loops of a sum, read off the cells its operands load, so
  that two folds over one range share their loop (one condition: neither reads the other's running value).
- Where it lives: a reading of a body for the lift and the schedule, an exported reading of the crate that no
  entry point of normalization calls, in the place of "the nests of a kernel as one over the loops they share"
  (`713e23939`, `d33533a20`). Legality is its only test.
- What does not come back: turning a loop, reordering for a canonical text, the reading of a cycle, one final
  form, any tie-break for the text.
- The key stays blind to it; held by a test that a body has one key before and after the reading.
- Guards on its output: every name read is bound in scope; `loops_apart`; the cells stored are those Loop IR
  says; the corpus's answers on the CPU.
- To report: the 22 refused cases again by cause, kernels with a grid before and after, the old count of loop
  trees, the stored kernels' keys unchanged, the suite, lines back against lines replaced.

With a sub-agent in a worktree (branch `loops-shared`): the crate half first (the three parts, the reading, tests
of pairs that must share and pairs that must not), then a hand-back, then the lift. The general join queued with
the lift's worker is withdrawn; that worker finishes the scope fault and the scope check only.

**For information, from the proofs session (the owner in its window, 2026-12-29): "Let's try the join on key's
canonical form. Run an agent to design the algorithm, and prove that this algorithm joins all that key sees
through."** A join that reads a body depends on how the body is written; a join run on the key's canonical form,
every tie broken by the key's own order, gives a nest that is a function of the key. Then a fresh and a stored
kernel of one key would be one text and a stored row would apply as spelled. Another session designs and proves
it (`join-on-key/` in the proofs' notes). Both workers here stay as they are: the join on a body is ordered and is
what the other is measured against. The count for the lookup also says, for each pair of one key, whether the two
bodies differ only in the order of statements or in which sums share a loop.

**From the symbolic key's author, passed to the port's worker** (`symbolic-key/handoff.md` and 45 pairs in
`handoff-pairs.json` in the proofs' notes, each to be a crate test held to the right answer):

- Port its values, folds and labels, not its reader: three things this branch's reader gained are wrong joins on
  the prototype (a call remembered under the wrong recurrence; a loop in a subroutine a short recurrence calls;
  `i / 3` and `i // 3` in a value).
- Each loop gets a symbol of its own while reading and is numbered when its fold is built.
- Three rules on a sum's loop, not four: shifted, turned, cut. "Two loops changed over" is left out (stored
  kernel 676 takes over a minute with it, under half a second without; it adds no form case); the refusal where
  two loops changed over would take one number stays.
- Short loops: written out only while the product of the trip counts down to a statement stays within 128. The
  number is its measured pick (form cases with one key 399 to 390 of 445; the stored kernels group as before;
  kernel 61 from 12 s to instant). **A limit that is a number is the owner's to confirm:** the worker reports the
  count with it and with today's rule.
- A limit that refuses where many buffers are all alike (a sum of 32 equal buffers takes about 10 s to label).

**The scope fault of program 155 is mended, and the lift checks every body it writes** (`994c0bc04`, merged as
`faff53152`; a sub-agent, checked here by the crate's tests: 241 pass, the six old red).

- The cause was older than the grid mend, which only exposed it. A lowered term binds a value where each reader
  stands, so a loop may bind a name again, behind a read, that the scope around it already holds. Where stores of
  other nests stand between the stores of one loop, `in_store_order` runs the loop once for each group and prunes
  each copy to its stores; the pruning (`Body::cut`) took the inner read for the loop's own later definition and
  dropped the outer one. `Body::cut` now keeps a definition that a block reads ahead of its own.
- The check: `_in_scope` in the lift, on both exits of `lift_kernel`, over `Body.unbound_reads()` of the crate; a
  `RuntimeError` that names the stored buffers, the statement and the name (not a `ValueError`, which the cut and
  the restamp catch). The rule is "bound ahead of it": a card runs in order. 16 ms on program 155. It fired on
  none of 192 lifts of 15 two-output corpus cases, 1,394 lifts of 37 test files, and 455 lifts of 404 of the 426
  program groups of the golden. Not checked: 22 large programs (100, 102, 103, 154, 156, 186, 196, 197, 198, 202,
  204, 421, 422, 425 to 433), to be run on the VM.
- Program 155 has a key again. Test files as before: nothing newly red.
- Not mended: `LoopOp` refuses a body that binds a name again in an inner scope, and the CPU backend builds a
  `LoopOp` from `loop_body`.

**What that worker's own general join showed before it was withdrawn** (kept as a patch in the scratch folder,
`triage/general_join.patch`, not to be merged; for the worker that puts the geometric join back):

- It goes in `lift_kernel` right after `written_out()` and ahead of `canonical_free_axes`; later the free axes are
  chosen for each nest apart. A kernel with a recurrence joins in `_over_shared_loops`, once its states are
  buffers.
- `loop_body` cannot stay unjoined cleanly: it is lowered from the same term the placement and the tiles read, so
  an unjoined one needs a second term carried through the twist, the cuts and the splits. The lowering to Kernel
  IR reads only the term and the placement.
- What moves, on 200 fresh kernels (29 with several outputs): no key; the exact identity of 28 kernels with the
  grid mend, of 48 with the general join.
- All 8 cases of the two-folds cause realized and 7 red tests turned green. Still missing after it: the binder
  builds around the first term (head-major-views); three keys of gdn-recurrence have no site.
- A joined term can have few distinct terms and very many paths (9,268 and 66 million on program 155): three
  walks had to visit a shared term once, and the lift took 24 s against 6.7 s. A rule in the free axes read a
  loop where it meant a fold.

**The count for the lookup: which fresh kernels get measured rows that apply** (the script and its tally are in
the scratch folder, `usable/`; run on the VM on the tip with the grid mend; 470 fresh kernels of 418 program
groups, 21 groups did not finish in 15 minutes).

| Stage | Kernels | Stored kernel has schedule rows | all their sites offered by the fresh kernel | Stored kernel has cut or split rows | arms offered by the fresh kernel |
| --- | --- | --- | --- | --- | --- |
| Its own row | 125 | 106 (126 rows) | 106 | 18 (22 arms, all `REDUCE`) | 22 |
| Taken by the key | 43 | 28 (28 rows) | 28 | 13 (13 arms) | **0** |
| A stored kernel of its key in another order | 133 | 18 (19 rows) | 18, as spelled | 92 (99 arms) | **0** |
| No stored kernel of its key | 167 | | | | |
| No key | 2 | | | | |

- **A row applies today for 145 of 470** (117 with the perf rows held to this compile's sizes, regime and
  catalog). Taking the kernels in another order with their rows as spelled adds 18. **Lowering the stored body adds
  none**: every question has the same answer on the stored body lowered today as on the fresh kernel.
- **Every schedule row met names sites the fresh kernel offers.** The loss is the cuts: 112 stored arms on 105
  kernels found by their key, **none offered by name, on the fresh kernel or on the stored body**. A cut's name is
  what the cut's reading gives its subroutine, and that reading was rebuilt here. For 6 of them a compile still
  prices a cut on offer from its pieces' own rows.
- How the two bodies of one key differ (counts of statements and loops only; it sees no coordinate): of 176
  pairs, 66 in the order of statements alone, 12 in which folds or stores share a loop, 98 otherwise; of the 98, 71
  hold the same kinds of statement in other numbers (the first difference a count of multiplications in 78:
  repeated work). The stored body has more loops of several folds in 34 pairs, the fresh one in none.

**Decided here (the owner: "Pick some decision"): lowering from the stored body is not built.** It buys nothing
measurable today. What pays is the cuts' names: either the restamp respells an arm by its pieces (it matches
pieces by what they read and write today), or a routing row is found by the pieces' keys and not by the arm's
name. The 18 kernels in another order with schedule rows wait for the symbolic key, whose order of buffers would
make their roles one.

**The cover and the loop tree are back as one reading, `loops_shared`** (merged as `0b48134c2`; a sub-agent, the
crate half; nothing calls it yet; the crate: 245 pass, the six old red).

- The cover (`normalize/cover.rs`, the algorithm as of `a1c3c772b^`) and a caller written new (`parts.rs`): all or
  nothing; as many points as the parts together, no two overlapping, no part that loads its own buffer.
- The loop tree (`levels.rs`): the old file only said which stores share which loops and made no body. Its ideas
  are kept (ties by a buffer's coordinate, ties ahead of equal extents, the most widely shared loop outermost) and
  it now works on the body's own loops, scope by scope, until no two can be joined. For one kind of loop the
  fewest loops; across kinds a fixed pick with no search.
- The loops of a sum: fold loops are tied like store loops, by the cells their operands load. Two folds join where
  the second reads no total of the first and nothing between them has to stand in the middle; the order of cells
  is asked of the solver. A fold's loops change order only where its operation is associative and commutative and
  no trip reads the running value.
- Left out: cutting a loop into digits to meet another nest; halves of one sum added together; turning a loop and
  any canonical order; splitting a loop given whole; loops over a window and loops that step are never joined.
- Guards on every body it returns: cells stored a buffer equal, values equal by the run over every cell and by a
  run in the order written, no name at two extents, a second reading changes nothing, and an error where the body
  made reads a name out of scope. 36 fixed bodies (pairs that must share, pairs that must not), random kernels.
  A fault found on the way and mended: two loops with a `minimum` in their end and other starts taken as equally
  long.
- On 3,270 stored bodies: 893 share loops, from 27,015 loops down to 11,191, no error; with sizes shrunk, 916 of
  957 store the same values and none differ (31 too long to run, 10 not runnable by its runner). The 52,460-line
  kernel takes about 1 s, 2,453 loops to 107.
- **Keys:** of the 893, 818 keep their key under the numeric key and 73 differ (four read: a fold with a fold
  inside it changed place or company, the known gap of numbering a loop by what its fold reads). Five test bodies
  differ, all loops written in parts.
- To know for the lift: sharing can add work (in one stored kernel a loop of 256 columns moves outside and the RMS
  sum ahead of it is computed again for each column), which the design leaves to a later cut; a fold can join a
  grid loop of its length, so one loop both stores and folds; two joined folds each keep their own load of one
  cell.

The second half is with the same worker: `lift_kernel` takes the reading in place of the join of nests, with the
corpus cases, the counts of identities and keys that move, and the kernels with a grid.

**The symbolic key decides** (merged as `abaa92208`; a sub-agent, eight commits; checked here: the crate 267
pass, the six old red; the replay of the proofs 6 of 6; clippy and fmt clean; pushed).

- Ported: values, folds and labels (`fingerprint/symbol.rs`, `fold.rs`, `order.rs`), on this branch's reader. Each
  loop has a symbol of its own while it is read and gets its number when its fold is built (room for 56 open
  loops). Three rules on a fold's loop: shifted, turned, cut, for sums and for maxima; a carried state is only
  shifted and cut. Labelling refuses after 1,500 readings ("too many buffers that nothing tells apart"; sixteen
  equal buffers pass, no stored kernel takes more than 26). Coefficients are two machine words or a long number
  (`ratio.rs`; new crates `num-bigint`, `num-integer`, `num-rational`).
- Dropped from the prototype: its probes, switches and measuring code, the rules for digits and for written-out
  trips, the joining of cut stores, "two loops changed over". Kept for the run over every cell: the numbers modulo
  the prime and their labelling. The refusal of whole numbers past 9e15 stays (bounds of trips are `i64`).
- **Wrong joins of the numeric key that the handoff pairs showed, mended:** a fold that starts from its first
  update, a fold that starts again in every trip, a loop within that goes on with the fold; the first was in the
  run over every cell too. Faults of the reader, not of the numbers; no stored kernel had one.
- The pairs of the proofs: no pair of two kernels has one key, every line as before, but "one kernel a key may
  tell apart" of the stretches goes from 1 of 8 to **6 of 8 one key** (a loop turned; two buffers, one of them
  turned; a matrix product with the loop inside turned, and with the outer loop turned; a load at the sum of both
  loops with the loop inside turned). The 44 handoff pairs are crate tests.
- The search (a fifth family: folds that two loops update; a check that a key follows no name): 30,000 draws, 6
  seeds, no wrong join. With 13 mends taken out in turn, 11 are found again; "an unknown end settles a test" has
  nothing that catches it.
- Stored kernels (3,270 distinct texts over all cards): 3,235 with a key, 2,584 groups, the same groups and
  refusals as the numeric key; 14.2 s to 7.7 s of CPU. On six stored kernels, rewriting a finished sum once more
  gave another text (a match that can be lost, not traced).
- Form cases with one key: 393 of 450 with the numeric key, 396 now (7 gained, all recurrences and walks; 4 lost
  to the bound on short loops).
- The store: `key` holds a 128-bit hash of the text, a new `key_text` column holds the text and `same_as` asks
  for both. Version 68. `Fold::key` of a term goes through the same entry and is a hash of the symbolic text.

**For the owner: the bound on short loops is a number.** A loop is written out only while the product of the
trip counts down to a statement stays within the bound (`COPIES` in `free.rs`, 128 in the code).

| Short loops | Form cases with one key, of 450 | RTX 5090 CPU, 1,642 kernels | Dearest kernel | Text | Stored groups |
| --- | --- | --- | --- | --- | --- |
| Numeric key, before | 393 | 10.9 s | 0.99 s | none | 1,632 |
| Up to 8 trips whole, no bound | 409 | 9.1 s | 0.80 s | 11.2 MB | the same |
| Bound 256 | 398 | 6.0 s | 0.25 s | 6.9 MB | the same |
| Bound 128 (in the code) | 396 | 5.0 s | 0.26 s | 5.6 MB | the same |
| Bound 64 | 385 | 4.7 s | 0.28 s | 4.8 MB | the same |
| None written out | 344 | 2.8 s | 0.16 s | 2.2 MB | the same |

In this port no kernel is slow without the bound (the dearest takes 0.8 s), and without it no form case loses a
match it has today.

**For information: the design of a body written from the key** (the owner in the proofs' window: "the loop
fusion based on symbolic key + volume minimizing optimization post-processing"; "minimize the volume, i.e. loop
dims. Recomputation is fine, scheduler handles that"). Reported by another session (`join-on-key/report.md` in
the proofs' notes; a model in Python on the key's text, `origin/claude/join-on-key-model`; nothing built in the
compiler, no speed measured). What is built and when is the owner's.

- The design: read the loops off the key's text; of all nests that fit the text take the one with the fewest
  loops, each running only the trips the key asks for; ties to the order of the text; recomputation not counted.
  Lean (#1890): any nest that fits the text computes what the text says.
- One body for one key: of the golden's programs lowered with `89254c448`, 315 fresh kernels have the key of the
  stored kernel for the same outputs, and all 315 get the same body from both sides, letter for letter.
- Against this branch's body on 453 fresh kernels: fewer loops in 195, the same in 185, more in 73. 157 written
  bodies do not come back with their key (31 a value rounded twice to one type; 121 the direction, origin, digits
  or order of a loop, 33 of them a miss of the key, which numbers a loop a store goes through by its place in the
  nest). 47 kernels are not written (29 recurrences). 125 written kernels do more than twice the stored body's
  operations, at most 1,024 times; 340 less than half.
- **Cuts named by the key**, which answers the 112 dead cut arms: take the value a cut makes as a kernel that
  stores it at its free coordinates, and use that kernel's key as the cut's name, so the name of a cut and the
  key of its piece are one thing. On the stored cuts, of 263 pieces that read only what their parent reads: 212
  found in the parent by the key of the value as it stands, 253 if coordinates read only as `512 * a + b` count as
  one coordinate. It names this the smallest useful step, buildable first and alone.
- Its plan for the compiler: the writer behind `normalize_body`, in place of fusion's loop matching and of the
  join put back for the lift, with the check "take the key again; if it differs keep the body that came in"; one
  restamp, about half the kernels get another nest (746 of 1,595, 432 with rows that would have to be recorded
  again); recurrences and windows keep the body they have.

Both workers here stay as they are until he rules: the geometric join on a body is what this would replace and
what it is measured against.

**Decided by the owner, 2026-12-29: "No bound. Loops of up to 8 trips whole: 409 form matches, 9.1 s, 11.2 MB
of text".** The bound on the product of the trip counts comes out of the key, the mechanism with it; with the
port's worker. The store's version moves by one.

**Decided by the owner, 2026-12-29, in the proofs' window and relayed: "1. Yes 2. Wait for the new key-based
fusion algorithm".**

1. **A cut is named by the key, built now.** The name of a cut's arm is a function of the key of the value it
   cuts at, as a kernel that stores that value at its free coordinates (and of its pieces' keys where a piece
   reads another piece), not of the subroutine's spelling; the part that says which store follows the key's order
   of buffers. A stored arm gets its name by key in the store, from the keys of its pieces, so stored rows meet
   the new names with no restamp of the files; the golden format gains no field; the store's version moves. The
   test of success is the count: 112 stored cut arms on 105 kernels found by their key, none offered today. With a
   sub-agent in a worktree (branch `cut-by-key`), tests first: one kernel under two namings and two orders of its
   statements offers the same arm names.
2. **The writer from the key does not go into the compiler now.** `loops_shared` and its lift half go on as
   ordered; fusion's own code is not changed for the writer; nothing is restamped for it.

To look at when the suite is in: six stored kernels where rewriting a finished sum once more gives another text
(a lost match; "the canonical form of a canonical form is itself" can be a crate test over every stored kernel).

**The bound on short loops is out** (`1e42a5107`, merged as `1f62cbb94`; the crate 267 pass, the six old red;
the replay 6 of 6). A correction to the row the owner chose: the "no bound" run had a limit of 9,999,999 copies
that still held kernel 676 back. With no limit at all: RTX 5090 CPU 9.8 s (reported 9.1), the dearest kernel
1.28 s (reported 0.80; the numeric key's dearest took 0.99 s), text 11.2 MB, form cases with one key 409 of 450
as reported. Over all cards: 3,270 texts, 2,584 groups, the same groups and refusals, 13.0 s, 14.8 MB of text.
Store version 69.

- "An unknown end settles a test" is caught by a test now.
- A finished sum rewritten once more gives another text on six stored kernels: the cause is found and not mended.
  Which side a test of the trip is held from (`x < 0` or its opposite) is chosen by a hash, the hash changes when a
  loop around takes its last number, and the test then offers another place to count the loop from. Letting each
  test offer both sides moved no group but made 18 kernels change when rewritten, so it was taken back. A match
  that can be lost; nothing joined.

**The symbolic key on the VM** (on `abaa92208`, with the bound of 128 still in): the stored kernels of the RTX
5090 golden, 1,635 of 1,642 with a key, 1,632 groups, the same groups as the numeric key, none gained or lost;
34 s in all at 24 at once (53 s numeric), the dearest 7.8 s there. Fresh kernels: 477 of 479 with a key. The
lookup on 485 fresh kernels: its own row 125, taken by the key 43, a stored kernel of its key in other roles 141,
no stored kernel of its key 174, no key 2: as under the numeric key. The 141 stay because a kernel's roles still
follow the order of its body, not the key's order of buffers.

**A wrong join of the key, found by the session that designs the writer from the key** (on `527995bab`): `X[2 *
((a1 < 4 ? a0 : 0) / 2)]` and `X[a1 < 4 ? a0 : 0]` have one key, and read cell 0 and cell 1 at `a0 = 1, a1 = 0`.
A choice between two whole numbers is typed with no operation named and comes out a float, so a `/` on it is an
exact ratio where it is the whole quotient. With the port's worker: the pair red first, the mend at the cause,
the search made to draw such a choice, the store's version. About 200 texts of the stored RTX 5090 kernels change
with the mend (roundings to f32 that were never in the kernel go away); the groups are to stay.

**The suite under the symbolic key** (s69, on `abaa92208`, the bound of 128 still in): 847 distinct red tests
(840); on tests both runs finished 9 newly red and 2 newly green. The 9: eight in
`test_one_form_per_computation.py` (respellings that no longer come to one key) and one in
`test_fold_loop_stores.py`. Being run again on the tip without the bound.

**The lift takes `loops_shared`** (a sub-agent, branch `loops-shared` at `6ea962b67`; to be merged after that
check). The reading runs in `lift_kernel` right after the written-out form and ahead of the free axes, in place of
the join of nests; running sums are read as folds first; a recurrence's body ends with it too. The old join stays,
private, for a state's nests only (a state and a value kept of its step wait on each other until they are one
loop; replacing it turned five kept-value tests red).

- Corpus, all 265 cases restamped in memory: 245 realized before, 253 now. The 8 two-folds cases realize; none
  lost. Still not: both head-major-views (the binder builds around the first term), the three gdn-recurrence (one
  key with no site), softmax-pair-join-sm70 (the restamp leaves it no rows), both gdn-conv, sinkhorn-two-chains,
  three recurrence cases.
- On 194 fresh kernels: exact identity changes for 34; the key for none under the symbolic key; a grid for 192
  (191). On 893 stored bodies whose loops get shared the symbolic key differs for 67 (73 numeric); cause not
  found, small bodies kept in the scratch folder (`loops_shared/k1.loop` and on).
- Added work is real: one stored kernel goes from 1.76e9 to 1.52e11 fold rounds (86 times), with as many cuts on
  offer as before; in a small pair of RMS norms the sums run 32 times as often and cutting both brings them back
  (a test). Whether a pick takes those cuts with nothing measured is not checked.
- The lift on program 155: 7.3 s before, 20.2 s now; three walks visit a shared term once.
- Of 746 tests run on both sides, 76 red before and 67 now; none newly red.

**The 9 tests newly red under the symbolic key came from the bound on short loops.** Run again on the tip
without it: the two files have 10 red (11 under the numeric key, 19 with the bound), none that was not red under
the numeric key.

**Merged since, tip `ebf1920bb`, store version 71:** the lift's reading of shared loops (`02b1dd3ca`), the mend of
the choice's type (`03243c79d`), cuts named by the key. The crate: 269 pass, the six old red; the replay 6 of 6.
The whole suite (s71) and the full count of cut names run on the VM on that tip.

- **The choice's type.** A choice has the type of both its arms, whichever is taken. It was a wrong join in the
  key, in an index and in a test; a settled choice beside a float was a second one; the run over every cell had a
  fault of its own there. The search drew no choice between whole numbers and does now. It also found that making
  a key could panic on one drawn kernel; mended. 251 of 3,270 stored texts change, the same 2,584 groups.
- **Cuts named by the key.** `value_name` (`passes/tile/_cut_name.py`): `v_` and 12 digits of the key of the
  value as a kernel that stores it once a cell; an output region is `store.b<n>` by the parent's key; a value with
  no key keeps `s_<hash>`. A stored arm gets its name from its pieces in the one importer; the golden format is
  unchanged. Of the 499 stored `PLACE` arms, each on its own parent lowered today, 472 are offered and 462 of
  those mint pieces with the stored keys. The 27 others: 11 outputs that are one region today, 6 values that are
  no seam today, 5 a value the parent computes twice in two spellings, 3 a bare `PLACE=cut`, 1 two alike outputs,
  1 not found out. 721 lines more under `emmy/`.

**Six lost matches of the key, found by the session that designs the writer from the key** (`join-on-key/misses.py`
in the proofs' notes): a loop run from its other end where an index has a test of the trip; a choice of counted
numbers not multiplied out; a start that is no number; `where` with its test turned; a sum not cut where a test of
its own trip turns; a sum of `x + 8` over an i64. With the key's worker, each a red test first with near misses.

**Decided here (the owner left the lookup's course to this session):** a kernel found by its key whose buffers
stand in another order reads the stored kernel's ROUTING rows, whose arm names no longer follow the order, and
not its perf rows, whose places may be other folds there. With the cut's worker.

**From the proofs session on the key's lost matches** (part 6 of `join-on-key/report.md`): one commit each, held to
the search with both judges, the proofs' files and the time over the stored kernels. F (a sum cut where a test of
its own trip turns) is wanted: the assertion that asks for two keys there records a limit. If F costs much time
or text it is left out and reported. Two more for the list: `(a < 32 ? a : 0) < 16` where `a < 32` holds, against
`a < 16`; `1 - (x == y)` against `x != y`. A pair to hold to two keys: over `0..N`, `i // 4294967296 < 2147483648
? X[i] : Y[i]` against `X[i]`. To be looked at first, since it could be a wrong join: whether the text states the
range of each place of a recurrence.

For the restamp: of 463 fresh kernels 344 have a stored key. Of the rest 112 pair with a stored kernel of the same
outputs, and in about 90 of those the lowering has changed since the golden was stored (`sigmoid`, `relu`,
`square` as formulas; other roundings), so they are re-keyed under any key.

**Two questions open on the lift's reading of shared loops**, with its worker:

- The 67 of 893 stored bodies whose symbolic key differs after `loops_shared`: a match the key misses, or a
  shared body that computes something else. Each is compared by values, stored body against shared body. **One
  that differs is a wrong kernel, and then the reading comes out of the lift until it is mended.** Those with the
  same values are grouped by the first place the texts differ, and counted again when the key's lost matches land.
- Whether a greedy compile with nothing measured takes a cut that removes the added work of the kernel that does
  86 times the fold rounds. The owner accepts recomputation because the scheduler handles it; that is not shown.
  No gate comes of the answer: with no cut taken it is the cut's or the prior's problem.

**A likely cause of the 67 moved keys, not checked on them** (from the join-on-key session, its case L): two
sums over one range, only one of which reads the trip by its digits, have one key in one loop and another in a
loop each. The guess is that a shared loop is cut into digits for both. Whether a loop is cut has to follow from
what each fold reads by itself. With the key's worker, ahead of the other lost matches; the comparison of the 67
by values goes on all the same.

**The two questions on the lift's reading, answered** (its worker, on the merged tip; nothing on a card).

- **No wrong kernel found; the reading stays in the lift.** 65 of 893 bodies change key now. All 65 store the same
  values as the stored body, on real numbers in the written order, NaN and infinity exact; the run over every cell
  agrees on the 57 it could tell. Limits: five ran only with every loop at two trips or fewer (`rtx5090:66`,
  `1632`, `1637`, `v100:1464`, `1466`), and with one fold changed on purpose the runner saw it in 56 of 65.
- By cause: 26 a store's loop cut into digits because its new neighbour reads the trip by `/ 128`; 23 a sum's loop
  cut the same way; 16 choices and tests of a trip, with no known cause for `rtx5090:1637`. The first two are one
  rule for the key: how a loop is read in digits follows from what each store and each fold reads by itself.
- **A pick with nothing measured removes the added work of stored kernel 1261:** 1.76e9 fold rounds before the
  sharing, 1.52e11 maximal, 1.17e9 picked.
- **It does not for a pair of RMS norms**, (24,512,256) and (4,512,256): 3.67e6 before, 9.40e8 picked. The old join
  ends at the same kernels, so the sharing is not the cause: a lone norm has rows times columns as its grid, each
  column computes the sum again, and the placement prior prices that at 0.0015 against 1.54 for the cut. **For the
  owner: a finding about the prior.** The priors are to be refit after the restamp in any case; whether a refit
  mends this is not known.

Two facts asked for on the RMS norm before the owner weighs it (with the same worker): whether `main` keeps the
norm whole too with nothing measured, and what a compile picks with the RTX 5090 golden in scope, as a deployed one
does. If a stored row says the whole norm is the faster kernel, the prior is right and the count of fold rounds
misleads. Nothing changes in fusion either way: a slow fused kernel is a cut's or a schedule's problem.

**The full count of cuts named by the key** (on `ebf1920bb`, the RTX 5090 golden, 468 fresh kernels of 416 groups;
23 groups did not finish): of the stored `PLACE` arms on kernels found by their key **104 of 118 are offered by
the fresh kernel; it was none of 112.** By stage: 18 of 18 on kernels taken by the key, 86 of 100 on kernels in
another order. The 14 dead ones all name an output region the fresh kernel has no more once its values are cut.
Only 24 of the 118 have a price (every piece has a row), so most of these cuts come back as names and not yet as
evidence. Every schedule row still names sites the fresh kernel offers.

- **A kernel in another order reads the stored cuts and no schedule row** (`7b33faac7`): on 17 such kernels of the
  trial groups 5 arms are priced (1 before) and the greedy's cut changes in 4. One of the two pieces is in another
  order itself in all 4, so its schedule comes from the prior and the compiled kernel may be slower than the price.
- With the cut's worker: the scope check of the lift stops one kernel that reads a named size as a value
  (`n_pages1`), which would stop a compile; and the stored time of the whole kernel is to be read to compare an
  arm with.

**The whole suite on `ebf1920bb`** (s71): 826 distinct red tests (840 in s68, 847 in s69); against s68, on tests both
runs finished, 60 newly green and 39 newly red.

- **A regression of the lift's reading of shared loops:** 10 tests of the shared exponential of a streamed softmax,
  3 of the fast exponential in its merge, 2 of a schedule's sites. They pass with the reading turned off. A
  streamed softmax computes every exponential again. With its worker, ahead of everything else there; no
  condition that keeps a softmax apart is to be added to the join.
- Most of the rest are stored corpus kernels whose rows no longer meet the joined kernel; to be confirmed as stale.
- Four programs of the final-form gate (196, 197, 430, 431) lost their test process. The VM was out of memory: the
  count ran beside the suite, which was this session's mistake. They are run again alone. **The count and the suite
  are not run side by side again.**

**Two fixes from the cut's worker, merged as `de9d42a35`.**

- The lift's scope check knew a size only where a buffer or a loop of the kernel had it, and stopped a piece that
  holds nothing but a count down from `n_pages1 - 1`. It takes the sizes the program declares now, and no other
  free name. Not looked into: such a piece stored alone in a golden file does not say that the size exists.
- For a kernel in another order the stored kernel's fastest whole time is read beside a priced cut, as the price
  of keeping the kernel whole and never as a schedule. It changes no pick of the golden.

**A correction to every total of the suite above: some tests never finished and were not counted.** The runs were
stopped with a few tests still going. Of 17,930 collected tests, neither finished nor red: 87 in s68, 81 in s69, 46
in s71; 25 in none of the three. Of the 25, 15 are the final-form gate on the largest programs of the RTX 5090
golden, and 8 are the gated delta rule's chunk or row loop. So s71 stands at 826 red and 46 not finished. From here
on both numbers are given. The time limit of 240 s does not stop a test that is inside the crate.

**Loop fusion does not finish on the largest programs.** Programs 196, 197, 430 and 431, each alone on an idle
machine: not done in 15 minutes, 14 to 16 GB each; 85% of the first minute of 196 is in `splice_loops`. It is not
new: they finished in no run of this branch. The groups that never finish in the counts are of the same family.
With the cut's worker: the cause on the smallest program that shows it, and a faster way to write the same region.
**No gate:** the fused kernels have to stay the same.

**The softmax regression is mended** (`c7dd105c9`, merged as `7340529e7`), in the twisted rewrite and with no
condition on the join. A softmax written out has two equal maxima, and sharing put the second into the loop of the
sum of exponentials; the rewrite took only folds of one state. It looks for its pair among the states of a fold
now, and another fold that is the pivot's value reads the carrier, so that softmax runs one pass where it ran two.
The corpus did not catch it: 253 of 265 cases realized with the softmax broken as well. The other corpus nodes red
since the join are stale files, but for `gdn-conv-join-in-place-name`, which was red without the reading too.

**A correction on the RMS norm: it is a loss of this branch, not a finding about the prior.** `main` lifts the lone
norm (24,512,256) as a kernel over its rows that sums each row once, 3.15e6 fold rounds. Here its grid is rows
times columns and the sum runs again for each column, 8.05e8. The prior keeps the norm whole on both at almost the
same price. The old join gives the same, so the sharing is not the cause.

**Four stored kernels of the RTX 5090 golden do not lift** (1621, 1623, 1639, 1641): the scope check finds a fold
read where nothing ahead binds it. Either the check is wrong about them or the lift lost a definition, silently
before the check was there. With the lift's worker, ahead of the norm; then every stored kernel is to be lifted.

The suite runs to its end from here on, with the 29 tests that never finished (19 of them the final-form gate on
large programs) after it, each in a process of its own under a limit of 300 s. Two of the 29, programs 432 and 433
of that gate, had been left out of every run by the script and were in no total.

**The fusion that does not finish is a regression of this branch.** `main`'s checked-in timings hold the same test
(the CI machine; the file has since left `main`): program 196 in 8.9 s, 430 in 10.1 s, 431 in 9.9 s, against more
than 900 s here. Target: `main`'s time, the same fused kernels, no gate.

**The rule for the RMS norm, as the proofs session states it, if a check by hand on the one kernel holds:** a value,
a fold included, stands outside every loop it does not read, where its readers can still reach it. In the reading
for the lift; it says where a value stands and not whether two loops merge, so it gates no fusion; it adds no loop
and the key does not move with it. Then the fold rounds are taken again for the two norms, kernel 1261 and the
others with added work, since it may be the cause of more than one.

**The first suite run to its end** (s72, on `7340529e7`: the softmax mended, the fixes of the cut's worker in):
**815 red and 28 not finished**, of about 17,940 tests, in 12 minutes for all but the 29 heavy ones. Each heavy test
ran in a process of its own under 300 s: 28 ran into the limit and one is red (a corpus case of a recurrence).

- Against s68 (before the reading of shared loops), on tests both runs told: 840 red to 804, 38 newly green and 2
  newly red, both stored corpus cases that spell a cut by its old name (`PLACE@store.<n>`): stale until the restamp.
- Against s71: 822 to 809, 37 newly green, 24 newly red, all in the two corpora of stored kernels. 22 of the 24 were
  red in s68 too; they were green only while the softmax was broken.

**The lost matches of the key are mended** (13 commits, one for each, merged as `4e56e75b8`; store version 72; the
crate: 282 pass, the six old red; the replay 6 of 6). The whole count of usable rows and then the suite run on the
VM on that tip, one after the other.

- **A wrong join found first:** the text did not state the range of each place of a recurrence, and a step with
  `i < 12 ? q : 0` over 12 cells, read at `i + 1`, had the key of a plain step over 40 cells. A recurrence read
  outside its own range is refused by name now. No stored kernel is.
- One key now: a loop run from its other end with a test of its trip in an index; nested choices in the other
  order; a loop from `640 * a1`; `where` with its test turned; a sum cut where a test of its own trip turns (its
  cost alone: CPU 10.36 to 10.53 s, the text a little shorter); a sum of `x + 8` over a typed i64; `(a < 32 ? a :
  0) < 16` as `a < 16`; `1 - (x == y)` as `x != y`.
- Each loop is read as one loop for each store and each group of folds that read each other. Of the 65 stored
  bodies whose key moved when their loops were shared, **64 keep it now**; left is `rtx5090:1637`, cause not found.
- The pairs of the proofs: no pair of two kernels has one key; pairs of one kernel with one key go from 0 to 3 of 3,
  3 to 4 of 6, 6 to 8 of 8 and 2 to 3 of 4. Stored kernels: the same 2,584 groups. Form cases 409 of 450. One finished
  sum still changes when rewritten (6 before).
- Cost: the RTX 5090 kernels 8.7 to 10.3 s, the dearest 1.29 to 1.50 s.
- The search's judge was changed: it called two equal kernels different where a test stood twice; it answers each
  test one way a run now, over 6 runs. Eight planted faults were each caught by a test, three by the search too.

**The search's judge is weak on nested choices** (the proofs session's review, by reading): it answers each test one
way a run, so an arm is seen only where one of 6 runs answers its way there; a given combination of two nested
tests is missed in about 18% of kernels, of three in about 45%. A lower rate, no blind spot, but weakest where the
newest rules of the key work. **So "no wrong join" on the key with the lost matches in is not yet as strong as the
counts before it.** With the key's worker, ahead of the count for terms: every combination for up to 4 tests, the
old run kept as a witness, one more planted fault, and the large count taken again.

**Possibly a wrong join, being checked first:** `f16 v = a * b; f16 w = v * c` has the text of one rounding, so the
key of an f32 product rounded once, which is another number; sums the same; bf16 keeps both roundings (from the
join-on-key session). With the key's worker: the values shown on real numbers, why f16 is treated apart, then the
mend unless a rule in force asks for the freedom. The proofs session is asked which law holds.

Two more lost matches after it: two carried folds that do not read each other are numbered together in one loop
(six stored kernels); a loop of 4 that sums bf16 has no rounding in its text where every written-out body has one
(if the loop does round each trip, that is a wrong join and goes to the front).

**The law for an f16 chain** (`proofs/ARCHITECTURE.md`, stated already; the proofs session): a chain of sums or of
products at f16 is one collection, so its groupings are one kernel though the card's numbers differ; it is NOT the
f32 product rounded once, since the type belongs to the operation, so those are two keys: **a wrong join of the key
today**. bf16 stays as it is: nothing is computed at bf16, each step is an f32 operation and a conversion. The mend:
the rounding that belongs to an f16 operation and the conversion of an f32 value to f16 are two functions in the
text, and a chain reads through the first only. Rounding f16 after every step, as bf16, is ruled out: it breaks a
pair of the proofs. Groups of stored kernels are expected to split; each split is listed.

**The suite and the count with the key's lost matches in** (s73, on `4e56e75b8`; before the mend of the f16 chain).
The suite: 817 red in the main part (814 in s72), all of it finished. The 3 newly red are time limits and no
regression: two pass alone in 19 s, and the third walks every tile of a matmul (150 s on `main`, limit 240 s) and
spends nothing in the key. The heavy tests run after it.

**More fresh kernels find a stored one.** On the 450 kernels of 408 groups that both counts finished:

| | Before the lost matches | Now |
| --- | --- | --- |
| Its own row | 125 | 125 |
| Taken by the key | 49 | 62 |
| By the key, in another order | 123 | 142 |
| No stored kernel of its key | 151 | 119 |
| No key | 2 | 2 |

So 329 of 450 find a stored kernel (297 before). Of the 136 stored cuts on kernels found by their key, 126 are
offered; 25 have a price. 31 groups did not finish in 300 s, most of them the large programs of the slow fusion.

**Every stored kernel lifts again** (`8d57e4593`, merged as `f5c5ddf14`): 1,642 of the RTX 5090 golden and 1,546 of the
V100 SXM2's. The scope check was right and the kernels were right; the lowering was wrong. `in_store_order` took a
name a loop reads from around it, and binds itself later, for the loop's own, and put the outer value ahead of the
fold it reads. On a card such a kernel would have read the sum before it was computed. Whether `main`'s lowering has
the same fault is being read: the rows of 1621, 1623, 1639 and 1641 were measured with it.

**The RMS norm: the guess holds, and the step is built** (branch `loops-shared-moved-out`, not merged yet). A value
stands outside every loop it does not read, in the reading for the lift, by the crate's own step that a Kernel IR
body takes already. Fold rounds, picked with nothing measured: the lone norm 8.05e8 to 3.15e6, the pair 9.40e8 to
3.67e6, both `main`'s numbers. Of 385 fresh kernels 80 did more rounds than `main` before and 47 do now; 34 of the
35 that change grid take `main`'s. No key of the 893 bodies moves; 300,000 random kernels keep their values.

- **A key can match while the lift builds a much slower kernel.** A stored norm (512 by 2048) is kept whole on a row
  of 2.704 us, measured on a kernel that sums once a row; before the step we built one with 2,000 times the rounds
  and trusted that number.
- Decided here: the lost grid axis of `rtx5090:1325` is accepted (387 us with it, against 2.58 us for a quarter of the
  cells without), its row to be measured again; a loop pairs with one of its own kind first, so that the one corpus
  case it lost comes back; a test's example is changed and not what it asserts; a named size counts as at least one
  if nothing can launch with nought, since a softmax over a named size still sums again for each column.

**`main` has the fault of the misplaced value in its code, and no stored kernel is seen to hit it.** Its order of
stores is the text mended here, the card's code generator goes through it too, and nothing on `main` would stop it.
Kernels 1621, 1623, 1639 and 1641 come out right on `main` and have no stored row, so no measurement is void. Every
stored RTX 5090 kernel and the realization corpus are being taken through `main`'s code with that step watched; none
hit so far. For the owner when the scans are in: a small pull request to `main` with the mend and its test.

A row measured on another body: evidence joins on the identity and the context and nothing else, so no check of the
work goes beside the key. The number of kernels taken by the key whose fold rounds differ from the stored body's is
being counted, as a fact.

**The key got slow where many folds stand in nested loops** (the join-on-key session, on `4e56e75b8`; it came with
the rule that reads each fold by itself): 128 sums in two loops take 0.39 s where they took 0.01 s, and each doubling
takes six times more; bodies of 410 to 713 folds do not end. No stored kernel is slow, but a joined body can look
like that. With the key's worker, after the f16 chain, the judge and the large count.

Its round trip on that tip: 1,614 of 1,635 stored kernels come back with their key. Three more lost matches for the
end of the list: a choice whose bounds leave it one number; a minimum against the choice that says the same, in a
loop's end; two kernels (685, 1279) whose equal values are ordered otherwise, so their buffers get other labels.

**Loop fusion finishes on every program of the RTX 5090 golden** (merged as `85afeef4c`), with no gate: the 486
kernels of the 426 programs that finished before have the same text and the same key. Program 196 takes 18.9 s and
0.58 GB (15.8 s and 0.67 GB on `main`), where it did not end; 100 takes 30 s (73 s on `main`).

- The cause: these programs are recurrences unrolled, a step is many subroutines, two of them read the state before,
  and the roll knew only a step of one subroutine. So writing out doubled at every step.
- The roll takes a step of several subroutines and states now, only where the body does not end written out. That is
  the owner's rule of 2026-12-28: "the roll for the kernels that do not end written out". The bound of 256 statements
  a statement is back: past it, and with no chain found, it is an error by name and never a smaller region.
- The crate: 289 pass and 5 of the six old red are left. Open: programs 428 to 431 fuse and the key stops on them with
  an error ("two subroutines are named ..."); `test_roll_recurrence.py` still does not finish. Both with its worker.

**The scan of `main` for the misplaced value is done: no stored kernel hits it.** With `main`'s code, 9,996 stored
kernels of 78 golden files lift with the order of stores watched (8,087 of the hardware goldens, 1,752 of the
recipes, 157 of the experiments), and the 265 corpus cases go down to card code: none hit. Not covered: 411 stored
kernels that have no body of their own, 16 past 150 s, 3 files of an old format. Nothing on a card.

**The owner's word on `main`, 2026-12-29: "Open the PR".** Draft #1897 on `main` (`fix/value-behind-its-fold`): the order
of stores, its sibling fault in the cut of a loop to some of its stores, and the lift's check that every name is
bound ahead of its read. Each fix has a test that fails without it; the check takes 0.14 s of 42 s of lifting. To do
before it is marked ready: its CI, and the scan of every golden with the check in, since the first scan watched the
order of stores alone.

**The goal, the owner in the proofs session's window, 2026-12-29: "Ok, the goal would be to finish bug fixes, restamp and
refit. Performance degradation and some failures in lowering are ok. We'll resolve them gradually with GPUs." and "And
green CI".** The order: what can give a wrong answer or a wrong match (the f16 chain, the search's judge and a clean
large search, the key's error on programs 428 to 431, the key that does not end on many folds, any red test of a
wrong value), `main` merged (done), the restamp, the suite, the refit, CI. No new design, lost match or cleanup before
CI is green. Before the restamp is committed: the rows kept, turned into proposals and dropped, for each card; a row
keeps its microseconds only where the stored body and the fresh one give the same kernel. If that leaves too little to
fit, he is told before weights are committed.

Relayed as well: "Yes, I allow exception for this PR", on marking accepted failures as known gaps, which `AGENTS.md`
forbids. Asked of the owner in this window before any mark is made. Never marked: a wrong value, a wrong kernel, two
kernels with one key.

**The suite on `85afeef4c`** (s74, fusion mended): 809 red of 17,931 finished, none newly red and 8 newly green. The
final-form gate on large programs is in it for the first time: one of them is red (a recipe's program 78).

**The key's list is done** (merged as `596ae2bf7` and `3a2b7ac4c`; store version 73).

- **The f16 chain was a wrong join, in the shared reader,** so the search could not see it: 1.51171875 * 1.5537109375 *
  1.6064453125 stores 3.775390625 at f16 and 3.7734375 as an f32 product rounded once. An operation at f16 and a
  conversion to f16 are two words of the text now; the groupings of an f16 chain stay one key. A short loop that sums
  bf16 or f16 was a wrong join as well (one key with and without the narrowing copy); mended. 614 of 3,270 keys
  move and **no stored group splits**, so no measurement was of two kernels.
- The judge tries every combination for up to 4 tests and holds the old run as a witness; the planted fault of two
  nested tests is found; a family of f16, bf16 and f32 chains is judged on real rounded numbers. **The large search on
  that tip, 30,000 draws, 6 seeds, 7 families, is clean.**
- The slowdown is mended: 128 sums in 0.012 s, 1,024 in 0.14 s, no stored key moved.
- Programs 428 to 431 have a key: one subroutine over two buffers, spelled with other inner names, was refused by the
  printer as two of one name.

**The ten tests that never finished, with fusion mended:** 8 finish and are red, 2 run out of 300 s. So s74 stands at 817
red and 2 not finished. Two tests of a triangular solve run long: written out they stay under the bound, but their
index expressions become long nested choices, 8 times dearer to simplify a row.

**CI on #1710** runs again since the merge of `main`: its native job fails at clippy, with five red crate tests behind it.
With the key's worker.

**The owner, in this window, 2026-12-29, on marking accepted failures as known gaps in PR #1710: "Yes, for this PR".**
An exception to `AGENTS.md` for this pull request alone. It covers a case that does not lower, realize or get its
schedule, a kernel that is slower, a lost match of the key, and a test that runs past its limit for one of these. It
does not cover a wrong value, a wrong kernel, two kernels with one key, or a failure nobody can tell.

How they are marked: strictly, so that a mended one says so (`_xfail_<stage>` on a corpus case, `xfail: <reason>` on a
form case, a strict xfail with its cause on a Python test, `should_panic` with the expected words on a crate test); no
test deleted or skipped, no assertion loosened. After the restamp, when the stale ones are gone; crate tests may be
marked before, since no stored file bears on them. One table in the pull request: cause, count, what is lost against
`main`, whether a card is needed, and the exception named.

**One more wrong join, which the clean search missed: a power of a converted f16 value loses its rounding** (the
join-on-key session's "U"; repeated here on `d8c19701d`). With `f16 v1 = in0`, the square `v1 * v1` at f16 has the key
of the f32 square, and the cube too; `v1 + v1 + v1` is right. Four stored RTX 5090 kernels have such a power (858,
1075, 1086, 1108, the tanh GELU at f16); no two stored kernels share a key through it. With the key's worker ahead of
everything: red tests, the mend, the search made to draw one value twice in a chain, the large search again. **The
restamp waits for it.**

**The power of an f16 value is in 61 stored RTX 5090 kernels, not 4** (the join-on-key session's sweep: every stored
kernel with a written body, run against the body written from its key). All are the tanh GELU at f16, and 58 store
other numbers than that body. 1,380 others agree, and every disagreement it trusts is this fault or the f16 chain,
which is mended. Open: three scatters (367, 388, 397) that disagree only when made smaller; 28 too slow to tell. It
does not see an f32 sum taken in another order.

**The suite on `d3ea038a5`** (s75: `main` and the key's mends in): 810 red of 17,932 finished, and of the ten long tests 8
red and 2 not finished. None newly red and none newly green against s74.

**A correction: the power of an f16 value was no wrong join.** `v2 = v1 * v1` states no type, and the compiler computes an
untyped square or power of f16 values at f32, since it can pass what f16 holds (`types::assigned`). So the pairs of the
finding are one kernel each and the key was right; with f16 stated on each line it tells them apart. The finder's
runner and this session both read the lines wrongly, and the 61 GELU kernels were never wrong.

**Beside it was a real one, mended** (merged as `bfaa62cb0`, store version 74): a value loaded from an f16 buffer by a
load that states no type was squared at f16 in the key, and the compiler computes it at f32. An untyped load takes the
declared type of its buffer now. 20 of 3,270 keys move, no stored group splits; the search leaves types out now and
finds it with the mend taken out; 30,000 draws, 6 seeds, clean. **No wrong join of the key is known.**

**The RMS norm sums each row once again** (merged as `9d7cb69ea`): a value stands outside every loop it does not read, in
the reading for the lift. More fold rounds than `main`: 89 of 1,591 stored RTX 5090 kernels (154 before) and 42 of 385
fresh ones (80). The corpus as before, 253 of 265; no test newly red of 1,304 run on both sides. Only `rtx5090:1325`
loses a grid axis. A softmax over a named column size still sums again for each column, since a size of nought can
reach a run. Of 63 fresh kernels taken by the key in order 7 build other fold rounds than the stored body, and none of
the 7 has a row, so no trusted number is at risk by that measure.

**Nothing is left ahead of the restamp but the "wrong" class of the red list, being sorted.**

**The step for the norm costs decode attention its tensor-core cells, and that blocks the restamp** (s76, the whole suite
on `dce4ba5a8`): 817 red of 17,936 finished, and of the ten long tests 8 red and 2 not finished; against s75, 23 newly red
and 16 newly green. Of the 23, 2 are time limits. The other 21: 18 of attention over a cache (`test_chunk_position_mask.py`,
`test_grouped_decode_attention.py`), whose score prefix or causal range a reader no longer finds, so the bf16 tile and
the staged keys are gone; the block statistic of an fp8 quantize; an integer running sum that no longer compiles; and
one of the command line. The step's worker had compared 1,304 tests, and these files were not among them. It is with
that worker, which now runs every file of the compiler's tests before it hands back.

**#1897 on `main`: every CI job passes and it is ready for review.** The merge is the owner's.

**The restamp's dry run works; three things change its plan** (the cut's worker; V100 PCIe whole, other cards by sample;
no stored file written).

- **It starts from `main`'s copies of the files.** A restamp of 2026-12-24 on this branch (`a4b7d5da6`, 20 files) lost
  measured rows and decisions that `main` still has: Qwen3-30B-A3B-FP8 on the RTX 5090 went from 18 measured rows to none.
- **A row's time is judged by the code `main` builds,** the closest there is to what was timed: this compiler builds the
  stored body into other work in 12 of 71 sampled rows. A row keeps its microseconds where the fresh kernel, compiled
  under its schedule, does the same work: the same loops and bounds, accesses, float operations and waits. Registers,
  names, address arithmetic and order within straight code do not count. The launch grid is not compared.
- A missed constant fold (a division by 5120 as a reciprocal made on the card) had cost times; mended.

V100 PCIe: 71 rows and 12 decisions, none dropped; 46 of 58 measured rows keep their time, 12 become proposals (8 for a
scaling by a power of two that `main` fuses into one `fma`, being mended; 4 softmaxes of other work). RTX 5090, 28
programs: 29 of 40 times kept, 5 rows dropped, 7 of 54 decisions dropped. The corpus: 253 cases restamp, 11 refused, one
does not end and is left as it is.

On the VM: the whole suite on that branch ahead of its merge, then the code `main` builds for about 21,000 stored rows.

**Every test of the crates passes, and two more wrong joins came out of the old red ones** (merged as `fe7a81eec`; store
version 75).

- "And" and "or" of a loaded value were read as a product and a sum: `where(c && x, y, 0)` had the key of `where(c, x * y,
  0)`. Each side is a truth value now. No stored key moves; the search draws such tests now and does not find it at its
  default size, so a crate test guards it.
- A loop over a slice of an axis (a block of a split) had the key of the same loop with no slice. The kernel carries a
  mark now, as the owner's rule "Windows inside" asks. 341 stored keys move, no group splits.
- Tests that asked for one written body ask for the values and one key (his decision of 2026-12-28). The gaps that are
  neither are held in a commit of their own, strictly: two by `should_panic` with their words, the rest in a list with
  the exact refusal and count, so a gap that closes fails the test too. They are 13 kinds of refusal by name; none is a
  wrong value.
- The large search is clean; for all 3,235 stored kernels with a key, the key with every type stated by the compiler's
  own typing is the same.

CI's native job passes here with the local tools; its newer clippy is seen after the push.

**None of the 303 red tests outside the corpora gives a wrong result, as far as a CPU can show** (sorted by a sub-agent).
About 139 had their programs run on numbers: op by op against the fused kernel, the lifted one and 661 cuts, each
alone. The rest by reading, by the run over every cell, or since they turn green restamped. Not run: a lowered kernel
(Kernel IR or PTX), what a schedule or a split makes of one, about 60 programs too large for the host, and nothing on a
card.

| Class | Tests | |
| --- | --- | --- |
| Wrong | 0 | |
| Does not lower, realize or offer | 130 | 48 of them a traced chain written out, which holds no recurrence |
| Slower or longer | 47 | 13 are long on `main` too and need only the time; 13 a chain that explodes written out |
| Asked for something dropped | 87 | 77 rewritten to one key and the same values, on a branch, no mark |
| Stale | 38 | wait for the restamp |
| Not told | 1 | passes on the Mac |

**The restamp compares the launch grid as well,** and the exact `fma` is mended: on the V100 PCIe card 54 of 58 measured
rows keep their time (46 before) and no row differs in the grid alone. `main`'s code for every stored row, with its
grid, is built on the VM next.

**The attention regression is mended:** a value of coordinates and constants alone stays where it is read. The whole
suite on it, merged with the other pending branches (s78), runs; a quarter in, none newly red against s75.

**Attention is back, `main` is merged again, and every pending branch is in** (s78, the whole suite on them ahead of the
merge: 795 red of 17,940 finished, 810 before the norm's step; 16 newly green and 1 newly red, a test that called a
private helper by its old arguments, mended). In it: the norm's step with coordinates and constants left where they are
read; the restamp judged by the work and the launch grid; the exact `fma`; the search's family of truth values, which
finds the fault of "and" and "or" at its default size; the documents.

- `main` holds #1897 now (merged by the owner). This branch keeps its own text of the two fixes.
- One of the proofs' new pairs, `(x * y) * z` against `x * (y * z)` at bf16, has one key, rightly: the two are each
  other's renaming, and the key names no buffer. The replay asks for two keys where each buffer is told by its name.
- **For the owner, rules of `AGENTS.md` the code departs from, found while the documents were read against it** (none
  changed): four readings of the crate run outside `normalize_body` and `written_out`; a kernel keeps only recurrences as
  subroutines, and may have several bodies with one key; a sum is no longer folded into its affine form, the key reads
  such spellings alike; evidence is also found by key; the proofs' laws are the key's and no longer normalization's.

**The key holds against every stored kernel** (the join-on-key session, on `dce4ba5a8`, store version 74): each stored RTX
5090 kernel run against the body written from its key, one for each form up to sizes, 1,407 of 1,408 forms give the
same numbers. The one with no verdict (61) is too large to compile there; its smaller twin agrees. The three scatters
left open were the shrinking of a size and not of the number that depends on it. Limits: most at smaller sizes and on a
sample of their cells, every narrow type rounded, f32 as a double, so another order of an f32 sum is not seen. Bodies of
305 to 6,144 folds take 0.2 to 2.1 s, so the slowdown is gone. Four kernels come back with another key (66, 1619, 1632,
1637): lost matches. It runs the kernels whose text version 75 changed next, and writes only if one disagrees.

**The restamp's preparation is done; the run of every card is chained on the VM** (the code `main` builds, then the whole
suite on the candidate with the last code generation mends, then the dry run from `main`'s copies in a tree of its own).

- Four small mends of generated code gave times back: `x * 1.0 + y` is a sum; a cell two loops load is loaded once
  (`x + 2048 + 512` is `x + 2560`); a product and its sum outside every loop count as one work; what nothing reads
  counts for none. V100 PCIe keeps 58 of 58 times, the 28 programs of the RTX 5090 32 of 40.
- In the samples no row or decision is dropped for a name that was not found. Two decisions fail by themselves: the
  parent offers no cut of a value of that size any more; the other 5 decisions and 5 rows stand on them.
- `rtx5090:1325` loses both its times: one schedule is not offered, the other launches 4,096 blocks where `main`
  launched 4,718,592.
- The corpus was restamped on this branch on 2026-12-27 and lost rows then, so it starts from `main`'s copies as well,
  if that loses less.

**The rules of `AGENTS.md` are brought to the design in force**, approved by the owner from the old and the new sentence
of each ("Yes, update them", 2026-12-29). The table goes into the pull request.

**The key at store version 75:** 1,617 of 1,635 stored RTX 5090 kernels keep their key through a written body, and all of
them give the same numbers (the join-on-key session); no wrong join.

**The corpus is restamped from `main`'s copies:** they keep 102 of 121 timings against 46 from this branch's, and are worse
in no case. 237 cases restamp, 19 are current, 8 refused, 1 past its limit. Three GDN recurrence cases came back: their
site stands inside another and its address had moved with it. Two head-major cases lose the cooperative reduce, and one
recurrence step its site, since a chain of three steps is written out by the rule on short chains.

**The red tests rewritten and sorted by cause are in the candidate** (77 for a requirement that was dropped, no mark). The
list for the marks holds 146 that do not lower or offer and 48 that are slower. At its top: **the gated delta rule of a real
model does not end at some sizes** (8 chunks of 8 tokens would run 2.4e20 statements, since the chunks are not rolled);
where it could be run the values are right. No test holds it.

**The code `main` builds, for what a stored time is judged against,** stands at 17,900 of about 21,000 rows. One stored A100
kernel takes over 45 GB to compile with `main`; its worker is paused until the others are done.

**The corpus is restamped and the red list falls from 795 to 214** (s79, the whole suite on the candidate with every
pending branch, ahead of its merge; 17,946 finished). 564 newly green and 2 newly red: both read a restamped case and ask
for its loops as they stood (an attention case's grid of four axes is three now, an NVFP4 encode's of two is one).
Where the 214 are: 40 in the two corpora, 24 form cases, 24 of the roll of a recurrence, 17 of kept values, 12 of a split
of a state, and under 10 a file in the rest.

**The code `main` builds** stands for 14,805 of 15,511 measured rows. The run was ended with nine giant kernels unfinished
(one took 45 GB). Without code are up to 81 measured rows a hardware card (RTX 5090 61, H100 81, RTX 4090 65, A100 52, V100
SXM2 40, RTX Pro 6000 23) and 96 of five served models; some of them `main` itself no longer builds.

**All 214 red tests have a cause and none is a wrong result** (165 do not lower or offer, 43 slower or long of which 14 need
no mark, 5 stale or rewritten, 1 not told). The 40 of the corpora are all of the 9 cases the restamp refused. A loss
against `main` for the list: the NVFP4 encode's kernel spreads over 128 rows where `main` has 32 blocks by 128.

**The dry run of the goldens found a cut this branch had stopped offering:** the `rsqrt(sum / n + eps)` of an RMS norm,
one value a row. The cut's reading named a value only where it could not be moved ahead of its loop. The rule is one now:
a value is repeated work if some reader of it reads a coordinate it does not; a load, a conversion of one or a constant
is none. So a row operand that only computes is a cut as well, as the owner had said. With it Llama 3.1 8B on the V100
SXM3 keeps 18 of 18 times (3 before), Voxtral 14 of 14 (2), the 28 programs of the RTX 5090 37 of 40 (32) and all 54
decisions (47). It moves no kernel identity; 11 of 28 kernels gain arms, at most 10, and no pick with nothing measured
moved. The suite and the dry run of every card run on it.

The LoRA experiment's file (39 decisions, 139 measured rows) is dead on `main` as well: `main`'s own restamp drops all of it.

## The cleanup of the crate (2026-12-28)

The owner's word, relayed by the session that read the crate against the theory: "Let's start with the cleanup.
Solver Fixes is responsible for implementation. Send it information on code cuts and cleanup. Let it do this
cleanup after finishing current iteration." Its report is `plans/emmy-ir-against-theory.md` on the branch
`claude/ir-against-theory-e67024`; parts A to D of its list are done here.

**Cut, about 1,900 lines with no caller outside their own tests:** the loop tree and its ties
(`normalize/levels.rs`); what gets a name (`normalize/names.rs`); the nests of stores with their rows and kinds
(`normalize/stores.rs` from 908 lines to 506, which keeps the solving of an index and its check on the way back);
the six bindings that read them; the typed branch of the ordering constraints with its two helpers, which every
caller passed no types to. Three red tests of planned steps went with their files: the nests of a store read off
its cells, parts in a row as one nest, and values a number apart as one name. The crate has 194 tests green and
6 red, each of a planned step.

**The clustered identity is out** (item 2 of "Order of work"): the `structural` argument of `identity_key`, of a
body's identity and of its key, in 108 calls of 44 files; the `cluster` argument of `canonicalize_identity` in the
crate and its binding; the second cached identity of an op. A fork's own `structural` flag is another thing and
stays.

**Mended beside the cuts:** the roll takes the first run in the order of the input, starting on a subroutine that
is no link, where it took the longest by an order of names that two subroutines of one name did not settle. The
comments that described the old design are rewritten.

**Kept though listed, with the reason:** the dependency sort and the names apart, which a live test of the replay
reads; the stub of the one spelling of expressions, whose red test waits for the pass over the table of ops; the
`rounds` column of the table of ops (the session that listed it says the proofs' table has no such column, so
this one is open).

**The table of compute-unit clusters is cut** too. The owner, relayed by that session, to "does the table stay
for a clustered fingerprint, or go?": "It goes". Gone with it: `cluster_representative` in the crate and in
Python, the `OP_CLUSTERS` export and the test of the table.

**The writer mends no body** (the owner, relayed by the proofs session: "Send this information to Solver Fixes
session. Let it clean it up"; and here, to "cleanup or the suite first": "Cleanup now"). One requirement on a body:
every load stands behind the store of its cell, trip by trip. The written-out form checks it once and refuses by
name a kernel that fails; it turns no loop and moves no statement.

Counted first, over one whole run of the suite, which writes a body out 1,664,482 times:

| What the writer did to a body | Times |
| --- | ---: |
| Turned a loop to put a load behind its store | 0 |
| Refused it, loads and stores that wait on each other | 8 bodies, all written in tests |
| Put its statements in another order, which mended it | 120, of 26 bodies |
| Wrote a loop of one trip as its trip | 78,912 |

So the turning of a loop mended nothing real, and is gone with its three conditions and its tests. Of the 26
bodies whose statements were moved, 3 are written in tests and 23 are the storing kernel of recurrences, whose
nests are handed out in no order: the seed of one state loads the last step of another ahead of the nest that
stores it. That maker now puts its nests in order itself (`_behind_their_stores` in `loop/assembly.py`), and the
writer's own reorder is gone with the reading of an update in place it needed.

**Kept, with what needs it: a loop of one trip written as that trip.** With it gone 13 tests go red, none by a
wrong value: the kind of a kernel and the cuts it is offered are read off its loops, so a matrix product with a
batch of one came out as a contraction and a pointwise kernel, and a sum over one row as a row reduction. It mends
nothing, so it stays as a step of the writer.

**Checked:** the whole suite on the cut against the run before it. Of 17,665 tests both finished, 1,229 red before
and 1,230 now; the one more is a time limit of 240 s (a placement export off a golden program), and one compile of
a golden program hit the same limit a run earlier. Alone both pass, in 243 s and 207 s: they stand at the limit,
on a VM other jobs share. The time limits went 62, 64, 72 over the last three runs.

**Reversed by this, and rewritten to the refusal:** the form case of a reader given ahead of its store (gone; its
other order is a plain body), the dead load ahead of a store in the case of a read behind its store, and the
runner test that held both orders of two nests to one answer. A load that nothing reads is refused like any
other.

**The decision procedure's questions, counted in the same run** (each distinct question once a process):

| Kind | Questions | Steps in all | Largest | Asked by |
| --- | ---: | ---: | ---: | --- |
| Equal on the piece | 1,975,303 | 680 million | past the budget (1,820 times) | the simplifier of expressions |
| A comparison on the piece | 1,842,256 | 730 million | past the budget (1,820 times) | the simplifier, a choice |
| Two indices meet | 1,715 | 155,443 | 493 | the check of loads behind stores (1,692), the states (23) |

Of the 488 distinct questions of two indices meeting, 442 have each index one loop and a number, 5 are one
equation whose multiples divide one another, 29 read a clamp of one loop and 12 a quotient or a remainder of one
loop. None has two free numbers with multiples that do not divide. So the search and its budget are not needed for
that kind on anything the suite compiles. Not counted: the pieces that several tests on two loops cut a kernel
into.

**Waiting, not part of this cleanup:** the old value numbering, about 2,150 lines, goes with the walk (the owner,
relayed: "Yes, lambdas are told by a fingerprint too", and "Wait for the walk"); the two lists of texts with
their ratchet wait for his word here.

**Checked:** on the 17,694 tests that the run before and the run after the first cut both finished, 1,237 were
red before and 1,234 after, none newly red.

## The design, in four lines

1. Bring every nest of a kernel to one structure.
2. Take a fingerprint: a hash whose combining steps follow the algebra, run on a few trips of each loop.
3. The fingerprint is a hash and may collide; an exact comparison of the two graphs decides.
4. Nothing else decides what is the same. What is left of the normal form only writes a body that runs.

## 1. One structure for the loops

- The loops around a store are the coordinates of the stored buffer. Built and counted: `normalize/stores.rs`,
  one reading from every spelling in all 95 form cases, 96% agreement with the old form on the goldens.
- The loops of a sum are read off the cells its operands load. **Not built, and never counted.**
- Each loop runs forward from its first cell.
- Parts of a loop are fused into one: "image of the fused loop should be equal in volume to the sum of volumes of
  images of the loops to fuse", the fused loop found by solving each index for its loops. Built for parts in a row
  along one coordinate only.
- Which statements share which loop is one question for the whole kernel: "put all loop polyhedrons into a solver
  and find minimal parametrization regardless of whether they're tied or not". One loop tree in which each
  statement's loops lie on a path from the root, with the fewest loops. A tie between two coordinates is a
  constraint, an equal range a permission, and the loads say what stands ahead of what. Where several trees are
  best, a fixed pick. A loop is not cut to fit a neighbour nothing ties it to. A search past its bound is an error
  that is raised and counted. Counted in its first form on this branch (`normalize/levels.rs`): 1,948 of 2,060 golden
  kernels agree with the old form, 17 lost to pairing by position.

## 2. The fingerprint

"give tokens some random values and then apply operations that have the same properties as edges, e.g.
commutative, associative". Each load gets a value that belongs to its buffer and its cell, and the kernel is run
statement by statement on hash values: a sum with multiples is a linear combination, a product is scrambled,
multiplied and scrambled back, a maximum carries its operands, an operation that does not commute is an ordered
scramble, a choice on a loaded value is computed at each sampled row. Proved in Lean: two kernels equal by the laws
have one fingerprint with no normal form taken.

- **Cost:** "we just need to ensure that the loop nest structure matches, and we should do that by loop fusion".
  With the loops in one form each range is shrunk to a few trips and the range as written goes into the hash, ends
  included. A named size is hashed as `0..N` and never given a value. Where no nest is read the loop runs every
  trip. Only the loops need one form; the operands may be spelled any way the laws allow.
- **Names:** seeds go to buffers by labels read off how they are used; where labels tie, the least over the
  assignments.
- **What it names:** "Fingerprint can replace exact. The clustered identity can be easily derived using the same
  algorithm, it just makes some of the operations equivalent"; "Subroutines are just like kernels and should be
  able to use the same fingerprint"; "Loops and Tile paths should use the fingerprint too"; and for a stored row's
  keys, "i think we can derive site fingerprint from text and retain format".
- **Outliers:** "Maybe just a text hash or something simple. We don't have many of those kernels, so it is ok if
  they'll be unique." A kernel with a store at a loaded index, a store a loop repeats at one cell, two stores that
  may fill one cell, a loop over a window, or a launched kernel is keyed by a hash of its text. "xfail outlier tests,
  we'll resolve later": to be asked for here at the first such test.

## 3. A hash, and an exact comparison behind it

"I suppose we just use fingerprint as a hash. It can collide. To disambiguate we do structural comparison which is
optimization that tries to match names." The fingerprint finds candidates and a walk of the two graphs decides: the
children in order where an operation does not commute, paired up at a sum, a product or a maximum with the
children's fingerprints saying which to pair first, the two buffers matched at a load and kept matched, a loop by
its range as written. Matching the names is the only search.

- A collision can never merge two kernels. It costs a comparison.
- A body has to be stored beside every stored fingerprint.
- Where two bodies stand under one fingerprint, what a kernel's name and a row's key are is open.

## 4. What is left of the normal form

For identity, nothing. What writes the body is three constructions and no list of rules: the loop tree with the
fewest loops, the order the loads ask for, and the graph of terms in which each equal value stands once by the way
terms are built. A subroutine is taken from the exact graph, never from a fingerprint that kept a few trips; the
fingerprint only gives it the name a stored row finds it by.

## What this session adds from the code

- **The fingerprint does not need the loop tree.** Each loop is shrunk on its own, so which statements share a
  loop changes nothing in the hash. Identity needs the nests of the stores and the loops of a sum, the two parts in
  the best shape. The tree, the part with open questions, is for the body alone.
- **Order is part of the meaning for a kernel that loads a buffer it stores.** A load ahead of its cell's store
  reads the cell as it came in. The statement-by-statement run of the fingerprint has to give such a load the
  incoming value, and the body has to keep the store behind it. The old code gets this wrong
  (`plans/solver.md`, "Two faults found").
- **The loops of a sum are the unmeasured part.** They are to be built and counted beside the old code first.
- **The schedule is the cost of step 3.** A stored row names parts of one body, so where two bodies share a
  fingerprint a row of one does not fit the other until a site is named by its own fingerprint.

## Not settled

Settled since this was written, each further down: a route and a Tile path stay as written, since a live kernel
that matches a stored one compiles the stored body, renamed, and every key of its rows applies as spelled; the pick
among the loop trees is the exact search with its four tie-breaks; and the labels of buffers come from the
fingerprint's key, which follows no name.

Still open: the limit on the tests in one part of a value that cannot be split; how many runs a named size gets;
cheaper labels for the key; the kept cells by the corners of the stored cells; the unpacking of packed fp4.

## The owner's rule for the rebuild

2026-12-27, in this session: "If you run into problems, instead of introducing workarounds - send questions to lean
session, so we can work out proven methods". So a piece is built to what is proved, what the proofs do not cover is
refused by name and counted, and each such place goes to the proofs session as a question.

## Built: a kernel run on hash values

`crates/emmy-ir/src/fingerprint`, bound for Python as `emmy_ir.fingerprint(body, limit)`. No compile calls it. It is
the model of `proofs/NormalForm/Core/Hash.lean` and `HashExamples.lean`: four numbers modulo `2^61 - 1`, a sum as a
linear combination, a product through a scramble that reads ratios, a maximum as a table of operand sets, a quotient
and a call as the laws have them. A kernel is run as given, every trip, calls and recurrences by their definition,
and a load of a buffer the kernel stores reads what was stored. It is also the runner the answer tests lack: one
that reads back what a kernel stored.

Over the 310 form cases that have a body, each body and the form run:

| Result | Cases |
| --- | ---: |
| every body and the form have one fingerprint | 270 |
| two bodies of one case have two fingerprints | 0 |
| the bodies have one and the form another | 2 |
| something is refused | 38 |

The two with another form are places where the old form used a law the proofs do not have:
`test_that_never_holds` (the form has `sigmoid(0.0)` as `0.5`) and `digits_by_one_of_a_gather_index` (a loaded
integer's remainder by one is zero).

What was refused, by what the run met (a case counts once for each): a load ahead of the store of its cell 9, a test
on loaded values 5, a conversion from f32 to f16 4, a minimum 2, a loop over a window 2, an operation computed at u8
1, a conversion from i32 to bf16 1, a spelled infinity 1, a cell stored twice 1, a run past two million statements 1,
and 16 a named size or a name the kernel reads and does not define.

**The key, which follows no buffer name** (`fingerprint::key`, the proofs' `refine` and `least`): a buffer's label
is the fingerprint with it marked, taken until no more buffers are told apart, and the key is the least fingerprint
over the buffers that still tie. A buffer that no stored cell depends on is left out, since the form drops a load
nothing reads. The hexagon of six products under other names has one key and the two triangles another, which the
old identity got wrong. The form cases count the same under the key: 270, 0, 2, 38.

Over the 35 groups of the identity cases (`one_kernel_or_two.loop`, `names_and_orders.loop`): 27 are read, and in
them no kernel has two keys. 8 are refused. One pair that the file calls two kernels has one key: two values folded
into one sum in two orders ("keep the order given where the two are told apart"). By the laws a sum has no order.
That is a decided case against a proved law, and a question, not something this session settles.

**Built to the owner's decisions of 2026-12-27, counted the same way:**

| Step | One fingerprint | Split | Another form | Refused |
| --- | ---: | ---: | ---: | ---: |
| As first built | 270 | 0 | 2 | 38 |
| A load of a stored cell reads by value | 277 | 0 | 2 | 31 |
| A type is a rounding | 280 | 0 | 2 | 28 |
| A minimum, a product rounded once, names by value, whole numbers computed | 285 | 0 | 2 | 23 |
| The wide rule for a cell that depends on itself | 286 | 0 | 2 | 22 |
| A test on loaded values answered in every run | 291 | 0 | 2 | 17 |

- **By value:** a pass gives a load that stands ahead of its store what the pass before stored, until a pass stores
  what the one before did. Seven of the nine cases with a load ahead of its store are read; one has a cell that
  depends on itself and is refused by that name until the method for it is proved; one stores a cell on every trip.
- **Types:** each value carries the narrowest type known to hold it. A conversion to a type that holds it does
  nothing, a narrowing of a float is a rounding, an operation at f16 or bf16 is the exact one and then a rounding,
  and a sum at one such type is one collection rounded once. Still refused: an operation at a narrow whole type, a
  float cut to a whole number, a whole number made a float.
- **A minimum** is the maximum of its operands negated, negated, with the maximum's table. **A product** at a type
  that rounds is one collection rounded once, like a sum, and a negation rounds nothing.
- **A name** that one statement of a body binds is read by value: a statement that reads it runs behind the one that
  binds it. A name bound twice is read where it stands, and a read ahead of both bindings reads the first, as the
  case `read_given_ahead_of_two_bindings` decided. A name that holds a value where the body starts, a running sum,
  is read where it stands.
- **A whole number is computed:** a loaded one is a number that its buffer and cell decide, in the range of its type,
  and every whole-number operation is done on numbers in the width of its type. A store, a range or a call at a
  place that reads such a number is still refused: a store at a loaded index is outside the theory.
- **The wide rule:** each value carries the set of stored cells it was computed from, and each store records it.
  Where the first pass loaded a cell ahead of its store, the cells on a cycle of that dependence, and those from
  which one is reached, are found, and a load of such a cell is read in the order written: what came in while its
  store has not run. Every other load ahead of its store is by value. `sum_beside_one_that_reads_the_state` has one
  fingerprint for its body and its form. The dependence is read off the values as they flow, so a load that cancels
  inside a term still counts as an edge.
- **A test on loaded values:** a test that compares no whole numbers is answered from the hashes of its two sides,
  one way in each run: equal sides give one answer, and whether two values are equal does not follow which is on
  the left. `x > y` is `y < x`. A comparison used as a value is one or nought in the run. A fingerprint is the list
  of three runs, the same for every kernel; each run has its own hash for every load and its own number for every
  loaded whole number. The laws of a choice hold run by run: `x < y ? a + 1 : b + 1` and `(x < y ? a : b) + 1` have
  one fingerprint. Three runs are a number picked here, not a proved one.
- **How many runs is a matter of the comparison, not of a kernel** (the proofs session's answer, argued from what is
  proved: two kernels that are one computation agree in every run). A run says whether it met a test on a loaded
  value or a loaded whole number (`of_run`, `tested`). Two kernels are compared on the first run, and on the further
  ones only where they agree there and one of them is tested. The labels of the key come from the first run alone.
  A test that groups many kernels gives all of them the whole list, which is what `fingerprint` and `key` return.
- **Not built of the six:** what a maximum starts from, since `-1e30` is in the compiler's operation table and in
  the form cases; and a named size, which waits for the run on a few trips.
- **Identity cases:** 27 of 35 groups read, none against the file, with the case on two folds reversed.

What is left of the refusals: a cell stored twice 2, a window 2, a run past its limit 2, a number bf16 does not hold
1, an infinity 1, and 9 a name read and defined nowhere. Identity cases: 29 of 35 groups read, none against the
file.

Each is a question with the proofs session: what a load of a stored buffer reads, a test on loaded values, types and
rounding, infinities, a named size, a minimum, a function on a literal, integer laws on loaded integers, and the
order of two folds into one sum. Not yet done: a run on a few trips of each loop, which needs the loops of a sum.

## Decided by the owner, 2026-12-27

Relayed by the proofs session as his words to it, and confirmed by him in this session the same day: "Yes, all of
them. Build to all, and reverse the identity case on the order of two folds". The points under "Not his yet" are
not decisions.

- **What a load of a stored cell reads: "By value".** It reads what the kernel stores there, wherever the store
  stands, so the order of two nests or of the trips of a loop is no part of the meaning. One sentence was added
  after: where a cell would depend on itself, a load ahead of that cell's store reads what came in, in the order
  written ("I mean just use this trick for hash computation and comparison"). So `B[i] = B[i] + X[i]` hashes as
  `Bout[i] = Bin[i] + X[i]`, and "a cell that depends on itself" is no refusal. Such a kernel has the written order in
  its hash, and a loop that holds such a load is not turned, not moved and not cut to a few trips. Argued, being
  proved.
- **Types: "Yes, this model makes sense to me".** Numbers are exact and a type is a rounding. An operation at a type
  is the exact operation and then a rounding to that type, a conversion is a rounding to its target, and a rounding
  to a type that already holds the value does nothing: each value carries one tag, the narrowest type known to hold
  it. Being proved; a float cut to a whole number and a function on a literal are open in it.
- **"Take all four. Windows inside, clustered identity dropped, size names out, first and last two trips".** A loop
  over a window is inside the theory, its range and its mark hashed as written. The clustered identity is not
  rebuilt. The name of a size is no part of a kernel. The trips kept of each loop are the first two and the last two,
  the last two only where both ends of the range are numbers.
- **A stored schedule: "Yes, take the stored body as it stands"**, and "Key with an exact hash of the stored body".
  A kernel is found by its own text, then types and shapes, then the fingerprint, then the walk, which alone
  decides and gives the renaming. On a match the stored body, renamed, is compiled in place of the live one, and its
  rows, cuts and routes apply as spelled. This changes the rule that every Loop IR body takes the normal form at
  construction. A row stays with the body it was measured on.
- **Two folds into one sum in two orders: "The law. One kernel whatever the order of the two updates; the test is
  reversed".** In `identity/one_kernel_or_two.loop` that block would go from `# apart` to `# same`. The case after it,
  a read of an accumulator behind the updates it reads, is untouched. Done: the block is `# same`.
- **A buffer no stored cell depends on is no buffer of the kernel:** the proofs session agrees and is having it
  stated by the table, a buffer being one whose load is in a stored term after the laws. The code tests it by the
  mark: a buffer whose mark does not move the fingerprint is left out, which also leaves out `X[i] - X[i]`. The
  first filter of a lookup, types and shapes, has to count the same buffers as the key.
- **Not his yet:** a test on a loaded value and an infinity by one idea (each loaded value has a number beside its
  hash, a run is one possible input, several rows side by side); a function on a literal as the rounding of its
  exact value; whole-number laws on a loaded whole number.
- **Proved, for the body alone** (#1779): of all loop trees the fewest loops, then the most tied loops together,
  then the least order by place; one tree always wins. The search is hard in general, so a bound and an error.
- **Found by the plan session:** a measured row files its sizes by name (296 of the 1,420 rows of the RTX 5090
  golden), so with size names out of the key two kernels of one key can still miss each other's rows.

**The nine form cases with a load written ahead of its store, read by hand under "By value":** seven are plain (the
store's term is found and nothing depends on itself). Two have a cell that depends on itself:
`sum_beside_one_that_reads_the_state` (at step 0 each cell of the state reads the whole first row, itself included)
and `read_in_a_loop_that_stores_its_buffer`, which also stores one cell on every trip.

## Decided by the owner later the same day

Relayed by the proofs session as his words to it, and confirmed by him here: "All, body hash. Confirm all six; the
key is the body's exact hash, fingerprint only for lookup". The six: a minimum through a maximum, the start of a
maximum, a named size, whole numbers, a name read ahead of its definition, a product at a type that rounds. So a
kernel's key is the exact hash of its body, and a fingerprint is taken only to look a kernel up.

- **A minimum: "Yes"** to "Do you take the minimum as the maximum through a minus?" So `min(x, y) = -max(-x, -y)`,
  no operation of its own. Open on the written side: one value then has two writings.
- **What a maximum over a loop starts from:** the neutral element clamped into the finite range of the
  accumulator's type, about `-3.4e38` at f32 and `-65504` at f16, in place of `-1e30` ("Yes, send it that way"). A
  conversion keeps an infinity. It changes what the compiler writes, the form cases that hold `maximum(-1e30, x)`
  apart from `x`, and the identity of every kernel with a maximum over a loop.
- **A named size:** a run picks a number for each, by where the size stands and never by its name, well above the
  literals of the kernel, two sizes two numbers; a few runs make the fingerprint ("Yes, send it").
- **Whole numbers have no laws: they are computed.** A loaded whole number has its number in the run, quotients and
  remainders are taken on numbers in the width of their type, and a load at a computed index is a load of that cell
  ("Yes, send it"). It costs collisions, never splits.
- **By value, the method, argued and with Lean to prove:** no order and no passes. One pass over the indices of the
  stores gives the place of each cell's store; one over the indices of the loads gives which cell depends on which,
  and so the cells on a cycle; then each cell's term is hashed on demand with a memo, a load of a cell on a cycle
  reading the stored term only where the store stands earlier in the written order. The passes built here give the
  same values where no cell depends on itself, and refuse the rest.
- **A name read ahead of the statement that defines it:** by value too, as the proofs session reads his decision. A
  name bound once is its definition wherever the read stands, so a store ahead of the loop that folds its value
  reads the total. A name bound more than once is read in the written order, each read taking the binding before
  it. This extends "By value" from cells to names and needs his word.
- **The answers to the method questions, argued:** a negation, a maximum, a minimum and an absolute value at f16
  round nothing; whether a product of f16 values is one collection rounded once is put to the owner; the mark of a
  window goes into the hash wherever the range of its loop goes, as the flag and the axis it is a slice of told by
  where it stands; bytes are whole numbers and computed.
- **A product at a type that rounds: "Yes, like a sum. A product at any type is one collection in any order,
  rounded once".** So `(a * b) * c` and `a * (b * c)` at f16 are one kernel. The run rounds after each product
  today.
- **A name read and defined nowhere in the body** is an input, and the proofs session would label it as a buffer is
  labelled and never by its name. Argued. Only fragments among the form cases have one.
- **For the next merge of `main`:** #1776 changes the check in `_split.py` that the passes audit replaced; that
  session says to keep the audit's version and the tests of both.
- **Not decisions:** a product over a loop as the product of its trips; a value that does not read its loop has to
  leave the loop before trips are dropped, or `4096 * c` gets another fingerprint than the loop.

**The names the run refuses, sorted** (form and identity cases, by case and name): 6 are read ahead of the statement
that defines them, 8 are read and defined nowhere in the body, 1 is a named size.

## Decided by the owner after the six

Relayed by the proofs session as his words to it, and confirmed by him here: "Yes, all four. Confirm all four;
build the wide rule into the runner first". The four: the writer is always checked, the walk stays simple with a
log, the wide rule, the loop tree always exact over every legal order.

- **The writer is always checked: "Yes, always check. The writer may guess; a body whose fingerprint differs is
  refused".** In every compile: the fingerprint of the kernel as it came, the body written, its fingerprint,
  compared. Different: the written body is refused, the kernel is compiled as it came, and the refusal is logged
  and counted as a bug of the writer. So the writer has one duty that may never fail, and the check holds it. The
  check should use other random numbers and other kept cells than the run that guided the writer.
- **The walk: "Yes, log and count. The walk stays simple; refused pairs are logged and counted on the goldens
  first".** Strict on differences: it compares also what is not in the graph, the declared types and sizes of
  matched buffers, the type of each operation and conversion, the mark of a window, the start of a maximum, the
  written order where a cell depends on itself. Simple on sameness: a pair with one fingerprint that it refuses
  goes to a log with both bodies, and nothing is taught to the walk before that is counted.
- **A cell that depends on itself: "Build the wide rule now".** A load of a stored cell is read in the written
  order when its cell is on a cycle of the by-value dependence or leads to one; every other is by value. The
  analysis reads indices alone: the graph of cells, its strongly connected parts, the cells that reach one. Proved
  for the meaning (#1787). No loop body of the goldens loads a buffer it stores, so this is for the form cases and
  for bodies the writer will write.
- **The loop tree: "Always exact. The proved pick on every kernel, whatever the search costs".** Of all loop trees
  that can write the kernel, one with the fewest loops; among those, the fewest if only tied loops were shared;
  among those, the least order by the places of the loops (#1779). No budget and no fallback. The search reads
  nothing of the text. To count when it runs: the states and the time for each golden kernel, and the worst ones.
  **Widened after: "Yes, fewest over all. Fewest loops over every legal order; as early as possible only breaks
  ties".** So a nest may stand later than its earliest level where that saves a loop. Three layers: every load
  stands behind the store of its cell; then the search over every order of the nests that keeps that, and of the
  loops in each nest, for the fewest loops, then the fewest with only tied loops shared, then each nest as early as
  its loads allow, then the least order by place; inside one level the statements are a set, and how they are
  ordered there is proposed and not decided. How often this differs from the old pick has not been counted.
- **The mark of a window,** from the plan session's reading of the code: it goes into the hash of the reduction its
  loop folds, as the flag `partition` and the extent of the parent axis, and nothing else. All 219 marked loops of
  the two goldens are loops of a reduction with no store inside.
- **A fault in `solve` of `normalize/stores.rs`,** found by a Lean session: a bound that follows another loop is
  widened and the condition lost. `for j in 0..4: for i in j..4: O[i, j]` reads as 16 cells where 10 are stored, and
  `O[i + j, j]` over 4 by 3 as 18 where 12 are. The fix is the check on the way back: every trip of the new nest maps
  into the old ranges and each map undoes the other, else refuse. The reader does not run today.
- **Proved for the steps that bring loops to one structure** (#1785): what each step has to ask, and the shapes that
  leave the class and are refused as written, a clamp in an index, a triangle with its loops the other way, flat
  indices before digits.

## The overnight session of 2026-12-28

The owner: "Do the overnight session. Try to fix CI, let lean session decide when uncertain." So where a choice is
unclear it is put to the proofs session and its answer taken; each such answer is marked here as its own.

**Where CI stood at the start:** the lint failed on one plan file and three notes of clippy; the crate had 33 tests
that said "not built"; no kernel could be constructed, so the Python suite could not run.

**The first writer is the kernel as it came** (`normalize/plain.rs`). The writer may guess and a body it gets wrong
is refused, the kernel then compiled as it came, so a kernel as it came is always right. `normalize_body` gives the
body with its expressions simplified and nothing else; a call of a plain value is expanded by one substitution;
the value a store writes is a subroutine of its cell where the store stands once under one plain loop for each
coordinate; a subroutine is named by its text with names in the order of first use; and where the clustered
identity is still asked the key answers. Nothing is turned, joined, shared or named, the cut is offered the kernel
whole, and loops stay as they were written. Put to the proofs session as the question that decides the night.

**After it:** the lint and clippy pass; the crate has 12 failing tests where it had 33; a kernel can be constructed.

**What followed in the night, each a commit:**

- A schedule site is named by its route again and a kept buffer by its content, as before the deletion: the owner
  settled that a stored body is taken as it stands, so a path stays a path.
- A loop the cell of a store does not name stands behind the cell as a parameter of the stored value, so fusion's
  join takes a sum stored under a loop of one trip.
- Each reduction is a subroutine for the cut, named by its content, and its loop a call of it. A value that is no
  reduction is not named: that is the writer's step for repeated work, and tests that cut at such a value fail.
- Calls are expanded from a list and each call at one place once, a place compared as the one sum of its terms: a
  chain of calls is no deeper than its loops and no longer than its steps.

**The first whole run of the suite on the VM,** on the build with the first writer alone and site names still
missing: 4,035 tests failed of about 17,000 collected, where 266 failed before the deletion. By what they said:
1,262 the name of a site or a kept buffer (mended since), 852 a region fusion could not join (the largest shape
mended since), about 730 a form's text, 342 a golden list, 59 strict evidence. The run after it was cut short by
test workers that ran past their time and took the run down; two causes of that are mended.

**Decided by the proofs session, as its own.** The owner's word to it that night was "Make simple decisions for me",
and his word here was "let lean session decide when uncertain". None of these is his own decision; he can undo any.

- **The first writer is the body as it came,** with every load behind its store checked.
- **The replay of the form cases asks one key, and each written body's own fingerprint,** with the texts on a
  checked-in list that may only shrink.
- **Tests of the deleted rounds go; tests of planned steps stay red and are listed** (below).
- **The cells a fingerprint keeps: corners for a store, trips for a sum** (#1799). The corners of the set of cells a
  kernel stores in a buffer, with the cells one step from a corner; all stores of one buffer taken together, not
  fused. A range with a `min` can have a corner where no loop ends: solved, or the kernel is refused. A sum keeps
  the first two and last two trips of its loop. On a box both samples are the same cells. Not built.
- **The sizes a run picks:** the list of #1788 as it stands; its 16 runs are advice, to be timed. Not built.
- **A minimum and its two writings:** the fewer minus signs, and where both have as many, the maximum.
- **A refusal follows from what is computed, never from how it is written.** A known breach in the runner: a run
  past its limit follows the trips a spelling writes. It goes when the kept cells are in.

**Built to those decisions, and what the runs say.**

- The form cases (`tests/compiler/forms/test_forms.py`, 789 nodes) ask of each written body the key of the case's
  form and, written from one kernel, that kernel's own fingerprint. The text is held by a list,
  `texts_not_the_form.txt`: 662 nodes whose text is not the form yet. 747 nodes pass, 4 are marked as before, and 38
  are red: 35 the fingerprint is not told (a named size or a name nothing binds 16, a window 6, a cell stored twice
  5, a run past its limit 4, a literal bf16 does not hold 3, a spelled infinity 1), 2 where the fingerprint tells
  the spelling from the form (an index loaded with no type taken as a float, `sigmoid(0.0)` as `0.5`), 1 a region
  fusion cannot join.
- The crate's replay asks the same. Every body the fingerprint reads keeps its key under every order of its
  statements and every renaming, and is written to a body that stores the same. `orders_not_one_form.txt` lists the
  292 bodies some order of which is written to another text. About 70 bodies are refused by the fingerprint and
  stay red. The identity cases are told by the key: none goes against the file, 7 are refused.
- **Two faults the check found, both mended.** The simplifier dropped the wider branch of a choice it had decided,
  and what read the choice was then computed at the narrower type: the choice is now read through a value of the
  type it had. And two recurrences of one step seeded from two buffers were named as one subroutine, because the
  buffers a seed binds were read as values where a subroutine is named by its content: a call's and a seed's
  buffers are read as buffers.
- A subroutine that stays, a recurrence with what its step and its start read, is named by its content, so a
  kernel read back from its text is the kernel it was.

- **A loop of one trip is written as that trip,** its statements where the loop stood at the first value of its
  coordinate. A loop that folds over its coordinate stays, since the fold names it. A pick of this session,
  **confirmed by the proofs session as its own** ("a right step: the same cells with the same terms"), with two
  limits, both held: a loop with the mark of a window stays, and a range with a named size is never one trip.
  Without it a kernel that is one reduction under a loop of one trip is offered a cut of itself.
- **What only an outlined reduction read goes into its subroutine.** Left in the kernel, such a load made a kernel
  that is one reduction look like more than a copy of it, so the cut offered the kernel as a piece of itself and the
  CPU backend cut without end: 49 tests ran past their time on that.

- **A nest that loads a buffer stands behind the nest that stores it.** The proofs session's word for the first
  writer was "with every load behind its store checked". The statements of the kernel itself are placed, a store of
  a buffer ahead of what loads it, the order written kept where two statements read each other's names, store one
  buffer, wait on each other, or where one updates in place a buffer the other loads.
- **Every load behind its store, trip by trip: decided by the proofs session as its own, and built**
  (`normalize/behind.rs`). Its words: the statement level is right, "the trip level IS owed, and there is a test
  that needs no run"; where a turn of the loop does not mend it, "an error that names the kernel", not "compiled as
  it came". For each load and each store of one buffer the decision procedure is asked whether they meet at one
  cell with the store in the same step or a later trip of the loops they share. None for every pair: the kernel
  stands. A store that follows in later trips alone: each shared loop is turned in turn and every pair asked
  again. Else the kernel is an error that names the load and the store. **A cell that depends on itself is told
  only of an update in place,** a store whose value reads a load of its own cell in the same step; a longer cycle
  is refused, which is safe and refuses kernels the owner's wide rule reads. The loads inside a subroutine are not
  read.
- **What that check found: five decided cases, eight nodes of the form cases, are refused by name where they
  passed.** Nests that wait on each other over the steps (`s[t + 1] = one[t] + s[t]` in one nest, `one[t] =
  exp(s[t])` in the next). No cell depends on itself, and written as it came the first nest runs every step before
  the other stores. They had one key and a body that does not compute what the key says. The mend is the two loops
  as one, the loops step.
- **A budget for the decision of a whole-number test: decided by the proofs session as its own,** "set it by a
  count and not by taste": a hundred times the most steps any question of a test that ends takes. Measured over
  the whole suite: 1,021 steps among the tests that end, so 102,100. Past it nothing is told of a test, and never
  that it fails. It follows how a test is written, a known breach of "a refusal follows from what is computed".
  **It does not end the forty tests:** their questions took over two million steps each, and there are thousands
  of them, so with each cut at the budget the tests still run past their time. They end when the roll is built.
- **A review of the night's code by a second reader found ten faults, all mended, each with a test.** The ones
  that gave a wrong body: a loop of one trip that starts the fold of a loop inside it was taken away, and the loop
  around then started the fold; a loop was turned though it folds, or holds an update in place beside another load
  of that buffer; the store-order check took a value for a load of the cell because another value had its name;
  a reduction was cut out rounded by a reader though a later loop goes on with its total; a choice kept its type
  by its name, so two choices of one name were mixed. The ones that refused a right kernel: an update in place
  with no loop around it, two nests that each need a turn, a state read at a place a size of the kernel moves.
- **The host runner gives a value its own name where it would hide a buffer or is a word of C++:** a kernel keeps
  the names its values came with.
- **Known, not mended: a traced loop of steps written out.** With no roll a chain of steps is written out step in
  step, and the index of a masked load grows to thousands of characters, on which the decision of a test does not
  end in minutes. About forty tests of the roll and of composed steps run past their time on it. The old form had
  the roll ahead of it.
- **The fold of a maximum in the run of a fingerprint** copied its operands at every trip: 84 seconds for a loop of
  80,000, now a tenth of a second, with the same fingerprint.

- **The key told `(A - B) * (C - D)` from nothing: mended.** The proofs session reported the trap (#1798): under
  one label for all buffers that product is nought whichever buffer is marked, so all four looked like buffers no
  cell depends on, and the kernel got the key of one that stores nought. A buffer that does not move under one
  label is now asked again with the buffers told apart, the ones that moved by what marking them gave and the
  others by their place among themselves; and a new label holds the label it replaces. The first label of a buffer
  from its declared type, its shape and whether the kernel stores it is not built: the run is not given the types.
- **The Tile lift places for itself: decided by the proofs session as its own, and built.** The lift took a
  kernel only where putting its stores back gave the statements in the order it met them. On a paging kernel that
  keeps a state the two differed in where plain statements stand beside the state's first store, and the lift
  refused. Its words: "the lift takes the put-back order as its own and the comparison of its two placements goes",
  with a check over pairs of whole statements. So the lift now takes a kernel where every statement that reads a
  buffer the kernel stores stands on the same side of each store of it once the stores are put back. The paging
  tests pass (14, where 9 failed), and no test of the Tile lift that passed fails.

- **The roll, first slice: decided by the proofs session as the next step, with a method that needs no walk.**
  Its words: "build the roll next"; propose by the fingerprint, confirm by the text, "and take no proposal on the
  hash alone". Built (`normalize/roll.rs`): a chain of subroutines, as fusion's join leaves them, where each calls
  the one before it and nothing else. Two links are one step where their bodies are the same text once names are
  replaced by the order they are first met in, the call of the link before by a read of the recurrence, and every
  whole number in the index of a load by a hole whose numbers move by one stride. The text decides and no hash is
  asked. The longest run of two links or more is one recurrence, its seed the subroutine ahead of the run. A chain
  of 400 links is one recurrence of 398 steps in 1.3 seconds; the first link and the kernel's own nest are not
  rolled.
- **None of the tests that run past their time ends with it.** A traced row loop has steps of nine subroutines, its
  extents grow by the step, and its tests and arguments name the step. The proofs session's answer, argued and not
  proved: copies are one loop where they are one body with one whole number in it, wherever the number stands, so
  every whole number on a coordinate is a hole (an index, an extent, a test, a whole-number argument; not a float,
  a type or a buffer); a step of several subroutines is compared with what stands between two states expanded;
  an extent that is a sum of the step is a range inside the fixed extent. Its cautions: two links fix any stride,
  so more pairs will look like a loop of two trips, which the decided pick orders and no rule of mine may bar, and
  the number of such rolls is owed to the owner; and the guards carry it until the proof is in. Not built.
  **Proved since (#1811 on `main`):** the step and the cells it stores may depend on the trip. **A trap to build
  around:** the number can leave the text at an end of a roll (a test on the trip decided away at the last trips,
  a growing extent whose first copy has one trip and so no loop). So the body is taken from two copies that still
  show the number, and a copy at an end is held to that body with its trip put in and simplified, not to its
  neighbour's text. The pick's code holds the start and the stride of every place the trip stands.

**Tests of the deleted rounds, removed from the crate:** a chain deeper than any number of rounds settles; a body
whose statements wait on each other is refused. The second is about names, not buffers: `w` reads `y` and `z` ahead
of both, and `y` is bound twice. The owner's decision on a name bound twice reads such a body in the written order,
so it is no longer a refusal. The proofs session asked to keep it, taking it for the refusal of a load ahead of its
store; that refusal has tests of its own. **Kept red:** a chain of literals read at any length, which is a literal
read through its name and waits for the writer's terms.

**Tests of planned steps, red and listed.** In the crate: the comparison of a body's values (the walk); the names
of a tree combine; values a number apart named over one coordinate more (the roll); two readers of nests off the
cells; a loop read as the nest of its digits and a store at the digits of one loop (digits); the cut's reading of a
reduction rounded by its one reader; a chain of subroutines each read at two cells (the roll). In the replay: the
one spelling of a test (the expression rows), and the bodies the fingerprint refuses in the identity cases and the
order test.

Held by it for the owner: the number of a limit on tests in one part; the start of a maximum, which moves the
compiler's table, the form cases and the proofs in one step; whether the proofs on an index as a number are kept.

### Where that night ended

The branch is at the commit after `39ce2172a`, pushed. On the pull request: `lint` and `pypi` pass; `native` fails
on the crate's tests of planned steps; `test` fails.

**The whole Python suite, on the VM, final tree: 1,255 tests red of 15,590.** Before the deletion 266 were red; with
the first writer alone, 4,035.

| Red | Why |
|---|---|
| 537 | Stored kernels are re-keyed: 261 corpus cases say stale, 276 tests find no row under strict evidence |
| 161 | A test picks the one seam or the one kernel and finds none or several: a value read twice is not named |
| 46 | A store beside its fold: the loops |
| 35 | Run past their time: a traced loop of steps written out, which the roll makes one recurrence |
| 35 | The fingerprint is not told: a named size, a window, a cell stored twice, a limit, a literal, an infinity |
| 13 | The order of statements the Tile lift asks for |
| 8 | A load ahead of its store: nests that wait on each other, which the loops step makes one |
| 4 | A worker crashes on four golden programs (428 to 431) |
| 416 | The rest, spread over some sixty files: shapes of kernels the writer's steps decide |

**After the Tile lift's change a whole run has 1,247 red:** the nine paging tests pass, and the eight tests that
are red where they were not are of the causes above (a stale case, one form, a seam), tests the run before did not
reach or cut off by time.

**With the roll's first slice a whole run has 1,243 red,** and 33 of them run past their time. One test is red
that was not: a spelling of a convolution that is not one kernel with the others. Its sibling spellings were red
before the roll for the same cause, the writer's one form for the loops and the names of a kernel, and it is not
of the roll's doing; the run before cut it off by time.

**The roll for the traced loops is built and kept on a side branch,** `prototype/roll-steps`, one commit on top
of this branch. Decided by the proofs session as its own ("of your four choices, finish the roll"). A state of a
chain is found by what a step reaches: the nearest subroutine of its parameters through which alone the step and
what stands between the two reach anything older. A link is the state written with what stands between expanded.
Every whole number on a coordinate is a hole (an index, an argument, a test, a range, the extent of a loop), with
a start and a stride of its own; an extent that moves is a range inside the widest extent. On the traced row loop
that did not end: one recurrence of five steps, written out in four hundredths of a second, and the written body
has the fingerprint of the body as it came.

**Answered by the owner, relayed by the proofs session (2026-12-28), and fallen away the same day** (no body
is owed, see the decisions of 2026-12-28 below): is a chain each link of which reads the
one before only at its own cell a recurrence? His words as relayed: "Roll every chain, one rule with no corner". It
was said in the proofs session's window and not in this one, so it stands here as relayed. What follows:

- Every chain of copies is one recurrence. Nothing is asked of whether something moves, or of where a link reads
  the one before. `tanh(tanh(tanh(tanh(x))))` is a recurrence of three steps on the seed `tanh(x)`.
- The test "a chain that derives no state fuses without carried state" held a requirement that changed. It is
  rewritten to the new form, the same two kernels held to the recurrence; not deleted and not marked.
- Two links are a chain, so an op applied twice in a row is a loop of two trips. The count is owed: rolls of two
  trips over the suite and over the goldens' kernels, and which ops they are.
- Unchanged: seed first; a first or last copy that differs stays outside; the pick's order; a loop of one trip
  written as that trip, with its three limits.
- For lowering, to watch and report and not to mend by a rule in the form: a short recurrence at one cell where a
  pointwise expression stood. Where the Tile lift or a schedule handles it worse, that is a finding with the kernel
  and the number.
- The roll comes to this branch when a whole run with it is no worse than with the first slice.

**The owner then chose, in this window: "Fix the seven first. Make the roll's search not write each candidate
out, then decide."** Done on the side branch, and the decision on bringing the roll over is his.

**What the profile showed, in the order found.** The guess above was half right.

1. The first sample put all the roll's time in one question: does every read of the state before fall in a cell
   that state has. It takes the exact range of each argument, which goes to the Presburger decision, and it was
   asked of every candidate. It is asked now of the links whose texts are one step alone.
2. With that gone, the time was the writing out of candidates. Every subroutine was written out down to the nearest
   state of its parameters, and for the subroutines of a chunk that are no links that state is the same far one:
   at four chunks 247 candidates, the costly ones three times the cost of the one before. The search now settles
   its chains from the calls alone (which state each subroutine stands on, and the chains of one link on one
   state), and writes out only the links of a chain of two or more, each once.
3. With that gone, the time was in the placement of stores built that night, not in the roll: the walk that
   finds which loads feed a store read every loop's body twice, so two to the depth of the nest. It reads a body
   a second time only where a statement reads a fold carried over that loop.

The chunk rule of four chunks fuses in 5 s where it took 21 s, to the same text; of eight chunks in 7 s. With the
first slice four chunks do not fuse in nine minutes.

**The search is by the calls, and the text decides. No fingerprint is asked.** The proofs session's proposal was
a fingerprint of each subroutine to propose pairs. The calls alone were enough to stop writing out what is no link.
The proofs session agreed: for chains of subroutines the calls say everything a fingerprint could propose.

**The walk that finds which loads feed a store reads a loop again until no set grows,** where a statement reads a
fold that is not its own, and once where none does. Twice, as built that night, was wrong: a value carried through
three folds of one loop arrives on the third reading. The proofs session's case, held by a crate test.

**The count of the night before was unfair, and why.** A test stuck in a native call is not stopped by the time
limit, which waits for Python; it never ends, and a run stopped by hand does not record it. Tests queued behind it
never run. So "seven run past their time that did not" was wrong: with the first slice those tests never ended
and were not counted, and with the roll they reach Python and are counted. The runs now record every test that
finishes, and two runs are compared on the tests both finished.

| run | finished | red | stuck at the end | past their time |
| --- | --- | --- | --- | --- |
| first slice, run again | 17,713 | 1,249 | 21 | 34 |
| the roll, before the search was mended | 17,726 | 1,244 | 15 | 20 |
| the roll, the search mended | 17,747 | 1,253 | 8 | 14 |

Among the 17,708 tests the first slice and the mended roll both finished: 1,242 red with the first slice, 1,229
with the roll. No test both finished is red with the roll and green with the first slice; 13 are green that were
red. 39 tests finish with the roll alone, 24 of them red and 15 green, which is why its red count is higher. Five
finish with the first slice alone; none of them is stuck with the roll, they stood in the queue of a stuck worker.
Stuck with the mended roll: seven programs of the golden and the host run of the chunk rule.

**Of the seven:** five now end and are red on picking the one kernel of a kind, the family already red; one runs
past its time; the chunk rule compiles and its host run does not end.

**The chunk rule's host run, not of the roll:** the body as it came computes a value where it is read, and the
loops of the chunk nest thirteen deep. That is repeated work, the step not built. The chain of states from chunk to
chunk is also not rolled yet: the kernel of eight chunks is 44,777 lines where that of four is 2,633.

**What the roll writes for the two tests that held "derives no state".** Both are held to their values alone now,
since no body is owed (see the decisions of 2026-12-28 below); they pass with the roll and without it.

- `tanh(tanh(tanh(tanh(x))))`: seed `tanh(x)`, a recurrence of two steps, and the fourth `tanh` in the kernel's
  own nest, since the copy the kernel stores is no link.
- The GELU, `0.5*x*(1+tanh(0.797*(x+0.044*x*x*x)))`: the chain is the cube. Seed `x * 0.044`, then two steps
  `before * x`.
- `tanh(tanh(x))` alone is not rolled: fusion's join writes it as statements of the kernel, with no subroutine.

**The count of rolls over the RTX 5090 golden's programs.** 467 programs lower in five minutes each, to 533
kernels; 21 do not (the chunk rule's family and programs 428 to 434). The roll fires once: program 436, two steps,
the step `before - 1`. Three recurrences are given by the trace, of 256 steps. The count is low for two reasons
that are not built: the copy a kernel stores is no link, and a chain the join wrote as statements holds no
subroutine to roll. So it says little yet of how many ops applied twice will become a loop of two trips.

**For lowering, found in the whole run with the roll:** `Lambda body must be pure` where a piece is lifted (a call
of a recurrence where a pointwise value stood), one test; two realization cases re-keyed. The three tests looked at
by hand (a piece that becomes its target, a coordinate walked by its digits, the rotary cache store) are red with
the first slice too.

**Not built of the roll:** the copy a kernel stores as the last link; the ends (the first copies of the row loop
stay outside, their number having left their text); the first link where it loads the seed's buffer; the chain of
the chunk rule's states; operands of one sum; a chain the join wrote as statements.

**The crate:** 189 tests pass and 9 are red, each of a planned step; the replay is red on what the fingerprint
refuses and on the one spelling of a test. `emmy-ptx` and `emmy-pure` pass.

**Not done, in the order the proofs session would build:** the roll; a value read twice named; the loops. Each
rests on the walk, the exact comparison of two values that gives the arguments, which is not built and whose
stored cases (`tests/compiler/numbering/`) state the old rule for parameters. On the run of a fingerprint: the kept
cells (corners for a store, trips for a sum), which the named sizes and the limit wait for.

**Owed cleanup, from the review:** the placement of statements rewrites an ordering the crate has
(`order::ordering_constraints`); the store-order check and `may_store_one_cell` build the same question; the two
lists of texts are a second way to mark an expected failure beside the header mark, and the note on the form cases
does not say so yet.

## Decided by the owner on 2026-12-28, relayed by the proofs session

All of this was said in the proofs session's window and not in this one. It stands here as relayed, in his words,
in the order given. A later line replaces an earlier one where they differ.

1. **"Build the walk next, restamp once at the end."** The first half is replaced by 5. The second stands: the 261
   stale corpus cases stay red until the one restamp. The proofs session reads the list of stale goldens as made
   for this (its own reading); the nightly fill of golden measurements pauses while that list holds a name, so
   nothing is put on it before the owner hears that here.
2. **"Pick your decisions for simple cases. Show me the one most problematic with example."** The proofs session's
   picks of the night stand as decided for the owner: a load that no turn of a loop puts behind its store is an
   error by name; a longer cycle is an error in the writer; the Tile lift places for itself with the check over
   pairs; the decision procedure's budget of 102,100 steps; a named size at the 16 runs of #1788 until timed. New
   under the same mark: the limit on tests in one value is a budget of the walk's steps, by the rule of the
   decision procedure's (a hundred times the largest question a finishing test asks), "not told" past it, logged
   and counted. The walk is built with a counter of steps from the start.
3. **"fewest loops, then the smallest seed"**, then **"Your reading is right, keep loops of three and six"**: the
   pick of a chain. It fell away with 4 the same day.
4. **"Stop requiring one body, remove all rules. Update the theory. Communicate the decision to the Solver
   Fixes."** What is in force, as the proofs session states it:
   - Identity is the fingerprint, decided by the walk where two fingerprints meet. The key of a stored kernel is
     the exact hash of its stored body; lookup is by fingerprint; a live kernel that matches a stored one compiles
     the stored body as it stands.
   - The writer owes three things: its body computes the kernel's table (checked always); it is a function of its
     input and makes no random choice; every load stands behind its store.
   - The writer owes no particular body. Two spellings of one computation may be written as two bodies, and no
     test may call that a fault.
   - Every rule that only chose between bodies of one table is gone: the pick of a chain, the order of a set by
     fingerprints, most copies first, the fewest minus signs, the order of names, the last ties of the loop tree.
     Where the writer must choose it takes the first it finds, in the order of its input.
   - The steps stay as steps the writer may take, each proved right: the roll, a name for a repeated value, loops
     joined, a value out of a loop. A step is taken where it pays: the roll for the kernels that do not end written
     out, loops of one level as one loop where the check of loads behind stores needs it.
   - "Roll every chain" and what hung on it fall away, with the counts asked for under it.
   - Unchanged: the laws; the fingerprint and its one-run rules; the walk and its one law of a multiple; by value
     and the wide rule; types as roundings; the check of every written body; errors by name; the budget.
5. **"Kept cells first."** With no required body, a kernel the fingerprint cannot read has only its text for an
   identity, and it reads 173 of the 1,642 real kernels of the RTX 5090 golden. The kept cells of a store are the
   corners of its cells, of a fold the corners of its trips (#1799, #1806). Owed with the build: the coverage
   before and after by class; every group of kernels the full fingerprint joins and the short one splits, and the
   other way; the time of the body check on kept cells against every cell on the worst kernels. Then a number for
   a named size, then the walk.
6. **On ops,** nothing to build before the kept cells: "do two things: the "read as" for situations when it is
   just convenient to prove properties add(a, negative(b)); and a normalization pass with a set of rules that
   replaces operations, i.e. x * x => pow(x, 2) similar to what we have in the code. Then prove that kernels that
   all ops in the table are normalized to the same thing". And: "Keep exp opaque". The table is one row an op:
   its algebraic properties, what it is read as, how its value is read. The proofs' note is `opset/` in its
   folder. Owed from here: the rules the simplifier has today as "from, to", the ops with a definition and where
   each is used, and for each composite whether the op and its text are one value at the type.

**Carried out here so far:** the chain test holds its values alone; the walk of loads that feed a store.

**Not carried out until the owner confirms 4 in this window,** since it rewrites many tests: a form case held to
one fingerprint key, each written body to its own fingerprint and to the runner's answers, with no text compared
and the two checked-in lists of texts gone; each test that holds a kernel to a text of a form rewritten to the
fingerprint; the documents that say every body takes one canonical form changed at the end of the pull request.

## Built: the kept cells, first stage (2026-12-28)

The owner's order, relayed: "Kept cells first". Built for the one shape where the proofs' sample is plain, and
every other shape refused by name.

**What is built.** A run of the kept cells takes the first two and the last two trips of every loop. That is the
proofs' sample (the corners and the cells one apart from a corner) on a box that one statement stores at an index
with one loop a coordinate. A fold takes the first two and the last two trips of its range where no other statement
of its loop reads it, and is then marked, so a sum over eight trips is not the sum of four terms written out. The
sum over the kept cells starts from a number of its own, so a fingerprint of the kept cells never meets one of
every cell.

**When it is used.** A kernel is told by every cell, as before, and by its kept cells only where the run of every
cell is past its limit. So no fingerprint that was told before moved. It also means one kernel can have two
fingerprints by its size, on either side of the limit; the proofs take the kept cells always. Put to the proofs
session.

**Refused by name, and so told by every cell or not at all:** a buffer that several statements store; a range
that follows an outer loop; an index that is not one loop a coordinate, or no sum of its loops; a store under a
test; a store of several values; a loop that stores and folds; a fold that another statement of its loop reads; a
kept cell that loads a cell the kernel stores (the run does not compute a cell on demand yet). The refusal follows
how the kernel is written: a box in two halves is refused where the box whole is not. The proofs ask that it
follow the cells alone, which needs the corners of several stores together.

**Counted on the 1,642 stored kernels of the RTX 5090 golden** (1,640 answer in 150 s):

| | Kernels |
| --- | ---: |
| Read over every cell (173 on `6321a264c`) | 166 |
| Too long for every cell | 910 |
| of them read by their kept cells | 691 |
| Read in all | 857 |

The 219 too long and still not read: 181 store at an index that is not one loop a coordinate; 20 are too long on
their kept cells too; 8 meet a conversion from a float to a whole number; 6 store under a test; 3 meet a number
their type does not hold; 1 stores at an index that is no sum of its loops. Not too long and not read, as before:
324 a named size, 109 a loop over a window, 57 a conversion from packed fp4, 46 from a float to a whole number, 27
a store at a loaded index, 1 a number its type does not hold.

**The split test, on the 142 kernels read both ways:** 141 groups by the key over every cell and the same 141 by
the key over the kept cells. No group is joined one way and split the other.

**Joined among the 833 read by kept cells:** seven pairs beside the known one (1544 and 1563). Each is a matmul
with `f32 v0 = in0 * in1` against `v0 = in0 * in1`. They are one computation where the buffers are f32 and two
where they are f16; the run is not given the types of buffers, the piece listed as not built. No miss of the
sample.

**Time.** On the 142 read both ways: 136 s over every cell, under one second over the kept cells. A run of the
kept cells of a kernel too long: median under 0.01 s, worst 3.6 s; its key: median 0.02 s, 95th percentile 4.6 s,
worst 37 s.

**The proofs session's answers, its own under the owner's word:**

- *The seven pairs are a wrong join, and it comes first.* For f16 buffers the run joins two kernels that round
  differently. The run is to be given the declared type of every buffer and the type of every value, so a
  rounding the body does not write is in the hash where the buffer's type makes one. Then the pairs split where
  the buffers are f16 and stay joined where they are f32. No fingerprint of the kept cells names anything before.
- *Kept cells only past the limit: accepted for now, refused as the end.* A fingerprint that depends on whether
  the full run ends follows how the kernel is written and how fast the machine is. Listed as a breach. Kept cells
  always, once they read everything the full run reads.
- *The fold's mark holds the count of trips.* One mark alone joined a sum of a term that does not read the trip
  over 8 and over 100 trips, `X[t / 4]` over 99 and 100, and `X[min(t, 5)]` over 50 and 100. Mended, with the
  three pairs as a test. The number and not the text of the range: a sum in two halves is a lost match.
- *The named size next,* then the second stage of the kept cells: the corners of several stores of one buffer
  together (`corners_of_parts`), a cell on demand, an index that is a sum of loops.
- *The pass over a table of ops is new code,* not a mending of the simplifier, which is local rules from the
  leaves up. Planned after the named size, from `opset/for-the-normalizer.md`.

**Order from here:** the wrong join of the sample; the rest of the second stage of the kept cells (several
stores of one buffer, a cell on demand, a store under a test); a loop over a window; the pass over ops; the walk.

### Buffer types in the run, and the count again

The run is given the type each buffer is declared at. A cell is loaded at that type, and a load that states
another converts it; a store rounds to the buffer's type, written in the body or not. A buffer starts under a
label of its type and whether the kernel stores it. With no types given, a cell is read at the type its load
states, as before, so the form cases and the crate's replay are unchanged. The shape of a buffer is not in the
label yet.

Counted again on the 1,642 stored kernels, each with the types of its buffers from the golden:

| | Before types | With types |
| --- | ---: | ---: |
| Read over every cell | 166 | 179 |
| Too long for every cell | 910 | 914 |
| of them read by their kept cells | 691 | 691 |
| Read in all | 857 | 870 |

No kernel that was read is refused now. The thirteen newly read met a conversion from a float to a whole number
before; 19 more now stop at a store at a loaded index instead of at that conversion.

**The seven pairs and 1544 with 1563 are all apart now.** Each pair was a kernel over f32 buffers against one over
f16 buffers (or f16 against bf16), which the run could not see.

**The split test, on 151 read both ways:** 150 groups by each key, none joined one way and split the other.

**Two pairs share a key among the 842 read by kept cells:**

- 748 and 1614, a right join the types made: an f16 linear that stores its f32 sum, against the same with
  `f16 v1 = acc0` written before the store. The store rounds to f16 either way.
- 248 and 265, a WRONG join: `where(0 <= r, images[max(r, 0), a], hidden[0, a])` with `r` a loaded whole number,
  against a plain gather `rows[r, a]`. A run drew a loaded whole number from nought to 32,767, so the test
  `0 <= r` held in every run and the other branch was never taken.

**Mended: a loaded whole number of a signed type is on both sides of nought.** The proofs' document asks for it
("the numbers need both sides of 0"). Such a number is on one side in a run and on the other in the next. Counted
again: 248 and 265 are apart, and the one pair left among the 841 read by kept cells is the right join of 748 and
1614. The split test on 151 read both ways: 151 groups by each key. Read in all: 869, one fewer, since kernel 258
now meets a whole number that bf16 does not hold and is refused by name. The 46 red nodes of the form cases are
the same 46 as before.

**The draw could not be the whole mend.** No draw makes every test take both sides: `r < 100000` and `r == 7`
are never split by a sign. The proofs session first advised a set of the arms not taken beside the values; that
was built, and the proofs' own session refuted it the same day. A set says neither which choice an arm belongs
to, nor where the choice is used, nor which test it was, and three pairs showed each.

**What stands: each cell is told with a second hash that takes no side** (the proofs session, argued; its
statement `both_arms` is in an open pull request). A run that met a test on a loaded value is followed by a
second run of the same kernel that takes no side:

- a comparison that reads a loaded value is a flag, a value of the comparison and its two sides: `x > y` is the
  flag of `y < x`, `x <= y` is one less the flag of `y < x`, "and" is a product;
- a choice is its other arm and, as often as the flag holds, what its first arm is more: `no + flag * (yes - no)`,
  for a `where`, a choice inside an expression, and the branches of a select;
- a statement under such a test runs on both sides, and a store there is that choice between the new value and
  what the cell held; a fold is the choice between what each side leaves;
- a loaded whole number stays a number, so what is computed from it is computed as before.

Each cell goes into the key with what it holds in both runs; a run that met no such test is its own second run.
By the laws of a sum and a product equal arms are that arm, what both arms share stands outside the choice, a
comparison used as a value is the choice between one and nought, and a test negated with its arms swapped is the
same choice. The sign of a loaded whole number is drawn like the rest of it.

Lost by it, and allowed: a minimum written as a choice on loaded whole numbers is no longer one kernel with
`minimum`; a choice under the same test again; two stores under opposite tests against one `where`. Not counted
on the stored kernels.

Counted again: read in all 1,038 where 1,044 were. Six kernels are refused by name in the second run, at a
conversion from i64 to i32 of a value that is a choice. The groups are the same: 171 by each key on the 171 read
both ways, and the same two groups share a key. The form cases: the same 82 red of 2,503, none new. The crate's
replay of the stored cases says what it said before, less one complaint that was a false alarm.

**Two kernels are compared over the same cells.** A kernel is told by every cell where that run ends and by its
kept cells where it does not, so a body on one side of the limit and the same body written longer never met: the
replay said of one written body that it stored another value. A comparison now takes both bodies over every cell
where both runs end, and else both over the kept cells (`alike`). The breach itself stands until the kept cells
are taken always.

### A coordinate in digits, and a wrong join the sample makes

Nearly all the stored kernels refused for their index store at `O[a, 16 * q + r]`: one coordinate that two loops
give in digits. Where each loop of such a coordinate is a whole block of the one before, its cells are one range.
The loops take their kept trips and the store keeps the two cells at each end of the coordinate, so the kept cells
are those of the same coordinate under one loop. A digit that leaves cells out is refused as before.

| | Before | With digits |
| --- | ---: | ---: |
| Too long for every cell | 910 | 910 |
| of them read by their kept cells | 690 | 865 |
| Read in all, of 1,642 | 869 | 1,044 |

The 45 too long and not read: 23 too long on their kept cells too, 8 a conversion from a float to a whole number,
8 a store under a test, 4 an index the kept cells are not told for, 2 a number its type does not hold. No key of
a kernel read before moved. The split test on 175 read both ways: 175 groups by each key.

**A wrong join, of three kernels (1427, 1428, 1429), not mended.** They are the rotary kernels of 204, 180 and
156 lines: one loads `sine` and `cosine`, the next `sine` alone. Each holds a loop of 80 trips whose body chooses
by the trip (`a < 18`, `(a < 36 ? 0 : a - 36) < 18`). The kept trips are 0, 1, 78 and 79, so the trips where the
other branches are taken never run, the buffer they load looks unread, and the three get one key. It is the limit
the proofs name for a short fingerprint (a test that holds only in the middle looks like no test), which the walk
is to catch, and the walk is not built. Two ways put to the proofs session: keep, of a loop whose body tests its
trip, the two trips at each end of every stretch where the tests answer one way (found by running the tests alone
over the range); or refuse such a loop by name until the walk is there.

### The second run and the sample, held to what the proofs' sessions found by running them

**The second run joined six pairs wrongly** (`tests/second-run-breaks.md`, shown on this code). Each time
something in it was a number of the run and no hash. Mended after that session's sketch: where the run takes no
side, every load is a hash, of a whole type too; a test that is no mask and no flag is asked whether it is
nought; `<=` of floats is a flag of its own, since a float can be no number; a choice converts both arms to the
type they share; a test that is one less a flag is that flag with the arms swapped; a statement under such a test
runs both sides from the same cells and each cell is the choice between what the two sides leave. A conversion
and an operation at a narrow whole type are roundings there. The six pairs are a crate test, two keys each; the
opposite test with its arms swapped, and two sides of a test against one `where`, are one key each.
Lost by it, and allowed: the laws of a quotient of a loaded whole number (`(i // 4) // 8` against `i // 32`).

**The sample joined kernels that differ in the middle of a range** (`corners/stretches.md`, shown), with no test
in the loop at all. Two trips at each end tell an index that is a whole-number sum of the loop variables, and one
term of up to three loads of a buffer; nothing else. Built from its refusal:

- a loop of up to eight trips runs whole (five trips already fail with two at each end);
- a loop that takes its kept trips reads its trip as a whole-number sum, in an index or an argument of a call;
  through a clamp, a quotient, a remainder or a choice it is refused by name;
- the trip as a number in a value or in a test is refused; so is an inner range that follows the trip;
- more than three loads of one buffer at the trip are refused; so is a fold whose term combines two loads of one
  buffer the way the fold combines its trips (a sum in a sum, a product in a product, a maximum in a maximum).

**Then built: the range cut at the tests of its trip** (the note's "build it, with five changes"). Everything on
the trip that is no sum is a test: a comparison, a minimum or a maximum, a choice, a quotient, a remainder, an
inner range that may be empty, in an index too. The range is cut where a test changes its answer. Each test is of
a whole-number sum of the trip, so its answer changes one way along the range and the cuts are found by halving,
with no run of every trip; a test of what another test cuts is refused for that reason. A stretch of up to eight
trips runs whole. A longer one keeps two trips at each end, and what the loop folds over it is folded from
nothing, marked with its own count, and folded into the total, so a loop and the same loop turned, or written as
two loops, are one kernel. A range cut into more than 64 stretches is refused, and so is a test that reads the
trip and another loop that takes kept trips; a loop around that runs every trip is one number at a time, and its
test cuts the inner range afresh at each trip.

**The lost matches of the replay, by name, with the reading that would bring each back.** A lost match is one
kernel with two keys, or a refusal: it costs a duplicate and never a wrong body.

| Pair of the proofs | What the key does | What would bring it back |
| --- | --- | --- |
| A quotient as a fresh value: `X[i % 1, i // 1]` and `X[0, i]`, `i` loaded | two keys | The laws of a quotient and a remainder on a loaded whole number; the run draws one |
| A quotient that belongs to its divisor: `i // 4 // 8` and `i // 32` | two keys | The same |
| A mark that the operation sets: f16 `x + y - y` by way of f32, and `x` | two keys | A rounding to f16 of an f32 value that is an f16 value, dropped |
| The same at i16: `i16` through `f32` and back | refused | The conversion from f32 to i16 read as a rounding |
| A minus or a maximum that is rounded: f16 `maximum(x, -y)` by way of f32 | two keys | An operation that picks an operand rounds nothing at any type |
| A factor that both arms share: `t ? a * c : b * c` and `(t ? a : b) * c` | two keys | A choice read in one form, which the second run writes |
| A test under itself: `t ? a : (t ? b : c)` and `t ? a : c` | two keys | The same |
| Two stores under opposite tests | two keys | The same |
| A row that cannot be: `x < 1 ? a : (x < 2 ? b : c)` in its two nestings | two keys | Tests on a loaded value decided together |
| One comparison spelled in two ways: `x + 1 < y + 2` and `x < y + 1`, loaded | two keys | A comparison of loaded values read as their difference |

Still to come from the proofs and not built: the sample reading one fold for each summand, which brings back three
more that will show as two keys until then; and the number of kept trips chosen from the piece.

**The table of sizes is the proofs' file now** (`proofs/sizes.json`, held to the crate's table by a crate test). One
run takes every size equal and three take sizes in the middle, in place of four prime runs, so a test that two
sizes are equal and a test of a size against a literal in the middle are told. A kernel that divides by the
difference of two sizes has no key. The file of pairs marks 12 pairs that no fixed list of sizes tells (a clamp or
a test between two sizes of the list, a remainder in the middle, a divisor that does not divide 430,080); the
replay holds none of them and says how many are told all the same: 6.

**Two more refusals of the sample,** each a way one key stood for two kernels, found by the proofs' session and
mended with its pair as a test first: a range that follows a kept loop and has a test of its own, since it slides
past its cut and every kept trip of the outer loop lies on one side of two different cuts; and an index with a
product of two loops. On the stored kernels the first costs 2 and the second none: 1,089 are read (173 over every
cell, 916 by kept cells alone), and only the two right joins share a key. Eleven do not answer in 150 s.

**Where the time of a slow key goes** (timed on the fifteen slowest kept keys, 72 to 138 s each). One run of the
kept cells takes 1.5 to 2 s on them, and a key is 45 to 74 runs: one run for each buffer marked (11 to 15), two
rounds of labels at a run a buffer (20 to 28), and the fingerprint itself, which was computed twice (6 runs, or 32
with a named size). None takes a second run, and none asks a buffer again over every run. The fingerprint is now
computed once, which takes 3 or 16 runs off each. What a run spends its 2 s on is not split. Three of the eleven
kernels the recount lists as not answering in 150 s are refused at once on their kept cells: it is their run over
every cell that is slow.

**Step 4 of the operations table is done:** the cluster column went earlier, and the `rounds` column is gone
now. Nothing read it, and the proofs withdrew their word to keep it: their file of rounding is a row for each
rewriting and no column of an operation. Every table the crate still exports to Python has a reader.

**Which keys may name a kernel.** A key over every cell. A key over the kept cells of a kernel with one sampled
loop and no loop inside it: the statements for that are proved. For a sampled loop inside another the count of
loads is argued, and its last three versions were each broken by a new pair; there a kept-cells key only proposes
a match, and the walk decides, even when every pair of the proofs' file passes. No kept-cells key names a kernel
until the walk exists.

**How many stored kernels sample two nested loops** (asked by the proofs, to decide whether refusing them is the
simple answer; a structural count over the 1,642, a loop sampled where it has a range or more than eight trips):

| | Kernels | Read by kept cells today |
| --- | ---: | ---: |
| A sampled loop inside a sampled loop, loads of one buffer by different steps along one of them | 519 | 146 |
| A sampled loop inside a sampled loop, every buffer's loads by one step | 985 | 829 |
| No sampled loop inside another | 138 | 97 |

So nested sampling is the rule: refusing it leaves 97 kernels read. Refusing only the 519 with different steps
costs 146 of the 1,072 read today, and every key left would then rest on loads that move by one step.

**Counted to the wording of the statement the proofs now have for a sampled loop inside a sampled loop** (proved in
Lean since #1848): on every sampled loop, every load of a buffer inside it
moves by one step, each loop taken alone; an index is a sum of the loops and no product; nothing else reads the
loop. Over the 1,642 stored kernels, each with what the key over its kept cells does today:

| | Kernels | Key | Refused | No answer in 150 s |
| --- | ---: | ---: | ---: | ---: |
| Meet it on every sampled loop | 843 | 722 | 121 | 0 |
| Meet it but for a load that stands still beside one of its buffer that moves | 202 | 200 | 2 | 0 |
| Fail it by loads that move by different steps, and by nothing else | 364 | 150 | 206 | 8 |
| Fail it by something else: the trip as a number, a test of a test, a test on two loops, a sliding range | 233 | 0 | 230 | 3 |

So 722 keys rest on the statement, 350 keys do not yet (200 of them by a load that stands still alone), and
everything the other conditions rule out is refused already. Running whole the loops along which the steps
differ brings all 566 of the middle two rows under the wording, at a cost: the trips run whole along the worst
nest have a median of 1,048,576; 131 kernels stay at 4,096 or fewer (84 of them have a key today), 259 at a
million or fewer, and 13 have such a loop with no number of trips.

**The replay asked every cell, not the sample, and that hid a wrong join.** It took each key as a caller takes
one, which is over every cell for kernels as short as the proofs' pairs, so its clean results on the stretches
said nothing of the kept cells. It holds the stretches over the kept cells alone too now. That found one key for
two kernels at once: two loads of a buffer in a loop run whole inside a sampled loop, one standing still along
the sampled loop and one moving. A load that stands still is now a load of its buffer by a step of nought, so
beside one that moves the two move by different steps, refused past three. Over the kept cells the stretches
give: 15 pairs of two kernels, 14 two keys and 1 refused; 18 that may be refused, 1 two keys and 17 refused; of 7
pairs of one kernel, 3 two keys, the ones waiting for one fold for each summand.

On the stored kernels the mend takes 140 keys: over the kept cells 933 kernels have a key and 702 are refused
(1,072 and 559 before); read in all, 950 (173 over every cell, 777 by kept cells alone). Only the two right joins
share a key. It is the second row of the table above, as the strict reading has it.

**The walk is built, its first slice** (the owner, here, to "the walk, the op table or the form cases": "Build the
walk"). `fingerprint::walk` compares two kernels as graphs of their stored values and gives the renaming of
buffers and sizes, or "not told" with a name. What it knows beside names: the two operands of an operation that
commutes either way; the stores in any order unless one overwrites or reads another; a type the buffers imply,
stated or not. No law, no multiple taken through a sum yet, no loops compared but as written. A budget of
2,000,000 comparisons and of 64 matchings held at once; past either, not told.

| What it was run on | Result |
| --- | --- |
| The proofs' pairs of two kernels, all files | 90 pairs, none called the same; six of them have one key |
| The proofs' pairs of one kernel | 3 of 39 found the same; the rest differ by a law it does not know |
| Each stored kernel with itself | 1,588 of 1,642 the same; 54 not told by name |
| Stored kernels of one shape | 7 pairs in 1,582 shapes: 4 the same, 3 not told |
| Stored kernels that share a key | The 4 pairs that are the same: the walk and the keys agree everywhere |

Not told by name on the stored kernels: 32 a recurrence, 22 a fold with two updates. A load at a loaded place, a
store under a test and a loop over a window are read, each compared as written; before that 345 were not told.
The three pairs of one shape that are not told differ in the type a buffer is declared at, so they are two
kernels. The two groups that share a key, {24, 962, 1615} and {748, 1614}, are now decided and not only read by
eye: they differ in a type that their buffers imply.

**The walk was broken by the proofs' session and mended** (its note `walk/built.md`: eleven pairs of different
kernels called the same, on the walk as first built, from four causes in how a kernel is read into a graph; the
matching was at fault in none). Each pair is a crate test, red first.

- *A fold did not say at which depth its own loops stand.* A loop is told by its depth, and a sum taken ahead of a
  loop is read inside it, so a loop of the sum and the loop around its reader were one name. The shape of a
  softmax: the maximum over a row, taken off each element, against the maximum over one element. A fold holds the
  depth its loops start at.
- *Where a load stands among the stores of its buffer, and which statements share a loop, is not in the graph.*
  A kernel that loads a buffer it stores, or stores one twice, is not told at all, also from itself. The better
  mend, a mark on each load for the stores of its buffer behind it, is not built.
- *A name a loop folds was read inside the loop as an older value of that name.* A loop takes the names it folds
  out of scope, so such a read is not told.
- *The sizes of the loop a window is of were dropped.* They are matched like the others.

After the mends: the proofs' 90 pairs of two kernels are still never called the same; on the stored kernels the
walk reads 1,582 (6 fewer, the kernels that load a buffer they store), and agrees with the keys on every pair.

**Broken a second time, and mended** (the same session, a new search over folds that are read while they run or
that share a name: 5,976 and 5,832 pairs with two keys called the same in two sets of 60,000 kernels; fifteen
pairs of it are a crate test, red first). Two causes, both in how a fold is read, both older than the first mends:

- *A running value read in an expression was taken for a size,* so the fold was not in the graph at all. A name
  that some statement of the kernel binds, read where nothing has bound it yet, is not told now: a running value
  and a value read ahead of its statement alike.
- *Of two loops that hand on one fold the last won, and a name a loop inside folded was folded again by the loop
  around.* A second fold of a name is not told, where it is updated and where a loop hands it on.
- *Taken back:* a third refusal, of an update that names other loops than the ones that start its fold. The pair
  it was built for is one kernel: a loop that seeds starts every sum its body holds, whatever loops the update
  names, and the key gives the two one key. The refusal stopped no wrong yes and lost that match; it is gone, the
  pair is held as the same, and the pair it was meant to be, with `seed=false` on the inner loop, is held as two.

On the stored kernels nothing moved: the walk still reads 1,582, and the 22 it refused as a fold with two updates
are the ones it now refuses as a value read ahead of its binding. So no stored kernel was read wrongly by this.

**The proofs' own file of pairs for the walk replays clean** (`proofs/walk.json`, #1854, each pair walked both
ways round by a crate test): the 7 pairs that are the same are found, each with a matching the file lists, 14
walks of 14; of the 16 that are one kernel by a law none is found, 32 walks not told; of the 28 pairs of two
kernels none is called the same, 56 walks. So the line "the walk is not to be trusted to name a kernel until that
file replays clean" comes off. What still stands: a kept-cells key that only proposes names a kernel where the
walk says the same with a stored one, and the walk's reading of this crate's kernels is held by these pairs and
no proof.

**With the fix of the recipe matcher merged from `main`** (#1853), eight of its tests are red here, none of them
a wrong value. The session that wrote the report ran them (its note `pure/for-solver-fixes.md`): all eight are
red by how their kernels are spelled, since a body keeps its spelling on this branch where `main`'s normal form
removed it. Five hold a fold that sums an expression, which the lift does not read. Three do not fuse because
the second loop is named `c`, so the coordinates come in another order of names, and for a bare copy and two
operations in one statement. Respelled, all eight pass; they are left as `main` wrote them, since that a test's
outcome follows a loop's name is the fault to keep in view. Recipes do fuse here: a traced softmax fuses. A
traced variance does not, because the traced length is a statement of its own (`let f32 n = 100.0`), which is
also the two red layer-norm tests.

The matcher's comparison of two terms took the whole-kernel key, which numbers coordinates away, so two different
rows could look alike: a softmax over matrix-product scores of two rows fused and was wrong by 3,900 at the merge.
It takes a key that keeps every name a value reads from around it (`canonicalize_value`), and that program,
traced, is a test. The two-row tests of the fix as spelled pass here only because nothing in them can fuse.

**The walk in the lookup of a stored kernel, first slice** (the owner, here: "Use it in lookup. A key match is
confirmed by the walk before a stored kernel is taken; refusals are logged").

- *What was found on the way.* A stored kernel is taken by its exact identity alone today, and that identity
  already follows no name of a buffer, a value, a loop or a size. So where two kernels differ only in names there
  is nothing for a walk to add, and what it adds is one kernel in two spellings. And no fingerprint key is in the
  compile at all: a kept-cells key costs up to two minutes a kernel, where the walk's own shape costs 0.04 ms and
  is exactly what kernels the walk calls the same share. So the lookup is by exact identity, then by shape, then
  the walk; a fingerprint would only propose pairs the walk, knowing no law, then refuses.
- *Built.* `SearchDB.same_as` gives the stored kernel a live one is and the live sizes under its names: the
  kernel's own row, else a stored kernel of its shape that the walk confirms, with buffers of one type and shape
  in the same roles. The pick reads every row through it. A candidate the walk refuses, and one with its buffers
  in other roles, is logged and counted and gives nothing.
- *What it takes today:* a type the buffers imply, stated in one spelling and not in the other, and the two
  operands of an operation that commutes the other way round where the loads stay in their order. On the RTX 5090
  golden that is kernels 1615 and 1614 against 24 and 748.
- *Not built:* compiling the stored body, renamed, in place of the live one, which is what the owner's design
  says and what would use a stored kernel with its buffers in other roles or its stores in another order.
- *Checked:* the whole suite on the lookup against the run before it: of 17,672 tests both finished, 1,228 red
  before and 1,227 now, none newly red, and the new test of two spellings green.
- *What it cost, and the mend.* The shape of a stored kernel is a column of its row, written with the row under
  the store's version (61), so a lookup lifts only the kernels of its own shape. Getting there cost two tries:
  reading every stored kernel's shape once a process, and then lifting each imported kernel a second time to
  write it, each took a compile of a golden program from about 170 s to about 300 s alone on the VM. The shape is
  now read off the same lift as the identity, in the import's forked workers, and that compile takes 150 s.

**Counted before anything is taught to it** (his rule: "refused pairs are logged and counted on the goldens
first"). The walk says where two kernels first differ, and the form cases hold spellings of one computation: of
their 168 pairs of spellings the mended walk finds 25 the same and tells nothing of 143. As a list of work, by
what each group waits for:

| Not told because | Pairs | Waits for |
| --- | ---: | --- |
| A place or a number is written another way: a choice or digits in an index, a clamp, a literal | 32 | Indices read in one form: the least digits, a range cut at its tests |
| The kernel loads a buffer it stores, or stores one twice | 25 | A mark on each load for the stores of its buffer behind it |
| Loops are written another way: around a store 11, of a fold 8, a fold at another depth 1 | 20 | Loops in one form before the walk: digits, cuts, a loop turned or joined |
| An operation stands where a load, a number or a fold stands, or another operation | 45 | The laws: a neutral element, a nesting, a sum written out, a sign, a multiple; one fold for each summand |
| A recurrence 8, a fold with two updates 5, a fold under a test 3, a window of a loop not around it 2 | 18 | The walk reading them |
| Another number of stores, or names matched in no one way | 3 | Looking at each |

Of the 45, about five differ by a multiple through a sum alone (a sum given in parts, a sum written out over a
buffer), so that one law would move about five pairs; the proofs session rules it is not built until a count says
it pays, and this one says it does not yet. On the stored kernels there is nothing to count: no two of them are
one kernel but the four pairs the walk finds.

Not built of the walk: the one law of a multiple through a sum and a product; a recurrence and a fold with two
updates; the log of refused pairs in a compile; the comparison of the values of one body, which names a repeated value
and whose crate test is still red; and any use of it in a lookup of a stored kernel.

**Three kinds of key, kept apart in every count from here on.** As a key is taken today, over every cell where
the run fits its limit and else over the kept cells, of the 1,642 stored kernels:

| Kind of key | Kernels | What it rests on |
| --- | ---: | --- |
| Over every cell | 173 | The run itself |
| Kept cells, on the statement for nested sampling by one step | 571 | Proved in Lean (#1848), up to the key and a collision |
| Kept cells that only propose | 206 | The count of loads, proved for one loop and one operation, argued inside another |
| No key | 692 | 685 refused, 7 with no answer |

The statement: for sampled loops inside each other, to any depth, where every load of a buffer moves by the same
step for each trip of each loop, standing still being a step of nought, two trips at each end of each stretch with
their places tell two kernels apart. It is a theorem about a small loop language: that this crate finds the
stretches, the steps and the key rightly is held by the replay, not by a proof, and a minimum or a product over a
loop, types and infinities are outside it. For loads by different steps the proofs showed that no fixed number
of kept trips is safe for every nested loop, not that every such kernel is keyed wrongly; the proof for
innermost loops of sums of products was dropped, since one stored kernel is of that case.

The last kind names no kernel until the walk exists, and the middle one rests on the replay for the step from
the theorem to this code. (Over the kept cells asked for alone, the same split is
722 and 211 of 933 keys, since 156 kernels short enough for every cell have a kept-cells key too.)

**Whether one more proof would pay** (asked by the proofs: an innermost sampled loop with one product for each
summand and at most three loads of a buffer, by any steps). Of the 566 kernels that fail the statement by their
steps alone, 61 fail only along loops with no loop inside, calls followed (18 with a key, 43 refused), and all 61
have at most three loads of a buffer there. One of them holds sums of products alone. So that proof would move
none of the 206 keys that only propose; 505 of the 566 fail along a loop that has a loop inside it.

**What a passing replay of each file of `proofs/` shows, and what it does not.**

- `stretches.json`: over the kept cells, that no pair of two kernels has one sampled key. It shows nothing of
  kernels the pairs do not reach, and the count for a loop inside another has been broken by a new pair three
  times. Taken the way a key is taken, it runs every cell for kernels this short and shows nothing of the sample;
  the replay ran so until 2026-12-28 and reported clean while a wrong join stood.
- `one_or_two.loop` and `choices.json`: no loop of theirs is long enough to sample, so they show the run over
  every cell, the labels, the sizes and the second run, and nothing of the kept cells.
- `sizes.json`: that the crate's table is the proofs' table, row for row. Not that the table tells every two
  kernels apart: twelve pairs of the proofs' own are ones it cannot.
- `ops.json`: what differs between the proofs' rows and the crate's, line by line. A passing test means the list
  of differences is the list on file, not that the two agree.
- A file can itself be wrong: two pairs of the stretches were printed without the start of their range, and were
  one kernel as written. The proofs' build reads every text back now.

**A check that leaned on an error.** The refusal of a sliding range read the inner loop with itself among the
other loops, so the inner test came back as an error, and the check took any error for "has a test of its own".
It passed its tests for the wrong reason. A check asks for the thing it names; an error is passed on under its
own name.

**Checked, the whole suite on the commits since the cleanup** (the table of sizes, the two refusals, the test of the
operations table): of 17,669 tests both runs finished, 1,234 red before and 1,235 now, the one more by the 240 s
limit. Step 2 of the operations table is not in that run.

**Where the time of a key is, and what would take it away** (not to build now): the rounds of labels, a run for
each buffer, twice. The saving for buffers is one search of the labels in place of a run for each (`short_search`
in the proofs, #1798); for sizes, trying one order of sizes that are alike.

**The decision procedure, from the count** (the proofs session, on the 488 questions): the search and its budget
can go for the question whether two indices meet. Decide it by the rows that need no search (one loop and a
number; multiples that divide; a clamp of one loop cut in two; a quotient or a remainder of one loop in digits)
and refuse by name a question outside them, with the old procedure's answers on those 488 kept as a crate test,
since two of the rows are argued and not proved. The budget stays for the two kinds the simplifier of expressions
asks, and goes with that simplifier. Not built.

**One table of operations, step 1** (the owner, relayed by the analysis session: "Send the op design to Solve Fixes,
so it can start working on it after current turn"; the design is `plans/op-table-design.md` on
`claude/ir-against-theory-e67024`). A crate test holds each row of `proofs/ops.json` to the crate's table and replays
its cases, and what differs today is a checked-in list held strictly (`crates/emmy-ir/tests/ops.rs`,
`ops_not_yet.txt`). Today: 49 rows differ, 44 in the reading alone; 76 of 129 groups of one value do not get one key;
no pair of two values gets one key; the simplifier writes two pairs of two values as one text, the remainder and the
floor quotient of two floats. Step 2 is built: an operation has its value on whole numbers in one place
(`Operation::on_whole`), which the fingerprint and the code generator's fold read, and a floor quotient and a
remainder of two floats are floats, so the two lines left the list. It added 36 lines net to the crates. Decided on
the way and to build with step 3: `fmax` and `fmin` are second names of `maximum` and `minimum` ("Make them one"), and
the host's value of a maximum follows the card at a NaN ("Follow the card"), so `-inf` is no neutral element a reader
may drop.

**Then three more wrong joins, each found by the proofs' sessions on this code and mended with its kernels as
tests first.**

- *Dead buffers were decided from one run* (`hash/sizes-first.md`), older than the kept cells: a buffer that only
  another run reads, behind a test of a size or of a loaded whole number, had the label of every other such
  buffer. The buffers are taken from the body, one is dead only if marking it moves no run, and tied buffers are
  compared by the whole fingerprint. A labelling of a size that is refused is a label of its own.
- *A name nothing binds that is read as a value* was taken for a size, a number of one or more in every run, so
  a choice by it never took its other side. It is a size only where an index, an argument of a call, or an end or
  the extent of a loop reads it; read as a value alone it is refused by name.
- *The trips of a sum have no order* (`corners/stretches.md`, last section; #1832 on `main`), so one trip of a
  kernel stood in for another trip of another: the sum of `X[a] * X[111 - a]` against that of
  `X[10a] * X[111 - 10a]`. Each kept trip is now folded alone and told with its place in its stretch, counted from
  the first trip and from the last, so a loop and the same loop turned keep one key. Loads are counted at every
  call of a subroutine, and those of an inner loop as often as it runs them. More than three loads of one buffer
  are refused only where they move by different steps; the refusal of a sum in a sum is gone.

**Argued here and checked by nobody yet** (the proofs session has sent both to the session that owns the
stretches): that the cuts of a range may be found by halving, since each test is of whole-number sums of the trip
and so answers one way along the range; and that a loop around which runs every trip lets its test cut the inner
range afresh at each of its trips.

**The time of a key, by cause, to judge the next change by:** sixteen runs for a kernel with a named size; a second
run of each where a test on a loaded value is met; the rounds of labels, each a run, and the whole fingerprint
again for each buffer that does not move in one run; and every trip of each stretch of up to eight. The worst key
is 135 s and seven kernels do not answer in 150 s.

Not built of the notes: the net of two more trips inside a long stretch; a test inside a subroutine called at the
trip; trying one order of sizes that are alike, to make a key of many tied sizes cheap.

### A named size, built

The proofs session fixed the table: sixteen runs by six places, in its notes under `sizes/` with a script that
asserts its properties. It is in the crate as one table with a test of the same properties. Decided for the owner
by the proofs session; the count of sixteen stays advice until timed.

- A size is a name the body reads, by itself or in a subroutine it reaches, that nothing binds.
- A run gives a size the number of its place: three small runs (1, 2, 3), two at multiples of 430,080, one at
  sizes two more than a multiple of four, ten at primes one more and one less than a multiple of 430,080.
- A size is labelled as a buffer is, by the fingerprint with its number another than the others'. The sizes take
  their places in the order of their labels; where labels tie, every order is tried and the least key is the key.
- A kernel with a named size takes sixteen runs, each with its own draw of the loaded values, and is told by its
  kept cells. It is refused by name where the kept cells are not told, and with more than six sizes. A kernel
  with no named size keeps its three runs.

Counted on the 1,642 stored kernels:

| | Before | With named sizes |
| --- | ---: | ---: |
| Read over every cell | 175 | 175 |
| Told by kept cells alone | 863 | 1,141 |
| Read in all | 1,038 | 1,316 |

Not read, of the 1,642: 128 a loop over a window; 67 a conversion from packed fp4; 51 a store at a loaded index;
27 a conversion from a float to a whole number; 25 too long on their kept cells too; 9 a store under a test; and
17 others. The split test on 171 read both ways: 171 groups by each key.

**Three groups share a key among the 1,312 read by kept cells:** 24, 962 and 1615, a right join the sizes made
(one f16 matmul over `seq_len` in one and `num_tokens` in the others); 748 with 1614, the right join the types
made; and the three rotary kernels, the wrong join of the sample, open.

The form cases: 80 red of 2,503, none new, two more pass. The crate's replay tells thirteen more stored cases.

**A fault of the writer the check now sees.** Two stored cases (`quotient_of_two_numbers_below_zero`, and the
same in a value) were not told before, since they read a place nothing binds. Told, the written body stores
another value than the given one: the simplifier writes `x - x` of an f32 as `let d = 0` with no type, and a
division behind it becomes a division of whole numbers. Not mended.

## Counted on the real kernels: the stored bodies of the RTX 5090 golden

The owner's word, relayed and confirmed here: "Take both now. Coverage and joined groups on the stored bodies",
on the RTX 5090 golden alone. Counted by a run on the VM, the code of `6321a264c`, every trip of every loop, three
runs a fingerprint, at most two million statements a run. Each kernel is counted by the first thing its run met.

**Coverage, of 1,642 stored kernels:**

| Result | Kernels |
| --- | ---: |
| A fingerprint and a key | 173 |
| A run past two million statements | 900 |
| A named size (`num_tokens` 220, `cache_tokens` 56, `seq_len` 42, six others) | 324 |
| A loop over a window | 109 |
| A conversion that is refused (57 from packed fp4 to i32, 44 from f32 to i32, 4 from f32 to i64) | 105 |
| A store at a loaded index | 27 |
| Longer than 150 seconds | 4 |

So one kernel in ten is read, and more than half need the run on a few trips before anything else. The four that
ran long fold a maximum over 248,320 logits: the run copies the operands of a maximum at every update, which is a
fault of this build and no property of the method.

**Time, on the 173 that are read:** one run, median 0.11 s, 95th percentile 1.9 s, worst 3.1 s, 67 s in all. The
key, with its runs for the labels: median 2.2 s, 95th percentile 34 s, worst 65 s, 21 minutes in all. A kernel
stopped at the limit took 3 to 9 seconds to get there.

**Joined groups, among the 173:** 173 texts, 173 exact keys, 172 fingerprints. One fingerprint holds two exact keys,
kernels 1544 and 1563: `in0 = load W[a0]; f32 v0 = in0; v1 = v0 + 1.0` against `v0 = in0 + 1.0`. By reading they are
one computation where the buffer is f32, and its type is what the first filter of a lookup knows. No exact key has
two fingerprints. Over all 1,642 the golden holds 1,637 different texts and 1,636 exact keys, so inside one golden
nearly every stored body is alone already, as the plan session expected.

**What it says:** inside one golden the new identity joins almost nothing, since a golden keeps one body for each
kernel. What it buys shows only between two bodies of one computation: a fresh lowering against a stored body, or a
golden before and after a restamp. Neither can be counted until the run takes a few trips, since nine in ten
kernels are not read today.

## Built: the optimizer of a Kernel IR body, small and exact

`optimize_body` answers again: the simplifier that survived, on every expression, and then each value computed
once (`normalize/once.rs`). Two statements are one value when they are the same load, assignment, constant or
choice on the same values, their names bound nowhere else in the kernel, with no store to a buffer they load and no
new binding or update of a name they read in between. A block changes, where it starts and where it ends, all it
may change inside. A barrier, and any statement with an effect other than a plain store, changes every buffer the
kernel stores to. The later statement goes and its readers read the earlier one's names. Nothing is moved, joined,
reordered or dropped for being unread.

Against the stored cases under `optimized/`, which hold what the old optimizer made: 26 comparisons differ, all for
things these words do not cover. Sorted roughly: operands or names spelled another way 12 (`multiply(zeta, alpha)`
was written `alpha * zeta`, and of two equal loads the old one kept the later name); a value nothing reads dropped
2; a value moved out of the loop that repeats it 3; several of these at once 8; one unsorted. By file:
`values_shared` 11, `values_moved` 5, `accumulators` 3, `conditions_and_indices` 3, `names_and_order` 3,
`loops_joined` 1. The architecture test of the optimizer expects a value nothing reads to be dropped.

Put to the owner, each a step of its own. His answer: "Drop and move". So a value nothing reads is dropped and a
value is moved out of the loop that repeats it; one order of the operands and the joining of two loops stay out.

**Both steps are built.** A plain computation leaves a loop where it reads nothing the loop binds or updates and
loads no buffer the loop may change; a load leaves only a loop that takes a trip for sure; its names are bound
nowhere else in the kernel. A plain computation that no statement of the kernel reads goes, and a loop or a branch
left empty goes with it.

**The stored cases found two faults in the first build, both mended and tested:** a barrier was not taken as a
change of what the kernel stores to, so two loads of a stored buffer on either side of it became one; and a loop's
own axis was not taken as another value than a name of the same spelling around the loop.

**Three more steps, by his later answer** ("Decided tests, one condition per test, and a fresh name where a name
repeats"): a condition whose test is a number is the side it takes; two conditions under one test that stand next
to each other, with no other side, are one where the first changes nothing the test reads; and a name that plain
computations bind more than once is given a number at each later binding (`x_1`), so that its value can be shared
or moved. A value that stayed where it was written gets its name back wherever that says the same, and one that
left its loop keeps the number. The steps are taken until a round changes nothing. A staged load is no plain
computation: it fills the registers that the load ahead of it declared.

**The stored cases are rewritten to what was decided, each change read:** 19 groups in five files. Operands keep the
order written, of two equal values the earlier name stays, the quotient keeps its place in the sum, the two loops of
`loops_joined.kernel` stay two and its heading says so, and three fragments that stored nothing got a store. The
replay holds.

**A whole loop or branch that computes a value moves too, by his word ("Yes, build it. Move a whole loop or branch
that computes a value, under its own exact conditions").** The block stores nothing and holds only plain
computations, folds, seeds, loops and branches; every name it gives the statements beside it is seeded inside it,
bound nowhere outside it and read by nothing ahead of it in the loop; it reads nothing the loop binds or updates
and loads no buffer the loop may change; and where it holds a load, the loop takes a trip for sure.

## Built: the loops of a store and of a sum, checked on the way back

`normalize::loops_read`, bound as `emmy_ir.loops_read(body)`. It reads a body as it is given, with no call into
the deleted normal form.

- **The fault in `solve` is mended** by `solved`: what `solve` gives is a guess until the decision procedure says
  that every trip stands at a cell of the nest, every cell at a trip, and each way undoes the other. The triangle
  `for j in 0..4: for i in j..4: O[i, j]` and `O[i + j, j]` are refused; a triangle with its loops in the order of
  its coordinates reads as `c0 in 0..4, c1 in 0..c0 + 1`. A loop that is no part of the cell is refused.
- **The loops of a sum**, built and counted for the first time: the indices of the loads under the loops it folds
  over, one load after another in the order given, solved and checked the same way.

Over the 432 bodies of the form cases: 388 have every loop read, 44 have a refusal. Stores: 578 read, 9 refused.
Sums: 230 read, 49 refused. Why a sum is refused: an index that is no sum of its loops, a clamp, digits or a choice
(19); a loop that no load reads, so the operand is one value at every trip (15); a guess that fails the check (13);
gaps along a coordinate (2).

Not built on it yet: the step that reads a flat index by its digits, the step that takes a value out of a loop it
does not read, a fixed order of the loads that reads no text, and the run on the first two and the last two trips.
The comparison with a listing of every trip at a small size, the test the proofs session proposed, is not run.

**Decided after the four, confirmed by him here ("Yes, go on. Confirm it; mend the reader of stores, then build the
loops of a sum"):**

- **The writer's fixed pick: "By fingerprint. One rule for every set; the hash's constants are frozen as part of the
  body format".** Wherever the writer meets a set, the statements of one level, sibling loops, the operands of a
  sum, a product or a maximum, it writes the members in the order of their fingerprints under the labels of the
  key. So the constants of the hash and the way it combines are part of the body format: fixed numbers in the
  source under the format's version, never drawn at start-up. A change of either moves every body's text and every
  exact key, which is a restamp. The order comes from a fingerprint taken before the order is applied, and the check
  of the written body uses other numbers.

**Decided after, confirmed by him here ("Yes, optimizer next. Confirm all four and build the optimizer now"): the
optimizer small and exact, the four choices on repeated work, the tie-breaks of the loop tree, a loop the body has
is kept.**

- **`optimize_body`, for Kernel IR bodies: "Small and exact. Simplify expressions and compute each value once,
  compared exactly in written order".** The simplifier that survived the deletion on every expression, and two
  computations one value when they are the same operation on the same values with no store between them that could
  change what they read. No law beyond that, no reordering, no fingerprint. Not covered by these words, and to be
  put to him as a third step if the cases under `optimized/` need it: joining two loops of one walk that load a cell
  in common. 976 tests wait on it.

- **What is repeated work, four choices: "Your picks. As built, except a sum and its multiple become one value with
  a multiple".** A part that two sums share has no name (`a + b + c` and `a + b + d` add `a + b` twice). A sum and
  its multiple are one value, each use carrying its multiple; nothing is built on this until the proofs say which of
  the two the name holds. A repeat in some runs only is refused. A kind that its loaded cells do not tell apart
  stays written out, and for prefix sums the fix is the reader of states. Two counts on the goldens are asked for
  when the readers can give them: how often two sums share a whole loop, and how often a prefix sum is not read as a
  state.

- **The loop tree's tie-breaks: "Order of loops first. Agreement with the old pick is a proved rule; other kernels may
  change tree".** In order: the fewest loops; the fewest if only tied loops were shared; the order of the loops;
  each nest as early as its loads allow; place. With this order the pick is the one already proved wherever no
  later place saves a loop (#1791).
- **For the decision procedure, argued and not objected to:** it is not proved; it stays tested against a listing
  at small sizes; every "not told" is logged by the shape of its question, and it is extended only where real
  kernels ask. A product of two unknowns is outside it, so a flat index with a named stride (`X[i * N + j]`) and
  digits by a named size are refused by name. Which check of a written body runs where is not decided: it is to be
  one switch in one place, and what every trip costs on the worst kernels is to be reported.

- **The check of a written body: "Measure first. The solver session times both in Rust on the worst kernels before
  you choose".** The check compares stored cells, not trips, since the kernel as it came and the written body do
  not have the same loops: pick stored cells, compute each on demand with a memo in both bodies at the real sizes,
  with numbers of its own. To time on the kernels of the RTX 5090 golden, once the run on demand is there: 8 and 32
  cells chosen from the key, and every cell; for each the median, the 95th percentile, the worst ten kernels by
  name, and the sum over the golden.
- **A sum and its multiple as one value** (#1792, draft): the name holds the sum with the multiple 1 at its first
  operand by the buffer numbers. It costs: a multiple of a load loses its name, `3 * x + y` and `6 * x + 2 * y` share
  `x + y / 3`, and a loop can split.
- **Two findings on sums in the writer as proved, being put to the owner:** a loop that two sums share runs twice;
  and `A[i] - mean(A)` gets no nest, since `A[i]` merges with a trip of the loop. Checked here: the reader of this
  branch reads the loop of the mean in both spellings tried (`c0 in 0..8`) and the two have one fingerprint, since
  it reads a sum's loops off the body as written and not off a flat table.

- **A loop the body has is kept: "Yes, keep the loop. A loop the body has is never merged into the sum that reads it;
  it is named when used twice".** A sum over a loop is a value of its own where the body has one, and the writer
  never flattens it into the sum that reads it. Standing at two places with one hash it is repeated work, gets a
  name and runs once. The meaning and the fingerprint stay flat. It makes a rule of what the reader of this branch
  does already. Its cost: a mean as a loop and the same written out as eight operands are two bodies, and that pair
  goes to the log of refused pairs. Neither the step that takes an operand out of a loop nor the rule for a sum and
  its multiple may merge a loop into its reader. The tie-breaks of the loop tree are four in the end: "then place"
  is dropped.

**Decided after, confirmed by him here ("Drop and move. Confirm the two relayed; add dropping unread values and
moving values out of loops"):**

- **The roll, in general: "Yes, state it in general. One statement for copies with a fixed stride; chains and prefix
  sums become uses of it".** Copies of one computation whose arguments walk through their buffers with a fixed
  stride are one loop. That they are one computation is the walk's answer, its renaming the argument list, and the
  stride arithmetic on the indices. Three uses: copies as statements, copies as operands of one sum, product or
  maximum, and copies in a chain, which is a state. It works on the body as written and comes first in the writer.
  A first or last copy that differs is no part of it. Not proved yet.
- **Keep the loop, for all three: "Yes, all three".** A sum, a product or a maximum over a loop is a value of its
  own where the body has one, never merged into a longer one that reads it, and named when it stands at two
  places. For a maximum its start stays with the loop. Taking an operand out of a loop leaves the loop closed:
  `sum over j of (C[j] + a)` becomes the loop over `C[j]` plus `count * a`.

**Decided after, confirmed by him here ("Yes, tests next. Confirm both; build tests on loaded values into the
runner"):**

- **A test on a loaded value: "Yes, tokens rule. What every branch has is written once outside the choice; checked by
  the fingerprint".** In a run every load has a hash and a whole number, and each test is answered from them, so the
  answers of a run are possible together (#1782, on `main`). A test on whole numbers compares exact numbers; any
  other is answered by a function of the two hashes, so no value that rounds is compared. A comparison used as a
  value is the choice between 1 and 0. No number of runs is enough, so the walk carries the proof: it reads a
  choice as a node, its test as written and its branches in order. The writer places a choice by the tokens rule:
  an operation every branch has is written once outside it, so `t ? x + 1 : y + 1` is `(t ? x : y) + 1`. The run
  can be built from #1782; the writer's step and the walk wait for the proofs.
- **The mirror of the log: "Yes, add it. Any group of kernels that the full fingerprint joins and the short one
  splits is reported".** A test and no part of a compile: on the form cases in the suite and on the goldens
  nightly, each kernel's fingerprint with every trip and with the kept trips, grouped by each; every group the full
  one joins and the short one splits is reported with its bodies, and none is the pass. Before any trip is dropped:
  the loops in their one structure, a value that does not read its loop taken out, the cells on a cycle or leading
  to one marked from the written order, a state in its one form with its seed step kept.
- **The roll as proved** (#1793, draft): copy `t` is trip `t` of one loop body where the copies are one computation
  and everything they read moves by a fixed stride. Two choices are with the owner: which of two overlapping
  chains comes first, and whether a sum multiplied at each step is a state. The reader of states here takes the
  smallest seed first and the proof the most steps; the two are not to be reconciled until he has said.

**Decided after, confirmed by him here ("Yes, optimizer steps. Confirm all three; add the three optimizer steps,
then rewrite the stored cases, each reviewed"):**

- **The roll's two choices: "Seed first, a state. Roll from the seed forward, as the reader on main does; s = s/2 + x
  is a state".** Two chains that overlap roll from the smallest seed, which is the order the reader of states here
  has. A sum multiplied by a literal at each step is a state, one step for each cell.
- **The optimizer's unnamed steps: "Your picks. Decided tests, one condition per test, and a fresh name where a name
  repeats".** Taken: a condition its test decides is the side it takes (`if 1:` is its body); two blocks under one
  test that stand next to each other are one condition, in order; and where moving a value out or sharing two equal
  values is stopped only because a name is bound more than once, the later binding takes a number (`x_1`). Left
  out: a quotient given a statement of its own, and joining two loops. A body with no store that vanishes is no
  step: those cases are fragments and get something to store. For the rewrite of the cases: in
  `names_and_order.kernel` the two sibling loops stay two with `x` and `x_1` moved out, and the cases of
  `loops_joined.kernel` keep their bodies or go.

- **Joining two loops in the optimizer: "Leave out, count. Not built; count such pairs when lowering runs, and fix
  the pass that writes them".** It is no step of `optimize_body`. To count once lowering runs end to end, over the
  launched-kernel bodies of the goldens: pairs of sibling loops over one range, run by one thread, that load a cell
  in common and where neither waits on the other, each with the pass that wrote the two loops. None closes the
  question.

**Relayed after, and waiting for his word here:**

- **The limit on tests in one value: "Check the join first. The Lean session proves the one-test-at-a-time join
  gives the same body; then no limit".** The candidate, argued: settle and join one test at a time in the fixed
  order of the tests, do not descend where the two sides have one fingerprint, and settle a test only in the
  smallest part of the value that holds every place it stands in. Nothing of the writer's step for a choice is built
  until the proof is there, and no limit is picked here. The walk's reading of a choice can be built from #1795
  when the walk is. Still wanted: the count of tests in one value on the goldens, a test in a loop counted once.

**Relayed after, and waiting for his word here: "Take your four picks. Keep the search; most copies first in a sum;
a sampled check; fewest minus signs".**

- **The loop tree keeps the search.** The writer does not share only what is forced. The forced tree is the first
  step of the search: where the groups that meet are nested and some legal tree shares every group, that tree is the
  pick with no search, about three kernels in four. Sharing by range alone stays, and the lowering needs it for the
  launch grid.
- **The roll where there is no seed: the most copies first,** for the operands of one sum and for statements that
  load no result of one another. "Seed first" is for a chain.
- **The check of a written body is a sample of cells in every compile:** the corners and a handful of cells chosen
  from the body's key, each computed on demand in both bodies, with numbers of its own; every cell where it
  finishes, in the suite and nightly on the goldens. A refusal is logged as a fault of the writer.
- **A minimum is written with the fewer minus signs:** `min(x, y)` and not `-max(-x, -y)`. Where the two writings
  have as many, the proofs session would take the maximum; he has not said.

**Reported later by the proofs session; no decision in them:**

- **Placing choices** (#1795): settling one test at a time and joining does not always give the body of all rows,
  and what was relayed as the owner's "then no limit" rested on it. Proved instead: split the value first, skip a
  test it does not read, write each operand alone where the laws keep the operands apart in every row, else settle
  one test in that part and join. The cost has no bound short of `2^k`. A limit on the tests in one part that cannot
  be split is recommended, the number the owner's after a count on the goldens. Not to be picked here.
- **The forced loop tree** (#1796): the set of nests over each axis, with ties read from the table, forces the tree
  wherever the groups that meet are nested. It does not settle a real decoder layer. Counted by the plan session on
  the stored bodies: the accesses force the tree in 1,169 of 1,610 kernels of the RTX 5090 and 399 have a real
  choice. Read from the code and not run: the lowering needs one loop around every store for the launch grid, so a
  body that shared only what is forced would leave 141 kernels with several outputs and no grid. Whether the
  writer shares only what is forced is the owner's, and his three decisions on the search stand.
- **The kept cells of the short fingerprint:** the owner asked to have them stated by the corners of the stored
  cells in place of the trips of loops, since a triangle stored by rows and by columns keeps different cells by
  trips. His pick of the first two and last two trips stands until that reports; on a box the two are the same.
- **The labels of the key, argued and sent to be proved:** no one run labels all buffers. Three savings keep it a
  run: a first label from the declared type, shape and use of each buffer, so that only buffers that tie are
  refined; the marked variants carried side by side in one pass, where the pass does not depend on the mark; and
  the two wastes of this build, a first round run twice and a last round that only confirms.

**Reported by the proofs session, drafts it had not yet rebuilt:**

- **Choices in the walk and the writer** (#1795, draft): a choice is one more operation of the graph, its
  comparison, two sides and two branches in order, with `x < y` and "not `y <= x`" apart. The writer's step alone
  does not give one body: `f(t ? a : c) + f(t ? b : d)` and `t ? f(a) + f(b) : f(c) + f(d)` stay two. What is
  proved to give one: settle each test in the whole value, once true and once false, and join the two from the
  outside in. That costs `2^k` copies for `k` tests in one value, so it needs a limit, which is the owner's and is
  not to be picked here; a count of `k` on the goldens comes first.
- **The roll with his two picks** (#1793): for a chain the smallest seed, then the most steps, then the least code.
  Open with the owner: operands of one sum, and statements that load no result of one another, have no seed.
- **An invariant for the loop tree, raised with the owner and not decided:** for each axis take the set of
  statements that run over it; where any two such sets are nested or disjoint the tree is forced, with no search.
  A count the proofs session asks for either way: how many kernels of the form cases fall under the forced case.


- **A correction to the fixed pick by fingerprint** (#1790): two members with one fingerprint under the key's labels
  are not always swapped by a symmetry, so a tie does need a rule. Products along a triangle and a square all tie;
  in `exp(A) * exp(B) + sin(A) * sin(B)` each product settles its tie alone and two texts come out. What is proved
  to give one text: fix first the one numbering of the buffers that the key looks for, a least numbering, and take
  every member's fingerprint under it, for every set of the body.
- **The check of a written body, as proved:** it needs its own numbers and its own trips and reads the kernel as it
  was written; and with a few trips kept one fingerprint does not say one table, so the check runs every trip, at
  small sizes.
- **The writer's repeats** are found by the hashes and confirmed by the walk, whose renaming is the argument list.
  Four choices are left to the owner, each built as the first of its pair for now: a part two sums share has no
  name; `x + y` and `2 * (x + y)` are two values; a repeat in some runs only is refused; a kind its loaded cells do
  not tell apart stays written out.
- **The kernels outside the theory, counted by the plan session:** 62 of the 1,642 of the RTX 5090 golden, 57 of
  them a store at a loaded index. They hold about 0.9% of the known time, so the text hash for them costs little.
- **The loop tree over every legal order** (#1791): a nest is late only to share a loop, so the search tries which
  nests share. **Open with the owner: the order of two tie-breaks,** each nest as early as its loads allow against
  the order of the loops. Not to be fixed in code until he has said.


- **Which numbers a run picks for a named size** (#1788): one fixed list for all kernels, never read off the
  literals of a kernel, since two spellings hold different literals. A few runs at 1, 2 and 3, two at large
  multiples of 430,080, one at 2 more than a multiple of 4, the rest at large primes 1 above or below such a
  multiple. Each of two sizes is the larger in some run. A kernel that leaves its buffers at a size gives nothing
  there; one that gives nothing at every large size is refused. The test of a wrong build: `N % 2` and `1` as a
  range get two fingerprints.
- **The wide rule as stated** (#1789): where every load of a stored cell stands behind its store, the search for
  cycles is skipped, which is every golden body today. A load that cancels inside one term is no edge. Its cost: a
  state with a cycle at its first step and its later steps written last to first is another kernel than the same
  written first to last.

## Order of work

Done: the deletion merged; the run on hash values with its key; loads by value; types as roundings; the identity
case on two folds reversed.

1. **Done: the exact key of a body.** `canonicalize_identity` answers again: a hash of the body's text with every
   name replaced by the order it is first met in, no size hint, and each buffer's type by role; the buffers in the
   order of first use. It tells two spellings of one computation apart, by design. Still to do around it: the
   crate's replay of the identity cases asks the clustered identity and stays red; `emmy-pure` asks the key whether
   two folds are one, which now finds only folds written alike and wants the fingerprint and the walk.
2. **The clustered identity out,** in one change: the `structural` argument is read in 561 places of 169 files.
3. **The loops of a sum,** counted beside the old code (`~/emmy-old` on the VM), then the run on the first two and
   the last two trips of each loop, the range hashed as written and a size told by where it stands.
4. **Each refusal as its method arrives from the proofs:** a cell that depends on itself, the mark of a window, a
   name read ahead of its definition, a test on loaded values, an infinity, bytes, a function on a literal.
5. **A kernel constructed from its stored text as it stands,** and the lookup: text, types and shapes, fingerprint,
   the walk. The walk is not built.
6. **The body:** terms built, the loop tree by the proved pick (#1779), the order. With it `normalize_body` and the
   entry points behind it come back, in the order of `plans/clean-slate.md`.
7. Restamp, record, refit.
