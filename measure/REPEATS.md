# Repeated work answered by parts

The rule for subroutines asks whether two different trips of the loops around a value pass the same arguments. Today
the decision procedure (`presburger::decided`) answers. Here each such question is answered again by the theorems of
`proofs/NormalForm/OneToOne.lean` and `Work.lean` (draft PR #1749) and no decision procedure, and the two are compared.

Measured on the prototype's tip `29f9715d4`, on berserk. `repeats_report.txt` holds every table and more questions. To
run it again: `RECORD_ONLY=1 measure/questions.sh OUT_DIR PYTHON [JOBS]`, then `python measure/repeats.py OUT_DIR`
(`--false 7` makes every seventh answer of the decision false). The record is behind `EMMY_QUESTIONS_DUMP`, off by
default.

## In short

| | questions | calls | answered | share | contradicted | share of the time of repeated work | repeated work of the whole decision | answered of the whole decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| the three tests | 2,210 | 20,242 | 2,140 | 96.8% | 0 | 94.2% | 28.3% | 26.7% |
| ten programs | 4,199 | 29,705 | 3,836 | 91.4% | 0 | 81.8% | 90.5% | 74.1% |
| 414 programs | 14,934 | 109,811 | 14,477 | 96.9% | 0 | 93.2% | 89.6% | 83.5% |
| 127 and 128 | 377 | 1,652 | 361 | 95.8% | 0 | 99.1% | 67.5% | 66.9% |

- No answer by parts contradicts the decision, on any question.
- The facts alone, with nothing listed, answer 78% of the questions of the 414 programs, in 36 ms for the decision's
  2,983 ms. The questions that need a list are 19% more, and take the answer by parts 354 s for the decision's 0.9 s.
- What is left out is of two kinds: a range that follows another coordinate, and a box too large to list.

"Share of the time" is of all calls, those the memo answers too. It is what the decision spends on these questions, and
what would be saved before the cost of the answer by parts is taken off.

## How the rule reads the decision

`repeats` in `normalize/outline.rs` asks for the test `(x != x' || ...) && f(x, ...) == f(x', ...) && ...`.

| the decision tells | the rule reads | here |
|---|---|---|
| it holds somewhere (`neither`), or everywhere | the value is repeated work | repeats |
| it holds nowhere | it is not | does not repeat |
| nothing (`none`) | it is not | never told in this run |

- The coordinates are the loops around the value as far in as the innermost one it reads. A loop in between that it
  does not read is one of them.
- A parameter or a size is an unknown, so "repeats" means at some value of it. The answer by parts means the same.
- The rule does not ask at all where the value loads a buffer the body stores, where it reads no loop, or where a
  coordinate has no range.

## How the answer by parts goes

1. Coordinates that one argument reads together are one group. The whole repeats where a group does
   (`work_by_groups`).
2. A coordinate no argument reads, with two numbers or more: repeats (`work_free_coordinate`).
3. A group of one coordinate: a line of it, or its quotients and remainders that are all its digits, do not repeat
   (`coordinate_line`, `coordinate_quotient`, `coordinate_digits`). Else its values are listed (`coordinate_by_values`).
4. A group of several, all sums: a flat index, independent columns, two weights, or a search for a small step
   (`work_flat_index`, `work_independent`, `work_two_weights`, `work_of_sums`).
5. A group of several, not all sums: a sum in it that settles the group, else the trips of its box are listed.
6. A parameter that is only added changes nothing. Else the question is answered for each of its values.
7. A range that follows another coordinate: the box around the trips is asked. "Does not repeat" there is an answer
   (`work_inside`), "repeats" is left out.
8. A size that is a name: a fact answers for every size, a list does not. A repeat found by a fact is at some size.

A list grows from a small corner of the box, so a repeat is mostly found early. "Does not repeat" needs the whole list.

**Caps:** 1,048,576 numbers of one coordinate, trips of a box or steps of a search; 65,536 values of the parameters.

## By step

A question counts at the last step it needed. "First answers" is the least time the decision took to compute each
question once.

The three tests (form, settle and answer tests):

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 140 | 6.3% | 708 | 0 | 0.19 | 25.97 | 88.15 | 8.8% |
| 3, a line of it | 983 | 44.5% | 13,715 | 0 | 2.95 | 35.80 | 204.50 | 20.5% |
| 3, its digits | 357 | 16.2% | 2,003 | 0 | 1.30 | 18.40 | 61.19 | 6.1% |
| 3, its values listed | 326 | 14.8% | 2,091 | 0 | 4.14 | 60.86 | 219.36 | 22.0% |
| 4, a flat index | 17 | 0.8% | 85 | 0 | 0.05 | 1.35 | 4.82 | 0.5% |
| 4, independent columns | 48 | 2.2% | 263 | 0 | 0.17 | 2.92 | 10.28 | 1.0% |
| 4, two weights | 6 | 0.3% | 22 | 0 | 0.01 | 0.47 | 1.55 | 0.2% |
| 5, a flat index | 9 | 0.4% | 35 | 0 | 0.03 | 0.83 | 1.69 | 0.2% |
| 5, its box listed | 254 | 11.5% | 993 | 0 | 4.37 | 124.20 | 347.20 | 34.8% |
| all | 2,140 | 96.8% | 19,915 | 0 | 13.21 | 270.80 | 938.75 | 94.2% |

Ten programs of the RTX 5090's golden (named in `QUESTIONS.md`):

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 1,895 | 45.1% | 17,406 | 0 | 7.48 | 630.85 | 2,001.06 | 56.3% |
| 3, a line of it | 959 | 22.8% | 5,301 | 0 | 3.80 | 121.49 | 317.31 | 8.9% |
| 3, its digits | 208 | 5.0% | 681 | 0 | 0.67 | 10.22 | 14.52 | 0.4% |
| 3, its values listed | 234 | 5.6% | 1,768 | 0 | 1,066.92 | 76.79 | 176.64 | 5.0% |
| 4, a flat index | 32 | 0.8% | 57 | 0 | 10.38 | 7.13 | 8.17 | 0.2% |
| 4, independent columns | 42 | 1.0% | 67 | 0 | 0.21 | 5.04 | 5.80 | 0.2% |
| 4, two weights | 46 | 1.1% | 88 | 0 | 20.67 | 10.94 | 12.82 | 0.4% |
| 5, its box listed | 420 | 10.0% | 2,721 | 0 | 124,042.36 | 148.49 | 371.52 | 10.5% |
| all | 3,836 | 91.4% | 28,089 | 0 | 125,152.47 | 1,010.94 | 2,907.84 | 81.8% |

The 414 programs that were lowered, without 127 and 128:

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 5,690 | 38.1% | 46,304 | 0 | 16.30 | 2,044.01 | 5,548.69 | 55.0% |
| 3, a line of it | 3,654 | 24.5% | 33,009 | 0 | 11.71 | 627.33 | 1,415.00 | 14.0% |
| 3, its digits | 1,532 | 10.3% | 9,943 | 0 | 4.33 | 95.21 | 263.10 | 2.6% |
| 3, its values listed | 1,354 | 9.1% | 9,905 | 0 | 1,574.16 | 310.53 | 663.52 | 6.6% |
| 4, a flat index | 351 | 2.4% | 858 | 0 | 42.85 | 98.83 | 145.88 | 1.4% |
| 4, a small step searched | 26 | 0.2% | 92 | 0 | 0.14 | 13.22 | 22.12 | 0.2% |
| 4, independent columns | 203 | 1.4% | 425 | 0 | 1.08 | 44.67 | 65.93 | 0.7% |
| 4, two weights | 214 | 1.4% | 506 | 0 | 83.58 | 61.59 | 95.99 | 1.0% |
| 5, a flat index | 19 | 0.1% | 48 | 0 | 0.18 | 13.08 | 17.57 | 0.2% |
| 5, its box listed | 1,434 | 9.6% | 6,926 | 0 | 351,981.36 | 618.63 | 1,169.78 | 11.6% |
| all | 14,477 | 96.9% | 108,016 | 0 | 353,715.70 | 3,927.10 | 9,407.59 | 93.2% |

Programs 127 and 128 alone:

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 100 | 26.5% | 556 | 0 | 0.86 | 91.38 | 284.03 | 37.1% |
| 3, a line of it | 123 | 32.6% | 522 | 0 | 0.69 | 7.89 | 25.58 | 3.3% |
| 3, its digits | 30 | 8.0% | 68 | 0 | 0.17 | 2.38 | 2.79 | 0.4% |
| 3, its values listed | 58 | 15.4% | 254 | 0 | 1.96 | 60.44 | 201.48 | 26.3% |
| 5, its box listed | 50 | 13.3% | 204 | 0 | 0.94 | 80.20 | 244.22 | 31.9% |
| all | 361 | 95.8% | 1,604 | 0 | 4.62 | 242.27 | 758.11 | 99.1% |

## Facts and lists

| | with | questions | share | ms by parts | ms, first answers | share of its time |
|---|---|---:|---:|---:|---:|---:|
| the three tests | a list | 580 | 26.2% | 8.51 | 185.06 | 56.8% |
| the three tests | the facts alone | 1,560 | 70.6% | 4.70 | 85.74 | 37.3% |
| ten programs | a list | 663 | 15.8% | 125,139.93 | 228.27 | 15.6% |
| ten programs | the facts alone | 3,173 | 75.6% | 12.54 | 782.67 | 66.2% |
| 414 programs | a list | 2,824 | 18.9% | 353,679.66 | 944.37 | 18.6% |
| 414 programs | the facts alone | 11,653 | 78.0% | 36.04 | 2,982.72 | 74.6% |
| 127 and 128 | a list | 108 | 28.6% | 2.90 | 140.63 | 58.3% |
| 127 and 128 | the facts alone | 253 | 67.1% | 1.72 | 101.64 | 40.8% |

Nearly all the time by parts is in lists that end in "does not repeat". The typical one is `128 * (a1 / 384) + a16`
beside `a1 / 128` and `a1 % 128`, over 6,144 by 128 trips: up to 2 s to list, half a millisecond for the decision.

## Step 5, by shape

The three tests:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a choice that reads several coordinates | 73 | 3.3% | 1.94 | 16.60 | 4.9% |
| a quotient or a remainder of a sum that does not fit | 64 | 2.9% | 0.94 | 86.43 | 23.3% |
| a sum of parts of one coordinate each, with a choice | 8 | 0.4% | 0.10 | 1.95 | 0.6% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 118 | 5.3% | 1.42 | 20.05 | 6.3% |
| all | 263 | 11.9% | 4.40 | 125.03 | 35.0% |

Ten programs:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 68 | 1.6% | 33.49 | 53.53 | 3.9% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 352 | 8.4% | 124,008.86 | 94.97 | 6.5% |
| all | 420 | 10.0% | 124,042.36 | 148.49 | 10.5% |

414 programs:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 323 | 2.2% | 9,310.23 | 208.54 | 2.5% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 1,130 | 7.6% | 342,671.31 | 423.16 | 9.2% |
| all | 1,453 | 9.7% | 351,981.54 | 631.70 | 11.8% |

127 and 128:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 18 | 4.8% | 0.75 | 72.24 | 28.7% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 32 | 8.5% | 0.19 | 7.96 | 3.3% |
| all | 50 | 13.3% | 0.94 | 80.20 | 31.9% |

Digits written back that fit, such as `(4 * a + b) % 4` with `b < 4`, are looked for and none came, most likely as the
simplifier folds them before the rule asks. A made-up question with one is recognized.

## What more was needed

The three tests:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a range follows another coordinate (answered) | 49 | 2.2% | 0.28 | 3.77 | 1.1% |
| a range follows another coordinate (left out) | 68 | 3.1% | 0.22 | 16.47 | 5.7% |
| each value of a parameter (answered) | 75 | 3.4% | 1.28 | 10.11 | 2.9% |
| each value of a parameter (left out) and a range follows another coordinate (left out) | 2 | 0.1% | 0.02 | 0.66 | 0.1% |
| all | 194 | 8.8% | 1.81 | 31.01 | 9.9% |

Ten programs:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a coordinate of a named size (answered) | 94 | 2.2% | 0.23 | 13.87 | 0.5% |
| a range follows another coordinate (answered) | 87 | 2.1% | 0.38 | 25.81 | 2.6% |
| a range follows another coordinate (left out) | 342 | 8.1% | 1.16 | 199.35 | 18.0% |
| each value of a parameter (answered) | 373 | 8.9% | 3.09 | 120.64 | 18.2% |
| all | 896 | 21.3% | 4.87 | 359.67 | 39.3% |

414 programs:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a coordinate of a named size (answered) | 1,642 | 11.0% | 76.28 | 427.97 | 7.8% |
| a coordinate of a named size (left out) | 3 | 0.0% | 2,332.06 | 1.82 | 0.0% |
| a range follows another coordinate (answered) | 90 | 0.6% | 0.40 | 26.20 | 0.9% |
| a range follows another coordinate (left out) | 354 | 2.4% | 1.21 | 201.93 | 6.4% |
| each value of a parameter (answered) | 373 | 2.5% | 3.09 | 120.64 | 6.4% |
| all | 2,462 | 16.5% | 2,413.05 | 778.55 | 21.6% |

## What was left out

The three tests:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 70 | 3.2% | 327 | 17.13 | 58.08 | 5.8% |
| all | 70 | 3.2% | 327 | 17.13 | 58.08 | 5.8% |

Ten programs:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 342 | 8.1% | 1,566 | 199.35 | 638.80 | 18.0% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 8 | 0.2% | 24 | 1.07 | 3.46 | 0.1% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder | 13 | 0.3% | 26 | 2.76 | 4.37 | 0.1% |
| all | 363 | 8.6% | 1,616 | 203.18 | 646.63 | 18.2% |

The 414 programs:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 354 | 2.4% | 1,602 | 201.93 | 644.73 | 6.4% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 5 | 0.0% | 7 | 1.14 | 1.22 | 0.0% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder | 98 | 0.7% | 186 | 30.32 | 43.26 | 0.4% |
| all | 457 | 3.1% | 1,795 | 233.39 | 689.20 | 6.8% |

Programs 127 and 128:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 16 | 4.2% | 48 | 2.13 | 6.92 | 0.9% |
| all | 16 | 4.2% | 48 | 2.13 | 6.92 | 0.9% |

By the bound of the range, for the 414 programs, with what the decision told:

| bounds | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| `(((a0 / 128) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.87 | 1.99 | 0.0% |
| `(((a0 / 256) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.82 | 1.92 | 0.0% |
| `(((a0 / 64) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.88 | 2.01 | 0.0% |
| `((a0 / 1024) + 1)`, Repeats | 342 | 2.3% | 1,566 | 199.35 | 638.80 | 6.3% |
| `none`, No | 100 | 0.7% | 189 | 29.64 | 42.08 | 0.4% |
| `num_tokens`, No | 3 | 0.0% | 4 | 1.82 | 2.39 | 0.0% |
| all | 457 | 3.1% | 1,795 | 233.39 | 689.20 | 6.8% |

- **A range that follows another coordinate** is all of what the tests leave out, 94% of what the ten programs do and
  77% of what the 414 do, and 94% to 100% of its time. In the 414 programs 342 of 354 have one bound,
  `a5 < a0 / 1024 + 1`: the tokens up to this one in attention. The decision told "repeats" on every one.
- **A box too large to list** is the rest: a quotient, a remainder or a choice of one coordinate, and another coordinate
  added to it. It is all of what programs 127 and 128 leave out. The decision told "does not repeat" on every one.
- No question was left out for a named size alone. Three of the boxes too large to list have such a coordinate.

## Other ways, not asked for

These are beside the steps above, and no table but this one counts them.

| | ten programs: answered | ten programs: ms by parts | ten programs: share of its time | 414 programs: answered | 414 programs: ms by parts | 414 programs: share of its time |
|---|---:|---:|---:|---:|---:|---:|
| at most 256 listed | 85.5% | 657.89 | 77.4% | 88.9% | 1,952.69 | 83.3% |
| at most 4,096 listed | 86.1% | 492.84 | 77.5% | 90.7% | 2,206.32 | 85.1% |
| at most 65,536 listed | 87.7% | 2,920.19 | 78.3% | 93.4% | 16,113.46 | 88.4% |
| at most 1,048,576 listed | 91.4% | 135,013.62 | 81.8% | 96.9% | 420,734.06 | 93.2% |
| a box inside the trips too | 99.5% | 135,017.35 | 99.7% | 99.2% | 420,737.82 | 99.5% |
| a settled coordinate held too (no theorem) | 91.7% | 11,642.80 | 82.0% | 97.3% | 47,515.21 | 93.4% |
| both | 99.8% | 11,233.10 | 99.9% | 99.6% | 46,397.48 | 99.8% |
| both, at most 4,096 listed | 98.1% | 260.01 | 99.1% | 97.4% | 962.85 | 96.7% |

- **Fewer listed**: the cap is lower.
- **A box inside the trips too**: where a range follows another coordinate, each such coordinate is held at its last
  number, which leaves a box inside the trips. A repeat there is a repeat (`work_inside` again).
- **A settled coordinate held too**: where one argument settles a coordinate, it is taken as the same at both trips in
  every other argument. **No theorem of the branch says this.** It contradicts nothing here.

## Agreement

**Disagreements: none**, in any set. Where all trips are 65,536 or fewer they were also tried one by one:
the three tests 2,201; ten programs 669; 414 programs 2,204; 127 and 128 112.
The decision agrees with that on all of them, and so does every answer by parts.

The check was checked. Every seventh answer of the decision was made false:

| | made false | found | of questions left out | contradicted but not made false |
|---|---:|---:|---:|---:|
| the three tests | 316 | 310 | 6 | 0 |
| ten programs | 600 | 549 | 51 | 0 |
| 414 programs | 2134 | 2076 | 58 | 0 |
| 127 and 128 | 54 | 52 | 2 | 0 |

Every false answer to a question that the parts answer was found.

## The slowest ten of each side

The 414 programs, the decision:

- 8,795 us, by parts 24,620.1 us, No (5, its box listed): a0 in 0..3072; a1 in 0..6: `a0 % 256`, `a0 / 1024`, `(a0 %
  256 < 64 ? a0 % 256 : 0) < 32 ? a0 % 256 < 64 ? a0 % 256 : 0 : 0`, ...
- 7,988 us, by parts 24,416.9 us, No (5, its box listed): a0 in 0..3072; a1 in 0..6: `a0 % 256`, `a0 % 256 < 64 ? a0 %
  256 : 0`, `a0 / 1024`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 1536 * (a0 / 256 % 4) + 256 * a1 + 64`, ...
- 7,925 us, by parts 21,036.0 us, No (5, its box listed): a0 in 0..1536; a1 in 0..8: `a0 % 256`, `a0 / 256 % 3`, `(a0
  % 256 < 64 ? a0 % 256 : 0) < 32 ? a0 % 256 < 64 ? a0 % 256 : 0 : 0`, ...
- 7,495 us, by parts 20,428.1 us, No (5, its box listed): a0 in 0..1536; a1 in 0..8: `a0 % 256`, `a0 / 256 % 3`, `a0 %
  256 < 64 ? a0 % 256 : 0`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 2048 * (a0 / 768) + 256 * a1 + 64`, ...
- 3,621 us, by parts 1,117,546.7 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a63 in 0..128; a65 in 0..5120: `4 * (a63 % 8)`, `4 * (a65 % 8)`, `a65 / 8`,
  ...
- 3,609 us, by parts 1,119,637.5 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a63 in 0..128; a65 in 0..5120: `4 * (a63 % 8)`, `4 * (a65 % 8)`, `a65 / 8`,
  `128 * (a51 / 384) + a63`, ...
- 2,837 us, by parts 1,099,222.4 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a62 in 0..5120: `4 * (a57 % 8)`, `4 * (a62 % 8)`, `a62 / 8`, `128 * (a51 /
  128) + a57 + 4096`, `a62 / 128`, ...
- 2,802 us, by parts 1,114,232.3 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a66 in 0..128; a68 in 0..5120: `4 * (a66 % 8)`, `4 * (a68 % 8)`, `a68 / 8`, `128 * (a51 /
  384) + a66 + 2048`, `a68 / 128`, ...
- 2,784 us, by parts 1,119,148.7 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a66 in 0..128; a68 in 0..5120: `4 * (a66 % 8)`, `4 * (a68 % 8)`, `a68 / 8`, `128 * (a51 /
  384) + a66`, `a68 / 128`, ...
- 2,679 us, by parts 786,009.6 us, Left (step 5, a box too large to list: a sum of parts of one coordinate each, with
  a quotient or a remainder): a0 in 0..8; a11 in 0..2560; a12 in 0..160; a13 in 0..2560; a14 in 0..4; a15 in 0..320;
  a16 in 0..10240; a19 in 0..25, ...

The 414 programs, by parts:

- 2,064,939 us, the decision 622 us, No (5, its box listed): a20 in 0..8; a21 in 0..98304: `16 * (a21 / 6144)`, `4 *
  a20`, `4 * (a21 % 8)`, `128 * (a21 / 6144) + 2048`, `128 * (a21 / 6144) + 8 * (a21 / 128 % 16) + a20 + 2048`, ...
- 2,040,153 us, the decision 603 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `16 * (a1 / 384)`, `4 * (a1
  % 8)`, `a1 / 128`, `4 * (a16 % 8)`, `a1 / 384`, `a1 + 4096`, `a1 / 8 + 512`, `128 * (a1 / 384) + 2048`, `a1 % 128`,
  ...
- 2,037,904 us, the decision 521 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16 +
  2048`, `a16 / 8 + 16 * (a1 / 384) + 256`, `128 * (a1 / 384) + 2048`, `16 * (a1 / 384)`, `a1 / 128`, `a1 + 4096`, `a1
  / 8 + 512`, `a1 % 8`, ...
- 2,010,302 us, the decision 488 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16 +
  2048`, `a16 / 8 + 16 * (a1 / 384) + 256`, `a16 % 8`, `128 * (a1 / 384) + 2048`, `16 * (a1 / 384)`, `a1 / 128`, `a1 /
  384`, `a1 + 4096`, ...
- 1,995,814 us, the decision 542 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `16 * (a1 / 384)`, `4 *
  (a16 % 8)`, `4 * (a1 % 8)`, `a1 / 128`, `a1 / 384`, `a1 + 4096`, `a1 / 8 + 512`, `128 * (a1 / 384) + 2048`, `a1 %
  128`, ...
- 1,955,001 us, the decision 624 us, No (5, its box listed): a20 in 0..8; a21 in 0..98304: `16 * (a21 / 6144)`, `4 *
  a20`, `4 * (a21 % 8)`, `128 * (a21 / 6144) + 2048`, `128 * (a21 / 6144) + 8 * (a21 / 128 % 16) + a20 + 2048`, ...
- 1,924,656 us, the decision 459 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16 +
  2048`, `a16 / 8 + 16 * (a1 / 384) + 256`, `a16 % 8`, `128 * (a1 / 384) + 2048`, `16 * (a1 / 384)`, `a1 / 128`, `a1 /
  384`, `a1 + 4096`, ...
- 1,890,124 us, the decision 494 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `16 * (a1 / 384)`, `4 *
  (a16 % 8)`, `4 * (a1 % 8)`, `a1 / 128`, `a1 / 384`, `a1 + 4096`, `a1 / 8 + 512`, `128 * (a1 / 384) + 2048`, `a1 %
  128`, ...
- 1,867,547 us, the decision 728 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `16 * (a1 / 384)`, `4 *
  (a16 % 8)`, `4 * (a1 % 8)`, `128 * (a1 / 384) + 2048`, `128 * (a1 / 384)`, `a1 + 4096`, `a1 / 128`, `a1 / 8 + 512`,
  `a1 % 128`, ...
- 1,840,540 us, the decision 602 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `16 * (a1 / 384)`, `4 *
  (a16 % 8)`, `4 * (a1 % 8)`, `128 * (a1 / 384) + 2048`, `a1 + 4096`, `a1 / 128`, `a1 / 8 + 512`, `a1 % 128`, `128 *
  (a1 / 384) + a16 + 2048`, ...

Programs 127 and 128, the decision:

- 10,347 us, by parts 95.1 us, Repeats (5, its box listed): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a4`, `a4 <
  72 ? a4 : 0`, `a3`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 :
  0) - 36`, `a0 / 1152`, ...
- 10,325 us, by parts 98.8 us, Repeats (5, its box listed): a0 in 0..4718592; a1 in 0..4096; a2 in 0..80: `a2`, `a2 <
  72 ? a2 : 0`, `a1`, `(a2 < 72 ? a2 : 0) < 36 ? a2 < 72 ? a2 : 0 : 0`, `(a2 < 72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 :
  0) - 36`, `a0 / 1152`, ...
- 8,734 us, by parts 61.5 us, Repeats (5, its box listed): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a4`, `a4 <
  72 ? a4 : 0`, `a3`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 :
  0) - 36`, ...
- 8,700 us, by parts 62.7 us, Repeats (5, its box listed): a0 in 0..4718592; a3 in 0..4096; a4 in 0..80: `a4`, `a4 <
  72 ? a4 : 0`, `a3`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 :
  0) - 36`, ...
- 8,570 us, by parts 40.5 us, Repeats (2, no argument reads it): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a4`,
  `a4 < 72 ? a4 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 :
  0) - 36`, `a0 / 1152`, ...
- 8,533 us, by parts 45.1 us, Repeats (2, no argument reads it): a0 in 0..4718592; a3 in 0..4096; a4 in 0..80: `a4`,
  `a4 < 72 ? a4 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 :
  0) - 36`, `a0 / 1152`, ...
- 8,507 us, by parts 63.1 us, Repeats (5, its box listed): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a4 < 72 ? a4
  : 0`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) - 36`,
  `a3`, ...
- 8,504 us, by parts 64.3 us, Repeats (5, its box listed): a0 in 0..4718592; a3 in 0..4096; a4 in 0..80: `a4 < 72 ? a4
  : 0`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) - 36`,
  `a3`, ...
- 8,452 us, by parts 41.8 us, Repeats (2, no argument reads it): a0 in 0..4718592; a1 in 0..4096; a2 in 0..80: `a2 <
  72 ? a2 : 0`, `(a2 < 72 ? a2 : 0) < 36 ? a2 < 72 ? a2 : 0 : 0`, `(a2 < 72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) -
  36`, `a0 / 1152`, ...
- 8,407 us, by parts 40.5 us, Repeats (2, no argument reads it): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a4 <
  72 ? a4 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? a4 < 72 ? a4 : 0 : 0`, `(a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) -
  36`, `a0 / 1152`, ...

## The tip moved during the measurement

The first run was on `a33c0ec65`. The commit after it makes a choice, a least or a greatest one unknown however often a
test writes it, and holds quotients of one sum each to the next. Both runs asked the same 18,480 questions and were told
the same answers. The time of the decision on repeated work, all calls:

| | `a33c0ec65` | `29f9715d4` |
|---|---:|---:|
| the three tests | 1.06 s | 1.00 s |
| ten programs | 105.5 s | 3.6 s |
| 414 programs | 15.2 s | 10.1 s |
| programs 127 and 128 | 203.3 s | 0.8 s |

Programs 127 and 128 take 4.3 s each to lower now, and took 106 s each. The times in `QUESTIONS.md` are of an earlier
tip and are out of date in the same way.

## What was not run, and what to know

- 23 of the golden's 439 programs did not lower, the same as before: 11 with `UnfusableStmt` (100, 103, 156, 186, 196,
  197, 198, 428 to 431), 5 with `ValueError` (104, 139, 157, 192, 437), 7 stopped after two minutes, or one on one
  question (102, 154, 155, 426, 427, 432, 433). What the stopped ones asked until then is in "every record" of the
  report, and in no other set.
- The form tests have 72 failures and the answer tests 7, the same tests as on the tip before.
- `make test`, `make lint` and the crate's tests were not run.
- The answer by parts is Rust, called from the script. Reading the arguments into it is not in its time.
- Berserk runs other work. Times of one question vary up to 1.7 times between runs.

## Typical questions

Up to ten for each step, from the 414 programs: the three asked most often, then others down the list. `calls` is how
often it was asked. A long one is cut. Two that read the same differ in an argument passed twice, which is not shown.

**Left out, a range follows another coordinate**

- neither, 24 calls: a0 in 0..524288; a2 in 0..2048; a13 in 0..512, a13 < ((a0 / 1024) + 1): `a13`
- neither, 24 calls: a0 in 0..524288; a59 in 0..3072; a60 in 0..1024; a61 in 0..2048; a64 in 0..512, a64 < ((a0 /
  1024) + 1): `a64`
- neither, 24 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a40 in 0..512, a40 < ((a0 / 1024) + 1): `a40`
- neither, 18 calls: a0 in 0..524288; a59 in 0..3072; a60 in 0..1024; a61 in 0..2048; a80 in 0..512, a80 < ((a0 /
  1024) + 1); a82 in 0..128; a83 in 0..1024: `a80`, `a83`
- neither, 9 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a28 in 0..512, a28 < ((a0 / 1024) + 1); a32 in
  0..128: `a28`, `128 * (a25 / 256)`, `128 * (a25 / 256) + a32`
- neither, 4 calls: a0 in 0..524288; a30 in 0..1024; a31 in 0..2048; a50 in 0..512, a50 < ((a0 / 1024) + 1): `a0 /
  1024 + 1`, `a0 / 1024`, `128 * (a31 / 128)`, `128 * (a31 / 256)`, `128 * (a31 / 256) + 64`, `128 * (a31 / 128) +
  64`, `128 * (a31 / 256) - 64`, `128 * (a31 / 128) - 64`, `a50`
- neither, 3 calls: a0 in 0..524288; a2 in 0..2048; a13 in 0..512, a13 < ((a0 / 1024) + 1); a19 in 64..128: `a13`,
  `128 * (a2 / 256)`, `128 * (a2 / 256) + a19 - 64`, `a19 - 64`, `a19`
- neither, 3 calls: a0 in 0..524288; a2 in 0..2048; a11 in 0..512, a11 < ((a0 / 1024) + 1); a15 in 0..128: `a0 /
  1024`, `(a15 < 64 ? 0 : a15 - 64) + 128 * (a2 / 128)`
- neither, 3 calls: a0 in 0..524288; a59 in 0..3072; a60 in 0..1024; a61 in 0..2048; a72 in 0..512, a72 < ((a0 / 1024)
  + 1); a78 in 64..128: `a0 / 1024`, `128 * (a61 / 128) + a78`
- neither, 3 calls: a0 in 0..524288; a47 in 0..3072; a48 in 0..1024; a49 in 0..2048; a64 in 0..512, a64 < ((a0 / 1024)
  + 1); a69 in 0..128: `a69`, `a64`, `128 * (a49 / 256)`, `(a69 < 64 ? a69 : 0) + 128 * (a49 / 256) + 64`, `(a69 < 64
  ? 0 : a69 - 64) + 128 * (a49 / 256)`, `(a69 < 64 ? a69 : 0) + 64`, `a69 < 64 ? 0 : a69 - 64`

**Left out, step 5, a box too large to list: a sum of parts of one coordinate each, with a choice**

- nowhere, 2 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256`, `a0 % 256 < 64 ? a0 % 256 : 0`, `a0 / 256`, `(a0 % 256 <
  64 ? 0 : a0 % 256 - 64) + 256 * a2 + 64`, `((a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? a0 % 256 < 64 ? a0 % 256 : 0 : 0)
  + 256 * a2 + 32`, `(a0 % 256 < 64 ? a0 % 256 : 0) + 256 * a2`, ...
- nowhere, 2 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256`, `a0 / 256`, `(a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? a0 %
  256 < 64 ? a0 % 256 : 0 : 0`, `(a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? 0 : (a0 % 256 < 64 ? a0 % 256 : 0) - 32`, `a2`,
  `a0 % 256 < 64 ? a0 % 256 : 0`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 256 * a2 + 64`, ...
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256`, `a0 % 256 < 64 ? a0 % 256 : 0`, `a0 / 256`, `(a0 % 256 <
  64 ? 0 : a0 % 256 - 64) + 256 * a2 + 64`, `(a0 % 256 < 64 ? a0 % 256 : 0) + 256 * a2`, `a0`, `a2`
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256 < 64 ? a0 % 256 : 0`, `a0`, `a2`, `a0 / 256`, `((a0 % 256 <
  64 ? a0 % 256 : 0) < 32 ? 0 : (a0 % 256 < 64 ? a0 % 256 : 0) - 32) + 256 * a2`
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256`, `a0 / 256`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 256 *
  a2 + 64`, `a0`, `a2`

**Left out, step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder**

- nowhere, 15 calls: a0 in 0..69632; a1 in 0..16: `16 * (a0 % 1088) + a1`, `a0 / 1088`
- nowhere, 6 calls: a0 in 0..69632; a1 in 0..16: `16 * (a0 % 1088) + a1`, `a0 / 1088`
- nowhere, 6 calls: a20 in 0..786432; a26 in 0..128: `a20`, `a26`, `128 * (a20 / 49152) + a26 + 2048`
- nowhere, 5 calls: a0 in 0..278528; a1 in 0..16: `16 * (a0 % 1088) + a1`, `a0 / 1088`
- nowhere, 2 calls: a1 in 0..2; a49 in 0..786432; a50 in 0..128; a52 in 0..2: `a1`, `a49`, `a50`, `a52`, `128 * (a49 /
  49152) + a50 + 2048`, `a52 + 2`
- nowhere, 2 calls: a0 in 0..524288; a2 in 0..8: `a0 / 256`, `a0 % 256`, `a0 % 256 + 256 * a2`, `256 * a2`
- nowhere, 2 calls: a0 in 0..8; a11 in 0..2560; a23 in 0..4; a24 in 0..320; a25 in 0..10240; a28 in 0..2560: `a0`,
  `2560 * (a25 / 2560) + a28`, `a11`, `a23`, `a24`, `a25`, `a28`
- nowhere, 1 calls: a0 in 0..16777216; a2 in 0..4: `a0 / 4096`, `a0 % 4096 + 4096 * a2`, `a0`, `a2`
- nowhere, 1 calls: a0 in 0..262144; a6 in 0..16; a7 in 0..3840: `a0 / 256`, `a7`, `a0 % 256 + 256 * a6`
- nowhere, 1 calls: a0 in 0..278528; a4 in 0..8; a8 in 0..5120: `a0`, `a4`, `a8`, `a0 / 1088`, `8 * (a8 / 16) + a8 %
  8`, `a8 / 8 % 2`, `16 * (a0 % 1088) + 2 * a4`

**Step 2, no argument reads it**

- Repeats, 484 calls: a1 in 0..5120; a2 in 0..6144; a8 in 0..128: `128 * (a2 / 384) + a8 + 2048`
- Repeats, 430 calls: a29 in 0..5120; a30 in 0..6144: `a30 / 128`
- Repeats, 356 calls: a29 in 0..5120; a30 in 0..6144; a45 in 0..128; a46 in 0..5120: `a46`
- Repeats, 319 calls: a19 in 0..5120; a20 in 0..6144; a35 in 0..128: `128 * (a20 / 384) + a35`
- Repeats, 12 calls: a0 in 0..7864320; a9 in 0..3840; a10 in 0..15360: `a0 / 3840`, `a10`
- Repeats, 6 calls: a1 in 0..4096; a7 in 0..128; a9 in 0..128; a11 in 0..3: `128 * (a1 / 256) + a9 + 2048`, `a11`,
  `a11 + 1`
- Repeats, 4 calls: a20 in 0..128; a30 in 0..40; a49 in 0..17408; a50 in 0..5120; a51 in 0..6144; a57 in 0..128; a59
  in 0..128: `128 * (a51 / 384) + a59 + 2048`, `a51 / 384 + 16`
- Repeats, 2 calls: a1 in 0..2; a116 in 0..320; a163 in 0..8; a164 in 0..6144; a165 in 0..128; a170 in 0..3: `128 *
  (a164 / 384) + a165`, `a170`, `a170 + 1`
- Repeats, 2 calls: a29 in 0..5120; a48 in 0..17408; a49 in 0..5120; a50 in 0..6144; a56 in 0..128: `128 * (a50 / 128)
  + a56 + 4096`
- Repeats, 1 calls: a0 in 0..8192; a2 in 0..2; a9 in 0..2; a10 in 0..2048: `a10`

**Step 3, a line of it**

- No, 1,823 calls: a0 in 0..5120: `a0`
- No, 1,315 calls: a0 in 0..5120: `a0`
- No, 946 calls: a0 in 0..3840: `a0`
- No, 658 calls: a0 in 0..15360: `a0`
- No, 8 calls: a1 in 0..6144: `128 * (a1 / 384) + 2048`, `128 * (a1 / 384)`, `a1 + 4096`, `a1 / 128`, `128 * (a1 /
  128) + 4096`, `a1 % 128`
- No, 4 calls: a1 in 0..6144: `128 * (a1 / 384) + 2048`, `a1 + 4096`, `a1 / 128`, `a1 % 128`
- No, 2 calls: a8 in 0..1024; a9 in 0..3072; a10 in 0..1024; a11 in 0..2048; a15 in 0..128: `a8`, `a9`, `a10`, `a11`,
  `a15`
- No, 2 calls: a0 from 0, a0 < num_tokens; a1 in 0..40960: `a0`, `a1 / 4`, `a1 % 4`
- No, 1 calls: a0 in 0..15360; a2 in 0..10240: `a2`, `a0 % 5120`, `a0`
- No, 1 calls: a0 in 0..65536; a4 in 0..4096; a5 in 0..4: `a0`, `a4`, `a5`

**Step 3, its digits**

- No, 240 calls: a0 in 0..256: `a0 % 2`, `a0 / 32`, `a0 / 2 % 16`
- No, 162 calls: a0 in 0..196608: `a0 / 4096`, `a0 / 64 % 64`, `a0 % 64`
- No, 146 calls: a1 in 0..5120: `4 * (a1 % 8)`, `a1 / 8`
- No, 140 calls: a0 in 0..786432: `a0 / 16384`, `a0 / 128 % 128`, `a0 % 128`
- No, 10 calls: a0 in 0..2176: `a0 / 1088`, `a0 % 1088`
- No, 5 calls: a0 in 0..24576: `a0 / 384`, `a0 % 384`
- No, 3 calls: a0 in 0..1572864: `a0 / 12288`, `a0 % 12288`
- No, 2 calls: a0 in 0..12288: `a0 / 768`, `a0 / 256 % 3`, `a0 % 256`
- No, 1 calls: a0 in 0..20971520: `a0 / 5120`, `a0 % 5120`
- No, 1 calls: a0 in 0..33554432: `a0 / 2097152`, `a0 / 2048 % 1024`, `a0 % 2048`

**Step 3, its values listed**

- Repeats, 1,103 calls: a5 in 0..5120: `a5 / 16`
- No, 354 calls: a1 in 0..5120: `a1 / 16`, `8 * (a1 / 16) + a1 % 8`, `a1 / 8 % 2`
- Repeats, 338 calls: a0 in 0..5120: `8 * (a0 / 16) + a0 % 8`
- Repeats, 270 calls: a0 in 0..16; a1 in 0..5120; the same at both: p1 in 0..1088: `a0 + 16 * p1`, `a1 / 16`
- Repeats, 8 calls: a0 in 0..3932160: `a0 / 3840`
- Repeats, 4 calls: a87 in 0..40960; a88 in 0..5120: `a87 / 4`, `a88`
- Repeats, 3 calls: a0 in 0..32768: `a0 / 512`
- Repeats, 2 calls: a0 in 0..204800; a1 in 0..160; a2 in 0..2560: `a0 / 25600`, `a0 / 2560 % 10`, `a1`, `a2 / 16`
- Repeats, 1 calls: a0 in 0..10240; a1 in 0..17408: `a0 % 5120`, `8 * (a1 / 16) + a1 % 8`
- Repeats, 1 calls: a0 in 0..10485760; a1 in 0..160: `a1`, `a1 + 160`, `a0 / 2560`

**Step 4, a flat index**

- No, 54 calls: a0 in 0..2560; a1 in 0..4: `a0 + 2560 * a1`
- No, 24 calls: a0 in 0..1088; a1 in 0..16: `16 * a0 + a1`
- No, 24 calls: a0 in 0..2560; a1 in 0..4: `a0`, `a1`, `2560 * a1`, `a0 + 2560 * a1`
- No, 21 calls: a0 in 0..2560; a1 in 0..4: `a0`, `a1`, `a0 + 2560 * a1`
- No, 3 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a2 in 0..16: `a0`, `16 * a1 + a2`
- No, 2 calls: a0 from 0, a0 < num_tokens; a2 in 0..256; a7 in 0..4: `a0`, `a2`, `a2 + 256 * a7`, `256 * a7`
- No, 2 calls: a0 in 0..16; a5 in 0..320; a6 in 0..16: `a0`, `16 * a5 + a6`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..256; a7 in 0..4; a8 in 0..5120: `a0`, `a8`, `a2 + 256 * a7`
- No, 1 calls: a0 from 0, a0 < num_tokens; a1 in 0..2560; a2 in 0..4: `a0`, `2560 * a2`, `a1 + 2560 * a2`
- No, 1 calls: a0 in 0..8; a11 in 0..2560; a23 in 0..4; a31 in 0..2560: `a0`, `2560 * a23 + a31`, `a11`, `a23`, `a31`

**Step 4, a small step searched**

- No, 12 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31`
- No, 12 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 1`
- No, 10 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4096`
- No, 10 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4097`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4097`
- No, 3 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a4 in 0..24; a5 in 0..5120: `a0`, `a2 + 128 * a3
  + 512 * a4 + 256`, `a5`, `a3 + 4 * a4 + 2`, `a5 / 128`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a36 in 0..3: `128 * a1 + 16 * a21 + 2 * a31 + 4097`, `a36`, `a36
  + 1`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a35 in 0..5120: `a35`, `128 * a1 + 16 * a21 + 2 * a31 + 1`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a6 in 0..16; a7 in 0..2048: `a0`, `a2 + 128 * a3
  + 512 * a6 + 256`, `a7`, `a3 + 4 * a6 + 2`, `a7 / 128`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a6 in 0..16; a7 in 0..2048: `a0`, `a2 + 128 * a3
  + 512 * a6`, `a7`, `a3 + 4 * a6`, `a7 / 128`

**Step 4, independent columns**

- No, 12 calls: a0 in 0..1088; a4 in 0..8: `16 * a0`, `16 * a0 + 2 * a4 + 1`
- No, 9 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1`, `a0`, `16 * a1 + 2 * a5 + 1`
- No, 8 calls: a0 in 0..1088; a4 in 0..8: `16 * a0`, `16 * a0 + 2 * a4`
- No, 8 calls: a0 in 0..1088; a4 in 0..8: `16 * a0`, `16 * a0 + 2 * a4`, `16 * a0 + 2 * a4 + 1`
- No, 3 calls: a0 in 0..64; a5 in 0..320; a8 in 0..8: `a0`, `a5`, `a8`, `16 * a5 + 2 * a8 + 1`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a35 in 0..5120: `a1`, `a21`, `a31`, `a35`, `128 * a1 + 16 * a21
  + 2 * a31 + 1`
- No, 2 calls: a0 from 0, a0 < num_tokens; a2 in 0..320; a4 in 0..8: `a0`, `16 * a2`, `16 * a2 + 2 * a4`
- No, 1 calls: a1 in 0..2; a116 in 0..320; a163 in 0..8; a164 in 0..6144: `16 * a116 + 2 * a163`, `a164`, `a1`,
  `a116`, `a163`
- No, 1 calls: a3 in 0..32; a5 in 0..4: `a3`, `a3 + 256 * a5 + 32`
- No, 1 calls: a0 in 0..256; a2 in 0..256; a3 in 0..24; a5 in 0..256; a6 in 0..5120: `a0`, `a2`, `a3`, `a5`, `a6`,
  `512 * a3 + a5`

**Step 4, two weights**

- No, 24 calls: a0 in 0..1088; a4 in 0..8: `16 * a0 + 2 * a4 + 1`
- No, 24 calls: a0 in 0..1088; a4 in 0..8: `16 * a0 + 2 * a4`
- No, 15 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1 + 2 * a5 + 1`, `a0`
- No, 15 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1 + 2 * a5`, `a0`
- No, 3 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1 + 2 * a5`, `a0`
- No, 2 calls: a0 in 0..64; a5 in 0..320; a8 in 0..8: `a0`, `16 * a5 + 2 * a8`
- No, 2 calls: a0 from 0, a0 < num_tokens; a5 in 0..320; a8 in 0..8: `a0`, `16 * a5 + 2 * a8`
- No, 1 calls: a0 from 0, a0 < num_tokens; a5 in 0..320; a8 in 0..8: `16 * a5 + 2 * a8`, `a0`
- No, 1 calls: a0 in 0..64; a2 in 0..256; a3 in 0..24; a4 in 0..5120: `a0`, `a2 + 512 * a3`, `a4`
- No, 1 calls: a0 in 0..16; a5 in 0..320; a8 in 0..8: `a0`, `16 * a5 + 2 * a8`

**Step 5, a flat index**

- No, 8 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `128 * a1 +
  4096`, `16 * a21 + a22`, `128 * a1 + 16 * a21 + a22 + 4096`
- No, 6 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `128 * a1 +
  4096`, `16 * a21 + a22`, `128 * a1 + 16 * a21 + a22 + 4096`, `128 * a1 + 16 * a21 + a22`
- No, 6 calls: a1 in 0..48; a6 in 0..128: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `a6`, `128 * a1 + a6 +
  4096`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `a1`, `16 * a21 + a22`, `128 * a1 + 16
  * a21 + a22 + 4096`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `16 * a21 +
  a22`, `128 * a1 + 16 * a21 + a22 + 4096`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `a1`, `16 * a21 + a22`, `128 * a1 + 16
  * a21 + a22 + 4096`
- No, 1 calls: a39 in 0..128; a40 in 0..16; a84 in 0..256; a85 in 0..2048: `256 * a40 + a84 + 4096`, `a85`, `a84 / 128
  + 2 * a40 + 32`, `a85 / 128`, `a39`, `a40`, `a84`
- No, 1 calls: a0 in 0..512; a2 in 0..2; a3 in 0..256; a4 in 0..2048: `256 * a2 + a3`, `a4`, `a3 / 128 + 2 * a2`, `a4
  / 128`, `a0`, `a2`, `a3`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a8 in 0..4; a10 in 0..256; a11 in 0..5120: `a10 +
  256 * a8`, `a11`, `a10 / 128 + 2 * a8`, `a11 / 128`, `a0`, `a2`, `a3`, `a8`, `a10`
- No, 1 calls: a0 in 0..8192; a2 in 0..2; a7 in 0..4; a9 in 0..256; a10 in 0..5120: `256 * a7 + a9`, `a10`, `a9 / 128
  + 2 * a7`, `a10 / 128`, `a0`, `a2`, `a7`, `a9`

**Step 5, its box listed**

- Repeats, 368 calls: a1 in 0..6144; a7 in 0..128: `128 * (a1 / 384) + a7 + 2048`
- Repeats, 229 calls: a1 in 0..6144; a2 in 0..128: `128 * (a1 / 384) + a2`
- Repeats, 177 calls: a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16 + 2048`
- Repeats, 125 calls: a1 in 0..6144; a7 in 0..128: `128 * (a1 / 384) + a7 + 2048`, `a1 / 384 + 16`
- Repeats, 6 calls: a0 in 0..69632; a4 in 0..8; a6 in 0..5120: `16 * (a0 % 1088) + 2 * a4`, `8 * (a6 / 16) + a6 % 8`
- Repeats, 3 calls: a1 in 0..2048; a7 in 64..128: `128 * (a1 / 128)`, `128 * (a1 / 128) + a7`, `a7`
- No, 2 calls: a0 in 0..24576; a2 in 0..8: `a0 / 384`, `16 * (a0 % 384)`, `16 * (a0 % 384) + 2 * a2 + 1`, `16 * (a0 %
  384) + 2 * a2`
- No, 2 calls: a0 in 0..32768; a5 in 0..16: `a0 / 512`, `a0 % 512`, `a0 % 512 + 512 * a5`, `512 * a5`
- No, 1 calls: a0 in 0..256; a1 in 0..24: `a0`, `(a0 < 64 ? a0 : 0) < 32 ? a0 < 64 ? a0 : 0 : 0`, `(a0 < 64 ? a0 : 0)
  < 32 ? 0 : (a0 < 64 ? a0 : 0) - 32`, `a1`, `a0 < 64 ? a0 : 0`, `(a0 < 64 ? 0 : a0 - 64) + 256 * a1 + 64`, `(a0 < 64
  ? a0 : 0) + 256 * a1`
- Repeats, 1 calls: a0 in 0..1024; a1 in 0..2: `a0 % 256 < 64 ? a0 % 256 : 0`, `(a0 % 256 < 64 ? a0 % 256 : 0) < 32 ?
  a0 % 256 < 64 ? a0 % 256 : 0 : 0`, `a1`, `a0 / 256`, `((a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? 0 : (a0 % 256 < 64 ? a0
  % 256 : 0) - 32) + 256 * a1`
