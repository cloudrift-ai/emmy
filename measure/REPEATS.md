# Repeated work answered by parts

The rule for subroutines asks whether two different trips of the loops around a value pass the same arguments. Today
the decision procedure (`presburger::decided`) answers. Here each such question is answered again by the theorems of
`proofs/NormalForm/OneToOne.lean` and `Work.lean` (draft PR #1749) and no decision procedure, and the two are compared.

Measured on the prototype's tip `ea5fba3f5`, on berserk. `repeats_report.txt` holds every table and more questions. To
run it again: `RECORD_ONLY=1 measure/questions.sh OUT_DIR PYTHON [JOBS]`, then `python measure/repeats.py OUT_DIR`
(`--false 7` makes every seventh answer of the decision false). The record is behind `EMMY_QUESTIONS_DUMP`, off by
default.

## In short

| | questions | calls | answered | share | contradicted | share of the time of repeated work | repeated work of the whole decision | answered of the whole decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| the three tests | 2,277 | 20,227 | 2,207 | 96.9% | 0 | 94.2% | 36.0% | 33.9% |
| ten programs | 4,224 | 29,705 | 3,861 | 91.4% | 0 | 81.7% | 79.3% | 64.8% |
| 414 programs | 15,024 | 109,823 | 14,567 | 97.0% | 0 | 93.2% | 89.0% | 82.9% |
| 127 and 128 | 383 | 1,652 | 367 | 95.8% | 0 | 99.1% | 33.1% | 32.8% |

- No answer by parts contradicts the decision, on any question.
- The facts alone, with nothing listed, answer 78% of the questions of the 414 programs, in 38 ms for the decision's
  3,020 ms. The questions that need a list are 19% more, and take the answer by parts 360 s for the decision's 1.0 s.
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
| 2, no argument reads it | 140 | 6.1% | 708 | 0 | 0.19 | 25.59 | 87.28 | 8.7% |
| 3, a line of it | 949 | 41.7% | 13,466 | 0 | 2.82 | 32.76 | 190.02 | 19.0% |
| 3, its digits | 410 | 18.0% | 2,117 | 0 | 1.45 | 18.47 | 62.42 | 6.2% |
| 3, its values listed | 333 | 14.6% | 2,108 | 0 | 4.40 | 61.61 | 220.65 | 22.1% |
| 4, a flat index | 19 | 0.8% | 85 | 0 | 0.06 | 1.48 | 5.08 | 0.5% |
| 4, independent columns | 64 | 2.8% | 341 | 0 | 0.25 | 3.80 | 13.35 | 1.3% |
| 4, two weights | 6 | 0.3% | 22 | 0 | 0.01 | 0.47 | 1.52 | 0.2% |
| 5, a flat index | 9 | 0.4% | 35 | 0 | 0.04 | 0.86 | 1.74 | 0.2% |
| 5, its box listed | 277 | 12.2% | 1,018 | 0 | 4.70 | 133.67 | 360.74 | 36.1% |
| all | 2,207 | 96.9% | 19,900 | 0 | 13.93 | 278.71 | 942.79 | 94.2% |

Ten programs of the RTX 5090's golden (named in `QUESTIONS.md`):

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 1,896 | 44.9% | 17,406 | 0 | 7.66 | 630.70 | 1,994.74 | 56.1% |
| 3, a line of it | 987 | 23.4% | 5,300 | 0 | 4.11 | 124.33 | 327.69 | 9.2% |
| 3, its digits | 210 | 5.0% | 682 | 0 | 0.72 | 10.59 | 14.70 | 0.4% |
| 3, its values listed | 227 | 5.4% | 1,768 | 0 | 1,002.16 | 75.61 | 173.35 | 4.9% |
| 4, a flat index | 32 | 0.8% | 57 | 0 | 10.48 | 7.32 | 9.07 | 0.3% |
| 4, independent columns | 42 | 1.0% | 67 | 0 | 0.23 | 4.90 | 5.71 | 0.2% |
| 4, two weights | 46 | 1.1% | 88 | 0 | 20.79 | 10.94 | 12.93 | 0.4% |
| 5, its box listed | 421 | 10.0% | 2,721 | 0 | 126,978.04 | 147.66 | 368.94 | 10.4% |
| all | 3,861 | 91.4% | 28,089 | 0 | 128,024.20 | 1,012.03 | 2,907.12 | 81.7% |

The 414 programs that were lowered, without 127 and 128:

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 5,724 | 38.1% | 46,304 | 0 | 16.75 | 2,065.70 | 5,543.55 | 54.4% |
| 3, a line of it | 3,711 | 24.7% | 33,167 | 0 | 12.72 | 633.56 | 1,435.57 | 14.1% |
| 3, its digits | 1,518 | 10.1% | 9,797 | 0 | 4.43 | 93.66 | 256.23 | 2.5% |
| 3, its values listed | 1,364 | 9.1% | 9,905 | 0 | 1,523.74 | 317.19 | 687.28 | 6.7% |
| 4, a flat index | 351 | 2.3% | 858 | 0 | 43.26 | 102.46 | 154.32 | 1.5% |
| 4, a small step searched | 26 | 0.2% | 92 | 0 | 0.14 | 12.85 | 25.31 | 0.2% |
| 4, independent columns | 203 | 1.4% | 425 | 0 | 1.15 | 51.56 | 74.39 | 0.7% |
| 4, two weights | 214 | 1.4% | 506 | 0 | 84.02 | 69.53 | 104.32 | 1.0% |
| 5, a flat index | 19 | 0.1% | 48 | 0 | 0.18 | 11.43 | 16.25 | 0.2% |
| 5, its box listed | 1,437 | 9.6% | 6,926 | 0 | 358,478.16 | 634.28 | 1,190.67 | 11.7% |
| all | 14,567 | 97.0% | 108,028 | 0 | 360,164.54 | 3,992.23 | 9,487.89 | 93.2% |

Programs 127 and 128 alone:

| step | questions | share | calls | contradicted | ms by parts | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, no argument reads it | 102 | 26.6% | 556 | 0 | 0.92 | 84.47 | 262.49 | 36.4% |
| 3, a line of it | 127 | 33.2% | 522 | 0 | 0.79 | 8.38 | 26.23 | 3.6% |
| 3, its digits | 30 | 7.8% | 68 | 0 | 0.19 | 2.50 | 2.87 | 0.4% |
| 3, its values listed | 58 | 15.1% | 254 | 0 | 2.00 | 58.53 | 193.21 | 26.8% |
| 5, its box listed | 50 | 13.1% | 204 | 0 | 0.99 | 75.56 | 230.14 | 31.9% |
| all | 367 | 95.8% | 1,604 | 0 | 4.90 | 229.45 | 714.93 | 99.1% |

## Facts and lists

| | with | questions | share | ms by parts | ms, first answers | share of its time |
|---|---|---:|---:|---:|---:|---:|
| the three tests | a list | 610 | 26.8% | 9.10 | 195.28 | 58.1% |
| the three tests | the facts alone | 1,597 | 70.1% | 4.83 | 83.42 | 36.1% |
| ten programs | a list | 657 | 15.6% | 128,011.09 | 226.29 | 15.4% |
| ten programs | the facts alone | 3,204 | 75.9% | 13.10 | 785.74 | 66.3% |
| 414 programs | a list | 2,837 | 18.9% | 360,126.95 | 972.44 | 18.9% |
| 414 programs | the facts alone | 11,730 | 78.1% | 37.60 | 3,019.78 | 74.3% |
| 127 and 128 | a list | 108 | 28.2% | 2.99 | 134.09 | 58.7% |
| 127 and 128 | the facts alone | 259 | 67.6% | 1.91 | 95.36 | 40.4% |

Nearly all the time by parts is in lists that end in "does not repeat". The typical one is `128 * (a1 / 384) + a16`
beside `a1 / 128` and `a1 % 128`, over 6,144 by 128 trips: up to 2 s to list, half a millisecond for the decision.

## Step 5, by shape

The three tests:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a choice that reads several coordinates | 83 | 3.6% | 2.00 | 20.23 | 4.8% |
| a quotient or a remainder of a sum that does not fit | 69 | 3.0% | 1.09 | 91.23 | 24.3% |
| a sum of parts of one coordinate each, with a choice | 8 | 0.4% | 0.11 | 1.93 | 0.6% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 126 | 5.5% | 1.53 | 21.15 | 6.5% |
| all | 286 | 12.6% | 4.73 | 134.53 | 36.2% |

Ten programs:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 68 | 1.6% | 32.86 | 51.30 | 3.7% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 353 | 8.4% | 126,945.18 | 96.36 | 6.6% |
| all | 421 | 10.0% | 126,978.04 | 147.66 | 10.4% |

414 programs:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 323 | 2.1% | 9,478.08 | 223.14 | 2.6% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 1,133 | 7.5% | 349,000.26 | 422.57 | 9.2% |
| all | 1,456 | 9.7% | 358,478.34 | 645.71 | 11.9% |

127 and 128:

| shape | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a sum of parts of one coordinate each, with a choice | 18 | 4.7% | 0.79 | 67.52 | 28.4% |
| a sum of parts of one coordinate each, with a quotient or a remainder | 32 | 8.4% | 0.20 | 8.04 | 3.5% |
| all | 50 | 13.1% | 0.99 | 75.56 | 31.9% |

Digits written back that fit, such as `(4 * a + b) % 4` with `b < 4`, are looked for and none came, most likely as the
simplifier folds them before the rule asks. A made-up question with one is recognized.

## What more was needed

The three tests:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a range follows another coordinate (answered) | 49 | 2.2% | 0.35 | 3.95 | 1.2% |
| a range follows another coordinate (left out) | 68 | 3.0% | 0.23 | 16.35 | 5.7% |
| each value of a parameter (answered) | 76 | 3.3% | 1.32 | 11.09 | 3.1% |
| each value of a parameter (left out) and a range follows another coordinate (left out) | 2 | 0.1% | 0.02 | 0.76 | 0.1% |
| all | 195 | 8.6% | 1.92 | 32.15 | 10.0% |

Ten programs:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a coordinate of a named size (answered) | 82 | 1.9% | 0.19 | 12.33 | 0.4% |
| a range follows another coordinate (answered) | 87 | 2.1% | 0.41 | 25.77 | 2.6% |
| a range follows another coordinate (left out) | 342 | 8.1% | 1.21 | 201.98 | 18.0% |
| each value of a parameter (answered) | 373 | 8.8% | 3.26 | 120.47 | 18.2% |
| all | 884 | 20.9% | 5.08 | 360.56 | 39.2% |

414 programs:

| what | questions | share | ms by parts | ms, first answers | share of its time |
|---|---:|---:|---:|---:|---:|
| a coordinate of a named size (answered) | 1,522 | 10.1% | 76.59 | 509.43 | 9.1% |
| a coordinate of a named size (left out) | 3 | 0.0% | 2,348.19 | 4.28 | 0.1% |
| a range follows another coordinate (answered) | 90 | 0.6% | 0.43 | 26.16 | 0.9% |
| a range follows another coordinate (left out) | 354 | 2.4% | 1.26 | 204.64 | 6.4% |
| each value of a parameter (answered) | 373 | 2.5% | 3.26 | 120.47 | 6.3% |
| all | 2,342 | 15.6% | 2,429.74 | 864.98 | 22.7% |

## What was left out

The three tests:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 70 | 3.1% | 327 | 17.11 | 57.81 | 5.8% |
| all | 70 | 3.1% | 327 | 17.11 | 57.81 | 5.8% |

Ten programs:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 342 | 8.1% | 1,566 | 201.98 | 641.67 | 18.0% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 8 | 0.2% | 24 | 1.06 | 3.41 | 0.1% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder | 13 | 0.3% | 26 | 2.80 | 4.45 | 0.1% |
| all | 363 | 8.6% | 1,616 | 205.85 | 649.53 | 18.3% |

The 414 programs:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| a range follows another coordinate | 354 | 2.4% | 1,602 | 204.64 | 647.75 | 6.4% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 5 | 0.0% | 7 | 1.13 | 1.23 | 0.0% |
| step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder | 98 | 0.7% | 186 | 33.21 | 46.18 | 0.5% |
| all | 457 | 3.0% | 1,795 | 238.98 | 695.17 | 6.8% |

Programs 127 and 128:

| why | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| step 5, a box too large to list: a sum of parts of one coordinate each, with a choice | 16 | 4.2% | 48 | 2.13 | 6.83 | 0.9% |
| all | 16 | 4.2% | 48 | 2.13 | 6.83 | 0.9% |

By the bound of the range, for the 414 programs, with what the decision told:

| bounds | questions | share | calls | ms, first answers | ms, all calls | share of its time |
|---|---:|---:|---:|---:|---:|---:|
| `(((a0 / 128) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.93 | 2.10 | 0.0% |
| `(((a0 / 256) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.83 | 1.96 | 0.0% |
| `(((a0 / 64) % 512) + 1)`, Repeats | 4 | 0.0% | 12 | 0.89 | 2.03 | 0.0% |
| `((a0 / 1024) + 1)`, Repeats | 342 | 2.3% | 1,566 | 201.98 | 641.67 | 6.3% |
| `none`, No | 100 | 0.7% | 189 | 30.06 | 41.89 | 0.4% |
| `num_tokens`, No | 3 | 0.0% | 4 | 4.28 | 5.52 | 0.1% |
| all | 457 | 3.0% | 1,795 | 238.98 | 695.17 | 6.8% |

- **A range that follows another coordinate** is all of what the tests leave out, 94% of what the ten programs do and
  77% of what the 414 do, and 93% to 100% of its time. In the 414 programs 342 of 354 have one bound,
  `a5 < a0 / 1024 + 1`: the tokens up to this one in attention. The decision told "repeats" on every one.
- **A box too large to list** is the rest: a quotient, a remainder or a choice of one coordinate, and another coordinate
  added to it. It is all of what programs 127 and 128 leave out. The decision told "does not repeat" on every one.
- No question was left out for a named size alone. Three of the boxes too large to list have such a coordinate.

## Other ways, not asked for

These are beside the steps above, and no table but this one counts them.

| | ten programs: answered | ten programs: ms by parts | ten programs: share of its time | 414 programs: answered | 414 programs: ms by parts | 414 programs: share of its time |
|---|---:|---:|---:|---:|---:|---:|
| at most 256 listed | 85.8% | 643.01 | 77.3% | 88.9% | 1,854.18 | 83.1% |
| at most 4,096 listed | 86.3% | 476.96 | 77.4% | 90.7% | 2,269.95 | 84.9% |
| at most 65,536 listed | 87.8% | 2,914.70 | 78.2% | 93.5% | 16,112.99 | 88.4% |
| at most 1,048,576 listed | 91.4% | 138,074.91 | 81.7% | 97.0% | 428,163.04 | 93.2% |
| a box inside the trips too | 99.5% | 138,078.74 | 99.7% | 99.2% | 428,166.90 | 99.5% |
| a settled coordinate held too (no theorem) | 91.8% | 11,774.99 | 81.9% | 97.3% | 48,035.37 | 93.5% |
| both | 99.8% | 11,402.50 | 99.9% | 99.6% | 47,189.60 | 99.7% |
| both, at most 4,096 listed | 98.3% | 258.18 | 99.2% | 97.4% | 1,000.47 | 96.5% |

- **Fewer listed**: the cap is lower.
- **A box inside the trips too**: where a range follows another coordinate, each such coordinate is held at its last
  number, which leaves a box inside the trips. A repeat there is a repeat (`work_inside` again).
- **A settled coordinate held too**: where one argument settles a coordinate, it is taken as the same at both trips in
  every other argument. **No theorem of the branch says this.** It contradicts nothing here.

## Agreement

**Disagreements: none**, in any set. Where all trips are 65,536 or fewer they were also tried one by one:
the three tests 2,268; ten programs 686; 414 programs 2,216; 127 and 128 116.
The decision agrees with that on all of them, and so does every answer by parts.

The check was checked. Every seventh answer of the decision was made false:

| | made false | found | of questions left out | contradicted but not made false |
|---|---:|---:|---:|---:|
| the three tests | 326 | 317 | 9 | 0 |
| ten programs | 604 | 561 | 43 | 0 |
| 414 programs | 2147 | 2087 | 60 | 0 |
| 127 and 128 | 55 | 54 | 1 | 0 |

Every false answer to a question that the parts answer was found.

## The slowest ten of each side

The 414 programs, the decision:

- 14,626 us, by parts 24,981.8 us, No (5, its box listed): a0 in 0..3072; a1 in 0..6: `a0 % 256 < 64 ? a0 % 256 : 0`,
  `a0 / 1024`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 1536 * (a0 / 256 % 4) + 256 * a1 + 64`, ...
- 14,149 us, by parts 25,680.9 us, No (5, its box listed): a0 in 0..3072; a1 in 0..6: `a0 % 256 < 64 ? a0 % 256 : 0`,
  `a0 / 1024`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 1536 * (a0 / 256 % 4) + 256 * a1 + 64`, ...
- 7,285 us, by parts 21,493.3 us, No (5, its box listed): a0 in 0..1536; a1 in 0..8: `a0 / 256 % 3`, `a0 % 256 < 64 ?
  a0 % 256 : 0`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 2048 * (a0 / 768) + 256 * a1 + 64`, ...
- 6,946 us, by parts 20,847.1 us, No (5, its box listed): a0 in 0..1536; a1 in 0..8: `a0 / 256 % 3`, `a0 % 256 < 64 ?
  a0 % 256 : 0`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 2048 * (a0 / 768) + 256 * a1 + 64`, ...
- 3,795 us, by parts 1,114,532.1 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a63 in 0..128; a65 in 0..5120: `4 * (a63 % 8)`, `4 * (a65 % 8)`, `a65 / 8`,
  ...
- 3,751 us, by parts 1,142,731.2 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a63 in 0..128; a65 in 0..5120: `4 * (a63 % 8)`, `4 * (a65 % 8)`, `a65 / 8`,
  `128 * (a51 / 384) + a63`, ...
- 2,947 us, by parts 1,139,008.9 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a57 in 0..128; a62 in 0..5120: `4 * (a57 % 8)`, `4 * (a62 % 8)`, `a62 / 8`, `128 * (a51 /
  128) + a57 + 4096`, `a62 / 128`, ...
- 2,904 us, by parts 1,140,708.9 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a66 in 0..128; a68 in 0..5120: `4 * (a66 % 8)`, `4 * (a68 % 8)`, `a68 / 8`, `128 * (a51 /
  384) + a66 + 2048`, `a68 / 128`, ...
- 2,894 us, by parts 1,142,311.2 us, No (5, its box listed): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144; a66 in 0..128; a68 in 0..5120: `4 * (a66 % 8)`, `4 * (a68 % 8)`, `a68 / 8`, `128 * (a51 /
  384) + a66`, `a68 / 128`, ...
- 2,793 us, by parts 24.5 us, Repeats (2, no argument reads it): a20 in 0..8; a30 in 0..640; a49 in 0..17408; a50 in
  0..5120; a51 in 0..6144: `4 * (a51 % 8)`, `4 * (a50 % 8)`, `128 * (a51 / 384) + 2048`, `128 * (a51 / 384)`, `16 *
  (a51 / 384)`, `a51 + 4096`, ...

The 414 programs, by parts:

- 2,064,926 us, the decision 720 us, No (5, its box listed): a20 in 0..8; a21 in 0..98304: `4 * a20`, `4 * (a21 % 8)`,
  `128 * (a21 / 6144) + 2048`, `16 * (a21 / 6144)`, `128 * (a21 / 6144) + 8 * (a21 / 128 % 16) + a20 + 2048`, ...
- 2,062,356 us, the decision 694 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `4 * (a16 % 8)`, `4 * (a1 %
  8)`, `a1 + 4096`, `a1 / 384`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`,
  ...
- 2,058,624 us, the decision 560 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `4 * (a1 % 8)`, `4 * (a16 %
  8)`, `a1 + 4096`, `a1 / 384`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`,
  ...
- 2,052,046 us, the decision 663 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `a1 + 4096`, `a1 / 384`,
  `a1 % 8`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`, `128 * (a1 / 384) +
  a16 + 2048`, ...
- 2,049,982 us, the decision 501 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `a1 + 4096`, `a1 / 384`,
  `a1 % 8`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`, `128 * (a1 / 384) +
  a16 + 2048`, `a16`, ...
- 1,969,446 us, the decision 643 us, No (5, its box listed): a20 in 0..8; a21 in 0..98304: `4 * a20`, `4 * (a21 % 8)`,
  `128 * (a21 / 6144) + 2048`, `16 * (a21 / 6144)`, `128 * (a21 / 6144) + 8 * (a21 / 128 % 16) + a20 + 2048`, ...
- 1,958,022 us, the decision 534 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `4 * (a1 % 8)`, `4 * (a16 %
  8)`, `a1 + 4096`, `a1 / 384`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`,
  ...
- 1,955,633 us, the decision 457 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `a1 + 4096`, `a1 / 384`,
  `a1 % 8`, `a1 / 8 + 512`, `a1 / 128`, `128 * (a1 / 384) + 2048`, `a1 % 128`, `16 * (a1 / 384)`, `128 * (a1 / 384) +
  a16 + 2048`, `a16 % 8`, ...
- 1,886,154 us, the decision 663 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `4 * (a16 % 8)`, `4 * (a1 %
  8)`, `128 * (a1 / 384) + 2048`, `16 * (a1 / 384)`, `a1 + 4096`, `a1 / 128`, `a1 / 8 + 512`, `a1 % 128`, `128 * (a1 /
  384) + a16 + 2048`, ...
- 1,883,270 us, the decision 790 us, No (5, its box listed): a1 in 0..6144; a16 in 0..128: `4 * (a16 % 8)`, `4 * (a1 %
  8)`, `128 * (a1 / 384) + 2048`, `128 * (a1 / 384)`, `16 * (a1 / 384)`, `a1 + 4096`, `a1 / 128`, `a1 / 8 + 512`, `a1
  % 128`, ...

Programs 127 and 128, the decision:

- 9,664 us, by parts 103.2 us, Repeats (5, its box listed): a0 in 0..4718592; a3 in 0..4096; a4 in 0..80: `a3`, `a0 /
  1152`, `((a4 < 72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...
- 9,649 us, by parts 106.7 us, Repeats (5, its box listed): a0 in 0..1179648; a5 in 0..1024; a6 in 0..80: `a5`, `a0 /
  1152`, `((a6 < 72 ? a6 : 0) < 36 ? 0 : (a6 < 72 ? a6 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...
- 7,849 us, by parts 66.7 us, Repeats (5, its box listed): a0 in 0..4718592; a1 in 0..4096; a2 in 0..80: `a1`, `((a2 <
  72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) - 36) + 72 * (a0 / 72 % 16) + 1152`, ...
- 7,803 us, by parts 66.0 us, Repeats (5, its box listed): a0 in 0..1179648; a1 in 0..1024; a2 in 0..80: `a1`, `((a2 <
  72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) - 36) + 72 * (a0 / 72 % 16) + 1152`, ...
- 7,615 us, by parts 44.8 us, Repeats (2, no argument reads it): a0 in 0..1179648; a1 in 0..1024; a2 in 0..80: `a0 /
  1152`, `((a2 < 72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...
- 7,612 us, by parts 47.8 us, Repeats (2, no argument reads it): a0 in 0..4718592; a5 in 0..4096; a6 in 0..80: `a0 /
  1152`, `((a6 < 72 ? a6 : 0) < 36 ? 0 : (a6 < 72 ? a6 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...
- 7,565 us, by parts 61.9 us, Repeats (5, its box listed): a0 in 0..4718592; a3 in 0..4096; a4 in 0..80: `a3`, `((a4 <
  72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) - 36) + 72 * (a0 / 72 % 16) + 1152`, ...
- 7,560 us, by parts 63.6 us, Repeats (5, its box listed): a0 in 0..1179648; a3 in 0..1024; a4 in 0..80: `a3`, `((a4 <
  72 ? a4 : 0) < 36 ? 0 : (a4 < 72 ? a4 : 0) - 36) + 72 * (a0 / 72 % 16) + 1152`, ...
- 7,418 us, by parts 42.8 us, Repeats (2, no argument reads it): a0 in 0..4718592; a1 in 0..4096; a2 in 0..80: `a0 /
  1152`, `((a2 < 72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...
- 7,410 us, by parts 43.5 us, Repeats (2, no argument reads it): a0 in 0..1179648; a1 in 0..1024; a2 in 0..80: `a0 /
  1152`, `((a2 < 72 ? a2 : 0) < 36 ? 0 : (a2 < 72 ? a2 : 0) - 36) + 72 * (a0 / 72 % 16) + 36`, ...

## The tip moved during the measurement

The question was measured on three tips. On `29f9715d4` the decision makes a choice, a least or a greatest one unknown
however often a test writes it, and holds quotients of one sum each to the next. On `ea5fba3f5` the decision is the
same, but some values are divided into arguments in another way, so the rule asks partly other questions: of the 15,024
of the 414 programs, 13,699 are among the 14,934 of the tip before. Every question two tips share was told the same
answer. The share that is answered by parts moved by 0.1 of a percent at most.

The time of the decision on repeated work, all calls:

| | `a33c0ec65` | `29f9715d4` | `ea5fba3f5` |
|---|---:|---:|---:|
| the three tests | 1.06 s | 1.00 s | 1.00 s |
| ten programs | 105.5 s | 3.6 s | 3.6 s |
| 414 programs | 15.2 s | 10.1 s | 10.2 s |
| programs 127 and 128 | 203.3 s | 0.8 s | 0.7 s |

Programs 127 and 128 took 106 s each to lower on the first tip, 4.3 s on the second and 10.6 s on the third. The last
rise is not in repeated work, and was not looked into. The times in `QUESTIONS.md` are of an earlier tip and are out of
date.

## What was not run, and what to know

- 23 of the golden's 439 programs did not lower, the same as before: 11 with `UnfusableStmt` (100, 103, 156, 186, 196,
  197, 198, 428 to 431), 5 with `ValueError` (104, 139, 157, 192, 437), 7 stopped after two minutes, or one on one
  question (102, 154, 155, 426, 427, 432, 433). What the stopped ones asked until then is in "every record" of the
  report, and in no other set.
- The form tests have 72 failures and the answer tests 8, the 80 the commit of the tip states: those of the tip before
  and one more answer test.
- `make test`, `make lint` and the crate's tests were not run.
- The answer by parts is Rust, called from the script. Reading the arguments into it is not in its time.
- Berserk runs other work. Times of one question vary up to 1.7 times between runs.

## Typical questions

Up to ten for each step, from the 414 programs: the three asked most often, then others down the list. `calls` is how
often it was asked. A long one is cut. Two that read the same differ in an argument passed twice, which is not shown.

**Left out, a range follows another coordinate**

- neither, 24 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a40 in 0..512, a40 < ((a0 / 1024) + 1): `a40`
- neither, 24 calls: a0 in 0..524288; a2 in 0..2048; a13 in 0..512, a13 < ((a0 / 1024) + 1): `a13`
- neither, 24 calls: a0 in 0..524288; a47 in 0..3072; a48 in 0..1024; a49 in 0..2048; a58 in 0..512, a58 < ((a0 /
  1024) + 1): `a58`
- neither, 18 calls: a0 in 0..524288; a59 in 0..3072; a60 in 0..1024; a61 in 0..2048; a64 in 0..512, a64 < ((a0 /
  1024) + 1); a66 in 0..128; a67 in 0..1024: `a64`, `a67`
- neither, 9 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a34 in 0..512, a34 < ((a0 / 1024) + 1); a38 in
  0..128: `a0 / 1024`, `128 * (a25 / 128)`, `128 * (a25 / 128) + a38`
- neither, 4 calls: a0 in 0..524288; a47 in 0..3072; a48 in 0..1024; a49 in 0..2048; a64 in 0..512, a64 < ((a0 / 1024)
  + 1); a68 in 0..1024: `a64`, `a68`
- neither, 3 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a40 in 0..512, a40 < ((a0 / 1024) + 1); a45 in
  0..128: `a40`, `128 * (a25 / 256)`, `128 * (a25 / 256) + a45`, `a45`
- neither, 3 calls: a0 in 0..524288; a30 in 0..1024; a31 in 0..2048; a42 in 0..512, a42 < ((a0 / 1024) + 1); a48 in
  64..128: `a42`, `128 * (a31 / 256)`, `128 * (a31 / 256) + a48`, `a48`
- neither, 3 calls: a0 in 0..524288; a24 in 0..1024; a25 in 0..2048; a40 in 0..512, a40 < ((a0 / 1024) + 1); a45 in
  0..128: `a0 / 1024`, `128 * (a25 / 128)`, `(a45 < 64 ? a45 : 0) + 128 * (a25 / 128) + 64`, `(a45 < 64 ? 0 : a45 -
  64) + 128 * (a25 / 128)`, `(a45 < 64 ? a45 : 0) + 64`, `a45 < 64 ? 0 : a45 - 64`, `a45`, `a45 - 64`
- neither, 3 calls: a0 in 0..524288; a30 in 0..1024; a31 in 0..2048; a50 in 0..512, a50 < ((a0 / 1024) + 1); a55 in
  0..64: `a50`, `128 * (a31 / 256)`, `128 * (a31 / 256) + a55`, `a55`

**Left out, step 5, a box too large to list: a sum of parts of one coordinate each, with a choice**

- nowhere, 2 calls: a0 in 0..65536; a2 in 0..24: `a2`, `a0 % 256 < 64 ? a0 % 256 : 0`, `a0 / 256`, `(a0 % 256 < 64 ? 0
  : a0 % 256 - 64) + 256 * a2 + 64`, `(a0 % 256 < 64 ? a0 % 256 : 0) + 256 * a2`, `(a0 % 256 < 64 ? a0 % 256 : 0) < 32
  ? 0 : (a0 % 256 < 64 ? a0 % 256 : 0) - 32`, ...
- nowhere, 2 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256 < 64 ? a0 % 256 : 0`, `a0 / 256`, `(a0 % 256 < 64 ? 0 : a0
  % 256 - 64) + 256 * a2 + 64`, `((a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? a0 % 256 < 64 ? a0 % 256 : 0 : 0) + 256 * a2 +
  32`, `(a0 % 256 < 64 ? a0 % 256 : 0) + 256 * a2`, ...
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0`, `a2`, `a0 / 256`, `((a0 % 256 < 64 ? a0 % 256 : 0) < 32 ? 0 :
  (a0 % 256 < 64 ? a0 % 256 : 0) - 32) + 256 * a2`, `(a0 % 256 < 64 ? a0 % 256 : 0) - 32`
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0 / 256`, `(a0 % 256 < 64 ? 0 : a0 % 256 - 64) + 256 * a2 + 64`,
  `a0`, `a2`, `a0 % 256 - 64`
- nowhere, 1 calls: a0 in 0..65536; a2 in 0..24: `a0 % 256 < 64 ? a0 % 256 : 0`, `a0 / 256`, `(a0 % 256 < 64 ? 0 : a0
  % 256 - 64) + 256 * a2 + 64`, `(a0 % 256 < 64 ? a0 % 256 : 0) + 256 * a2`, `a0`, `a2`, `a0 % 256 - 64`

**Left out, step 5, a box too large to list: a sum of parts of one coordinate each, with a quotient or a remainder**

- nowhere, 15 calls: a0 in 0..69632; a1 in 0..16: `16 * (a0 % 1088) + a1`, `a0 / 1088`
- nowhere, 6 calls: a0 in 0..69632; a1 in 0..16: `16 * (a0 % 1088) + a1`, `a0 / 1088`
- nowhere, 6 calls: a20 in 0..786432; a26 in 0..128: `a20`, `a26`, `128 * (a20 / 49152) + a26 + 2048`
- nowhere, 5 calls: a0 in 0..278528; a4 in 0..8: `16 * (a0 % 1088) + 2 * a4 + 1`, `a0 / 1088`
- nowhere, 2 calls: a1 in 0..2; a49 in 0..786432; a50 in 0..128; a52 in 0..2; a54 in 0..5120: `128 * (a49 / 49152) +
  a50 + 2048`, `a54`, `a1`, `a49`, `a50`, `a52`
- nowhere, 2 calls: a0 in 0..524288; a2 in 0..8: `a0 / 256`, `a0 % 256 + 256 * a2`
- nowhere, 2 calls: a0 in 0..8; a11 in 0..2560; a23 in 0..4; a24 in 0..320; a25 in 0..10240; a28 in 0..2560: `a0`,
  `2560 * (a25 / 2560) + a28`, `a11`, `a23`, `a24`, `a25`, `a28`
- nowhere, 1 calls: a0 in 0..16777216; a2 in 0..4: `a0 / 4096`, `a2`, `a0 % 4096 + 4096 * a2`
- nowhere, 1 calls: a0 in 0..262144; a6 in 0..16: `a0 / 256`, `a0 % 256 + 256 * a6`
- nowhere, 1 calls: a0 in 0..278528; a4 in 0..8: `a0 / 1088`, `16 * (a0 % 1088) + 2 * a4 + 1`

**Step 2, no argument reads it**

- Repeats, 484 calls: a1 in 0..5120; a2 in 0..6144; a3 in 0..128: `128 * (a2 / 384) + a3 + 2048`
- Repeats, 430 calls: a19 in 0..5120; a20 in 0..6144: `a20 / 128`
- Repeats, 356 calls: a19 in 0..5120; a20 in 0..6144; a26 in 0..128; a27 in 0..5120: `a27`
- Repeats, 319 calls: a19 in 0..5120; a20 in 0..6144; a35 in 0..128: `128 * (a20 / 384) + a35`
- Repeats, 12 calls: a0 in 0..2560; a1 in 0..4; a2 in 0..320; a3 in 0..10240; a4 in 0..10240: `2560 * (a4 / 2560)`,
  `a4`
- Repeats, 6 calls: a0 in 0..2560; a1 in 0..160: `a1`
- Repeats, 4 calls: a20 in 0..128; a30 in 0..40; a49 in 0..17408; a50 in 0..5120: `a50`, `a50 / 128`
- Repeats, 2 calls: a1 in 0..2; a49 in 0..786432; a56 in 0..5120: `128 * (a49 / 49152) + a49 / 128 % 128 + 2048`,
  `a56`
- Repeats, 2 calls: a29 in 0..5120; a48 in 0..17408; a49 in 0..5120; a50 in 0..6144; a51 in 0..128; a53 in 0..3: `128
  * (a50 / 384) + a51`, `a53`, `a53 + 1`
- Repeats, 1 calls: a0 in 0..8192; a2 in 0..2; a5 in 0..16; a6 in 0..2048: `a0`, `a0 / 128`, `a6`

**Step 3, a line of it**

- No, 1,829 calls: a0 in 0..5120: `a0`
- No, 1,319 calls: a0 in 0..5120: `a0`
- No, 946 calls: a0 in 0..3840: `a0`
- No, 658 calls: a0 in 0..15360: `a0`
- No, 8 calls: a1 in 0..6144: `128 * (a1 / 384) + 2048`, `a1 + 4096`, `a1 / 128`, `a1 % 128`
- No, 4 calls: a1 in 0..256; a2 in 0..5120; the same at both: p0 in 0..24: `a2`, `a1 + 512 * p0`
- No, 2 calls: a11 in 0..512, a11 < (p0 + 1); a15 in 0..64; the same at both: p0 in 0..512; p1 in 0..8; p2 in 0..2:
  `a11`, `a15 + 128 * p1 + 64`, `a15 + 128 * p1`, `a15 + 256 * p1 + 128 * p2 + 64`, `a15 + 256 * p1 + 128 * p2`,
  `a15`, `a15 + 64`
- No, 2 calls: a0 in 0..8; a11 in 0..2560; a23 in 0..4; a24 in 0..320; a25 in 0..10240: `a0`, `a25`, `a11`, `a23`,
  `a24`
- No, 1 calls: a0 in 0..327680; a3 in 5120..10240: `a0`, `a0 / 5120`, `a3 - 5120`
- No, 1 calls: a0 in 0..16777216; a4 in 0..4096; a5 in 0..4; a6 in 0..16384: `a0`, `a4`, `a5`, `a6`

**Step 3, its digits**

- No, 162 calls: a0 in 0..196608: `a0 / 4096`, `a0 / 64 % 64`, `a0 % 64`
- No, 160 calls: a0 in 0..256: `a0 % 2`, `a0 / 32`, `a0 / 2 % 16`
- No, 146 calls: a1 in 0..5120: `4 * (a1 % 8)`, `a1 / 8`
- No, 140 calls: a0 in 0..786432: `a0 / 16384`, `a0 / 128 % 128`, `a0 % 128`
- No, 10 calls: a0 in 0..4096: `a0 / 256`, `a0 % 256`
- No, 5 calls: a0 in 0..1966080: `a0 / 384`, `a0 % 384`
- No, 3 calls: a0 in 0..7946240: `a0 / 248320`, `a0 % 248320`
- No, 2 calls: a0 in 0..48: `a0 / 3`, `a0 % 3`
- No, 1 calls: a0 in 0..85899345920: `a0 / 20971520`, `a0 / 5120 % 4096`, `a0 % 5120`
- No, 1 calls: a0 in 0..402653184: `a0 / 3145728`, `a0 / 1024 % 3072`, `a0 % 1024`

**Step 3, its values listed**

- Repeats, 1,103 calls: a6 in 0..5120: `a6 / 16`
- No, 510 calls: a0 in 0..5120: `a0 / 16`, `8 * (a0 / 16) + a0 % 8`, `a0 / 8 % 2`
- Repeats, 338 calls: a6 in 0..5120: `8 * (a6 / 16) + a6 % 8`
- Repeats, 270 calls: a0 in 0..16; a2 in 0..5120; the same at both: p1 in 0..1088: `a0 + 16 * p1`, `a2 / 16`
- Repeats, 8 calls: a0 in 0..7864320: `a0 / 3840`
- Repeats, 4 calls: a0 in 0..4096; a5 from 0, a5 < cache_tokens: `a5`, `256 * (a0 / 256)`, `a0 / 2048`
- Repeats, 3 calls: a0 in 0..65536; a1 in 0..256: `a1 % 2`, `a1 / 2 % 16`, `a1 / 32`, `a0 % 4096`
- Repeats, 2 calls: a0 in 0..163840; a1 in 0..4096: `a0 % 5120`, `a1`
- Repeats, 1 calls: a0 in 0..10240; a1 in 0..17408: `a0 / 5120`, `8 * (a1 / 16) + a1 % 8`
- Repeats, 1 calls: a0 in 0..20480; a1 in 0..160: `a0 % 2560`, `a1 / 2`

**Step 4, a flat index**

- No, 54 calls: a0 in 0..2560; a1 in 0..4: `a0 + 2560 * a1`
- No, 24 calls: a0 in 0..1088; a1 in 0..16: `16 * a0 + a1`
- No, 24 calls: a0 in 0..2560; a1 in 0..4: `a0`, `a1`, `2560 * a1`, `a0 + 2560 * a1`
- No, 21 calls: a0 in 0..2560; a1 in 0..4: `a0`, `a1`, `a0 + 2560 * a1`
- No, 3 calls: a0 from 0, a0 < num_tokens; a5 in 0..320; a6 in 0..16: `a0`, `16 * a5 + a6`
- No, 2 calls: a0 from 0, a0 < num_tokens; a2 in 0..256; a7 in 0..4: `a0`, `a2`, `a2 + 256 * a7`, `256 * a7`
- No, 2 calls: a0 in 0..16; a5 in 0..320; a6 in 0..16: `a0`, `16 * a5 + a6`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..256; a7 in 0..4; a8 in 0..5120: `a0`, `a2`, `a7`, `a8`, `a2 + 256
  * a7`
- No, 1 calls: a0 from 0, a0 < num_tokens; a1 in 0..2560; a2 in 0..4: `a0`, `2560 * a2`, `a1 + 2560 * a2`
- No, 1 calls: a0 in 0..8; a1 in 0..2560; a2 in 0..4; a10 in 0..2560: `a0`, `a10 + 2560 * a2`, `a1`, `a2`, `a10`

**Step 4, a small step searched**

- No, 12 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31`
- No, 12 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 1`
- No, 10 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4096`
- No, 10 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4097`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8: `128 * a1 + 16 * a21 + 2 * a31 + 4096`
- No, 3 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a4 in 0..24: `a0`, `a2 + 128 * a3 + 512 * a4`,
  `a3 + 4 * a4`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a35 in 0..5120: `a35`, `128 * a1 + 16 * a21 + 2 * a31 + 1`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a35 in 0..5120: `a35`, `128 * a1 + 16 * a21 + 2 * a31 + 4096`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a6 in 0..16; a7 in 0..2048: `a0`, `a2 + 128 * a3
  + 512 * a6`, `a7`, `a3 + 4 * a6`, `a7 / 128`
- No, 1 calls: a0 from 0, a0 < num_tokens; a2 in 0..128; a3 in 0..2; a6 in 0..16; a7 in 0..2048: `a0`, `a2 + 128 * a3
  + 512 * a6 + 256`, `a7`, `a3 + 4 * a6 + 2`, `a7 / 128`

**Step 4, independent columns**

- No, 12 calls: a0 in 0..1088; a4 in 0..8: `16 * a0`, `16 * a0 + 2 * a4 + 1`
- No, 9 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1`, `a0`, `16 * a1 + 2 * a5 + 1`
- No, 8 calls: a0 in 0..1088; a4 in 0..8; a8 in 0..5120: `a0`, `a4`, `a8`, `8 * (a8 / 16) + a8 % 8`, `a8 / 8 % 2`, `16
  * a0 + 2 * a4 + 1`
- No, 8 calls: a0 in 0..1088; a4 in 0..8: `16 * a0`, `16 * a0 + 2 * a4`
- No, 3 calls: a0 in 0..64; a5 in 0..320; a8 in 0..8: `a0`, `a5`, `a8`, `16 * a5 + 2 * a8`
- No, 2 calls: a1 in 0..48; a21 in 0..8; a31 in 0..8; a35 in 0..5120: `a1`, `a21`, `a31`, `a35`, `128 * a1 + 16 * a21
  + 2 * a31 + 4096`
- No, 2 calls: a0 from 0, a0 < num_tokens; a1 in 0..256; a2 in 0..24: `a1`, `a1 + 512 * a2`, `a0`, `512 * a2`
- No, 1 calls: a1 in 0..2; a116 in 0..320; a163 in 0..8; a164 in 0..6144: `16 * a116 + 2 * a163`, `a164`, `a1`,
  `a116`, `a163`
- No, 1 calls: a0 in 32..64; a2 in 0..4: `a0`, `a0 + 256 * a2 - 32`
- No, 1 calls: a0 in 0..256; a2 in 0..256; a3 in 0..24; a5 in 0..256; a6 in 0..5120: `a0`, `a2`, `a3`, `a5`, `a6`,
  `512 * a3 + a5`

**Step 4, two weights**

- No, 24 calls: a0 in 0..1088; a4 in 0..8: `16 * a0 + 2 * a4`
- No, 24 calls: a0 in 0..1088; a4 in 0..8: `16 * a0 + 2 * a4 + 1`
- No, 15 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1 + 2 * a5 + 1`, `a0`
- No, 15 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8: `16 * a1 + 2 * a5`, `a0`
- No, 3 calls: a0 from 0, a0 < num_tokens; a1 in 0..1088; a5 in 0..8; a6 in 0..5120: `16 * a1 + 2 * a5`, `a6 / 16`, `8
  * (a6 / 16) + a6 % 8`, `a6 / 8 % 2`, `a0`
- No, 2 calls: a0 in 0..64; a5 in 0..320; a8 in 0..8: `a0`, `16 * a5 + 2 * a8 + 1`
- No, 2 calls: a0 from 0, a0 < num_tokens; a5 in 0..320; a8 in 0..8: `a0`, `16 * a5 + 2 * a8`
- No, 1 calls: a0 from 0, a0 < num_tokens; a5 in 0..320; a8 in 0..8; a9 in 0..6144: `16 * a5 + 2 * a8 + 1`, `a9`, `a0`
- No, 1 calls: a0 in 0..64; a2 in 0..256; a3 in 0..24; a4 in 0..5120: `a0`, `a2 + 512 * a3`, `a4`
- No, 1 calls: a0 in 0..16; a5 in 0..320; a8 in 0..8; a9 in 0..6144: `a0`, `a9`, `16 * a5 + 2 * a8`

**Step 5, a flat index**

- No, 8 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `128 * a1 +
  4096`, `16 * a21 + a22`, `128 * a1 + 16 * a21 + a22 + 4096`
- No, 6 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `128 * a1 +
  4096`, `16 * a21 + a22`, `128 * a1 + 16 * a21 + a22 + 4096`, `128 * a1 + 16 * a21 + a22`
- No, 6 calls: a1 in 0..48; a6 in 0..128: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `a6`, `128 * a1 + a6 +
  4096`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `128 * (a1 / 3)`, `a1`, `16 * a21 +
  a22`, `128 * a1 + 16 * a21 + a22 + 4096`
- No, 4 calls: a1 in 0..48; a21 in 0..8; a22 in 0..16: `128 * (a1 / 3) + 2048`, `a1`, `16 * a21 + a22`, `128 * a1 + 16
  * a21 + a22 + 4096`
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
- Repeats, 229 calls: a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16`
- Repeats, 177 calls: a1 in 0..6144; a7 in 0..128: `128 * (a1 / 384) + a7 + 2048`
- Repeats, 125 calls: a1 in 0..6144; a16 in 0..128: `128 * (a1 / 384) + a16 + 2048`, `a1 / 384 + 16`
- No, 6 calls: a0 in 0..69632; a4 in 0..8: `16 * (a0 % 1088)`, `a0 / 1088`, `16 * (a0 % 1088) + 2 * a4 + 1`, `16 * (a0
  % 1088) + 2 * a4`
- Repeats, 3 calls: a1 in 0..2048; a7 in 64..128: `128 * (a1 / 256) + a7`
- No, 2 calls: a0 in 0..24576; a2 in 0..8: `a0 / 384`, `16 * (a0 % 384)`, `16 * (a0 % 384) + 2 * a2 + 1`, `16 * (a0 %
  384) + 2 * a2`
- No, 2 calls: a0 in 0..49152; a2 in 0..8: `a0 / 256`, `a0 % 256 + 256 * a2`, `256 * a2`
- No, 1 calls: a0 in 0..2176; a4 in 0..8: `a0 / 1088`, `16 * (a0 % 1088) + 2 * a4 + 1`
- Repeats, 1 calls: a0 in 0..1024; a2 in 0..16: `a0 / 256`, `a0 % 256 < 64 ? a0 % 256 : 0`, `(a0 % 256 < 64 ? a0 % 256
  : 0) + 256 * a2`
