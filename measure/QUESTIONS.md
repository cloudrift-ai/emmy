# What the decision of whole-number sums is asked

Measured on the prototype's tip `c667c78c2` with the record added, on berserk. `questions_report.txt` holds every table
and every question named here in full. To run it again: `measure/questions.sh OUT_DIR PYTHON [JOBS]`.

**Levels.** 1: the question reads one coordinate. 2: several coordinates, and no comparison, least, greatest or choice
whose sides together read two. An equality of two sums over several coordinates is of level 2 where the asker asks only
whether it holds everywhere. 3: a comparison, least, greatest or choice that reads two coordinates, or a range that
follows another coordinate. Outside: the question reads something that is no such expression.

**Repeated work** is the question whether two trips of the loops pass the same arguments:
`(x != x' || y != y') && f(x, y) == f(x', y') && ...`. Every coordinate stands in it twice, so it is always of level 3.

## By level

The three tests together (form, settle and answer tests):

| level | distinct questions | share | calls | share | ms | share of time |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2,730 | 25.1% | 158,630 | 46.3% | 1,449 | 35.5% |
| 2 | 812 | 7.5% | 27,478 | 8.0% | 184 | 4.5% |
| 3 | 5,943 | 54.6% | 109,175 | 31.8% | 2,361 | 57.8% |
| outside | 1,396 | 12.8% | 47,611 | 13.9% | 92 | 2.3% |
| all | 10,881 | | 342,894 | | 4,086 | |

Ten programs of the RTX 5090's golden (named below):

| level | distinct questions | share | calls | share | ms | share of time |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 658 | 11.4% | 362,981 | 77.7% | 432 | 0.2% |
| 2 | 213 | 3.7% | 5,235 | 1.1% | 22 | 0.0% |
| 3 | 4,207 | 72.8% | 29,713 | 6.4% | 193,752 | 99.7% |
| outside | 704 | 12.2% | 69,048 | 14.8% | 47 | 0.0% |
| all | 5,782 | | 466,977 | | 194,254 | |

Program 128 alone is 190.7 s of that. So here are the 414 programs of the golden that were lowered, without 127 and
128, which are of one kind:

| level | distinct questions | share | calls | share | ms | share of time |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2,180 | 11.5% | 434,574 | 59.5% | 1,049 | 6.3% |
| 2 | 719 | 3.8% | 20,313 | 2.8% | 151 | 0.9% |
| 3 | 15,072 | 79.4% | 111,177 | 15.2% | 15,390 | 92.0% |
| outside | 1,001 | 5.3% | 164,900 | 22.6% | 147 | 0.9% |
| all | 18,972 | | 730,964 | | 16,736 | |

Lowering those 414 programs takes 978 s, so the decision is 1.7% of it. In program 128 it is 190.7 s of 195.7 s, and in
127 it is 181.6 s of 186.0 s. The time of a call that the memo answers is in these times.

The outside questions: in the 414 programs, 69% of their calls read a cast (`(int)in1 < 0`) and the rest nearly all read
a name with no range (`_c0 < 72`). In the tests 95% of their calls read a name with no range.

A named size, or its stand-in, is read by 1,637 of the 15,072 questions of level 3 in the 414 programs (9.1% of the
time of level 3), and by none of level 1 or 2. In the tests it is read by 4 questions of level 1 and 3 of level 3.

## Who asks

Share of the decision's time, and of the calls:

| asker | tests: time | calls | ten programs: time | calls | 414 programs: time | calls |
|---|---:|---:|---:|---:|---:|---:|
| repeated work | 24.6% | 5.9% | 99.7% | 6.4% | 91.5% | 15.0% |
| comparison | 41.1% | 28.4% | 0.0% | 12.3% | 1.6% | 14.9% |
| choice | 10.7% | 22.3% | 0.2% | 54.3% | 4.4% | 44.3% |
| branch of a select | 18.6% | 14.6% | 0.0% | 2.9% | 1.8% | 3.6% |
| least or greatest | 2.2% | 6.7% | - | - | - | - |
| polyhedron | 2.0% | 19.1% | 0.0% | 24.0% | 0.7% | 22.1% |
| tests joined | 0.8% | 3.0% | 0.0% | 0.1% | 0.0% | 0.1% |
| solver's check | 0.0% | 0.0% | - | - | - | - |

## Level 3

By kind (a question with a choice may hold a quotient too):

| kind | tests: distinct | time | ten programs: distinct | time | 414 programs: distinct | time |
|---|---:|---:|---:|---:|---:|---:|
| plain sums of coordinates | 2,248 | 14.9% | 1,087 | 0.2% | 4,095 | 15.5% |
| with a quotient or a remainder | 2,597 | 25.3% | 2,013 | 0.8% | 9,343 | 58.0% |
| with a choice, a least or a greatest | 730 | 55.0% | 263 | 98.3% | 772 | 17.1% |
| the range of one follows another | 368 | 4.9% | 844 | 0.7% | 862 | 9.4% |

The coordinates one comparison reads, at the most:

| coordinates | tests: distinct | ten programs: distinct | 414 programs: distinct |
|---|---:|---:|---:|
| 2 | 4,189 | 1,944 | 9,383 |
| 3 | 964 | 260 | 415 |
| 4 | 664 | 2,003 | 5,017 |
| more | 126 | 0 | 257 |

In the ten programs 4,199 of the 4,207 questions of level 3 are repeated work, in the 414 programs 14,934 of 15,072. In
the tests it is 2,210 of 5,943; the others there are comparisons (`a0 + 2 == a1`), least or greatest, choices, branches
of a select and the polyhedron.

Take the arguments of repeated work apart, each alone at one trip. By the highest level among them:

| arguments | tests: distinct | ten programs: distinct | 414 programs: distinct |
|---|---:|---:|---:|
| 1 | 1,563 | 1,638 | 9,005 |
| 2 | 401 | 1,717 | 5,067 |
| 3 | 63 | 0 | 0 |
| the range of one follows another | 183 | 844 | 862 |

The most loops one repeated work question reads is 5 in the tests, 8 in the ten programs and 9 in the 414.

In the tests 456 questions of level 3 (12,965 calls, 107 ms) are equalities whose half "does it hold everywhere" is of
level 2; the asker also asks "does it hold nowhere". In the 414 programs there is none.

## Beside the decision

| what | tests | ten programs | 414 programs |
|---|---:|---:|---:|
| a comparison of two numbers | 6,903 | 9,258 | 11,620 |
| a comparison the plain ranges decide | 10,693 | 36,552 | 35,008 |
| a comparison the ranges show to hold at some and fail at others | 27,138 | 93,271 | 111,380 |
| a comparison rewritten and not asked | 2,459 | 1,375 | 177 |
| a comparison that asks the decision (the calls above) | 97,271 | 57,428 | 109,227 |
| a least or greatest the ranges decide | 764 | 52 | 50 |
| a choice whose test is a number | 13,430 | 35,869 | 33,212 |
| an exact range asked | 44,867 | 128,059 | 81,338 |
| of them computed | 10,989 | 9,666 | 16,884 |
| ms of the exact ranges, the decision inside them too | 380 | 361 | 620 |

A plain range check is counted and not timed: a clock around it would cost more than the check.

## Held to the values

"Every point": all points where the ranges hold at most 65,536 of them. "To the bound": each coordinate up to the proved
bound, or to the end of its range where that is nearer, at most 1,000,000 points. The time of the decision is that of
the first answer, on the same questions.

| set | level | tried at | questions | held | left out | contradicted | ms by values | ms of the decision |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tests | 1 | every point | 2,730 | 2,702 | 28 | 0 | 3 | 830 |
| tests | 1 | to the bound | 2,730 | 2,730 | 0 | 0 | 75 | 831 |
| tests | 2 | every point | 812 | 793 | 19 | 0 | 1 | 26 |
| tests | 2 | to the bound | 812 | 812 | 0 | 0 | 8 | 26 |
| ten programs | 1 | every point | 658 | 528 | 130 | 0 | 13 | 18 |
| ten programs | 1 | to the bound | 658 | 656 | 2 | 0 | 27 | 21 |
| ten programs | 2 | every point | 213 | 114 | 99 | 0 | 60 | 6 |
| ten programs | 2 | to the bound | 213 | 213 | 0 | 0 | 193 | 12 |
| 414 programs | 1 | every point | 2,180 | 1,704 | 476 | 0 | 50 | 285 |
| 414 programs | 1 | to the bound | 2,180 | 2,178 | 2 | 0 | 19,338 | 415 |
| 414 programs | 2 | every point | 719 | 516 | 203 | 0 | 175 | 33 |
| 414 programs | 2 | to the bound | 719 | 701 | 18 | 0 | 589 | 46 |
| all records | 1 | to the bound | 13,309 | 13,297 | 12 | 0 | 34,178 | 15,009 |
| all records | 2 | to the bound | 4,128 | 3,856 | 272 | 0 | 912 | 147 |

**No answer is contradicted.** ("All records" adds programs 127 and 128 and what the programs that were not lowered
asked before they stopped.) Level 3 was held too where its ranges are small: 5,141 questions of the tests and 664 of all
programs, none contradicted. As a check of the check, 276 answers of the tests were made false, and the script found
contradictions (130 among the 758 questions of level 1 of that run).

Values are not always the faster way. In the 414 programs 100 questions take 18.5 s of the 19.9 s by values, and the
decision takes 0.1 s for them. They have a long period, such as `0 == a0 / 4096 % 32 | 1 == a0 / 4096 % 32 | ...`. In
the tests it is the other way: 82 ms by values, 857 ms by the decision.

Left out at the bound, for more than 1,000,000 points: `0 == a0 / 786432` and
`a0_d1 < 5120 || (10240 * a0_d0 + a0_d1) % 10240 == 0` are typical.

## Typical questions

`x'` is written for the second trip (`_again_x` in the report). Calls are of the set named.

Level 1:

- `3 == a1`, a1 in 0..4 (tests, 1,920 calls, branch of a select and comparison)
- `9 * (a0 / 8) < a0 - 1`, a0 in 0..40 (tests, 76, branch of a select)
- `a0_d0_a0_d1 / 16 < 3 || 0 == -3 + 1 * (a0_d0_a0_d1 / 16)`, in 0..192 (tests, 9, choice)
- `a0 % 8 < 3 ? 0 == -3 + a0 % 8 : 1`, a0 in 0..64 (tests, 2, choice)
- `a1 < 72 || a1 == 0`, a1 in 0..80 (ten programs, 31,890, choice)
- `-a0 + 63 >= 0`, no range (ten programs, 40,028, polyhedron)
- `_k0 < 3 || _k0 + 1 == 0`, _k0 in 0..4 (ten programs, 142, choice)
- `a1 % 4 - 2 < 0`, a1 in 0..81920 (ten programs, 48, comparison)
- `0 == a172 / 2560`, a172 in 0..5120 (ten programs, 24, comparison)
- `a0 % 128 < 64`, a0 in 0..2048 (ten programs, 12, branch of a select)

Level 2:

- `a0_d2 < 16 || a0_d0 == 0`, in 0..64 and 0..48 (tests, 300, choice)
- `1 == a0 ? a1 == 0 : 1`, in 0..4 and 0..2 (tests, 135, choice)
- `1 == a0 && 0 == a1`, both in 0..3 (tests, 16, branch of a select)
- `a1 < 16 || (64 * a0_d0 + a0_d1) / 64 == 0`, in 0..64, 0..48, 0..64 (tests, 4, choice)
- `a0_d1 < 3 || (8 * a0_d0 + a0_d1) % 8 + 1 == 0`, both in 0..8 (tests, 2, choice)
- `a87_d1 < 3 || (4 * a87_d0 + a87_d1) % 4 + 1 == 0`, in 0..4 and 0..10240 (ten programs, 1,233, choice)
- `_c62_d1 < 2 || 0 == (4 * _c62_d0 + _c62_d1) % 4 - 2`, in 0..4 and 0..10240 (ten programs, 267, choice)
- `_c0_d2 - 2 < 0 ? (40960 * _c0_d0 + 4 * _c0_d1 + _c0_d2) % 4 + 2 == 0 : 1` (ten programs, 8, choice)
- `a0_d1 < 4 || 0 == (6 * a0_d0 + a0_d1) % 6 - 4`, in 0..6 and 0..10240 (ten programs, 4, choice)
- `a0_d1 < 64 || 0 == (128 * a0_d0 + a0_d1) % 128 - 64`, in 0..128 and 0..8 (ten programs, 2, choice)

Level 3:

- `a0 + 2 == a1`, in 0..5 and 0..8 (tests, 652, comparison)
- `-a2 - a3 + 2 >= 0`, no range (tests, 5,818, polyhedron)
- `a0 + 2 == a2 && a1 < a0 + 2`, in 0..5, 0..8, 0..8 (tests, 489, tests joined)
- `a0 != a0' && 4 * (a0 / 4) + a0 == 4 * (a0' / 4) + a0'`, a0 in 0..64 (tests, 5, repeated work)
- `a0 != a0' && a0 == a0'`, a0 in 0..5120 (ten programs, 267, repeated work)
- `(a1 != a1' || a7 != a7') && 128 * (a1 / 384) + a7 + 2048 == 128 * (a1' / 384) + a7' + 2048 && ...` (ten programs,
  242, repeated work)
- `a6 != a6' && a6 / 16 == a6' / 16`, a6 in 0..5120 (ten programs, 192, repeated work)
- `(a0 != a0' || a1 != a1') && a1 + 72 * p1 + 36 == a1' + 72 * p1 + 36 && a1 == a1'` (ten programs, 4, repeated work)
- `a0 != a0' && a0 / 96 == a0' / 96 && a0 / 12 % 8 == a0' / 12 % 8 && a0 % 12 == a0' % 12`, a0 in 0..4608 (all programs,
  2, repeated work)
- `(a11 != a11' || a17 != a17') && a11 == a11' && a17 + 128 * p1 == a17' + 128 * p1`, a11 in 0..512 and under `p0 + 1`
  (all programs, 4, repeated work)

## The slowest ten

Of the ten programs, each as first computed. All are of program 128, of level 3 and repeated work, all are told to hold
at some and fail at others, and all hold choices one inside the other:

| s | trips told apart by | the arguments start with |
|---:|---|---|
| 11.63 | a0, a5, a6 | `a6`, `a6 < 72 ? a6 : 0`, `a5`, `(a6 < 72 ? a6 : 0) < 36 ? (a6 < 72 ? a6 : 0) : 0` |
| 10.67 | a2 | `a2 < 72 ? a2 : 0`, `(a2 < 72 ? a2 : 0) < 36 ? (a2 < 72 ? a2 : 0) : 0`, `... < 36 ? 0 : ... - 36` |
| 10.11 | a0 | the same of a0 |
| 10.04 | a4, a5 | the same of a5, then `a4` |
| 3.15 | a0, a1, a2 | the same of a2, then `a0 / 1152` |
| 3.07 | a0, a3, a4 | the same of a4, then `a3` |
| 3.06 | a0, a1, a2 | the same of a2, then `a0 / 1152` |
| 3.05 | a0, a3, a4 | the same of a4, with `a3` |
| 2.93 | a4, a5 | the same of a5 |
| 2.88 | a0, a1 | the same of a1 |

In the ten programs 37 questions take over 0.1 s each, 187.1 s together, and all hold choices.

Of all records the slowest two are choices of level 3 in programs 432 and 433, which were stopped, 13.3 s and 12.9 s: a
choice inside a choice over four and more coordinates (`(63 == a && b < 63 ? b : 0) < 62 ? ...`). The ninth is of level
1, 6.5 s: six choices one inside the other over one coordinate.

Of the tests:

| ms | level | question |
|---:|---|---|
| 181 | 3 | `minimum(38, (3 * a0 + 3 * a1 + 2 * a2) / 4 + 28 * a1 + 9 * a2 - 1) < minimum(40, ...) + 1`, as a branch |
| 181 | 3 | the same, as a comparison |
| 121 | 1 | `2 * a0 + a0 / 9 + a0 / 12 + 2 * a0 / 3 - 7 * (a0 / 3) - 2 * (a0 / 6) - (a0 / 3 + 3) % 4 + 1 < 0` |
| 95 | 1 | `7 * (a0 / 3) + 2 * (a0 / 6) + (a0 / 3 + 3) % 4 < 2 * a0 + 2 * a0 / 3 + a0 / 9 + a0 / 12 + 2` |
| 95 | 1 | the same, its sum in another order |
| 93 | 1 | the third, as a branch |
| 40 | 1 | `3 * ((a0 + 3) / 6) + (28 * a0 + 15 * (a0 / 3) + 12) / 32 + a0 % 3 - 2 * ((2 * a0 + 1) / 3) == 0` |
| 36 | 1 | `17 * ((2 * a0 + 2) / 3) + (5 * a0 + 2) / 6 - 12 * a0 - ... == 0` |
| 35 | 1 | `3 * a0 + (3 * a0 + 3 * (a0 / 3)) / 4 + 3 * (a0 / 3) / 4 + ... == 17 * (a0 / 3) + a0 / 6 - 10` |
| 14 | 3 | repeated work over a0, a2, a5 |

## The programs

The ten, of `rtx5090_sm120.json`:

| program | what | s of lowering | s of the decision |
|---:|---|---:|---:|
| 41 | a decoder layer of Qwen3-0.6B at one token: attention, RMS norms and an MLP | 7.3 | 0.3 |
| 42 | the same layer at 512 tokens | 19.3 | 1.6 |
| 79 | an RMS norm and an MLP with quantized weights | 3.2 | 0.1 |
| 97 | a layer norm and an MLP | 0.7 | under 0.1 |
| 99 | a layer with linear attention, a convolution and an MLP, at one token | 33.7 | 0.4 |
| 101 | such a layer at two tokens | 380.4 | 1.1 |
| 111 | the queries, keys and values with their norms, at a named count of tokens | 0.9 | under 0.1 |
| 120 | attention over a cache of a named length | 0.3 | under 0.1 |
| 125 | rotary positions and the write into the cache | 0.7 | 0.1 |
| 128 | attention of an image encoder with rotary positions | 195.7 | 190.7 |

Every program of the golden was then tried, 439 in all. 416 were lowered and 23 were not:

- 11 end with `UnfusableStmt: the body written out takes over 256 statements for each statement of the kernel`: 100,
  103, 156, 186, 196, 197, 198, 428, 429, 430, 431.
- 5 end with `ValueError: fusion cannot join the region of ...`: 104, 139, 157, 192, 437.
- 7 were stopped: 102 after ten minutes, 154, 155, 426, 427, 432 and 433 after one.

13 of the 16 that end with an error were tried on the tip without the record (not 429, 430 and 431); each ends with the
same error there.

## What to know of the numbers

- **The times are of a busy machine.** The load average of berserk was about 32, nearly all of it other work. Program
  128 took 195.7 s in the run and 113.0 s when run again, 107.6 s of it the decision. Its share stays; its seconds do
  not.
- **The record costs little.** The nine other programs take 446 s with the record and 447 s without it. Program 128
  takes 113.0 s with it and 114.2 s without it, in the two later runs.
- Programs 0 to 153 had ten minutes each, programs 154 to 438 one minute.
- Of a stopped program the questions up to that point are in "every program" of the report, and in no other set.
- One test run of the form tests has 72 failures, of the answer tests 7. The tip without the record fails the same
  tests.
- The crate tests, `make test` and `make lint` were not run.