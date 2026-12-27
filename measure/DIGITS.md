# Each coordinate split into its digits

How much of what the normalizer asks is a whole-number sum once each coordinate is written in the digits its quotients
and remainders need? Three kinds of expression are counted:

- the arguments of the repeated-work questions,
- the sides of the comparisons in every other question of the decision procedure (`presburger::decided`),
- the entries of the tables the solver is asked.

Measured on the prototype's tip `ea5fba3f5`, on berserk. `digits_report.txt` holds every table and more examples. To run
it again: `RECORD_ONLY=1 measure/questions.sh OUT_DIR PYTHON [JOBS]`, then `measure/digits.sh OUT_DIR PYTHON [JOBS]`.
Both records are behind environment variables, `EMMY_QUESTIONS_DUMP` and `EMMY_SOLVER_DUMP`, off by default.

## In short

Shares are of the distinct expressions but where it says calls or time.

|  | expressions | a sum before | class 1 after | of the calls | of the time | class 3 | classes 2, 4, 5, 6 | class 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| arguments of repeated work, the three tests | 1,355 | 32.2% | 63.0% | 91.6% | 76.6% | 6.6% | 30.4% | 0.0% |
| arguments of repeated work, 414 programs | 3,715 | 17.8% | 90.6% | 97.8% | 95.7% | 9.3% | 0.1% | 0.0% |
| arguments of repeated work, 127 and 128 | 315 | 25.7% | 73.3% | 54.3% | 24.2% | 26.7% | 0.0% | 0.0% |
| sides of comparisons outside repeated work, the three tests | 2,999 | 20.8% | 30.0% | 77.7% | 46.6% | 1.0% | 53.9% | 15.1% |
| sides of comparisons outside repeated work, 414 programs | 1,455 | 36.6% | 49.3% | 59.8% | 70.3% | 7.9% | 4.4% | 38.4% |
| sides of comparisons outside repeated work, 127 and 128 | 249 | 19.7% | 24.5% | 39.6% | 40.6% | 10.8% | 0.0% | 64.7% |
| entries of the solver's tables, the three tests | 1,248 | 38.6% | 66.3% | 97.6% | - | 6.7% | 26.9% | 0.0% |
| entries of the solver's tables, 414 programs | 3,833 | 23.4% | 90.1% | 99.2% | - | 9.8% | 0.2% | 0.0% |
| entries of the solver's tables, 127 and 128 | 338 | 31.4% | 75.7% | 87.1% | - | 24.3% | 0.0% | 0.0% |

- **On the real programs the split makes nearly all arguments and table entries whole-number sums**: 91% and 90% of the
  expressions of the 414 programs, where 18% and 23% are before it, and 98% and 99% of the calls.
- **The rest of those is one class, a threshold in one coordinate**: 346 of 350 arguments and 374 of 380 entries. The
  typical one is `a < 64 ? a : 0`.
- **The sides of the other comparisons are less so**: 49% of the expressions, 70% of the time. Most of the rest, 559 of
  738, is outside, and 507 of those are a sum but for a name or a cast with no range.
- **Programs 127 and 128 differ**: the threshold holds 76% of the time of repeated work and 50% of the time of the
  other comparisons.
- **The tests differ too**: their rest is spread. A short last block is the largest class in it, and no class is most
  of it.
- **The split never turned a sum into something that is no sum.** It made few expressions longer.

## What was done

**The split**

1. A coordinate `x` in `low..high` is written as `low` and a coordinate from 0. A parameter is treated as a coordinate.
2. All expressions read together share one split: the arguments of one question, the sides of one question, or the
   entries at one place of a table.
3. The expressions are made simple first. A multiple of the divisor goes out of a quotient, and so does a part that is
   smaller than the multiple of all the rest.
4. A quotient or a remainder by `d` of `times * x + number` gives the divisor `d / gcd(times, d)`. A divisor as large as
   the range, or larger, needs no split.
5. The divisors that nest are the chain. Where not all do, the longest chain is taken, then the one read most often.
6. A divisor that does not divide the range is left out of the chain. So is every divisor of a coordinate whose range is
   a size that is a name.
7. Every expression is written in the digits and made simple, and this is done again while a new divisor is met.
8. A part that reads one digit and is a line of it over its whole range, up to 4,096 numbers, is replaced by the line.
   This is how `(255 * x + 255) % 256` becomes `-x + 255`.

`a0.256` is the digit of `a0` that counts blocks of 256, and `a0.1` the last digit.

**The classes.** An expression has the highest class of its parts. Where the brief left a choice:

- Class 2 holds a function of one coordinate that is no line, where no split was needed or the split is done. It may
  read more than one digit of it.
- A range is itself held to the classes where it follows another coordinate, but is not counted as an expression.
- A test inside a choice is opened, so a comparison of two sums of one coordinate is class 3 and of two is class 6.
- A test the decision is asked is opened into its comparisons, and each side is one expression. A side that is a number
  is not counted.
- The class of an expression can depend on what it is read with, since the split is shared. At most four expressions of
  a set are met in two classes, and those count once in each.

**The count.** An expression is the same as another where they and their ranges are the same after the names are
numbered in the order they are read. A coordinate that no expression reads is dropped. So there are fewer questions here
than in `REPEATS.md`: 9,719 for the 414 programs and not 15,024. The time of a question is shared equally by its
expressions. A table has no time of the decision.

## The arguments of repeated work

| class | the three tests: expressions | the three tests: share | the three tests: of the calls | the three tests: of the time | 414 programs: expressions | 414 programs: share | 414 programs: of the calls | 414 programs: of the time | 127 and 128: expressions | 127 and 128: share | 127 and 128: of the calls | 127 and 128: of the time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, a whole-number sum | 853 | 63.0% | 91.6% | 76.6% | 3,365 | 90.6% | 97.8% | 95.7% | 231 | 73.3% | 54.3% | 24.2% |
| 2, no line, of trailing digits | 25 | 1.8% | 0.2% | 0.3% | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 3, a threshold in one coordinate | 90 | 6.6% | 2.4% | 6.1% | 346 | 9.3% | 2.2% | 4.3% | 84 | 26.7% | 45.7% | 75.8% |
| 4, a short last block | 197 | 14.5% | 2.5% | 3.2% | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 5, divisors that do not nest | 36 | 2.7% | 0.7% | 0.4% | 2 | 0.1% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 6, mixes two coordinates | 154 | 11.4% | 2.5% | 13.3% | 2 | 0.1% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 7, outside | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |

## The sides of comparisons outside repeated work

| class | the three tests: expressions | the three tests: share | the three tests: of the calls | the three tests: of the time | 414 programs: expressions | 414 programs: share | 414 programs: of the calls | 414 programs: of the time | 127 and 128: expressions | 127 and 128: share | 127 and 128: of the calls | 127 and 128: of the time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, a whole-number sum | 901 | 30.0% | 77.7% | 46.6% | 717 | 49.3% | 59.8% | 70.3% | 61 | 24.5% | 39.6% | 40.6% |
| 2, no line, of trailing digits | 283 | 9.4% | 1.3% | 4.8% | 56 | 3.8% | 0.0% | 0.8% | 0 | 0.0% | 0.0% | 0.0% |
| 3, a threshold in one coordinate | 29 | 1.0% | 1.7% | 0.5% | 115 | 7.9% | 6.6% | 16.6% | 27 | 10.8% | 48.2% | 50.4% |
| 4, a short last block | 808 | 26.9% | 2.8% | 27.7% | 8 | 0.5% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 5, divisors that do not nest | 122 | 4.1% | 0.4% | 6.0% | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 6, mixes two coordinates | 403 | 13.4% | 1.5% | 9.9% | 0 | 0.0% | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0.0% |
| 7, outside | 453 | 15.1% | 14.6% | 4.5% | 559 | 38.4% | 33.6% | 12.2% | 161 | 64.7% | 12.2% | 9.0% |

**Class 7** is a name with no range, or a cast or another expression the decision does not look into. Most of it is
such a name alone or added to a sum. With those counted as sums:

|  | class 7 | sums but for such a name | class 1 and these, of the expressions | of the calls | of the time |
|---|---:|---:|---:|---:|---:|
| the three tests | 453 | 167 | 35.6% | 90.7% | 50.6% |
| 414 programs | 559 | 507 | 84.1% | 92.0% | 82.0% |
| 127 and 128 | 161 | 155 | 86.7% | 47.6% | 46.5% |

## The entries of the solver's tables

| class | the three tests: expressions | the three tests: share | the three tests: of the calls | 414 programs: expressions | 414 programs: share | 414 programs: of the calls | 127 and 128: expressions | 127 and 128: share | 127 and 128: of the calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, a whole-number sum | 828 | 66.3% | 97.6% | 3,453 | 90.1% | 99.2% | 256 | 75.7% | 87.1% |
| 2, no line, of trailing digits | 26 | 2.1% | 0.2% | 0 | 0.0% | 0.0% | 0 | 0.0% | 0.0% |
| 3, a threshold in one coordinate | 84 | 6.7% | 0.8% | 374 | 9.8% | 0.8% | 82 | 24.3% | 12.9% |
| 4, a short last block | 185 | 14.8% | 0.7% | 0 | 0.0% | 0.0% | 0 | 0.0% | 0.0% |
| 5, divisors that do not nest | 34 | 2.7% | 0.1% | 2 | 0.1% | 0.0% | 0 | 0.0% | 0.0% |
| 6, mixes two coordinates | 91 | 7.3% | 0.6% | 4 | 0.1% | 0.0% | 0 | 0.0% | 0.0% |
| 7, outside | 0 | 0.0% | 0.0% | 0 | 0.0% | 0.0% | 0 | 0.0% | 0.0% |

## Whole questions

A question counts where every expression in it is in class 1. Where a range follows another coordinate, the bound of
that range was held to the classes too, and it is in class 1 in every such question. Questions of numbers alone are not
in these tables.

The arguments of repeated work:

|  | questions | sums before the split | all in class 1 | share | of them, with a range that follows another | more with class 2 | share, classes 1 and 2 | class 1, of the calls | class 1, of the time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the three tests | 2,156 | 727 | 1,380 | 64.0% | 110 | 27 | 65.3% | 86.9% | 42.5% |
| 414 programs | 9,719 | 3,025 | 9,096 | 93.6% | 225 | 0 | 93.6% | 97.6% | 92.5% |
| 127 and 128 | 325 | 112 | 218 | 67.1% | 0 | 0 | 67.1% | 62.8% | 11.8% |

The sides of comparisons outside repeated work:

|  | questions | sums before the split | all in class 1 | share | of them, with a range that follows another | more with class 2 | share, classes 1 and 2 | class 1, of the calls | class 1, of the time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the three tests | 7,908 | 2,587 | 3,537 | 44.7% | 199 | 341 | 49.0% | 75.2% | 42.3% |
| 414 programs | 3,741 | 1,342 | 2,381 | 63.6% | 0 | 56 | 65.1% | 59.7% | 70.3% |
| 127 and 128 | 542 | 147 | 223 | 41.1% | 0 | 0 | 41.1% | 46.8% | 40.6% |

The solver's tables, a whole table as one question and each time it is asked as a call:

|  | questions | sums before the split | all in class 1 | share | of them, with a range that follows another | more with class 2 | share, classes 1 and 2 | class 1, of the calls | class 1, of the time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the three tests | 2,250 | 1,041 | 1,586 | 70.5% | 40 | 34 | 72.0% | 97.5% | - |
| 414 programs | 7,213 | 2,349 | 6,544 | 90.7% | 674 | 0 | 90.7% | 99.3% | - |
| 127 and 128 | 619 | 301 | 457 | 73.8% | 0 | 0 | 73.8% | 99.2% | - |

## The coordinates

Once for each set of expressions that is read together.

|  | coordinates | split | share | 2 digits | 3 | 4 | 5 | a divisor does not fit | divisors do not nest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| arguments of repeated work, the three tests | 3,709 | 1,186 | 32.0% | 1,031 | 135 | 20 | 0 | 332 | 77 |
| arguments of repeated work, 414 programs | 24,122 | 7,850 | 32.5% | 5,538 | 2,012 | 292 | 8 | 0 | 9 |
| arguments of repeated work, 127 and 128 | 742 | 168 | 22.6% | 8 | 156 | 4 | 0 | 0 | 0 |
| sides of comparisons outside repeated work, the three tests | 11,956 | 2,105 | 17.6% | 1,962 | 143 | 0 | 0 | 2,208 | 307 |
| sides of comparisons outside repeated work, 414 programs | 3,567 | 1,215 | 34.1% | 982 | 233 | 0 | 0 | 8 | 0 |
| sides of comparisons outside repeated work, 127 and 128 | 349 | 76 | 21.8% | 76 | 0 | 0 | 0 | 0 | 0 |
| entries of the solver's tables, the three tests | 3,056 | 907 | 29.7% | 786 | 101 | 20 | 0 | 251 | 59 |
| entries of the solver's tables, 414 programs | 14,457 | 4,860 | 33.6% | 3,367 | 1,359 | 124 | 10 | 0 | 1 |
| entries of the solver's tables, 127 and 128 | 1,443 | 200 | 13.9% | 8 | 188 | 4 | 0 | 0 | 0 |

No coordinate was split into more than five digits. On the 414 programs a split did not fit 8 times, all of them
`(255 * a + 255) % 256` over 384 numbers, a block and a half. On the tests it did not fit 2,791 times. No divisor was
met of a coordinate whose range is a size that is a name.

## Did the split make an expression worse?

By the number of parts written in it:

|  | a sum, longer | a sum, as long | no sum, shorter | no sum, as long | no sum, longer | a sum, and none after |
|---|---:|---:|---:|---:|---:|---:|
| arguments of repeated work, the three tests | 19 | 417 | 658 | 237 | 24 | 0 |
| arguments of repeated work, 414 programs | 65 | 595 | 2,923 | 127 | 5 | 0 |
| arguments of repeated work, 127 and 128 | 2 | 79 | 190 | 44 | 0 | 0 |
| sides of comparisons outside repeated work, the three tests | 37 | 587 | 719 | 1,569 | 87 | 0 |
| sides of comparisons outside repeated work, 414 programs | 1 | 532 | 242 | 680 | 0 | 0 |
| sides of comparisons outside repeated work, 127 and 128 | 0 | 49 | 12 | 188 | 0 | 0 |
| entries of the solver's tables, the three tests | 12 | 470 | 554 | 192 | 20 | 0 |
| entries of the solver's tables, 414 programs | 22 | 876 | 2,805 | 129 | 1 | 0 |
| entries of the solver's tables, 127 and 128 | 0 | 106 | 200 | 32 | 0 | 0 |

- No sum became something that is no sum.
- A sum gets longer where another expression read with it needs the digits: `a2` becomes
  `6144 * a2.6144 + 2048 * a2.2048 + 128 * a2.128 + a2.1`. This is the longest growth on real programs, by three parts.
  Over the three kinds it happened to 88 sums of the 414 programs, and to 2 of programs 127 and 128.
- An expression that was no sum can get longer where the divisors do not nest or do not fit: `a0 / 2` beside a
  divisor of 3 becomes `(3 * a0.3 + a0.1) / 2`.

## Checks

- Each rewritten expression was compared with the one it came from, at 24 points of the ranges, both ends included:
  2,062,392 values, and none differs. Class 7 is not in this check.
- 24 points are a sample and no proof.
- The form tests have 72 failures and the answer tests 8, the 80 the commit of the tip states.

## What was not run, and what to know

- 23 of the golden's 439 programs did not lower and are in no count. `REPEATS.md` names them.
- The questions the decision is asked about polyhedra are not counted. They are sums already. They take 80 ms of the
  tests, 106 ms of the 414 programs and 241 ms of programs 127 and 128.
- The tables were recorded in a second run of the same programs, on the same build but for the record.
- `make test`, `make lint` and the crate's tests were not run.

## Typical expressions

Up to five for each class, before and after, from the 414 programs first and then from the tests. `<$a0>` is a name with
no range, `<@v358>` a cast or another expression that is not read, with the name in it.

**Class 1, a whole-number sum**

- an argument, 414 programs, 45,874 calls: `(a0 / 512)` (a0 in 0..262144) becomes `a0.512`
- a side, 414 programs, 39,331 calls: `((4 * a1 + a0) % 4) + 1` (a0 in 0..4; a1 in 0..10240) becomes `a0 + 1`
- a side, 414 programs, 36,738 calls: `(a0 % 128)` (a0 in 0..1024) becomes `a0.1`
- an argument, 414 programs, 15,953 calls: `128 * (a0 / 128) + a1 + 64` (a0 in 0..2048; a1 in 0..64) becomes `128 *
  a0.128 + a1 + 64`
- an entry, 414 programs, 15,561 calls: `128 * (a1 / 128)` (a1 in 0..2048) becomes `128 * a1.128`

**Class 2, no line, of trailing digits**

- a side, 414 programs, 156 calls: `((255 * a0 + 255) % 256)` (a0 in 1248..1296) becomes `((255 * a0 + 31) % 256)`
- a side, the three tests, 581 calls: `((3 * a0) / 4)` (a0 in 0..3) stays
- a side, the three tests, 340 calls: `((2 * a0) / 3) + a0` (a0 in 0..15) becomes `5 * a0.3 + ((2 * a0.1) / 3) + a0.1`
- a side, the three tests, 216 calls: `2 * ((2 * a0 + 1) / 3)` (a0 in 0..3) stays
- a side, the three tests, 192 calls: `2 * a0 + ((2 * a1) / 3)` (a0 in 0..5; a1 in 0..3) stays

**Class 3, a threshold in one coordinate**

- a side, 414 programs, 29,851 calls: `(a0 < 64 ? a0 : 0)` (a0 in 0..256) stays
- a side, 414 programs, 8,992 calls: `(a0 < 64 ? a0 : 0) - 32` (a0 in 0..256) stays
- an entry, 414 programs, 7,334 calls: `(a0 < 3 ? a0 + 1 : 0)` (a0 in 0..4) stays
- a side, 414 programs, 6,440 calls: `((a0 % 256) < 64 ? (a0 % 256) : 0)` (a0 in 0..1024) becomes `(a0.1 < 64 ? a0.1 :
  0)`
- an entry, 414 programs, 4,163 calls: `((a0 % 4) < 3 ? (a0 % 4) + 1 : 0)` (a0 in 0..256) becomes `(a0.1 < 3 ? a0.1 +
  1 : 0)`

**Class 4, a short last block**

- a side, 414 programs, 24 calls: `((255 * a0 + 255) % 256)` (a0 in 768..1152) stays
- a side, the three tests, 1,297 calls: `((a0 + 1) % 2)` (a0 in 0..3) stays
- a side, the three tests, 732 calls: `(a0 / 2) + 1` (a0 in 0..3) stays
- an entry, the three tests, 396 calls: `(a0 / 8)` (a0 in 0..31) stays
- a side, the three tests, 272 calls: `(a0 / 2) + a0` (a0 in 0..15) becomes `3 * a0.3 + ((3 * a0.3 + a0.1) / 2) +
  a0.1`

**Class 5, divisors that do not nest**

- an argument, 414 programs, 17 calls: `(a0 / 4608)` (a0 in 0..18432) becomes `((24 * a0.6144 + a0.256) / 18)`
- an argument, 414 programs, 11 calls: `((a0 / 1536) % 3)` (a0 in 0..18432) becomes `((4 * a0.6144 + a0.1536) % 3)`
- a side, the three tests, 56 calls: `((a0 + 1) / 2) + 1` (a0 in 0..5) stays
- a side, the three tests, 51 calls: `((3 * (a0 / 3) + ((a0 + 3) / 4)) % 4)` (a0 in 0..15) stays
- a side, the three tests, 51 calls: `((3 * a0) % 4) + (a0 % 3)` (a0 in 0..15) stays

**Class 6, mixes two coordinates**

- an argument, 414 programs, 6 calls: `1536 * ((3 * a0 + a1) % 4) + 256 * a3 + a2` (a0 in 0..4; a1 in 0..3; a2 in
  0..256; a3 in 0..6) stays
- an entry, 414 programs, 4 calls: `((3 * a2 + a0) / 4)` (a0 in 0..3; a2 in 0..4) stays
- a side, the three tests, 292 calls: `max(1, 2 * a0 + a1)` (a0 in 0..2; a1 in 0..2) stays
- a side, the three tests, 224 calls: `((a0 + a1) % 2)` (a0 in 0..2; a1 in 1..3) becomes `((a0 + a1 + 1) % 2)`
- a side, the three tests, 192 calls: `min(0, 2 * a1 + a0 - 2)` (a0 in 0..2; a1 in 0..2) stays

**Class 7, outside**

- a side, 414 programs, 75,108 calls: `<@v358>` stays
- a side, 414 programs, 48,601 calls: `<$a0>` stays
- a side, 414 programs, 40,992 calls: `<@v358> + 256` stays
- a side, 414 programs, 35,337 calls: `<@in0>` stays
- a side, 414 programs, 18,888 calls: `<@in0> + 256` stays
