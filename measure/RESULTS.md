# The rule that cuts cells into boxes, on the solver's real tables

Measured on 2026-12-26 on the tip `0aab54bfa` of `prototype/subroutine-three-steps`. `run.sh OUT_DIR` runs it all again
(97 seconds on the Mac, the build included). `report.txt` holds every count. A measuring branch: nothing here is for `main`.

**What was read.** The three form test files ask the solver 180,683 times, 3,678 distinct tables: 1,071 from the form
cases, 229 from `settles`, 2,505 from `answers` (a table may be in several). 147,471 of the solves ask whether one flat
sum is one number. The tests pass and fail as they do without the dump.

**The cut.** `cut.rs` agrees with the brute force (`peel.py`) on all 1,570 distinct sets of 2 to 24 cells, with its
limit of 3 edges, and on the 200 of them run with no limit. No limit is set in the measurement. Left out: 2 tables of
33.5 million points, and 9 sets of 16,384 cells or more that are no one box (the cap is 4,096). None was left out for a
symbolic range or an entry that is no integer.

## Classes

| | All | One place | Several places |
| --- | ---: | ---: | ---: |
| One box, the solver's is that box | 2,243 | 1,771 | 472 |
| One box, the solver's is bigger | 32 | 25 | 7 |
| One box, the solver has other parameters | 30 | 30 | 0 |
| No one box, the solver's box has as many cells as are read | 552 | 539 | 13 |
| No one box, the solver's box is bigger | 801 | 465 | 336 |
| No one box, the solver has no answer | 3 | 3 | 0 |
| One cell | 6 | 6 | 0 |
| Not listed or not cut | 11 | 11 | 0 |

## The places the rule makes subroutines of

165 tables of several places, 67 of them from the form cases. In brackets the form cases' count.

| The cut | One subroutine today | Some of the places | None |
| --- | ---: | ---: | ---: |
| One box | 64 (37) | 0 | 1 (0) |
| Boxes, each place in one box | 1 (1) | 6 (5) | 15 (7) |
| Boxes, a place in more than one | 21 (4) | 13 (7) | 44 (6) |

Of the 100 that are no one box, 39 split a place whose own cells are one box, and 36 are cut another way when the
arguments are listed the other way round.
