# A body written from the text of a symbolic key: a model

Throwaway programs behind `join-on-key/report.md`. Nothing here is part of the compiler, and no pull request carries it.

They run in one folder, beside `kernels.jsonl` (the stored kernels: `at`, `body`, `buffers`, `shapes`), `stored-texts.json` (the key's text
of each) and `formpairs.json` (the form cases' spellings in pairs). `run.py` names the key's program: `fpt` of the symbolic key's harness,
built against `31cad39b5`.

- `write.py`: the writer. It reads a text and nothing else.
- `try_.py`: write, take the key of what is written, compare. `loops.py` counts outcomes, `root.py` finds the first atoms that differ.
- `forms.py`: the form cases. `respelled.py`: stored kernels with a loop turned, shifted or cut (it reads the harness's `respell.py`).
- `cmpnest.py`: loops and rounds against the stored bodies and the old joining form. `oldn/main.rs` prints that form, built on `399c18741`.
- `small.py`: the smallest nests that are not the fewest loops. `un.py`: kernels with ends that stay apart.

The second stage, a search for the nest with the fewest trips, then loops, then operations:

- `least.py`: the search. `write.write(text, least.Least((0, 2, 1)))` writes the nest it finds. `cost.py` counts the three numbers of a body.
- `brute.py`: the search against a listing of every nest, on small random kernels.
- `meas2.py`, `sm2.py`: every stored kernel under three orders of the numbers, and the summary. `again.py` writes them once more.
- `bound.py`, `lb.py`: the least number of trips that the text alone gives, and how many nests reach it.
- `back.py`: the key of each written body against the key it came from. `nox.py`: the same with no rule for two loops changed over.
- `runboth.py`: the stored and the written body as one C++ program on the same random numbers.
- `lower.py`: lowers the golden's programs with a checkout of the compiler; `fresh.py` writes those kernels and compares.
- `cutkey3.py`: stored cut pieces looked for in their parent by the key of their value.

The objective now is the fewest loops, `least.Least((2,))`; recomputation is not counted:

- `fewest.py`, `fsum.py`: the search with one more choice, a sum put off to a loop it does not read. It counts, and writes no body yet.
- `again2.py`, `tab4.py`: every stored kernel with the fewest loops, and the summary. `pairs176.py`: the compiler session's pairs.

The third stage, against the key on the compiler's branch (`527995bab`), with recurrences:

- `trial-key.patch`: the trial changes to `crates/emmy-ir/src/fingerprint/`. Not for merging. One fingerprint test fails with it.
- `misses.py`: two spellings of each miss of the key. `newkey.py` asks a built `emmy_ir` for a key; `ALT` names its folder.
- `allk.py`, `rt.py`, `real.py`, `stay.py`: the keys of all kernels, the round trip, the guard under the real key, and writing again until the key stays.
- `shrink.py`: the smallest body that does not come back with its key. `df.py`: where two texts part.
- `run6.py`: both bodies on the same numbers, recurrences too. `table.py`: the loop tables. `cause.py`, `why.py`: fresh kernels with another key.

The scheduler's side, against the compiler's branch at `02b1dd3ca` built with the trial key:

- `best2.py`: of two bodies of a kernel, digits of an inner sum joined or not, the one with fewer loops.
- `side.py`: a stored and a written body through the lift and the cut: grid, schedules, cuts, and the least work a series of cuts reaches.
- `many.py`, `tabm.py`: the same for many kernels, with the golden's own pieces by key, and the summary. `lost.py`: the pieces that do not come out.
- `eq.py`: whether such a piece gives the same numbers as the golden's.

After the first report on the scheduler, against the compiler's tip `307a81d95`:

- `pick.py`, `pick.sh`: what a greedy compile picks for a stored or a written body, with an empty tune DB, and the rounds of its sums. After the compiler session's.
- `names.py`, `tabn.py`: which of the stored body's cuts the written body offers, by name; the rounds of both; whether `loops_shared` changes the written nest.
- `piece.py`: the pieces of a cut, and each written again from its own key.
- `sunk.py`: the writer with a sum put in a loop that it does not read, where that has fewer loops. `swapall.py`, `greedyall.py`, `cap.py`: counts of what each choice saves.
- `low.py`: the lowest values in which two texts differ. `more_misses.py`: the misses M, N and O.

The round trip on the compiler's own key, tip `4e56e75b8`, with no trial patch:

- `keys9.py`, `back9.py`, `tr9.py`, `see9.py`: the stored keys, which bodies have to be written again, those written, and the table.
- `gr9.py`, `ap.py`: kernels on which the search does not end, written by joining, or with no loop shared (`APART=1`).
- `anon.py`: the lowest values in which two texts differ, whatever the labels of their buffers. `tip_misses.py`, `pair685.txt`: the misses P, Q, R and the time T.

Which stored rows are still true for the written bodies, tip `c2f0ade26`:

- `bodies9.py`, `bodies1.py`: a written body for each stored kernel, under its own names; short loops written out, or kept.
- `true.py`, `true.sh`, `tsum.py`: each measured row replayed on both bodies, the rounds whole and in the Kernel IR, and the counts. `see.py`: one of them in full.

`rerun/` has the round trip, the loops, the runs on numbers and the true rows in one program, for any checkout and any golden. It replaces the scripts above for counting;
its `write.py` is the newest writer, with operations at f16 told from conversions.
