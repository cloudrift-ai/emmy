# The counts again, on any checkout of the compiler and any golden

    PY=<a python with emmy's requirements> bash rerun.sh CHECKOUT GOLDEN FOLDER          # again and again, until it says `done`
    PY=... bash rerun.sh CHECKOUT GOLDEN FOLDER report                                   # the counts, at any time

`CHECKOUT` holds a built `emmy/`, with both extensions in it. `GOLDEN` is a golden that this checkout reads. `FOLDER` keeps the results; copy `known.jsonl` into it
first, and only kernels whose key text is new are searched for a body again. A call works for `FOR` seconds (100) with `JOBS` workers (4). It needs `clang++`.

1. **Round trip:** the key of each stored kernel, a body written from it, the key of that body. Also which stored kernels share a key.
2. **Loops** of the written body against the stored one.
3. **Numbers:** both bodies on the same random inputs, f32 as doubles and every narrower type rounded. One key and other numbers is a wrong join, or a fault of this runner: it was
   the runner each time so far, so read the two bodies, and `types.rs` for the type of a line that states none, before reporting one. Sizes are made smaller first; `no verdict`
   means that this broke the indexes, or that it was too slow.
4. **Rows:** for how many measured rows the written body does the fold rounds of the stored one, whole and under the row's schedule.

`ONLY=numbers` or `ONLY=rows` runs one of the two slow steps alone.

**The kernels that `numbers` leaves with no verdict:** `python finer.py CHECKOUT GOLDEN FOLDER 292 1625 ...` runs them with sizes chosen by hand and appends to `FOLDER/finer.jsonl`.

- `MAP='[{"5120":160,"640":20}]'` makes these numbers smaller, `{"unit":64}` divides every multiple of 64, and `{"count":64}` keeps 64 where it is a range or a shape. `{}` is full size.
- `CELLS=6` compares fewer cells, which lets most kernels run at full size. `CAP` is the limit of one run and `CC` that of one compile, in seconds.
- Only a run at full size can say that two bodies differ. Of 40 kernels that had no verdict or differed when made smaller, not one differed in the end: a number like `2048.0`, or 64 as a count and as half a
  stride, had been changed in one place alone.
- `finer.dce4ba5a8.jsonl` holds what was run on that tip, with the sizes that worked.

**A kernel whose key does not come back:** `python why.py CHECKOUT FOLDER 1634 ...` writes it again and prints the innermost lines of the two texts that differ.

**The lost matches of the key that are known:** `python lost.py CHECKOUT`, each as two small bodies; SAME says that it is mended.

**After a change to `write.py`:** `python again.py CHECKOUT FOLDER SECONDS PART OF` writes a part of the kernels again with no known body, and names those whose key comes back no more.

`"ranges":1` in a `MAP` shortens only loops and what is stored, and leaves the loaded buffers whole. `OPT=-O0` compiles the largest bodies.
