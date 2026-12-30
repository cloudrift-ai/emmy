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
