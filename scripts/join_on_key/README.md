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
