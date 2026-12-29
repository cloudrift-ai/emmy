# Fusion audit harness

Throwaway programs behind the audit of loop fusion as the canonical form of a kernel's loop nest. Nothing here is part
of the compiler, and no pull request carries it.

Three things are needed, each in a folder of its own beside this one: a checkout of `803d0704f` (the branch), one of
`399c18741` (the last commit that joins nests in the normal form), and the free-trip key, `9612cb1b9` with `turn.diff`
applied, in `../key` as seen from `fpt/`. Every script runs in the root of a checkout with that checkout and this folder
on `PYTHONPATH`, and with `EMMY_GOLDEN_FILE=` set and empty.

- `keys.py` asks the key's program (`fpt`), `nestsig.py` reads a nest off a text, `respell.py` holds the respellings.
- `formtexts.py`, `forms.py`: the form cases. `gen.py`, `norm.py`, `resp.py`, `sample.py`, `combined.py`: the
  respellings of stored kernels. `overlap.py`: what each reading ahead of the key recovers.
- `order.py`, `ordsum.py`: stored programs fused in shuffled orders. `pre.py`, `presum.py`: one kernel respelled ahead
  of fusion. `pairs.py`: nests of one kernel that share no loop.
- `abl.py`: a copy of the old normal form with steps switched off by `ABL`; `ablsum.py`, `ablforms.py`, `samekey.py`.
- `wrong.py`, `mutate.py`, `zero2.py`: attempts to give one key to two computations. `faults.py`: the known faults.
