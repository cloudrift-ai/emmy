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

Part 6 of the report reads the tip `eff8e9e57` in a checkout of its own, with that tip's key in `tk/` (`TK` names the binary,
built against `../tip` as seen from `tk/`):

- `near.py`, `nine.py`, `sel.py`, `two.py`: small pairs put to the key. `alone.py`, `share.py` (with `stored.py`): each fold in
  a loop of its own. `oldpairs.py`: the pairs in the old joining form. `pairfused.py`: what fusion makes of the first pair.
- `low.py`, `refuse.py`: every stored program as far as fusion, and its keys. `lift.py`, `liftsum.py`, `boxes.py`: the bodies the
  Tile lift derives, against fusion's. `apart.py`, `final.py`: the same with every loop under a name of its own.
- `extents.py`, `kir.py`, `wrongval.py`: two loops of one name and two extents, down to Kernel IR and to values on the CPU.

Is the wrong extent on a tree (`main`, or the prototype before and after `ca619ed73`): `entry.py` reads the body the lift is
handed and looks for one loop name with two extents, the check that sees the fault. `renamed.py` names the loops apart ahead
of the lift and lists the kernels that change. `onmain.py`, `dims.py` and `cmp3.py` count stored cells and loop lengths, and
miss the fault in some or all of the known cases. `cells.py` counts the cells the small graph's Kernel IR stores.
