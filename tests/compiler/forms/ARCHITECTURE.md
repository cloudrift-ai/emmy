# The fusion and subroutine forms

The forms loop fusion and the rule for what is a subroutine must give, kept as data. A case is one computation: one or
more spellings of it in Loop IR, and the one form every spelling must give. `test_forms.py` replays every case file
under `cases/`. It reads no golden and needs no GPU, and the whole set runs in a few seconds.

This directory is kind-organized in the sense `tests/ARCHITECTURE.md` sanctions: a case spans the normal form of a Loop
IR body (the `emmy-ir` crate) and kernel fusion (the `loop/fusion` pass), and every case shares one runner.

## What earns a case

A decision about the form a kernel takes when its nests may share loops, or about which of its values are subroutines,
over which parameters and called where: the user's, or a form main gives that every rule of the form agrees with. The
rules every expected form follows:

- Fusion is maximal and the form the smallest: nests share every loop they may share. Work that sharing repeats is for
  a later cut to remove, never a reason not to share.
- One computation has one form, however it is written.
- Indices are affine where they can be: a loop read by a quotient or a remainder is cut into the loops of its digits.
- A value is a subroutine only where it is repeated work. Its parameters are the expressions it reads, over what its
  calls read between them.
- No size, cost or count decides a form, and no rule is for one shape.

A form nobody decided is not a case: it goes on the list of open questions of the work that meets it. A valid body
the normal form refuses, crashes on or leaves not final, with no decided form, is a case of
`tests/compiler/ir/stmt/implementation/test_normal_form_settles.py` instead. One case per decision; a second size of the
same kernel catches nothing the first does not.

## The case file

`cases/<name>.loop` is a few lines of prose, then sections. A section is a header line and the Loop IR under it:

```
# What the case holds, and the decision behind it.
# body
<a body: read as one kernel, it takes its normal form>
# kernels
<kernels: one per top-level statement, joined by kernel fusion>
# body, kernels xfail: <why the compiler does not give the form yet>
<one text read both ways>
# form
<the one form>
```

- `body` reads the text as one kernel and takes its normal form.
- `kernels` reads each top-level statement as a kernel of its own, in a graph where a buffer no kernel stores is an
  input and one no kernel loads is an output, and runs kernel fusion. It must give one kernel. A state that loads what
  it stores is no kernel of a graph, so its cases are `body` only.
- `form` is the last section, and there is one. Its own node holds it final: read again from its text, and written out
  and formed again, it is itself.

Every other section is one test node per level, which holds its form equal to the case's form and final. The
comparison is the text of the normal form, which names every loop and value by its place; a subroutine, named by its
content, is named by its place too.

## The marks

A header that ends in `xfail: <reason>` is a strict expected failure: the node must fail, and a node that passes fails
the run. The reason is one line that says what the compiler does instead.

- **Never add a mark to make a red node green.** A node with no mark that fails is a regression: fix the compiler.
- **A marked node that passes loses its mark in the PR that made it pass.** The run fails until it does, so no fix
  lands without the case saying so.
- The open cases are `grep -l xfail cases/`; the work is done when that prints nothing.

The form of a marked case was written by hand. The structure its prose states is the decision and does not change. The
order of statements that do not depend on each other, and the names, follow the canonical order: the PR that removes
the mark may correct those to what the compiler writes, and says so.

## Beside this set

The crate keeps a unit test beside each step of the normal form (the merge of sibling nests, the cut into digits, the
merge of copies, the making of one value a subroutine): those read one step, or a result the form does not show, not
the whole form. A PR that deletes such a step moves the forms its tests held that are decisions into this set.
`tests/compiler/passes/test_maximal_fusion.py` guards the fusion invariant, and `test_one_form_per_computation.py`
holds spellings of one computation in PyTorch to one kernel and to the right answer; neither starts from Loop IR.

**What this set does not see.** Neither this set, the comparison set (`tests/compiler/numbering/`) nor the crate's
tests run the cut pass, and the cut pass pins its decisions to subroutines by name: a cut is recorded at a seam that is a
call. A change to which values are subroutines can turn a pinned cut into one no longer taken, or re-spell its key,
while every case here holds. Such a change runs the pass tests (`tests/compiler/passes/`) and the realization corpus
(`tests/compiler/realization/`, with `make test-corpus-regen` where only the stored derived halves are stale) before it
lands.
