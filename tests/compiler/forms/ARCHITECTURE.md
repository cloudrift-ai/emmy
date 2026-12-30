# Normalization, the key and fusion, held as data

The tests of what a Loop IR body is written as, of the key that says two kernels are one, and of kernel fusion, kept as
data wherever they can be. **One computation has one key. It need not have one body:** the owner decided on 2026-12-28
that no particular body is required. What a body owes is its values, that forming it again gives itself, and that every
load stands behind its store. This directory is kind-organized in the sense `tests/ARCHITECTURE.md` sanctions: its tests
span normalization and the key (the `emmy-ir` crate) and kernel fusion (the `loop/fusion` pass). It holds six sets of
case files and the gates over stored programs:

| Set | Runner | What a case holds |
|---|---|---|
| `cases/` | `test_forms.py` | a computation that was decided: its spellings, which have one key, and the form decided for it |
| `settles/` | `test_settles.py` | a valid body with no decided form: it is formed, the form is final, and it stores what the body stores |
| `answers/` | `test_answers.py` | kernels written to break a rule of the form: each stores what it says, in a final form |
| `identity/` | the crate test `cases.rs` | kernels and which of them are one: one key in every spelling, another for another kernel |
| `optimized/` | the crate test `cases.rs` | a Kernel IR body and what the optimizing steps leave of it |
| `expressions/` | the crate test `cases.rs` | tables of expressions: what each simplifies to, its range, and what may not be read into it |

None reads a golden or needs a GPU, and each set runs in seconds. The last three are replayed by
`crates/emmy-ir/tests/cases.rs` (`cargo test -p emmy-ir --test cases`), which needs no Python. Most of this file is
about `cases/`; the other sets have a section each below. One more test holds no case: it asks that kernels are told to
be one where they compute the same thing, and only there ("One table, one computation").

## The forms

A case is one computation: one or more spellings of it in Loop IR, and the form decided for it. `test_forms.py` replays
every case file under `cases/`, and asks of each spelling:

- **It is the computation.** What is written has the key of the case's form, and stores what the form stores. A body
  written from one kernel stores what that kernel stores.
- **Its text is the form, and final,** unless the node is on the list `texts_not_the_form.txt`. The list holds the
  spellings that are written as another body than the form, which is no fault. A node whose text becomes the form comes
  off the list in the change that made it so, and the run fails until it does. No node is added to make a red one green.

## What earns a case

A decision about which computations are one, and the form the case writes them in: the user's, or a form that every rule
below agrees with. That is any layer of the form. Which nests share loops, which values are subroutines, over which
parameters and called where; and under those, what is one operation (a sum's region, a sign, an operation on its neutral
value), what a name binds, where a value stands, and what the reader of an accumulator reads. Every form of a case
follows these rules. They say how the form is written; no compiled body is held to them:

- Fusion is maximal and the form the smallest: nests share every loop they may share. Work that sharing repeats is for
  a later cut to remove, never a reason not to share.
- One computation has one form, however it is written.
- A nest of free loops is one loop: a read of one of its loops alone is a quotient or a remainder of it.
- A value is a subroutine only where it is repeated work. Its parameters are chosen among the expressions it reads and
  their digits: the set whose box holds the fewest cells.
- No size, cost or count decides a form, and no rule is for one shape.

A form nobody decided is not a case: it goes on the list of open questions of the work that meets it. A valid body
normalization refuses, crashes on or leaves not final, with no decided form, is a case of the settles set instead
(below). One case per decision; a second size of the same kernel catches nothing the first does not. A test that holds
several forms is a case for each.

## The case file

`cases/<name>.loop` is a few lines of prose, then sections. A section is a header line and the Loop IR under it:

```
# What the case holds, and the decision behind it.
# body
<a body: read as one kernel, it is normalized>
# kernels
<kernels: one per top-level statement, joined by kernel fusion>
# body, kernels xfail: <why the compiler does not give the form yet>
<one text read both ways>
# form
<the form decided for the computation>
```

- `body` reads the text as one kernel and normalizes it.
- `kernels` reads each top-level statement as a kernel of its own, in a graph where a buffer no kernel stores is an
  input and one no kernel loads is an output, and runs kernel fusion. It must give one kernel. A state that loads what
  it stores is no kernel of a graph, so its cases are `body` only.
- `form` is the last section, and there is one. Its own node asks the same of the form itself.

Every other section is one test node per level. Where texts are compared, a subroutine, named by its content, is named
by its place.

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

## The bodies that must settle

`settles/` holds bodies normalization was seen to refuse, crash on or leave not final, and whose form nobody has
decided. A case is a few lines of prose, then `# body` and one body. `test_settles.py` holds what normalization owes any
valid body: it is formed without an error, formed again it is itself, and run on the host it stores what the body as
written stores. A case walks each loop inside its extent and reads no buffer below 0, since the host runner reads memory
as it is given. The marks follow the rule above.

## The kernels held to their values

`answers/` holds kernels written to break a rule of the normalization that came before this one, and kernels a random
search found it wrong on. A file is one family: prose that says what the family attacks, then one kernel under each
`# kernel` header. `test_answers.py` runs each kernel as given and normalized over made-up buffers, with the interpreter
in `kernels.py`: the form stores what the kernel stores, reads no buffer outside what the kernel reads, and is final.
The same module makes random small kernels from a seed and holds them to the same.

## The kernels that are one, and the kernels that are not

A file of `identity/` is one family. `# kernel` starts a group and names a kernel; under it, each `# same` is a spelling
with the kernel's key, and each `# apart` is another kernel, with a key of its own. A Kernel IR body has no key and is
told by its exact identity, the text as it is written. A name nothing binds is part of a kernel, so a case binds every
name it does not mean to be one.

No case is needed for names or for the order of statements: `cases.rs` takes every body and form of `cases/`,
`settles/` and `answers/`, and every kernel of `identity/`, moves its statements where nothing waits, renames all it
binds, and asks for the same key, and that what the writer makes of each order stores what the kernel stores. The writer
may write two orders as two bodies. A kernel that the key or the writer refuses is a known gap, listed in `cases.rs` with
its cause and held strictly: one that is no longer refused fails until it leaves the list.

## The Kernel IR bodies

A file of `optimized/` is one family: under each `# given` a Kernel IR body, and under the `# optimized` behind it what
the optimizing steps (`optimize_body`) leave. A body they leave as it is stands once, under `# given, optimized`. The
optimized body, optimized again, is itself. A value nothing reads is dropped, so a case stores what it is about.

## The tables of expressions

A file of `expressions/` is blocks of rows. A block starts with what its names are: `with i in 0..8, a0 in 0..seq_len, k
loaded`, or `with no range`. A row is one claim:

| Row | What it holds |
|---|---|
| `E -> F` | `E` simplifies to `F`, by its text |
| `E ~ F`, `E !~ F` | the two simplify to one expression, or to two |
| `value` or `index` ahead of either | the same, read as a value or as an index |
| `range E -> lo..end`, `exact E -> lo..end` | the range the simplifier takes from the ranges, and the one it proves; `none` where it takes none |
| `test E -> F` | `E` as the test of an `if` in a kernel |
| `cell E ~ F`, `cell E !~ F` | two kernels that load at the two are one kernel, or two |

A row that simplifies an expression is also run: the expression and what it became are evaluated at every value of the
names they read, and an `exact` range is held to the values the expression takes. So such a row is held to its text and
to its values.

## One table, one computation

The sets above hold what somebody decided. `test_one_table_one_form.py` asks for no decision: kernels that compute the
same thing are one computation, however each is written. What a kernel computes is its **table**: for each output cell,
one expression of the input cells. For kernels of a small opset, the statements of one layer of a dense transformer, it
holds three checks:

| Check | Statement |
|---|---|
| right answer | the kernel normalized has the table of the kernel |
| final | a body normalized again is itself |
| one computation | two kernels have one number exactly where they have one table |

The number is the kernel's fingerprint, run over every cell with each buffer told by its name (`told` in
`tests/compiler/helpers.py`). Two kernels of one table may be written in two ways. The small kernels of one table are
also held to one key, by which a stored kernel is looked up.

Its pieces:

- `unroll.py` runs a kernel on symbols. It gives the table and says which statements the opset has. Two tables are equal
  by a fixed list of laws, such as "a sum has no order". `form` is the kernel normalized.
- `layer/` holds the parts of a transformer layer at tiny sizes, one `.loop` file each: the seeds.
- `respell/` holds the **respellers**. Each writes a kernel in another way that keeps its table: it runs a loop
  backwards, or names a part of a value. A seed number picks the place.
- `enumerate.py` lists every kernel of the opset up to a size. The test groups them by table.
- `gaps.py` explains a failure. It names what gives a form another table, and finds the smallest kernel that fails in
  the same way.

A chain of respellers goes from a seed step by step, and each step is held to the number of the step ahead of it. So a
failure names one respeller. It prints the two kernels, the table, the two forms and the chain.

No number is taken of a spelled infinity. The respeller that writes one is named in `NOT_TOLD`: the suite's chains leave
it out, and a node of its own holds it, which fails until a number is taken. Never add a name to make a red node green.

`test_wide` runs every respeller and larger sizes, over many processes. It prints each failure with how often it was
met, through which respellers, on which seeds, and its smallest examples, and it fails on a cause that is not known. It
is skipped unless `FORMS_WIDE` is set, and it belongs on a machine with many cores, never in the edit loop:

```bash
FORMS_WIDE="chains=50 steps=10 workers=11" pytest tests/compiler/forms/test_one_table_one_form.py -k "wide and chains" -s
```

`chains` is how many chains each seed gets and `steps` how long each is. For the enumeration, `-k "wide and enumeration"`
reads `size` instead. A worker of the chains takes up to 0.5 GB.

## What stays in code

Four tests here are code, since each needs more than a body and a form: `test_normal_form_is_final.py` (the gates: every
kernel the repository goldens' programs lower to is final), `test_typed_forms.py` (a kernel written out computes at the
types the compiler stamps), `test_order.py` (the order does not follow the process's hash seed) and `test_scoped_cse.py`
(no corpus kernel, optimized, computes a value twice in one scope).

`crates/emmy-ir/tests/cases.rs` also reads the form of every case and holds its indices to one shape: a store writes at
a sum, a load reads at a sum, at one choice between two or at a sum kept between numbers, and the test lists the
exceptions.

The crate keeps the tests no case can hold (`cargo test -p emmy-ir`): one step's own result where the body does not show
it; an error; the memo; the laws and the search of the key; what the numbering and the parser answer; which buffer takes
which place of an identity. A test there that normalizes a whole Loop IR body, optimizes a Kernel IR body or simplifies
an expression, and compares texts, is a case here instead. `tests/compiler/passes/test_maximal_fusion.py` guards the
fusion invariant, and `test_one_form_per_computation.py` holds spellings of one computation in PyTorch to one kernel and
to the right answer; neither starts from Loop IR.

**What these sets do not see.** Neither these sets, the comparison set (`tests/compiler/numbering/`) nor the crate's
tests run the cut pass, and the cut pass names its decisions by the keys of the values they cut at. A change to the key
moves those names, and a change to which values the cut reads as subroutines can turn a pinned cut into one no longer
taken, while every case here holds. Such a change runs the pass tests (`tests/compiler/passes/`) and the realization
corpus (`tests/compiler/realization/`, with `make test-corpus-regen` where only the stored derived halves are stale)
before it lands.
