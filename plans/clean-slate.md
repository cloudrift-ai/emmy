# The clean slate: what goes, what stays, what comes back

The normal form is rebuilt from nothing, on two parts. A straight line of readers takes the meaning of a kernel to a
description, and the body is written once, from that. A fingerprint says what a kernel, a subroutine or a schedule site
computes: the kernel is run on hash values, so no text and no place in a body is hashed. This file is the inventory of
the deletion ahead of that work, written before anything was deleted, and the worklist after it.

The deletion rebuilds nothing. Every entry point other code calls keeps its name and its signature and answers one
error, "not built: ...". The tree builds, and it does not lower a kernel.

## Verdicts

- **Goes: fingerprint.** A hash of a normal form's text, a name made from one, or a place in a body.
- **Goes: line of readers.** A step of the rounds, or a search a reader answers off the cells.
- **Goes: building terms.** A rewrite of an expression or a value that a term gets when it is built. Such a function is
  deleted only where every caller goes too.
- **Stays, to be replaced.** The same kind of code, still called by something that stays. The reason names the caller.
- **Not sure, stays.** Listed again under "Not sure", with what one would need to know.
- **Stays.**

"Lines" counts the file as it was at `d3819253f`, tests included. In a mixed file each group has its own row, and the
sizes of the groups are of whole functions, so they add up to the file only roughly.

## Totals

| Part | Lines before | Lines after | Gone |
| --- | ---: | ---: | ---: |
| `crates/emmy-ir` | 43,483 | 25,088 | 18,395 |
| `crates/emmy-ir-py` | 6,339 | 6,348 | -9 |
| `crates/emmy-pure` | 5,107 | 5,107 | 0 |
| `crates/emmy-ptx` | 18,459 | 18,459 | 0 |
| `crates/emmy-runtime` | 8,007 | 8,007 | 0 |
| `crates/emmy-runtime-py` | 629 | 629 | 0 |
| `crates/emmy-server` | 2,254 | 2,254 | 0 |
| `emmy/compiler/backend` | 8,767 | 8,767 | 0 |
| `emmy/compiler/diagnostics` | 460 | 460 | 0 |
| `emmy/compiler/ir` | 18,130 | 18,130 | 0 |
| `emmy/compiler/loader` | 4,504 | 4,504 | 0 |
| `emmy/compiler/pipeline` | 36,291 | 36,291 | 0 |
| `emmy/compiler/trace` | 5,266 | 5,266 | 0 |
| `emmy/compiler` | 4,300 | 4,300 | 0 |
| `emmy`, the rest | 30,942 | 30,942 | 0 |
| **All** | **192,938** | **174,552** | **18,386** |

A negative number is what an entry point that answers "not built" added.

## Inventory

### `crates/emmy-ir`

| Module | Lines | Verdict | Why |
| --- | ---: | --- | --- |
| `axis.rs` | 338 | Stays | Axes. |
| `body.rs`: the normal form, the integers apart and the canonical constructor kept on a body and on a subroutine; `cone_ahead`, `defining` | 146 | Goes: fingerprint | Facts of the deleted code, and readings only it asked. |
| `body.rs`: `Subroutine::canonical`, `with_buffers` | 45 | Not sure, stays | See "Not sure". |
| `body.rs`: the rest | 1,913 | Stays | The body, its readings, the subroutine. |
| `dtype.rs` | 174 | Stays | Types. |
| `elementwise.rs` | 586 | Stays | Operations. `cluster_representative` has no caller now and stays: the clustered fingerprint needs the table it reads. |
| `expr/affine.rs` | 298 | Stays | Affine sums. |
| `expr/digits.rs` | 87 | Stays | Digits of a coordinate. |
| `expr/mod.rs` | 1,965 | Stays | Expressions. |
| `expr/parse.rs` | 562 | Stays | The text of an expression. |
| `expr/polyhedron.rs` | 475 | Stays | Conditions as constraints. |
| `expr/presburger.rs` | 1,030 | Stays | The decision procedure of the new design. |
| `expr/quasi_affine.rs` | 700 | Stays | Sums with quotients, one per value. |
| `expr/simplify.rs` | 977 | Stays | The simplifier of an expression: every layer reads it. |
| `field.rs`: `Rewriter::copies` | 5 | Goes: line of readers | Read by `copy_expressions`. |
| `field.rs`: the rest | 716 | Stays | How a statement's fields are walked. |
| `fragment.rs` | 630 | Stays | Tile kernels. |
| `hash.rs` | 56 | Stays | Hashed words. |
| `identity.rs`: `canonicalize_op_clusters`, `clustered`, `identity_as_it_stands`, the memo | 139 | Goes: fingerprint | The digest of a normal form, exact and clustered. |
| `identity.rs`: `Identity`, `Identified`, `canonicalize_identity` as a name, its ten tests | 407 | Stays | Callers read the key and the buffers in role order. |
| `input.rs` | 200 | Stays | The check of an input body. |
| `lib.rs` | 116 | Stays | The error type. It gains `NotBuilt`. |
| `memo.rs`: `Forms`, `BODY_MEMO_WEIGHT` | 63 | Goes: line of readers | The table of forms. |
| `memo.rs`: the weighted memo, `clear_all` | 96 | Stays | The decision procedure and the exact ranges keep their answers in it. |
| `name.rs` | 159 | Stays | Names. |
| `normalize/arguments.rs` | 72 | Goes: line of readers | What a call passes for each parameter. A reader takes the arguments off the cells. |
| `normalize/axes.rs` | 861 | Goes: line of readers | One-trip loops, turned loops, loops counted from zero, two sums over one range, the direction of a loop. The reader of a sum takes its loops off the loaded cells. |
| `normalize/calls.rs` | 612 | Goes: line of readers | Expansion of calls, a subroutine once per demand. `names` (13 lines) stays, in `definitions.rs`. The kernel written out is the meaning the line starts from. |
| `normalize/canonical.rs`: `canonical_order`, `rename_ssa_sequential`, `distinct_names`, `SequentialScope`, `Counters` | 230 | Goes: fingerprint | The order and the names a form needs before its text can be hashed. |
| `normalize/canonical.rs`: `canonical_under`, `canonicalize_expressions`, `condition_canonical` and its parts, `whole_numbers_with_a_point` | 345 | Goes: building terms | One spelling of an expression over coordinates. A term is built in it. |
| `normalize/canonical.rs`: `fragment_order`, `canonical_values`, `affine_terms`, `affine_sum`, `affine_node`, `unranked` and what they read | 640 | Stays, to be replaced | Still called by the term builder of the Tile IR (`emmy-pure` lambda, range, readings), by the Python expressions, and at import by the recipes of `ir/pure/twist.py`. |
| `normalize/cases.rs`: `over_one_box`, `checked` through the outliner | 30 | Goes: line of readers | Insides. |
| `normalize/cases.rs`: the replay of `tests/compiler/numbering/cases` | 157 | Stays | It states what the comparison must say. It asks one function that answers "not built". |
| `normalize/cells.rs` | 263 | Goes: line of readers | The cells two reads share. The decision procedure answers it. |
| `normalize/chains.rs` | 345 | Goes: line of readers | A chain of steps found among the statements. The reader of states takes a state as one loop of steps. |
| `normalize/congruent.rs` | 106 | Goes: line of readers | Two states that hold one value at every step. Same reader. |
| `normalize/copies.rs` | 429 | Goes: line of readers | Copies of one computation that one sum or one select reads, folded into a loop. |
| `normalize/cover.rs` | 372 | Goes: line of readers | The smallest box that covers the parts of a sum. Read off the cells. |
| `normalize/definitions.rs`: `one_region_per_sum`, `signs_outwards`, `common_parts`, `parts_in`, `running_states`, `sums_at` and their parts | 474 | Goes: line of readers | Steps on a kernel. No other caller. |
| `normalize/definitions.rs`: `one_operation_per_definition` on a pure fragment, `merge_affine`, `scope` | 310 | Stays, to be replaced | Still called by `emmy-pure` lambda (`normalize_lambda_body`). |
| `normalize/digits.rs` | 915 | Goes: line of readers | A nest as one loop, a loop in its digits, the digits a sum writes a number in. `divisors` (10 lines) stays, in `stores.rs`, its one reader left. |
| `normalize/fold.rs` | 641 | Goes: building terms | Constants, copies, neutral totals, equal values, unread values: folds a term gets when it is built. `read_counts` and `is_droppable_pure` (50 lines) stay, in `definitions.rs`. |
| `normalize/guards.rs` | 362 | Goes: line of readers | A test every reader implies leaves an index. The reader of clamps decides what an index keeps. |
| `normalize/levels.rs`: all | 588 | Stays | A reader of the new line. It asks the identity for the buffers in role order, so it answers "not built" until the fingerprint does. |
| `normalize/mod.rs`: the six restarts, `until_final`, `normalize_uncached`, `optimize_uncached`, `ROUNDS` | 100 | Goes: line of readers | The rounds. |
| `normalize/mod.rs`: `operations_of_renamed`, `prepared`, `prepare_body`, `operations_uncached`, `expanded`, `folded`, `without_accum`, `reached_from`, `refilled`, `assign` | 185 | Goes: building terms | Every caller goes too. |
| `normalize/mod.rs`: the memos of the four forms, `clear_readings` | 13 | Goes: line of readers | They keep forms nothing makes. |
| `normalize/mod.rs`: `extend_simplify_ctx`, `launch_ctx`, `inner_ctx`, `with_bodies`, the entry points as names, the tests, the test helpers | 606 | Stays | The Kernel to PTX compiler and the simplifier read the first four. Ten tests of deleted files moved here: they ask an entry point and nothing inside. |
| `normalize/names.rs`: all | 628 | Stays | A reader of the new line. It reads the kernel written out. |
| `normalize/outline.rs` | 2,047 | Goes: line of readers | The subroutine rule: which values are one computation, over which parameters. The reader of names replaces it. |
| `normalize/place.rs` | 726 | Goes: building terms | Where a value stands: each as far out as it can. Inside the rounds alone; the body writer places a value once. |
| `normalize/ranges.rs` | 290 | Goes: line of readers | The part of a loop a guard leaves. The reader of a sum takes the range off the cells. |
| `normalize/regions.rs` | 187 | Goes: line of readers | Regions of a loop that hold different work, split and joined. |
| `normalize/repeated.rs` | 834 | Goes: line of readers | What of a kernel is repeated work, and the subroutines made of it, `reductions_outlined` included. |
| `normalize/roll.rs` | 136 | Goes: line of readers | The roll of a chain of values into one recurrence, at the head of the first layer. |
| `normalize/seeds.rs` | 153 | Goes: line of readers | The value before the first step, read out of a step that tests for it. |
| `normalize/selects.rs` | 216 | Goes: building terms | Simplification of a choice: a branch never taken, equal branches. A term builder does it. |
| `normalize/siblings.rs` | 1,363 | Goes: line of readers | Loops side by side that walk one range, joined. The reader of levels shares loops. |
| `normalize/simplify.rs`: all | 206 | Stays | `simplify_body` is called by the kernel lowering passes. |
| `normalize/skeleton.rs` | 1,189 | Goes: line of readers | Two bodies that are one body at two places, and the walk a row of them is. |
| `normalize/states.rs`: all | 307 | Stays | A reader of the new line. Works today. |
| `normalize/stores.rs`: all, with `divisors` | 655 | Stays | A reader of the new line. It reads the kernel written out. |
| `normalize/subroutines.rs`: the canonical form, its text, its 12 hex, `in_place`, `storing`, `formed`, `unnest` | 196 | Goes: fingerprint | A name that is a hash of a text. |
| `normalize/subroutines.rs`: `nest`, `storing_nest`, `RETURN` | 35 | Stays | The number of a subroutine reads its nest. |
| `normalize/subroutines.rs`: `canonical_contents`, `with_contents`, `with_content`, `interned` | 60 | Not sure, stays | Pickling and one object per content. See "Not sure". |
| `normalize/sums.rs` | 678 | Goes: line of readers | Sums taken apart and put together: factors out, one sum of two, a sum of one value. A sum becomes an unordered collection. |
| `numbering/advance.rs` | 830 | Goes: line of readers | The proof that a row of bodies is one step, by the integers that move. |
| `numbering/block.rs`: `Apart`, `role`, `set_apart`, `over_any` | 152 | Goes: line of readers | The comparison. |
| `numbering/block.rs`: the number of a block and of a statement | 64 | Stays, to be replaced | Still called by `fragment_order` and by a call's number. |
| `numbering/congruence.rs` | 126 | Goes: line of readers | The value numbers of the states of a recurrence, as a greatest fixed point. |
| `numbering/digest.rs` | 278 | Goes: fingerprint | The buffers in role order and the digest of a body, by trying the orders of tied buffers. |
| `numbering/key.rs`: all | 584 | Stays | The keys of both of the above, and of the body memo key. |
| `numbering/mod.rs`: all | 20 | Stays | Names the three modules left. |
| `numbering/same.rs` | 154 | Goes: fingerprint | What a body computes as a key (`Told`, `Skeleton`): the comparison of two bodies. |
| `numbering/values.rs`: integers set apart, sites, ties, `Chains` | 404 | Goes: line of readers | Read by the comparison, the proof of a step and the identity alone. |
| `numbering/values.rs`: `value_numbers`, `subroutine_number`, `descriptor`, `walked` | 1,462 | Stays, to be replaced | Still called by `fragment_order` and by the equality of subroutines (`Subroutine::number`). |
| `order.rs`: `stores_ahead_of_loads`, `scope_in_store_order`, `store_order` | 38 | Goes: line of readers | A step of the rounds. |
| `order.rs`: the rest | 573 | Stays | The dependences of a scope: fragments, the launched kernel, `topological_sort`. |
| `protocol/checks.rs` | 354 | Stays | Checks of a statement. |
| `protocol/mod.rs`: `copy_expressions`; a rename that keeps the mark of a normal form | 35 | Goes: line of readers | Read by the proof of a step. |
| `protocol/mod.rs`: the rest | 1,543 | Stays | What each statement reads, defines and holds. |
| `protocol/shared.rs`: `one_trip` | 15 | Goes: line of readers | Read by `axes.rs`. |
| `protocol/shared.rs`: the rest | 109 | Stays | Readings of a loop and its range. |
| `solver/digits.rs`: `InDigits::back` | 18 | Goes: line of readers | Read by the search alone. |
| `solver/digits.rs`: `in_their_digits`, `cut`, `divisors_in` | 149 | Stays, to be replaced | Still called by the simplifier, the reader of stores and the reader of levels. |
| `solver/exact.rs`: `held`, `note`, `Fault` | 150 | Goes: line of readers | They judge the answers of the search. |
| `solver/exact.rs`: the exact box of a small set of cells, by trying every one | 211 | Stays | The one judge kept from `solver/`, for tests. It has one small test now, so it is no dead code. |
| `solver/mod.rs` | 1,319 | Goes: line of readers | The box search. Its 9 lines left name the two modules that stay. |
| `solver/placed.rs` | 101 | Goes: line of readers | The places the search is asked about. |
| `statement.rs` | 1,438 | Stays | The statements. |
| `text/mod.rs` | 346 | Stays | The text form. |
| `text/parse.rs` | 750 | Stays | The text form. |
| `text/print.rs` | 335 | Stays | The text form. |
| `types.rs`: `given_types`, `computed_at` | 32 | Goes: line of readers | Read by steps of the rounds. |
| `types.rs`: the rest | 759 | Stays | The types of values and the check of a typed body. |
| `tests/cases.rs` | 622 | Stays | The replay of the form cases a crate test holds. |

### The other crates

| Module | Lines | Verdict | Why |
| --- | ---: | --- | --- |
| `emmy-ir-py/src/body.rs` | 1,388 | Stays | The Python face of every entry point below. No line goes. |
| `emmy-ir-py/src/convert.rs` | 689 | Stays | Gains the Python exception `NotBuilt`. |
| `emmy-ir-py/src/lib.rs` | 80 | Stays | Registers it. |
| `emmy-ptx/src/lower/mod.rs` | 1,121 | Stays | Reads `inner_ctx` and `launch_ctx`. |
| `emmy-pure/src/fuse.rs` | 578 | Stays | Asks the exact identity to compare two bodies. |
| `emmy-pure/src/lambda.rs` | 396 | Stays | Calls `fragment_order`, `canonical_values`, `one_operation_per_definition`. |
| `emmy-ir-py`: `expression.rs`, `fold.rs`, `fragment.rs`, `lambda.rs`, `ptx.rs`, `statement.rs` | 4,182 | Stays | The Python classes over the crate. |
| `emmy-ptx`: `builder.rs`, `inst.rs`, `lib.rs`, `lower/bf16.rs`, `lower/coop.rs`, `lower/fragment.rs`, `lower/hopper.rs`, `lower/int.rs`, `lower/math.rs`, `lower/memory.rs`, `lower/tensor.rs`, `lower/value.rs`, `print.rs`, `print_amdgcn.rs`, `tests/amdgcn.rs`, `tests/bf16.rs`, `tests/common.rs`, `tests/cooperative.rs`, `tests/fragment.rs`, `tests/hopper.rs`, `tests/math.rs`, `tests/mod.rs`, `tests/rules.rs`, `tests/tensor.rs`, `verify.rs` | 17,338 | Stays | Kernel IR to PTX and LLVM IR. |
| `emmy-pure`: `fold.rs`, `lib.rs`, `lower.rs`, `range.rs`, `readings.rs`, `rewrite.rs`, `tree.rs`, `twist.rs` | 4,133 | Stays | Pure terms: the folds of the Tile IR. |
| `emmy-runtime-py`: `lib.rs` | 629 | Stays | The Python face of the runtime. |
| `emmy-runtime`: `artifact.rs`, `bin/emmy-runtime-worker.rs`, `cpu.rs`, `cuda.rs`, `generation.rs`, `lib.rs`, `memory.rs`, `pager.rs`, `vision.rs` | 8,007 | Stays | The runtime. It takes a kernel's name as a text. |
| `emmy-server`: `api.rs`, `lib.rs`, `main.rs`, `text.rs`, `vision.rs`, `worker.rs`, `tests/http.rs`, `tests/text_parity.rs` | 2,254 | Stays | The native server. |

### `emmy`

| Module | Lines | Verdict | Reads |
| --- | ---: | --- | --- |
| `commands/compare.py` | 187 | Stays | kernel name |
| `commands/compile.py` | 1,037 | Stays | identity, kernel name |
| `commands/run.py` | 2,648 | Stays | identity, kernel name |
| `compiler/backend/base.py` | 303 | Stays | kernel name |
| `compiler/backend/cpu/backend.py` | 161 | Stays | `written_out` |
| `compiler/backend/cpu/runtime.py` | 260 | Stays | kernel name |
| `compiler/backend/cuda/program.py` | 1,365 | Stays | kernel name |
| `compiler/backend/paging.py` | 516 | Stays | kernel name |
| `compiler/backend/plan.py` | 791 | Stays | kernel name |
| `compiler/context.py` | 413 | Stays | identity |
| `compiler/dim.py` | 325 | Stays | identity |
| `compiler/graph.py` | 1,681 | Stays | identity |
| `compiler/ir/base.py` | 383 | Stays | identity |
| `compiler/ir/body_op.py` | 143 | Stays | `optimize_body`, identity, kernel name |
| `compiler/ir/cuda/ir.py` | 116 | Stays | identity, kernel name |
| `compiler/ir/loop/assembly.py` | 915 | Stays | `written_out`, `steps_written_out`, `stored_values_in_place`, `expand_calls`, `loops_in_their_digits`, `stored_subroutine`, `canonical_subroutine` |
| `compiler/ir/loop/ir.py` | 458 | Stays | `normalize_body`, `written_out`, `loops_in_their_digits`, identity |
| `compiler/ir/loop/runner.py` | 194 | Stays | `written_out` |
| `compiler/ir/loop/splicer.py` | 443 | Stays | `written_out` |
| `compiler/ir/schedule/classic/__init__.py` | 62 | Stays | state name, site name |
| `compiler/ir/schedule/classic/codec.py` | 237 | Stays | state name, site name |
| `compiler/ir/schedule/classic/context.py` | 495 | Stays | state name, site name |
| `compiler/ir/schedule/classic/schedule.py` | 238 | Stays | state name, site name |
| `compiler/ir/schedule/classic/sites.py` | 1,271 | Stays | state name, site name |
| `compiler/ir/stmt/__init__.py` | 112 | Stays | `normalize_body`, `written_out`, `steps_written_out`, `stored_values_in_place`, `optimize_body`, `expand_calls`, `reductions_outlined`, `loops_in_their_digits`, `stored_subroutine`, `canonical_subroutine`, identity |
| `compiler/ir/stmt/glue.py` | 198 | Stays | identity |
| `compiler/ir/tile/ir.py`: the names `state_routes` makes | 10 | Goes: fingerprint | 12 hex of the identity of the nest that stores a kept value, with a count where two are alike. |
| `compiler/ir/tile/ir.py` | 939 | Stays | `written_out`, identity, kernel name, state name, site name |
| `compiler/ir/tile/ops.py` | 900 | Stays | site name |
| `compiler/ir/tile/path.py`: `Site.path`, the route grammar, `KINDS` | 25 | Goes: fingerprint | The route of a node in the tree is a place, and a stored schedule names its sites by it. |
| `compiler/ir/tile/path.py`: the walk, `Site`, `kind` | 81 | Stays | The lowering reads the walk. |
| `compiler/ir/tile/state.py` | 145 | Stays | site name |
| `compiler/pipeline/dump.py` | 487 | Stays | kernel name |
| `compiler/pipeline/fork.py` | 514 | Stays | identity |
| `compiler/pipeline/kernel_cache.py` | 139 | Stays | identity |
| `compiler/pipeline/passes/loop/lowering/025_lower_scan.py` | 64 | Stays | `canonical_subroutine` |
| `compiler/pipeline/passes/loop/lowering/090_spell_store_rounding.py` | 105 | Stays | `written_out` |
| `compiler/pipeline/passes/loop/lowering/095_bind_constants.py` | 136 | Stays | `written_out` |
| `compiler/pipeline/passes/lowering/cuda/010_lower_kernelop.py` | 223 | Stays | identity, kernel name |
| `compiler/pipeline/passes/lowering/kernel/_factor.py` | 1,583 | Stays | site name |
| `compiler/pipeline/passes/lowering/materialize/010_materialize.py` | 266 | Stays | state name |
| `compiler/pipeline/passes/tile/_fromloop.py` | 1,498 | Stays | `written_out`, `steps_written_out`, identity |
| `compiler/pipeline/passes/tile/_row.py` | 539 | Stays | `written_out`, identity, state name, site name |
| `compiler/pipeline/passes/tile/_split.py` | 1,295 | Stays | `written_out`, state name |
| `compiler/pipeline/passes/tile/_subroutine.py` | 1,071 | Stays | `written_out`, `steps_written_out`, `expand_calls`, `reductions_outlined`, `loops_in_their_digits`, `canonical_subroutine`, identity |
| `compiler/pipeline/passes/tile/schedule/040_schedule.py` | 225 | Stays | identity |
| `compiler/pipeline/pipeline.py` | 917 | Stays | identity |
| `compiler/pipeline/search/autotune.py` | 255 | Stays | identity |
| `compiler/pipeline/search/bench_record.py` | 207 | Stays | identity, kernel name |
| `compiler/pipeline/search/dataset/document.py` | 193 | Stays | identity |
| `compiler/pipeline/search/dataset/kernel.py` | 69 | Stays | identity, kernel name |
| `compiler/pipeline/search/db/__init__.py` | 821 | Stays | identity, kernel name |
| `compiler/pipeline/search/db/admission.py` | 167 | Stays | identity |
| `compiler/pipeline/search/db/export.py` | 254 | Stays | identity, kernel name |
| `compiler/pipeline/search/features.py` | 1,171 | Stays | `written_out`, state name |
| `compiler/pipeline/search/golden/format.py` | 641 | Stays | identity |
| `compiler/pipeline/search/golden/realize.py` | 135 | Stays | identity, kernel name |
| `compiler/pipeline/search/golden/restamp.py` | 1,178 | Stays | identity, kernel name |
| `compiler/pipeline/search/golden/working.py` | 299 | Stays | kernel name |
| `compiler/pipeline/search/inventory.py` | 113 | Stays | identity |
| `compiler/pipeline/search/policy/greedy.py` | 885 | Stays | identity |
| `compiler/pipeline/search/ranking.py` | 658 | Stays | identity |
| `compiler/pipeline/search/strategy/greedy.py` | 241 | Stays | kernel name |
| `compiler/structural.py` | 163 | Stays | identity |
| `compiler/wire.py` | 507 | Stays | identity, kernel name |

The modules that read none of it, by package:

| Package | Modules | Lines | Verdict |
| --- | ---: | ---: | --- |
| `.` | 14 | 2,468 | Stays |
| `benchmark` | 10 | 1,523 | Stays |
| `commands` | 17 | 3,637 | Stays |
| `commands/bench` | 1 | 328 | Stays |
| `commands/deploy` | 4 | 490 | Stays |
| `commands/vm` | 7 | 545 | Stays |
| `compiler` | 7 | 1,211 | Stays |
| `compiler/backend` | 8 | 2,230 | Stays |
| `compiler/backend/cpu` | 2 | 1,219 | Stays |
| `compiler/backend/cuda` | 7 | 1,848 | Stays |
| `compiler/backend/loop` | 2 | 44 | Stays |
| `compiler/backend/numpy` | 2 | 30 | Stays |
| `compiler/diagnostics` | 2 | 460 | Stays |
| `compiler/ir` | 8 | 2,080 | Stays |
| `compiler/ir/cuda` | 1 | 13 | Stays |
| `compiler/ir/frontend` | 2 | 573 | Stays |
| `compiler/ir/kernel` | 4 | 831 | Stays |
| `compiler/ir/loop` | 3 | 706 | Stays |
| `compiler/ir/pure` | 5 | 396 | Stays |
| `compiler/ir/schedule` | 9 | 3,890 | Stays |
| `compiler/ir/schedule/classic` | 2 | 1,312 | Stays |
| `compiler/ir/tensor` | 2 | 427 | Stays |
| `compiler/ir/tile` | 5 | 537 | Stays |
| `compiler/loader` | 7 | 4,504 | Stays |
| `compiler/pipeline` | 5 | 1,187 | Stays |
| `compiler/pipeline/passes` | 2 | 153 | Stays |
| `compiler/pipeline/passes/frontend` | 1 | 0 | Stays |
| `compiler/pipeline/passes/frontend/decomposition` | 29 | 2,210 | Stays |
| `compiler/pipeline/passes/frontend/optimization` | 3 | 204 | Stays |
| `compiler/pipeline/passes/loop` | 1 | 0 | Stays |
| `compiler/pipeline/passes/loop/fusion` | 4 | 381 | Stays |
| `compiler/pipeline/passes/loop/lowering` | 8 | 475 | Stays |
| `compiler/pipeline/passes/lowering` | 1 | 0 | Stays |
| `compiler/pipeline/passes/lowering/cuda` | 5 | 238 | Stays |
| `compiler/pipeline/passes/lowering/kernel` | 27 | 8,828 | Stays |
| `compiler/pipeline/passes/lowering/materialize` | 2 | 76 | Stays |
| `compiler/pipeline/passes/tile` | 5 | 1,376 | Stays |
| `compiler/pipeline/passes/tile/cut` | 3 | 196 | Stays |
| `compiler/pipeline/passes/tile/lift` | 3 | 56 | Stays |
| `compiler/pipeline/passes/tile/schedule` | 1 | 1 | Stays |
| `compiler/pipeline/search` | 8 | 1,854 | Stays |
| `compiler/pipeline/search/candidates` | 1 | 242 | Stays |
| `compiler/pipeline/search/dataset` | 5 | 611 | Stays |
| `compiler/pipeline/search/golden` | 3 | 484 | Stays |
| `compiler/pipeline/search/policy` | 1 | 6 | Stays |
| `compiler/pipeline/search/prior` | 6 | 816 | Stays |
| `compiler/pipeline/search/prior/fit` | 5 | 513 | Stays |
| `compiler/pipeline/search/strategy` | 2 | 35 | Stays |
| `compiler/trace` | 5 | 5,266 | Stays |
| `deploy` | 8 | 1,144 | Stays |
| `planner` | 3 | 297 | Stays |
| `provisioning` | 16 | 3,045 | Stays |
| `recipe` | 9 | 1,757 | Stays |
| `serving` | 18 | 8,921 | Stays |
| `serving/native` | 6 | 2,389 | Stays |
| `visualize` | 5 | 526 | Stays |

## Not sure

Code left in place because the answer is a design question.

- **What a canonical subroutine holds.** A subroutine keeps the text its name was hashed from (`Subroutine::canonical`),
  pickling carries that text (`canonical_contents`, `with_contents`), and a table keeps one object per text and buffers
  (`interned`). To know: does a subroutine carry its fingerprint in that field, and are two subroutines of one
  fingerprint still one object?
- **Two subroutines of one content.** A cut names them `PLACE@s_<hex>.1` and `.2` by the role of the buffers they read,
  and it names an output region `PLACE@store.<n>` by the role of its buffer (`passes/tile/_subroutine.py`). To know: is a
  role from the fingerprint enough, or does a site's name hold the buffers it reads? The names were not deleted.
- **The clusters of operations.** `cluster_representative` has no caller left. To know: does the clustered fingerprint
  take the same table (`OP_CLUSTERS`), and does it drop the coefficients of a sum as the old one did?
- **The names a workspace and a port take** (`seam_token`, `state_port`). They hash the parent's identity with the
  spelling of a site. They follow the fingerprint without a change if the identity stays a text of hex digits.
- **`Graph.structural_key`** hashes the keys of its bodies with shapes and wiring. To know: does a graph get a
  fingerprint of its own, or does this stay on top of the kernels'?
- **`depends.rs`.** The design names it among the readers to keep. It is not on this branch. It stands in the commit
  `7a5134eda` of `origin/claude/nf-passes-audit-7e376d`.

## Tests

The tests of deleted insides go with them. A test that says what the compiler must do stays, fails and carries no mark.

- **Gone:** 38 crate tests of the search, the cover, the digits of a sum, the guards step, the proof of a step, the keys
  of a body, the outliner, placement and the sequential names. One of them,
  `two_digits_of_two_coordinates_are_two_parameters`, states a wrong value once made; the worklist quotes it.
- **Moved:** 10 crate tests of deleted files that ask only an entry point (`expand_calls`, `loops_in_their_digits`,
  `written_out`, `reductions_outlined`, `stored_subroutine`). They stand with the entry points now.
- **Kept as they are:** the ten tests of the identity, the replay of every form, answer, settle, identity, optimized,
  expression and numbering case, and every Python test.
- No case, golden, corpus file or weight is deleted, and no test is marked.
