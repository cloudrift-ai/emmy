# The clean slate: what goes, what stays, what comes back

The normal form is rebuilt from nothing, on two parts. A straight line of readers takes the meaning of a kernel to a
description, and the body is written once, from that. A fingerprint says what a kernel, a subroutine or a schedule site
computes: the kernel is run on hash values, so no text and no place in a body is hashed. This file is the inventory of
the deletion ahead of that work, written before anything was deleted, and the worklist after it.

The deletion rebuilds nothing. Every entry point other code calls keeps its name and its signature and answers one
error, "not built: ...". The tree builds, and it does not lower a kernel.

**The last commit with the old normalizer whole is `399c18741`.** Its code is the same as at `d3819253f`, where this
branch was cut. Check it out to hold the rebuild against what the old code did: the commits between it and the
deletion change plans alone, and after the deletion no commit lowers a program until the rebuild does.

The session that owns `prototype/subroutine-three-steps` merges the deletion at the owner's word and rebuilds from the
worklist at the end.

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
| `crates/emmy-ir` | 43,483 | 25,086 | 18,397 |
| `crates/emmy-ir-py` | 6,339 | 6,348 | -9 |
| `crates/emmy-pure` | 5,107 | 5,107 | 0 |
| `crates/emmy-ptx` | 18,459 | 18,459 | 0 |
| `crates/emmy-runtime` | 8,007 | 8,007 | 0 |
| `crates/emmy-runtime-py` | 629 | 629 | 0 |
| `crates/emmy-server` | 2,254 | 2,254 | 0 |
| `emmy/compiler/backend` | 8,767 | 8,767 | 0 |
| `emmy/compiler/diagnostics` | 460 | 460 | 0 |
| `emmy/compiler/ir` | 18,130 | 18,114 | 16 |
| `emmy/compiler/loader` | 4,504 | 4,504 | 0 |
| `emmy/compiler/pipeline` | 36,291 | 36,291 | 0 |
| `emmy/compiler/trace` | 5,266 | 5,266 | 0 |
| `emmy/compiler` | 4,300 | 4,300 | 0 |
| `emmy`, the rest | 30,942 | 30,942 | 0 |
| **All** | **192,938** | **174,534** | **18,404** |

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
| `compiler/ir/stmt/__init__.py` | 114 | Stays | `normalize_body`, `written_out`, `steps_written_out`, `stored_values_in_place`, `optimize_body`, `expand_calls`, `reductions_outlined`, `loops_in_their_digits`, `stored_subroutine`, `canonical_subroutine`, identity |
| `compiler/ir/stmt/glue.py` | 198 | Stays | identity |
| `compiler/ir/tile/ir.py`: the names `state_routes` makes | 10 | Goes: fingerprint | 12 hex of the identity of the nest that stores a kept value, with a count where two are alike. |
| `compiler/ir/tile/ir.py` | 931 | Stays | `written_out`, identity, kernel name, state name |
| `compiler/ir/tile/ops.py` | 900 | Stays | site name |
| `compiler/ir/tile/path.py`: `Site.path`, the route grammar, `KINDS` | 25 | Goes: fingerprint | The route of a node in the tree is a place, and a stored schedule names its sites by it. |
| `compiler/ir/tile/path.py`: the walk, `Site`, `kind` | 71 | Stays | The lowering reads the walk. |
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
| `compiler/pipeline/passes/tile/_row.py` | 539 | Stays | `written_out`, identity, state name |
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
| `compiler` | 10 | 2,112 | Stays |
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
| `compiler/ir/tile` | 6 | 682 | Stays |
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

## Worklist

Everything below fails until it is rebuilt. Python sees one exception, `NotBuilt`, a class of its own and no
`ValueError`, so the many places that catch a refusal and go on do not swallow it. The places that catch every exception
still do: `search/golden/restamp.py`, `format.py`, `realize.py`, `db/admission.py`, `candidates/__init__.py`,
`prior/reproduce.py`, `policy/greedy.py` and the bench arms of `commands/run.py`. There a kernel that is not built reads
as a stale kernel or a failed arm. Do not run a restamp, an admission or a candidates build on this tree: it would
report every kernel stale.

### Entry points that say "not built"

Paths in `emmy/compiler/` are given without it. A file is listed where it names the entry point, or calls the `LoopOp`
method of that name.

The first numbers of an entry are the tests that reach it: Python test functions, as the next section counts them, and
crate tests that stop at it.

- **`normalize_body`**: "the normal form of a kernel". 1,717 Python tests, 10 crate tests. Called by `ir/loop/ir.py`:
  every `LoopOp` at construction. So nothing lowers.
- **`written_out`**: "a kernel written out". 1,657 Python tests, 15 crate tests. Called by `backend/cpu/backend.py`,
  `ir/loop/assembly.py`, `ir/loop/ir.py`, `ir/loop/runner.py`, `ir/loop/splicer.py`, `ir/tile/ir.py`,
  `pipeline/passes/loop/lowering/090_spell_store_rounding.py`, `pipeline/passes/loop/lowering/095_bind_constants.py`,
  `pipeline/passes/tile/_fromloop.py`, `pipeline/passes/tile/_row.py`, `pipeline/passes/tile/_split.py`,
  `pipeline/passes/tile/_subroutine.py`, `pipeline/search/features.py`. In the crate: the readers `stores.rs`,
  `names.rs`, `levels.rs`.
- **`loops_in_their_digits`**: "a kernel's loops in the digits its reads name". 1,487 Python tests, 2 crate tests.
  Called by `ir/loop/assembly.py`, `ir/loop/ir.py`, `pipeline/passes/tile/_subroutine.py`. In the crate: the same three
  readers.
- **`operations`**: "the normal form of a kernel's operations". No test by itself, it stands behind `written_out` in the
  tests of `stores.rs`. Called by `stores.rs`, to compare what two cells hold. It is private to the crate.
- **`expand_calls`**: "the expansion of a kernel's subroutine calls". 1,552 Python tests, 4 crate tests. Called by
  `ir/loop/assembly.py`, `pipeline/passes/tile/_subroutine.py`.
- **`steps_written_out`**: "a kernel with the values of its steps written out". 1,543 Python tests. Called by
  `ir/loop/assembly.py`, `pipeline/passes/tile/_fromloop.py`, `pipeline/passes/tile/_subroutine.py`.
- **`stored_values_in_place`**: "a kernel with its stored values in place". 1,461 Python tests. Called by
  `ir/loop/assembly.py`: fusion's join, for every loop of a region.
- **`stored_subroutine`**: "the subroutine of what a store writes". 1,477 Python tests, 2 crate tests. Called by
  `ir/loop/assembly.py`: fusion's join, for every load of a buffer the region stores.
- **`canonical_subroutine`**: "the canonical form and the name of a subroutine". 464 Python tests. Called by
  `ir/loop/assembly.py`, `pipeline/passes/loop/lowering/025_lower_scan.py`, `pipeline/passes/tile/_subroutine.py`. The
  lowering of a scan asks for it before any fusion.
- **`reductions_outlined`**: "a kernel with its reductions made subroutines". 1,239 Python tests. Called by
  `pipeline/passes/tile/_subroutine.py`: the cut.
- **`optimize_body`**: "the optimized form of a Kernel IR body". 976 Python tests, 1 crate test. Called by
  `ir/body_op.py`: every `KernelOp` at construction.
- **`canonicalize_identity`**: "the exact identity of a kernel; the clustered identity of a kernel". 1,764 Python tests,
  11 crate tests. Called by `emmy/commands/compile.py`, `emmy/commands/run.py`, `graph.py`, `ir/base.py`,
  `ir/body_op.py`, `ir/cuda/ir.py`, `ir/loop/ir.py`, `ir/stmt/glue.py`, `ir/tile/ir.py`, `pipeline/fork.py`,
  `pipeline/kernel_cache.py`, `pipeline/passes/lowering/cuda/010_lower_kernelop.py`,
  `pipeline/passes/tile/_fromloop.py`, `pipeline/passes/tile/_row.py`, `pipeline/passes/tile/_subroutine.py`,
  `pipeline/passes/tile/schedule/040_schedule.py`, `pipeline/pipeline.py`, `pipeline/search/autotune.py`,
  `pipeline/search/bench_record.py`, `pipeline/search/dataset/document.py`, `pipeline/search/dataset/kernel.py`,
  `pipeline/search/db/__init__.py`, `pipeline/search/db/admission.py`, `pipeline/search/db/export.py`,
  `pipeline/search/golden/format.py`, `pipeline/search/golden/realize.py`, `pipeline/search/golden/restamp.py`,
  `pipeline/search/inventory.py`, `pipeline/search/policy/greedy.py`, `pipeline/search/ranking.py`, `wire.py`. In the
  crates: `emmy-pure/src/fuse.rs` (which folds are one), `levels.rs` (the order of the buffers).
- **The kernel name, `k_` and 12 digits**: "the exact identity of a kernel". 1,218 Python tests. Called by
  `emmy/commands/compare.py`, `emmy/commands/compile.py`, `emmy/commands/run.py`, `backend/base.py`,
  `backend/cpu/runtime.py`, `backend/cuda/program.py`, `backend/paging.py`, `backend/plan.py`, `ir/body_op.py`,
  `ir/cuda/ir.py`, `ir/tile/ir.py`, `pipeline/dump.py`, `pipeline/passes/lowering/cuda/010_lower_kernelop.py`,
  `pipeline/search/bench_record.py`, `pipeline/search/dataset/kernel.py`, `pipeline/search/db/__init__.py`,
  `pipeline/search/db/export.py`, `pipeline/search/golden/realize.py`, `pipeline/search/golden/restamp.py`,
  `pipeline/search/golden/working.py`, `pipeline/search/strategy/greedy.py`, `wire.py`.
- **`Site.path`**: "the name of a schedule site". 1,265 Python tests. Called by `ir/schedule/classic/__init__.py`,
  `ir/schedule/classic/codec.py`, `ir/schedule/classic/context.py`, `ir/schedule/classic/schedule.py`,
  `ir/schedule/classic/sites.py`, `ir/tile/ops.py`, `pipeline/passes/lowering/kernel/_factor.py`. In `_factor.py` it
  stands inside the text of five refusals and in `schedule.py` of one, so there a refusal turns into `NotBuilt`.
- **`TileOp.state_routes`**: "the name of a buffer a kernel keeps between steps". 518 Python tests. Called by
  `ir/schedule/classic/__init__.py`, `ir/schedule/classic/codec.py`, `ir/schedule/classic/context.py`,
  `ir/schedule/classic/schedule.py`, `ir/schedule/classic/sites.py`, `ir/tile/ir.py`,
  `pipeline/passes/lowering/materialize/010_materialize.py`, `pipeline/passes/tile/_row.py`,
  `pipeline/passes/tile/_split.py`, `pipeline/search/features.py`. A kernel that keeps no state answers as before.
- **`canonicalize_expressions`**: "the one spelling of a kernel's expressions". No test by itself, it stands behind
  `distinct_names` in one crate test. Called by `crates/emmy-ir/tests/cases.rs` alone.
- **`distinct_names`**: "a body with every binding under a name of its own". 1 crate test. Called by
  `crates/emmy-ir/tests/cases.rs` alone. It returns a `Result` now.
- **The comparison of the numbering cases**: "the comparison of a body's values". 1 crate test. Called by the crate test
  `normalize::cases::the_comparison_cases_hold`.

### Tests by entry point

2,181 of 4,982 Python test functions, in 237 of 429 test files, reach an entry point that says "not built". A test that
needs several is counted under each, so the numbers do not add up. The count is read from the tests and the call paths,
by a script that follows names, fixtures and helpers; the pass lists a test builds stand for the entry points of their
stages.

How far to trust it. 24 named test files were run beside it, not the suite, after the script was set on 16 others. Of
162 tests 145 came out as read, 15 were counted and pass today, 2 fail and were not counted. So the numbers are somewhat
high, by a tenth. Three things to know when reading them:

- A stage counts whole. A test that lowers one operation through fusion is counted under `stored_values_in_place`, which
  only a region of several loops asks for.
- `TileOp.state_routes` and `canonical_subroutine` answer only to a kernel with a state or a scan, so theirs are high.
- A function is one test here, whatever its cases. The form gates replay 325 form cases, 19 of `settles` and 16 of
  `answers` in a few functions, and the corpus 265 files.

Added up in an order of rebuilding, the tests whose every entry point is back:

| After | Tests whole | Gained |
| --- | ---: | ---: |
| `normalize_body`, `written_out`, `expand_calls`, `loops_in_their_digits` | 104 | 104 |
| the exact identity, the kernel name | 442 | 338 |
| `canonical_subroutine`, `Site.path`, `state_routes` | 533 | 91 |
| `stored_values_in_place`, `stored_subroutine`, `steps_written_out` | 863 | 330 |
| `reductions_outlined` | 1,205 | 342 |
| `optimize_body` | 2,181 | 976 |

`optimize_body` alone brings back 61 tests, nearly all of kernel passes that take a kernel body written by hand
(unrolling, interleaving, shared residues). The other 915 that reach it need the rest too. So it gains little early, and
everything at the end.

By test file. The columns are, in order: any entry point, `normalize_body`, `written_out`, `expand_calls`,
`loops_in_their_digits`, the exact identity, the kernel name, `canonical_subroutine`, `Site.path`, `state_routes`,
`stored_values_in_place`, `stored_subroutine`, `steps_written_out`, `reductions_outlined`, `optimize_body`. Paths are
under `tests/`.

| Test file | of | any | form | written | calls | digits | identity | name | sub | site | state | stored | stored sub | steps | cut | optimize |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `architecture/test_layering.py` | 21 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  | 1 |
| `compiler/backend/test_bench_budget_env.py` | 12 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |  | 6 |  | 6 | 6 | 6 | 6 | 6 |
| `compiler/backend/test_bench_worker_compare.py` | 22 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |  | 14 |  | 14 | 14 | 14 | 14 | 14 |
| `compiler/backend/test_cpu_backend.py` | 16 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 2 | 15 | 2 | 15 | 15 | 15 | 15 | 13 |
| `compiler/backend/test_dtype_cuda.py` | 19 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |  | 16 |  | 16 | 16 | 16 | 16 | 16 |
| `compiler/backend/test_emit.py` | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 |  | 12 |  | 12 | 12 | 12 | 12 | 12 |
| `compiler/backend/test_execution_plan.py` | 24 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |  | 18 |  | 18 | 18 | 18 | 18 | 18 |
| `compiler/backend/test_graph_capture.py` | 13 | 4 | 4 | 3 | 3 | 3 | 4 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 3 |
| `compiler/backend/test_native_gpu.py` | 5 | 3 | 3 |  |  |  | 3 |  |  |  |  |  |  |  |  |  |
| `compiler/backend/test_pack.py` | 5 | 5 | 5 | 1 | 1 | 1 | 5 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/backend/test_pack_gpu.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/backend/test_paged_buffers.py` | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |  | 8 |  | 8 | 8 | 8 | 8 | 8 |
| `compiler/backend/test_paging.py` | 15 | 14 | 14 | 14 | 14 | 14 | 13 | 13 |  | 13 |  | 14 | 14 | 14 | 13 | 13 |
| `compiler/backend/test_plan_template_cache.py` | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |  | 7 |  | 7 | 7 | 7 | 7 | 7 |
| `compiler/backend/test_precision_accuracy.py` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |  | 5 |  | 5 | 5 | 5 | 5 | 5 |
| `compiler/cli/test_compile.py` | 14 | 11 | 11 | 11 | 11 | 11 | 11 | 11 |  | 11 |  | 11 | 11 | 11 | 11 | 11 |
| `compiler/cli/test_db.py` | 12 | 12 | 12 | 6 | 6 | 6 | 12 | 6 | 3 | 3 | 3 | 6 | 6 | 6 | 6 | 3 |
| `compiler/cli/test_dit_adapter.py` | 7 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `compiler/cli/test_eval.py` | 12 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 1 | 8 | 1 | 8 | 8 | 8 | 8 | 8 |
| `compiler/cli/test_golden_command.py` | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| `compiler/cli/test_golden_file_replay.py` | 72 | 61 | 61 | 55 | 55 | 54 | 61 | 53 | 50 | 53 | 39 | 54 | 54 | 55 | 53 | 53 |
| `compiler/cli/test_run.py` | 128 | 49 | 36 | 37 | 37 | 34 | 49 | 34 | 5 | 33 | 4 | 34 | 34 | 37 | 34 | 32 |
| `compiler/cli/test_run_golden.py` | 30 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| `compiler/cli/test_trace.py` | 31 | 31 | 31 | 16 | 16 | 14 | 31 | 10 |  | 10 |  | 14 | 14 | 16 | 10 | 10 |
| `compiler/e2e/test_accuracy.py` | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |  | 10 |  | 10 | 10 | 10 | 10 | 10 |
| `compiler/e2e/test_attention_coverage.py` | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 2 | 14 | 2 | 14 | 14 | 14 | 14 | 14 |
| `compiler/e2e/test_block.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/e2e/test_fused_edge.py` | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 1 | 13 |  | 13 | 13 | 13 | 13 | 13 |
| `compiler/e2e/test_knob_pinning.py` | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |  | 8 |  | 8 | 8 | 8 | 8 | 7 |
| `compiler/e2e/test_matmul_coverage.py` | 49 | 48 | 48 | 48 | 48 | 48 | 48 | 48 |  | 48 |  | 48 | 48 | 48 | 48 | 38 |
| `compiler/e2e/test_ops_vs_torch.py` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |  | 6 |  | 6 | 6 | 6 | 6 | 6 |
| `compiler/e2e/test_pipeline.py` | 6 | 6 | 6 | 6 | 6 | 6 | 3 | 3 |  | 3 |  | 6 | 6 | 6 | 3 | 3 |
| `compiler/e2e/test_program_rebind.py` | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 3 |
| `compiler/e2e/test_reduce_coverage.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/e2e/test_warp_specialize_deadlock.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/forms/test_answers.py` | 15 | 14 | 14 | 12 |  |  |  |  |  |  |  |  |  |  |  | 2 |
| `compiler/forms/test_forms.py` | 1 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  | 1 | 1 | 1 |  |  |
| `compiler/forms/test_layer_seeds.py` | 2 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_normal_form_is_final.py` | 4 | 3 | 3 | 3 | 2 | 2 |  |  |  |  |  | 2 | 2 | 2 |  |  |
| `compiler/forms/test_one_table_one_form.py` | 3 | 3 | 3 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_order.py` | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_respell_expressions.py` | 6 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_respell_loops.py` | 4 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_respell_reductions.py` | 2 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_scoped_cse.py` | 5 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_settles.py` | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  |  |  |  | 1 |  |  |
| `compiler/forms/test_typed_forms.py` | 1 | 1 |  | 1 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/forms/test_unroll.py` | 10 | 2 | 2 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/ir/loop/test_joined_subroutines.py` | 1 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  | 1 | 1 | 1 |  |  |
| `compiler/ir/loop/test_order_of_stores.py` | 7 | 7 | 7 | 7 | 7 |  |  |  |  |  |  |  |  | 7 |  |  |
| `compiler/ir/loop/test_runner_cache.py` | 3 | 3 | 3 | 3 | 3 | 3 |  |  |  |  |  | 3 | 3 | 3 |  |  |
| `compiler/ir/loop/test_splicer.py` | 30 | 30 | 30 | 29 | 1 | 28 |  |  | 1 |  |  | 28 | 28 | 1 |  |  |
| `compiler/ir/loop/test_step_value.py` | 6 | 3 | 2 | 2 | 3 |  |  |  |  |  |  |  |  | 2 |  |  |
| `compiler/ir/loop/test_subroutine.py` | 3 | 3 | 2 | 3 | 1 | 1 | 1 |  |  | 1 | 1 | 2 | 1 | 1 |  |  |
| `compiler/ir/pure/test_fold.py` | 36 | 2 |  |  |  |  |  |  |  | 2 | 2 |  |  |  |  |  |
| `compiler/ir/pure/test_lambda.py` | 19 | 2 |  |  |  |  |  |  |  | 2 | 2 |  |  |  |  |  |
| `compiler/ir/pure/test_twist.py` | 4 | 1 |  |  |  |  |  |  |  | 1 | 1 |  |  |  |  |  |
| `compiler/ir/schedule/test_classic.py` | 46 | 42 | 4 | 4 | 4 | 4 | 42 | 4 |  | 10 | 10 | 4 | 4 | 4 | 4 |  |
| `compiler/ir/stmt/test_integer_elementwise.py` | 14 | 7 | 4 | 3 | 3 | 3 |  |  |  |  |  | 3 | 3 | 3 |  | 3 |
| `compiler/ir/stmt/test_protocol.py` | 13 | 2 | 2 |  |  |  |  |  | 1 |  |  |  |  |  |  |  |
| `compiler/ir/stmt/test_raw_bodies.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/ir/stmt/test_select_branches.py` | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  | 1 |
| `compiler/ir/stmt/test_text.py` | 4 | 3 | 3 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/ir/test_carried_state.py` | 13 | 13 | 12 | 11 | 13 | 13 | 8 | 6 | 13 | 8 | 6 | 6 | 13 | 11 | 6 | 2 |
| `compiler/ir/test_dynamic_shapes.py` | 24 | 23 | 23 | 23 | 17 | 17 | 16 | 16 |  | 16 |  | 17 | 17 | 17 | 16 | 16 |
| `compiler/ir/test_graph.py` | 33 | 8 | 1 |  |  |  | 7 |  |  |  |  |  |  |  |  | 1 |
| `compiler/ir/test_graph_splice.py` | 5 | 5 |  |  |  |  | 5 |  |  |  |  |  |  |  |  |  |
| `compiler/ir/test_graph_structural_key.py` | 16 | 12 | 10 |  |  |  | 2 |  |  |  |  |  |  |  |  |  |
| `compiler/ir/test_hints.py` | 13 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  | 1 | 1 | 1 |  |  |
| `compiler/ir/test_kernel_wire.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 1 | 4 | 1 | 4 | 4 | 4 | 4 | 4 |
| `compiler/ir/test_loop_op.py` | 26 | 24 | 24 | 21 |  |  | 2 |  |  |  |  |  |  |  |  |  |
| `compiler/ir/test_provenance.py` | 12 | 2 | 2 | 2 | 2 | 2 |  |  |  |  |  | 2 | 2 | 2 |  |  |
| `compiler/ir/test_tile_decode.py` | 7 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  | 1 |
| `compiler/ir/test_wire.py` | 11 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/ir/tile/test_digits_one_axis.py` | 3 | 3 | 3 | 3 | 3 | 1 | 3 | 1 |  | 3 | 3 | 1 | 1 | 3 | 1 | 1 |
| `compiler/ir/tile/test_fold_loop_stores.py` | 10 | 8 | 8 | 8 | 8 | 4 | 8 | 4 | 1 | 8 | 8 | 4 | 4 | 8 | 4 | 3 |
| `compiler/ir/tile/test_fold_over_loops.py` | 5 | 5 | 5 | 5 | 5 | 3 | 5 | 3 | 1 | 5 | 5 | 3 | 3 | 5 | 3 | 2 |
| `compiler/ir/tile/test_fold_rename.py` | 1 | 1 |  |  |  |  |  |  |  | 1 | 1 |  |  |  |  |  |
| `compiler/ir/tile/test_identity_key.py` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |  |  |  | 6 | 6 | 6 | 6 |  |
| `compiler/ir/tile/test_normalize.py` | 50 | 46 | 11 | 10 | 10 | 9 | 45 | 9 | 2 | 23 | 22 | 9 | 9 | 10 | 9 | 1 |
| `compiler/ir/tile/test_operand_edges.py` | 17 | 4 | 4 | 4 | 4 |  | 4 |  |  | 4 | 4 |  |  | 4 |  |  |
| `compiler/ir/tile/test_path_codec.py` | 3 | 3 |  |  |  |  |  |  |  | 3 | 3 |  |  |  |  |  |
| `compiler/ir/tile/test_scan_observer.py` | 9 | 8 | 1 | 1 | 1 |  | 1 |  |  | 8 | 8 |  |  | 1 |  |  |
| `compiler/ir/tile/test_structural_dump.py` | 19 | 13 |  |  |  |  | 5 |  |  | 12 | 12 |  |  |  |  |  |
| `compiler/ir/tile/test_structural_key.py` | 8 | 8 | 1 |  |  |  | 8 |  |  | 4 | 4 |  |  |  |  |  |
| `compiler/loader/test_exl3.py` | 47 | 23 | 6 | 6 | 6 | 6 | 23 | 6 | 1 | 6 | 1 | 6 | 6 | 6 | 6 | 5 |
| `compiler/loader/test_quant.py` | 116 | 58 | 3 | 3 | 3 | 3 | 58 | 2 | 1 | 2 | 1 | 3 | 3 | 3 | 2 | 1 |
| `compiler/loader/test_synthesize.py` | 6 | 3 |  |  |  |  | 3 |  |  |  |  |  |  |  |  |  |
| `compiler/passes/test_approximate_math.py` | 8 | 8 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 8 |
| `compiler/passes/test_batched_matvec_unit_row.py` | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |  | 8 |  | 8 | 8 | 8 | 8 | 8 |
| `compiler/passes/test_bind_scalar_constants.py` | 9 | 9 | 9 | 9 | 4 | 4 | 4 | 3 |  | 2 |  | 4 | 4 | 4 | 3 | 2 |
| `compiler/passes/test_carried_cut.py` | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 5 | 9 | 5 | 10 | 10 | 10 | 10 | 5 |
| `compiler/passes/test_carried_fragments.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/passes/test_carry_split.py` | 19 | 19 | 18 | 19 | 19 | 19 | 18 | 18 | 19 | 12 | 12 | 18 | 19 | 18 | 18 | 5 |
| `compiler/passes/test_chunk_early_stop.py` | 8 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_chunk_loop.py` | 2 | 2 | 2 | 2 | 2 | 2 |  |  |  |  |  | 2 | 2 | 2 |  |  |
| `compiler/passes/test_chunk_position_mask.py` | 13 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 1 | 9 | 1 | 11 | 11 | 11 | 11 | 8 |
| `compiler/passes/test_chunk_staging_groups.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/passes/test_classic_schedule_domains.py` | 41 | 35 | 4 | 5 | 5 | 4 | 35 | 3 |  | 8 | 6 | 4 | 4 | 5 | 3 | 3 |
| `compiler/passes/test_compose_indexmaps.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_compose_walk.py` | 15 | 12 | 12 | 12 | 12 | 12 | 12 | 6 | 12 | 11 | 11 | 6 | 12 | 12 | 6 | 2 |
| `compiler/passes/test_constant_as_expression.py` | 13 | 13 | 13 | 13 | 13 | 13 |  |  |  |  |  | 13 | 13 | 13 |  |  |
| `compiler/passes/test_conv1d_einsum_rules.py` | 13 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |  | 7 |  | 7 | 7 | 7 | 7 | 7 |
| `compiler/passes/test_cut_forks.py` | 66 | 65 | 64 | 63 | 64 | 63 | 65 | 63 | 59 | 53 | 41 | 63 | 63 | 63 | 63 | 31 |
| `compiler/passes/test_cut_pieces.py` | 48 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 45 | 27 | 22 | 47 | 47 | 47 | 47 | 7 |
| `compiler/passes/test_cut_unread_component.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  |
| `compiler/passes/test_cut_workspace_boundary_store.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  |
| `compiler/passes/test_decompose_rules.py` | 65 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  | 1 | 1 | 1 |  |  |
| `compiler/passes/test_delegate_zero_init.py` | 4 | 4 |  |  |  |  |  |  |  |  |  |  |  |  |  | 4 |
| `compiler/passes/test_f32_product_atoms.py` | 12 | 11 | 5 | 5 | 5 | 5 | 11 | 5 |  | 6 |  | 5 | 5 | 5 | 5 | 5 |
| `compiler/passes/test_flat_indices.py` | 7 | 5 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 5 |
| `compiler/passes/test_fp8_block_staged.py` | 10 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 7 |  | 7 | 7 | 7 | 7 | 6 |
| `compiler/passes/test_fp8_coop_run.py` | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 3 |
| `compiler/passes/test_fp8_mma.py` | 15 | 9 | 2 | 2 | 2 | 2 | 9 | 2 |  | 5 | 3 | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_fp8_operand_binding.py` | 21 | 9 | 1 | 1 | 1 | 1 | 9 | 1 |  | 9 | 8 | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_fp8_staged.py` | 11 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |  | 5 |  | 5 | 5 | 5 | 5 | 5 |
| `compiler/passes/test_fuse_split_free_axes.py` | 21 | 16 | 11 | 11 | 3 | 3 | 8 | 3 |  | 5 | 5 | 3 | 3 | 3 | 3 |  |
| `compiler/passes/test_fusion_rules.py` | 63 | 63 | 63 | 63 | 62 | 62 | 4 | 2 | 1 | 2 |  | 62 | 62 | 62 | 2 | 1 |
| `compiler/passes/test_grouped_decode_attention.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 2 |  | 4 | 4 | 4 | 4 | 2 |
| `compiler/passes/test_guard_reductions.py` | 4 | 2 |  | 2 | 2 |  |  |  |  |  |  |  |  | 2 |  | 2 |
| `compiler/passes/test_identical_kernels_share_a_source.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_interleave_loads.py` | 15 | 10 |  |  |  |  |  |  |  |  |  |  |  |  |  | 10 |
| `compiler/passes/test_kept_value.py` | 18 | 18 | 18 | 18 | 18 | 17 | 17 | 17 | 13 | 12 | 8 | 17 | 17 | 18 | 17 | 6 |
| `compiler/passes/test_kernel_rewrites_scan_once.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_layout_forks.py` | 13 | 13 | 13 | 13 | 13 | 10 | 13 | 8 | 7 | 10 | 10 | 8 | 8 | 13 | 10 |  |
| `compiler/passes/test_masked_edge_fill.py` | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_maximal_fusion.py` | 23 | 22 | 22 | 22 | 22 | 22 | 4 | 3 | 1 | 1 |  | 22 | 22 | 22 | 3 | 1 |
| `compiler/passes/test_merge_select_loads.py` | 2 | 1 |  | 1 | 1 |  |  |  |  |  |  |  |  | 1 |  | 1 |
| `compiler/passes/test_move_catalog.py` | 13 | 11 | 6 | 6 | 6 | 6 | 11 | 6 | 1 | 7 | 4 | 6 | 6 | 6 | 6 |  |
| `compiler/passes/test_nested_tile_refusal.py` | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 5 |  | 9 | 6 | 9 | 9 | 9 | 5 | 3 |
| `compiler/passes/test_nvfp4_encode.py` | 5 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_nvfp4_staged.py` | 53 | 22 | 16 | 16 | 16 | 16 | 22 | 16 | 5 | 16 |  | 16 | 16 | 16 | 16 | 15 |
| `compiler/passes/test_nvfp4_w4a4.py` | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 13 | 1 | 7 |  | 15 | 15 | 15 | 13 | 7 |
| `compiler/passes/test_one_form_per_computation.py` | 2 | 2 | 2 | 2 | 2 | 2 |  |  |  |  |  | 2 | 2 | 2 |  |  |
| `compiler/passes/test_pipeline_semantics.py` | 14 | 14 | 14 | 14 | 14 | 14 | 2 | 2 |  | 2 |  | 14 | 14 | 14 | 2 | 2 |
| `compiler/passes/test_placement_routing.py` | 8 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 4 | 6 |  | 7 | 7 | 7 | 7 | 4 |
| `compiler/passes/test_range_is_a_coordinate.py` | 7 | 7 | 7 | 7 | 7 | 7 |  |  |  |  |  | 7 | 7 | 7 |  |  |
| `compiler/passes/test_ranges.py` | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 8 | 5 |  | 9 | 9 | 9 | 9 | 4 |
| `compiler/passes/test_recurrence_realizations.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_reduce_tier_chain.py` | 14 | 14 |  |  |  |  | 14 |  |  |  |  |  |  |  |  |  |
| `compiler/passes/test_reduce_tier_ilp.py` | 4 | 3 | 1 | 1 | 1 |  | 1 |  |  | 1 | 1 |  |  | 1 |  | 2 |
| `compiler/passes/test_reg_epilogue_dtype.py` | 12 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/passes/test_resident_state.py` | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 5 |
| `compiler/passes/test_roll_recurrence.py` | 65 | 62 | 61 | 62 | 61 | 59 | 54 | 53 | 34 | 42 | 39 | 59 | 59 | 61 | 53 | 29 |
| `compiler/passes/test_row_loads.py` | 4 | 3 | 2 | 3 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/passes/test_row_sweep_reform.py` | 19 | 19 | 15 | 15 | 15 |  | 19 |  |  | 15 | 15 |  |  | 15 |  |  |
| `compiler/passes/test_row_varying_b_operand.py` | 5 | 1 |  |  |  |  | 1 |  |  |  |  |  |  |  |  |  |
| `compiler/passes/test_scatter_beside_a_sweep.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `compiler/passes/test_schedule_space_separation.py` | 10 | 9 | 9 | 9 | 9 | 9 | 9 |  |  | 9 | 9 | 9 | 9 | 9 |  |  |
| `compiler/passes/test_schedule_walk.py` | 20 | 20 | 10 | 10 | 10 | 10 | 20 | 10 |  | 12 | 4 | 10 | 10 | 10 | 10 | 9 |
| `compiler/passes/test_seam_past_a_recurrence.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 1 | 4 | 4 | 4 | 4 | 3 |
| `compiler/passes/test_share_rescale_exponential.py` | 10 | 7 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 7 |
| `compiler/passes/test_shared_carry.py` | 20 | 20 | 19 | 20 | 20 | 20 | 19 | 19 | 20 | 17 | 18 | 19 | 20 | 20 | 19 | 16 |
| `compiler/passes/test_shared_constant_cone.py` | 10 | 8 | 5 | 5 | 1 | 1 | 4 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_spell_composites.py` | 3 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  | 2 |
| `compiler/passes/test_spell_store_rounding.py` | 9 | 9 | 9 | 9 | 3 | 3 | 1 | 1 | 1 | 1 |  | 3 | 3 | 3 | 1 |  |
| `compiler/passes/test_splice_twisted.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  |
| `compiler/passes/test_split_fresh_kernels.py` | 25 | 23 | 23 | 23 | 23 | 23 | 23 | 21 | 3 | 22 | 3 | 21 | 23 | 23 | 21 | 9 |
| `compiler/passes/test_split_invariant_divides.py` | 5 | 5 |  | 1 |  |  |  |  |  |  |  |  |  |  |  | 5 |
| `compiler/passes/test_spread_one_cell.py` | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 | 1 | 3 | 3 | 3 | 3 | 2 |
| `compiler/passes/test_structural_features.py` | 20 | 5 | 5 | 5 | 5 | 4 | 4 |  |  |  |  | 4 | 4 | 5 |  |  |
| `compiler/passes/test_subroutine_seams.py` | 16 | 16 | 12 | 16 | 16 | 12 | 12 |  | 11 | 12 | 12 | 12 | 12 | 12 | 11 |  |
| `compiler/passes/test_sweep_tile.py` | 12 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 9 | 11 | 7 | 11 | 11 | 11 | 11 | 7 |
| `compiler/passes/test_swept_root_tile_refusal.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  |  | 1 | 1 | 1 | 1 | 1 |  |  |
| `compiler/passes/test_symbolic_split.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 1 | 2 | 2 | 2 | 2 | 1 |
| `compiler/passes/test_sync_transport.py` | 8 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_total_lift.py` | 21 | 20 | 20 | 20 | 20 | 18 | 20 | 17 | 2 | 4 | 3 | 17 | 17 | 20 | 18 |  |
| `compiler/passes/test_twisted_rewrite.py` | 20 | 15 | 15 | 15 | 15 | 8 | 15 | 8 |  | 9 | 7 | 8 | 8 | 15 | 8 | 1 |
| `compiler/passes/test_unroll_by_size.py` | 9 | 9 |  |  |  |  |  |  |  |  |  |  |  |  |  | 9 |
| `compiler/passes/test_unroll_loops.py` | 13 | 13 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 13 |
| `compiler/passes/test_untiled_grid_axis.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/passes/test_volta_mma.py` | 30 | 23 | 23 | 23 | 23 | 23 | 23 | 23 |  | 23 |  | 23 | 23 | 23 | 23 | 21 |
| `compiler/passes/test_warp_eligible.py` | 3 | 3 | 2 | 2 | 2 | 2 | 3 | 2 |  | 2 |  | 2 | 2 | 2 | 2 |  |
| `compiler/passes/test_wgmma_mma.py` | 11 | 6 | 1 | 1 | 1 | 1 | 6 | 1 |  | 1 |  | 1 | 1 | 1 | 1 |  |
| `compiler/passes/test_wgmma_pipeline.py` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |  | 5 |  | 5 | 5 | 5 | 5 | 5 |
| `compiler/pipeline/search/db/test_db.py` | 25 | 1 | 1 |  |  |  | 1 |  |  |  |  |  |  |  |  |  |
| `compiler/pipeline/search/db/test_export.py` | 20 | 20 | 20 | 20 | 20 | 16 | 20 | 16 | 14 | 16 | 13 | 16 | 16 | 20 | 16 | 10 |
| `compiler/pipeline/search/db/test_measured_groups.py` | 13 | 12 |  | 12 | 12 |  | 12 |  |  |  |  |  |  | 12 |  |  |
| `compiler/pipeline/search/policy/test_greedy.py` | 21 | 20 | 20 | 13 | 13 | 13 | 20 | 10 | 12 | 13 | 12 | 10 | 10 | 13 | 13 | 2 |
| `compiler/pipeline/search/prior/test_fit_cv.py` | 19 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |  | 5 |  | 5 | 5 | 5 | 5 | 5 |
| `compiler/pipeline/search/prior/test_reproduction.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| `compiler/pipeline/search/test_autotune.py` | 9 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  |
| `compiler/pipeline/search/test_bench_record.py` | 2 | 2 | 2 | 1 | 1 | 1 | 2 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/pipeline/search/test_candidates.py` | 10 | 7 | 7 | 6 | 6 | 6 | 7 | 6 | 1 | 6 | 1 | 6 | 6 | 6 | 6 | 6 |
| `compiler/pipeline/search/test_coop_run_rows.py` | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  |
| `compiler/pipeline/search/test_evidence.py` | 10 | 9 | 9 | 1 | 1 | 1 | 9 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/pipeline/search/test_golden.py` | 21 | 16 | 16 | 12 | 12 | 12 | 16 | 12 | 10 | 10 | 10 | 12 | 12 | 12 | 12 | 9 |
| `compiler/pipeline/search/test_pins.py` | 12 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 | 4 | 4 |  |  | 4 | 4 |  |
| `compiler/pipeline/search/test_ranking.py` | 6 | 5 | 1 | 1 | 1 | 1 | 5 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `compiler/pipeline/test_dump.py` | 15 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 1 |
| `compiler/pipeline/test_fork.py` | 11 | 1 |  | 1 | 1 |  | 1 |  |  |  |  |  |  | 1 |  |  |
| `compiler/pipeline/test_kernel_cache.py` | 3 | 3 | 2 | 2 | 2 | 2 | 3 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 3 |
| `compiler/pipeline/test_lowering_error_guardrail.py` | 23 | 22 | 8 | 9 | 9 | 8 | 22 | 8 |  | 8 |  | 8 | 8 | 9 | 8 | 16 |
| `compiler/pipeline/test_resolve.py` | 7 | 6 | 6 | 6 | 6 | 6 | 6 | 5 | 1 | 5 | 1 | 6 | 6 | 6 | 5 | 1 |
| `compiler/pipeline/test_rule_diff.py` | 8 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/pipeline/test_strategies.py` | 10 | 9 | 9 | 9 | 8 | 8 | 3 | 2 |  | 2 |  | 8 | 8 | 8 | 2 | 2 |
| `compiler/ptx/test_corpus.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/ptx/test_pipeline.py` | 5 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 3 |
| `compiler/realization/test_helpers.py` | 5 | 4 | 4 | 4 | 4 | 4 | 3 | 3 | 2 | 3 | 2 | 4 | 4 | 4 | 3 | 3 |
| `compiler/realization/test_realization.py` | 5 | 5 | 5 | 5 | 5 | 4 | 5 | 4 | 1 | 5 | 2 | 4 | 4 | 5 | 4 | 4 |
| `compiler/test_specialize.py` | 8 | 3 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `compiler/test_terms.py` | 6 | 2 |  |  |  |  |  |  |  | 2 | 2 |  |  |  |  |  |
| `compiler/trace/test_dit.py` | 5 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  | 1 | 1 | 1 |  |  |
| `compiler/trace/test_huggingface.py` | 53 | 11 | 2 | 2 | 2 | 2 | 11 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `compiler/trace/test_torch.py` | 92 | 24 | 24 | 24 | 24 | 24 | 3 | 3 |  | 3 |  | 24 | 24 | 24 | 3 | 3 |
| `scripts/test_bench_block.py` | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_coded_head.py` | 9 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 2 |  | 3 | 3 | 3 | 3 | 2 |
| `serving/generation/test_gen_capture_gpu.py` | 7 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |  | 5 |  | 5 | 5 | 5 | 5 | 5 |
| `serving/generation/test_gen_gdn_state_indices.py` | 5 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_gen_mtp_shim.py` | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_gen_plan_template_cache.py` | 7 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `serving/generation/test_gen_prefill_device_gpu.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_gen_runner.py` | 23 | 7 | 6 | 6 | 6 | 6 | 7 | 6 |  | 4 |  | 6 | 6 | 6 | 6 | 4 |
| `serving/generation/test_gen_runner_deepseek_gpu.py` | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |  | 4 |  | 4 | 4 | 4 | 4 | 4 |
| `serving/generation/test_gen_runner_gdn_gpu.py` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |  | 6 |  | 6 | 6 | 6 | 6 | 6 |
| `serving/generation/test_gen_runner_gpu.py` | 35 | 27 | 27 | 27 | 27 | 27 | 27 | 27 |  | 27 |  | 27 | 27 | 27 | 27 | 27 |
| `serving/generation/test_gen_suppress_tokens.py` | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_generate_gpu.py` | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_generate_loop.py` | 7 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_runner_batched_gpu.py` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `serving/generation/test_vision_tower.py` | 5 | 3 | 2 | 2 | 2 | 2 | 3 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `serving/generation/test_vision_tower_gpu.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_vllm_plugin_mtp_gpu.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/generation/test_vllm_plugin_qwen4_exp_gpu.py` | 7 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |  | 2 |  | 2 | 2 | 2 | 2 | 2 |
| `serving/native/test_batch_gpu.py` | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |  | 9 |  | 9 | 9 | 9 | 9 | 9 |
| `serving/native/test_generation_gpu.py` | 11 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |  | 10 |  | 10 | 10 | 10 | 10 | 10 |
| `serving/native/test_images_gpu.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/native/test_launch.py` | 12 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |  | 6 |  | 6 | 6 | 6 | 6 | 6 |
| `serving/native/test_prepare.py` | 29 | 12 | 12 | 12 | 12 | 12 | 12 | 12 |  | 12 |  | 12 | 12 | 12 | 12 | 12 |
| `serving/native/test_vision.py` | 5 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/test_attention_split_gpu.py` | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |  | 3 |  | 3 | 3 | 3 | 3 | 3 |
| `serving/test_expert_sharding.py` | 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 | 1 | 1 |
| `serving/test_moe_split.py` | 35 | 2 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  |
| `serving/test_serve_command.py` | 54 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |  | 14 |  | 14 | 14 | 14 | 14 | 14 |
| `serving/test_small_models_lower.py` | 1 | 1 | 1 | 1 | 1 | 1 | 1 |  |  |  |  | 1 | 1 | 1 |  |  |
| `serving/test_twin_layouts.py` | 10 | 6 | 6 | 4 | 4 | 3 | 6 | 3 | 2 | 3 | 3 | 3 | 3 | 4 | 3 | 2 |
| `serving/test_twins_coded.py` | 35 | 28 | 5 | 5 | 5 | 5 | 28 | 5 |  | 3 |  | 5 | 5 | 5 | 5 | 3 |

### The rebuild order

Ordered by how many tests each step brings back, as far as what each one needs allows. The table of "Tests by entry
point" has the counts.

1. **Carried through as written.** The question whether a kernel is inside the theory, and the answer that hands it back
   as it is, under the hash of its text (the next section). A `LoopOp` cannot be constructed without a form, and a cache
   write stores at a loaded position, so this stands ahead of the first real model. No test is whole on it alone.
2. **The meaning, read off a body as it is given, calls included.** 104 tests. The three readers start from
   `written_out` and `loops_in_their_digits`, and `stores.rs` compares cells with `operations`. All three functions are
   gone. So the readers need a meaning that reads through calls and divisions by itself. With the body writer behind it,
   `written_out`, `expand_calls` and `loops_in_their_digits` come back, and `normalize_body` for a kernel with no
   repeated work.
3. **The fingerprint, the exact identity first.** 338 more with the exact identity and the kernel name, for one
   function. Then the name of a subroutine (`canonical_subroutine`, which the lowering of a scan asks for ahead of
   fusion) and the names of schedule sites and kept buffers: 91 more. The clustered identity can wait. The buffers in
   role order are part of it: a stored bind and the arguments of a compiled kernel follow them.
4. **Names, then levels, then states.** They give the second layer of `normalize_body`, then `stored_values_in_place`,
   `stored_subroutine` and `steps_written_out`, which fusion's join calls for every region: no fused kernel stands
   before all three are back. 330 more.
5. **`reductions_outlined`,** for the cut. 342 more.
6. **`optimize_body`.** 976 more: every test that goes past the Tile stage to a kernel body. It waits on none of the
   rest: no identity reads such a body, and the theory does not reach it. So it can go beside steps 2 to 5, and should
   be done by the end of step 5, or those 976 wait on it alone. Its open question is what it is made of now.
7. **The restamp.** Every identity and every site name moves: the version of the tune DB, the pinned identities, the
   goldens, the corpus, the candidate files, the dataset and the weights. The keys keep their format, and only the hex
   in them is new.

Two orders inside this are tied to each other. `levels.rs` takes its axes in the order of the buffers' roles, and the
roles come from the fingerprint, so step 3 stands ahead of the levels. The fingerprint in turn must not read the body
the levels write, or the form and the identity would each wait on the other.

### The text hash of a kernel outside the theory

The decision of the owner, as the session that started this one passed it on: a kernel outside the theory takes "just a
text hash or something simple" as its identity: a store at a loaded index, a store a loop repeats at one cell, two
stores that may fill one cell, a loop over a window, a launched kernel.

No identity of a body was a hash of its text before the deletion. Every kernel took the hash of its numbered values,
through `written_out` and `operations`, and that part is gone with them. So there was no such part to leave in place in
`identity.rs`. What a text hash needs stands, and nothing was put back for it:

- **The text:** `body_text` in the crate, `str(body)` in Python.
- **The hash:** `digest` in `emmy/compiler/structural.py`, a sha256 of texts. In the crate `blake3` is in use, and
  `sha2` is still a dependency that nothing uses now.
- **The buffers renamed by position:** `Subroutine::with_buffers`. The deleted naming of a subroutine did a text hash
  this way, the one there was: it wrote the buffers as `_b0`, `_b1` and hashed the text, to keep one object for each
  definition.
- **A launched kernel once it is PTX:** `CudaOp.identity_key` hashes the code and the launch sizes. It stands and works
  as before.
- **An op with no body:** `kernel_name` falls back on a hash of its `repr`. It stands too.

What a plain hash of the text would get wrong, each a small thing to decide and none decided here:

- **Names are in the text.** The cache write of layer 3 and of layer 4 read other buffers, so they would be two kernels,
  compiled twice and measured apart. Buffers, loops and values renamed in the order they are first met make them one.
  That order is also the order of the roles that `Identified.arguments` has to give.
- **The types of the buffers are not in the text.** They come in as `colors` and go into the hash beside it.
- **A size hint is in the text** (`~512` behind an extent), and was in no identity. Left in, one kernel hinted at two
  sizes is two.
- **The clustered identity** of such a kernel is its exact one, unless operations are replaced ahead of the text.
- **`Body.exact_hash` is no substitute.** It has 64 bits, reads the hint too, and comes from the standard hasher, whose
  result may change with the Rust version. It is made for a memo inside one process.

### Tests that fail

Crate tests: `emmy-ir` 127 pass and 43 fail, `tests/cases.rs` 1 passes and 4 fail, one is ignored as before. All 47
failures say "not built". Before the deletion 1 failed, the comparison cases. `emmy-pure` and `emmy-ptx` pass whole, 151
tests.

Python: 2,181 test functions in 237 files, counted in "Tests by entry point". No test file fails at import: what the
files build at module level is statements, expressions, axes, graphs of tensor ops and parsed text, and none of it takes
a form. `pytest --collect-only` was not run on the suite. The tests that should stay green are those of expressions and
dtypes, those under `ptx` that compile Kernel IR text straight to PTX, and nearly all of `provisioning`, `deploy`,
`recipe`, `benchmark`, `commands` and `scripts`.

Not certain from reading: tests of a refusal that expect any exception would pass on `NotBuilt`.

### Sentences of `AGENTS.md` that are no longer true

In "Normalization Carries No Knob" the principle stands: no knob, no pin, no evidence, no size, cost or speed. These
descriptions do not:

- "It is two layers" up to "both", and all that follows on the layers: the first, the rule for what is a subroutine, the
  roll as the first step, the chain among the values and the statements, the copies, each nest as one loop, the rule's
  last layer.
- "A reader that needs every operation (the Tile lift, the host runner) takes `written_out`", and the same for
  `expand_calls`, `reductions_outlined`, `stored_subroutine`, `stored_values_in_place`, `steps_written_out` and
  `loops_in_their_digits`: the names stand and answer "not built".
- "A Kernel IR body takes its optimizing steps alone (`optimize_body`: ...)": the same.
- "Every step of the crate's `normalize` module runs inside `normalize_body` or `written_out`": the module holds
  readers, and no step.
- "The rule reads the kernel written out, so the subroutines a body was given decide nothing": true again only when the
  readers do it.

Elsewhere: in "Prerequisites", `EMMY_DUMP_DIR`, "A kernel's name is `k_` and the first 12 hex digits of its exact
identity" holds once the fingerprint is the identity. "The normal form, held as data" says the form gates and the crate
test replay the cases: they do, and fail. "What still catches a wrong kernel is never listed: the realization corpus,
and the form gates" is empty until a kernel lowers.

### Corners the new design has no answer for

The deleted code holds corner cases, most written down in a comment after a wrong kernel. The record of all four parts
of it has 1,350 entries, and every quote in it was checked against the code; it stands in the notes shared by the
sessions of this work and not in the repository. These 95 are the ones that `plans/straight-line.md` and the proofs do
not speak of, as far as reading them tells. Whether each is still needed is not judged here, and the list is open: what
is missing goes in. Each gives the file and the function it stood in at `d3819253f`, the comment, the case, and the test
that holds it. A test named with `::` is a crate test, and those of deleted files went with them.

#### Types and rounding

A term has no type yet, and the hash run has to say at which type each operation computes.

- **A byte must not meet a byte before it meets the type of the sum.** `normalize/canonical.rs`, `spelled_sum`. "An
  operation reads its operands at their own types: a byte negated alone, or two added, wrap at the byte's width before
  they meet the type of the sum." `x + y + z` with bytes `x`, `y` and a float `z`. Spelled `x + y + z` the first
  addition wraps at 256. So the sum opens with `z`, or with a float offset (`0.5 - x`), or with a float-scaled term.
  Held by: `tests/compiler/forms/answers/reviewed.loop` (`two bytes a float literal meets first`, `a byte sum and a
  byte product a float literal meets after them`, `two bytes a float value meets first`, `the negation of a byte`).
- **`2 * x` of a byte in a wider integer sum is spelled `x + x`.** `normalize/canonical.rs`, `spelled_sum`. "an
  integer literal gives a product no type, so `2 * x` of a byte inside a sum of a wider type would wrap at the byte's
  width." In an i32 sum `z + 2 * x` with a byte `x`, the byte is added twice instead. A coefficient of `n` gives `n`
  terms; the code has no limit on `n`. Held by: `tests/compiler/forms/answers/reviewed.loop` (`a byte total subtracted
  from a negated integer`, `a byte and an integer summed and negated`) are near;
  `tests/compiler/forms/test_typed_forms.py`.
- **A quotient of coordinates is an integer even inside a value.** `normalize/canonical.rs`, `integers`. "it is an
  index's wherever it stands, and stays one where its coordinates leave it. `(j + 3 - j) / 2` is 1." In a float value,
  `(j + 3 - j) / 2` floors to 1, not 1.5, because it once read a coordinate. The class is decided before the
  coordinates cancel. Held by: `tests/compiler/forms/cases/quotient_in_a_value_whose_coordinate_cancels.loop`,
  `tests/compiler/forms/cases/quotient_in_a_test_whose_coordinate_cancels.loop`,
  `tests/compiler/forms/cases/quotient_in_a_test_over_a_multiple.loop`,
  `tests/compiler/forms/cases/quotient_of_a_flat_index_in_a_value.loop`.
- **Dropping `+ 0.0` or `* 1.0` must not change the type.** `normalize/fold.rs`, `fold_neutral_operands`. "The type
  must stay what it is. A float literal makes an operation over integers a float one, and a typed constant gives it
  its width, so an operation another type comes of stays as written." `n + 0.0` with an integer `n` is a float. `h +
  z` with an f16 `h` and an f32 `z = 0` is f32. Both stay. Held by:
  `tests/compiler/forms/cases/typed_zero_added_to_a_narrower_value.loop`,
  `tests/compiler/forms/cases/typed_zero_added_to_a_value_of_its_type.loop`,
  `tests/compiler/forms/cases/float_one_times_an_integer.loop`,
  `tests/compiler/forms/cases/operation_on_its_neutral_value.loop`.
- **An update commutes only where its term has the accumulator's own type.** `order.rs`, `commuting_update`. "its term
  is of the accumulator's type under `types` (so no conversion rounds it on the way in)" `f16 s <- add(s, x)` with an
  f32 `x` rounds at each update. Two such updates in the other order give another value, so they keep their order.
  Held by: `tests/compiler/forms/cases/sum_rounded_to_a_narrower_type.loop`,
  `tests/compiler/forms/answers/commuting_runs.loop`.
- **The number of trips must be exact at `f32`.** `normalize/sums.rs`, `number_of_trips`. "How many trips `l` takes,
  where it states a number of them, two at least, that a value can be taken exactly." A loop of 16,777,217 trips has
  no exact `f32` count, so the sum stays a loop. A loop with a step, an unroll mark or a window stays too. Held by: no
  test found
- **A number leaves a sum only at f32.** `normalize/definitions.rs`, `signs_outwards`. "A number that what a sum folds
  is taken by stands behind the sum as the sign does, where both are `f32`: the sum of `2.0 * x` is twice the sum of
  `x`, up to the rounding of the product." Both the product and what it scales must be f32. At f16 the rounding of
  `3.1 * x` is kept inside. A total of no stated type counts as f32. Held by:
  `tests/compiler/forms/cases/number_inside_or_behind_a_sum.loop`; `tests/compiler/forms/answers/reviewed.loop` (`an
  f16 product rounded ahead of its scale`, `a negative scale of an f16 value said to be f32`).
- **Moving a sign can change the sign of a zero.** `normalize/definitions.rs`, `signs_outwards`. "Rounding is
  symmetric, so both are exact but for the sign of a zero, which a reduction takes from its seed already." `(-a) * b`
  is `-(a * b)`, and the sum of `-x` is minus the sum of `x`. A sum that starts from `+0` gives `+0` where the other
  gives `-0`. This is accepted. Held by: `tests/compiler/forms/cases/sign_of_a_summed_product.loop`,
  `tests/compiler/forms/cases/product_of_two_negated_factors.loop`.
- **Float to integer and back always counts as work, equal bit counts do not.** `normalize/repeated.rs`, `narrows`. No
  comment. A change between float and integer computes, whatever the sizes. `f16` to `bf16` has the same kind and the
  same 16 bits, so this code calls it a copy, although it loses digits. (The code gives no reason.) Held by: no test
  found for `f16` to `bf16`; `tests/compiler/forms/cases/integer_difference_and_its_conversion.loop` for integers
- **A sum rounded by its one reader is taken together with the rounding.** `normalize/repeated.rs`,
  `reductions_outlined`. "A reduction is made one as its reader takes it, with the rounding to a narrower type
  ([`narrows`]) where that is its one reader." `t <- add(t, y) over k; bf16 r = t`. The subroutine ends in the
  rounding. With two readers of `t`, or with no narrowing, it ends in the sum. Held by:
  `repeated::the_cut_reads_every_reduction_as_its_reader_takes_it`,
  `tests/compiler/forms/cases/sum_rounded_to_a_narrower_type.loop`
- **An f16 sum said to be f32.** `normalize/fold.rs`, `state_types`. "Its f16 operands are converted ahead of it and
  an f16 operation inside it is a value of its own, so no spelling of the sum computes a part of it at another type."
  `f32 v = a + b` with f16 `a`, `b`. The sum computes at f32. After reordering terms, `a + b` inside a longer sum
  could compute at f16. So `a` and `b` are converted first. Held by: `tests/compiler/forms/answers/reviewed.loop` (`a
  negative scale of an f16 value said to be f32`, `integers an f16 value or a float literal meets first`);
  `tests/compiler/forms/test_typed_forms.py`.

#### Infinities and the value a fold starts from

- **A maximum's start is a stand-in and stays.** `normalize/axes.rs`, `drop_size_one_reduce_axes`. "A clamped stand-in
  (a maximum's `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral
  element." A maximum over one trip of `-inf` is `-1e30`, not `-inf`. So `maximum(-1e30, x)` is kept. Held by:
  `tests/compiler/forms/cases/one_step_maximum_read_ahead_and_behind.loop`,
  `tests/compiler/forms/answers/reviewed.loop` ("a minimum over one trip of a spelled infinity"),
  `tests/compiler/forms/settles/maximum_of_one_live_cell.loop`.
- **One trip of a maximum is not the bare value.** `normalize/sums.rs`, `Walk::trip`. "A maximum over one trip is no
  such value: it holds what the loop starts from too." `maximum(m, x4)`, where `m` is over the first four cells, and a
  one-trip maximum gives `maximum(-1e30, x4)`. The two differ at `-inf`. Held by:
  `tests/compiler/forms/answers/sum_given_in_parts.loop` ("a maximum in three parts"),
  `tests/compiler/forms/answers/reviewed.loop` ("a minimum over one trip of a spelled infinity").
- **The number a maximum starts from is dropped beside the joined one.** `normalize/sums.rs`, `under`. "What a maximum
  starts from is a number, and beside a total that starts from it that number adds nothing." `maximum(-1e30, m0, m1)`.
  The joined loop starts at `-1e30` already, so the literal is left out. For a sum nothing is dropped here. Held by:
  `tests/compiler/forms/answers/sum_given_in_parts.loop` ("a maximum in three parts"),
  `tests/compiler/forms/settles/maximum_of_one_live_cell.loop`.
- **Loaded values are finite, a spelled infinity is not.** `normalize/fold.rs`, `Infinities`. "A value a kernel loads
  or computes is taken to be finite, so an infinity added to it is that infinity, and nothing over it is nothing. An
  infinity the body spells is no such value: it keeps its exact arithmetic, so a name it may reach is never taken to
  be finite." `x + -inf` with a loaded `x` is `-inf`. `0.0 * x` is `0.0`. But where `m` may be a spelled `-inf`, `m +
  inf` and `0.0 * m` stay as they are (NaN). Held by: `tests/compiler/forms/cases/where_of_a_literal_test.loop`,
  `tests/compiler/forms/cases/one_key_softmax_weight.loop`; `tests/compiler/forms/answers/reviewed.loop` (`a choice of
  an f16 value and an infinity`, `a negative scale of an f16 value said to be f32`).
- **A maximum is never minus infinity.** `normalize/fold.rs`, `Infinities::of`. "The larger of two values is minus
  infinity only where a seed of its own is, which none is." A maximum starts from -1e30, so even over all `-inf` it is
  not `-inf`. A minimum is never `+inf`. A sum of a value that may be infinite may be either. Held by:
  `tests/compiler/forms/answers/reviewed.loop` (`a minimum over one trip of a spelled infinity`, `a maximum of no trip
  less itself`); `tests/compiler/forms/settles/maximum_of_one_live_cell.loop`.
- **A sum with an infinity that another term may cancel.** `normalize/fold.rs`, `Infinities::literal`. "a sum that
  adds an infinity is that infinity where no term may hold the other, and no times a value, or nothing over it, is
  nothing." `inf - m` where `m` may be `+inf` is not folded. `inf - x` with a loaded `x` is `inf`. A term scaled by an
  infinity also blocks the fold. A NaN offset gives NaN at once. Held by:
  `tests/compiler/forms/cases/one_step_maximum_read_ahead_of_its_update.loop` (`exp(-inf)`); no test of the blocked
  fold found.
- **A fold with a base takes part in every trip.** `normalize/ranges.rs`, `trips_left`. "A fold that goes on from
  another name takes that name again at every trip, a left-out one included." `m2 <- maximum(m1, v)` with base `m1`
  where `v` is neutral at some trips. Those trips still set `m2` from `m1`. They may not be left out. Held by: no test
  found

#### A load that may fall outside, and a loop that may take no trip

A value is not a term over loads alone where a load may only run under a test.

- **A load does not leave a loop that may take no trip.** `normalize/place.rs`, `Placer.held`. "one of a loop not
  proved to take a trip stays in it too, since a load there may read where no value is when it takes none." `for k in
  0..i - 3: x = load X[i - 4]`. At `i = 0` the loop runs no trip and `X[-4]` must not be read. A value that reads no
  memory may still leave. Held by: `tests/compiler/forms/cases/read_in_a_loop_that_may_take_no_trip.loop`;
  `tests/compiler/forms/answers/reviewed.loop` (`a negative index read out of a loop of no trips`, `a quotient read
  out of a loop of no trips`, `a constant in a loop that may take no trip`, `a call written out in a loop that may
  take no trip`).
- **A guard keeps a read inside its buffer.** `normalize/guards.rs`, `implied_guards_dropped`. "The read then stands
  at `i` at every point and not only where `p` holds, so it does only where `i` is proved inside" `X[p ? i : 0]`, read
  only by a branch under `p`. Dropping the test makes the load run at `i` everywhere, so `i` must be inside the buffer
  everywhere. Held by: `guards::tests::a_test_that_holds_a_load_inside_its_buffer_stays`;
  `tests/compiler/forms/cases/read_kept_inside_its_buffer_joined_with_its_reader.loop`,
  `tests/compiler/forms/cases/read_kept_inside_at_both_ends_joined_with_its_reader.loop`,
  `tests/compiler/forms/cases/value_read_through_a_clamp.loop`.
- **A load that does not run at every point proves nothing.** `normalize/guards.rs`, `Reads::scope`. "A loop over a
  part of its axis, and the body of a condition, run at some points alone." Inside `if b < 1` or `for i in 0..b of 4`
  the load's own index does not show how large the buffer is, so the guard stays. Held by:
  `guards::tests::a_test_that_holds_a_load_inside_its_buffer_stays`; `tests/compiler/forms/answers/reviewed.loop` (`an
  index read under its guard where the guard's branch sends it to a cell no trip takes`).
- **A subroutine is not called at every cell of its box.** `normalize/guards.rs`, `Reads::between`. "No caller is
  known to read a subroutine at every cell, so an index that reads a parameter is not known to take them." In
  `_return[b, i] = ...` the coordinates are parameters. The box may hold cells no call uses, and at those the plain
  index could be outside the buffer. Held by: `guards::tests::a_test_that_holds_a_load_inside_its_buffer_stays`
  (`_return`); `tests/compiler/forms/answers/reviewed.loop` (`an index read under its guard in a subroutine whose box
  holds cells no caller reads`).
- **A walk whose state read leaves the box of its cells is refused.** `normalize/skeleton.rs`, `recurrence`. "The
  first state of a convolution padded and then cut read its buffer one cell on, and the recurrence read its seed past
  its last cell." `y0 = tanh(S[j + 1]) * W[0]`, `y1 = tanh(y0[j]) * W[1]`. As one walk the read is `recur(t - 1, j - t
  + 1)`, which at `t = 0` is one past the last cell. This gave wrong values. Held by:
  `tests/compiler/forms/settles/state_read_one_cell_on.loop`
- **A cell no earlier step defined still holds the start.** `normalize/seeds.rs`, `module header`. "Where the test
  pins one coordinate of the cell to the step (`s + 2 == i`: step `s` defines row `s + 2`), a read at a coordinate no
  earlier step reached is what the seed holds there, and it is spelled so: a call of the seed." `v = new when s + 2 ==
  i else old`. In step `s`, `recur(s - 1, s + 2, k)` is `load T[s + 2, k]`. Held by:
  `tests/compiler/forms/cases/recurrence_reading_the_row_its_step_defines.loop`
- **A read is the start only if it is past every earlier step for sure.** `normalize/seeds.rs`, `seeded_calls`. "Steps
  before this one reached the coordinates below `step + ahead`: a read at or past it finds the seed." `recur(s - 1, k,
  j)` with `k < s + 2` may have been defined, so it stays. `recur(s - 1, i, j)` at any cell stays too. The least value
  of the gap over all ranges must be 0 or more. Held by:
  `tests/compiler/forms/cases/recurrence_reading_a_row_an_earlier_step_defined.loop`,
  `tests/compiler/forms/cases/recurrence_reading_the_row_its_step_defines.loop`

#### Order that is the meaning

Each case is a cell stored more than once, a load of a stored buffer, or a total read while it runs.

- **A load behind a store is another value than a load ahead of it.** `numbering/mod.rs`, `module`. "A read of a
  buffer the body has stored to names what was stored, so the order of effects is in the numbers of the stores." `a =
  load T[i]; T[i] = b; c = load T[i]`: `a` and `c` are two values. The order of effects is carried by the values and
  by no list. Held by: `tests/compiler/forms/cases/read_behind_a_store_of_its_cell.loop`,
  `same::tests::what_a_body_computes_reads_no_order_where_a_store_is_loaded_back`.
- **A store stores in every loop around it.** `numbering/values.rs`, `visit_statement`. "It stores in every loop
  around it, whichever its index reads." `for i in 0..8: out[0] = s`: the loop over `i` is no part of the cell and is
  still part of the store. Left out, a store repeated eight times is the store done once. Held by: no test found.
- **Equal text is not equal value if storage changed between.** `normalize/place.rs`, `PlaceKey`. "What tells two
  values apart for placement: the number applied to its coordinates, under the versions it read." `load x[0]`, then
  `x[0] = r`, then `load x[0]`. Same text, two values. Each buffer has a version that a store raises. Held by:
  `tests/compiler/forms/cases/read_behind_a_store_of_its_cell.loop`,
  `tests/compiler/forms/cases/one_cell_loaded_twice_under_one_name.loop`;
  `tests/compiler/forms/optimized/values_shared.kernel`, `tests/compiler/forms/optimized/slabs_filled.kernel`.
- **A store later in the loop reaches an earlier read on the next trip.** `normalize/place.rs`, `Placer::block`. "A
  loop's write may precede a read on a back edge; a branch has no back edge." `for k: x = load B[0]; B[0] = f(x)`. The
  read stands first in the text but sees the store of the trip before. So a loop raises the version of all it writes
  on entry. An `if` does not. Held by: `tests/compiler/forms/cases/read_in_a_loop_that_stores_its_buffer.loop`;
  `tests/compiler/forms/optimized/slabs_filled.kernel`.
- **Two stores of one cell keep their order: the last one stays.** `order.rs`, `ordering_constraints_within`. "A store
  that may store a cell one ahead of it stores stands behind that one: the one given last stores that cell last."
  `out[i] = a` for all `i`, then `out[0] = b`. Cell 0 must hold `b`. The order of the stores is the meaning here. Held
  by: no test found.
- **Two stores that may fill one cell keep the order they were given.** `normalize/siblings.rs`, `in_step`. "Two
  stores that may fill one cell run in the order they were given, and share no loop." `b[j] = x[j]` over eight, then
  `b[7 - k] = y[k]` over eight. The one given last stores every cell last. The order is the meaning. Held by:
  `tests/compiler/ir/loop/test_order_of_stores.py`
  `test_two_stores_that_may_fill_one_cell_run_in_the_order_they_were_given`,
  `tests/compiler/forms/answers/reviewed.loop` ("two loops that store the same cells of one buffer, the one given last
  stores them last").
- **A value over a buffer the kernel stores is never repeated work.** `normalize/outline.rs`, `Sites::site`. "A value
  that loads a buffer the body stores is another value each time the buffer has been stored: the same row read at two
  trips is two contents, and no loop repeats it, whatever the value passes." `for t: s = sum state[0, k]; ... state[t,
  c] = ...`. The sum reads no `t`, but the row changes between trips. Held by:
  `tests/compiler/forms/cases/sum_beside_one_that_reads_the_state.loop` (near it),
  `tests/compiler/forms/cases/read_in_a_loop_that_stores_its_buffer.loop` (near it)
- **A store that loads its own buffer is the step of a state.** `normalize/siblings.rs`, `stores_over_one_box`. "A
  store whose value loads its own buffer is the step of a state, and is none of them." `S[0, i] = X[i]` and `S[t + 1,
  i] = S[t, i] * W[i]`. The steps are not made one nest with the seed or with each other by this step. Held by:
  `tests/compiler/forms/cases/walk_from_a_buffer.loop`,
  `tests/compiler/forms/cases/state_and_reader_of_each_step.loop`.
- **A loop along which the nest reads its own store runs in order.** `normalize/siblings.rs`, `Nest::carries`. "a load
  of a buffer the nest stores reads, along that loop, the cell another trip stores, or one the solver cannot place."
  `s[t + 1, i] = f(s[t, i])`: loop `t` carries the state and loop `i` does not. A load the solver cannot place counts
  as carried. Held by: `tests/compiler/forms/cases/steps_inside_the_loops_of_their_cells.loop`,
  `tests/compiler/forms/cases/steps_around_the_loop_they_read_backwards.loop`.
- **An update goes on from what the other updates left a step before.** `numbering/values.rs`, `visit_statement`. "An
  update goes on from what the others left the step before, where it is not in one run with all of them." A loop
  updates `s` by `maximum` and later by `add`. The maximum reads what the add left in the last trip, so it is no plain
  reduction of its own term. Held by: `tests/compiler/forms/cases/reduction_of_a_step_and_of_its_state.loop`,
  `tests/compiler/forms/answers/reads_of_a_running_sum.loop`.

#### Recurrences and their start

The proofs hold none. The roll was the reader that found one.

- **Steps are one walk only if every integer moves by one amount.** `normalize/skeleton.rs`, `module header`. "steps
  are one walk where they are one skeleton and every integer moves by one amount from each step to the next, the
  integers in an order the skeleton fixes and no number in it does." Rows 3, 5, 7: a walk. Rows 3, 3, 5, 7: not one.
  The order of the integers must not depend on their values, or two rows would swap roles between steps. Held by:
  `tests/compiler/forms/cases/step_that_would_read_one_row_twice.loop`,
  `advance::the_proof_stops_at_the_first_body_that_is_no_such_step_and_names_why`,
  `advance::an_integer_is_paired_by_where_its_statement_nests`,
  `advance::two_reads_that_key_alike_are_paired_however_they_are_written`
- **What lies behind the state before is no part of the step.** `normalize/skeleton.rs`, `down`. "A subroutine `read`
  turns into a load is not entered: what lies behind the state before, and behind a value outside the step, is no part
  of the step." Step 5 reads step 4, which reads step 3 and so on. Only the read of step 4 counts. Held by:
  `tests/compiler/forms/cases/walk_among_the_statements_of_a_kernel.loop`
- **A step that only moves its state is no step.** `normalize/skeleton.rs`, `computes`. "a loop, a store, a load, a
  choice among values, a number and a copy do not, and a step of those alone only moves the state before it." `s1[i] =
  s0[(i + 1) % 4]`, four times. No recurrence is made; the chain folds to one read. Held by:
  `tests/compiler/forms/cases/state_only_moved_on.loop`,
  `tests/compiler/forms/cases/values_moved_on_are_one_sequence.loop`
- **A chain whose steps compute nothing is no walk.** `normalize/skeleton.rs`, `rolled_once`. "A step that computes
  nothing only moves the state before it: a choice among values and a copy compute nothing, and written out such a
  chain is the one read it comes to, however it was given." `s1 = select(s0[i + 1], X[0])`, and so on. It stays a
  chain and folds. Held by: `tests/compiler/forms/cases/state_only_moved_on.loop`,
  `tests/compiler/forms/cases/values_moved_on_are_one_sequence.loop`
- **One function applied again to a cell is no walk.** `normalize/skeleton.rs`, `rolled_once`. "And where the table
  holds no integer that is another at the next step, and a step reads the state before at the cell it stores alone,
  the steps are one function applied again to a cell: written out, they are the operations they are, whether the chain
  was given as subroutines or stands among the statements." `tanh(tanh(tanh(x[i])))`. Nothing moves, and each step
  reads its own cell. If it read another cell, `s1[i] = f(s0[i + 1])`, it would be a walk. Held by:
  `tests/compiler/forms/cases/function_applied_again_to_a_cell.loop`,
  `tests/compiler/forms/cases/chain_of_three_products_from_zero.loop`
- **Partial products and sums that nothing reads are not states.** `normalize/skeleton.rs`, `rolled_once`. "`a * c *
  d` is one product of three terms alike, whose partial products are no values of the computation. A running sum whose
  every state is stored is a walk." `s = x0 + x1 + x2 + x3` stays one sum. With each partial sum stored it is a
  recurrence. The operation must be commutative and associative, and the start must be a term like the others. Held
  by: `tests/compiler/forms/cases/walk_from_the_neutral_value.loop`,
  `tests/compiler/forms/cases/product_nested_two_ways.loop`,
  `tests/compiler/forms/cases/sum_written_out_over_a_buffer.loop`
- **Whether an odd step belongs is asked of the normal form.** `normalize/skeleton.rs`, `rolled_once::is_at`. "So
  whether a step is the proved one at its place is asked of the normal form itself: the proved step, put at that
  step's integers and in normal form, is that step in normal form." The proved step at row 0 has `for k in 0..1`, the
  given one has no loop. Both in normal form are one text. Held by:
  `tests/compiler/forms/cases/walk_from_a_step_without_its_loop.loop`,
  `tests/compiler/forms/cases/step_at_the_edge_of_a_walk.loop`,
  `tests/compiler/forms/cases/last_step_among_the_statements.loop`
- **With only two unlike steps, one is proved from its neighbour.** `normalize/skeleton.rs`, `rolled_once`. "With
  none, one step is told from the one beside it: which of its integers move is read off that one, and the reading
  holds where the step put there is that one." Two steps of a solve, loops of 1 and 2 rows. Several readings of "what
  moves" are tried, first from the later step back to the earlier, then the other way. Held by:
  `tests/compiler/forms/cases/walk_of_two_steps.loop`
- **The start may be a step too, from a value, a buffer or nothing.** `normalize/skeleton.rs`, `rolled_once`. "That is
  a value over cells like its own that it reaches, a buffer it loads and the step after it does not, or nothing, which
  is the neutral value of the operation that takes the state: `y` where a step is `state + y`." `s0 = y0; s1 = s0 +
  y1`. `s0` is `0 + y0`, so the walk starts from 0 and has one step more. Held by:
  `tests/compiler/forms/cases/walk_from_the_neutral_value.loop`, `tests/compiler/forms/cases/walk_from_a_buffer.loop`,
  `tests/compiler/forms/cases/walk_from_a_fill_through_a_product.loop`
- **A walk that starts from a state of another starts from that recurrence at its step.** `normalize/skeleton.rs`,
  `rolled`. "Every read of a state is a call of the recurrence at its step, and a walk that starts from a state starts
  from the recurrence at that step." Walk B starts from step 3 of walk A. After A is rolled, B's start is `call A(2,
  i)`. Held by: `tests/compiler/forms/cases/walk_from_a_step_of_another.loop`
- **A roll that leaves a state behind is refused, or it would run for ever.** `normalize/skeleton.rs`, `rolled`. "A
  roll takes its states out of the body. One that leaves a state read would be found again, and again." Some
  subroutine still reaches an old state after the rewrite. The next round would find the same chain and roll it once
  more. Held by: no test found
- **Two cells read only as one number are one cell.** `normalize/cells.rs`, `cells_read_together`. "A parameter is a
  coordinate: `X[t, 4 * a + b]` with `b` over four values reads one cell of sixteen, as the loops of a nest read only
  together are one loop" A walk over 4 x 4 cells is the walk over 16. Every call passes `4 * a + b` for whatever it
  passed for the two. Held by: `tests/compiler/forms/cases/recurrence_parameters.loop`.
- **A sum that grows by one element a step takes the widest extent and a range.** `numbering/advance.rs`,
  `Proved::at`. "A reduction whose extent grows with the step takes, under an expression, its widest extent over the
  steps `steps` (a walk may start ahead of the first proved step) and walks the range of the step it is in" Step `t`
  sums over `0..t + 1`. The loop gets the widest extent of all the steps, and walks `0..t + 1` of it. A walk may start
  ahead of the first step proved. Held by:
  `advance::tests::a_reduction_that_grows_by_one_element_a_step_walks_a_range_of_the_step`.

#### What a loop was told, and the direction it walks

- **A store under a window is no part.** `normalize/siblings.rs`, `stores`. No comment. The match takes a loop only
  where `l.axis.window.is_none()`. A store inside `for s in 0..4 window(parent=p ...)` is not joined with another
  store of the same buffer. Held by: no test found (`tests/compiler/forms/cases/window_on_a_loop_of_a_nest.loop` holds
  a window in one nest only).
- **A window would be lost in a join.** `normalize/digits.rs`, `whole`. "A loop over a window walks a part of the axis
  the window names, and the window is what says so: joined with another loop it would be lost." `for i: for s in 0..4
  window(parent=p ...): for j`. The whole nest keeps its loops, else the part would be split again. Held by:
  `tests/compiler/forms/cases/window_on_a_loop_of_a_nest.loop`.
- **A loop over a window is not turned.** `normalize/digits.rs`, `read_from_the_end`. No comment. The extent is used
  only where `held.axis.window.is_none()`. A loop with a window keeps its direction here. Held by: no test found
- **One loop cannot start one sum and go on with another.** `normalize/siblings.rs`, `Nest::folds_with`. "one loop
  cannot start one sum and go on with another." `for k: s += x` starts `s`. `for k seed=false: t += y` goes on with
  `t` of the loop around. They stay two loops. So do loops with another window, range, step, unroll or unrolled mark.
  Held by: `tests/compiler/forms/answers/started_and_continued.loop` ("Two loops over one range, one that starts a sum
  and one that goes on with the other").
- **The window of a loop is part of what the loop is.** `numbering/values.rs`, `axis_key`. "its extent and, where it
  walks a window, the axis it windows." `for t in 0..64 window(part of T)`: the partition flag and the parent axis,
  with its own parents, are keyed. The name of the axis is not. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`,
  `tests/compiler/forms/cases/window_on_a_loop_of_a_nest.loop`.
- **The seed and unroll flags of a loop are part of the key.** `numbering/values.rs`, `descriptor`. "What a statement
  says of an axis it binds, beside what its bodies do with it." A loop told to unroll, or told to start its folds, is
  another kernel than the plain loop, though the values can be the same. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`.
- **A sum read inside its own loop fixes the direction.** `normalize/axes.rs`, `trips_in_any_order`. "What the loop
  folds over its own axis is read behind the loop alone: in it, a read sees the trips so far." `for k: s += x; C[k] =
  s`. The store reads the running sum, so the loop may not be turned. Held by:
  `tests/compiler/forms/cases/sum_read_by_another_while_it_runs.loop`,
  `tests/compiler/forms/answers/loops_of_one_reduction.loop` ("the running total is stored at each trip").
- **Stores that do not agree leave the loop as it is.** `normalize/axes.rs`, `walks`. "backwards where every store
  that reads its coordinate reads it taken away." `A[k] = x; B[n - 1 - k] = x`. One store reads forwards, so the loop
  is not turned. The loads are asked only when no store reads the coordinate. Held by:
  `tests/compiler/forms/cases/loop_walked_backwards.loop`. For stores that do not agree: no test found.
- **A loop read both ways takes its direction from a buffer's role.** `normalize/axes.rs`, `read_from_its_other_end`.
  "the buffer of the least role in the kernel whose loads all read the coordinate one way reads it forwards." `s +=
  X[k] * Y[2 - k]`. Some buffer has to read forwards. The role of the buffer decides, not its name and not the given
  direction. Held by: `tests/compiler/forms/cases/loop_read_both_ways.loop`.
- **Buffers nothing tells apart stand by their names.** `normalize/axes.rs`, `read_from_its_other_end`. "Buffers the
  kernel cannot tell apart so stand by their names: they change places with the direction, and the two are one kernel
  under other names." `s += X[k] * Y[2 - k]` and nothing else. `X` and `Y` have one role, so the first name reads
  forwards. Held by: `tests/compiler/forms/cases/one_buffer_read_backwards.loop`,
  `tests/compiler/forms/cases/loop_read_both_ways.loop` are close.
- **Loops of a symbolic extent are compared by the text of the extent.** `normalize/axes.rs`, `storage_order`. No
  comment. Two loops tie in their role. The next key is the extent as a number, then its expression as text (`N`
  before `N * 2`). A symbolic extent sorts ahead of every number. Held by: no test found

#### What makes two values one subroutine

- **Operands over different buffers are never swapped.** `normalize/outline.rs`, `paired`. "Operands over other
  buffers are alike to the reading that leaves buffers unnamed, and are not one for the other: `A[1] * B[r]` read so
  would be `B[1] * A[r]`, and `f[A](1) * f[B](r)` would be `f[B](1) * f[A](r)`." `A[1] * B[r]` beside `A[r] * B[1]`.
  Swapping would move the integers and leave the buffers: a wrong value. Held by:
  `tests/compiler/forms/cases/one_buffer_read_backwards.loop` (near it),
  `tests/compiler/forms/cases/products_of_two_pairs_of_buffers.loop` (near it)
- **Two digits of two coordinates once became one parameter.** `normalize/outline.rs`,
  `tests::two_digits_of_two_coordinates_are_two_parameters`. "Arguments made of many digits keep each apart: the
  column's group of 128 and the guarded group a weight is read at were once one parameter, and the weight was read at
  another cell." `F[r / 128, 128 * ((0 == i ? h + 3 * g : 0) / 3) + c]`: the 128 of the row and the 128 of the guarded
  group are not the same digit. This was a wrong value. Held by:
  `outline::two_digits_of_two_coordinates_are_two_parameters`
- **Once one is repeated work, the like value over another buffer calls it.** `normalize/repeated.rs`,
  `repeated_among`. "Where one of them is repeated work of its own, the others are calls of its subroutine, each bound
  to its buffers." `exp(A[i]) * S[0]` is repeated by the rows. `exp(B[i]) * T[0]`, stored once, calls the same
  subroutine, though it is no fold. Held by: `tests/compiler/forms/cases/value_over_another_buffer_read_once.loop`,
  `tests/compiler/forms/cases/one_content_over_other_buffers.loop`
- **Values at a few places are one subroutine only if their calls fill its box.** `normalize/outline.rs`,
  `outline_matched`. "Values at several places are one subroutine only where their calls fill its box: as many calls
  as it has cells. Places that fill no box are computations of their own, alike and no more." Rows 0 and 100 of one
  buffer: a box of 101 rows for two calls. The two stay apart unless the solver finds a box of two. Held by:
  `tests/compiler/forms/cases/box_of_three_rows.loop`,
  `tests/compiler/forms/cases/box_of_three_rows_across_blocks.loop`,
  `tests/compiler/forms/cases/rows_at_a_multiple_and_its_offsets.loop`,
  `tests/compiler/forms/cases/rows_of_one_number_beside_the_next.loop`
- **Only a sum over two weights is one computation at two places, a plain operation is not.** `normalize/repeated.rs`,
  `repeated_among`. "They are places of one computation only where the value `folds`: an operation on two other
  buffers is another operation, and a reduction over two weights is one reduction bound to each." `A*B` and `C*D` are
  two products. `sum X*A` and `sum X*B` are one subroutine. Held by:
  `tests/compiler/forms/cases/products_of_two_pairs_of_buffers.loop`,
  `tests/compiler/forms/cases/one_reduction_over_two_weights.loop`
- **A size hint and a load's type do not reach the name, but keep two objects apart.** `normalize/subroutines.rs`,
  `formed`. "A size hint guides tuning, and the type a load says is its buffer's fact: the number reads neither, so
  one kernel offers the same seams whatever size its program was hinted at, and whether or not its loads say their
  types. The table still tells them apart." The same program traced at hint 512 and at hint 1024 has subroutines of
  one name but two objects. Held by: `tests/compiler/forms/identity/one_kernel_or_two.loop` (its "size expected of a
  symbolic extent" kernel)
- **A name holds only 12 digits of the number.** `normalize/subroutines.rs`, `NAME_DIGITS`. "How many digits of its
  number a subroutine's name holds, as a kernel's name does." Two subroutines could share a name by chance (48 bits).
  The object table does not rely on the name; the text of a kernel does. Held by:
  `text::tests::two_subroutines_of_one_name_have_no_text`
- **Binding two buffers to one is another computation.** `body.rs`, `Subroutine::with_buffers`. "Two buffers bound to
  one are another computation, and nothing else of a binding is." `f(A, B)` sums `A[i] * B[i]`. Bound as `f(X, X)` it
  is a sum of squares. The kept number is dropped in that case alone. For any other binding it stands. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`.
- **Two subroutines of one content need their buffers in the name.** `pipeline/passes/tile/_subroutine.py`,
  `_spelled`. "by its buffers' roles where two of one content read different buffers" The gate and the up projection
  are one content over two weights. `s_<hex>` alone would name both. Held by: no test found.
- **A seam is numbered by the role of its buffers in the identity.** `pipeline/passes/tile/_subroutine.py`, `_listed`.
  "so one seam name means one cut on every kernel of that identity, whatever its buffers are called and whatever order
  the body stores them in." `store.0` is the output of role 0 and not the one the body stores first. A stored decision
  made on a kernel with other names must still name the same cut. Held by: no test found.

#### Ties, and what no order may read

The fingerprint gives numbers; the order of buffers, operands and nests still has to come from somewhere.

- **Neither short cut may read a name.** `numbering/digest.rs`, `Tied::least`. "Two rules keep it short, and neither
  reads a name." A rule that broke a tie by spelling would give two identities to one kernel under two namings. Held
  by: `identity::tests::a_pair_and_a_ring_of_tied_buffers_have_one_identity_under_every_naming`.
- **The search is exact, with no size limit, and can be very slow.** `numbering/digest.rs`, `Tied::least`. "The search
  is exact and has no bound. Buffers that fixing one of them never tells apart, in a body that is not the same with
  them exchanged, cost a search each at every depth." Thirty-two buffers on two boards take about a minute. There is
  no fallback that gives up and takes a wrong or name-dependent answer. Held by:
  `identity::tests::two_boards_in_one_kernel_have_one_identity_under_every_naming` (ignored in the ordinary run).
- **Two boards of sixteen buffers no refinement separates.** `identity.rs`, `tests`. "Fixing one buffer tells the
  others apart alike on both boards, so only trying each tied buffer next tells the boards apart." The products follow
  a four by four board, once by rows and columns and once wrapped around with diagonals. Every buffer has six partners
  in both. Colour refinement, even after one buffer is fixed, gives one answer for two different kernels. Held by:
  `identity::tests::two_boards_no_buffer_tells_apart_at_a_glance_are_two_kernels`, and the ignored slow test
  `identity::tests::two_boards_in_one_kernel_have_one_identity_under_every_naming`.
- **An order reads the shape first and the numbers last.** `numbering/key.rs`, `Key`. "So no size, offset or multiple
  takes part in an order before everything else ties: a kernel at another size orders its parts alike." `x[i] * y[i +
  5]` and the same kernel at `i + 500`: the operands stand in the same order in both. Ordered by hash or by text, a
  larger size could swap them. Held by: `key::tests::numbers_order_by_shape_and_then_by_their_literals`.
- **A type is bound to the role a buffer plays, not to the order it was declared in.** `ir/base.py`, `buffer_types`.
  "so the types bind to the ROLE each buffer plays rather than to the order the buffers were declared in." A kernel
  with inputs declared `(f16 a, f32 b)` and one with `(f32 b, f16 a)` over the same body are one. Two that exchange
  the types between the roles are two. Held by:
  `tests/compiler/ir/test_loop_op.py::test_identity_binds_buffer_types_to_roles`.
- **Buffer names are read only to break a tie.** `normalize/canonical.rs`, `canonical_order`. "What tells two
  statements apart by the buffers alone, where those fill one role, is how the buffers are called." Two sums over two
  weights with the same role: nothing but the names tells them apart. Only then is a second numbering, by name, used.
  Held by: `tests/compiler/forms/cases/nest_only_its_buffers_order.loop`,
  `tests/compiler/forms/cases/two_updates_at_one_depth.loop`; `tests/compiler/forms/test_order.py`;
  `tests/compiler/forms/identity/names_and_orders.loop`.
- **Two sums over buffers of one role stand in the given order.** `normalize/outline.rs`, `tests::outlined`. "Two
  reductions that read buffers of one role stand in the order they were given in, so the two are held to one identity
  and not to one text." After outlining one of two like sums and writing it back, the text may list them the other way
  round. Only the identity is equal. Held by: `outline::a_reduction_leaves_the_loop_it_shared_with_another`
- **A node nobody reads is no part, and exchanged inputs are.** `graph.py`, `Graph.structural_key`. "Hash from outputs
  back so disconnected dead nodes don't perturb the key, and from inputs forward so an input-order swap is
  observable." The digest walks from the outputs and adds the list of inputs in order. Held by:
  `tests/compiler/ir/test_graph_structural_key.py::test_structural_key_distinguishes_input_order`.

#### Kernel IR bodies

`optimize_body` ran on bodies the theory leaves outside: launched kernels, barriers, storage updated in place.

- **Loops of one walk that load nothing in common stay apart.** `normalize/siblings.rs`, `loading_a_cell_in_common`.
  "The step is the removal of a load two walks of one range repeat, so loops that load nothing in common stay apart:
  joined, they remove no work, and that is no simplification." Two Kernel IR loops over the same range at one place,
  one summing `S[i, k]` and one summing `S[i + 64, j]`. They are not joined. Cells are compared only among the loads
  that are direct statements of each loop. Held by: `tests/compiler/forms/optimized/loops_joined.kernel` ("Two rows'
  sums: joined they would load nothing once that they load twice apart").
- **The loops of a kernel body are its schedule.** `normalize/mod.rs`, `prepared`. "They are Loop IR's: the four loops
  of four rows are one body. A kernel's loops are its schedule, and stay as their builder wrote them." Dropping
  size-one loops, reordering loops, joining nests, walking a loop forwards: only for Loop IR. A Kernel IR body gets
  none of them. Held by: `tests/compiler/forms/optimized/loops_joined.kernel`,
  `tests/compiler/forms/optimized/names_and_order.kernel`.
- **Storage updated in place keeps its name.** `normalize/canonical.rs`, `SequentialScope::step`. "Where binders keep
  their names, so does storage no statement in scope declares (one element of a fragment family a loop indexes): an
  update binds nothing." A register fragment is declared once, then loaded into and multiplied into. Each such
  statement both reads and defines the name. It must not get a new name. Held by:
  `tests/compiler/forms/optimized/names_and_order.kernel` (`A fragment is storage`).
- **Storage nothing writes, and storage behind a barrier.** `normalize/place.rs`, `Placer::read_of`. "none for storage
  nothing in the body writes, which holds one value throughout; else the version it reads and the barrier it stands
  behind, since another thread's write of the storage lands at a barrier." `x = load X[0]; Sync; y = load X[0]`: one
  load if the kernel never writes `X`. If it writes it anywhere, the load behind the barrier is another value. Held
  by: `tests/compiler/forms/optimized/values_shared.kernel` (`Storage the kernel does not write holds one value`),
  `tests/compiler/forms/optimized/slabs_filled.kernel`, `tests/compiler/forms/optimized/values_moved.kernel`.
- **A cross-thread combine reads the state it updates.** `normalize/fold.rs`, `read_counts`. "A statement that stays
  whatever reads it and updates a name in place (a cross-thread combine merging its states) reads that name's value;
  the definition filter above would drop the value it merges." `WarpShuffle(state=(a, b))`: `b` is read by no other
  statement, but the combine merges it, so its sum may not be dropped. Held by:
  `tests/compiler/forms/optimized/accumulators.kernel` (`A combine across threads updates its states in place`).
- **A barrier says nothing of a buffer nobody stores to.** `numbering/values.rs`, `held`. "A barrier says nothing of
  what nothing stores to." `a = load X[i]; barrier; b = load X[i]` with `X` an input: one value. For a shared buffer
  the body stores, the two loads differ. Held by: `tests/compiler/forms/identity/kernel_ir.loop`.
- **A kernel body gets no shared parts.** `normalize/definitions.rs`, `common_parts`. "The step is the Loop IR normal
  form's: a kernel body states its types, and a new value there would have none." The optimized form never makes a new
  shared value. Held by: `tests/compiler/forms/optimized/names_and_order.kernel`.

#### What identity has to keep telling apart, or together

- **A sum loses its coefficients, signs and offset in the clustered key.** `identity.rs`, `clustered`. "every sum a
  chain of the representative over its operands alone: a sum is FMA-class work, and which coefficients, signs or
  offset it carries is not the cluster's business." `2*a - b + 3` and `a + b` are one chain of the representative over
  `a` and `b`. The exact key keeps them apart. Held by:
  `identity::tests::a_clustered_identity_is_of_the_compute_unit`.
- **The type a load says is not part of its number.** `numbering/values.rs`, `visit_statement`. "a load that says it
  and one that does not are one value." `f16 a = load X[i]` and `a = load X[i]`. The type is the buffer's one fact and
  comes in through the buffer's colour. Held by:
  `tests/compiler/ir/test_loop_op.py::test_identity_binds_buffer_types_to_roles`,
  `tests/compiler/forms/cases/typed_zero_added_to_a_value_of_no_type.loop`.
- **The shape of a buffer is in the key, though the body never says it.** `ir/base.py`, `buffer_types`. "so do a
  ``(128, 128)`` and a ``(4, 32, 128)`` output over one iteration space — the buffer's dim spelling decides store
  addressability (``ir.address.split_addressable``), and a golden measured on the flat kernel must not join a kernel
  that cannot realize its row." One loop nest, one flat and one split output buffer. The way the dimensions are
  spelled decides which schedules can address the store. Held by:
  `tests/compiler/ir/tile/test_identity_key.py::test_identity_key_lattice`.
- **The shape enters without its size hint.** `ir/base.py`, `buffer_types`. "The dtype and hint-free shape of each of
  an op's buffers" A symbolic size `seq` with a hint of 512 and one with 1024 are one kernel. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`,
  `tests/compiler/ir/test_graph_structural_key.py::test_structural_key_invariant_to_hints`.
- **The sizes a kernel ran at are no part of its identity.** `pipeline/search/dataset/kernel.py`,
  `KernelDef.exact_identity`. "computed from the wire; the sizes are no part of it." Two rows at 512 and at 2048 are
  of one kernel. The sizes are a column of their own in the join. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`.
- **Buffers are listed in role order for a hand-over between two kernels.** `ir/base.py`, `Op.canonical_buffers`. "two
  ops with one ``identity_key(structural=False, with_io=True)`` fill role ``i`` with ``canonical_buffers()[i]``,
  whatever order each declared its io in." A compiled kernel is used for another op of the same identity. The two may
  call and order their buffers in other ways, so they are matched role by role. Held by:
  `tests/compiler/ir/test_loop_op.py::test_identity_binds_buffer_types_to_roles`.
- **Two bodies that differ only in a size hint are equal and must not share a memo entry.**
  `pipeline/passes/tile/_subroutine.py`, `_outlined`. "two bodies that differ in a size hint alone are equal, and each
  keeps its own hint in the body outlined from it." Python's cache compares keys by equality. The exact hash is handed
  in as one more key, or the second body would come back with the hint of the first. Held by:
  `body::tests::the_exact_key_tells_apart_what_body_equality_does_not`.
- **A cut whose piece is the parent itself is no decision.** `pipeline/passes/tile/_subroutine.py`, `_only_copied`. "a
  stored decision whose piece is its parent prices itself without end." The kernel stores `f(i)` and nothing else. Cut
  at `f`, one piece is the kernel again and the other a copy. The price of a decision is the sum of its pieces, so
  this one would ask for its own price for ever. Held by: no test found.
- **The copy may be in another order, in digits, or converted.** `pipeline/passes/tile/_subroutine.py`,
  `_only_copied`. "in whatever order the subroutine's parameters stand and however many of them are the digits of one
  coordinate, converted at most by the store itself." `out[128 * a0 + a2] = f(a2, a0)` is still a copy. Each entry
  must name one loop, or the loops whose digits spell its coordinate. Held by: no test found.
- **A seam's name can move to another sibling while the parent stays.** `pipeline/search/golden/restamp.py`, `module`.
  "a cut of one kernel at one seam mints one set of pieces, so the name moved." `store.1` named one projection and
  names another now. The key still finds a seam, so only the pieces show that it is the wrong one. Held by: no test
  found.
- **A new way to compute the identity makes no stored kernel stale.** `pipeline/search/golden/restamp.py`, `module`.
  "A change to how identity is computed therefore re-keys nothing." Both the stored body and the fresh one are
  digested by today's code and compared. No old digest is stored. Held by:
  `tests/architecture/test_layering.py::test_a_golden_file_stores_inputs_only`.

#### Added by the session that owns the branch

Found on this branch in the days before the deletion, by running kernels and counting, and not written in any
comment of the deleted code. `plans/solver.md` has each in full.

- **A loop that stores a buffer and loads a fixed cell of it must keep the order it was written in, and the old
  code did not.** `body.rs`, `Body::reads_back` asked that the load read the loop's coordinate at the store's place,
  so a load at a fixed cell was not seen. `for i in 0..4: B[3 - i] = B[0] + X[3 - i]` stores `1001, 1008, 1015, 1022`
  as written and `1001, 1009, 1016, 1023` in the old normal form, which walked it from the start. What has to be
  kept: a load ahead of its cell's store reads the cell as it came in, and the store of a cell stands behind every
  load of what the cell held before. The requirement that each cell is stored at most once allows this kernel. Held
  by: no test. The runner of the answer tests gives a load a number made from its buffer's name and place, never
  what the kernel stored (`tests/compiler/forms/kernels.py`, `Run`), so no answer test can see a fault of order. A
  runner that reads what was stored is owed before anything rests on order.
- **An identity that followed the names of tied inputs.** A sum of six products around a hexagon,
  `X1*X2 + X2*X3 + X3*X4 + X4*X5 + X5*X6 + X6*X1`, and the same hexagon with its inputs under other names had two
  identities in the old code. The hexagon and two triangles had two, which is right. Held by: no test. It is the
  first test to hold the fingerprint to.
- **The order of the buffers by role followed how the loops were written.** Read off the kernel written out, it
  differed between spellings in four form cases: `divisors_that_do_not_nest`, `loops_one_reduction_folds_over`,
  `step_and_value_that_wait_under_shared_loops`, `two_taps_of_a_window_as_one_sum`. Anything that breaks a tie by
  that order can be moved by a spelling.
- **Two stores that walk one loop's digits in two orders have no storage order.** `O[a / 2, a % 2]` and
  `P[a % 2, a / 2]` under one loop. The old step that wrote a nest as one loop picked by the order of the statements,
  and picked the other way once the subroutine rule had run, so a round that read the kernel again did not settle
  (the made kernels 44 and 50 of the answers). Held by: `tests/compiler/forms/cases/stores_written_in_two_orders.loop`.
- **A store under the loop a sum walks, and the same store in a loop apart, are one kernel.** The old form had two
  identities for them until the nest the subroutine rule left free was joined too. Held by:
  `tests/compiler/forms/identity/one_kernel_or_two.loop`, its last group;
  `tests/compiler/ir/tile/test_fold_loop_stores.py`, `nested-map`.
- **A product whose operand is read through a clamp takes no tensor-core tile.** With the clamp kept in the index,
  `16 * (t < 3 ? t : 2) + k`, the pinned tiles were dropped with no refusal and the kernel lowered with no `mma`. A
  schedule that cuts a loop by region does not exist. Held by:
  `tests/compiler/passes/test_sweep_tile.py::test_two_tiles_over_the_sweep_take_fragments_of_their_own`, red since the
  cut by region went.
- **A narrowing store's rounding is spelled by a pass that has to see the accumulator.**
  `pipeline/passes/loop/lowering/090_spell_store_rounding.py` reads the kernel written out; where it read the
  kernel's own statements it found a call in place of the accumulator and skipped, and a fused kernel added to an
  accumulator that should have been rounded to f16. Held by: `tests/compiler/passes/test_spell_store_rounding.py`, and
  13 corpus cases restamped for it.
- **A step is affine in its state only where its next value is found and classed so.** `emmy-pure`,
  `readings.rs`, `Fold::affine` took "not found" for "free of the state" and read a step that squares its state as
  affine, so a split was offered that computes other values. Held by:
  `tests/compiler/passes/test_carry_split.py`, the two tests of an affine step.
- **A piece of a split is known by the window on its sliced loop, and a join of loops must not lose it.** The split
  fired again on its own probe until two pieces took one name. Listed above under "A window would be lost in a join";
  the crash is what it cost. Held by: `tests/compiler/forms/cases/window_on_a_loop_of_a_nest.loop`,
  `tests/compiler/passes/test_carry_split.py::test_the_delta_rule_splits_and_matches_eager`.
- **Stores under a test are all at a loaded index.** 125 in the kernels of the RTX 5090 and H100 goldens, each the
  bound on the loaded value it stores at: a cache's next keys and values, a scatter, a copy of moved pages. None has a
  plain index. So "a store at every trip of a choice" has no kernel to read, and these are the outliers.
- **Loops that no index ties are shared by their range.** In 198 of 218 golden kernels where the old form shared a
  loop that a reader of buffer coordinates did not, nothing tied the loops: a store of `T x 16 x 512` beside two of
  `T x 512`, each loading a buffer of its own. Pairing them by position lost 17 kernels where a nest has two loops of
  one range.

What a count of the rebuild is held against, and what not to chase:

- **The suite at the last commit with the old code whole, `399c18741`:** 266 failed, 10,650 passed on the VM. The
  count of skipped tests moves by about 30 between runs.
- **Tests that are red in one run and green in the next on the same code:** `test_a_decode_step_is_one_kernel…`,
  `test_kept_value…` (the barrier), `test_cut_forks…moved_keep`, `test_chunk_loop…`, `test_traced_chunk_rule…`,
  `half_of_a_row_beside_the_row/form`, `test_cut_unread_component…[joined]`, `test_a_pieces_features…`,
  `test_a_recurrence_inside_the_step_of_another…`, the `built` stage of `rmsnorm-gqa-b-cut`, and
  `test_a_pinned_row_that_does_not_compile_keeps_its_place_on_forked_workers`, which passes alone.
- **16 corpus cases the restamp refuses** at that commit, the same 16 since the form changed: 10 lose every row and
  6 name a schedule the compile no longer offers.
- **The old tree is kept on the VM** as `~/emmy-old`, with `~/scr/old_run.py` to run a script against it.
