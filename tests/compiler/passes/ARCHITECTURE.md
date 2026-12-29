# Rules Test Architecture

## Purpose

Every graph transformation rule **must** be tested for numerical correctness,
not just structural properties. The pattern:

1. Build a graph containing the target op with concrete shapes.
2. Run the graph through `NumpyBackend` → **before** values.
3. Apply the decomposition rule via `Pass.apply()`.
4. Run the rewritten graph through `NumpyBackend` → **after** values.
5. Assert `before ≈ after` with `np.testing.assert_allclose`.

This catches semantic bugs that structural tests (checking which ops are
present) cannot: wrong axis in a reduction, swapped operands, missing
scale constant, incorrect coordinate mapping, etc.

Kernel storage tests compare the padded shared state against ordered global launches on identical inputs.
They cover selected and full updates, low-precision snapshots, a wider seed, externally visible carry ports and
shared-memory limits. A recorded storage choice must also replay through strict evidence without a pin. The
selected-load merge is held to memory order, carried loads and late coordinates.

## File Layout

```
tests/compiler/passes/
├── conftest.py                     # RecordingDump fixture for rule-fired assertions
├── test_decompose_rules.py         # decomposition rules (structural + correctness)
├── test_optimization_rules.py      # optimization rules (structural + correctness)
├── test_fusion_rules.py            # maximal/multi-output fusion structure and Loop-runner correctness
├── test_matcher.py                 # Pattern matcher unit tests
├── test_maximal_fusion.py          # maximal fusion: every kernel boundary is a correctness boundary (golden programs too); each region joined once
├── test_twisted_rewrite.py         # general exp-family Tile rewrite: softmax and masked/unmasked SDPA
├── test_matmul_rules.py            # matmul-specific rewrite rules
├── test_reduction_rules.py         # reduction-pattern rewrite rules
├── test_register_tile_rules.py     # register-tile lowering rules
├── test_partition_planner_rules.py # partition-planner pass
├── test_partition_planner_forks.py # partition-planner fork generation
├── test_launch_geometry_rules.py   # launch-geometry pass
├── test_move_catalog.py           # schedule catalogs, site trees, and independent-root compatibility
├── test_cut_forks.py              # fused/cut offers over a kernel's subroutines and pinned CUDA lowering
├── test_cut_pieces.py             # output regions, composed cuts, piece pins, recorded routes and their restamp
├── test_kept_value.py             # a value of a step kept in its kernel: the seam, the kept kernel, every backend
├── test_placement_routing.py       # frontend placement pins, routing rows, and MIMO preservation
├── test_layout_forks.py            # transposed constant layout, measured choice, pins, and golden body
├── test_split_fresh_kernels.py    # generic cross-CTA Fold splitting and fresh-piece invariants
├── test_batched_matvec_unit_row.py # per-batch matvec MMA and numerical parity
├── test_masked_tile.py             # masked-tile pass (dynamic-shape boundary guard)
├── test_chunk_early_stop.py        # the chunk tier's stream bounds, read off the coordinate masks where the loop opens
├── test_chunk_loop.py              # an unrolled loop over chunks fuses into one copy of its work, and matches eager
├── test_grouped_decode_attention.py # native decode attention: one cache read per key-value group, split over partials
├── test_one_form_per_computation.py # 21 spellings of a causal convolution are one computation with one key, at 2 to 9 tokens
├── test_stage_inputs_classify.py   # Stage-input classifier
├── test_lowering_accuracy.py       # 040 / 060 / 070 + TMA end-to-end CUDA accuracy
├── test_knob_pinning.py            # EMMY_KNOBS-pinned regression configs (article-reproduction tile/transport sweep)
├── test_warp_specialize_deadlock.py # WS=1 stranded-TMA deadlock (Qwen3 k_linear_mean_reduce) regressions
├── test_tile_naming.py             # provenance-driven k_<op>_<suffix> kernel naming
├── test_shared_constant_cone.py    # one broadcast constant, two sibling cones — one declaration per scope
├── test_cut_workspace_boundary_store.py # every store of a cut's pieces reads a value its piece defines
└── test_pipeline_semantics.py      # full pass chain (decompose → opt → fuse) vs numpy
```

`tests/compiler/helpers.py` exposes `matmul_graph(m, k, n)` — the shared (m,k)@(k,n)→(m,n) graph builder used by the
lowering / backend / e2e tests — plus `case_target_tile(case)`, which lifts a realization corpus case's target for the
tests that schedule a real attention tree, and the `requires_cuda` skip marker. A case records one entry per kernel of
the set it realizes, so a test reads the case's target through that helper rather than asserting the file holds one
entry. `tests/compiler/conftest.py` owns the `run_graph` parametrized fixture.

## Covered Rules

### Decomposition (`passes/frontend/decomposition/`)

| Rule file          | Op                      | Structural | Correctness       |
|--------------------|-------------------------|------------|-------------------|
| `007_conv1d.py`    | `Conv1dOp`              | —          | ✓ (dense, depthwise) |
| `008_conv_transpose1d.py` | `ConvTranspose1dOp` | —          | ✓ (polyphase, ± padding) |
| `009_conv2d.py`    | `Conv2dOp`              | —          | ✓ (± padding)     |
| `010_sdpa.py`      | `SdpaOp`                | ✓          | ✓                 |
| `020_operation_texts.py` | every operation Loop IR does not hold | ✓ (types, PTX) | ✓ (against torch, at f16, bf16 and f32) |
| `030_pow.py`       | `ElementwiseOp("pow")`  | ✓          | ✓                 |
| `040_linear.py`    | `LinearOp`              | ✓          | ✓ (± bias)        |
| `070_matmul.py`    | `MatmulOp`              | ✓          | ✓ (± bias)        |
| `090_mean.py`      | `MeanOp`                | ✓          | ✓                 |
| `110_unsqueeze.py` | `UnsqueezeOp`           | —          | ✓ (dim=0, dim=-1) |
| `120_transpose.py` | `TransposeOp`           | —          | ✓                 |
| `130_reshape.py`   | `ReshapeOp`             | —          | ✓                 |
| `140_slice.py`     | `SliceOp`               | —          | ✓                 |
| `150_cat.py`       | `CatOp`                 | —          | ✓ (1, 2, 3 tensors) |

### Optimization (`passes/frontend/optimization/`)

| Rule file                          | Op                          | Structural | Correctness                       |
|------------------------------------|-----------------------------|------------|-----------------------------------|
| `002_insert_broadcast_indexmap.py` | `ElementwiseOp` (broadcast) | ✓          | ✓ (1D, scalar, 3D, RMSNorm chain) |

### Lowering to loops and fusion (`passes/loop/lowering/` + `passes/loop/fusion/`)

Lowering wraps each surviving tensor primitive (elementwise / reduce / scan / indexmap / gather) in a single-op
`LoopOp`. Fusion takes a maximal downstream region; separate terminal branches become output ports, and the join
makes each loop's stored value a subroutine and each read of it a call, so a producer two roots read is one value.
`test_fusion_rules.py` runs lowering followed by fusion as a single pass; `tests/compiler/ir/loop/test_splicer.py`
covers several roots, the scope rules and output equivalence clusters directly, while the pass tests exercise the
resulting graph through Loop and CUDA lowering. A fused kernel keeps a subroutine where a value is repeated work, so a
test that counts the statements of what was fused reads the kernel with its subroutines written out
(`LoopOp.written_out()`), as the lift does; `tests/compiler/ir/loop/test_subroutine.py` holds two projections against
one operand, each read once, to one reduction and no subroutine, and `test_subroutine_seams.py` holds a kernel to its
stored definition, calls and all.
`test_maximal_fusion.py` holds the partition itself: every join's kernel is a kernel of the fused graph, the pass
read again on its own result joins nothing, and three graphs built by hand on which two legal choices exclude each
other fuse into the same kernels under five hash seeds.
`test_roll_recurrence.py` keeps a chain that re-derives no state when fused (`x * x * x`, `tanh(tanh(x))`) in that fused
region, while chains that read their state at another cell, or whose states are read outside the chain, roll.
`test_chunk_loop.py` holds a Python loop over chunks to one copy of its work: the fused kernel of a loop with no state,
written out, has the same statements at 4 and at 8 chunks, and so does the chunked gated delta rule's, and both match
eager on the host runner.

| Rule file                                    | Op                                     | Tested via                                                                         |
|----------------------------------------------|----------------------------------------|------------------------------------------------------------------------------------|
| `loop/lowering/010_lower_elementwise.py`     | `ElementwiseOp` → `LoopOp`             | `test_fusion_rules.py` (pass fixpoint)                                             |
| `loop/lowering/020_lower_reduce.py`          | `ReduceOp` → `LoopOp`                  | `test_fusion_rules.py::test_contraction_*`                                         |
| `loop/lowering/025_lower_scan.py`            | `ScanOp` → `LoopOp`                    | `test_pipeline_semantics.py::test_scan_*`                                          |
| `loop/lowering/030_lower_indexmap.py`        | `IndexMapOp` → `LoopOp`                | `test_optimization_rules.py::test_matmul_with_transpose_fuses_to_one_kernel` (e2e) |
| `loop/lowering/040_lower_gather.py`          | `GatherOp` → `LoopOp`                  | `test_torch_ops.py::test_gather`                                                   |
| `loop/lowering/090_spell_store_rounding.py` | public narrowing boundary → typed copy | `test_spell_store_rounding.py`                                                     |
| `loop/fusion/010_merge_loop_ops.py`          | `LoopOp` → `LoopOp` (splice)           | `test_fusion_rules.py` (fixpoint)                                                  |
| `loop/fusion/020_type_loads.py`              | `LoopOp` → `LoopOp` (loads typed)      | `test_range_is_a_coordinate.py` (the fold), `test_subroutine_seams.py` (the seams) |

Numerical correctness for lowered and merged kernels runs through the
numpy backends in three places:

- `test_fusion_rules.py::test_*_correctness` — runs the pre- and
  post-fusion graph through `NumpyBackend` (which uses `LoopOp.forward`
  post-fusion) and asserts outputs match.
- `tests/compiler/e2e/test_accuracy.py` — full-pipeline coverage on
  toy shapes (pointwise, reduce, matmul, RMSNorm, softmax) via the
  `run_graph` fixture parameterized over `numpy` / `loop` / `cuda`.
- `tests/compiler/e2e/test_block.py` — real transformer block (TinyLlama
  layer 0 with random weights, `seq_len=8` for the CPU lane, `seq_len=32`
  for the CUDA lane) compiled end-to-end and compared against PyTorch
  eager. The `_cpu` variant runs `LoopBackend` + CPU eager (always
  on, ~3s); the `_cuda` variants are gated by `@requires_cuda`.

### Tile lowering (`passes/tile/`)

Independent equal-domain output sweeps have structural and numerical reform checks. Equal flat sweeps become one
shared-input contraction, and both results are compared with NumPy. Sweeps whose axes do not pair one to one stay
apart: a rectangular sweep flattened onto a flat one, or the axes a transposed domain leaves beside its shared input
coordinates, would be read as digits of the other's loop, which the merge of sibling nests matches to no whole loop.
Equal single-axis symbolic domains and windows stay intact. Unequal domains or windows, incompatible or repeated input
coordinates, cross-coordinate dependencies, variable capture, scalar coordinate uses, and repeated output buffers
retain their existing form. Separate Fold tests hold expression
substitution to its parameter-binding and closure contracts.

`test_twisted_rewrite.py` traces softmax, SDPA, and causal SDPA through total lift and the same `020_twisted` rule,
then checks the resulting carrier arity, the derived contraction sites, and that plain and causal SDPA reach both MMA
sites through the CUDA pipeline. It also runs pairs over one row and over two rows of a buffer on the host: only the
first fuse, and every kernel computes what it did before the rewrite. The direct projection boundary exhaustively compares its production rows with the
literal compatible subset of the independent Cartesian product before checking materialization. The plain-reduction
boundary also compares the production set with that literal reference: its independent product contains mismatched
node and kernel worker choices that only the compatibility relation may reject. `test_schedule_walk.py` pins the
target enumeration contracts — independent node and edge domains, traversal-order-invariant compatible membership,
computed and derived folds keyed as schedule sites, and exact pins — without flattening a live space into test memory.
The scalar-contraction boundary likewise compares production with the literal reference, proves the independent
product is larger than the accepted set, and checks that a selected output tile alone produces placed materialization
geometry.
The gmem-direct tensor-core boundary repeats that proof over a typed f16 contraction and asserts that the independent
kernel domain contains both warp inventories and raster choices. It also proves that compatibility rejects grouped
rasterization beside every untiled node choice.
The staged-edge boundary limits the transport catalog to one copy choice, projects that choice independently onto both
operand edges, and compares production against the literal product. Only equal edge choices survive compatibility,
and expanding a selected staged row derives one `ResolvedStage` per edge without changing the typed schedule.
The compute-fill boundary makes the same bounded comparison with direct, `d1/smem`, and `d2/smem` edge factors. A
warp node that needs the fill accepts only equal smem edges, while scalar support keeps direct transport in each
independent public factor.
The schedule-restriction boundary proves that exact `WORK` and addressed `TILE` parameters leave every independent
factor unchanged, then compares production with Algorithm 1(c, p, t) under the same immutable `c`. The production
driver carries that context intact. The context may prune a prefix when the restriction and compatibility state prove
that it has no accepted completion; an opaque predicate exposes no such proof and is observed only at complete
assignments. The test deliberately bounds the factor catalogs so the literal oracle remains fast. A complete `c` also
proves its singleton without changing a factor. Composed GPU cases cover nested and sibling fragment agreements; no
composed-only enumerator or post-product membership rule exists.
The structural-split boundary proves that the outer pass consumes a pinned GRID stage before constructing `c` for a
fresh piece. The piece's schedule restriction therefore compares only the remaining schedule stages. Sampled walks
and composed cross-CTA split pieces exercise the same enumeration, and the duration baseline records their bounded
test cost.
The producer-band boundary projects uniform, `+p1`, and `+p2` kernel choices before reading parameters, proves an exact
`WORK` parameter leaves that domain unchanged, and checks that only compatible TMA edge assignments survive.
The shared-constant cone fixture also pins a multi-channel contraction to the scalar tier: every channel remains in one
serial Fold body, so independently spliced operand cones share the one legal broadcast binding.
`test_move_catalog.py` also pins the pure-register, one-dimensional thread, parallel-register, and cooperative-width ×
ILP catalog products, then verifies that a matching `WORK` pin selects only existing rows and an unmatched pin returns
no row, so restriction cannot manufacture a worker inventory. Precision gates restrict atom choices that remain in the
fixed domain; exact raster parameters likewise cannot add a value outside the static raster catalog.
`test_schedule_pool_cache.py` pins the session memo:
sharing, hit equality, read-only payloads, and the keying that holds pin states, dtypes, extents, stores and the
sample apart. `test_move_catalog.py` checks that independent
roots with reversed M/N readings combine only when their tile
widths and unit counts match on the physical output axes, and that f32 computed-A contractions retain scalar
output-tile rows when no MMA atom applies. `test_cut_forks.py` covers the placement fork over a kernel's subroutines:
which values are seams, that one producer serves every reader of a value read at several coordinates, the dtype a
workspace holds, that the pieces of a cut compute what the fused kernel computes when run on the host, and each
representative cut pinned through CUDA lowering. `test_cut_pieces.py` covers what a cut leaves: the output regions and
the full-projection cut, a named piece consuming successive placement pins while an unknown pin stays unmatched,
recorded routes and their restamp onto fresh pieces, and the cross-CTA splits of a cut kernel set.
`test_subroutine_seams.py` covers a stored kernel holding no call, the outlined body its seams are read from, and
their spelling.
The recipe program's monoid laws are covered
independently by `tests/compiler/ir/pure/test_twist.py`; end-to-end softmax and attention accuracy remain covered by
the e2e suites.

The chunk-staging tests compare one- and two-buffer causal TMA attention against PyTorch on several random inputs.
These exercise shared-memory reuse across the generic and asynchronous proxies on a live GPU supporting TMA.

`test_volta_mma.py` covers the SM70 atom as one capability family: cooperative global loads, paired crosswise and
congruous staged layouts with their interleaved accumulator map, the policy-off and gmem-direct gather fallbacks,
packed output stores including M-only tails, computed operands, C-to-A repacking for paired attention contractions,
per-atom row reduction, and causal coordinate masking. The realization corpus supplies the exact-GPU build and
correctness checks for the schedules that combine those paths.

## Adding a New Rule Test

When adding a new rewrite rule, add both test types in `test_decompose_rules.py`:

```python
def test_<op>_decomposes():
    """Structural: verify the original op is gone and expected ops are present."""
    ...

def test_<op>_correctness():
    """Numerical: verify before == after through the numpy backend."""
    g = _make_<op>_graph()
    inputs = {"x": rng.standard_normal(...).astype(np.float32)}
    before = _run(g, inputs)
    after = _run(_apply(g, _load("<rule_file>.py")), inputs)
    _assert_close(before, after)
```

Use small concrete shapes (avoid symbolic dims) so the numpy backend
can execute the graph. `IndexMapOp.forward` iterates in Python, so keep
tensor sizes under ~1000 elements for fast tests.

Register carry tests cover strict schedule round trips, precision gating, ownership refusals, and a chunk loop
inside one launch on both sm70 and modern targets. CUDA cases check old-state reads, uneven GDN matrices, both
accumulation precisions, and absence of spills against the Loop reference. The real Qwen3.5 trace checks that the
correction product is reused by its two consumers. Nonzero seed tensors with singleton dimensions exercise both
classic and register addressing, and time-dependent lifts retain their time binding after root extraction.
Independent output sweeps, including dead loads left after lifting, have structural and numerical checks. Vector
memory tests prove alignment across complete row strides, not just the last coordinate.
Volta corpus cases exercise the shared FP16 promotion in direct and staged matrix schedules.
Native FP4 staging tests refuse symbolic K and symbolic-row TMA, and reuse one CUDA compilation across runtime
row counts 1, 17, 63, 64, 65, 128, 256 and 512 against independently decoded NumPy inputs with non-power-of-two
scales, at K=768 and K=5120.
Register epilogue tests check block-scale and split-coordinate loads at each fragment element, including a quotient
boundary. Packed FP4 output has corpus coverage and independent bit-for-bit NumPy checks at static width 16 and
runtime width 65; its conversion helper must be defined in the rendered kernel, including fused store epilogues.
