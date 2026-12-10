"""The tune DB's tables: measurements of compilable kernels keyed by context, kernel, bindings and
schedule row; the kernel rows; the decisions that mint pieces; and what happens to a
file another emmy wrote — a writer re-creates every table, a reader refuses it, nothing migrates."""

from __future__ import annotations

import multiprocessing
import sqlite3
from dataclasses import replace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.pipeline.search.db import PerfRow, RoutingRow, SearchDB, knobs_json
from tests.compiler.pipeline.search.helpers import kernel_row, perf_row

_5090 = "NVIDIA GeForce RTX 5090"
_PRO_6000 = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
_ROW = {"WORK": "t16"}


def _ctx(gpu_name: str, *, fast_math: bool = False) -> Context:
    return Context.from_target((12, 0), gpu_name=gpu_name, precision={"FAST_MATH": fast_math})


def _db(*kernels: str, **symbolic: tuple[str, ...]) -> SearchDB:
    """An in-memory instance holding a kernel row per name (a ``symbolic`` keyword names a kernel's dims)."""
    db = SearchDB()
    for k in kernels:
        db.record_kernel(kernel_row(k, symbolic=symbolic.get(k, ())))
    return db


def _record(db: SearchDB, ctx: Context, kernel: str, us: float, *, bindings: dict | None = None, knobs: dict | None = None, **kw) -> None:
    kw.setdefault("status", "ok")
    db.record_perf(ctx, kernel, bindings=bindings or {}, knobs=_ROW if knobs is None else knobs, us=us, **kw)


def _held(db: SearchDB, ctx: Context, kernel: str, *, bindings: dict, knobs: dict) -> PerfRow | None:
    """The row ``db`` holds of this kernel variant under ``ctx``'s card and regime, whatever its status."""
    want = (ctx.hardware_id(), ctx.arch(), ctx.cold_cache, ctx.precision_pins(), kernel, bindings, knobs)
    return next((r for r in db.iter_perf_rows() if (r.gpu, r.arch, r.cold_cache, r.precision, r.kernel, r.bindings, r.knobs) == want), None)


def test_a_re_measurement_replaces_the_row_and_a_failure_does_not() -> None:
    """The row written last wins, faster or slower — a measurement is of the kernel as it is now — while a
    ``bench_fail`` is a flag, not a measurement, and leaves a clean row alone."""
    db, ctx = _db("k"), _ctx(_5090)
    _record(db, ctx, "k", 100.0)
    _record(db, ctx, "k", 120.0)
    assert _held(db, ctx, "k", bindings={}, knobs=_ROW).us == 120.0
    _record(db, ctx, "k", 1.0, status="bench_fail", error="timeout")
    row = _held(db, ctx, "k", bindings={}, knobs=_ROW)
    assert (row.status, row.us) == ("ok", 120.0)


def test_two_cards_sharing_a_capability_keep_their_own_rows() -> None:
    """Both cards are sm_120, so the regime alone cannot tell them apart. Keyed on it, the second
    card's row would replace the first's, and the first card would deploy a latency it never
    measured."""
    db = _db("k")
    a, b = _ctx(_5090), _ctx(_PRO_6000)
    _record(db, a, "k", 100.0)
    _record(db, b, "k", 80.0)

    assert _held(db, a, "k", bindings={}, knobs=_ROW).us == 100.0
    assert _held(db, b, "k", bindings={}, knobs=_ROW).us == 80.0
    assert db.measured(a, "k", bindings={}) == [(_ROW, 100.0)]
    rows = {r.gpu: r for r in db.iter_perf_rows()}
    assert set(rows) == {_5090, _PRO_6000}
    assert (rows[_5090].cc, rows[_5090].backend) == (120, "cuda")


def test_the_regime_is_its_precision_decisions() -> None:
    """A fast-math compile is another context and reads none of the plain rows; the umbrella and the decisions it
    implies, spelled one by one, are one context."""
    db = _db("k")
    _record(db, _ctx(_5090), "k", 100.0)
    assert _held(db, _ctx(_5090, fast_math=True), "k", bindings={}, knobs=_ROW) is None
    _record(db, _ctx(_5090, fast_math=True), "k", 90.0)
    spelled = Context.from_target((12, 0), gpu_name=_5090, precision={"FAST_MATH": True, "FLUSH_TO_ZERO": True})
    assert spelled.structural_key() == _ctx(_5090, fast_math=True).structural_key()
    assert _held(db, spelled, "k", bindings={}, knobs=_ROW).us == 90.0
    assert {r.precision["FAST_MATH"] for r in db.iter_perf_rows()} == {False, True}
    assert db._conn.execute("SELECT COUNT(*) FROM context").fetchone() == (2,)


def test_one_dynamic_kernel_benched_at_two_sizes_is_two_rows() -> None:
    """A kernel's identity ignores its hint, so without the sizes in the key the rows of one dynamic
    kernel at two sizes would meet and the size benched last would price both."""
    db, ctx = _db("k"), _ctx(_5090)
    _record(db, ctx, "k", 100.0, bindings={"seq_len": 512})
    _record(db, ctx, "k", 800.0, bindings={"seq_len": 4096})
    assert _held(db, ctx, "k", bindings={"seq_len": 512}, knobs=_ROW).us == 100.0
    assert _held(db, ctx, "k", bindings={"seq_len": 4096}, knobs=_ROW).us == 800.0
    assert _held(db, ctx, "k", bindings={}, knobs=_ROW) is None


def test_cold_and_hot_measurements_never_replace_or_price_each_other() -> None:
    db = _db("k")
    hot = _ctx(_5090)
    cold = replace(hot, cold_cache=True)
    assert hot.structural_key() != cold.structural_key()
    _record(db, hot, "k", 10.0)
    assert _held(db, cold, "k", bindings={}, knobs=_ROW) is None
    assert not db.has_perf(cold)
    _record(db, cold, "k", 30.0)
    for ctx, latency in ((hot, 10.0), (cold, 30.0)):
        row = _held(db, ctx, "k", bindings={}, knobs=_ROW)
        assert row.us == latency
        assert row.cold_cache == ctx.cold_cache
        assert db.measured(ctx, "k", bindings={}) == [(_ROW, latency)]
    db.forget(cold, "measured")
    assert _held(db, cold, "k", bindings={}, knobs=_ROW) is None
    assert _held(db, hot, "k", bindings={}, knobs=_ROW).us == 10.0


@pytest.mark.parametrize(
    "name",
    [
        "FAST_EXP",
        "F16_MMA_F32_ACC",
        "FP8_MMA",
        "TF32_MMA",
        "F32_AS_BF16_MMA",
        "FAST_DIV",
        "FAST_SQRT",
        "FLUSH_TO_ZERO",
        "CONTRACT_FMA",
    ],
)
@pytest.mark.parametrize("umbrella", [False, True])
def test_independent_precision_regimes_never_replace_or_price_each_other(name, umbrella) -> None:
    from emmy.compiler.pipeline.knob import get
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.pipeline.search.space import precision_default

    default = precision_default(get(name), umbrella)
    contexts = []
    for enabled in (default, not default):
        with pinned_knobs({"FAST_MATH": umbrella, name: enabled}):
            contexts.append(Context.from_target((12, 0), gpu_name=_5090))
    ordinary, override = contexts
    assert ordinary.structural_key() != override.structural_key()
    # Later ambient changes cannot change either captured regime.
    with pinned_knobs({"FAST_MATH": not umbrella, name: default}):
        assert override.precision_pins()[name] is not default
    db = _db("k")
    _record(db, ordinary, "k", 1.0)
    assert db.best_per_op_time(override, "k", bindings={}) is None
    _record(db, override, "k", 2.0)
    for ctx, us in ((ordinary, 1.0), (override, 2.0)):
        assert db.best_per_op_time(ctx, "k", bindings={}) == us
        assert _held(db, ctx, "k", bindings={}, knobs=_ROW).us == us
    db.forget(override, "measured")
    assert db.best_per_op_time(override, "k", bindings={}) is None
    assert db.best_per_op_time(ordinary, "k", bindings={}) == 1.0


def test_a_read_row_holds_its_schedule_row_alone() -> None:
    """A read row names its kernel by exact identity and holds the schedule row and nothing else: the kernel's stamps
    are computed from its definition where a row is featurized, never stored beside it. A knob's value is its
    spelling, so a row written with a number and read by its text is one row."""
    db, ctx = _db("a", "b"), _ctx(_5090)
    _record(db, ctx, "a", 100.0)
    _record(db, ctx, "b", 200.0)
    _record(db, ctx, "b", 300.0, knobs={"RASTER": 4})
    _record(db, ctx, "b", 250.0, knobs={"RASTER": "4"})
    assert db.measured(ctx, "b", bindings={}) == [({"RASTER": "4"}, 250.0), (_ROW, 200.0)]
    rows = {r.kernel: r.knobs for r in db.iter_perf_rows() if r.knobs == _ROW}
    assert rows == {"a": {"WORK": "t16"}, "b": {"WORK": "t16"}}
    # The empty row is a schedule too: a forkless kernel's one measurement.
    _record(db, ctx, "a", 50.0, knobs={})
    assert _held(db, ctx, "a", bindings={}, knobs={}).us == 50.0


def test_a_placement_knob_is_refused_as_a_measurement() -> None:
    """A row spelling a cut or a cross-CTA split is a kernel-set decision — a routing row — never a
    measurement of one kernel; the in-kernel half of ``REDUCE`` is a schedule knob like any other."""
    db, ctx = _db("k"), _ctx(_5090)
    with pytest.raises(ValueError, match="placement knob"):
        _record(db, ctx, "k", 1.0, knobs={"PLACE@s_0123456789ab": "cut"})
    with pytest.raises(ValueError, match="placement knob"):
        _record(db, ctx, "k", 1.0, knobs={"REDUCE": "g2k"})
    _record(db, ctx, "k", 1.0, knobs={"REDUCE": "coop"})
    assert _held(db, ctx, "k", bindings={}, knobs={"REDUCE": "coop"}) is not None


def test_a_kernel_row_is_written_once_and_read_back_under_its_key() -> None:
    db = SearchDB()
    db.record_kernel(kernel_row("k"))
    db.record_kernel(kernel_row("k"))
    [row] = list(db.iter_kernels())
    assert (row.name, row.exact_identity) == ("k_k", "k"), "the stored key is the row's identity; nothing lifts the wire to learn it"


#: Pins for the tune DB's identity computation: a formed kernel, a split's partial, a twisted softmax, attention,
#: a contraction and a piece formed from no loop op. Re-pinning a changed corpus body does not change the DB version.
_PINNED_IDENTITIES = {
    ("reduce/cross-cta-sum-kernel.json", 0): "aee18fd8b70ef8deb26b624698c57faa",
    ("reduce/cross-cta-sum-kernel.json", 1): "7aae6e57f787b76557f66951f75fdbad",
    ("reduce/online-softmax-4x128.json", 0): "3127e5e9abd4528aae4ae94f2b993890",
    ("attention/sdpa-hd128-softmax-v-mma.json", 0): "4a2b2de512f3683597e41d8318ac0f33",
    ("matmul/bf16-mma-sm120.json", 0): "f69100f62f2324896f9ea9e48bebda89",
    ("fused/nvfp4-gate-up-requant-place-cut.json", 2): "f353c1110abcce38aed925ade88efb22",
}


def test_the_identity_the_db_keys_kernels_by_is_the_one_its_version_was_cut_at() -> None:
    """A kernel row's key is computed from its Loop IR by live code, and a tune DB keeps the keys it was written
    with. So a change to that computation leaves every stored key naming nothing — silently, since the columns do
    not change. Changed computation requires a ``db.VERSION`` bump before re-pinning. When a corpus body changed,
    first verify its prior wire still computes the old identity; then re-pin that input without a version bump."""
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from tests.compiler.realization import helpers as corpus

    for (case, ref), identity in _PINNED_IDENTITIES.items():
        assert GoldenFile.load(corpus.CASES_DIR / case).kernel(ref).exact_identity == identity, (case, ref)


def test_context_keys_match_the_db_version_and_ignore_later_ambient_pins(monkeypatch) -> None:
    from emmy.compiler.pipeline.search.space import precision_pins
    from emmy.compiler.structural import digest

    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    monkeypatch.setenv("EMMY_FAST_EXP", "1")
    expected = {
        None: "977bcdafcaa91afac062d92aa6e330d0838bdc6fe61283069ecf6cfde850700b",
        "FAST_EXP": "90cd1164cf47eb7f85b8faf0becd4d57c48431e9fccb23be159e1b158da77c49",
        "F16_MMA_F32_ACC": "22ff8c26b48dd401609fb9a0da7aacea341325dbeacab4fad5f8eb77c43eb8e8",
        "FP8_MMA": "dd3f0181b16c2c227004b009cb42851e4357cb52657a8dd6a533fd3d26abd4b3",
        "TF32_MMA": "b57f57801d644d280d33c02b652fd7803c1b727315a079ff094021f54d5fffb1",
        "F32_AS_BF16_MMA": "4f16470ca5897518fa7ce604e92f37d88c06fe579d685613553c72b55d22e3fb",
    }
    for name, key in expected.items():
        ctx = Context.from_target((12, 0), precision={name: True} if name else {})
        assert ctx.structural_key() == key, "context identity changes require a DB version bump"
    for fast_math in (False, True):
        for cold in (False, True):
            ctx = Context.from_target((12, 0), precision={"FAST_MATH": fast_math}, cold_cache=cold)
            pins = tuple(precision_pins({"FAST_MATH": fast_math}).items())
            key = digest("Context", (12, 0), ("precision", pins), *(("cold-cache",) if cold else ()))
            assert ctx.structural_key() == key, "a regime's key is its capability, precision decisions and cache mode"
    assert Context.from_target((12, 0), precision={"FAST_EXP": False}).structural_key() == expected[None]


def test_a_file_written_under_another_version_is_re_created(tmp_path) -> None:
    """The columns of a file an older identity computation wrote are this DDL's, so only the version tells it
    apart: a writer re-creates it, a reader refuses it."""
    from emmy.compiler.pipeline.search.db import VERSION

    path = tmp_path / "autotune.db"
    db = SearchDB(path)
    db.record_kernel(kernel_row("k"))
    db.record_perf_row(perf_row("k", us=60.0))
    db._conn.execute(f"PRAGMA user_version = {VERSION - 1}")
    db.close()

    with pytest.raises(RuntimeError, match="written by another emmy"):
        SearchDB.open_readonly(path)
    db = SearchDB(path)
    assert list(db.iter_perf_rows()) == [] and list(db.iter_kernels()) == []
    db.close()


def test_a_routing_row_holds_one_piece_per_position_and_a_later_splice_replaces_it() -> None:
    db = _db("p", "c1", "c2")
    db.record_routing(RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("c1", "c2")))
    assert list(db.iter_routing()) == [RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("c1", "c2"))]
    db.record_routing(RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("c2",)))
    db.record_routing(RoutingRow(parent="p", arm={"REDUCE": "g2k"}, children=("c1", "c2")))
    assert [(r.arm, r.children) for r in db.iter_routing()] == [
        ({"PLACE@s_0123456789ab": "cut"}, ("c2",)),
        ({"REDUCE": "g2k"}, ("c1", "c2")),
    ]
    with pytest.raises(ValueError, match="placement knobs only"):
        db.record_routing(RoutingRow(parent="p", arm={"WORK": "t16"}, children=("c1",)))
    with pytest.raises(sqlite3.IntegrityError):
        db.record_routing(RoutingRow(parent="p", arm={"PLACE": "cut"}, children=("ghost",)))


def test_a_routing_row_whose_piece_is_its_parent_is_refused() -> None:
    """A decision is priced as the sum of its pieces' prices. One that names its parent among them prices the parent
    through itself: a tune stored such a row, and every compile that priced the kernel after it ran without end. The
    DB refuses the row, and the prices it holds stay what they were."""
    db, ctx = _db("p", "c1"), _ctx(_5090)
    _record(db, ctx, "p", 100.0)
    with pytest.raises(ValueError, match="pieces include its parent"):
        db.record_routing(RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("p", "c1")))
    assert list(db.iter_routing()) == []
    assert db.best_per_op_time(ctx, "p", bindings={}) == 100.0


def test_best_per_op_time_prices_a_leaf_or_the_sum_of_its_pieces() -> None:
    """A kernel's best time is its fastest ok row, or — when a decision cut it — the sum of its pieces'
    fastest rows, each piece at its own projection of the parent's bindings, all-or-nothing."""
    db, ctx = _db("p", "c1", "c2", c1=("seq_len",)), _ctx(_5090)
    at = {"seq_len": 512}
    assert db.best_per_op_time(ctx, "p", bindings=at) is None
    db.record_routing(RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("c1", "c2")))
    _record(db, ctx, "c1", 30.0, bindings=at)  # c1 kept the symbolic dim: benched at the parent's size
    assert db.best_per_op_time(ctx, "p", bindings=at) is None, "c2 has no row: the cut is unpriced"
    _record(db, ctx, "c2", 50.0)  # c2 went static: its bindings are {}
    assert db.best_per_op_time(ctx, "p", bindings=at) == 80.0
    _record(db, ctx, "p", 100.0, bindings=at)  # the fuse arm measured as a leaf
    assert db.best_per_op_time(ctx, "p", bindings=at) == 80.0
    _record(db, ctx, "p", 70.0, bindings=at, knobs={"WORK": "t32"})
    assert db.best_per_op_time(ctx, "p", bindings=at) == 70.0
    assert db.best_per_op_time(ctx, "p", bindings={"seq_len": 4096}) is None, "nothing measured at that size"
    _record(db, ctx, "c1", 1.0, bindings=at, status="bench_fail", knobs={"WORK": "t8"})
    assert db.best_per_op_time(ctx, "c1", bindings=at) == 30.0


def test_a_nested_cut_prices_through_its_pieces_and_the_cut_piece_needs_no_row() -> None:
    """Only a compiled kernel has a perf row. A piece that was cut again is priced from its own pieces,
    exactly as its parent is, so the outer decision prices as the sum down the tree — all-or-nothing at
    every level."""
    db, ctx = _db("p", "c1", "c2", "d1", "d2"), _ctx(_5090)
    db.record_routing(RoutingRow(parent="p", arm={"PLACE@s_0123456789ab": "cut"}, children=("c1", "c2")))
    db.record_routing(RoutingRow(parent="c2", arm={"PLACE@store.1": "cut"}, children=("d1", "d2")))
    _record(db, ctx, "c1", 30.0)
    _record(db, ctx, "d1", 10.0)
    assert db.best_per_op_time(ctx, "p", bindings={}) is None, "d2 has no row: c2 is unpriced, so p's cut is"
    _record(db, ctx, "d2", 5.0)
    assert db.best_per_op_time(ctx, "c2", bindings={}) == 15.0
    assert db.best_per_op_time(ctx, "p", bindings={}) == 45.0
    assert db.priced_arms(ctx, "p", bindings={}) == [({"PLACE@s_0123456789ab": "cut"}, 45.0)]
    assert _held(db, ctx, "c2", bindings={}, knobs=_ROW) is None, "the cut piece has no row of its own"


def test_a_knob_row_has_one_spelling_and_no_lossy_fallback() -> None:
    """The spelling identifies a row, so two writers must agree on it, and a value json cannot spell
    raises rather than turning into a string that would key a second row for the same kernel. An int
    and a float are two spellings on purpose: a writer that passed one for the other would be a
    different vocabulary, not the same row."""
    assert knobs_json({"b": 1.0, "a": "t16"}) == knobs_json({"a": "t16", "b": 1.0}) == '{"a":"t16","b":1.0}'
    assert knobs_json({"x": 128}) != knobs_json({"x": 128.0})
    with pytest.raises(TypeError):
        knobs_json({"x": object()})
    with pytest.raises(ValueError):
        knobs_json({"x": float("nan")})


def _write_older_emmy_file(path) -> None:
    """A tune DB as the emmy of PR #839 wrote it: a ``perf`` table with other columns, beside tables
    nothing reads any more."""
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE perf (gpu TEXT NOT NULL, context_key TEXT NOT NULL, op_key TEXT NOT NULL, backend TEXT NOT NULL, "
        "status TEXT NOT NULL, "
        "latency_us_median REAL NOT NULL, latency_us_min REAL NOT NULL, latency_us_max REAL NOT NULL, latency_us_mean REAL NOT NULL, "
        "latency_us_variance REAL NOT NULL, n_samples INTEGER NOT NULL, measured_at TEXT NOT NULL, knobs TEXT NOT NULL DEFAULT '{}', "
        "captured INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (gpu, context_key, op_key, backend))"
    )
    old.execute(
        "INSERT INTO perf VALUES ('g', 'ctx', 'k', 'cuda', 'ok', 50.0, 50.0, 50.0, 50.0, 0.0, 30, '2026-01-01T00:00:00+00:00', '{}', 1)"
    )
    old.execute("CREATE TABLE kernel_set (parent TEXT, decision TEXT, children TEXT)")
    old.execute("CREATE TABLE schedule_knob (schedule INTEGER, name TEXT, value TEXT)")  # a knob row was rows of its own
    old.execute("CREATE TABLE cuda_op (key TEXT PRIMARY KEY, kernel_source TEXT NOT NULL)")
    old.commit()
    old.close()


def test_a_file_missing_one_table_is_re_created_by_a_writer_and_refused_by_a_reader(tmp_path) -> None:
    """A file holding some of the tables and not the rest — an interrupted creation, an emmy one table
    older — is not this schema either: accepted, it would fail on the first read of what is missing."""
    path = tmp_path / "autotune.db"
    db = SearchDB(path)
    db.record_kernel(kernel_row("k"))
    db.record_perf_row(perf_row("k", us=60.0))
    db._conn.execute("PRAGMA foreign_keys = OFF")
    db._conn.execute("DROP TABLE routing")
    db.close()

    with pytest.raises(RuntimeError, match="written by another emmy"):
        SearchDB.open_readonly(path)
    db = SearchDB(path)
    tables = {r[0] for r in db._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "routing" in tables and list(db.iter_perf_rows()) == [] and list(db.iter_kernels()) == []
    db.close()


def test_a_file_another_emmy_wrote_is_re_created_whole_by_a_writer_and_refused_by_a_reader(tmp_path) -> None:
    """Nothing migrates: the rows are regenerable, and a migration would be a second schema to carry.
    A writer open re-creates EVERY table (dropping one would orphan the rows that reference it) and
    the tables nothing reads; a read-only open cannot re-create anything, so it refuses the file and
    names the fix. Foreign keys are enforced from then on."""
    path = tmp_path / "autotune.db"
    _write_older_emmy_file(path)

    with pytest.raises(RuntimeError, match="written by another emmy"):
        SearchDB.open_readonly(path)

    db = SearchDB(path)
    assert list(db.iter_perf_rows()) == []
    tables = {r[0] for r in db._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"source", "kernel", "context", "routing", "taken", "constant", "perf"}
    with pytest.raises(sqlite3.IntegrityError):
        db.record_perf_row(perf_row("ghost", us=1.0))  # no kernel row behind it
    db.record_kernel(kernel_row("k"))
    db.record_perf_row(perf_row("k", us=60.0))
    db.close()

    ro = SearchDB.open_readonly(path)
    assert [(r.us, r.knobs["WORK"]) for r in ro.iter_perf_rows()] == [(60.0, "w1x8")]
    ro.close()


def _open_together(barrier, path: str) -> None:
    barrier.wait()
    SearchDB(path=path)


def test_processes_opening_one_fresh_file_at_once_all_succeed(tmp_path):
    """The suite's CLI subprocesses open the same file within milliseconds of each other. Every one
    must succeed: the first creates the tables under the write lock, the others wait for it and find
    them, instead of each seeing no tables and colliding on CREATE TABLE."""
    path = tmp_path / "autotune.db"
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(6)
    procs = [ctx.Process(target=_open_together, args=(barrier, str(path))) for _ in range(6)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(120)
    assert [proc.exitcode for proc in procs] == [0] * 6
    tables = {row[0] for row in sqlite3.connect(path).execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"kernel", "perf"} <= tables


def test_a_transaction_commits_its_writes_together_or_none(tmp_path) -> None:
    """A bulk import writes inside one transaction: what it wrote commits at the end, and an error leaves nothing."""
    db = SearchDB(tmp_path / "tune.db")
    with db.transaction():
        db.record_source("golden:a")
        db.record_source("golden:b")
    with pytest.raises(RuntimeError), db.transaction():
        db.record_source("golden:c")
        raise RuntimeError("the import failed")
    assert db.sources() == {"golden:a", "golden:b"}
    assert SearchDB(tmp_path / "tune.db").sources() == {"golden:a", "golden:b"}


def test_a_kernel_is_read_at_the_sizes_a_compile_binds_it_at() -> None:
    """A compile reads a kernel's clean rows at its own sizes, and a row that names no size at every size; a row at
    another size, a failed row and a row with no time are not what it deploys."""
    db, ctx = _db("k"), _ctx(_5090)
    _record(db, ctx, "k", 100.0, bindings={"seq_len": 512})
    _record(db, ctx, "k", 800.0, bindings={"seq_len": 4096}, knobs={"WORK": "t32"})
    _record(db, ctx, "k", 300.0, knobs={"WORK": "t8"})
    _record(db, ctx, "k", 0.0, bindings={"seq_len": 512}, knobs={"WORK": "t4"})
    _record(db, ctx, "k", 2e6, bindings={"seq_len": 512}, knobs={"WORK": "t2"}, status="bench_fail")
    assert db.measured(ctx, "k", bindings={"seq_len": 512}) == [(_ROW, 100.0), ({"WORK": "t8"}, 300.0)]
    assert db.measured(ctx, "k", bindings={"seq_len": 4096}) == [({"WORK": "t32"}, 800.0), ({"WORK": "t8"}, 300.0)]
    assert db.sizes(ctx, "k") == [{"seq_len": 4096}, {"seq_len": 512}, {}], "the sizes it ran clean at, by their text"
    assert db.measured(_ctx(_PRO_6000), "k", bindings={"seq_len": 512}) == []


def test_failed_names_the_kernels_whose_every_measured_variant_failed() -> None:
    """One clean row means a kernel is realizable and merely has bad rows; a kernel with none is disqualified, in
    the regime that measured it."""
    db, ctx = _db("bad", "mixed", "good"), _ctx(_5090)
    _record(db, ctx, "bad", 2e6, status="bench_fail")
    _record(db, ctx, "mixed", 2e6, status="bench_fail")
    _record(db, ctx, "mixed", 5.0, knobs={"WORK": "t32"})
    _record(db, ctx, "good", 5.0)
    assert db.failed(ctx) == {"bad"}
    assert db.failed(_ctx(_5090, fast_math=True)) == set()


def test_a_forgotten_scope_takes_what_it_imported_and_leaves_what_a_bench_recorded() -> None:
    """What a golden scope imported under one card and regime goes with it: its rows, the decisions it took there and
    the note that it was imported. The routing rows it stored go once no regime holds the scope any more — except a
    decision a bench here recorded, which stays measured whatever imports it again."""
    db, plain, fast = _db("p", "q", "c1", "c2"), _ctx(_5090), _ctx(_5090, fast_math=True)
    cut, split = {"PLACE@s_0123456789ab": "cut"}, {"REDUCE": "g2k"}
    db.record_routing(RoutingRow("q", cut, ("c2",)))  # a bench here took this cut before any import
    for ctx in (plain, fast):
        db.record_routing(RoutingRow("p", cut, ("c1", "c2")), source="golden:a")
        db.record_routing(RoutingRow("p", split, ("c1",)), source="golden:a")
        db.record_routing(RoutingRow("q", cut, ("c1", "c2")), source="golden:a")
        _record(db, ctx, "c1", 1.0, source="golden:a")
        db.record_taken(ctx, "p", bindings={}, arm=cut, source="golden:a")
        db.record_source("golden:a", ctx)
    db.record_routing(RoutingRow("p", split, ("c2",)))  # and this split after it

    db.forget(plain, "golden:")
    assert (db.sources(plain), db.sources(fast), db.sources()) == (set(), {"golden:a"}, set())
    assert _held(db, plain, "c1", bindings={}, knobs=_ROW) is None and _held(db, fast, "c1", bindings={}, knobs=_ROW) is not None
    assert len(list(db.iter_routing())) == 3, "the other regime still holds the scope"

    db.forget(fast, "golden:")
    assert [(r.parent, r.arm, r.children) for r in db.iter_routing()] == [("p", split, ("c2",)), ("q", cut, ("c1", "c2"))]
    assert list(db.iter_taken()) == [] and list(db.iter_perf_rows()) == []


def test_an_evidence_digest_moves_with_what_a_compile_can_read() -> None:
    """A compile's picks depend on the rows of the kernels it read, the decisions stored on them and the pieces those
    reach, in its own regime — and on whether the regime holds any clean measurement at all."""
    db, ctx = _db("p", "c1", "c2", "other"), _ctx(_5090)
    db.record_routing(RoutingRow("p", {"PLACE@s_0123456789ab": "cut"}, ("c1", "c2")))
    _record(db, ctx, "c1", 30.0)
    before = db.evidence_digest(ctx, ["p"])
    _record(db, ctx, "other", 1.0)
    _record(db, _ctx(_5090, fast_math=True), "c1", 1.0)
    assert db.evidence_digest(ctx, ["p"]) == db.evidence_digest(ctx, ("p",)) == before
    _record(db, ctx, "c2", 50.0)
    assert db.evidence_digest(ctx, ["p"]) != before

    empty = _db("k", "z")
    cold = empty.evidence_digest(ctx, ["k"])
    _record(empty, ctx, "z", 1.0)
    assert empty.evidence_digest(ctx, ["k"]) != cold
