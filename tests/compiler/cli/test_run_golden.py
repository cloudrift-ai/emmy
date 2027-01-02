"""Working-golden execution tests."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from emmy.commands import run as run_mod
from emmy.commands.compile import CommandError, GoldenSelection, PinnedRow
from emmy.compiler.backend import correctness as correctness_mod
from emmy.compiler.backend.base import BenchmarkResult
from emmy.compiler.pipeline.search.db import RoutingRow
from emmy.compiler.pipeline.search.golden import GoldenFile, Kernel, Row


def _walked(calls):
    """A stand-in for ``_handle_run_once`` that keeps each target's args, with what the walk told it under ``walk``."""

    def run_once(args, **walk):
        args.walk = walk
        calls.append(args)

    return run_once


def _parser():
    parser = argparse.ArgumentParser()
    run_mod.register_run_command(parser.add_subparsers())
    return parser


def test_run_golden_schema_matches_compile():
    """``run`` spells golden selection the way every replaying command does: ``--golden PATH`` is
    the file, ``--realization NAME`` the row inside it — one pair, one meaning, on ``run`` /
    ``compile`` / ``tune`` / ``serve`` alike."""
    args = _parser().parse_args(["run", "--golden", "working.json", "--realization", "linear.layer0", "--gpu-arch", "sm_90"])

    assert args.golden == "working.json"
    assert args.realization == "linear.layer0"
    assert args.gpu_arch == "sm_90"
    for removed in ("all_targets", "repeats", "require_kernel_source", "golden_target", "golden_file"):
        assert not hasattr(args, removed)
    with pytest.raises(SystemExit):
        _parser().parse_args(["run", "--golden-file", "working.json"])


def _args(tmp_path, **updates):
    values = {
        "golden": str(tmp_path / "working.json"),
        "realization": None,
        "input": None,
        "code": None,
        "ir": None,
        "json": None,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def _hex(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _kernel(tag: str, *, piece: bool = False) -> Kernel:
    """A fake kernel keyed by the digest of ``tag``, its identity handed in: nothing here lowers its (empty) wire."""
    kernel = Kernel(loop_ir={"inputs": [], "outputs": [], "nodes": []}, formed=True, traced=None if piece else 0)
    return kernel.keyed(_hex(tag))


def _document(rows, routing=()) -> GoldenFile:
    """A golden of fake kernels: ``rows`` as ``(name, kernel tag, pins)``, ``routing`` as ``(parent tag, child tags)``
    — a child is a piece, with no program of its own."""
    children = {child for _, kids in routing for child in kids}
    tags = sorted({tag for _, tag, _ in rows} | {parent for parent, _ in routing} | children)
    at = {tag: position for position, tag in enumerate(tags)}
    return GoldenFile(
        compute_cap=(8, 9),
        programs=[{"inputs": [], "outputs": [], "nodes": []}],
        kernels=[_kernel(tag, piece=tag in children) for tag in tags],
        routing=[RoutingRow(at[parent], {"PLACE": "cut"}, tuple(at[child] for child in kids)) for parent, kids in routing],
        rows=[Row(name=name, kernel=at[tag], pins=dict(pins)) for name, tag, pins in rows],
    )


#: A golden with no rows: the tests below patch the document a load yields.
_EMPTY = GoldenFile(compute_cap=(8, 9))


def _patch_document(monkeypatch, document: GoldenFile) -> None:
    from emmy.compiler.pipeline.search import golden

    monkeypatch.setattr(golden.GoldenFile, "load", classmethod(lambda _cls, _path, **_: document))


def test_golden_runs_every_distinct_target_in_process(monkeypatch, tmp_path):
    _patch_document(monkeypatch, _document([("linear.layer0", "a", {}), ("linear.layer0", "a", {}), ("linear.layer1", "b", {})]))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == ["linear.layer0", "linear.layer1"]
    assert all(args.golden.endswith("working.json") and args.walk["explicit"] is False for args in calls)


def test_golden_walk_benches_each_target_once_not_its_pieces(monkeypatch, tmp_path):
    """A piece a decision minted runs with its target: the walk names the target once, by the shortest row name of
    the set, and leaves the rows to the evidence pick."""
    rows = [
        ("k_mean.aaaa", "mean", {}),
        ("k_mean.aaaa.c5cd", "mean_piece", {}),
        ("k_lin.bbbb", "lin", {}),
        ("k_lin.bbbb.8270", "lin_a", {}),
        ("k_lin.bbbb.4d7f", "lin_b", {}),
        ("orphan.cccc.dddd", "orphan", {}),
    ]
    _patch_document(monkeypatch, _document(rows, routing=[("mean", ("mean_piece",)), ("lin", ("lin_a", "lin_b"))]))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == ["k_mean.aaaa", "k_lin.bbbb", "orphan.cccc.dddd"]


def test_golden_walk_names_a_target_by_its_own_row_before_a_shorter_piece_row(monkeypatch, tmp_path):
    """The seed row on the target names the walk's run — ``--record`` writes the whole target's latency onto that name
    — even where a piece's row has a shorter name."""
    rows = [("k_layer_seed_long_name", "layer", {}), ("qk.t32", "layer_piece", {})]
    _patch_document(monkeypatch, _document(rows, routing=[("layer", ("layer_piece",))]))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == ["k_layer_seed_long_name"]


def test_golden_walk_without_seeds_names_a_target_by_its_shortest_row(monkeypatch, tmp_path):
    """A file that dropped its seed rows still benches each target once, through the shortest row name of its set —
    a piece's row where the target itself has none."""
    rows = [
        ("post16.k_a.1111.m16.bbbb", "a_piece_b", {}),
        ("post16.k_a.1111.m16.aaaa", "a_piece_a", {}),
        ("pre1.k_b.2222.m1.dddd", "b", {}),
        ("pre1.k_b.2222.m1.eeee", "b", {}),
    ]
    _patch_document(monkeypatch, _document(rows, routing=[("a", ("a_piece_a", "a_piece_b"))]))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == ["post16.k_a.1111.m16.aaaa", "pre1.k_b.2222.m1.dddd"]


def test_golden_walk_keeps_dotted_names_sizes_and_pin_regimes(monkeypatch, tmp_path):
    """Two kernels are two targets whatever their names share; a kernel at two sizes is two kernels; one kernel's
    rows in two precision regimes run once each."""
    rows = [
        ("k_mean", "m", {}),
        ("k_mean.type_as", "t", {}),
        ("dynamic.m16", "d16", {}),
        ("dynamic.m32", "d32", {}),
        ("exact", "p", {"FAST_MATH": False}),
        ("fast", "p", {"FAST_MATH": True}),
    ]
    _patch_document(monkeypatch, _document(rows))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == [name for name, _, _ in rows]


def test_golden_walk_reports_every_target_before_failing(monkeypatch, tmp_path):
    """A target that fails does not hide the targets after it: the walk runs them all and exits 1."""
    _patch_document(monkeypatch, _document([(f"linear.layer{i}", f"k{i}", {}) for i in range(3)]))
    calls = []

    def run_once(args, **_walk):
        calls.append(args.realization)
        if args.realization == "linear.layer0":
            return 1
        if args.realization == "linear.layer1":
            raise ValueError("Tile.aux_threads requires a cooperative block_threads")
        return 0

    monkeypatch.setattr(run_mod, "_handle_run_once", run_once)

    with pytest.raises(CommandError) as exc:
        run_mod._run_golden_targets(_args(tmp_path))

    assert exc.value.code == 1
    assert calls == ["linear.layer0", "linear.layer1", "linear.layer2"]


def test_naming_one_target_skips_the_multi_target_walk(run_cli):
    """``--realization NAME`` goes straight down the single-run path — the walk is for a bare file."""
    rc, stdout, stderr = run_cli("run", "--realization", "linear.layer0", "--code", "torch.randn(4, 4)")

    assert rc == 2
    assert "mutually exclusive" in stdout + stderr


def test_a_traced_program_skips_the_walk_and_is_never_recorded(monkeypatch, run_cli):
    """``--program N`` benches the file's whole traced program as one run, not the walk over its target kernels; it
    names no row, so the record flags that write one are refused."""
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))
    monkeypatch.setattr(run_mod, "_run_golden_targets", lambda _args: pytest.fail("walked the file's targets"))

    run_mod.handle_run(_parser().parse_args(["run", "--golden", "working.json", "--program", "3", "--bench"]))

    assert [args.program for args in calls] == [3]
    rc, stdout, stderr = run_cli("run", "--golden", "working.json", "--program", "3", "--bench", "--record")
    assert rc == 2
    assert "--program benches a whole traced program" in stdout + stderr


def test_multi_target_json_uses_one_readable_file_per_target(monkeypatch, tmp_path):
    _patch_document(monkeypatch, _document([("linear/layer0", "k0", {}), ("linear/layer1", "k1", {})]))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))
    output = tmp_path / "results"

    run_mod._run_golden_targets(_args(tmp_path, json=str(output)))

    assert [Path(args.json).name for args in calls] == ["000-linear_layer0.json", "001-linear_layer1.json"]
    assert output.is_dir()


def test_strict_result_requires_backends_capture_and_correctness():
    proof = {
        "status": "pass",
        "reference": "eager",
        "rtol": 1e-3,
        "atol": {"o": 1e-3},
        "max_abs_error": 0.0,
        "mean_abs_error": 0.0,
        "max_rel_error": 0.0,
    }
    bench = BenchmarkResult(time_ms=1.0, captured=True, num_launches=1, per_launch=[])
    args = SimpleNamespace(bench_backends="eager,tcompile,emmy", ab=None)
    results = {"Eager PyTorch": 20.0, "torch.compile": 15.0, "Emmy": 10.0}

    assert run_mod._strict_benchmark_errors(args, results, bench, True, proof, []) == []
    errors = run_mod._strict_benchmark_errors(args, {"Emmy": 10.0}, bench, True, proof, [])
    assert "torch.compile" in " ".join(errors)


def test_strict_result_requires_every_requested_exact_row():
    args = SimpleNamespace(bench_backends="emmy", ab=["TILE=f2x4"])
    proof = {
        "status": "pass",
        "reference": "eager",
        "rtol": 1e-3,
        "atol": {"o": 1e-3},
        "max_abs_error": 0.0,
        "mean_abs_error": 0.0,
        "max_rel_error": 0.0,
    }
    bench = SimpleNamespace(captured=True)

    errors = run_mod._strict_benchmark_errors(args, {"Emmy": 10.0}, bench, True, proof, [])

    assert "expected 1 exact --ab row(s), got 0" in errors


def test_strict_result_accepts_same_input_greedy_only_for_reference_free_loop():
    args = SimpleNamespace(bench_backends="emmy", ab=None)
    proof = {
        "status": "pass",
        "reference": "same-input-greedy",
        "rtol": 1e-3,
        "atol": {"o": 1e-3},
        "max_abs_error": 0.0,
        "mean_abs_error": 0.0,
        "max_rel_error": 0.0,
    }
    bench = BenchmarkResult(time_ms=1.0, captured=True, num_launches=1, per_launch=[])
    results = {"Emmy": 10.0}

    runnable_errors = run_mod._strict_benchmark_errors(args, results, bench, True, proof, [])
    assert "same-input-greedy" not in " ".join(runnable_errors)
    assert "strict eager correctness" in " ".join(runnable_errors)

    missing_errors = run_mod._strict_benchmark_errors(
        args,
        results,
        bench,
        True,
        proof,
        [],
        frontend_runnable=False,
        same_input_reference=False,
    )
    assert "same-input greedy reference is unavailable" in missing_errors

    assert (
        run_mod._strict_benchmark_errors(
            args,
            results,
            bench,
            True,
            proof,
            [],
            frontend_runnable=False,
            same_input_reference=True,
        )
        == []
    )
    # The pick beside itself checks no value: a run that says so has no failure, where eager could not be asked.
    unchecked = {"status": "unchecked", "reason": "no PyTorch reference: values not checked"}
    alone = dict(frontend_runnable=False, same_input_reference=True)
    assert run_mod._strict_benchmark_errors(args, results, bench, True, unchecked, [], **alone) == []
    assert "strict eager correctness" in " ".join(run_mod._strict_benchmark_errors(args, results, bench, True, unchecked, []))


def test_golden_walk_resolves_one_name_in_two_regimes_to_each_regimes_rows(monkeypatch, tmp_path):
    """A row name both precision regimes share runs once per regime, and each run selects only its regime's rows:
    the compile publishes that regime and ``--record`` attributes the timing to one row."""
    from emmy.commands import compile as compile_mod

    document = _document([("matmul", "p", {"FAST_MATH": False}), ("matmul", "p", {"FAST_MATH": True})])
    _patch_document(monkeypatch, document)
    monkeypatch.setattr(GoldenFile, "executable", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(GoldenFile, "reference_program", lambda *_args, **_kwargs: None)
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert [(args.realization, args.walk["pins"]) for args in calls] == [("matmul", {"FAST_MATH": False}), ("matmul", {"FAST_MATH": True})]
    for args in calls:
        vars(args).update(input=None, code=None, ir=None, dynamic=None)
        selection = compile_mod.resolve_golden_arg(args, pins=args.walk["pins"], explicit=False, document=args.walk["document"])
        assert [row.pins for row in selection.rows] == [args.walk["pins"]]


def test_golden_document_is_parsed_once_for_every_target(monkeypatch, tmp_path):
    """A whole-model inventory must not be re-read and re-validated per target."""
    from emmy.compiler.pipeline.search import golden

    loads = []
    document = _document([(name, name, {}) for name in ("a", "b", "c")])
    monkeypatch.setattr(golden.GoldenFile, "load", classmethod(lambda _cls, _path, **_: loads.append(_path) or document))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))

    run_mod._run_golden_targets(_args(tmp_path))

    assert len(loads) == 1
    assert [args.walk["document"] for args in calls] == [document] * 3


def test_resolve_golden_arg_prefers_the_document_the_caller_loaded(monkeypatch, tmp_path):
    """With a document supplied, resolution must not touch the file at all."""
    from emmy.commands import compile as compile_mod
    from emmy.compiler.pipeline.search import golden

    def _explode(_cls, _path, **_kwargs):
        raise AssertionError("load_golden_file must not be called when a document is supplied")

    monkeypatch.setattr(golden.GoldenFile, "load", classmethod(_explode))

    args = SimpleNamespace(
        realization="missing",
        golden=str(tmp_path / "absent.json"),
        input=None,
        code=None,
        ir=None,
        dynamic=None,
    )
    # No record matches "missing", so resolution is refused — reaching that refusal proves it
    # resolved against the supplied document instead of reading the absent file.
    with pytest.raises(CommandError) as excinfo:
        compile_mod.resolve_golden_arg(args, document=_EMPTY)
    assert excinfo.value.code == 2


def test_record_latency_ignores_a_child_receipt_of_the_same_target():
    """A recorded route's child receipts are rows of the same target, so ``--record`` benches them
    beside the realization it was asked for. Their timing is one kernel of the program and their
    knobs are that kernel's schedule, so attributing the realization's latency to them stores the
    wrong number under knobs that select no row — the write is then refused and the measurement
    lost. Only a row named for the realization itself can carry it."""
    seen = {}
    receipt = SimpleNamespace(
        status="ok",
        bench=SimpleNamespace(capture_error=None),
        sample=PinnedRow(name="linear.layer0.abcdef123456", knobs={"WORK": "w1x1"}, pins={"FAST_MATH": True}),
    )
    args = SimpleNamespace(golden="working.json", realization="linear.layer0")
    # The receipt's bench holds no time: reading one off it would raise.
    with mock.patch("emmy.compiler.pipeline.search.golden.record_latency", lambda *a, **kw: seen.update(kw)):
        run_mod._record_golden_latency(args, None, {"Emmy": 12.5, "Eager PyTorch": 30.0}, [receipt])

    assert seen["latency"].emmy_us == 12.5
    assert seen["knobs"] is None and seen["pins"] is None


def test_record_latency_of_a_named_piece_row_is_the_greedy_picks(monkeypatch):
    """A piece's row benches under the decisions that mint its kernel, its schedule replayed on every kernel of the
    target: no deploy builds that kernel set, so its time is not the target's. The greedy pick's whole time is."""
    seen = {}
    _live_lane(monkeypatch, False)
    piece = SimpleNamespace(
        status="ok",
        bench=BenchmarkResult(time_ms=2.5928),
        flags=[],
        sample=PinnedRow(
            name="mm.k_feb4e08efa86", knobs={"WORK": "t64"}, pins={"FAST_MATH": False}, route={"PLACE@k_171ea40cee11/s_0123456789ab": "cut"}
        ),
    )
    args = SimpleNamespace(golden="working.json", realization="mm.k_feb4e08efa86")
    with mock.patch("emmy.compiler.pipeline.search.golden.record_latency", lambda *a, **kw: seen.update(kw)):
        run_mod._record_golden_latency(args, None, {"Emmy": 309.6, "torch.compile": 328.5}, [piece])

    assert seen["latency"].emmy_us == pytest.approx(309.6) and seen["latency"].tcompile_us == 328.5
    assert seen["knobs"] is None


def _timed_row(knobs, us, fast_math=False):
    bench = BenchmarkResult(time_ms=us / 1000)
    return SimpleNamespace(status="ok", bench=bench, flags=[], sample=PinnedRow(name="mm", knobs=knobs, pins={"FAST_MATH": fast_math}))


def _live_lane(monkeypatch, fast_math: bool) -> None:
    from emmy.compiler.pipeline.search.space import precision_pins

    for key in precision_pins({}):
        monkeypatch.delenv(f"EMMY_{key}", raising=False)
    monkeypatch.setenv("EMMY_FAST_MATH", "1" if fast_math else "0")


def test_record_latency_of_two_measured_schedules_lands_on_the_faster(monkeypatch):
    """Two measured schedules of one target in one regime: the evidence pick deploys the faster, so its row takes
    the target's latency."""
    seen = {}
    _live_lane(monkeypatch, False)
    args = SimpleNamespace(golden="working.json", realization="mm")
    with mock.patch("emmy.compiler.pipeline.search.golden.record_latency", lambda *a, **kw: seen.update(kw)):
        rows = [_timed_row({"WORK": "w4x4"}, 12.0), _timed_row({"WORK": "w4x2"}, 10.0)]
        run_mod._record_golden_latency(args, None, {"torch.compile": 9.0}, rows)

    assert seen["latency"].emmy_us == pytest.approx(10.0) and seen["knobs"] == {"WORK": "w4x2"} and seen["latency"].tcompile_us == 9.0


def test_record_latency_refuses_the_own_time_of_a_row_that_fails_strict(monkeypatch):
    """A mark belongs to the pick, whose exact version the run checked. A row with other code that is beyond the strict
    check as well has no such proof, so its own time is not the target's."""
    _live_lane(monkeypatch, False)
    args = SimpleNamespace(golden="working.json", realization="mm")
    row = _timed_row({"WORK": "w4x2"}, 10.0)
    row.flags.append("strict eager correctness failed: too wrong")
    with pytest.raises(CommandError, match="its row's own time: strict eager correctness failed"):
        run_mod._record_golden_latency(args, None, {"torch.compile": 9.0}, [row], {"codes": 0.004})


def test_record_latency_of_a_row_the_compile_picked_is_the_time_taken_in_turn_with_torch(monkeypatch):
    """A pinned row is timed after the comparison, alone, and reads another time than the same code in turn with torch.
    The row whose code the compile picked takes the time of the comparison, faster rows beside it or not. Where the
    pick is no row's code, the fastest row keeps its own time: the file names that schedule."""
    _live_lane(monkeypatch, False)
    monkeypatch.setattr(run_mod, "_cuda_sources", lambda graph: [graph])
    args = SimpleNamespace(golden="working.json", realization="mm")
    rows = [_timed_row({"WORK": "w4x4"}, 2655.0), _timed_row({"WORK": "w4x2"}, 2640.0)]
    rows[0].graph, rows[1].graph = "one", "other"
    for pick, us, knobs in (("one", 2966.0, "w4x4"), ("other", 2966.0, "w4x2"), ("a third", 2640.0, "w4x2")):
        seen = {}
        with mock.patch("emmy.compiler.pipeline.search.golden.record_latency", lambda *a, seen=seen, **kw: seen.update(kw)):
            run_mod._record_golden_latency(args, pick, {"Emmy": 2966.0, "torch.compile": 2592.0}, rows)
        assert (seen["latency"].emmy_us, seen["knobs"]) == (pytest.approx(us), {"WORK": knobs}), pick


@pytest.mark.parametrize("fast_math", [False, True])
def test_record_latency_lands_on_the_live_regimes_row(monkeypatch, fast_math):
    """A name recorded in both precision lanes benches a row of each, but the run deploys the live lane: its row takes
    the latency even where the other lane's row ran faster, and a run in the other lane records that one."""
    seen = {}
    _live_lane(monkeypatch, fast_math)
    args = SimpleNamespace(golden="working.json", realization="mm")
    rows = [_timed_row({"WORK": "w4x4"}, 12.0, fast_math=False), _timed_row({"WORK": "w4x2"}, 8.0, fast_math=True)]
    with mock.patch("emmy.compiler.pipeline.search.golden.record_latency", lambda *a, **kw: seen.update(kw)):
        run_mod._record_golden_latency(args, None, {"torch.compile": 9.0}, rows)

    assert seen["pins"] == {"FAST_MATH": fast_math}
    assert seen["latency"].emmy_us == pytest.approx(8.0 if fast_math else 12.0)


def test_record_greedy_is_a_golden_bench_flag(run_cli):
    """``--record-greedy`` writes the greedy pick's kernel set back into the benched golden, so
    like ``--record`` it is refused without the file and the bench that measure it."""
    args = _parser().parse_args(["run", "--golden", "working.json", "--realization", "linear.layer0", "--bench", "--record-greedy"])
    assert args.record_greedy is True

    rc, stdout, stderr = run_cli("run", "--golden", "working.json", "--realization", "linear.layer0", "--record-greedy")

    assert rc == 2
    assert "--record-greedy requires --golden PATH and --bench" in stdout + stderr


def test_recording_into_another_cards_file_is_refused(caplog):
    """A recorded row is evidence only on the card its file names, so ``--record-greedy`` into a file
    seeded for another card is refused before anything is benched, not written where no replay reads it."""
    args = _parser().parse_args(["run", "--golden", "working.json", "--realization", "linear.layer0", "--bench", "--record-greedy"])
    seeded = SimpleNamespace(gpu_name="NVIDIA Tesla V100 SXM2 16GB", compute_cap=(7, 0))
    live = SimpleNamespace(gpu_name="Tesla V100-SXM3-32GB", compute_capability=(7, 0))
    with (
        mock.patch.object(GoldenFile, "load", return_value=seeded),
        mock.patch("emmy.compiler.context.Context.probe", return_value=live),
        mock.patch.object(run_mod, "_handle_run_once", side_effect=AssertionError("benched a row it cannot record")),
        pytest.raises(SystemExit) as exc,
    ):
        run_mod.handle_run(args)
    assert exc.value.code == 2
    assert "working golden targets NVIDIA Tesla V100 SXM2 16GB" in caplog.text


def test_pinned_rows_bench_when_the_greedy_returned_no_outputs():
    """A greedy that cannot be timed must not also block the pinned alternative that escapes it.

    The reference a pinned row is checked against comes from the greedy. When the greedy
    bench_fails there is none, and the question is whether any OTHER reference exists. An exact
    Loop target has no Torch twin, so the greedy is the only reference obtainable and the row would
    be unfalsifiable -- refuse. Where a twin exists the rows bench, flagged unverified, because the
    targets whose greedy hangs are exactly the ones a pinned row exists for.

    The predicate is the twin's existence, not ``same_input_greedy``: those differ by a
    ``strict_correctness`` conjunct, and keying on it would let a non-strict twinless target bench
    with no reference at all.
    """
    fail = "greedy run/bench failed: HungKernelError"

    # A reference is present: nothing to refuse, whatever else is true.
    assert run_mod.pinned_reference_refusal(ab_ref=("in", "out"), torch_twin=False, greedy_fail=None) is None
    assert run_mod.pinned_reference_refusal(ab_ref=("in", "out"), torch_twin=True, greedy_fail=fail) is None

    # No reference and no twin to fall back on: refused, and the reason still names the failure.
    refusal = run_mod.pinned_reference_refusal(ab_ref=None, torch_twin=False, greedy_fail=fail)
    assert refusal is not None
    assert run_mod._NO_GREEDY_REF in refusal
    assert fail in refusal
    assert run_mod.pinned_reference_refusal(ab_ref=None, torch_twin=False, greedy_fail=None) is not None

    # No reference but a twin exists: bench anyway. This is the case the gate used to refuse.
    assert run_mod.pinned_reference_refusal(ab_ref=None, torch_twin=True, greedy_fail=fail) is None
    assert run_mod.pinned_reference_refusal(ab_ref=None, torch_twin=True, greedy_fail=None) is None


@pytest.mark.parametrize("record", ["--record", "--record-greedy"])
@pytest.mark.parametrize("flagged_side", ["pinned", "isolated"])
@pytest.mark.parametrize(
    "flags",
    [[], [f"{run_mod.UNVERIFIED_ROW}: the greedy worker returned no run outputs"], ["wrong-answer", "new integrity flag"]],
    ids=["clean", "missing-reference", "other-flags"],
)
def test_record_requires_every_benched_row_to_be_unflagged(monkeypatch, caplog, record, flagged_side, flags):
    """A clean isolated greedy row cannot authorize recording beside a flagged pinned comparison."""
    from emmy.compiler.graph import Graph

    args = _parser().parse_args(["run", "--golden", "working.json", "--realization", "target", "--bench", record])
    selection = GoldenSelection(graph=Graph())
    timed = BenchmarkResult(time_ms=1.0)
    pinned = SimpleNamespace(status="ok", bench=timed, flags=flags if flagged_side == "pinned" else [])
    isolated = SimpleNamespace(status="ok", bench=timed, flags=flags if flagged_side == "isolated" else [])

    def session(coro):
        coro.close()
        return run_mod._Session(results={}, rows=[pinned], isolated=isolated, sym_env={})

    monkeypatch.setattr(run_mod.asyncio, "run", session)
    monkeypatch.setattr(run_mod, "_replay_stage_and_passes", lambda *_args, **_kwargs: ("cuda", []))
    monkeypatch.setattr(run_mod, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    writes = {name: mock.Mock() for name in ("_record_greedy_pick", "_record_golden_latency", "_record_bench_evidence")}
    for name, writer in writes.items():
        monkeypatch.setattr(run_mod, name, writer)
    backend = mock.Mock(return_value=SimpleNamespace(tune_db=None))
    dump = SimpleNamespace(resolve=lambda _path: None)

    if flags:
        with pytest.raises(CommandError) as exc:
            run_mod._handle_run_ir(args, backend, dump, selection)
        assert exc.value.code != 0
        assert all(flag in str(exc.value) for flag in flags)
        for writer in writes.values():
            writer.assert_not_called()
    else:
        run_mod._handle_run_ir(args, backend, dump, selection)
        writes["_record_greedy_pick" if record == "--record-greedy" else "_record_golden_latency"].assert_called_once()


def test_an_env_pin_that_did_not_realize_is_flagged_like_an_ab_pin(monkeypatch):
    """A pin published through EMMY_KNOBS gates the greedy compile, and nothing used to check it.

    An --ab row has always been gated: benching a row whose pin did not take would measure the planner's
    own pick under the pin's name. The same pin set in the environment was unchecked, so a hand-run sweep
    whose pins did nothing reported the planner's pick under the experiment's name -- not a wrong number
    but an unfalsifiable one, indistinguishable from a flat result.

    The last case is the one measured in practice: a scheduled TILE pinned against a kernel that reached
    the unscheduled per-cell tier, where the pin is simply absent from the realized knobs.
    """
    realized = [{"WORK": "w2x2", "TILE": "mma_m8n8k4_f16_f32/f4x4/k8", "STAGE": "d2/smem"}]

    # Nothing pinned: nothing to refuse.
    assert run_mod.env_pin_refusal(realized) is None

    # A pin the graph realized is silent, exactly as the --ab gate is.
    monkeypatch.setenv("EMMY_WORK", "w2x2")
    assert run_mod.env_pin_refusal(realized) is None

    # A pin the graph contradicts names both sides, in the --ab gate's own wording.
    monkeypatch.setenv("EMMY_WORK", "w4x8")
    flag = run_mod.env_pin_refusal(realized)
    assert flag is not None
    assert "w4x8" in flag and "w2x2" in flag
    monkeypatch.delenv("EMMY_WORK")

    # A scheduled pin against the unscheduled per-cell tier: absent, not contradicted.
    monkeypatch.setenv("EMMY_TILE", "mma_m8n8k4_f16_f32/f4x4/k8")
    flag = run_mod.env_pin_refusal([{"UNROLL": 0}])
    assert flag is not None
    assert "TILE" in flag
    monkeypatch.delenv("EMMY_TILE")

    # Placement is consumed before CUDA emission, so its realized side comes from the
    # greedy resolution trace rather than a kernel knob stamp.
    monkeypatch.setenv("EMMY_PLACE@S_0123456789AB", "cut")
    flag = run_mod.env_pin_refusal(realized, [{"PLACE": "fuse"}])
    assert flag is not None
    assert "PLACE@s_0123456789ab=cut" in flag
    assert run_mod.env_pin_refusal(realized, [{"PLACE@s_0123456789ab": "cut"}]) is None


def test_a_greedy_pick_whose_env_pin_did_not_realize_is_never_recorded(monkeypatch):
    """``--record-greedy`` under ``EMMY_KNOBS`` records the pin — so a pin that did not take records the
    planner's own pick under the pin's lane. Measured while hand-recording a fast-math row beside a
    standard one that split the same way: the greedy replayed the standard receipt, the run warned, and
    the recording still filed an f32-accumulate schedule under ``FAST_MATH: true``."""
    realized = [{"WORK": "w4x2", "TILE": "mma_m16n8k16_f16_f32/f2x4/k2", "STAGE": "d2/smem-tma"}]

    assert run_mod.record_refusal(realized) is None

    monkeypatch.setenv("EMMY_TILE", "mma_m16n8k16_f16_f16/f4x8/k4")
    refusal = run_mod.record_refusal(realized)
    assert refusal is not None
    assert "f16_f16/f4x8/k4" in refusal and "f16_f32/f2x4/k2" in refusal


def test_a_reference_that_disagrees_with_itself_is_reported_unusable_not_per_row():
    """A pinned row is checked against the greedy output. A row that realized the greedy's OWN config
    computes that output, so if it is flagged as disagreeing the reference does not reproduce -- and
    then no row's comparison against it distinguishes a wrong answer from a right one.

    Measured on Qwen3.8-27B-W4A16 layer 0: every row of one target was flagged, including the --ab row
    realizing the greedy's own w2x2 f4x4/k8 d2/smem at 1722.4 us against the greedy's 1723.4 us, at
    rel err 15.859. A flag that fires on the reference itself is not evidence about any row, and a
    flag that fires on everything is one readers learn to skip -- which is how a real deviation
    (a sibling slot measured rel err 2.177 on a genuinely miscompiling tile) gets waved through.
    """
    ref = [{"WORK": "w2x2", "TILE": "mma_m8n8k4_f16_f32/f4x4/k8", "STAGE": "d2/smem"}]
    other = [{"WORK": "w4x8", "TILE": "mma_m8n8k4_f16_f32/f4x4", "STAGE": "d2/smem"}]

    # The reference reproduces: a row that differs from it is genuinely suspect, and says so.
    verdict = "wrong-answer: rel err 2.177 vs greedy output"
    assert correctness_mod.resolve_reference_disagreement([(other, verdict), (ref, None)], ref) == [verdict, None]

    # The reference disagrees with a row that IS the reference: one statement, and nothing per row.
    resolved = correctness_mod.resolve_reference_disagreement(
        [(ref, "wrong-answer: rel err 15.992 vs greedy output"), (other, "wrong-answer: rel err 15.859 vs greedy output")],
        ref,
    )
    assert resolved == [correctness_mod.REFERENCE_SELF_DISAGREES, None]
    assert "unusable" in correctness_mod.REFERENCE_SELF_DISAGREES
    # It is stated once, not once per row.
    assert resolved.count(correctness_mod.REFERENCE_SELF_DISAGREES) == 1

    # Order does not matter: the witness may be any row, and the others still lose their verdicts.
    resolved = correctness_mod.resolve_reference_disagreement(
        [(other, "wrong-answer: rel err 15.859 vs greedy output"), (ref, "wrong-answer: rel err 15.992 vs greedy output")],
        ref,
    )
    assert resolved == [None, correctness_mod.REFERENCE_SELF_DISAGREES]

    # A reference row that AGREES is no witness -- the others keep their verdicts.
    assert correctness_mod.resolve_reference_disagreement([(ref, None), (other, verdict)], ref) == [None, verdict]

    # Without the greedy's realized knobs there is nothing to compare, so verdicts pass through.
    assert correctness_mod.resolve_reference_disagreement([(other, verdict)], None) == [verdict]
    assert correctness_mod.resolve_reference_disagreement([(other, verdict)], []) == [verdict]


def test_the_correctness_oracle_runs_torch_gemms_at_full_precision_and_restores_the_defaults():
    """The reference a kernel is judged against must not carry torch's speed-for-accuracy reductions: at
    K=15360 the default FP16 GEMM misses ``--strict``'s own tolerance against an FP64 product on one element
    in ten, so ``--strict`` rejected an FP32-accumulate kernel for eager's error. The timed eager forward runs
    outside the context and keeps the defaults."""
    import torch

    matmul = torch.backends.cuda.matmul
    before = (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction)
    with correctness_mod.reference_precision():
        assert not matmul.allow_fp16_reduced_precision_reduction
        assert not matmul.allow_bf16_reduced_precision_reduction
    assert (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction) == before


def test_golden_walk_skips_the_targets_a_hand_pin_contradicts(monkeypatch, tmp_path, caplog):
    """A hand pin names the lane: the walk runs that lane's targets and skips the others, instead of failing each of
    them on the pin the file contradicts (a row recorded with no umbrella pin was measured with fast math off)."""
    rows = [("exact", "p", {"FAST_MATH": False}), ("fast", "p", {"FAST_MATH": True}), ("plain", "q", {})]
    _patch_document(monkeypatch, _document(rows))
    calls = []
    monkeypatch.setattr(run_mod, "_handle_run_once", _walked(calls))
    monkeypatch.setenv("EMMY_FAST_MATH", "0")

    run_mod._run_golden_targets(_args(tmp_path))

    assert [args.realization for args in calls] == ["exact", "plain"]
    assert "1 target(s) recorded under a regime the hand pins contradict are skipped" in caplog.text


def test_a_record_without_a_torch_twin_still_replaces_the_seed_latency():
    """A target no Torch twin times (a GDN state kernel) keeps Emmy's whole-pick time, so a re-record never leaves the
    previous pick's latency on the seed row; with no Emmy time there is nothing to write."""
    latency = run_mod._seed_latency({"Emmy": 116.0, "torch.compile": "ValueError: no twin"})
    assert (latency.emmy_us, latency.tcompile_us, latency.eager_us) == (116.0, None, None)
    timed = run_mod._seed_latency({"Emmy": 12.8, "torch.compile": 35.1, "Eager PyTorch": 792.0})
    assert (timed.tcompile_us, timed.eager_us) == (35.1, 792.0)
    assert run_mod._seed_latency({"Emmy": "bench_fail: hung"}) is None
