"""``emmy golden check`` — what a restamp onto the fresh lowering of a golden's own programs would change — and
``emmy golden restamp``, the rewrite: a kernel takes the fresh identity and body, a row measured on a kernel whose
body changed keeps its schedule and loses its microseconds, a kernel no fresh kernel writes is dropped with its
rows, a decision the fresh parent no longer takes the same way goes with its pieces' rows. ``emmy golden realize``
compiles every row that has a schedule under it and names the rows the compiler no longer realizes."""

from __future__ import annotations

import importlib
import json
import re
from argparse import Namespace
from dataclasses import replace

import pytest

from emmy.commands.golden import handle_golden_check, handle_golden_realize, handle_golden_restamp
from emmy.compiler.ir.loop import UnfusableStmt
from emmy.compiler.pipeline.search.db import RoutingRow
from emmy.compiler.pipeline.search.golden import GoldenFile, restamp
from emmy.compiler.pipeline.search.golden.format import Latency
from emmy.compiler.pipeline.search.golden.realize import work
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR
from emmy.compiler.pipeline.search.golden.restamp import Report, carried

#: Eight square matmuls with one measured row each — the smallest repository golden.
_SMALLEST = _RECORDS_DIR / "rtx4080_sm89.json"


@pytest.fixture
def golden(tmp_path):
    """The smallest golden, current: restamped here, since the stored file may wait for its restamp
    (``tests/stale_goldens.py``)."""
    path = tmp_path / "golden.json"
    restamp(GoldenFile.load(_SMALLEST))[0].dump(path, overwrite=True)
    return path


def _check(path) -> int:
    try:
        handle_golden_check(Namespace(paths=[str(path)]))
    except SystemExit as exc:
        return int(exc.code)
    return 0


def test_check_names_the_kernels_no_program_leads_to(golden, caplog) -> None:
    """A kernel that is no program's and no piece of one is never lowered again, so a check finds nothing to change in
    it. It says how many there are, with the decisions and the measured rows on them."""
    document = GoldenFile.load(golden)
    assert _check(golden) == 0 and "no program of the file leads to" not in caplog.text
    last = len(document.programs) - 1
    (alone,) = [kernel for kernel in document.kernels if kernel.traced == last]
    rows = sum(row.measured for row in document.rows if row.kernel == alone.ref)
    kernels = [replace(kernel, traced=None, origins=()) if kernel is alone else kernel for kernel in document.kernels]
    replace(document, programs=document.programs[:last], kernels=kernels).dump(golden, overwrite=True)
    with caplog.at_level("INFO"):
        assert _check(golden) == 0
    assert f"no program of the file leads to 1 kernels, with 0 decisions and {rows} measured rows" in caplog.text
    assert rows and "current" in caplog.text


def _rename_output(document: GoldenFile, index: int) -> GoldenFile:
    """Program ``index``'s traced output under another name, at three times its sizes: its fresh kernel writes an
    output set no stored kernel names, and is no stored kernel under another name."""
    program = {**document.programs[index], "outputs": ["product"], "nodes": [dict(node) for node in document.programs[index]["nodes"]]}
    for node in program["nodes"]:
        if node["id"] == "matmul":
            node["id"] = "product"
            node["outputs"] = [["product", *node["outputs"][0][1:]]]
        node["outputs"] = [[name, dtype, [3 * dim for dim in dims]] for name, dtype, dims in node["outputs"]]
    programs = [program if i == index else stored for i, stored in enumerate(document.programs)]
    kernels = [replace(kernel, origins=("product",)) if kernel.traced == index else kernel for kernel in document.kernels]
    return replace(document, programs=programs, kernels=kernels)


def _shrink(document: GoldenFile, index: int) -> GoldenFile:
    """Program ``index`` at half its sizes: the fresh kernel writes the stored output set from another body."""
    program = {**document.programs[index], "nodes": [dict(node) for node in document.programs[index]["nodes"]]}
    for node in program["nodes"]:
        node["outputs"] = [[name, dtype, [dim // 2 for dim in dims]] for name, dtype, dims in node["outputs"]]
    return replace(document, programs=[program if i == index else stored for i, stored in enumerate(document.programs)])


def _one_program(document: GoldenFile, index: int) -> GoldenFile:
    """Program ``index`` alone, as program 0: its target kernels, the decisions below them and their rows."""
    targets = [replace(kernel, traced=0) for kernel in document.targets() if kernel.traced == index]
    scope = {kernel.ref for kernel in targets}
    routing = []
    for route in document.routing:
        if route.parent in scope:
            routing.append(route)
            scope.update(route.children)
    pieces = [kernel for kernel in document.kernels if kernel.ref in scope and kernel.traced is None]
    rows = [row for row in document.rows if row.kernel in scope]
    return replace(document, programs=[document.programs[index]], kernels=targets + pieces, routing=routing, rows=rows)


def _make_stale(path) -> None:
    document = GoldenFile.load(path)
    _rename_output(_shrink(document, 0), 2).dump(path, overwrite=True)


def test_check_passes_a_current_golden_and_names_what_a_restamp_changes(golden, caplog):
    assert _check(golden) == 0
    _make_stale(golden)
    with caplog.at_level("ERROR"):
        assert _check(golden) == 1
    assert "not the fresh lowering" in caplog.text
    assert "re-keyed k_" in caplog.text and "no fresh kernel writes its outputs" in caplog.text
    assert "demoted to a proposal matmul.square.512" in caplog.text


def test_check_fails_a_kernel_re_keyed_under_its_own_body(golden, caplog, monkeypatch):
    """A fresh kernel can keep its stored body and still be another kernel — the lowering minted it as one tile and
    the body lifts back to another — which leaves the file equal and the report re-keyed. The check reads the report:
    such a golden is not current, because the compile meets an identity the file's rows are not keyed by."""
    import emmy.compiler.pipeline.search.golden as package

    document = GoldenFile.load(golden)
    monkeypatch.setattr(
        package, "restamp", lambda _document, **_: (document, Report(kernels=1, rekeyed=["k_0b5141a6aaaa -> k_7b1db291aaaa"]))
    )
    with caplog.at_level("ERROR"):
        assert _check(golden) == 1
    assert "re-keyed k_" in caplog.text


def _realize(path, json_out=None, drop=False) -> int:
    try:
        handle_golden_realize(Namespace(paths=[str(path)], jobs=1, json_out=json_out, drop=drop))
    except SystemExit as exc:
        return int(exc.code)
    return 0


def test_realize_names_the_rows_the_compiler_no_longer_realizes_and_drops_them_on_request(golden, tmp_path, caplog):
    """Realize compiles each row under its own schedule with the file as the evidence, and a row whose schedule the
    lowering refuses is reported with the reason. ``--drop`` writes the file back without that row, and what is left
    realizes."""
    report = tmp_path / "report.json"
    assert _realize(golden, report) == 0
    assert json.loads(report.read_text()) == [{"file": str(golden), "gpu_name": "NVIDIA GeForce RTX 4080", "rows": 9, "failed": []}]
    document = GoldenFile.load(golden)
    rows = [replace(row, knobs={**row.knobs, "TILE": "no-such-tile"}) if row.name == "matmul.square.512" else row for row in document.rows]
    replace(document, rows=rows).dump(golden, overwrite=True)
    with caplog.at_level("ERROR"):
        assert _realize(golden, report) == 1
    (failed,) = json.loads(report.read_text())[0]["failed"]
    name = document.kernel(next(row.kernel for row in document.rows if row.name == "matmul.square.512")).name
    assert (failed["row"], failed["kernel"]) == ("matmul.square.512", name) and "does not resolve" in failed["reason"]
    assert "1 of 9 rows do not realize" in caplog.text and f"matmul.square.512 ({name})" in caplog.text
    assert len(GoldenFile.load(golden).rows) == 9  # a report writes nothing

    assert _realize(golden, report, drop=True) == 0
    assert len(json.loads(report.read_text())[0]["failed"]) == 1 and "do not realize and were dropped" in caplog.text
    kept = GoldenFile.load(golden)
    assert [row.name for row in kept.rows] == [row.name for row in document.rows if row.name != "matmul.square.512"]
    assert len(kept.kernels) == len(document.kernels)  # the kernel stays
    assert _realize(golden, report) == 0


def test_restamp_rewrites_the_golden_onto_the_fresh_lowering(golden, caplog):
    _make_stale(golden)
    with caplog.at_level("INFO"):
        handle_golden_restamp(Namespace(paths=[str(golden)]))
    assert _check(golden) == 0, "the restamped file is the fresh lowering"

    document = GoldenFile.load(golden)
    names = {row.name for row in document.rows}
    assert "matmul.square.2048" not in names, "a target no fresh kernel writes is dropped with its rows"
    assert len(document.kernels) == 8 and len(document.programs) == 8, "the kernel goes; its program takes its fresh kernel"
    assert not any(row.kernel == document.kernels[-1].ref for row in document.rows), "a kernel no stored kernel stands for has no row"
    proposals = {row.name for row in document.rows if not row.measured}
    assert proposals == {"matmul.square.512"}, "measured on another kernel: the row keeps its schedule only"
    assert "1 of 8 kernels re-keyed, 1 dropped, 1 added, 0 decisions dropped, 1 measured rows demoted" in caplog.text

    caplog.clear()
    with caplog.at_level("INFO"):
        handle_golden_restamp(Namespace(paths=[str(golden)]))
    assert "already the fresh lowering" in caplog.text


#: A kernel that sums each row of ``x`` once and scales every cell of the row by the sum.
_SUM_ONCE = """
\tld.param.u64 %rd0, [kernel_param_0];
\tmul.wide.s32 %rd1, %r1, 4;
$L0:
\tadd.s64 %rd2, %rd0, %rd1;
\tld.global.nc.f32 %f0, [%rd2];
\tadd.rn.f32 %f1, %f1, %f0;
\tadd.s32 %r1, %r1, 1;
\tsetp.lt.s32 %p0, %r1, 512;
\t@%p0 bra $L0;
$L1:
\tmul.rn.f32 %f3, %f1, %f2;
\tst.global.f32 [%rd3], %f3;
\tsetp.lt.s32 %p1, %r2, 512;
\t@%p1 bra $L1;
"""


def test_two_kernels_are_one_where_they_do_the_same_work():
    """Another register, buffer order, side of a product and way to compute a place are the same work. The sum taken
    again for every cell, another trip count, another access and another operation are not."""
    respelled = _SUM_ONCE.replace("%rd0", "%rd7").replace("kernel_param_0", "kernel_param_2").replace("%f1, %f2", "%f2, %f1")
    respelled = respelled.replace("\tmul.wide.s32 %rd1, %r1, 4;", "\tshl.b32 %r5, %r1, 2;\n\tcvt.s64.s32 %rd1, %r5;")
    assert respelled != _SUM_ONCE and work(respelled) == work(_SUM_ONCE)
    unread = "$L1:\n\tselp.f32 %f8, 0f3F800000, %f1, %p0;\n\tmul.rn.f32 %f9, %f8, %f8;"
    assert work(_SUM_ONCE.replace("$L1:", unread)) == work(_SUM_ONCE), "nothing reads the value, so the assembler drops it"
    mean, fused = "\tmul.rn.f32 %f6, %f1, %f5;\n\tadd.rn.f32 %f2, %f6, %f4;\n", "\tfma.rn.f32 %f2, %f1, %f5, %f4;\n"
    once, looped = (_SUM_ONCE.replace(at, f"{{}}{at}") for at in ("$L1:", "\tst.global"))
    assert work(once.format(mean)) == work(once.format(fused)), "one instruction a thread"
    assert work(looped.format(mean)) != work(looped.format(fused)), "one instruction a cell"
    head, outer = _SUM_ONCE.split("$L1:")
    nested = "$L1:" + head + outer
    assert sorted(work(nested)) == sorted(work(_SUM_ONCE)) and work(nested) != work(_SUM_ONCE), "the sum stands inside the cells' loop"
    for other in (
        _SUM_ONCE.replace("%r1, 512;", "%r1, 2048;"),
        _SUM_ONCE.replace("ld.global.nc.f32", "ld.shared.f32"),
        _SUM_ONCE.replace("add.rn.f32", "max.f32"),
        _SUM_ONCE + "\tbar.sync 0;\n",
    ):
        assert work(other) != work(_SUM_ONCE)


def test_a_row_keeps_its_time_exactly_when_its_kernel_does_the_baselines_work(golden, tmp_path, caplog, monkeypatch):
    """A row's time was measured on its kernel's PTX. ``realize --ptx`` writes that code per row, the same bytes on
    every run and under a name that does not follow the kernel's identity; a restamp given that baseline keeps the
    time of a row the restamp demoted (its kernel re-keyed) when the kernel does the same work, and takes the time of a
    row whose kernel does more, whether or not the restamp demoted it, and of one the baseline has no code for. The
    check says the same and writes nothing."""
    import emmy.compiler.pipeline.search.golden as package
    from emmy.compiler.pipeline.search.golden.realize import baseline_sites
    from emmy.compiler.pipeline.search.golden.restamp import Report

    baseline, again = tmp_path / "ptx", tmp_path / "again"
    for out in (baseline, again):
        handle_golden_realize(Namespace(paths=[str(golden)], jobs=1, json_out=None, drop=False, ptx=str(out)))
    written = sorted(path.relative_to(baseline) for path in baseline.rglob("*.ptx"))
    assert [path.as_posix() for path in written] == [f"golden/{index}.ptx" for index in range(9)]
    assert all((baseline / path).read_bytes() == (again / path).read_bytes() for path in written)
    first = (baseline / written[0]).read_text()
    assert ".entry kernel(" in first
    assert re.fullmatch(r"// launch blocks \d+x\d+x\d+ threads \d+x\d+x\d+ shared \d+ runs 1", first.splitlines()[0])

    document = GoldenFile.load(golden)
    sites = baseline_sites(baseline, golden)
    assert sorted(sites) == list(range(9)), "the code of each row stands beside what its keys name"
    assert all({key for key in document.rows[index].knobs if "@" in key} <= set().union(*terms) for index, terms in sites.items())
    # Row 4's kernel kept its identity; the others were re-keyed.
    demoted = replace(document, rows=[row if index == 4 else replace(row, measurements=None) for index, row in enumerate(document.rows)])
    report = Report(
        kernels=8,
        sources=list(range(9)),
        stored_as={kernel.ref: kernel.ref for kernel in document.kernels},
        demoted=[row.name for index, row in enumerate(document.rows) if index != 4],
    )
    monkeypatch.setattr(package, "restamp", lambda _document, **_: (demoted, report))
    with (baseline / "golden" / "2.ptx").open("a") as same:
        same.write("\n// a comment\n\tadd.s64 %rd1, %rd1, %rd2;\n")
    for index in (3, 4):
        with (baseline / "golden" / f"{index}.ptx").open("a") as changed:
            changed.write("\n\tadd.rn.f32 %f1, %f1, %f2;\n")
    (baseline / "golden" / "5.ptx").unlink()
    grid = baseline / "golden" / "6.ptx"
    grid.write_text(re.sub(r"blocks \d+x", "blocks 7x", grid.read_text(), count=1))

    before, counts = golden.read_bytes(), tmp_path / "counts.json"
    with pytest.raises(SystemExit):
        handle_golden_check(Namespace(paths=[str(golden)], ptx_baseline=str(baseline), jobs=1, json_out=str(counts)))
    assert golden.read_bytes() == before, "a check writes nothing"
    ((entry),) = json.loads(counts.read_text())
    names = [row.name for row in document.rows]
    why = {3: "its kernel does other work", 4: "its kernel does other work", 5: "the baseline holds no code for it", 6: "other grid alone"}
    assert entry["lost"] == [{"row": names[index], "reason": reason} for index, reason in why.items()]
    held = entry["counts"]
    assert (held["measured"], held["measured kept"], held["measured, now a proposal: its kernel does other work"]) == (9, 5, 2)
    assert held["measured, now a proposal: other grid alone"] == 1
    assert (held["groups measured"], held["decisions"], held["measured, dropped"]) == (len({row.kernel for row in document.rows}), 0, 0)

    with caplog.at_level("INFO"):
        handle_golden_restamp(Namespace(paths=[str(golden)], ptx_baseline=str(baseline), jobs=1))
    fresh = GoldenFile.load(golden)
    assert [row.measurements for row in fresh.rows] == [
        None if index in why else row.measurements for index, row in enumerate(document.rows)
    ]
    assert f"{names[3]} lost its time: its kernel does other work" in caplog.text and "5 rows keep a measurement, 4 lost" in caplog.text


def test_a_whole_time_follows_the_kernels_that_ran(golden, tmp_path) -> None:
    """A whole-target latency names every kernel of its target's set, a kernel a decision cuts among them. That one
    never ran, so its new text costs no time; the new text of one that runs, with no row to compare its code, does."""
    stored = GoldenFile.load(golden)
    target, piece, other = (kernel.ref for kernel in stored.kernels[:3])
    latency = {"card": Latency(emmy_us=1.0, kernels=(target, piece, other))}
    first, *rows = (replace(row, measurements=None) for row in stored.rows)
    document = replace(
        stored, rows=[replace(first, latency=latency), *rows], routing=[RoutingRow(target, {"PLACE@store": "cut"}, (piece, other))]
    )
    report = Report(kernels=8, sources=list(range(len(document.rows))), stored_as={kernel.ref: kernel.ref for kernel in document.kernels})

    def latency_after(changed: int) -> dict | None:
        kernels = [
            replace(kernel, loop_ir={**kernel.loop_ir, "name": "respelled"}) if kernel.ref == changed else kernel
            for kernel in document.kernels
        ]
        fresh = replace(document, kernels=kernels, rows=[replace(row, latency=None) for row in document.rows])
        return carried(tmp_path / "golden.json", document, fresh, report, tmp_path, jobs=1)[0].rows[0].latency

    assert latency_after(target) == latency
    assert latency_after(piece) is None


def test_a_restamp_is_the_same_on_any_number_of_processes() -> None:
    """The programs of a file are restamped side by side and the file put together in its own order. The recipe holds
    decisions the restamp respells, and one program raises here: the restamp raises its error on one process and on
    several."""
    path = _RECORDS_DIR.parents[5] / "recipes/Voxtral-Mini-3B-2507/golden/v100_sxm3_sm70.json"
    document = GoldenFile.load(path)
    # A key the kernels do not know, so the rows are respelled whether or not the stored file is current.
    document = replace(document, rows=[replace(row, knobs={**(row.knobs or {}), "GONE": "1"}) for row in document.rows])
    assert len(document.programs) > 1
    one, report = restamp(document, jobs=1)
    several, other = restamp(document, jobs=3)
    assert json.dumps(several.to_wire()) == json.dumps(one.to_wire()) and other.lines() == report.lines()
    assert report.changed

    broken = replace(document, programs=[*document.programs[:-1], {**document.programs[-1], "outputs": ["nothing"]}])
    raised = []
    for jobs in (None, 1, 3):
        with pytest.raises(Exception) as error:  # noqa: PT011 — the two are compared
            restamp(broken, jobs=jobs)
        raised.append((type(error.value), str(error.value)))
    assert raised[0] == raised[1] == raised[2]


def test_a_program_the_compiler_refuses_keeps_its_kernels_and_the_rest_is_restamped(monkeypatch) -> None:
    """One program that does not lower is no reason to leave the others of its file stale: its kernels stand as stored
    with their rows and decisions, and the report names it, so the file is not current. The restamp of that program
    alone raises."""
    module = importlib.import_module("emmy.compiler.pipeline.search.golden.restamp")
    document = GoldenFile.load(_RECORDS_DIR.parents[5] / "recipes/Voxtral-Mini-3B-2507/golden/v100_sxm3_sm70.json")
    first = next(kernel.traced for kernel in document.targets() if any(row.kernel == kernel.ref for row in document.rows))
    names, lift = set(document.program(first).nodes), module.lift_targets
    refused = {index for index in range(len(document.programs)) if set(document.program(index).nodes) == names}
    assert len(refused) < len(document.programs)
    whole, _ = restamp(document)

    def lifted(graph, *args, **kwargs):
        if set(graph.nodes) == names:
            raise UnfusableStmt("too large")
        return lift(graph, *args, **kwargs)

    monkeypatch.setattr(module, "lift_targets", lifted)
    fresh, report = restamp(document)
    assert {int(re.match(r"program (\d+)\b.*: too large$", line)[1]) for line in report.refused} == refused and report.changed
    own = set().union(*(document.kernel_set(kernel.ref) for kernel in document.targets() if kernel.traced in refused))
    assert [row for row in fresh.rows if row.kernel in own] == [row for row in document.rows if row.kernel in own]
    assert [route for route in fresh.routing if route.parent in own] == [route for route in document.routing if route.parent in own]
    assert [kernel for kernel in fresh.kernels if kernel.ref not in own] == [kernel for kernel in whole.kernels if kernel.ref not in own]
    with pytest.raises(UnfusableStmt, match="too large"):
        restamp(document, traced=first)


def test_restamp_takes_a_decision_again_on_the_re_keyed_parent(tmp_path, caplog):
    """A routing row's parent re-keyed by a program change: the decision is taken again on the fresh parent, the
    pieces take the identities the fresh splice mints, and their rows follow — each row keeps its measurement only
    while its kernel kept its body."""
    full = GoldenFile.load(_RECORDS_DIR / "rtx5090_sm120.json")
    route = next(route for route in full.routing if full.kernel(route.parent).traced is not None)
    document = _one_program(full, full.kernel(route.parent).traced)
    parent = document.kernel(route.parent)
    stale = _shrink(document, 0)
    path = tmp_path / "golden.json"
    stale.dump(path, overwrite=True)
    assert _check(path) == 1
    with caplog.at_level("INFO"):
        handle_golden_restamp(Namespace(paths=[str(path)]))
    fresh = GoldenFile.load(path)
    assert _check(path) == 0
    assert len(fresh.routing) == len(document.routing) and len(fresh.kernels) == len(document.kernels)
    moved = {kernel.ref for kernel in document.kernels if fresh.kernel(kernel.ref).exact_identity != kernel.exact_identity}
    assert route.parent in moved and set(route.children) <= moved, "the parent and the pieces it mints are re-keyed"
    assert {kernel.ref for kernel in fresh.kernels} == {kernel.ref for kernel in document.kernels}, "a re-keyed kernel keeps its ref"
    assert f"re-keyed {parent.name}" in caplog.text
    assert len(fresh.rows) == len(document.rows)


#: What a kernel's ref in the copy at half sizes is offset by (``_beside_its_half``).
HALF = 1000


def _beside_its_half(document: GoldenFile) -> GoldenFile:
    """``document``'s one program, and as traced program 1 the same program at half its sizes (``_shrink``): both
    current, the second's kernels, decisions and rows those of a restamp of the shrunk copy, each ref offset by
    :data:`HALF` and each row name suffixed ``@half``."""
    half, _ = restamp(_shrink(document, 0))

    def ref(kernel: int) -> int:
        return kernel + HALF

    kernels = [replace(kernel, ref=ref(kernel.ref), traced=None if kernel.traced is None else 1) for kernel in half.kernels]
    routing = [RoutingRow(ref(route.parent), route.arm, tuple(ref(child) for child in route.children)) for route in half.routing]
    rows = [replace(row, name=f"{row.name}@half", kernel=ref(row.kernel)) for row in half.rows]
    return replace(
        document,
        programs=[*document.programs, *half.programs],
        kernels=[*document.kernels, *kernels],
        routing=[*document.routing, *routing],
        rows=[*document.rows, *rows],
    )


@pytest.mark.parametrize("half_first", [False, True])
def test_restamp_keeps_a_shared_piece_with_the_decision_that_still_mints_it(half_first):
    """Two programs' decisions name one stored piece, but the fresh lowering mints it as two kernels: the decision
    that still mints the stored kernel keeps the piece and its measurement, whatever order the file stores the
    decisions in, and the other is re-pointed to the kernel it mints. A whole-file restamp and a restamp of each
    program alone agree on which program's kernel set is stale."""
    full = GoldenFile.load(_RECORDS_DIR / "rtx5090_sm120.json")
    route = next(route for route in full.routing if full.kernel(route.parent).traced is not None)
    stored = _one_program(full, full.kernel(route.parent).traced)
    piece = route.children[0]
    measured = next(row for row in stored.rows if row.kernel == route.parent and row.measured)
    one, _ = restamp(stored)  # current, where the stored file may wait for its restamp
    current = _beside_its_half(replace(one, rows=[*one.rows, replace(measured, name="piece", kernel=piece)]))
    assert restamp(current)[0] == current
    assert current.kernel(piece + HALF).exact_identity != current.kernel(piece).exact_identity

    # The file a lowering that minted one kernel for both programs' piece wrote: program 1's decision names program 0's.
    halved = next(stored for stored in current.routing if stored.parent == route.parent + HALF)
    shared = replace(halved, children=tuple(piece if child == piece + HALF else child for child in halved.children))
    routing = [stored for stored in current.routing if stored != halved]
    stale = replace(
        current,
        kernels=[kernel for kernel in current.kernels if kernel.ref != piece + HALF],
        routing=[shared, *routing] if half_first else [*routing, shared],
        rows=[row for row in current.rows if row.kernel != piece + HALF],
    )

    fresh, report = restamp(stale)
    [split] = {kernel.ref for kernel in fresh.kernels} - {kernel.ref for kernel in stale.kernels}
    names = (stale.kernel(route.parent + HALF).name, stale.kernel(piece).name, fresh.kernel(split).name)
    assert report.repointed == ["{} {} -> {}: this decision mints another kernel now".format(*names)], report.lines()
    assert fresh.kernel(split).exact_identity == current.kernel(piece + HALF).exact_identity
    assert fresh.kernel(piece) == stale.kernel(piece), "the decision that still mints the stored kernel keeps it"
    children = {stored.parent: stored.children for stored in fresh.routing}
    assert piece in children[route.parent] and split in children[route.parent + HALF]
    # The piece sat in both programs' kernel sets, one of which changed; its whole-target latency names program 0's
    # set, every kernel of which is current, so it stays beside the piece's own measurement.
    stored_row = next(row for row in stale.rows if row.name == "piece")
    assert next(row for row in fresh.rows if row.name == "piece") == stored_row

    assert restamp(stale, traced=0)[0] == stale, "program 0's kernel set is current"
    assert restamp(stale, traced=1)[1].changed, "program 1's decision mints another kernel"
    for traced in (None, 0, 1):
        assert restamp(fresh, traced=traced)[0] == fresh, "the split file is current, as a whole and per program"


def test_restamp_drops_a_decision_the_fresh_parent_does_not_take(golden, caplog):
    """A decision whose arm names no seam of the fresh parent mints nothing: it is dropped with the rows of its pieces."""
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden import Row

    document = GoldenFile.load(golden)
    parent = document.kernels[0]
    orphan = replace(document.kernels[1], ref=len(document.kernels), traced=None, origins=(), bindings={})
    document.kernels.append(orphan)
    document.routing.append(RoutingRow(parent.ref, {"PLACE@missing": "cut"}, (orphan.ref,)))
    document.rows.append(Row(name="orphan", kernel=orphan.ref, pins={"FAST_MATH": False}, knobs={"WORK": "t16x8"}))
    document.dump(golden, overwrite=True)
    with caplog.at_level("INFO"):
        handle_golden_restamp(Namespace(paths=[str(golden)]))
    assert "dropped decision" in caplog.text
    fresh = GoldenFile.load(golden)
    assert fresh.routing == [] and len(fresh.kernels) == len(document.kernels) - 1
    assert all(row.kernel != orphan.ref for row in fresh.rows), "the piece's rows go with the decision"


def test_restamp_refuses_to_write_a_golden_no_row_survives_in(golden, caplog):
    document = GoldenFile.load(golden)
    for index in range(len(document.programs)):
        document = _rename_output(document, index)
    document.dump(golden, overwrite=True)
    before = golden.read_bytes()
    with caplog.at_level("ERROR"), pytest.raises(SystemExit):
        handle_golden_restamp(Namespace(paths=[str(golden)]))
    assert "no row survives" in caplog.text
    assert golden.read_bytes() == before, "deleting or re-recording the file is a decision, not a restamp"


def test_list_reads_each_measured_row_beside_torch_compile(golden, capsys):
    from emmy.commands.golden import handle_golden_list
    from emmy.compiler.pipeline.search.golden import Latency

    with GoldenFile.edit(golden) as document:
        first, second = document.rows[0], document.rows[1]
        mark = {"mean_error": 1.04, "max_error": 1.05}
        document.rows[0] = replace(
            first,
            latency={"NVIDIA GeForce RTX 4080": Latency(emmy_us=30.0, tcompile_us=10.0, kernels=(first.kernel,), beyond_strict=mark)},
            note="needs a wider tile",
        )
        document.rows[1] = replace(second, measurements=replace(second.measurements, tried=12))

    def listed(**options) -> list[dict]:
        handle_golden_list(
            Namespace(
                **{"paths": [str(golden)], "gpu": None, "kernel": None, "behind": False, "missing": False, "json_out": "-", **options}
            )
        )
        return json.loads(capsys.readouterr().out)

    entries = listed()
    assert len(entries) == len(GoldenFile.load(golden).rows), "one entry per measured row, the timed card merged in"
    assert entries[0]["row"] == first.name and entries[0]["vs_tcompile"] == 3.0 and entries[0]["note"] == "needs a wider tile"
    assert next(entry for entry in entries if entry["row"] == second.name)["tried"] == 12
    assert [entry["beyond_strict"] for entry in entries if entry["beyond_strict"]] == [mark]
    handle_golden_list(Namespace(paths=[str(golden)], gpu=None, kernel=None, behind=True, missing=False, json_out=None))
    assert "mean error 1.04x eager's, largest 1.05x" in capsys.readouterr().out
    assert [entry["row"] for entry in listed(behind=True)] == [first.name]
    assert listed(gpu="H100") == []
    kernel = GoldenFile.load(golden).kernels[second.kernel].name
    assert {entry["row"] for entry in listed(kernel=kernel)} == {row.name for row in document.rows if row.kernel == second.kernel}


def test_list_missing_names_each_proposal_and_each_target_with_no_torch_compile_time(golden, capsys):
    from emmy.commands.golden import handle_golden_list
    from emmy.compiler.pipeline.search.golden import Latency
    from emmy.compiler.pipeline.search.space import PRECISION_KNOBS, precision_default

    with GoldenFile.edit(golden) as document:
        proposal, timed = document.rows[0], document.rows[1]
        document.rows[0] = replace(proposal, measurements=None)
        document.rows[1] = replace(
            timed, latency={"NVIDIA GeForce RTX 4080": Latency(emmy_us=3.0, tcompile_us=2.0, kernels=(timed.kernel,))}
        )
        # A record's rows spell every precision gate where the seed row spells the umbrella alone: one regime.
        spelled = {knob.name: precision_default(knob, umbrella=False) for knob in PRECISION_KNOBS}
        document.rows.append(replace(timed, name=f"{timed.name}.spelled", pins=spelled, latency=None))
        document.rows.append(replace(timed, name=f"{timed.name}.fm", pins={"FAST_MATH": True}, latency=None))
    targets = len(GoldenFile.load(golden).target_rows())

    handle_golden_list(Namespace(paths=[str(golden)], gpu=None, kernel=None, behind=False, missing=True, json_out="-"))
    entries = json.loads(capsys.readouterr().out)

    assert [(entry["row"], entry["missing"]) for entry in entries if entry["missing"] == "emmy"] == [(proposal.name, "emmy")]
    tcompile = {entry["row"] for entry in entries if entry["missing"] == "tcompile"}
    assert len(tcompile) == targets - 3, "the proposal's target is measured by its record, the timed target needs nothing"
    assert proposal.name not in tcompile and timed.name not in tcompile
    assert f"{timed.name}.spelled" not in tcompile, "the timed seed's regime, spelled gate by gate, is timed"
    assert f"{timed.name}.fm" in tcompile, "the fast-math lane of the same target is another regime"


def test_list_missing_names_a_target_by_its_slowest_measured_row(golden, capsys):
    """A record replays the named row's knobs on every kernel of its target, so a target with no torch.compile time is
    named by its slowest kernel's row, whose knobs suit the big piece, never by the shortest name."""
    from emmy.commands.golden import handle_golden_list

    with GoldenFile.edit(golden) as document:
        targets = {kernel.ref for kernel in document.targets()}
        slow = next(row for row in document.rows if row.measurements is not None and not row.latency and row.kernel in targets)
        quick = replace(slow.measurements, emmy_us=slow.measurements.emmy_us / 10, reference_us=slow.measurements.reference_us / 10)
        document.rows.append(replace(slow, name="q", measurements=quick))

    handle_golden_list(Namespace(paths=[str(golden)], gpu=None, kernel=None, behind=False, missing=True, json_out="-"))
    tcompile = {entry["row"] for entry in json.loads(capsys.readouterr().out) if entry["missing"] == "tcompile"}
    assert slow.name in tcompile and "q" not in tcompile
