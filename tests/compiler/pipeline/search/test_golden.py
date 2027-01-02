"""The checked-in golden corpus is current, and it imports whole.

Every hardware golden and every maintained recipe's model golden is held to the fresh lowering of its own traced
programs: a restamp (``emmy golden restamp``, the one rewrite a stale golden gets) must leave the file unchanged.
One node per traced program, so the work scatters over the workers instead of queueing behind the widest file, and a
failure names the kernels, decisions and rows the compiler now disagrees with. A stale golden is red until the restamp
rewrites it, which needs no card; while a stack of PRs re-keys kernels, its last PR restamps and
``tests/stale_goldens.py`` lists what waits for it. The import — the file's tables into a DB, row for row — files
every measured row.
"""

from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from emmy.commands.trace import graph_from_code
from emmy.compiler.pipeline.search import golden
from emmy.compiler.pipeline.search.golden import GoldenFile, inventory, restamp, scope_digest
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of, repository_golden_paths
from tests.compiler.helpers import golden_lane, inventory_document
from tests.compiler.passes.test_roll_recurrence import _ONE_CHUNK
from tests.compiler.realization import helpers as corpus


def _golden_id(path: Path) -> str:
    """A golden file's id: its name for a hardware golden, ``<recipe>/<name>`` for a model golden."""
    return path.name if path.parent == _RECORDS_DIR else f"{path.parent.parent.name}/{path.name}"


def _program_parameters():
    # Read with ``GoldenFile.load``, not ``document_of``: collection reads every repository golden to count its
    # programs, and a process keeps what ``document_of`` parsed. A worker keeps the files its own nodes read.
    parameters = []
    with repository_golden_paths() as paths:
        for path in sorted(paths, key=_golden_id):
            # Every program, the ones the file holds no kernel of too: the restamp of such a program adds them.
            for index in range(len(GoldenFile.load(path).programs)):
                parameters.append(pytest.param(path, index, id=f"{_golden_id(path)}/program-{index}", marks=golden_lane(path)))
    return parameters


@pytest.mark.parametrize(("path", "traced"), _program_parameters())
def test_a_repository_golden_is_the_fresh_lowering(path: Path, traced: int) -> None:
    """A restamp onto the fresh lowering of one traced program changes nothing: the file holds every kernel the
    fresh lowering writes, every target kernel's stored body is the kernel the fresh lowering makes, every decision
    taken on one is taken the same way and mints the same pieces, every row keeps its measurement. A program the file
    holds no kernel of has a node too, red until a restamp gives it its kernels. Lowering is GPU-free, so this holds
    on any machine; a card is needed to re-record a stale row, not to detect one."""
    document = document_of(path)
    fresh, report = restamp(document, traced=traced)
    # Compared outside the assert: a failure prints the report, where pytest would print both whole files.
    unchanged = fresh == document and not report.changed
    assert unchanged, "\n".join(report.lines())


def test_a_cut_piece_is_the_kernel_its_stored_definition_lifts_to() -> None:
    """A cut forms its pieces from bare loop nests, and a piece's stored definition is that nest, lifted again over
    its own buffers. Both lifts bind a size-one output row the same way, so each piece of a decision has the identity
    its definition lifts to: the identity the file's rows and routes are keyed by is the one the compile meets. The
    5090 Qwen3.6 gdn2rows twin's first cut was the case: its pieces bound no row as minted and the row once lifted
    again, so the compile never met the route the file records. That root is gone from the file until the fused
    program is recorded; the one-row twin is the nearest root it holds."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.dataset.kernel import KernelDef
    from emmy.compiler.pipeline.search.golden.restamp import mint

    document = GoldenFile.load(Path(__file__).resolve().parents[4] / "recipes/Qwen3.6-35B-A3B-FP8/golden/rtx5090_sm120.json")
    root = document.kernels[6]  # the gdn1 twin's conv and linear norm reduction
    assert root.name == "k_8f88f53398be"
    route = next(route for route in document.routing if route.parent == root.ref)
    [(_, _, pieces)] = mint(root, [route], Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name))
    assert len(pieces) == len(route.children)
    for piece in pieces:
        assert piece.exact_identity == KernelDef(loop_ir=piece.loop_ir, formed=piece.formed).exact_identity, piece.name


def test_a_site_key_moves_with_the_site_around_it() -> None:
    """A site inside another is addressed through it, so where the outer one moved the inner one moved with it: two
    segments apart, and one from where it would stand. Of two sites as near the key names none."""
    respelled = import_module("emmy.compiler.pipeline.search.golden.restamp")._respelled_keys
    outer, inner = "map.1/inner", "map.1/inner.2/map.3/map.1/inner"
    row = {f"TILE@{outer}": "", f"REDUCE@{outer}": "coop", f"REDUCE@{inner}": "coop/r2"}
    sites = ("map.1/map.1/map.1/inner", "map.2/inner", "map.2/inner.1/map.3/map.1/inner")
    offered = {f"{family}@{site}" for family in ("TILE", "REDUCE") for site in sites}
    assert respelled(row, offered) == (
        {f"TILE@{outer}": "TILE@map.2/inner", f"REDUCE@{outer}": "REDUCE@map.2/inner", f"REDUCE@{inner}": f"REDUCE@{sites[2]}"},
        [],
    )
    key = "REDUCE@map.1/reduce"
    assert respelled({key: ""}, {"REDUCE@map.2/reduce", "REDUCE@map.3/reduce"}) == ({key: key}, [key])


def test_restamp_respells_a_rows_site_keys() -> None:
    """A row's scoped schedule keys address sites by operand position. A node the lift forms before
    the site moves the address: the key is re-spelled to the one offered key of its kind one segment away (the GDN
    state recurrence's nested reduce, ``inner.2`` → ``inner.1`` under the lift's one-node rule), and a key no such
    rule maps is dropped from its row, named, rather than guessed."""
    from dataclasses import replace

    from emmy.compiler.pipeline.search.golden.format import Measurements
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = GoldenFile.load(Path(__file__).resolve().parents[2] / "realization/cases/fused/gdn-recurrence-state-kv.json")
    (row,) = document.rows
    nested = max((key for key in row.knobs if key.startswith("REDUCE@")), key=len).partition("@")[2]
    # The nested reduce's tile and transport each offer one value, so they spell no key.
    assert {key for key in row.knobs if nested in key} == {f"REDUCE@{nested}"}
    head, _, tail = nested.partition("/map.3")  # ``map.1/inner.N``: the nested reduce one operand index over
    moved = f"{head[:-1]}{int(head[-1]) + 1}/map.3{tail}"
    shifted = {key.replace(nested, moved): value for key, value in row.knobs.items()}
    measured = replace(row, knobs=shifted, measurements=Measurements(emmy_us=12.5))
    fresh, report = restamp(replace(document, rows=[measured]))
    assert fresh.rows[0].knobs == row.knobs and not report.dropped_rows
    assert report.respelled_rows == [f"{row.name} {old} -> {new}" for old, new in zip(shifted, row.knobs, strict=True) if old != new]
    assert len(report.respelled_rows) == 1
    # A re-spelled key is a nearest-address match, not proof: the row keeps its schedule and loses its measurement.
    assert report.demoted == [row.name] and fresh.rows[0].measurements is None
    unmapped = {key.replace(nested, f"{nested}9"): value for key, value in row.knobs.items()}
    fresh, report = restamp(replace(document, rows=[replace(row, knobs=unmapped, measurements=Measurements(emmy_us=12.5))]))
    assert fresh.rows[0].knobs == {key: value for key, value in row.knobs.items() if nested not in key}
    assert report.dropped_keys == [f"{row.name}: REDUCE@{nested}9 names no site of {document.kernel(row.kernel).name}"]
    # A row that lost a key is not the schedule that was measured either.
    assert report.demoted == [row.name] and fresh.rows[0].measurements is None
    assert not restamp(document)[1].changed


def test_a_key_follows_its_site_where_another_took_its_name() -> None:
    """A site's name is its position, so two sums written in the other order swap their names, and a row read by name
    would schedule the other sum. Told what each site computed before, a key goes where that stands now. One whose name
    went to another site of the row, and whose own site is gone, names none."""
    followed = import_module("emmy.compiler.pipeline.search.golden.restamp")._followed_sites
    first, second = "REDUCE@map.1/reduce", "REDUCE@map.2/reduce"
    before, row = [{first: "reduce 8 x[8]", second: "reduce 64 y[64]"}], {first: "r4", second: "coop", "WORK": "t64"}
    now = [{first: "reduce 64 y[64]", second: "reduce 8 x[8]"}]
    assert followed(row, before, now) == ({first: second, second: first, "WORK": "WORK"}, [])
    assert followed(row, before, before) == ({key: key for key in row}, [])
    assert followed(row, before, [{first: "reduce 64 y[64]"}]) == ({first: first, second: first, "WORK": "WORK"}, [first])
    # Two sites of one description are taken in their order, and stand where there is one fewer.
    twins = [{first: "reduce 8 x[8]", second: "reduce 8 x[8]"}]
    assert followed(row, twins, twins) == followed(row, twins, [{first: "reduce 8 x[8]"}]) == ({key: key for key in row}, [])


def test_restamp_follows_what_a_key_named_in_the_tree_it_was_written_in() -> None:
    """The same of a stored row: its kernel's two folds stood in the other order when it was written. By name alone the
    restamp keeps both keys on the wrong folds and the time beside them."""
    from emmy.compiler.pipeline.search.golden.format import Measurements
    from emmy.compiler.pipeline.search.golden.restamp import Context, site_terms

    document = GoldenFile.load(Path(__file__).resolve().parents[2] / "realization/cases/fused/head-major-views-coop-reader.json")
    row = document.rows[-1]
    (now,) = site_terms(document.kernel(row.kernel).op(row.bindings), Context.from_target(tuple(document.compute_cap)))
    one, other = (key for key in now if key.startswith("REDUCE@"))
    swap = {one: other, other: one}
    was = {swap.get(key, key): computes for key, computes in now.items()}
    assert was != now and {one, other} & set(row.knobs) == {one}, "two folds of their own, and the row schedules the first"
    written = replace(row, knobs={swap.get(key, key): value for key, value in row.knobs.items()}, measurements=Measurements(emmy_us=12.5))
    stale = replace(document, rows=[written])
    fresh, report = restamp(stale, sites={0: [was]})
    assert fresh.rows[0].knobs == row.knobs and report.respelled_rows == [f"{row.name} {other} -> {one}"]
    assert report.demoted == [row.name], "its time is the code's to give back (``carried``)"
    fresh, report = restamp(stale)
    assert fresh.rows[0].knobs == written.knobs and not report.demoted


def test_restamp_follows_a_key_whose_subroutine_was_renamed() -> None:
    """A key scoped by a subroutine names it by its content, so a change to how the value is written renames the site:
    the key moves to the one offered site that names a subroutine and is not the row's already, and the row loses its
    measurement as any re-spelled key's does. Where two such sites are open the key is dropped, never guessed."""
    from emmy.compiler.pipeline.search.golden.format import Measurements
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = inventory_document(graph_from_code(_ONE_CHUNK)[0])
    (row,) = document.rows
    (row,) = (document := corpus.complete(document, pins={row.name.split(".", 1)[0]: {"PLACE": "fuse"}})).rows
    named = sorted(key for key in row.knobs if key.startswith("STAGE@s_"))
    assert len(named) == 2
    renamed = {key.replace(named[0], "STAGE@s_000000000000"): value for key, value in row.knobs.items()}
    fresh, report = restamp(replace(document, rows=[replace(row, knobs=renamed, measurements=Measurements(emmy_us=12.5))]))
    assert fresh.rows[0].knobs == row.knobs and not report.dropped_keys
    assert report.respelled_rows == [f"{row.name} STAGE@s_000000000000 -> {named[0]}"]
    assert report.demoted == [row.name] and fresh.rows[0].measurements is None
    # With both renamed, each has two sites to go to.
    others = {named[0]: "STAGE@s_000000000000", named[1]: "STAGE@s_111111111111"}
    both = {others.get(key, key): value for key, value in row.knobs.items()}
    fresh, report = restamp(replace(document, rows=[replace(row, knobs=both)]))
    assert len(report.dropped_keys) == 2


@pytest.mark.parametrize("seam", [0, 1])
def test_restamp_follows_a_cut_whose_subroutine_was_renamed(seam: int) -> None:
    """A cut's seam names its subroutine by its content, so a renamed seam is found by the workspace the stored pieces
    write: a recurrence every reader reads at its last step stores that step alone, and its seam is sized so. The route
    comes back under the fresh names and keeps its pieces and their rows."""
    document = GoldenFile.load(corpus.CASES_DIR / "fused/recurrence-solve-launched-once-a-step.json")
    (route,) = document.routing
    renamed = sorted(route.arm)[seam]
    arm = {("PLACE@s_000000000000" if key == renamed else key): value for key, value in route.arm.items()}
    fresh, report = restamp(replace(document, routing=[replace(route, arm=arm)]))
    assert fresh.routing == document.routing and not report.dropped_routes and not report.dropped_rows, report.lines()
    assert len(report.respelled) == 1


@pytest.mark.xfail(
    strict=True,
    raises=StopIteration,
    reason=(
        "known gap (#1710, golden-holds-no-row): no kernel of the golden that carries a state has a row at its serial "
        "form until a record run on the card adds one; main holds one"
    ),
)
def test_restamp_keys_a_carried_kernels_rows_against_its_serial_form() -> None:
    """A row that keeps a kernel's state in registers schedules the kernel launched once a step (``_row.launched``),
    and its scoped keys address that term's sites: the state's fragment geometry (``TILE@map.1/scan``) is a key of
    that term alone. A restamp offers the row the keys of the term the row names (``_row.pinned_terms``), not the
    lifted kernel's, so the row keeps every key and its measurement."""
    from dataclasses import replace

    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.loop.assembly import definitions
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    def carries(kernel) -> bool:
        ops = [node.op for node in Graph.from_wire(kernel.loop_ir).nodes.values() if isinstance(node.op, LoopOp)]
        return any(target.seed is not None for op in ops for target in definitions(op.body))

    document = GoldenFile.load(Path(__file__).resolve().parents[4] / "emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json")
    keyed = {
        kernel.ref: [row for row in document.rows if row.kernel == kernel.ref and row.knobs.get("STAGE@map.1/scan") == "d1/reg"]
        for kernel in document.kernels
    }
    kernel = next(kernel for kernel in document.kernels if keyed[kernel.ref] and carries(kernel))
    rows = keyed[kernel.ref]
    assert all(row.knobs.get("TILE@map.1/scan") for row in rows)
    # Of its program alone: a whole-file restamp would lower every program the cut-down file holds no kernel of.
    fresh, report = restamp(replace(document, kernels=[kernel], routing=[], rows=rows), traced=kernel.traced)
    assert not report.dropped_keys and not report.respelled_rows, report.lines()
    assert [row.knobs for row in fresh.rows] == [row.knobs for row in rows]


def test_restamp_stores_a_kernel_no_program_reaches_as_it_reads() -> None:
    """A kernel recorded with no program has no fresh lowering to take a body from. A restamp of the file stores it
    as a loop op reads it: a body an older compiler wrote (here the kernel with its reductions as subroutines, which a
    body written today has written out) is the same kernel, so it keeps its rows, and the file holds the body read."""
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import Call, reductions_outlined
    from emmy.compiler.wire import wire_class

    def bodies(kernel) -> list:
        return [LoopOp.from_wire(node["attrs"], "loop").body for node in kernel.loop_ir["nodes"] if wire_class(node["op"]) is LoopOp]

    document = GoldenFile.load(Path(__file__).resolve().parents[2] / "realization/cases/fused/norm-linear-f16-scalar-reduce.json")
    (kernel,) = document.kernels
    (body,) = bodies(kernel)
    older = reductions_outlined(body)
    assert tuple(older.iter_of_type(Call)) and not tuple(body.iter_of_type(Call))
    nodes = [
        {**node, "attrs": {**node["attrs"], "body": older.to_wire()}} if wire_class(node["op"]) is LoopOp else node
        for node in kernel.loop_ir["nodes"]
    ]
    alone = replace(kernel, traced=None, loop_ir={**kernel.loop_ir, "nodes": nodes})
    fresh, report = restamp(replace(document, programs=[], kernels=[alone]))
    assert report.rewritten == [kernel.name] and not report.rekeyed and not report.demoted
    [node] = [node for node in fresh.kernels[0].loop_ir["nodes"] if wire_class(node["op"]) is LoopOp]
    assert "call " not in str(node["attrs"]["body"])
    assert [each.identity() for each in bodies(fresh.kernels[0])] == [body.identity()] and fresh.rows == document.rows
    assert not restamp(fresh)[1].changed


def test_restamp_keeps_of_one_keys_rows_the_one_an_import_keeps() -> None:
    """Rows on one measurement key — kernel, regime, sizes, schedule — are measurements of one kernel, whether or not
    the restamp spelled them anew: the measured row written last stands, as a DB import leaves it, a proposal never
    over a measurement, and each other row leaves, named. A regime is what the pins spell, so pins that only write out
    a default are the regime of the pins that omit it."""
    from emmy.compiler.pipeline.search.golden import Measurements, Row
    from emmy.compiler.pipeline.search.golden.restamp import Report, _standing
    from emmy.compiler.pipeline.search.space import precision_pins

    def row(name: str, us: float | None = None, kernel: int = 0, knobs: dict | None = None, pins: dict | None = None) -> Row:
        measurements = None if us is None else Measurements(emmy_us=us)
        return Row(name=name, kernel=kernel, knobs=knobs or {"WORK": "w4x1"}, pins=pins or {}, measurements=measurements)

    rows = [
        row("first", 2.0),
        row("second", 3.0, pins=precision_pins({"FAST_MATH": False})),
        row("proposal"),
        row("other kernel", 1.0, kernel=1),
        row("w2", knobs={"WORK": "w2x1"}),
        row("fast", 4.0, pins={"FAST_MATH": True}),
    ]
    report = Report(sources=list(range(len(rows))))
    kept, sources = _standing(rows, report, [row.measured for row in rows])
    assert [row.name for row in kept] == ["second", "other kernel", "w2", "fast"] and sources == [1, 3, 4, 5]
    assert report.dropped_rows == ["first: the schedule of second", "proposal: the schedule of second"]


def _file_parameters():
    with repository_golden_paths() as paths:
        return [pytest.param(path, id=_golden_id(path), marks=golden_lane(path)) for path in sorted(paths, key=_golden_id)]


@pytest.mark.parametrize("path", _file_parameters())
def test_every_measured_row_imports(path: Path) -> None:
    """The import files the whole file: every kernel, every decision and every measured row of a repository golden
    lands in the DB it is imported into — each kernel under the identity its stored body computes — so a compile that
    reads the file deploys from all of it."""
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import file_source, import_file

    document = document_of(path)
    db = SearchDB()
    counts = import_file(db, path, file_source("golden", path))
    assert counts["perf rows"] == sum(row.measured for row in document.rows)
    assert sum(1 for _ in db.iter_kernels()) == len(document.kernels)
    assert sum(1 for _ in db.iter_routing()) == len(document.routing)
    assert not any(db.drift().values())


def _roots(document: GoldenFile) -> dict[int, list[tuple[str | None, str, dict]]]:
    """Each traced program's root kernels, the stored kernels lowered from it, as ``(identity, name, sizes)``: the
    identity the import filed it under (``None`` for a kernel the compiler no longer takes back), at the sizes the
    traced program binds, out of the dims the kernel keeps symbolic. A root can be a piece of another program's kernel
    too; a kernel that is a piece alone names no traced program. A kernel several programs lower to is stored once and
    names one of them, so a program that lacks one is lowered here for all of its own."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.golden.restamp import definition, lift_targets
    from emmy.compiler.wire import symbolic_vars

    identity = document.identities()
    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name)
    roots: dict[int, list] = {}
    for index, program in enumerate(document.programs):
        hints = document.program(index).symbolic_hints()
        kernels = [(identity.get(kernel.ref), kernel) for kernel in document.targets() if kernel.traced == index]
        if _unwritten(program, [kernel.loop_ir for _, kernel in kernels]):
            lowered = map(definition, lift_targets(document.program(index), ctx).values())
            kernels = [(kernel.exact_identity, kernel) for kernel in lowered]
        roots[index] = [
            (ident, kernel.name, {var: hints[var] for var in symbolic_vars(kernel.loop_ir) if var in hints}) for ident, kernel in kernels
        ]
    return roots


def _unwritten(program: dict, kernels: list[dict]) -> set[str]:
    """The op outputs of the traced ``program`` that it returns or one of ``kernels`` reads and none of them writes: a
    kernel is missing. What is computed from constants alone is folded, and no kernel writes it."""
    folded: set[str] = set()
    computed: set[str] = set()
    for node in program["nodes"]:
        if node["op"] != "input":
            (folded if folded.issuperset(node.get("inputs", ())) else computed).add(node["id"])
    read = {name for kernel in kernels for name in kernel["inputs"]} | set(program["outputs"])
    return (read & computed) - {name for kernel in kernels for name in kernel["outputs"]}


def _unpriced(document: GoldenFile, path: Path, roots: dict) -> dict[int, list[str]]:
    """Each program's root kernels of ``roots`` with no price from ``path``'s rows in the regime pinned now, imported
    as a compile imports them, by name."""
    from emmy import config
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden.evidence import evidence_db

    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name)
    with config.golden_file_override(path):
        db = evidence_db(SearchDB(), ctx)
        return {
            index: [name for ident, name, sizes in kernels if ident is None or db.best_per_op_time(ctx, ident, bindings=sizes) is None]
            for index, kernels in roots.items()
        }


def _hardware_golden_parameters():
    with repository_golden_paths() as paths:
        return [pytest.param(path, id=path.name, marks=pytest.mark.goldens) for path in sorted(paths) if path.parent == _RECORDS_DIR]


@pytest.mark.parametrize("path", _hardware_golden_parameters())
def test_every_program_has_evidence_for_its_default(path: Path) -> None:
    """Every traced program of a hardware golden has measured evidence for its default compile, the one with no pins
    at the sizes the program binds: each root kernel is priced from the file's rows (``SearchDB.best_per_op_time``),
    its own or its pieces' through a stored decision, so no fork of it falls to the prior; the last PR of the stack
    on ``tests/stale_goldens.py`` records the programs this names and turns it green."""
    from emmy.compiler.pipeline.search.golden.evidence import regime_live
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.pipeline.search.space import regime_pins

    document = document_of(path)
    roots = _roots(document)
    missing = _unpriced(document, path, roots)
    empty = [index for index, kernels in roots.items() if not kernels]
    priced = {index for index, kernels in roots.items() if kernels and not missing[index]}
    elsewhere: dict[int, list[dict]] = {}
    # A regime the file spells several ways is one regime: imported once, named by its shortest spelling.
    others: dict[tuple, dict] = {}
    for row in document.rows:
        if row.measured and not regime_live(row.pins):
            regime = tuple(sorted({**row.pins, **regime_pins(row.pins)}.items()))
            if len(row.pins) < len(others.setdefault(regime, row.pins)):
                others[regime] = row.pins
    for regime, spelling in sorted(others.items(), key=repr):
        with pinned_knobs(dict(regime)):
            there = _unpriced(document, path, roots)
        for index, kernels in roots.items():
            if kernels and index not in priced and not there[index]:
                elsewhere.setdefault(index, []).append(dict(spelling))
    unpriced = [index for index, kernels in roots.items() if kernels and index not in priced and index not in elsewhere]
    lines = [f"{len(priced)} of {len(roots)} programs have evidence for the default compile."]
    if elsewhere:
        lines.append(f"Priced only under another regime ({len(elsewhere)}), a record with the default's pins:")
        lines += [f"  program {index}: {', '.join(map(str, regimes))}" for index, regimes in sorted(elsewhere.items())]
    if unpriced:
        lines.append(f"A root kernel with no price in any regime ({len(unpriced)}), a row to measure:")
        lines += [f"  program {index}: {', '.join(missing[index])}" for index in unpriced]
    if empty:
        lines.append(f"No stored kernel ({len(empty)}): {', '.join(map(str, empty))}")
    assert not (elsewhere or unpriced or empty), "\n".join(lines)


def test_repository_goldens_are_hardware_goldens_and_maintained_recipes(tmp_path, monkeypatch) -> None:
    for name, tags in (("kept", ["maintained", "lifecycle-locked"]), ("left", ["best-effort"])):
        (tmp_path / name / "golden").mkdir(parents=True)
        (tmp_path / name / "recipe.yaml").write_text(f"tags: {tags}\n")
        (tmp_path / name / "golden" / "rtx5090_sm120.json").write_text("{}")
    (tmp_path / "unbundled" / "golden").mkdir(parents=True)
    (tmp_path / "unbundled" / "golden" / "rtx5090_sm120.json").write_text("{}")
    monkeypatch.setattr(golden.repository, "default_recipe_root", lambda: nullcontext(tmp_path))
    with repository_golden_paths() as paths:
        recipes = {path.parent.parent.name for path in paths if path.parent != _RECORDS_DIR}
        assert recipes == {"kept"} and any(path.parent == _RECORDS_DIR for path in paths)


def _formed_differently(document: GoldenFile) -> list[str]:
    """The kernels of ``document`` the compiler forms another kernel from, given each one's own stored program alone."""
    from emmy.compiler import pipeline
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.pipeline.pipeline import Run

    stored = document.identities()
    compile_alone = Pipeline.build([*pipeline.LOOP_PASSES, "tile/lift"])
    differ = []
    for kernel in document.kernels:
        if not kernel.formed or kernel.ref not in stored:
            continue
        graph, _ = Run(pipeline=compile_alone, ctx=None).resolve(kernel.program({}), lambda fork: next(fork.leaves()))
        [node] = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        if node.op.with_io(graph, node).identity_key(with_io=True) != stored[kernel.ref]:
            differ.append(kernel.name)
    return differ


@pytest.mark.parametrize("path", _file_parameters())
def test_every_kernel_forms_from_its_own_program(path: Path) -> None:
    """Every kernel a golden stores — a target and every piece a decision minted — is the kernel the compiler forms
    from its own stored program through the whole pipeline, not only through the tile lift its identity is computed
    by. The fresh-lowering test holds the stored body to the kernel the layer compile forms; this holds that body,
    compiled alone, to the same kernel — what lets a row measured on a kernel alone (``emmy run --kernel``) file under
    the identity the layer compile looks up. A pass that forms a piece differently from its own program turns it red,
    naming the kernels."""
    differ = _formed_differently(document_of(path))
    assert not differ, f"{len(differ)} kernels form another kernel from their own program: {differ}"


def test_every_corpus_kernel_forms_from_its_own_program() -> None:
    """The same of the realization corpus, which every change keeps current: it holds while the goldens wait for a
    restamp."""
    assert {path.name: differ for path in corpus.case_files() if (differ := _formed_differently(GoldenFile.load(path)))} == {}


def test_scope_digest_follows_the_cards_rows_only(tmp_path, monkeypatch) -> None:
    """The digest a serving pack keys on moves with the rows this card's compile reads and with nothing else: another
    card's file, or a file scope that names a different file."""
    mine = tmp_path / "mine.json"
    other = tmp_path / "other.json"
    mine.write_text('{"gpu_name": "NVIDIA H100 80GB HBM3",\n "rows": 1}\n')
    other.write_text('{"gpu_name": "NVIDIA GeForce RTX 5090",\n "rows": 1}\n')
    monkeypatch.setattr(golden.repository, "repository_golden_paths", lambda: nullcontext([mine, other]))
    monkeypatch.delenv("EMMY_GOLDEN_FILE", raising=False)
    card = "NVIDIA H100 80GB"
    base = scope_digest(card)
    other.write_text('{"gpu_name": "NVIDIA GeForce RTX 5090",\n "rows": 2}\n')
    assert scope_digest(card) == base
    mine.write_text('{"gpu_name": "NVIDIA H100 80GB HBM3",\n "rows": 2}\n')
    changed = scope_digest(card)
    assert changed != base
    monkeypatch.setenv("EMMY_GOLDEN_FILE", str(other))
    scoped = scope_digest(card)
    assert scoped not in (base, changed)
    monkeypatch.setenv("EMMY_GOLDEN_FILE", "")
    assert scope_digest(card) not in (base, changed, scoped)


def test_a_scope_reads_a_file_only_on_the_card_that_measured_it(caplog) -> None:
    """An explicit scope reads a file only on the card that measured it, or everywhere when the file names no card,
    and says which files it drops: a working golden seeded from another card's file and recorded here kept every row
    under that card, and its replay built the fused kernel with nothing said."""
    sxm2, sxm3 = "NVIDIA Tesla V100 SXM2 16GB", "NVIDIA Tesla V100 SXM3 32GB"
    documents = [GoldenFile(gpu_name=name, compute_cap=(7, 0)) for name in (sxm2, sxm3, None)]
    with golden.evidence_scope(documents), caplog.at_level("WARNING"):
        kept = golden.documents_for_card(sxm3, (7, 0))
        assert golden.documents_for_card(sxm3, (8, 0)) == []
    assert kept == documents[1:]
    assert f"measured on {sxm2} are no evidence on {sxm3}" in caplog.text


def test_a_piece_a_new_program_lowers_to_whole_becomes_its_target() -> None:
    """Appending a program whose one kernel is a stored cut piece (one kernel by identity) makes the piece that
    program's target under the program's own body, so the fresh lowering of the program writes its outputs and a
    restamp keeps it. The H100 golden's sdpa prefill route stores the piece a plain f16 linear lowers to; the golden
    also records that linear as a program of its own, so the piece's provenance is cleared first."""
    from emmy.compiler.context import Context
    from emmy.compiler.graph import Graph
    from emmy.compiler.pipeline.search.golden.working import _append

    program = {
        "inputs": ["x0", "x1"],
        "outputs": ["linear"],
        "nodes": [
            {"id": "x0", "op": "input", "outputs": [["x0", "f16", [512, 3072]]]},
            {"id": "x1", "op": "input", "outputs": [["x1", "f16", [1024, 3072]]]},
            {"id": "linear", "op": "torch.linear", "inputs": ["x0", "x1"], "outputs": [["linear", "f16", [512, 1024]]]},
        ],
    }
    document = GoldenFile.load(_RECORDS_DIR / "h100_sm90.json")
    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name)
    [linear] = inventory(Graph.from_wire(program), ctx).targets()
    alike = [i for i, kernel in enumerate(document.kernels) if kernel.written_shapes == linear.written_shapes]
    index = next(i for i in alike if document.kernels[i].exact_identity == linear.exact_identity)
    document.kernels[index] = piece = replace(document.kernels[index], traced=None)
    assert _append(Graph.from_wire(program), ctx=ctx, document=document) == 0, "the program's kernel is the stored piece"
    target = document.kernel(piece.ref)
    assert target.traced is not None and target.name == piece.name
    fresh, report = restamp(document, traced=target.traced)
    assert not report.changed, "\n".join(report.lines())


def test_a_timed_row_of_a_repository_golden_names_the_sizes_of_its_kernel() -> None:
    """A time holds at the size it was taken at, so a row that leaves one out is no evidence and the file is refused. A
    row with no time is a proposal and may."""
    document = GoldenFile.load(_RECORDS_DIR / "v100_sm70.json")
    index = next(index for index, row in enumerate(document.rows) if row.measured and row.bindings)
    timed = document.rows[index]
    document.rows[index] = replace(timed, bindings={})
    with pytest.raises(ValueError, match=rf"rows\[{index}\].* names no {next(iter(timed.bindings))}"):
        document.check(repository=True)
    document.rows[index] = replace(timed, bindings={}, measurements=None)
    document.check(repository=True)


def test_restamp_drops_what_the_fresh_lowering_no_longer_writes(tmp_path) -> None:
    """A target no fresh kernel writes is dropped with its rows; a kernel whose body changed keeps its rows as
    proposals; a decision whose parent is gone goes with it. Staged on the smallest hardware golden."""
    document = GoldenFile.load(_RECORDS_DIR / "rtx4080_sm89.json")
    programs = [dict(program) for program in document.programs]
    # Program 2's traced output takes another name and other sizes: no fresh kernel writes the stored output set, and
    # none is the stored kernel under another name.
    renamed = {**programs[2], "outputs": ["product"], "nodes": [dict(node) for node in programs[2]["nodes"]]}
    for node in renamed["nodes"]:
        if node["id"] == "matmul":
            node["id"] = "product"
            node["outputs"] = [["product", *node["outputs"][0][1:]]]
        node["outputs"] = [[name, dtype, [3 * dim for dim in dims]] for name, dtype, dims in node["outputs"]]
    programs[2] = renamed
    # Program 0 shrinks: the fresh kernel writes the same output set from another body.
    shrunk = {**programs[0], "nodes": [dict(node) for node in programs[0]["nodes"]]}
    for node in shrunk["nodes"]:
        node["outputs"] = [[name, dtype, [dim // 2 for dim in dims]] for name, dtype, dims in node["outputs"]]
    programs[0] = shrunk
    stale = replace(
        document, programs=programs, kernels=[replace(k, origins=("product",) if k.traced == 2 else k.origins) for k in document.kernels]
    )

    fresh, report = restamp(stale)
    gone = [kernel for kernel in document.kernels if kernel.traced == 2]
    moved = [kernel for kernel in document.kernels if kernel.traced == 0]
    assert len(report.dropped_kernels) == 1 and gone[0].name in report.dropped_kernels[0]
    assert len(report.rekeyed) == 1 and moved[0].name in report.rekeyed[0]
    # The program keeps a target: the kernel its fresh lowering writes, with no row.
    (added,) = [kernel for kernel in fresh.kernels if kernel.ref not in {stored.ref for stored in document.kernels}]
    assert added.traced == 2 and report.added == [f"{added.name}: program 2 writes it"]
    assert len(fresh.kernels) == len(document.kernels) and not any(row.kernel == added.ref for row in fresh.rows)
    assert [row.name for row in document.rows if row.kernel == gone[0].ref] == [reason.split(":")[0] for reason in report.dropped_rows]
    demoted = [row for row in fresh.rows if not row.measured]
    assert [row.name for row in demoted] == report.demoted and len(demoted) == sum(row.kernel == moved[0].ref for row in document.rows)
    assert all(row.knobs for row in demoted), "a demoted row keeps its schedule"
    assert fresh.kernel(moved[0].ref).exact_identity != moved[0].exact_identity, (
        "the re-keyed kernel keeps its ref and takes the fresh body"
    )
    again, report2 = restamp(fresh)
    assert again == fresh and not report2.changed, "a restamped file is current"
    fresh.dump(tmp_path / "golden.json", repository=True)


_TWO_OUTPUTS = """
import torch, torch.nn as nn
class Two(nn.Module):
    def forward(self, a, b):
        return a * 2, b + 1
m = Two()
m(torch.randn(64), torch.randn(32))
"""


def test_restamp_keeps_a_program_whose_kernels_the_fresh_lowering_merges() -> None:
    """Two stored targets of one program that the fresh lowering writes as one kernel (two values no path joins, as
    the Qwen3.6 carry twins' two scatters) are that kernel, re-keyed: the file keeps it as the program's target under
    the first's ref, with the outputs it computes as its origins, and both targets' rows as proposals on it. A program
    the file holds no kernel of takes the kernels its fresh lowering writes, with no row. Either way every stored
    program keeps a kernel, so a record has a target to measure and the fresh-lowering test a node to hold."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.golden.format import Measurements, Row
    from tests.compiler.helpers import inventory_document

    graph, _, _ = graph_from_code(_TWO_OUTPUTS)
    document = inventory_document(graph)
    (merged,) = document.kernels
    split = []
    for output in graph.outputs:
        alone = graph.copy()
        alone.outputs = [output]
        (kernel,) = inventory_document(alone).kernels
        split.append(replace(kernel, ref=None))
    rows = [
        Row(name=f"{kernel.name}.{tile}", kernel=ref, knobs={"TILE": tile}, measurements=Measurements(emmy_us=1.0))
        for ref, kernel in enumerate(split)
        for tile in ("f2", "f4")
    ]
    stale = replace(document, kernels=split, rows=rows)

    fresh, report = restamp(stale, traced=0)
    (target,) = fresh.targets()
    assert target.exact_identity == merged.exact_identity and target.origins == merged.origins
    assert len(report.rekeyed) == 2 and not report.added, "\n".join(report.lines())
    assert {row.kernel for row in fresh.rows} == {target.ref} and not any(row.measured for row in fresh.rows)
    assert sorted(row.knobs["TILE"] for row in fresh.rows) == ["f2", "f4"], "one proposal per schedule"
    again, report = restamp(fresh, traced=0)
    assert again == fresh and not report.changed, "\n".join(report.lines())

    fresh, report = restamp(replace(document, kernels=[], rows=[]), traced=0)
    (target,) = fresh.targets()
    assert target.exact_identity == merged.exact_identity and target.origins == merged.origins and not fresh.rows
    assert report.added == [f"{merged.name}: program 0 writes it"]


def test_dropping_a_program_takes_what_only_it_reaches(tmp_path) -> None:
    """A dropped program takes its target, the pieces the file's decisions reach from it, those decisions and their
    rows, and nothing else: every other target still names its own program, one index up where it stood after the
    dropped one. A piece another kernel's decision reaches too stays with its rows."""
    from emmy.compiler.pipeline.search.db import RoutingRow

    before = GoldenFile.load(_RECORDS_DIR / "v100_sm70.json")
    document = GoldenFile.load(_RECORDS_DIR / "v100_sm70.json")
    target = next(kernel for kernel in before.kernels if kernel.traced == 8)
    mine = set(before.kernel_set(target.ref))
    assert len(mine) == 3, "the program's target and the two pieces of its split"

    document.drop_program(8)
    assert len(document.programs) == len(before.programs) - 1
    assert [kernel.ref for kernel in document.kernels] == [kernel.ref for kernel in before.kernels if kernel.ref not in mine]
    assert document.routing == [route for route in before.routing if route.parent not in mine]
    assert document.rows == [row for row in before.rows if row.kernel not in mine]
    for kernel in document.targets():
        stored = before.kernel(kernel.ref)
        assert document.programs[kernel.traced] == before.programs[stored.traced]
        assert replace(kernel, traced=stored.traced) == stored
    document.dump(tmp_path / "golden.json", repository=True)

    shared = GoldenFile.load(_RECORDS_DIR / "v100_sm70.json")
    piece = next(ref for ref in shared.kernel_set(target.ref) if ref != target.ref)
    other = next(kernel for kernel in shared.kernels if kernel.traced == 0)
    shared.add_routing(RoutingRow(other.ref, {"PLACE": "cut"}, (piece,)))
    shared.drop_program(8)
    assert {kernel.ref for kernel in before.kernels} - {kernel.ref for kernel in shared.kernels} == mine - {piece}
    assert [row for row in shared.rows if row.kernel == piece] == [row for row in before.rows if row.kernel == piece]
    shared.dump(tmp_path / "shared.json", repository=True)


@pytest.mark.usefixtures("room_for_workers")
def test_a_files_identities_are_the_same_on_forked_workers(monkeypatch) -> None:
    """A loaded file's kernel identities are computed on ``EMMY_WORKERS`` forked processes and kept on the kernels:
    the same identities one process computes, under the same refs."""
    path = _RECORDS_DIR / "rtx4080_sm89.json"
    monkeypatch.setenv("EMMY_WORKERS", "1")
    serial = GoldenFile.load(path).identities()
    monkeypatch.setenv("EMMY_WORKERS", "3")
    document = GoldenFile.load(path)
    assert len(serial) > 1
    assert document.identities() == serial
    assert all(kernel.__dict__["exact_identity"] == serial[kernel.ref] for kernel in document.kernels)


@pytest.mark.usefixtures("room_for_workers")
def test_a_record_stores_the_same_kernels_on_forked_workers(monkeypatch) -> None:
    """``add_kernel`` finds a stored kernel through the file's identities, computed once on ``EMMY_WORKERS`` forked
    processes: a kernel the file stores, added again from its wire alone, is the stored one under its ref; a kernel
    the file no longer stores takes a new ref; the same at one worker and at several."""
    from emmy.compiler.pipeline.search.golden.format import Kernel

    def added(workers):
        monkeypatch.setenv("EMMY_WORKERS", str(workers))
        document = GoldenFile.load(_RECORDS_DIR / "rtx4080_sm89.json")
        stored, gone = document.kernels[1:], document.kernels[0]
        document.kernels[:] = stored
        again = [document.add_kernel(Kernel(loop_ir=kernel.loop_ir, formed=kernel.formed)) for kernel in (*stored[::-1], gone)]
        return [kernel.ref for kernel in stored], [kernel.ref for kernel in again], document.identities()

    serial = added(1)
    stored, again, identities = serial
    assert again[:-1] == stored[::-1], "every stored kernel is found under its own ref"
    assert again[-1] not in stored and identities[again[-1]] not in {identities[ref] for ref in stored}
    assert added(3) == serial
