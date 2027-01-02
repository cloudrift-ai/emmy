"""Golden rows as tune DB rows — what a compile imports before it picks.

A golden file is the DB's shape, so the import goes row for row: every kernel a ``kernel`` row, every decision a
``routing`` row — and a ``taken`` row under the card, regime and sizes of each row of the file below it — every
measured row a ``perf`` row under the card and regime it was measured in. The import computes two things. A file
names a kernel by a local ``ref``, the DB by the exact identity of its Loop IR (``GoldenFile.identities``). And a
file's decision may name its cuts as an earlier compiler spelled them, while a fork names a cut by the key of the
value it cuts at, so the import names each decision from the pieces it minted (:func:`arms_by_key`). The greedy then
has one read (``policy.greedy``): a kernel's measured schedule rows, and the kernel-set decisions stored on it
priced from the pieces' own rows.

:func:`evidence_db` is the compile's seam: the golden files in scope (``repository.documents_for_card``) are imported
once per scope digest and regime into the tune DB the compile reads — a re-recorded file changes the digest, and
what the earlier scope imported is let go first — or into a fresh in-memory instance when the compile has no DB.
Only the rows of the live precision regime are evidence there (:func:`regime_live`). :func:`import_file` is
``emmy db import``'s: every row under its own regime's context, and the constant inputs each target's program binds
(:func:`import_constants`), which the placement export reads back without the file.

This module is the one reader of a golden-shaped file's rows as evidence. Whatever asks what was measured — a pick,
a serving pack's key, the candidate build, the export — asks the DB instance the file was imported into.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from emmy import config
from emmy.compiler.context import Context
from emmy.compiler.pipeline.knob import KnobType, family_of, registry
from emmy.compiler.pipeline.search.db import RoutingRow, SearchDB, knobs_json, row_text
from emmy.compiler.wire import symbolic_vars

from .format import GoldenFile, Row
from .repository import documents_for_card, scope_digest, scope_explicit

logger = logging.getLogger("emmy.compiler.pipeline")


def regime_live(pins: dict, ctx: Context | None = None) -> bool:
    """Whether a row's input-pin regime IS the live one — exact per pin: the regime knobs (``space.REGIME_KNOBS``) as
    the row's pins spell them against the live regime (``space.regime_pins``, both sides — a knob the row omits reads as
    the recorded regime says), any other BOOL pin against its live pin (off when unset), anything else against the raw
    env string. Strict both ways: a row measured under ``FAST_MATH`` is no evidence for a standard deploy, and a
    standard row none under a live precision pin. With ``ctx`` the regime is the one that context was made under, which
    is where the row's evidence is filed and looked up."""
    from emmy.compiler.pipeline.search.space import COLD_CACHE, REGIME_KNOBS, regime_pins  # noqa: PLC0415

    live = regime_pins() if ctx is None else {**ctx.precision_pins(), COLD_CACHE.name: ctx.cold_cache}
    if regime_pins(pins) != live:
        return False
    regime = {knob.name for knob in REGIME_KNOBS}
    knobs = registry()
    for name, value in pins.items():
        if str(name) in regime or family_of(str(name)) == "PLACE":
            continue
        kn = knobs.get(str(name))
        raw = kn.raw() if kn is not None else config.knob_raw(str(name))
        if kn is not None and kn.type is KnobType.BOOL:
            if bool(value) != (kn.parse(raw) if raw is not None else False):
                return False
        elif (raw or "") != str(value):
            return False
    return True


def regime_context(document: GoldenFile, pins: dict) -> Context:
    """The context a row measured under ``pins`` on ``document``'s card is filed under: the card, and the regime the
    pins spell."""
    return Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name or None, precision=pins)


def arms_by_key(document: GoldenFile) -> dict[tuple[int, str], dict]:
    """The arm of each decision of ``document`` whose kernels all lower, by its parent and its stored arm, as a fork on
    the parent spells it: each cut named by the key of the value the decision's pieces store
    (``_piece_arm.arm_of_pieces``), on ``EMMY_WORKERS`` forked processes. A decision whose pieces do not say which cut
    it is keeps the arm it is stored with, which no fork offers, and is counted in the log with the reason. The import
    that asks files each kernel with its key, so the keys are computed here, off the lift the identities take."""
    from emmy.compiler.pipeline.fork import forked  # noqa: PLC0415

    identity = document.identities(keys=True)
    routes = [route for route in document.routing if all(ref in identity for ref in (route.parent, *route.children))]
    out, unread = {}, Counter()
    for route, found in zip(routes, forked(_arm_by_key, range(len(routes)), config.workers(), shared=(document, routes)), strict=True):
        named = isinstance(found, dict)
        out[route.parent, row_text(route.arm)] = found if named else dict(route.arm)
        unread.update(() if named else (found,))
    if unread:
        logger.info("%d decision(s) have no name by key, and no fork reads them: %s", unread.total(), dict(unread.most_common()))
    return out


def _arm_by_key(shared: tuple[GoldenFile, list[RoutingRow]], index: int) -> dict | str:
    """The arm of one decision by key (:func:`arms_by_key`), or why it has none."""
    from emmy.compiler.pipeline.passes.tile._piece_arm import Unnamed, arm_of_pieces  # noqa: PLC0415

    document, routes = shared
    route = routes[index]
    if not any(family_of(key) == "PLACE" for key in route.arm):
        return dict(route.arm)
    try:
        return arm_of_pieces(document.kernel(route.parent).lifted, route.arm, [document.kernel(ref).lifted for ref in route.children])
    except Unnamed as why:
        return str(why)


def import_rows(
    db: SearchDB, ctx: Context, document: GoldenFile, rows: Iterable[Row], *, source: str, arms: dict[tuple[int, str], dict] | None = None
) -> int:
    """File ``document``'s kernels and decisions, and ``rows`` of it as ``perf`` rows under ``ctx``, ``source`` on
    every row. Returns the perf rows written: an unmeasured row is a proposal, not evidence. Measured or not, a
    row says its kernel is in the file under ``ctx`` at its sizes, so every decision on the way down to it
    (:meth:`GoldenFile.path_to`) is one the file took there. So is every decision whose pieces all have a time there and
    beat the whole kernel's time and that of every decision on such a way: two decisions share a piece, and the one way
    down to it names one of them. Where neither has a time, nothing says that the decision is a good one.
    ``arms`` are the decisions' arms (:func:`arms_by_key`), where the caller has them."""
    db.recall(document.kernels)
    identity = document.identities(keys=True)
    arms = arms_by_key(document) if arms is None else arms
    kernels = {kernel.ref: kernel for kernel in document.kernels if kernel.ref in identity}
    names = {ref: db.record_kernel(kernel) for ref, kernel in kernels.items()}  # the sizes the DB names otherwise

    def sizes_of(ref: int, bindings: dict) -> dict:
        return {names[ref].get(size, size): value for size, value in kernels[ref].own_sizes(bindings).items()}

    for route in document.routing:
        if (arm := arms.get((route.parent, row_text(route.arm)))) is not None:
            db.record_routing(RoutingRow(identity[route.parent], arm, tuple(identity[child] for child in route.children)), source=source)
    written, on_the_way = 0, set()
    for row in rows:
        if row.kernel not in identity:
            continue
        for route in document.path_to(row.kernel, past_targets=True):
            sizes = symbolic_vars(document.kernel(route.parent).loop_ir)
            if (arm := arms.get((route.parent, row_text(route.arm)))) is not None and sizes <= row.bindings.keys():
                bindings = sizes_of(route.parent, {var: row.bindings[var] for var in sizes})
                db.record_taken(ctx, identity[route.parent], bindings=bindings, arm=arm, source=source)
                on_the_way.add((identity[route.parent], knobs_json(bindings), row_text(arm)))
        if row.measurements is None or row.knobs is None:
            continue
        db.record_perf(
            ctx,
            identity[row.kernel],
            bindings=sizes_of(row.kernel, row.bindings),
            knobs=row.knobs,
            status="ok",
            us=row.measurements.emmy_us,
            source=source,
        )
        written += 1
    own = {(identity[route.parent], row_text(arm)) for route in document.routing if (arm := arms.get((route.parent, row_text(route.arm))))}
    at = list({knobs_json(row.bindings): row.bindings for row in rows if row.measurements is not None}.values())
    for parent in {route.parent for route in document.routing if route.parent in identity}:
        sizes = symbolic_vars(document.kernel(parent).loop_ir)
        for bindings in {knobs_json(b): b for row in at if sizes <= row.keys() for b in [{var: row[var] for var in sizes}]}.values():
            bindings = sizes_of(parent, bindings)
            priced = db.priced_arms(ctx, identity[parent], bindings=bindings, held=own)
            known = [us for arm, us in priced if (identity[parent], knobs_json(bindings), row_text(arm)) in on_the_way]
            if (whole := db.whole_time(ctx, identity[parent], bindings=bindings)) is not None:
                known.append(whole)
            for arm, us in priced:
                if known and us < min(known):
                    db.record_taken(ctx, identity[parent], bindings=bindings, arm=arm, source=source)
    return written


def import_constants(db: SearchDB, document: GoldenFile, rows: Iterable[Row], *, source: str) -> int:
    """File under ``source`` the constant inputs each target kernel's program binds (``GoldenFile.executable``: a
    weight the kernel reads is the checkpoint's, as a deploy sees it), at every set of sizes ``rows`` of ``document``
    reach the target at — a row of the target at its own sizes, a piece's row at the target's symbolic dims out of
    them, the sizes :func:`import_rows` files the row and its decisions under. The placement export reads them
    back by source, kernel and sizes (``export.placement_pools``). Returns the constants written."""
    from emmy.compiler.ir.base import ConstantOp  # noqa: PLC0415

    identity = document.identities()
    targets = {kernel.ref: kernel for kernel in document.targets() if kernel.ref in identity}
    reached: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row.kernel not in identity:
            continue
        path = document.path_to(row.kernel, past_targets=True)
        root = path[0].parent if path else row.kernel
        if root not in targets:
            continue
        sizes = symbolic_vars(targets[root].loop_ir)
        if path and not sizes <= row.bindings.keys():
            continue
        bindings = {var: row.bindings[var] for var in sizes} if path else targets[root].own_sizes(row.bindings)
        reached.setdefault((root, knobs_json(bindings)), bindings)
    written = 0
    for (ref, _sizes), bindings in reached.items():
        inputs = targets[ref].loop_ir["inputs"]
        # Two files can store one kernel under other input names; the export walks the copy the DB keeps.
        stored = db.kernel(identity[ref])
        names = dict(zip(inputs, stored.loop_ir["inputs"] if stored is not None else inputs, strict=True))
        graph = document.executable(targets[ref], bindings)
        constants = {
            names[name]: node.op.to_wire() for name, node in graph.nodes.items() if name in names and isinstance(node.op, ConstantOp)
        }
        as_stored = db.record_kernel(targets[ref])
        sizes = {as_stored.get(size, size): value for size, value in bindings.items()}
        db.record_constants(source, identity[ref], bindings=sizes, constants=constants)
        written += len(constants)
    return written


def file_source(kind: str, path: Path | str) -> str:
    """The ``source`` an import files a file's rows under: what kind of file it is (a ``golden`` file, a ``tune`` DB)
    and the digest of its own bytes — a re-recorded file is another source, and a dataset holds a file once."""
    return f"{kind}:{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]}"


def import_measured(db: SearchDB, document: GoldenFile, source: str) -> Counter:
    """File ``document``'s kernels, decisions and rows (:func:`import_rows`), each row under its own regime's context."""
    counts: Counter[str] = Counter(kernels=len(document.kernels), routing=len(document.routing))
    regimes = {tuple(sorted(row.pins.items())) for row in document.rows} or {()}  # a file with no row holds its kernels
    arms = arms_by_key(document)
    for regime in sorted(regimes, key=repr):
        rows = [row for row in document.rows if tuple(sorted(row.pins.items())) == regime]
        counts["perf rows"] += import_rows(db, regime_context(document, dict(regime)), document, rows, source=source, arms=arms)
    return counts


def import_file(db: SearchDB, path: Path, source: str) -> Counter:
    """Import one golden file into ``db``: every row under the context of its own regime (:func:`import_measured`),
    and the constant inputs its targets' programs bind (:func:`import_constants`), filed under ``source``
    (:func:`file_source`), which the instance then holds (``SearchDB.record_source``) whatever became of the rows. A
    source the instance already holds is skipped. Returns what was written, by kind."""
    if source in db.sources():
        logger.info("%s is already held (%s)", path.name, source)
        return Counter()
    document = GoldenFile.load(path)
    with db.transaction():
        counts = import_measured(db, document, source)
        counts["constants"] = import_constants(db, document, document.rows, source=source)
        db.record_source(source)
    logger.info("imported %s as %s: %s", path.name, source, ", ".join(f"{n} {what}" for what, n in sorted(counts.items())))
    return counts


def evidence_db(db: SearchDB | None, ctx: Context) -> SearchDB:
    """The DB a compile under ``ctx`` picks from, holding the golden rows in scope: ``db`` — a fresh in-memory
    instance when the compile has none — with the scope imported into it once per scope digest, card and regime. The
    import itself is what the instance notes (``SearchDB.record_source``), so a scope none of whose rows is evidence
    in this regime is read once too; a scope it does not hold yet lets what the earlier one imported go first."""
    gpu_name = getattr(ctx, "gpu_name", None) or ""
    documents = documents_for_card(gpu_name, tuple(ctx.compute_capability)) if gpu_name or scope_explicit() else []
    if db is None:
        db = SearchDB()
    if not documents:
        return db
    source = f"golden:{scope_digest(gpu_name)[:12]}"
    # Every worker of a parallel boot imports into one file at its first compile: the check, the forget and the
    # import are one step, or two workers collide on the rows' unique keys and a third reads a half-written scope.
    with db.exclusive():
        if source not in db.sources(ctx):
            with db.transaction():
                db.forget(ctx, "golden:")
                _import(db, ctx, documents, source)
                db.record_source(source, ctx)
    return db


def _import(db: SearchDB, ctx: Context, documents: list[GoldenFile], source: str) -> None:
    measured = wrong_regime = written = 0
    for document in documents:
        live = [row for row in document.rows if row.measured and regime_live(row.pins, ctx)]
        measured += sum(row.measured for row in document.rows)
        wrong_regime += sum(row.measured for row in document.rows) - len(live)
        written += import_rows(db, ctx, document, live, source=source)
    logger.info("golden evidence: %d perf row(s) imported into %s as %s", written, db.path or "memory", source)
    if measured and not written:
        # The deploy would fall through to the prior with the files apparently loaded: say so.
        regime = f", {wrong_regime} recorded in another measurement regime" if wrong_regime else ""
        logger.warning(
            "golden scope holds %d measured row(s) but none is evidence on this card%s — the greedy will price every fork "
            "from the prior. Check the precision and cache input pins against the rows' recorded pins.",
            measured,
            regime,
        )
