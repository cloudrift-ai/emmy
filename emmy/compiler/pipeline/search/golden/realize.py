"""Every row of a golden file that carries a schedule, compiled under it with the file as the compile's golden
evidence — the deploy contract asked of each row. A row the compiler no longer realizes — the kernel it built is not
the row's, or a knob the row spells is not the one the kernel carries (``pins.unreproducible_pin_flag``, the gate a
bench holds a pinned row to) — is evidence no compile can take; ``emmy golden realize`` reports those rows, and with
``--drop`` writes the file back without them. A piece is rebuilt through the decisions the file records.

With a PTX directory the compile of each row also writes the code it built (:func:`ptx_path`): its instructions
without the comments, the kernel named alike in every file, under a line that says how it is launched and above one that
says what each schedule key names (``restamp.site_terms``), so a restamp can follow a key whose site moved. A row's time was
measured on that code, which is what a restamp given such a baseline decides it by (``restamp.carried``): two kernels
are one where they do the same work (:func:`work`) over the same blocks and threads (:func:`launches`)."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Container, Iterable, Iterator
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

from emmy import config
from emmy.compiler.pipeline.search.golden.format import GoldenFile, Row

logger = logging.getLogger(__name__)


@dataclass
class Realization:
    """One file's report: how many rows carry a schedule, and ``(row name, kernel ref, reason)`` for each the compile
    does not realize."""

    file: str
    gpu_name: str
    rows: int
    failed: list[tuple[str, str, str]] = field(default_factory=list)

    def wire(self) -> dict:
        failed = [{"row": name, "kernel": kernel, "reason": reason} for name, kernel, reason in self.failed]
        return {"file": self.file, "gpu_name": self.gpu_name, "rows": self.rows, "failed": failed}


def ptx_path(directory: Path, golden: Path | str, index: int) -> Path:
    """Where the PTX of row ``index`` of the file ``golden`` stands under ``directory``: a folder per file, named by
    the file's path under the working directory so that two cards' files of one name stay apart."""
    path = Path(golden).resolve()
    here = Path.cwd().resolve()
    parts = path.relative_to(here).parts if path.is_relative_to(here) else (path.name,)
    return directory / "__".join(parts).removesuffix(".json") / f"{index}.ptx"


def isolated_pins(document: GoldenFile, row: Row, program) -> dict:
    """The pins a replay of ``row`` publishes beside its regime over ``program``, its kernel alone
    (:func:`~emmy.compiler.pipeline.search.golden.restamp.isolated_program`): the kernel held whole
    (``pins.held_whole``), each weight read as the kernel reads it, and the row's schedule. The kernel is alone, so no
    other kernel or program that shares a weight has a say in its layout."""
    from emmy.compiler.pipeline.search.pins import held_whole  # noqa: PLC0415

    return {**held_whole(document, row, _tile(document, row, program)), "LAYOUT": "folded", **(row.knobs or {})}


def _tile(document: GoldenFile, row: Row, program):
    """The tile of ``row``'s kernel, which is the whole of ``program``."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415

    kernel = document.kernel(row.kernel)
    if kernel.formed:
        return kernel.op(row.bindings)
    return next(node.op.with_io(program, node) for node in program.nodes.values() if isinstance(node.op, TileOp))


def realized(document: GoldenFile, row: Row, *, ptx: Path | None = None) -> str | None:
    """Why the compile does not realize ``row`` — ``None`` when it does. The row's kernel is the whole program (its
    formed body, or its tile re-derived through the file's recorded decisions), its regime and schedule are pinned
    and the file's rows on that kernel are the golden evidence: the lowering ``compile --golden PATH --kernel K --realization ROW`` runs,
    at the file's card. A row that realizes writes its kernel's code to ``ptx`` when given, under a name that does
    not follow the kernel's identity."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.ir.cuda.ir import CudaOp, renamed  # noqa: PLC0415
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.knob import tuning_knob_items  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.repository import evidence_scope  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.restamp import isolated_program, site_terms  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import golden_regime, pinned_knobs, unreproducible_pin_flag  # noqa: PLC0415
    from emmy.compiler.wire import kernel_identity  # noqa: PLC0415

    kernel = document.kernel(row.kernel)
    # The compile is of this one kernel, and evidence joins on the kernel, so the rows of the file on it are all it reads:
    # the import of a card's whole file takes minutes, in every process.
    rows = [replace(other, latency=None) for other in document.rows if other.kernel == kernel.ref]
    evidence = replace(document, kernels=[kernel], routing=[], rows=rows)
    try:
        graph = isolated_program(document, kernel, row.bindings)
        with pinned_knobs({**golden_regime(document, [row]), **isolated_pins(document, row, graph)}), evidence_scope([evidence]):
            ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name or None)
            sites = None if ptx is None else site_terms(_tile(document, row, graph), ctx)
            result = Pipeline.build(CUDA_PASSES).run(graph, ctx=ctx, db=None)
    except Exception as exc:  # noqa: BLE001 — the reason is the product
        return " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
    built = [node.op for node in result.nodes.values() if isinstance(node.op, CudaOp)]
    mine = [op for op in built if kernel_identity(op) == kernel.exact_identity]
    if not mine:
        return "the compile builds " + (", ".join(op.kernel_name for op in built) if built else "no CUDA kernel") + " instead"
    # The gate a bench holds a pinned row to before it times it: every knob the row spells is the one the kernel carries.
    reason = unreproducible_pin_flag(dict(tuning_knob_items(row.knobs or {})), [dict(op.knobs or {}) for op in mine])
    if reason is None and ptx is not None:
        ptx.parent.mkdir(parents=True, exist_ok=True)
        sizes = {**graph.symbolic_hints(), **row.bindings}
        code = sorted({_launch(op, sizes) + _code(renamed(op.kernel_source, op.kernel_name, "kernel")) for op in mine})
        ptx.write_text("\n".join((*code, f"{_SITES} {json.dumps(sites)}\n")))
    return reason


#: What opens the line that says how a kernel is launched, ahead of its code.
_LAUNCH = "// launch"
#: What opens the line that says what each schedule key of the row's kernel names (``restamp.site_terms``), the last one.
_SITES = "// sites"


def _launch(op, sizes: dict[str, int]) -> str:
    """How ``op`` is launched at ``sizes``: its blocks, the threads of a block, the shared memory it asks for beyond what
    its code declares, and how often it runs in order. The code does not say it, and the same code over more blocks is
    another run."""
    from emmy.compiler.ir.cuda.ir import resolve_dim  # noqa: PLC0415

    def count(spec) -> str:
        try:
            return str(resolve_dim(spec, sizes))
        except KeyError:  # a size neither the row nor a hint gives
            return "*".join(str(factor) for factor in spec)

    grid, block = ("x".join(count(spec) for spec in each) for each in (op.grid, op.block))
    runs = "x".join(str(extent) for _axis, extent in op.serial) or "1"
    return f"{_LAUNCH} blocks {grid} threads {block} shared {op.smem_bytes} runs {runs}\n"


def launches(code: str) -> tuple[str, ...]:
    """The launches the text ``realized`` wrote names, one a kernel."""
    return tuple(line for line in code.splitlines() if line.startswith(_LAUNCH))


def baseline_sites(directory: Path, golden: Path | str) -> dict[int, list[dict[str, str]]]:
    """What the schedule keys named when :func:`realized` wrote the code of the file ``golden`` under ``directory``, by row."""
    last = {int(path.stem): path.read_text().splitlines()[-1] for path in ptx_path(directory, golden, 0).parent.glob("*.ptx")}
    return {index: json.loads(line.removeprefix(_SITES)) for index, line in last.items() if line.startswith(_SITES)}


def _code(source: str) -> str:
    """The instructions of the PTX text ``source``: every line that is neither blank nor a comment. The comments spell
    the Kernel IR statement each instruction came from, names included, and a re-spelled body renames those without
    moving an instruction."""
    return "\n".join(line for line in source.splitlines() if line.strip() and not line.lstrip().startswith("//"))


#: Whole-number arithmetic and copies of a register: how a place is computed, spelled anew by any change to a
#: coordinate. Every other instruction is work.
_PLACES = re.compile(r"(mov|add|addc|sub|subc|mul|mad|div|rem|abs|neg|min|max|shl|shr|shf|and|or|xor|not|bf[a-z]|selp|setp|set|cvt)\.")
_FLOAT = re.compile(r"\.b?f(16|32|64)|\.e4m3|\.e5m2")
#: What code does not move across: a jump, and a wait for other threads.
_TURNS = re.compile(r"(bra|brx|call|ret|bar|barrier|fence|griddepcontrol|mbarrier|wgmma\.\w+group)\b")
_COUNTED = re.compile(r"(?:@\S+\s+)?(setp\.\w+)\.[su]\d+ .*, (-?\d+);")
_REGISTER = re.compile(r"%[a-z]+\d+")
_INSTRUCTION = re.compile(r"(@\S+\s+)?([a-z_][\w.:]*)")


def _read(code: str) -> list[str]:
    """The lines of ``code`` without the arithmetic whose result nothing reads, which the assembler drops too."""
    lines = [line for line in map(str.strip, code.splitlines()) if line]
    while True:
        held: list[tuple[str, set[str], set[str]]] = []  # each line, the registers it only sets, and those it reads
        for line in lines:
            found = _INSTRUCTION.match(line)
            sets, _, reads = line[found.end() :].partition(",") if found else ("", "", line)
            if not found or not (_PLACES.match(found[2]) or _FLOAT.search(found[2])) or found[2].startswith(("ld", "st", "atom", "cp")):
                sets, reads = "", line
            held.append((line, {*_REGISTER.findall(sets)}, {*_REGISTER.findall(reads), *_REGISTER.findall((found and found[1]) or "")}))
        read = Counter(name for _line, _sets, reads in held for name in reads)
        kept = [line for line, sets, _reads in held if not sets or any(read[name] for name in sets)]
        if len(kept) == len(lines):
            return kept
        lines = kept


def _looped(lines: list[str]) -> set[int]:
    """The positions of ``lines`` a loop runs again: those between a label and a later jump to it."""
    labels = {line[:-1]: at for at, line in enumerate(lines) if line.endswith(":")}
    jumps = ((labels.get(line.rstrip(";").split()[-1]), at) for at, line in enumerate(lines) if " bra" in f" {line}")
    return {at for start, end in jumps if start is not None and start < end for at in range(start, end)}


def work(code: str) -> tuple[str, ...]:
    """What the PTX ``code`` does: its memory accesses, float operations and waits, the bound each loop is tested at and
    the shared memory it takes, with no register, no buffer, no whole-number arithmetic and nothing whose result is
    never read. The labels and jumps stand
    in order, and what runs between two of them, which no other order changes, is sorted. Two kernels of one work take
    one time: they run the same loops over the same work and differ in how a place is computed, in the order of their
    buffers or in the sides of a sum. A value computed once a row in one of them and once a cell in the other is
    float operations inside another loop, so another work. Outside every loop a product and its sum are the same work fused
    or apart: one instruction a thread."""
    out, straight = [], []

    def turn(jump: str) -> None:
        out.extend((*sorted(straight), jump))
        straight.clear()

    lines = _read(code)
    looped = _looped(lines)
    for at, line in enumerate(lines):
        if not line or line.startswith("//") or "ld.param" in line:
            continue
        if line.endswith(":"):
            turn("label")
        elif line.startswith((".shared", ".local")):
            straight.append(re.sub(r"\S+\[", "[", line))
        elif counted := _COUNTED.fullmatch(line):
            straight.append(" ".join(counted.groups()))
        elif (found := _INSTRUCTION.match(line)) and (
            not _PLACES.match(found[2]) or (_FLOAT.search(found[2]) and not found[2].startswith("mov"))
        ):
            name = ("if " if found[1] else "") + found[2]
            if _TURNS.match(found[2]):
                turn(name)
            elif found[2].startswith("fma.") and at not in looped:
                straight.extend(name.replace("fma.", f"{half}.") for half in ("mul", "add"))
            else:
                straight.append(name)
    return (*out, *sorted(straight))


_DOCUMENTS: dict[str, GoldenFile] = {}  # the files this process has loaded, by path


def _realize_task(task: tuple[str, int, Path | None]) -> str | None:
    path, index, ptx = task
    if path not in _DOCUMENTS:
        _DOCUMENTS[path] = GoldenFile.load(path)
    document = _DOCUMENTS[path]
    return realized(document, document.rows[index], ptx=ptx)


def realize(
    paths: Iterable[Path], *, jobs: int | None = None, drop: bool = False, ptx: Path | None = None, only: Container[int] | None = None
) -> list[Realization]:
    """The report of every file in ``paths``: each row with a schedule compiled under it, ``jobs`` rows side by side
    on spawned worker processes (``EMMY_WORKERS`` by default; ``1`` runs them in this process), each process loading
    a file once. With ``drop``, a file is written back without the rows the compile does not realize; its kernels and
    decisions stay. With ``ptx``, every row that realizes writes its code under that directory (:func:`ptx_path`). With
    ``only``, the rows at those positions alone."""
    jobs = config.workers() if jobs is None else jobs
    files: list[tuple[Realization, GoldenFile, list[int]]] = []
    tasks: list[tuple[str, int, Path | None]] = []
    for path in paths:
        document = _DOCUMENTS[str(path)] = GoldenFile.load(path)
        indices = [index for index, row in enumerate(document.rows) if row.knobs is not None and (only is None or index in only)]
        files.append((Realization(str(path), document.gpu_name or "", len(indices)), document, indices))
        tasks.extend((str(path), index, ptx and ptx_path(ptx, path, index)) for index in indices)
    logger.info("Realizing %d rows of %d file(s), %d at a time ...", len(tasks), len(files), jobs)
    if jobs == 1 or not tasks:
        return list(_collect(files, map(_realize_task, tasks), drop))
    # A worker's caches grow with every kernel it lowers (93 GB after a few hundred rows of a candidate file), so each
    # takes a bounded share of the rows and is replaced; a process pool's executor deadlocks replacing its workers.
    with get_context("spawn").Pool(min(jobs, len(tasks)), initializer=config.set_workers, initargs=(1,), maxtasksperchild=16) as workers:
        return list(_collect(files, workers.imap(_realize_task, tasks, chunksize=4), drop))


def _collect(files: list[tuple[Realization, GoldenFile, list[int]]], reasons: Iterator[str | None], drop: bool) -> Iterator[Realization]:
    for report, document, indices in files:
        unrealized = {index: reason for index, reason in zip(indices, reasons, strict=False) if reason is not None}
        report.failed.extend(
            (document.rows[index].name, document.kernel(document.rows[index].kernel).name, reason) for index, reason in unrealized.items()
        )
        logger.info("%s: %d of %d rows realize", report.file, report.rows - len(report.failed), report.rows)
        if drop and unrealized:
            kept = [row for index, row in enumerate(document.rows) if index not in unrealized]
            replace(document, rows=kept).dump(report.file, overwrite=True)
        yield report
