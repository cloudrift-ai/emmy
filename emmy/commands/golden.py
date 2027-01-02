"""``emmy golden {list,check,restamp}`` — a golden's measured rows, and a golden against the fresh lowering of its
own programs.

``list`` prints every measured row — its time, the reference the bench took beside it, the whole row's time beside
``torch.compile`` where a record run timed it, the schedules tried and the note — sortable and filterable, and as
JSON; it reads the file and judges nothing.

``check`` says what a restamp would change: a kernel the fresh lowering keys differently, a decision it no longer
takes the same way, a row whose measurement is of a kernel the compiler no longer builds. ``restamp`` writes that
rewrite (``search/golden/restamp.py`` decides what each row keeps). Both default to every repository golden; the
``refresh-golden`` skill is the flow around them, including what needs a card. ``realize`` compiles every row of the
files it is given that has a schedule under it, the file as the compile's golden evidence, and names the rows the
compiler no longer realizes (``search/golden/realize.py``); ``--drop`` writes the file back without those rows. All
three are GPU-free.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_SHOWN = 12


def register_golden_command(subparsers) -> None:
    parser = subparsers.add_parser("golden", help="Check repository goldens against a fresh lowering, or restamp them onto it")
    sub = parser.add_subparsers(dest="golden_target", required=True)

    pl = sub.add_parser(
        "list",
        help="List measured rows with their time beside torch.compile, slowest relative to it first",
    )
    pl.add_argument("paths", nargs="*", help="Golden files, or directories searched for them. Default: every repository golden.")
    pl.add_argument("--gpu", help="Keep the rows timed on a card whose name contains this.")
    pl.add_argument("--kernel", help="Keep the rows whose name or kernel contains this.")
    pl.add_argument("--behind", action="store_true", help="Keep the rows slower than torch.compile.")
    pl.add_argument(
        "--missing",
        action="store_true",
        help="List what a record run on the file's card must measure instead: each proposal row (no Emmy time) and each "
        "target with no torch.compile time, named by the realization to run.",
    )
    pl.add_argument("--json", dest="json_out", metavar="PATH", help="Write the listed rows as JSON to PATH ('-' for stdout).")
    pl.set_defaults(func=handle_golden_list)

    pc = sub.add_parser("check", help="Say what a restamp onto the fresh lowering of the golden's own programs would change")
    pc.add_argument("paths", nargs="*", help="Golden files to check. Default: every repository golden.")
    check_arguments(pc)
    pc.set_defaults(func=handle_golden_check)

    pr = sub.add_parser(
        "restamp",
        help="Rewrite a golden onto the fresh lowering: kernels take the fresh body, decisions are taken "
        "again, a row whose kernel's body changed keeps its schedule and loses its measurement (a proposal)",
    )
    pr.add_argument("paths", nargs="*", help="Golden files to restamp. Default: every repository golden.")
    baseline_arguments(pr)
    pr.set_defaults(func=handle_golden_restamp)

    pz = sub.add_parser(
        "realize",
        help="Compile every row that has a schedule under it, the file as the compile's golden evidence, and say which "
        "rows the compiler no longer realizes",
    )
    pz.add_argument("paths", nargs="+", help="Golden files, or directories searched for them.")
    pz.add_argument("--jobs", type=int, help="Worker processes compiling rows side by side (default: EMMY_WORKERS, one per core).")
    pz.add_argument("--drop", action="store_true", help="Write each file back without the rows the compiler no longer realizes.")
    pz.add_argument(
        "--ptx",
        metavar="DIR",
        help="Write the PTX of every row that realizes under DIR, a folder per file and a file per row: the baseline "
        "`golden restamp --ptx-baseline DIR` compares a later compile with.",
    )
    pz.add_argument(
        "--json",
        dest="json_out",
        metavar="PATH",
        help="Write each file's report — its rows, and the ones that do not realize with the reason — as JSON to PATH ('-' for stdout).",
    )
    pz.set_defaults(func=handle_golden_realize)


def baseline_arguments(parser) -> None:
    parser.add_argument(
        "--ptx-baseline",
        metavar="DIR",
        help="Decide every time by the code: a row keeps its measurement when its kernel does the work of the PTX "
        "`realize --ptx DIR` wrote for it, re-keyed or not, and loses it otherwise. A schedule key follows the site it named "
        "there, where this compiler's place of the same name computes something else. Write the baseline with the "
        "compiler the rows were measured under: it holds the kernels that were timed.",
    )
    parser.add_argument(
        "--jobs", type=int, help="Worker processes: the programs of a file, then the rows of --ptx-baseline (default: EMMY_WORKERS)."
    )


def check_arguments(parser) -> None:
    baseline_arguments(parser)
    parser.add_argument(
        "--json",
        dest="json_out",
        metavar="PATH",
        help="Write what a restamp of each file would leave, counted (kernels, measured rows kept, demoted and dropped by "
        "reason, decisions, groups that hold a measurement), and its report, as JSON to PATH ('-' for stdout).",
    )


def _restamped(path: Path, document, args) -> tuple:
    """The restamp of ``document``, the file at ``path``, its report, and why each row that lost its time to the code did
    (``--ptx-baseline``)."""
    from emmy import config  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden import restamp  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.realize import baseline_sites  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.restamp import carried  # noqa: PLC0415

    jobs = getattr(args, "jobs", None)
    baseline = getattr(args, "ptx_baseline", None)
    sites = {} if baseline is None else baseline_sites(Path(baseline), path)
    fresh, report = restamp(document, jobs=config.workers() if jobs is None else jobs, sites=sites)
    if baseline is None:
        return fresh, report, {}
    fresh, lost = carried(path, document, fresh, report, Path(baseline), jobs=jobs)
    return fresh, report, lost


def _goldens(paths: list[str]) -> list[Path]:
    from emmy.compiler.pipeline.search.golden import repository_golden_paths  # noqa: PLC0415

    if paths:
        found = [Path(path).expanduser() for path in paths]
        return [golden for path in found for golden in (sorted(path.rglob("*.json")) if path.is_dir() else [path])]
    with repository_golden_paths() as repository:
        return list(repository)


def handle_golden_check(args) -> None:
    from emmy.compiler.pipeline.search.golden import GoldenFile  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.restamp import tally  # noqa: PLC0415

    failed, wire = False, []
    for path in _goldens(args.paths):
        document = GoldenFile.load(path)
        fresh, report, lost = _restamped(path, document, args)
        lines = report.lines()
        counts = tally(document, fresh, report, lost)
        named = [{"row": fresh.rows[index].name, "reason": reason} for index, reason in lost.items()]
        wire.append({"file": str(path), "gpu_name": document.gpu_name, "counts": counts, "lost": named, "report": lines})
        if alone := counts["kernels no program leads to"]:
            on_them = counts["decisions on them"], counts["measured rows on them"]
            logger.warning("%s: no program of the file leads to %d kernels, with %d decisions and %d measured rows", path, alone, *on_them)
        # A re-keyed kernel can keep its body: the fresh lowering's kernel is then not the one its stored definition
        # lifts to, which no file edit expresses, so the report decides as well as the file.
        if fresh == document and not report.changed:
            logger.info("%s: current (%d kernels)", path, len(document.kernels))
            continue
        failed = True
        logger.error("%s: not the fresh lowering", path)
        for line in lines[:_SHOWN]:
            logger.error("  %s", line)
        if len(lines) > _SHOWN:
            logger.error("  ... and %d more", len(lines) - _SHOWN)
        for what, count in counts.items():
            logger.error("  %6d %s", count, what)
    if getattr(args, "json_out", None):
        text = json.dumps(wire, indent=2)
        print(text) if args.json_out == "-" else Path(args.json_out).write_text(text + "\n")
    if failed:
        sys.exit(1)


def handle_golden_restamp(args) -> None:
    from emmy.compiler.pipeline.search.golden import GoldenFile  # noqa: PLC0415

    failed = False
    for path in _goldens(args.paths):
        document = GoldenFile.load(path)
        fresh, report, lost = _restamped(path, document, args)
        for refused in report.refused:
            logger.error("%s: kept as stored, the compiler refuses %s", path, refused)
        failed |= bool(report.refused)
        if fresh == document:
            logger.info("%s: already the fresh lowering (%d kernels)", path, len(document.kernels))
            continue
        for line in report.lines():
            logger.info("%s: %s", path, line)
        if document.rows and not fresh.rows:
            logger.error("%s: no row survives the fresh lowering; delete the file or re-record it on its card", path)
            failed = True
            continue
        if getattr(args, "ptx_baseline", None) is not None:
            kept = sum(row.measured for row in fresh.rows)
            logger.info("%s: %d rows keep a measurement, %d lost theirs", path, kept, len(lost))
            for index, reason in lost.items():
                logger.info("%s: %s lost its time: %s", path, fresh.rows[index].name, reason)
        fresh.dump(path, overwrite=True)
    if failed:
        sys.exit(1)


def handle_golden_realize(args) -> None:
    from emmy.compiler.pipeline.search.golden.realize import realize  # noqa: PLC0415

    reports = realize(_goldens(args.paths), jobs=args.jobs, drop=args.drop, ptx=Path(args.ptx) if getattr(args, "ptx", None) else None)
    for report in reports:
        if not report.failed:
            continue
        verdict = "do not realize and were dropped" if args.drop else "do not realize"
        logger.error("%s: %d of %d rows %s", report.file, len(report.failed), report.rows, verdict)
        for name, kernel, reason in report.failed[:_SHOWN]:
            logger.error("  %s (%s): %s", name, kernel, reason)
        if len(report.failed) > _SHOWN:
            logger.error("  ... and %d more", len(report.failed) - _SHOWN)
    if args.json_out:
        text = json.dumps([report.wire() for report in reports], indent=2)
        print(text) if args.json_out == "-" else Path(args.json_out).write_text(text + "\n")
    if not args.drop and any(report.failed for report in reports):
        sys.exit(1)


def listing(path: Path, document) -> list[dict]:
    """One entry per measured row of ``document`` and card it was timed on: the row's own measurement (its kernel's
    time, the reference beside it, the schedules tried) and, where a record run timed the whole row on that card,
    the row's time beside ``torch.compile`` and eager (``vs_tcompile`` the ratio) and its mark where the run did not
    pass the strict check (``beyond_strict``). A proposal is not listed."""
    out = []
    for row in document.rows:
        measured = row.measurements
        cards = dict(row.latency or {})
        if measured is not None:
            cards.setdefault(document.gpu_name or "", None)
        for card, latency in cards.items():
            whole = latency.emmy_us if latency is not None else None
            tcompile = latency.tcompile_us if latency is not None else None
            out.append(
                {
                    "file": str(path),
                    "card": card,
                    "row": row.name,
                    "kernel": row.kernel,
                    "pins": row.pins,
                    "knobs": row.knobs,
                    "emmy_us": measured.emmy_us if measured is not None else None,
                    "reference_us": measured.reference_us if measured is not None else None,
                    "reference_backend": measured.reference_backend if measured is not None else None,
                    "tried": measured.tried if measured is not None else None,
                    "whole_us": whole,
                    "tcompile_us": tcompile,
                    "eager_us": latency.eager_us if latency is not None else None,
                    "vs_tcompile": whole / tcompile if whole and tcompile else None,
                    "beyond_strict": latency.beyond_strict if latency is not None else None,
                    "note": row.note,
                }
            )
    return out


def missing(path: Path, document) -> list[dict]:
    """What a record run on the file's card must measure: each proposal (``emmy``: a row with a schedule and no
    measurement — ``piece`` when its kernel is a cut piece, which replays under its route), then each target and input
    regime with no ``torch.compile`` time on any of its rows (``tcompile``: named by the row ``run --golden PATH`` benches
    it as — its slowest measured kernel's row, since a record replays the named row's knobs on every kernel and a small
    piece's knobs leave the big one with no measured candidate). A target with a proposal is measured by the proposal's record,
    which times ``torch.compile`` too, so it is not listed twice. A regime is the one the pins spell
    (:func:`~emmy.compiler.pipeline.search.space.regime_pins`): a record's rows spell every precision gate, its seed row
    the ``FAST_MATH`` umbrella alone, and both are one regime."""
    from emmy.compiler.pipeline.search.space import regime_pins  # noqa: PLC0415

    targets = {kernel.ref for kernel in document.targets()}
    groups: dict[tuple, list] = {}
    for (root, pins, sizes), rows in document.target_rows().items():
        groups.setdefault((root, tuple(sorted(regime_pins(dict(pins)).items())), sizes), []).extend(rows)

    def entry(row, what: str) -> dict:
        return {
            "file": str(path),
            "gpu": document.gpu_name,
            "row": row.name,
            "kernel": row.kernel,
            "pins": row.pins,
            "knobs": row.knobs,
            "missing": what,
            "piece": row.kernel not in targets,
        }

    out, timed = [], []
    for rows in groups.values():
        proposals = [row for row in rows if row.measurements is None and not row.latency]
        out.extend(entry(row, "emmy") for row in proposals)
        if not proposals and not any(latency.tcompile_us for row in rows for latency in (row.latency or {}).values()):
            measured = [row for row in rows if row.measurements is not None]
            named = (
                max(measured, key=lambda row: (row.measurements.emmy_us, row.name))
                if measured
                else min(rows, key=lambda row: (len(row.name), row.name))
            )
            timed.append(entry(named, "tcompile"))
    return out + timed


def _us(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def handle_golden_list(args) -> None:
    from emmy.commands.table import Col, render_table  # noqa: PLC0415
    from emmy.compiler.backend.correctness import spell_beyond_strict  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden import GoldenFile  # noqa: PLC0415

    if args.missing:
        entries = [entry for path in _goldens(args.paths) for entry in missing(path, GoldenFile.load(path))]
        entries = [
            entry
            for entry in entries
            if (not args.gpu or args.gpu in (entry["gpu"] or "")) and (not args.kernel or args.kernel in entry["row"])
        ]
        if args.json_out:
            text = json.dumps(entries, indent=2)
            print(text) if args.json_out == "-" else Path(args.json_out).write_text(text + "\n")
            return
        for entry in entries:
            print(f"{Path(entry['file']).stem}  {entry['gpu']}  {entry['missing']:8s}  {entry['row']}")
        print(f"{len(entries)} measurement(s) missing")
        return
    entries = []
    for path in _goldens(args.paths):
        document = GoldenFile.load(path)
        entries.extend(
            entry
            for entry in listing(path, document)
            if (not args.gpu or args.gpu in entry["card"])
            and (not args.kernel or args.kernel in entry["row"] or args.kernel in document.kernels[entry["kernel"]].name)
            and (not args.behind or (entry["vs_tcompile"] or 0) > 1)
        )
    entries.sort(key=lambda entry: (-(entry["vs_tcompile"] or 0), -(entry["emmy_us"] or entry["whole_us"] or 0)))
    if args.json_out == "-":
        print(json.dumps(entries, indent=2))
        return
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(entries, indent=2) + "\n")
    columns = [
        Col("file"),
        Col("card"),
        Col("row"),
        *(Col(name, "r") for name in ("emmy_us", "ref_us", "tried", "whole_us", "tcompile_us", "x_tc")),
    ]
    columns += [Col("beyond strict"), Col("note")]
    rows = [
        [
            Path(entry["file"]).stem,
            entry["card"],
            entry["row"],
            _us(entry["emmy_us"]),
            _us(entry["reference_us"]),
            str(entry["tried"] or "-"),
            _us(entry["whole_us"]),
            _us(entry["tcompile_us"]),
            "-" if entry["vs_tcompile"] is None else f"{entry['vs_tcompile']:.2f}x",
            spell_beyond_strict(entry["beyond_strict"]) if entry["beyond_strict"] else "",
            entry["note"] or "",
        ]
        for entry in entries
    ]
    for line in render_table(columns, rows, rule=True):
        print(line)
    print(f"{len(entries)} row(s)")
