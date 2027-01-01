"""Apply the fix the corpus's staleness test detects — ``make test-corpus-regen``.

Detection lives in ``test_realization.py``; this only writes. The split is the repository's existing shape:
``ruff format --check`` detects while ``make format`` fixes.

Three refusals keep it from laundering anything. A case whose *verdict* no longer matches its filename is not restamped
— if one commit moves an identity and breaks realization, fixing the first must not let the second ride along under a
mechanical command, and a gap that closed is a file to rename, not a stamp. (The restamped case is what is judged: a
stale route spelling makes the stored half unreplayable, which says nothing about the case.) A case whose restamp drops
every row is not written: an open case does not realize without its rows either, so its verdict would not tell. And a
knob spelling the codec no longer accepts is an error, not something to canonicalize to itself.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from emmy import config
from tests.compiler.realization import helpers

#: The seconds one case may take: the slowest that ends takes about ten.
LIMIT = 300.0


def verdict(case: helpers.Case) -> str:
    """The GPU-free half of the case's outcome, as a comparable string."""
    return f"realized={helpers.realized(case) is None}"


def restamped(path: Path, write: bool) -> tuple[str, str]:
    """What became of the case at ``path``: ``current``, ``stale`` (written back where ``write``) or ``refused``, and why."""
    try:
        case = helpers.load_case(path)
        fresh = helpers.regenerate(case.document)
    except helpers.CaseError as exc:
        return "refused", str(exc)
    if fresh == case.document:
        return "current", ""
    if not fresh.rows:
        return "refused", "the restamp drops every row it has: the kernels they schedule are gone"
    expected = f"realized={case.xfail_stage != 'realized'}"
    after = verdict(helpers.Case(path=path, document=fresh, xfail_stage=case.xfail_stage))
    if after != expected:
        return "refused", f"the restamped case's verdict contradicts its filename ({after}, expected {expected})"
    if write:
        fresh.dump(path, overwrite=True)
    return "stale", ""


def _answer(path: Path, write: bool, answers) -> None:
    config.set_workers(1)
    answers.send(restamped(path, write))


def _apart(path: Path, write: bool, limit: float) -> tuple[str, str]:
    """:func:`restamped` in a process of its own, ended past ``limit`` seconds: a compile in native code answers no
    signal, and one case that does not end must not hold the others."""
    spawn = get_context("spawn")
    receiver, sender = spawn.Pipe(duplex=False)
    process = spawn.Process(target=_answer, args=(path, write, sender))
    process.start()
    sender.close()
    try:
        return receiver.recv() if receiver.poll(limit) else ("refused", f"not restamped in {limit:.0f} s")
    except EOFError:
        return "refused", "its process ended with no answer"
    finally:
        process.kill()
        process.join()


def regenerate_all(*, write: bool = True, limit: float = LIMIT) -> int:
    """Restamp every stale case, or, without ``write``, say which would be and which are refused. A case is restamped
    apart from the others and one past ``limit`` is refused, its file as it was."""
    paths = helpers.case_files()
    with ThreadPoolExecutor(config.workers()) as threads:
        found = list(threads.map(lambda path: _apart(path, write, limit), paths))
    stale = sorted(path.name for path, (outcome, _) in zip(paths, found, strict=True) if outcome == "stale")
    refused = [f"{path.name}: {why}" for path, (outcome, why) in zip(paths, found, strict=True) if outcome == "refused"]
    for message in refused:
        print(f"refused: {message}", file=sys.stderr)
    if stale:
        print(f"{'restamped' if write else 'stale'} ({len(stale)}): " + ", ".join(stale))
    elif not refused:
        print("corpus is current")
    return 1 if refused else 0


def complete_all() -> int:
    """Add a row for every kernel of a case's set that no row names, dropping the rows that name kernels the
    compiler no longer mints (``helpers.complete``), then restamp — authoring, so it runs only when asked
    (``make test-corpus-regen COMPLETE=1``)."""
    for path in helpers.case_files():
        case = helpers.load_case(path)
        before = list(case.document.rows)
        document = helpers.complete(case.document)
        if document.rows != before:
            helpers.regenerate(document).dump(path, overwrite=True)
            dropped = sum(1 for row in before if row not in document.rows)
            print(
                f"completed {path.relative_to(helpers.CASES_DIR).as_posix()}: +{len(document.rows) - len(before) + dropped} -{dropped} rows"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--complete", action="store_true", help="also add a row for every kernel a case's set leaves undescribed")
    parser.add_argument("--limit", type=float, default=LIMIT, help="seconds one case may take; one past it is refused by name")
    parser.add_argument("--check", action="store_true", help="say what a restamp would change and refuse; write nothing")
    args = parser.parse_args(argv)
    if args.complete and args.check:
        parser.error("--complete writes rows; --check writes nothing")
    if args.complete and (code := complete_all()):
        return code
    return regenerate_all(write=not args.check, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
