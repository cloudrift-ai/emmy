"""Apply the fix the corpus's staleness test detects — ``make test-corpus-regen``.

Detection lives in ``test_realization.py``; this only writes. The split is the repository's existing shape:
``ruff format --check`` detects while ``make format`` fixes.

Two refusals keep it from laundering anything. A case whose *verdict* no longer matches its filename is not restamped
— if one commit moves an identity and breaks realization, fixing the first must not let the second ride along under a
mechanical command, and a gap that closed is a file to rename, not a stamp. (The restamped case is what is judged: a
stale route spelling makes the stored half unreplayable, which says nothing about the case.) And a knob spelling the
codec no longer accepts is an error, not something to canonicalize to itself.
"""

from __future__ import annotations

import argparse
import sys

from tests.compiler.realization import helpers


def verdict(case: helpers.Case) -> str:
    """The GPU-free half of the case's outcome, as a comparable string."""
    return f"realized={helpers.realized(case) is None}"


def regenerate_all(*, write: bool = True) -> int:
    """Restamp every stale case, or, without ``write``, say which would be and which are refused."""
    stale: list[str] = []
    refused: list[str] = []
    for path in helpers.case_files():
        try:
            case = helpers.load_case(path)
            fresh = helpers.regenerate(case.document)
        except helpers.CaseError as exc:
            refused.append(f"{path.name}: {exc}")
            continue
        if fresh == case.document:
            continue
        expected = f"realized={case.xfail_stage != 'realized'}"
        after = verdict(helpers.Case(path=path, document=fresh, xfail_stage=case.xfail_stage))
        if after != expected:
            refused.append(f"{path.name}: the restamped case's verdict contradicts its filename ({after}, expected {expected})")
            continue
        stale.append(path.name)
        if write:
            fresh.dump(path, overwrite=True)

    for message in refused:
        print(f"refused: {message}", file=sys.stderr)
    if stale:
        print(f"{'restamped' if write else 'stale'} ({len(stale)}): " + ", ".join(sorted(stale)))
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
    parser.add_argument("--check", action="store_true", help="say what a restamp would change and refuse; write nothing")
    args = parser.parse_args(argv)
    if args.complete and args.check:
        parser.error("--complete writes rows; --check writes nothing")
    if args.complete and (code := complete_all()):
        return code
    return regenerate_all(write=not args.check)


if __name__ == "__main__":
    raise SystemExit(main())
