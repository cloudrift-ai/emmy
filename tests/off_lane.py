"""Which of the markers the default suite leaves out (``perf``, ``sweep``, ``goldens``) a run asks for."""

import re
from itertools import product

import pytest
from _pytest.mark.expression import Expression


def asked_for(config: pytest.Config, marker: str) -> bool:
    """Whether the run's ``-m`` expression asks for the tests that carry ``marker``: it takes some test because of the
    marker, which it would leave out without it. ``goldens and cuda`` asks for the goldens, ``not goldens`` and
    ``not slow`` do not."""
    text = config.getoption("-m") or ""
    others = sorted(set(re.findall(r"\w+", text)) - {marker, "and", "or", "not"})
    if marker not in re.findall(r"\w+", text):
        return False
    takes = Expression.compile(text).evaluate
    for carried in product((False, True), repeat=len(others)):
        names = {name for name, held in zip(others, carried, strict=True) if held}
        if takes(lambda name, **_: name == marker or name in names) and not takes(lambda name, **_: name in names):  # noqa: B023
            return True
    return False
