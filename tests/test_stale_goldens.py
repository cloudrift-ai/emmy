"""The list of tests that wait for the stored goldens (``stale_goldens.py``) names tests that exist, so a renamed or a
deleted test cannot leave a name behind that holds nothing."""

import subprocess
import sys

from tests import stale_goldens


def test_every_listed_name_is_a_test(project_root) -> None:
    """Read off a collection of the listed files alone, which is what the root ``conftest.py`` matches names against."""
    files = sorted({name.partition("::")[0] for name in (*stale_goldens.FUNCTIONS, *stale_goldens.NODE_IDS)})
    if not files:
        return
    collect = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *files]
    listed = subprocess.run(collect, capture_output=True, text=True, cwd=project_root)
    assert listed.returncode == 0, listed.stdout[-2000:] + listed.stderr[-2000:]
    nodes = set(listed.stdout.splitlines())
    assert sorted(set(stale_goldens.NODE_IDS) - nodes) == []
    assert sorted(set(stale_goldens.FUNCTIONS) - {node.partition("[")[0] for node in nodes}) == []
