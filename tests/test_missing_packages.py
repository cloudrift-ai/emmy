"""The closing line that says which tests an environment cannot run for want of a package."""

from types import SimpleNamespace

import pytest

from tests.conftest import pytest_terminal_summary


def test_the_summary_counts_the_skips_of_each_module_that_is_not_installed():
    with pytest.raises(pytest.skip.Exception) as missing:
        pytest.importorskip("no_such_package.models")
    reasons = [f"Skipped: {missing.value.msg}"] * 2 + ["Skipped: CUDA not available"]
    skipped = [SimpleNamespace(longrepr=("test_x.py", 1, reason)) for reason in reasons]
    skipped += [SimpleNamespace(longrepr="Skipped: no GPU"), SimpleNamespace(longrepr=None)]
    lines = []
    reporter = SimpleNamespace(
        stats={"skipped": skipped},
        write_line=lambda line, **markup: lines.append(line),
    )
    pytest_terminal_summary(reporter)

    assert lines == ["2 skipped tests and test modules need no_such_package, which is not installed"]
