"""A run that leaves a marker out does not ask for it (``off_lane.py``): the reproduction gate counts every hardware
golden's pools in a run that asks for the goldens."""

import pytest

from tests.off_lane import asked_for


@pytest.mark.parametrize(
    ("expression", "asked"),
    [
        ("", ""),
        ("goldens", "goldens"),
        ("goldens and not cuda", "goldens"),
        ("perf or goldens", "perf goldens"),
        ("not goldens", ""),
        ("not goldens and not perf", ""),
        ("sweep and not goldens", "sweep"),
        ("not (perf or sweep)", ""),
        ("goldens_of_another_card", ""),
    ],
)
def test_a_marker_is_asked_for_only_where_the_expression_takes_tests_for_it(expression: str, asked: str, monkeypatch, request) -> None:
    monkeypatch.setattr(request.config.option, "markexpr", expression)
    assert [marker for marker in ("perf", "sweep", "goldens") if asked_for(request.config, marker)] == asked.split()
