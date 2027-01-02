"""``make test`` routes by ``xdist_group``: the CUDA chains, and the groups that bound how many workers build a
golden's pools at once. pytest-xdist carries a test's group to its scheduler as a suffix of the node id, and a pair of
pytest and pytest-xdist that loses the suffix routes every test alone without a word."""

import pytest


@pytest.mark.xdist_group("routing")
def test_a_tests_group_reaches_the_xdist_scheduler(request) -> None:
    if not getattr(request.config.option, "loadgroup", False):
        pytest.skip("not an xdist worker under --dist=loadgroup")
    assert request.node.nodeid.endswith("@routing"), (
        "this pytest and pytest-xdist drop a test's xdist_group, so --dist=loadgroup routes every test alone: "
        "pin the pair that keeps it (pyproject.toml)"
    )
