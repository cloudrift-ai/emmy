"""The tests that wait for the stored golden and candidate files, held as expected failures.

A stack of PRs in flight re-keys kernels, and the files are restamped, recorded and the priors refit once, in its last
PR. Until then a test that holds one of those files to the compiler says nothing about the compiler. ``FUNCTIONS``
names such a test by its function: every node of it is an expected failure that does not run, since the files are
still fresh where no PR has re-keyed them yet.

Only a test of a stored golden or candidate file is listed. A test that reads no such file, one of the realization
corpus included, is never listed to make it green, and no stored file or expectation is changed for it. The last PR of
the stack restamps the files and empties the list. ``tests/test_stale_goldens.py`` holds every name here to a test that
exists.
"""

_SEARCH = "tests/compiler/pipeline/search"

#: A test function (``path::name``) to what it holds a stored file to.
FUNCTIONS = {
    f"{_SEARCH}/test_golden.py::test_every_program_has_evidence_for_its_default": "the evidence for its default",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_priors_reproduce_the_goldens": "the priors",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy": "the priors",
}
