"""The tests that wait for the stored golden and candidate files, held as expected failures.

A stack of PRs in flight re-keys kernels, and the files are restamped, recorded and the priors refit once, in its last
PR. Until then a test that holds one of those files to the compiler says nothing about the compiler. ``FUNCTIONS``
names such a test by its function: every node of it is an expected failure that does not run, since the files are
still fresh where no PR has re-keyed them yet. ``NODE_IDS`` names a single node by its exact id: it runs and must
fail, so a node that comes back green fails until its id leaves the list.

Only a test of a stored golden or candidate file is listed. A test that reads no such file, one of the realization
corpus included, is never listed to make it green, and no stored file or expectation is changed for it. The last PR of
the stack restamps the files and empties both. ``tests/test_stale_goldens.py`` holds every name here to a test that
exists.
"""

_SEARCH = "tests/compiler/pipeline/search"

#: A test function (``path::name``) to what it holds a stored file to.
FUNCTIONS = {
    f"{_SEARCH}/test_golden.py::test_a_repository_golden_is_the_fresh_lowering": "the fresh lowering",
    f"{_SEARCH}/test_golden.py::test_every_kernel_forms_from_its_own_program": "its one final form",
    f"{_SEARCH}/test_golden.py::test_every_measured_row_imports": "its import",
    f"{_SEARCH}/test_golden.py::test_a_cut_piece_is_the_kernel_its_stored_definition_lifts_to": "the pieces its cuts mint",
    f"{_SEARCH}/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering": "the fresh lowering",
    f"{_SEARCH}/test_candidates.py::test_a_candidate_files_rows_are_candidates_of_its_goldens_groups": "its import",
    f"{_SEARCH}/db/test_export.py::test_a_several_seam_cut_is_walked_one_seam_at_a_time": "the pieces its cuts mint",
    f"{_SEARCH}/db/test_export.py::test_a_piece_reached_through_its_parents_pool_carries_the_next_recorded_cut": "the pieces its cuts mint",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_priors_reproduce_the_goldens": "the priors",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy": "the priors",
}

#: The fusion of loops (cloudrift-ai/emmy#1531, cloudrift-ai/emmy#1533) changed the root kernels of many traced
#: programs, and a restamp left those roots with no row. This test reads the first kernel of the RTX 5090 golden that
#: carries a state under a scoped key, and every such root was dropped.
NODE_IDS = {
    f"{_SEARCH}/test_golden.py::test_restamp_keys_a_carried_kernels_rows_against_its_serial_form": (
        "waits for the record of the roots the fusion of loops regrouped (cloudrift-ai/emmy#1531, cloudrift-ai/emmy#1533)"
    ),
}
