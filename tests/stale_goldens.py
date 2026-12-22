"""The tests that wait for the stored golden and candidate files, held as expected failures.

A stack of PRs in flight re-keys kernels, and the files are restamped, recorded and the priors refit once, in its last
PR. Until then a test that holds one of those files to the compiler says nothing about the compiler. ``FUNCTIONS``
names such a test by its function: every node of it is an expected failure that does not run, since the files are
still fresh where no PR has re-keyed them yet.

Only a test of a stored golden or candidate file is listed. A test that reads no such file, one of the realization
corpus included, is never listed to make it green, and no stored file or expectation is changed for it. The last PR of
the stack restamps the files and empties the list. ``tests/test_stale_goldens.py`` holds every name here to a test that
exists.

The serving lane's mixture-of-experts tests are listed for the lane's own goldens: their rows for the expert kernels
name schedule sites the kernels no longer carry, and those tests build under strict evidence, which takes no such row.
The same last PR records the lane's goldens again and takes them off.
"""

_SEARCH = "tests/compiler/pipeline/search"
_GEN = "tests/serving/generation"

#: A test function (``path::name``) to what it holds a stored file to.
FUNCTIONS = {
    f"{_SEARCH}/test_golden.py::test_a_repository_golden_is_the_fresh_lowering": "the fresh lowering",
    f"{_SEARCH}/test_golden.py::test_every_kernel_forms_from_its_own_program": "its one final form",
    f"{_SEARCH}/test_golden.py::test_every_measured_row_imports": "its import",
    f"{_SEARCH}/test_golden.py::test_every_program_has_evidence_for_its_default": "the evidence for its default",
    f"{_SEARCH}/test_golden.py::test_restamp_keys_a_carried_kernels_rows_against_its_serial_form": "a row of a kernel that carries a state",
    f"{_SEARCH}/test_golden.py::test_a_cut_piece_is_the_kernel_its_stored_definition_lifts_to": "the pieces its cuts mint",
    f"{_SEARCH}/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering": "the fresh lowering",
    f"{_SEARCH}/test_candidates.py::test_a_candidate_files_rows_are_candidates_of_its_goldens_groups": "its import",
    f"{_SEARCH}/db/test_export.py::test_a_several_seam_cut_is_walked_one_seam_at_a_time": "the pieces its cuts mint",
    f"{_SEARCH}/db/test_export.py::test_a_piece_reached_through_its_parents_pool_carries_the_next_recorded_cut": "the pieces its cuts mint",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_priors_reproduce_the_goldens": "the priors",
    f"{_SEARCH}/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy": "the priors",
    **dict.fromkeys(
        (
            f"{_GEN}/test_gen_runner_gpu.py::test_gen_runner_moe_stitch_matches_eager",
            f"{_GEN}/test_gen_runner_gpu.py::test_moe_expert_program_takes_the_widest_admitted_step",
            f"{_GEN}/test_gen_runner_gpu.py::test_moe_fixed_slot_combine_matches_routed_oracle",
            f"{_GEN}/test_gen_runner_gpu.py::test_paged_experts_combine_identically_and_keep_the_budget",
            f"{_GEN}/test_gen_runner_gpu.py::test_moe_slot_program_matches_direct_expert",
            f"{_GEN}/test_gen_runner_gpu.py::test_moe_expert_shape_groups_compile_and_dispatch_per_layer",
            f"{_GEN}/test_gen_runner_gpu.py::test_routed_experts_run_every_tier_in_one_call",
            f"{_GEN}/test_gen_capture_gpu.py::test_moe_fixed_slot_decode_step_inside_outer_capture_replays_live",
        ),
        "strict evidence: the serving lane's rows for these kernels name schedule sites the kernels no longer carry, so "
        "strict evidence finds no row",
    ),
    f"{_SEARCH}/test_evidence.py::test_the_rtx_5090_hardware_golden_deploys_from_the_db": "the schedules its rows name",
}
