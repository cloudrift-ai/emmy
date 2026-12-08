"""The golden and candidate nodes a change re-keyed, held as strict expected failures until the stack that re-keyed
them restamps and records the files again.

Fusing the Loop kernels no path joins (cloudrift-ai/emmy#1531) changes the root kernels of the traced programs listed
here, so a restamp of their files would drop the old roots with their decisions and rows. The stack's last PR restamps
every file, records it on its card and refits the priors once; it empties this registry. Exact node ids only: a node
that comes back green fails until its id is removed, and a node red for any other reason is never added.
"""

REASON = "re-keyed by the fusion of loops no path joins; the last PR of that stack restamps and records the goldens again"

NODE_IDS = frozenset(
    {
        "tests/compiler/pipeline/search/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering[rtx5090_sm120.json/program-164]",
        "tests/compiler/pipeline/search/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering[rtx5090_sm120.json/program-170]",
        "tests/compiler/pipeline/search/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering[rtx5090_sm120.json/program-407]",
        "tests/compiler/pipeline/search/test_candidates.py::test_a_candidate_file_is_the_fresh_lowering[rtx5090_sm120.json/program-81]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-102]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-103]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-18]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-19]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-24]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-30]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-37]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-42]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-78]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-79]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-80]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-81]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.6-35B-A3B-FP8/rtx5090_sm120.json/program-82]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4-NVIDIA/rtx5090_sm120.json/program-26]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4-NVIDIA/rtx5090_sm120.json/program-40]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4-NVIDIA/rtx5090_sm120.json/program-45]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4-NVIDIA/rtx5090_sm120.json/program-69]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4/rtx5090_sm120.json/program-3]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4/rtx5090_sm120.json/program-4]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[Qwen3.8-27B-NVFP4/rtx5090_sm120.json/program-5]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-117]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-133]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-138]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-164]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-165]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-170]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-178]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-185]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-191]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-407]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-434]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-435]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-81]",
        "tests/compiler/pipeline/search/test_golden.py::test_a_repository_golden_is_the_fresh_lowering[rtx5090_sm120.json/program-82]",
    }
)
