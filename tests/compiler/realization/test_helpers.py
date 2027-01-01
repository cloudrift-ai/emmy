from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.pipeline.search.golden import GoldenFile
from tests.compiler.realization import helpers, regen


def test_built_assembles_every_kernel_for_the_target_its_text_names(monkeypatch) -> None:
    graph = SimpleNamespace(
        nodes={
            "plain": SimpleNamespace(op=CudaOp(kernel_source=".target sm_90\n", kernel_name="k_plain")),
            "tma": SimpleNamespace(op=CudaOp(kernel_source=".target sm_90a\n", kernel_name="k_tma")),
            "input": SimpleNamespace(op=object()),
        }
    )
    case = SimpleNamespace(compute_cap=(9, 0), context=lambda: "declared")
    seen = []

    monkeypatch.setattr(helpers, "lowered", lambda case, ctx: (graph, []) if ctx == "declared" else None)
    monkeypatch.setattr("emmy.compiler.backend.cuda.ptxas.compile_to_cubin", lambda source, name: seen.append((name, source)))

    assert helpers.built(case) is graph
    assert seen == [("k_plain", ".target sm_90\n"), ("k_tma", ".target sm_90a\n")]


def test_bench_command_replays_the_named_realization_through_the_golden_flags() -> None:
    """The case's own record is the replay: no hand pin rides beside it, so the route, the input
    regime and the schedule row all reach the compile through the one golden mechanism."""
    case = SimpleNamespace(row=SimpleNamespace(name="k_example"), path=Path("case.json"))

    command = helpers.bench_command(case, Path("result.json"))

    assert command[command.index("--golden") + 1] == "case.json"
    assert command[command.index("--realization") + 1] == "k_example"
    assert "--ab" not in command and "--bench" in command


def test_reference_and_lowered_weights_share_the_source_before_transpose() -> None:
    case = helpers.load_case(helpers.CASES_DIR / "matmul" / "f16-mma-splitk-unit-output.json")
    sources = {}
    feed = helpers.seeded_inputs(case.program(), sources=sources)
    reference = helpers.seeded_inputs(case.document.reference_program(case.target), sources=sources)

    np.testing.assert_array_equal(feed["linear_6_wt"], reference["p_mlp_down_proj_weight"].T)


def test_regenerate_refuses_a_row_that_would_lose_a_key() -> None:
    """A row's scoped key that names no site of the fresh kernel would be dropped by the restamp; a corpus row has no
    measurement whose demotion would show it, so the regen refuses instead of writing a case that is "current" with
    a schedule nobody authored."""
    from dataclasses import replace

    document = GoldenFile.load(helpers.CASES_DIR / "fused/gdn-recurrence-state-kv.json")
    (row,) = document.rows
    nested = max((key for key in row.knobs if key.startswith("TILE@")), key=len).partition("@")[2]
    unmapped = {key.replace(nested, f"{nested}9"): value for key, value in row.knobs.items()}
    with pytest.raises(helpers.CaseError, match="names no site"):
        helpers.regenerate(replace(document, rows=[replace(row, knobs=unmapped)]))
    assert helpers.regenerate(document) == document


def test_an_open_case_whose_restamp_drops_every_row_is_not_written(tmp_path, monkeypatch) -> None:
    """Without its rows an open case still does not realize, which is what its name expects, so the verdict alone would
    let the regen write a case nothing can load."""
    from dataclasses import replace

    document = GoldenFile.load(helpers.CASES_DIR / "matmul" / "f16-mma-splitk-unit-output.json")
    path = replace(document, note="Evidence: a test").dump(tmp_path / "gone_xfail_realized.json")
    stored = path.read_text()
    monkeypatch.setattr(helpers, "regenerate", lambda document: replace(document, rows=[]))

    outcome, why = regen.restamped(path, write=True)

    assert (outcome, path.read_text()) == ("refused", stored) and "drops every row" in why


def test_a_regenerated_case_keeps_its_note(tmp_path) -> None:
    """The note is a field of the file, not a comment the dump drops: regeneration and a dump carry it."""
    case = helpers.load_case(helpers.CASES_DIR / "reduce/singleton-softmax-unsqueeze.json")
    assert case.document.note
    path = tmp_path / "case.json"
    helpers.regenerate(case.document).dump(path)
    assert GoldenFile.load(path).note == case.document.note


def test_a_case_past_its_limit_is_refused_and_holds_no_other() -> None:
    """A restamp in native code answers no signal, so a case runs in a process of its own and is ended past the limit."""
    path = helpers.CASES_DIR / "reduce/singleton-softmax-unsqueeze.json"
    before = path.read_bytes()
    assert regen._apart(path, True, 0.01) == ("refused", "not restamped in 0 s")
    assert path.read_bytes() == before
    assert regen._apart(path, False, 120.0)[0] in ("stale", "current")


@pytest.mark.parametrize("case_id", ["matmul/f16-wgmma-ss-tma-sm90.json", "matmul/fp8-wgmma-tma-sm90.json"])
def test_the_live_card_looks_a_case_up_under_the_case_s_regime(monkeypatch, case_id) -> None:
    """GPU-free, with the declared card in the place of the live one and the opposite setting live. ``correct`` made its
    context under the process's setting: every case of the other one found no evidence and failed before it ran, which a
    machine with no such card never showed."""
    case = helpers.load_case(helpers.CASES_DIR / case_id)
    monkeypatch.setenv("EMMY_FAST_MATH", "0" if case.regime["FAST_MATH"] else "1")
    monkeypatch.setattr(helpers.Context, "probe", classmethod(lambda cls: cls.from_target(case.compute_cap)))
    graph, _taken = helpers.lowered(case, case.live_context())
    (kernel,) = (node.op for node in graph.nodes.values() if isinstance(node.op, CudaOp))
    assert kernel.knobs["TILE"] == case.row.knobs["TILE"]
