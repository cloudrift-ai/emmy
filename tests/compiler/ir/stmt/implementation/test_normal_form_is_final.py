"""Normalization repeats its rounds until one leaves the body alone. These tests hold the stored forms to the same rule:
the normal form of every kernel the repository stores is one normalization leaves alone, its stored text is that form,
and the kernel has one form: written out and formed again, it is itself, and written out again it is what it was. A
stored form that is not final would read back as another kernel, and a kernel of two forms would be two kernels."""

from __future__ import annotations

from pathlib import Path

import pytest

from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import normalize_body, parse_body, written_out
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, repository_golden_paths
from tests.compiler.helpers import golden_lane
from tests.compiler.realization import helpers as corpus


def _golden_parameters():
    with repository_golden_paths() as paths:
        return [
            pytest.param(
                path,
                marks=golden_lane(path),
                id=path.stem if path.parent == _RECORDS_DIR else f"{path.parent.parent.name}/{path.stem}",
            )
            for path in paths
        ]


def _not_final(path: Path) -> list[str]:
    """The kernels of the golden at ``path`` whose normal form normalization changes again, whose stored text is not
    that form, or that have two forms."""
    out = []
    for kernel in GoldenFile.load(path).kernels:
        stored = {node["id"]: (node.get("attrs") or {}).get("body") for node in kernel.loop_ir["nodes"]}
        for node_id, node in Graph.from_wire(kernel.loop_ir).nodes.items():
            if isinstance(node.op, LoopOp) and not _one_form(node.op.body, stored.get(node_id)):
                out.append(kernel.ref)
    return out


def _one_form(body, stored) -> bool:
    """Whether ``body`` is final, is the text ``stored`` spells, and has one form."""
    text = "\n".join(stored) if isinstance(stored, list) else stored
    whole = written_out(body)
    again = normalize_body(whole)
    return (
        normalize_body(parse_body(str(body))) == body
        and str(parse_body(text)) == str(body)
        and str(again) == str(body)
        and str(written_out(again)) == str(whole)
    )


@pytest.mark.parametrize("path", _golden_parameters())
def test_every_golden_kernel_is_stored_in_its_one_final_form(path: Path) -> None:
    assert _not_final(path) == []


def test_every_corpus_kernel_is_stored_in_its_one_final_form() -> None:
    assert [(path.name, ref) for path in corpus.case_files() for ref in _not_final(path)] == []
