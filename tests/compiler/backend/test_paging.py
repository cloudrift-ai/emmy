"""The paging step (``backend/paging.py``): the table program then the copy, each compiled like any program.

The reference is the module run eagerly: every array carries a spare entry (the slots two: the copy drops an unused
move one row past the spare), so torch writes the dropped work there, and the two agree on every real entry. Steps feed
their tables back, so the sequence exercises hits, misses with a free slot, evictions, and misses past the
slots that stay in host memory.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.compiler.backend.paging import DECISIONS, MOVES, STATE, PageCopy, PageTableUpdate, PagingProgram, PagingUpdate
from tests.compiler.helpers import requires_cuda

PAGES, SLOTS, ELEMS, MOVED = 12, 3, 4, 4
NAMES = ("marks", "table", "slot_page", "page_slot", "age", "host", "slot_address", "clock", "pages", "slots")


class _Step(torch.nn.Module):
    """One pager step as one module — the decisions, the state update, the page table's update, the copy — which the
    plan splices in turn."""

    def __init__(self):
        super().__init__()
        self.decide, self.update, self.table, self.copy = PagingProgram(), PagingUpdate(), PageTableUpdate(), PageCopy()

    def forward(self, marks, table, slot_page, page_slot, age, host, slot_address, clock, pages, slots):
        moves = torch.zeros(MOVED, dtype=torch.int64)
        decided = self.decide(marks, slot_page, page_slot, age, clock, moves, moves.clone())
        hit_slot, miss_slot, evicted_page, moved_page, moved_slot = decided
        slot_page, page_slot, age, clock = self.update(slot_page, page_slot, age, clock, hit_slot, miss_slot, evicted_page)
        table = self.table(table, host, slot_address, miss_slot, evicted_page)
        return table, slot_page, page_slot, age, self.copy(moved_page, moved_slot, pages, slots), clock


def _state(resident=0):
    """Fresh tables: no page in a slot, every page at its home (small integers, exact in f32), the first ``resident``
    on the device in no slot (``page_slot`` -1)."""
    home = 1000 + torch.arange(PAGES + 1, dtype=torch.int64) - 500 * (torch.arange(PAGES + 1) < resident)
    return {
        "table": home.clone(),
        "slot_page": torch.full((SLOTS + 1,), PAGES, dtype=torch.int64),
        "page_slot": torch.where(torch.arange(PAGES + 1) < resident, -1, SLOTS),
        "age": torch.zeros(SLOTS + 1, dtype=torch.int64),
        "host": home[:PAGES].clone(),
        "slot_address": 5000 + torch.arange(SLOTS, dtype=torch.int64),
        "slots": torch.zeros(SLOTS + 2, ELEMS, dtype=torch.float32),
    }


def _marks(rng, step: int):
    marks = torch.zeros(PAGES + 1, dtype=torch.int32)
    marks[torch.as_tensor(rng.choice(PAGES, size=2 + step % 3, replace=False))] = 1
    return marks


def _pages():
    return torch.arange(PAGES + 1, dtype=torch.float32).unsqueeze(1).repeat(1, ELEMS) + torch.arange(ELEMS) / 10


def _inputs(state, marks, step, pages):
    moves = {move: torch.zeros(MOVED, dtype=torch.int64) for move in MOVES}
    return {**state, **moves, "marks": marks, "clock": torch.tensor([step + 1], dtype=torch.int64), "pages": pages}


def _check(got: dict, expected: tuple):
    for (name, value), reference in zip(got.items(), expected, strict=True):
        real = PAGES if reference.shape[0] == PAGES + 1 else SLOTS
        np.testing.assert_array_equal(np.asarray(value).reshape(reference.shape)[:real], reference.numpy()[:real], err_msg=name)


@pytest.mark.parametrize("resident", [0, 3])
def test_the_paging_programs_match_their_eager_reference_over_a_sequence_of_steps(resident):
    """The four programs compiled one by one and run in turn, as the plan splices them, against the eager step. A
    resident page is a hit in no slot: it never takes a slot or leaves its home."""
    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.trace.torch import trace_module

    step, rng, pages, backend = _Step(), np.random.default_rng(0), _pages(), LoopBackend()
    state = _state(resident)
    feed = _inputs(state, _marks(rng, 0), 0, pages)
    decide_args = ("marks", "slot_page", "page_slot", "age", "clock", *MOVES)
    update_args = (*STATE, *DECISIONS)
    table_args = ("table", "host", "slot_address", "miss_slot", "evicted_page")
    produced = {"decide": (*DECISIONS, *MOVES), "update": STATE, "table": ("table",), "copy": ("slots",)}
    decisions = dict(zip(produced["decide"], step.decide(*(feed[n] for n in decide_args)), strict=True))
    parts = (("decide", decide_args), ("update", update_args), ("table", table_args), ("copy", (*MOVES, "pages", "slots")))
    programs = [
        (part, backend.compile(trace_module(getattr(step, part), tuple({**feed, **decisions}[n] for n in names))), names)
        for part, names in parts
    ]
    for i in range(5):
        feed = _inputs(state, _marks(rng, i), i, pages)
        expected = step(*(feed[name] for name in NAMES))
        values = {name: value.numpy() for name, value in feed.items()}
        for part, compiled, names in programs:
            result, _ = backend.run(compiled, input_data={name: values[name] for name in names})
            values.update(zip(produced[part], (result.outputs[o] for o in compiled.outputs), strict=True))
        got = {name: values[name] for name in ("table", "slot_page", "page_slot", "age", "slots", "clock")}
        _check(got, expected)
        state = dict(zip(("table", "slot_page", "page_slot", "age", "slots", "clock"), expected[:6], strict=True))
        state.update(host=feed["host"], slot_address=feed["slot_address"])
    # The sequence exercised an eviction: a slot held a page and then another, never a resident one.
    assert (state["slot_page"][:SLOTS] < PAGES).all() and (state["slot_page"][:SLOTS] >= resident).all()
    assert (state["table"][:resident] == _state(resident)["table"][:resident]).all()
    assert (state["page_slot"][:resident] == -1).all()


def test_a_miss_never_evicts_the_slot_of_a_page_the_same_step_hits():
    """Slots full, one marked page resident and one not: the miss takes the least recently used slot whose page
    nothing marked, never the hit's — however recent the hit's age is next to the others."""
    program, pages, state = _Step(), _pages(), _state()
    held = []
    for step, picks in enumerate(([5, 7], [4, 5], [1, 2], [1, 7], [1, 4])):
        marks = torch.zeros(PAGES + 1, dtype=torch.int32)
        marks[picks] = 1
        feed = _inputs(state, marks, step, pages)
        out = program(*(feed[name] for name in NAMES))
        state = dict(zip(("table", "slot_page", "page_slot", "age", "slots", "clock"), out[:6], strict=True))
        state.update(host=feed["host"], slot_address=feed["slot_address"])
        held.append(state["slot_page"][:SLOTS].tolist())
        assert set(picks) <= set(held[-1]), (picks, held[-1])
    assert held == [[5, 7, PAGES], [5, 7, 4], [2, 1, 4], [2, 1, 7], [4, 1, 7]], held


if __name__ == "__main__":
    pytest.main([__file__])


ROWS, COLS, PAGE_SLOTS = 8, 16, 3


def _toy(slots=PAGE_SLOTS):
    """``y = w[sel] * x`` with ``w`` paged one row per page and three slots (``slots``) for eight rows."""
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, sel, x):
            return w[sel] * x

    w = torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS)
    graph = trace_module(Toy(), (w, torch.tensor([5, 1]), torch.full((2, COLS), 2.0)))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, slots),))
    return Toy(), w, graph


def test_a_paged_buffer_with_slots_takes_its_inspector_and_the_paging_program_ahead_of_its_launch():
    """The plan: the kernel's inspector (its own index computation, marking pages) runs first, writing a zeroed
    marks buffer; the paging program's launches follow, over tables the plan takes as inputs named after the
    buffer; the kernel comes last, reading the buffer through the one table. The pages are also reachable as a
    ``[pages, words]`` view of the buffer's bytes, which is what the program copies."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph

    _, _, graph = _toy()
    plan = plan_from_graph(CudaBackend().compile(graph))
    kinds = [
        "inspect" if ".inspect." in lc.node_id else "page" if ".page." in lc.node_id or ".copy." in lc.node_id else "kernel"
        for lc in plan.launches
    ]
    assert kinds[0] == "inspect" and kinds[-1] == "kernel" and set(kinds[1:-1]) == {"page"}
    inspector, kernel = plan.launches[0], plan.launches[-1]
    assert inspector.arg_names == ("sel", "mul__w__marks") and inspector.zero_outputs == ("mul__w__marks",)
    assert "w__pages" in kernel.arg_names
    assert [name for name in plan.inputs if name.startswith("w__")] == [
        f"w__{t}" for t in ("table", "slot_page", "page_slot", "age", "host", "slot_address", "clock", "slots")
    ]
    assert plan.paged == {"w": (0, 1, PAGE_SLOTS), "w__view": (0, 1, PAGE_SLOTS)}
    view = next(b for b in plan.buffers if b.name == "w__view")
    assert view.alias is None and view.resolve_shape({}) == (ROWS, COLS * 4 // 8)


def test_a_kernel_that_reads_a_paged_buffer_twice_takes_one_inspector_per_read():
    """Two reads of ``w`` in one kernel may mark one page, and a kernel stores each cell once (the normal form refuses
    two stores of one buffer it cannot keep apart): each read takes an inspector of its own, the first clearing the
    page list and the second adding to it, ahead of one paging run."""
    import torch.nn as nn

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, sel, other, x):
            return w[sel] * x + w[other]

    w = torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS)
    graph = trace_module(Toy(), (w, torch.tensor([5, 1]), torch.tensor([2, 3]), torch.full((2, COLS), 2.0)))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, PAGE_SLOTS),))
    plan = plan_from_graph(CudaBackend().compile(graph))
    inspectors = [lc for lc in plan.launches if ".inspect." in lc.node_id]
    assert sorted(lc.arg_names for lc in inspectors) == [("other", "add__w__marks"), ("sel", "add__w__marks")]
    assert [lc.zero_outputs for lc in inspectors] == [("add__w__marks",), ()]
    assert plan.launches[:2] == inspectors and plan.launches[-1].node_id == "add"


def test_a_paged_buffer_indexed_by_a_value_read_from_it_is_refused():
    """``w[w[sel, 0]]``: the inspector of the outer read would need the page the inner one reads, which only the run it
    plans would move in, so the compile refuses it by name."""
    import torch.nn as nn

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, sel, x):
            return w[w[sel, 0].long()] * x

    w = torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS) % ROWS
    graph = trace_module(Toy(), (w, torch.tensor([5, 1]), torch.full((2, COLS), 2.0)))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, PAGE_SLOTS),))
    with pytest.raises(ValueError, match="indexes the paged buffer 'w' by a value read from it"):
        plan_from_graph(CudaBackend().compile(graph))


def test_a_paged_buffer_with_no_slots_takes_no_paging_program():
    """Nothing can move without a slot: the plan is the kernel alone, reading the buffer through its page table,
    and takes none of the pager's tables."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph

    plan = plan_from_graph(CudaBackend().compile(_toy(slots=0)[2]))
    (kernel,) = plan.launches
    assert "w__pages" in kernel.arg_names and plan.paged == {"w": (0, 1, 0)}
    assert not [name for name in plan.inputs if name.startswith("w__")]


@requires_cuda
def test_a_paged_buffer_with_slots_is_paged_in_from_host_memory_and_evicted_least_recently_used():
    """Five steps over eight rows and three slots, the pages' home pinned host memory: every step's result is the
    eager program's, and the tables show the slots filling, a hit keeping its slot and the least recently used page
    leaving when a fourth distinct page arrives."""
    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.cuda.device import device
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.backend.plan import plan_from_graph

    toy, w, graph = _toy()
    plan = plan_from_graph(CudaBackend().compile(graph))
    x = torch.full((2, COLS), 2.0)
    with gpu_lock():
        host = w.pin_memory()  # the pages' home
        pager = emmy_runtime.Pager()
        pager.declare(device(), "w", (0, host.data_ptr()), (ROWS, COLS * w.element_size(), PAGE_SLOTS, 0))
        program = CompiledProgram.build_from_plan(plan, {"sel": np.array([5, 1]), "x": x.numpy()})
        pager.bind(program.executor, "w")
        slot_page_ptr, slot_page_len = pager.table("w", "slot_page")
        residency = []
        for picks in ([5, 1], [5, 7], [2, 7], [0, 3]):
            sel = torch.tensor(picks)
            program.upload_prefix({"sel": sel.numpy()})
            program.run_once()
            got = program.outputs()[plan.outputs[0]]
            np.testing.assert_array_equal(got.reshape(2, COLS), toy(w, sel, x).numpy())
            slot_page = np.frombuffer(program.executor.read("w__slot_page"), dtype=np.int64)
            residency.append(sorted(int(p) for p in slot_page[:PAGE_SLOTS] if p < ROWS))
        assert slot_page_len == (PAGE_SLOTS + 1) * 8 and program.executor.buffer("w__slot_page")[0] == slot_page_ptr
    # Slots fill (1, 5), then 7 joins; 2 evicts 1, the least recently used (5 and 7 were just used); then 0 and 3
    # evict 5 (last used two steps ago) and 2 (used a step ago, the older of the two tied at that time), keeping 7.
    assert residency == [[1, 5], [1, 5, 7], [2, 5, 7], [0, 3, 7]], residency


@requires_cuda
def test_resident_pages_stay_on_the_device_and_the_rest_page_through_the_slots():
    """Eight rows, the first three resident on the device and the rest pinned host memory, two slots: every step's
    result is the eager program's, the resident rows are read where they live and never take a slot, and the host
    rows move through the two slots, the least recently used out."""
    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.cuda.device import device
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.backend.plan import plan_from_graph

    slots, resident = 2, 3
    toy, w, graph = _toy(slots)
    plan = plan_from_graph(CudaBackend().compile(graph))
    x, page_bytes = torch.full((2, COLS), 2.0), COLS * w.element_size()
    with gpu_lock():
        on_device, host = w[:resident].cuda(), w[resident:].pin_memory()
        pager = emmy_runtime.Pager()
        pager.declare(device(), "w", (on_device.data_ptr(), host.data_ptr()), (ROWS, page_bytes, slots, resident))
        program = CompiledProgram.build_from_plan(plan, {"sel": np.array([5, 1]), "x": x.numpy()})
        pager.bind(program.executor, "w")
        homes = [on_device.data_ptr() + p * page_bytes for p in range(resident)]
        homes += [host.data_ptr() + p * page_bytes for p in range(ROWS - resident)]
        residency = []
        for picks in ([5, 1], [5, 7], [2, 6], [0, 3], [4, 0]):
            sel = torch.tensor(picks)
            program.upload_prefix({"sel": sel.numpy()})
            program.run_once()
            got = program.outputs()[plan.outputs[0]]
            np.testing.assert_array_equal(got.reshape(2, COLS), toy(w, sel, x).numpy())
            table = np.frombuffer(program.executor.read("w__table"), dtype=np.int64)[:ROWS]
            assert list(table[:resident]) == homes[:resident]
            slot_page = np.frombuffer(program.executor.read("w__slot_page"), dtype=np.int64)
            residency.append(sorted(int(p) for p in slot_page[:slots] if p < ROWS))
    # 5 and 7 fill the slots; 6 evicts 5 (both last used a step ago, 5 in the lower slot); 3 evicts 7 and 4 evicts 6,
    # the least recently used. The resident 0, 1 and 2 never take a slot.
    assert residency == [[5], [5, 7], [6, 7], [3, 6], [3, 4]], residency


def test_the_symbolic_decision_kernels_keep_independent_sweeps_apart():
    """The decision program, compiled with every size symbolic, stores per-page, per-slot and per-move values from
    kernels with no grid axis. No loop sits inside a loop over another size — a per-page store inside the per-slot
    sweep repeats once per slot: each sweep is its own loop, and a rank reduces over its own size."""
    import re

    from emmy.compiler.backend.paging import _paging_plan
    from emmy.compiler.dtype import I64

    decide, *_ = _paging_plan(I64)
    for kernel, spec in decide.kernels.items():
        stack: list[tuple[int, str]] = []
        for line in spec.source.splitlines():
            indent = len(line) - len(line.lstrip())
            stack = [(depth, extent) for depth, extent in stack if depth < indent or not line.strip().startswith("}")]
            if match := re.search(r"for \(int \w+ = \w+(?:\.x)?; \w+ < (\w+);", line):
                outer = {extent for depth, extent in stack if depth < indent} - {match.group(1)}
                assert not outer, f"{kernel}: a loop over {match.group(1)} nests in one over {outer}"
                stack.append((indent, match.group(1)))


@pytest.mark.parametrize("word", ["i64", "i32", "i16", "u8"])
def test_the_paging_plans_hold_no_constant(word):
    """The paging programs compute with integers alone, and the compiler states an integer scalar in the kernel body.
    Their plans therefore hold no constant buffer, so a step that splices them (the native vision tower's) has none
    of theirs to bind."""
    from emmy.compiler.backend.paging import _paging_plan
    from emmy.compiler.dtype import get

    for plan in _paging_plan(get(word)):
        assert not plan.constants
        assert not [buffer.name for buffer in plan.buffers if buffer.role == "constant"]


@requires_cuda
def test_buffers_of_one_page_list_take_one_paging_run_and_move_in_step():
    """Two stacks of eight rows, three slots each, read at one selector by one launch: they share one page list, so
    the launch takes one inspector and one decision over the first by name's state, then each stack's own page table
    update and copy. Every step's result is the eager program's, and each stack's page table points the same pages at
    its own slots, which hold its own rows."""
    import torch.nn as nn

    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.cuda.device import device
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, v, sel, x):
            return w[sel] * x + v[sel][:, :1]

    toy, w, v = Toy(), torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS), -torch.arange(ROWS * 2.0).reshape(ROWS, 2)
    x = torch.full((2, COLS), 2.0)
    graph = trace_module(toy, (w, v, torch.tensor([5, 1]), x))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, PAGE_SLOTS), ("v", 0, 1, PAGE_SLOTS)))
    plan = plan_from_graph(CudaBackend().compile(graph))
    *paging, launch = plan.launches
    parts = {".".join(lc.node_id.split(".")[1:3]) for lc in paging}
    assert sum(".inspect." in lc.node_id for lc in paging) == 1
    assert parts == {"v.inspect", "v.page", "v.copy", "w.page", "w.copy"}, parts
    assert {lc.node_id.split(".")[1] for lc in paging if ".page." in lc.node_id and ".page.table." not in lc.node_id} == {"v"}
    with gpu_lock():
        hosts = {"w": w.pin_memory(), "v": v.pin_memory()}
        pager = emmy_runtime.Pager()
        program = CompiledProgram.build_from_plan(plan, {"sel": np.array([5, 1]), "x": x.numpy()})
        for name, host in hosts.items():
            pager.declare(device(), name, (0, host.data_ptr()), (ROWS, host[0].nbytes, PAGE_SLOTS, 0))
            pager.bind(program.executor, name)
        for picks in ([5, 1], [5, 7], [2, 7], [0, 3], [4, 0]):
            sel = torch.tensor(picks)
            program.upload_prefix({"sel": sel.numpy()})
            program.run_once()
            np.testing.assert_array_equal(program.outputs()[plan.outputs[0]].reshape(2, COLS), toy(w, v, sel, x).numpy())
            held = []
            for name, host in hosts.items():
                table = np.frombuffer(program.executor.read(f"{name}__table"), dtype=np.int64)[:ROWS]
                address = list(np.frombuffer(program.executor.read(f"{name}__slot_address"), dtype=np.int64))
                slots = np.frombuffer(program.executor.read(f"{name}__slots"), dtype=np.float32).reshape(PAGE_SLOTS + 1, -1)
                in_slots = {page: address.index(at) for page, at in enumerate(table) if at in address}
                for page, slot in in_slots.items():
                    np.testing.assert_array_equal(slots[slot], host[page].numpy())
                held.append(in_slots)
            assert held[0] == held[1] and set(picks) <= set(held[0]), held


@requires_cuda
def test_a_listed_step_moves_the_page_its_host_lists_into_the_one_slot():
    """A host that knows its launches' order lists their page itself (``listed_paging``): over four pages and one slot,
    each step brings the listed page in and evicts the last, so the page table points the listed page at the slot,
    whose bytes are that page's, and every other page at its home."""
    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.device import device
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.backend.paging import listed_paging
    from emmy.compiler.dtype import F32

    pages, elements = 4, 6
    home = torch.arange(pages * elements, dtype=torch.float32).reshape(pages, elements)
    with gpu_lock():
        host = home.pin_memory()
        pager = emmy_runtime.Pager()
        pager.declare(device(), "w", (0, host.data_ptr()), (pages, elements * 4, 1, 0))
        plan = listed_paging(pages, {"w": (1, (elements,), F32)})
        program = CompiledProgram.build_from_plan(plan, {"marks": np.zeros(pages + 1, np.int32)})
        pager.bind(program.executor, "w")
        table_ptr, _ = pager.table("w", "table")
        (slot,) = np.frombuffer(program.executor.read("w__slot_address"), dtype=np.int64)
        homes = [host.data_ptr() + page * elements * 4 for page in range(pages)]
        for page in (2, 0, 3, 3):
            marks = np.zeros(pages + 1, np.int32)
            marks[page] = 1
            program.upload_prefix({"marks": marks})
            program.run_once()
            table = np.frombuffer(program.executor.read("w__table"), dtype=np.int64)[:pages]
            assert list(table) == [slot if p == page else homes[p] for p in range(pages)]
            got = np.frombuffer(program.executor.read("w__slots"), dtype=np.float32)[:elements]
            np.testing.assert_array_equal(got, home[page].numpy())
        assert program.executor.buffer("w__table")[0] == table_ptr


def test_launches_of_one_page_list_take_one_run_while_their_selection_stands():
    """Two launches reading both stacks at one selector take one run, ahead of the first; a launch between them that
    writes the selector gives the second its own run."""
    from dataclasses import replace

    import torch.nn as nn

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.paging import with_paging
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, v, sel, x):
            return w[sel] * x + v[sel][:, :1]

    w, v = torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS), -torch.arange(ROWS * 2.0).reshape(ROWS, 2)
    graph = trace_module(Toy(), (w, v, torch.tensor([5, 1]), torch.full((2, COLS), 2.0)))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, 0), ("v", 0, 1, 0)))
    compiled = CudaBackend().compile(graph)
    plan = plan_from_graph(compiled)
    (launch,) = plan.launches
    paged = {name: (axis, page, PAGE_SLOTS) for name, (axis, page, _) in plan.paged.items()}

    def runs(*launches):
        spliced = with_paging(replace(plan, launches=list(launches), paged=paged), compiled)
        # A run is one pass of the decision program: its first kernel, whatever fusion named it, once per run.
        decision = [lc.node_id for lc in spliced.launches if ".page." in lc.node_id]
        return [name.split(".")[0] for name in decision if name == decision[0]]

    assert runs(launch, launch) == [launch.node_id]
    assert runs(launch, replace(launch, writes=("sel",)), launch) == [launch.node_id] * 2
    # A write stored over the selector in place is a write of the selector.
    sel = next(b for b in plan.buffers if b.name == "sel")
    plan = replace(plan, buffers=[*plan.buffers, replace(sel, name="sel_out", role="scratch", alias="sel")])
    assert runs(launch, replace(launch, writes=("sel_out",)), launch) == [launch.node_id] * 2


def test_every_page_list_of_a_launch_takes_its_inspector_after_a_launch_that_writes_the_selector():
    """Two stacks of different page counts are two page lists. A launch reading both, after one that writes their
    selector, takes an inspector and a run for each list, between the two launches."""
    from dataclasses import replace

    import torch.nn as nn

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.paging import with_paging
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.trace.torch import trace_module

    class Toy(nn.Module):
        def forward(self, w, v, sel, x):
            return w[sel] * x + v[sel][:, :1]

    w, v = torch.arange(ROWS * COLS, dtype=torch.float32).reshape(ROWS, COLS), -torch.arange(ROWS + 0.0).reshape(ROWS // 2, 2)
    graph = trace_module(Toy(), (w, v, torch.tensor([3, 1]), torch.full((2, COLS), 2.0)))
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, 0), ("v", 0, 1, 0)))
    compiled = CudaBackend().compile(graph)
    plan = plan_from_graph(compiled)
    (launch,) = plan.launches
    paged = {name: (axis, page, PAGE_SLOTS) for name, (axis, page, _) in plan.paged.items()}
    writer = replace(launch, arg_names=("sel",), writes=("sel",))
    spliced = with_paging(replace(plan, launches=[writer, launch], paged=paged), compiled)
    ids = [lc.node_id for lc in spliced.launches]
    assert ids[0] == launch.node_id and ids[-1] == launch.node_id
    assert {lc.node_id.split(".")[1] for lc in spliced.launches[1:-1] if ".inspect." in lc.node_id} == {"w", "v"}


def _late_step(clock: int) -> tuple[dict, dict]:
    """A step of four slots over eight pages with the clock at ``clock``: pages 0-3 sit in slots 0-3, last used 1, 3,
    2 and 4 steps ago; page 1 is marked again and pages 5 and 6 are new. The decisions' inputs, and the state update's
    beyond the decisions."""
    pages, slots = 8, 4
    decide = {
        "marks": np.array([0, 1, 0, 0, 0, 1, 1, 0, 0], dtype=np.int32),
        "slot_page": np.array([0, 1, 2, 3, pages]),
        "page_slot": np.array([0, 1, 2, 3, slots, slots, slots, slots, slots]),
        "age": np.array([clock - 1, clock - 3, clock - 2, clock - 4, 0]),
        "clock": np.array([clock]),
        "moved_page": np.zeros(4, dtype=np.int64),
        "moved_slot": np.zeros(4, dtype=np.int64),
    }
    return decide, {name: decide[name] for name in STATE}


@requires_cuda
def test_the_decisions_and_the_update_past_what_an_f32_holds_are_the_eager_programs():
    """With the clock past 2**24, ages a step apart are keys an f32 does not tell apart. The compiled decision and
    update programs compute them as integers: every slot, page, age and the next clock are the eager program's at
    i64. The two least recently used free slots (3, then 2) take the two misses (5 and 6)."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.torch import trace_module

    def compiled(module, data):
        graph = trace_module(module, tuple(torch.from_numpy(v) for v in data.values()))
        backend = CudaBackend()
        result, _ = backend.run(backend.compile(graph), input_data=data)
        return [np.asarray(result.outputs[name]).reshape(-1) for name in graph.outputs]

    decide, state = _late_step(2**24 + 5)
    eager = [t.numpy() for t in PagingProgram()(*(torch.from_numpy(v) for v in decide.values()))]
    for got, want in zip(compiled(PagingProgram(), decide), eager, strict=True):
        np.testing.assert_array_equal(got, want)
    assert list(eager[1][5:7]) == [3, 2]
    update = {**state, **dict(zip(DECISIONS, eager, strict=False))}
    want = [t.numpy() for t in PagingUpdate()(*(torch.from_numpy(v) for v in update.values()))]
    for got, expected in zip(compiled(PagingUpdate(), update), want, strict=True):
        np.testing.assert_array_equal(got, expected)
