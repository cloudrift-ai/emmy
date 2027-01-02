"""Every captured comparison window submits its complete batch once, outside warmup."""

import asyncio
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from emmy.compiler.backend.base import BenchmarkResult, LaunchTime
from emmy.compiler.backend.cuda import compare as compare_mod


@pytest.fixture
def fake_cuda(monkeypatch):
    import torch

    state = SimpleNamespace(active=None, timeline=[], graphs=[], events=[])
    # Two backends per iteration. Warmup is deliberately faster than every measured sample.
    state.elapsed = lambda index: [0.00001, 0.00001, 0.00001, 0.016, 0.024][index // 4]
    stream = SimpleNamespace(wait_stream=lambda other: None)

    class Graph:
        def __init__(self):
            self.calls = []
            state.graphs.append(self)

        def replay(self):
            state.timeline.append(("replay", tuple(self.calls)))

    @contextmanager
    def capture(graph):
        state.timeline.append(("capture",))
        state.active = graph
        try:
            yield
        finally:
            state.active = None

    class Event:
        def __init__(self, **kwargs):
            self.index = len(state.events)
            state.events.append(self)

        def record(self):
            state.timeline.append(("event", self.index))

        def elapsed_time(self, stop):
            return state.elapsed(self.index)

    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def forward(name):
        if state.active is not None:
            state.active.calls.append(name)
        else:
            state.timeline.append(("forward", name))

    state.fns = {name: lambda name=name: forward(name) for name in ("eager", "compiled")}
    return state


def _result(*, captured=True, launches=1, samples=(2.0, 3.0), capture_error=None):
    return BenchmarkResult(
        time_ms=2.0,
        min_ms=2.0,
        num_launches=launches,
        per_launch=[LaunchTime(0, "k", 2.0, samples=samples)],
        captured=captured,
        capture_error=capture_error,
    )


def test_torch_windows_capture_the_full_batch_once_and_share_the_measured_suffix(fake_cuda):
    async def bench(graph, *, on_iter, **kwargs):
        for batch in (1, 8, 8, 8, 8):
            on_iter(batch)
        return _result()

    results, _, captured = asyncio.run(
        compare_mod._bench_interleaved(
            None,
            (),
            {},
            SimpleNamespace(benchmark_async=bench),
            None,
            1,
            2,
            torch_fns=fake_cuda.fns,
        )
    )
    assert captured
    assert results["eager"] == results["compiled"] == 2.0
    assert sorted((g.calls[0], len(g.calls)) for g in fake_cuda.graphs) == [
        ("compiled", 1),
        ("compiled", 8),
        ("eager", 1),
        ("eager", 8),
    ]
    # Nothing between the start and stop events except one full-batch replay, for either backend.
    timeline = fake_cuda.timeline
    for event in range(0, 20, 2):
        start = timeline.index(("event", event))
        stop = timeline.index(("event", event + 1))
        window = timeline[start + 1 : stop]
        assert len(window) == 1 and window[0][0] == "replay"
        assert len(window[0][1]) == (1 if event < 4 else 8)


def _compared(fns, bench):
    return asyncio.run(compare_mod._bench_interleaved(None, (), {}, SimpleNamespace(benchmark_async=bench), None, 1, 2, torch_fns=fns))


@pytest.mark.parametrize("failing_batch", [1, 8])
def test_a_backend_that_cannot_be_captured_has_its_reason_and_no_time(monkeypatch, fake_cuda, failing_batch):
    """Every side was timed again without graphs where one capture failed, and torch's then held the host's launch of
    every operation: 1,376 us for a forward of 517 on a V100. The reason stood in the worker's log alone."""
    original, calls = compare_mod._capture_torch_fn, []

    def capture(fn, batch_size=1):
        if fn is fake_cuda.fns["eager"] and batch_size == failing_batch:
            raise RuntimeError("CUDA out of memory")
        return original(fn, batch_size)

    async def bench(graph, *, on_iter, **kwargs):
        calls.append(kwargs)
        for batch in (1, 8, 8, 8, 8):
            on_iter(batch)
        return _result()

    monkeypatch.setattr(compare_mod, "_capture_torch_fn", capture)
    fake_cuda.elapsed = lambda index: 0.016
    results, _, captured = _compared(fake_cuda.fns, bench)
    assert isinstance(results["eager"], compare_mod.BackendFailure)
    assert results["eager"] == f"no time, its CUDA graph capture failed ({failing_batch} forwards): RuntimeError: CUDA out of memory"
    assert results["compiled"] == 2.0 and results["Emmy"] == 2000.0 and captured
    assert len(calls) == 1, "nothing is benched again"


def test_a_failed_capture_leaves_the_other_windows_on_the_programs_stream(monkeypatch, fake_cuda):
    """PyTorch puts the stream back only after it ended the capture. Where that failed, eager was timed on the capture
    stream, which does not wait for Emmy's launches, and read 1,145 us instead of 581 on a V100, as captured."""
    import torch

    current, recorded = ["program"], []

    @contextmanager
    def stream(to):
        before, current[0] = current[0], to
        try:
            yield
        finally:
            current[0] = before

    @contextmanager
    def graph(g):
        before, current[0] = current[0], "capture"
        fake_cuda.active = g
        yield
        fake_cuda.active = None
        if g.calls[0] == "compiled":
            raise RuntimeError("operation failed due to a previous error during capture")
        current[0] = before

    async def bench(graph, *, on_iter, **kwargs):
        for batch in (1, 8, 8, 8, 8):
            on_iter(batch)
        return _result()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_stream=lambda _other: None, name=current[0]))
    monkeypatch.setattr(torch.cuda, "stream", lambda to: stream(getattr(to, "name", "side")))
    monkeypatch.setattr(torch.cuda, "graph", graph)
    record = torch.cuda.Event.record
    monkeypatch.setattr(torch.cuda.Event, "record", lambda event: (recorded.append(current[0]), record(event)))
    fake_cuda.elapsed = lambda index: 0.016
    results, _, captured = _compared(fake_cuda.fns, bench)
    assert isinstance(results["compiled"], compare_mod.BackendFailure) and results["eager"] == 2.0 and captured
    assert recorded and set(recorded) == {"program"}


def test_emmy_has_no_time_where_its_own_capture_failed(fake_cuda):
    async def bench(graph, *, on_iter, **kwargs):
        on_iter(1)
        on_iter(1)
        return _result(captured=False, capture_error="per-launch CUDA graph capture failed: out of memory")

    fake_cuda.elapsed = lambda index: 0.002
    results, _, captured = _compared(fake_cuda.fns, bench)
    assert not captured and "out of memory" in results["Emmy"] and isinstance(results["Emmy"], compare_mod.BackendFailure)
    assert results["eager"] == results["compiled"] == 2.0


def test_a_window_holds_as_many_forwards_as_fill_it(fake_cuda):
    """Emmy's shortest kernel of 2 us asks for 500 launches a window. A torch forward of 5 ms fills one alone, where 500 of
    them made a graph of millions of operations; one of 0.25 ms takes the forty that fill ten."""
    fake_cuda.elapsed = lambda index: (5.0, 0.25)[index // 2 % 2]

    async def bench(graph, *, on_iter, **kwargs):
        for batch in (1, 500, 500):
            on_iter(batch)
        return _result()

    _compared(fake_cuda.fns, bench)
    assert [(graph.calls[0], len(graph.calls)) for graph in fake_cuda.graphs] == [("eager", 1), ("compiled", 1), ("compiled", 40)]


def test_unrelated_benchmark_failure_is_not_retried(fake_cuda):
    calls = []

    async def bench(graph, **kwargs):
        calls.append(kwargs)
        raise ValueError("invalid executable")

    with pytest.raises(ValueError, match="invalid executable"):
        asyncio.run(
            compare_mod._bench_interleaved(
                None,
                (),
                {},
                SimpleNamespace(benchmark_async=bench),
                None,
                1,
                2,
                torch_fns=fake_cuda.fns,
            )
        )
    assert len(calls) == 1


def test_cold_emmy_only_capture_does_not_require_a_whole_program_window(fake_cuda):
    calls = []

    async def bench(graph, **kwargs):
        calls.append(kwargs)
        return _result(launches=2)

    _, result, captured = asyncio.run(
        compare_mod._bench_interleaved(
            None,
            (),
            {},
            SimpleNamespace(benchmark_async=bench),
            None,
            1,
            2,
            torch_fns={},
        )
    )
    assert captured and result.e2e_ms is None
    assert len(calls) == 1


@pytest.mark.parametrize("failure", [None, "capture", "timing"])
def test_calibrated_program_batch_is_prepared_before_timing(monkeypatch, failure):
    from emmy.compiler.backend.cuda import program
    from emmy.compiler.graph import Graph

    calls = []

    class Program:
        plan = SimpleNamespace(launches=[SimpleNamespace(name="k", kernel_name="k", grid=(1, 1, 1), block=(1, 1, 1))] * 2)

        def on_torch_stream(self):
            return nullcontext()

        def capture_launch_graphs(self, sizes):
            pass

        def iter_once(self, **kwargs):
            return [0.001, 0.001]

        def capture_program_graph(self, batch_size=1):
            calls.append(("capture", batch_size))
            if failure == "capture" and batch_size > 1:
                raise program.GraphCaptureError("calibrated capture refused")

        def time_program_window(self, batch_size):
            calls.append(("timing", batch_size))
            if failure == "timing":
                raise RuntimeError("event watchdog failed")
            return 0.002

    prog = Program()
    prog.capture_program_graph()  # serving's single-forward graph does not establish batch-N capture
    monkeypatch.setattr(program.CompiledProgram, "build_from_plan", classmethod(lambda cls, *a, **k: prog))
    if failure == "timing":
        with pytest.raises(RuntimeError, match="event watchdog"):
            program.benchmark_program(Graph(), warmup=0, num_iters=2)
    else:
        result = program.benchmark_program(Graph(), warmup=0, num_iters=2)
        assert result.captured
        assert (result.e2e_ms is None) == (failure == "capture") == (result.capture_error is not None)
    batch = calls[1][1]
    assert batch > 1 and calls[:2] == [("capture", 1), ("capture", batch)]
    assert calls[2:] == ([] if failure == "capture" else [("timing", batch)] * (1 if failure == "timing" else 2))
