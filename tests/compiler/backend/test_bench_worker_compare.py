"""The deployable eager / torch.compile / emmy comparison runs in the SIGKILL-able worker.

This is what makes ``tune --bench`` / ``run --bench`` survive a hung generated kernel: the whole
comparison (emmy + the torch peer-bench, rebuilt in the child from a recipe) runs in the worker,
so a non-terminating kernel hangs the *child* and the parent SIGKILLs it on ``wall_timeout_s`` —
freeing the device and leaving the parent clean, instead of the ~109-minute in-process wedge.

- ``test_compare_in_worker_returns_torch_and_emmy`` — the happy path: a real frontend graph is
  rebuilt + benched against eager torch in the child, numbers come back.
- ``test_worker_hang_is_sigkilled_not_wedged`` — a worker that hangs on a real non-terminating GPU
  kernel is SIGKILLed at the wall-timeout and surfaces a ``RuntimeError`` promptly (not a wedge).
"""

from __future__ import annotations

import asyncio
import sys
import textwrap
import time

import pytest

from emmy.compiler.backend.base import BenchmarkResult
from emmy.compiler.graph import Graph
from tests.compiler.helpers import requires_cuda


def _compare_in_worker(lowered, frontend, backends: str) -> dict:
    """The greedy-row comparison of ``lowered`` against the Torch twin of ``frontend``, as one job on a bench worker."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    async def job():
        backend = CudaBackend()
        try:
            return await backend.benchmark_compare_async(
                lowered, torch_spec=("frontend_graph", frontend), bench_backends=backends, wall_timeout_s=180.0, warmup=2, iters=5
            )
        finally:
            await backend.aclose_async_worker()

    return asyncio.run(job())


@requires_cuda
def test_compare_in_worker_returns_torch_and_emmy() -> None:
    from emmy.commands.run import _detect_stage, _passes_after_stage
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline import Pipeline

    # A small torch_ref-runnable op; lowered in-parent (as the per-kernel sweep does), then the
    # frontend snapshot + lowered graph go to the worker, which rebuilds the torch ref and benches.
    g, _, _ = graph_from_code("torch.nn.RMSNorm(512)(torch.randn(8, 512))")
    fe = g.copy()
    tail = _passes_after_stage(_detect_stage(g))
    lowered = Pipeline.build(tail).run(g) if tail else g

    response = _compare_in_worker(lowered, fe, "eager,emmy")
    results = response["results"]
    assert response["torch_available"], "the worker should have rebuilt the torch reference from the frontend graph"
    assert results.get("Emmy", 0) > 0, f"missing emmy number: {results}"
    assert results.get("Eager PyTorch", 0) > 0, f"missing eager torch number: {results}"
    assert response["result"] is not None
    assert response["accuracy_error"] is None


def _scripted_worker(child_src: str):
    """An ``_AsyncBenchWorker`` whose child runs ``child_src`` instead of the real worker
    module — the harness for exercising the transport against controlled child behavior
    (no CUDA needed when the script never touches the GPU)."""
    from emmy.compiler.backend.cuda.program import _AsyncBenchWorker

    worker = _AsyncBenchWorker()

    async def _spawn() -> None:
        import asyncio as _a

        worker._proc = await _a.create_subprocess_exec(
            sys.executable,
            "-c",
            child_src,
            stdin=_a.subprocess.PIPE,
            stdout=_a.subprocess.PIPE,
            stderr=_a.subprocess.PIPE,
        )
        worker._stderr_tail = ""
        worker._stderr_task = _a.ensure_future(worker._drain_stderr(worker._proc))
        worker.cached_input_keys.clear()

    worker._spawn = _spawn  # type: ignore[method-assign]
    return worker


def test_worker_systemexit_surfaces_cause_and_traceback(caplog) -> None:
    """An in-child ``sys.exit`` (a CLI-style helper) no longer surfaces as an opaque
    ``SystemExit(1)``: the response's error names the exit and points at the traceback,
    which the parent logs instead of discarding."""
    import logging

    import pytest

    from emmy.compiler.backend.cuda.program import BenchWorkerJobError

    child = textwrap.dedent(
        """
        import sys
        import emmy.compiler.backend.cuda._bench_worker as w
        async def _boom(req):
            sys.exit(1)
        w._run_job = _boom
        w.main()
        """
    )
    worker = _scripted_worker(child)
    with caplog.at_level(logging.ERROR, logger="emmy.compiler.backend.cuda.program"):
        with pytest.raises(BenchWorkerJobError, match=r"sys\.exit\(1\)"):
            asyncio.run(_job_then_close(worker, {"torch_spec": None, "kwargs": {}}, wall_timeout_s=60.0))
    assert any("traceback" in rec.message.lower() for rec in caplog.records), "the child traceback must be logged, not discarded"


def test_worker_chatty_stderr_does_not_block_the_job() -> None:
    """A child that writes far past the ~64 KB stderr pipe buffer before responding must
    not deadlock mid-job: the background drain keeps the pipe empty (and keeps only a
    bounded tail)."""
    child = textwrap.dedent(
        """
        import sys
        import emmy.compiler.backend.cuda._bench_worker as w
        sys.stderr.write("x" * 262144)
        sys.stderr.flush()
        async def _ok(req):
            return {"result": "R", "results": None, "torch_available": False, "captured": True}
        w._run_job = _ok
        w.main()
        """
    )
    worker = _scripted_worker(child)
    resp = asyncio.run(_job_then_close(worker, {"torch_spec": None, "kwargs": {}}, wall_timeout_s=60.0))
    assert resp["result"] == "R"
    assert len(worker._stderr_tail) <= worker._STDERR_TAIL_CHARS


def test_preserved_reference_retires_worker_before_next_job() -> None:
    """A successful preserved-reference response still forces a fresh child for candidates."""
    child = textwrap.dedent(
        """
        import os
        import emmy.compiler.backend.cuda._bench_worker as w
        async def _retire(req):
            return {"pid": os.getpid(), "_retire_worker": True}
        w._run_job = _retire
        w.main()
        """
    )
    worker = _scripted_worker(child)

    async def _two_jobs():
        try:
            first = await worker.run_job({"job": 1}, wall_timeout_s=60.0)
            assert worker._proc is None
            second = await worker.run_job({"job": 2}, wall_timeout_s=60.0)
            return first, second
        finally:
            await worker.aclose()

    first, second = asyncio.run(_two_jobs())
    assert first["pid"] != second["pid"]
    assert "_retire_worker" not in first and "_retire_worker" not in second


def test_worker_wall_timeout_error_carries_stderr_tail() -> None:
    """The SIGKILL-on-wall-timeout error includes the drained stderr tail — exactly the
    context that matters when a hung kernel took the child down."""
    import pytest

    child = 'import sys, time; sys.stderr.write("MARKER-STDERR-TAIL"); sys.stderr.flush(); time.sleep(600)'
    worker = _scripted_worker(child)
    with pytest.raises(RuntimeError, match="MARKER-STDERR-TAIL"):
        asyncio.run(_job_then_close(worker, {"torch_spec": None, "kwargs": {}}, wall_timeout_s=2.0))


@pytest.mark.parametrize("hangs", ["never", "waiting", "holding"])
def test_the_time_limit_of_a_job_stands_still_while_it_waits_for_the_gpu_lock(monkeypatch, hangs) -> None:
    """A job that waits for another process's bench is as far from its limit as before, and one ended in its wait says
    so: its kernels never ran. Once it holds the lock the limit counts again."""
    from emmy.compiler.backend.cuda import program
    from emmy.compiler.backend.gpu_lock import GpuLockTimeout

    child = textwrap.dedent(
        f"""
        import pickle, sys, time
        def send(resp):
            body = pickle.dumps(resp)
            sys.stdout.buffer.write(len(body).to_bytes(8, "little") + body)
            sys.stdout.flush()
        send({{"waiting": True}})
        time.sleep(600 if {hangs == "waiting"} else 3)
        send({{"waiting": False}})
        time.sleep(600 if {hangs == "holding"} else 0)
        send({{"ok": True, "result": "R"}})
        sys.stdin.buffer.read()
        """
    )
    monkeypatch.setattr(program, "_LOCK_WAIT_S", 2.0 if hangs == "waiting" else 60.0)
    job = _job_then_close(_scripted_worker(child), {"torch_spec": None}, wall_timeout_s=2.0)
    if hangs == "never":
        assert asyncio.run(job)["result"] == "R"
        return
    with pytest.raises(RuntimeError, match="GPU lock" if hangs == "waiting" else "wall budget") as failure:
        asyncio.run(job)
    assert isinstance(failure.value, GpuLockTimeout) == (hangs == "waiting")


def test_a_process_says_when_it_waits_for_the_gpu_lock_and_when_it_holds_it(monkeypatch, tmp_path) -> None:
    import threading

    from filelock import FileLock

    from emmy.compiler.backend import gpu_lock

    told, taken = [], threading.Event()
    monkeypatch.setenv("EMMY_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(gpu_lock, "_device_scoped", lambda path: path)
    monkeypatch.setattr(gpu_lock, "on_wait", told.append)
    with gpu_lock.gpu_lock(), gpu_lock.gpu_lock():
        assert not told, "a free lock is no wait"

    def another_process() -> None:
        with FileLock(tmp_path / "gpu.lock"):
            taken.set()
            time.sleep(0.5)

    other = threading.Thread(target=another_process)
    other.start()
    taken.wait()
    with gpu_lock.gpu_lock():
        assert told == [True, False]
    other.join()


async def _job_then_close(worker, req: dict, *, wall_timeout_s: float):
    """Run one job and tear the worker down inside the same event loop (its subprocess
    transport binds to the loop)."""
    try:
        return await worker.run_job(req, wall_timeout_s=wall_timeout_s)
    finally:
        await worker.aclose()


class _HangWorker:
    """An ``_AsyncBenchWorker`` whose child's ``_run_job`` launches a non-terminating GPU kernel and
    blocks on it forever — to exercise the parent's wall-timeout SIGKILL on a genuinely hung worker."""

    _CHILD = textwrap.dedent(
        """
        import emmy.compiler.backend.cuda._bench_worker as w
        import torch
        def _hang(req):
            torch.cuda._sleep(2**62)   # a spin kernel that outlives any wall budget
            torch.cuda.synchronize()   # blocks on the hung kernel
            return {}
        w._run_job = _hang
        w.main()
        """
    )

    def __init__(self) -> None:
        from emmy.compiler.backend.cuda.program import _AsyncBenchWorker

        self._impl = _AsyncBenchWorker()
        # Override _spawn to launch our hanging child instead of ``-m _bench_worker``.
        self._impl._spawn = self._spawn_hang  # type: ignore[method-assign]

    async def _spawn_hang(self) -> None:
        import asyncio

        self._impl._proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            self._CHILD,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    def run_job(self, *a, **k):
        return self._impl.run_job(*a, **k)

    @property
    def proc(self):
        return self._impl._proc


def test_run_job_send_times_out_on_unresponsive_worker() -> None:
    """A worker that is alive but never reads stdin — e.g. wedged in CUDA-context
    teardown behind a hung kernel after a dirty exit — must trip the wall budget
    during the request SEND (``stdin.drain`` blocks once the request exceeds the
    ~64 KB pipe buffer). No CUDA needed: the deaf child is plain Python."""
    import asyncio

    import pytest

    from emmy.compiler.backend.cuda.program import _AsyncBenchWorker

    worker = _AsyncBenchWorker()

    async def _spawn_deaf() -> None:
        worker._proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    worker._spawn = _spawn_deaf  # type: ignore[method-assign]
    t0 = time.time()
    with pytest.raises(RuntimeError, match="did not accept the request"):
        asyncio.run(worker.run_job({"blob": b"x" * (1 << 20)}, wall_timeout_s=2.0))  # 1 MB >> pipe buffer
    assert time.time() - t0 < 20.0, "send must respect the wall budget, not block on the pipe"
    assert worker._proc is None, "the unresponsive worker must be killed and its handle released"


def test_run_job_run_inputs_executes_before_bench(monkeypatch) -> None:
    """A spec-None job with ``run_inputs`` executes the graph once on those inputs — the
    pinned-row wrong-answer gate's measurement side — and ships the outputs back beside
    the bench; without ``run_inputs`` no execution is attempted."""
    from types import SimpleNamespace

    import emmy.compiler.backend.cuda.backend as backend_mod
    import emmy.compiler.backend.cuda.program as program_mod
    from emmy.compiler.backend.cuda._bench_worker import _run_job

    calls: list = []

    class _FakeBackend:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, graph, *, input_data=None, taps=()):
            calls.append(("run", input_data))
            return SimpleNamespace(outputs={"n0": [1.0]}), None

    def _fake_bench(graph, **kwargs):
        calls.append(("bench", graph))
        return SimpleNamespace(captured=True)

    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr(program_mod, "benchmark_program", _fake_bench)

    req = {"graph": Graph(), "torch_spec": None, "run_inputs": {"x": [0.0]}, "kwargs": {"warmup": 1, "num_iters": 2}}
    resp = asyncio.run(_run_job(req))
    assert resp["run_outputs"] == {"n0": [1.0]}
    assert [c[0] for c in calls] == ["run", "bench"]

    calls.clear()
    resp = asyncio.run(_run_job({"graph": Graph(), "torch_spec": None, "run_inputs": None, "kwargs": {}}))
    assert resp["run_outputs"] is None
    assert [c[0] for c in calls] == ["bench"]


def test_run_job_caches_run_inputs_by_key(monkeypatch) -> None:
    """The reference inputs cross the pipe once per child: a job carrying key + inputs
    caches them, later key-only jobs reuse the cache, and a key the (respawned) child
    doesn't hold raises the typed cache-miss the parent retries on."""
    from types import SimpleNamespace

    import pytest

    import emmy.compiler.backend.cuda._bench_worker as worker_mod
    import emmy.compiler.backend.cuda.backend as backend_mod
    import emmy.compiler.backend.cuda.program as program_mod
    from emmy.compiler.backend.cuda._bench_worker import InputsCacheMissError, _run_job

    seen_inputs: list = []

    class _FakeBackend:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, graph, *, input_data=None, taps=()):
            seen_inputs.append(input_data)
            return SimpleNamespace(outputs={"n0": [1.0]}), None

    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr(program_mod, "benchmark_program", lambda graph, **kwargs: SimpleNamespace(captured=True))
    monkeypatch.setattr(worker_mod, "_RUN_INPUTS_CACHE", {})

    inputs = {"x": [0.0]}
    asyncio.run(_run_job({"graph": Graph(), "torch_spec": None, "run_inputs": inputs, "run_inputs_key": "K", "kwargs": {}}))
    asyncio.run(_run_job({"graph": Graph(), "torch_spec": None, "run_inputs": None, "run_inputs_key": "K", "kwargs": {}}))
    assert seen_inputs == [inputs, inputs]  # second job ran on the cached set
    with pytest.raises(InputsCacheMissError):
        asyncio.run(_run_job({"graph": Graph(), "torch_spec": None, "run_inputs": None, "run_inputs_key": "OTHER", "kwargs": {}}))


@pytest.mark.parametrize("pinned_layout", ["source", "folded"])
def test_run_job_binds_a_weight_the_pinned_row_reads_in_the_other_layout(monkeypatch, pinned_layout) -> None:
    """A pinned row replays the greedy lowering's inputs. When the row reads a weight in the other layout than the
    greedy (``w__source`` beside ``w``), that weight is bound from the greedy's, transposed, never left unbound: an
    unbound weight runs as zeros and the row's output reads 0."""
    from types import SimpleNamespace

    import numpy as np

    import emmy.compiler.backend.cuda.backend as backend_mod
    import emmy.compiler.backend.cuda.program as program_mod
    from emmy.compiler.backend.cuda._bench_worker import _run_job
    from emmy.compiler.graph import Tensor
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.frontend.ir import TransposeOp

    seen: list = []

    class _FakeBackend:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, graph, *, input_data=None, taps=()):
            seen.append(input_data)
            return SimpleNamespace(outputs={}), None

    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr(program_mod, "benchmark_program", lambda graph, **kwargs: SimpleNamespace(captured=True))

    source = np.arange(32, dtype=np.float32).reshape(4, 8)  # the checkpoint's storage; the folded layout is its transpose
    folded = ConstantOp(name="w", load_ops=(TransposeOp((-2, -1)),), source_path="w", source_shape=(4, 8))
    layouts = {"folded": ("w", folded, (8, 4), source.T), "source": ("w__source", ConstantOp(name="w", source_path="w"), (4, 8), source)}
    name, op, shape, want = layouts[pinned_layout]
    greedy_name, _, _, greedy_value = layouts["folded" if pinned_layout == "source" else "source"]
    pinned = Graph()
    pinned.add_node(op, [], Tensor(name, shape, "f32"), node_id=name)
    asyncio.run(_run_job({"graph": pinned, "torch_spec": None, "run_inputs": {greedy_name: greedy_value}, "kwargs": {}}))
    np.testing.assert_array_equal(seen[0][name], want)


def test_benchmark_pinned_isolated_async_ships_inputs_once_and_retries_on_miss() -> None:
    """Parent side of the input cache: the first row sends the inputs, later rows send the
    key alone, and a cache-miss job error (the child respawned after the key was tracked)
    retries once with the inputs included."""
    from emmy.compiler.backend.cuda.program import BenchWorkerJobError, benchmark_pinned_isolated_async

    sent: list = []

    class _FakeWorker:
        def __init__(self) -> None:
            self.cached_input_keys: set[str] = set()
            self.fail_next = False

        async def run_job(self, req, *, wall_timeout_s):
            sent.append(req)
            if self.fail_next:
                self.fail_next = False
                raise BenchWorkerJobError("bench worker error: run_inputs 'K' not cached", cache_miss=True)
            return {"result": "B", "run_outputs": {"o": 1}}

    worker = _FakeWorker()
    inputs = {"x": [0.0]}

    def _row():
        return asyncio.run(
            benchmark_pinned_isolated_async(
                "G", worker=worker, wall_timeout_s=1.0, run_inputs=inputs, run_inputs_key="K", warmup=1, num_iters=1
            )
        )

    _row()
    assert sent[-1]["run_inputs"] == inputs  # first row ships the inputs
    _row()
    assert sent[-1]["run_inputs"] is None and sent[-1]["run_inputs_key"] == "K"  # later rows send the key alone
    worker.fail_next = True  # child respawned since the key was tracked
    bench, outputs = _row()
    assert sent[-2]["run_inputs"] is None and sent[-1]["run_inputs"] == inputs  # miss → one retry with the inputs
    assert bench == "B" and outputs == {"o": 1}


async def test_cuda_backend_pinned_bench_keeps_default_warmup(monkeypatch) -> None:
    import emmy.compiler.backend.cuda.program as program_mod
    from emmy.compiler.backend.cuda.backend import CudaBackend

    seen = {}

    async def _fake_pinned(compiled, **kwargs):
        seen.update(compiled=compiled, **kwargs)
        return "bench", None

    monkeypatch.setattr(program_mod, "benchmark_pinned_isolated_async", _fake_pinned)
    backend = CudaBackend()
    worker = object()
    monkeypatch.setattr(backend, "_async_worker", lambda: worker)

    result = await backend.bench_pinned_async("G")

    assert result == ("bench", None)
    assert seen["worker"] is worker
    assert seen["warmup"] == 5
    assert seen["num_iters"] == 20


def test_run_job_trace_args_accuracy_gates_the_bench(monkeypatch) -> None:
    """A ``trace_args`` job with ``accuracy``: the child binds the rebuilt module's real
    inputs, runs the emmy program on them, and compares vs eager. A numeric failure ships
    the verdict back WITHOUT benching (the parent aborts on it — a latency table for a
    miscompiling program is meaningless); a pass with ``want_ref`` returns that run's
    ``(inputs, outputs)`` as the pinned rows' wrong-answer reference."""
    from types import SimpleNamespace

    import emmy.commands.compile as compile_mod
    import emmy.compiler.backend.cuda.backend as backend_mod
    from emmy.compiler.backend.cuda._bench_worker import _run_job

    class _FakeBackend:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, graph, *, input_data=None, taps=()):
            return SimpleNamespace(outputs={"n0": [2.0]}), None

    benched: list = []

    async def _fake_full_model(module, args_t, kwargs, graph, backend, *, warmup, iters, bench_backends, input_data=None):
        benched.append(graph)
        return {"Emmy": 1.0}, SimpleNamespace(captured=True), True

    monkeypatch.setattr(compile_mod, "load_or_trace", lambda ns: (None, None, (object(), (), {})))
    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr("emmy.compiler.loader.binder.bind_inputs", lambda g, m, a, k, checkpoint=None: {"x": [0.0]})
    monkeypatch.setattr("emmy.compiler.backend.correctness.eager_output", lambda m, a, k: "EAGER")
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_full_model_real", _fake_full_model)

    req = {
        "graph": "G",
        "torch_spec": ("trace_args", {}),
        "bench_backends": "emmy",
        "warmup": 1,
        "iters": 2,
        "accuracy": True,
        "want_ref": True,
    }

    monkeypatch.setattr("emmy.compiler.backend.correctness.check_accuracy", lambda outs, eager: "accuracy check failed vs eager: output n0")
    resp = asyncio.run(_run_job(dict(req)))
    assert resp["accuracy_error"] is not None and resp["result"] is None and not benched

    monkeypatch.setattr("emmy.compiler.backend.correctness.check_accuracy", lambda outs, eager: None)
    resp = asyncio.run(_run_job(dict(req)))
    assert resp["accuracy_error"] is None and resp["run_io"] == ({"x": [0.0]}, {"n0": [2.0]})
    assert benched and resp["results"] == {"Emmy": 1.0}


def test_run_job_trace_args_want_ref_without_eager_accuracy(monkeypatch) -> None:
    """Quantized ``--code --ab`` disables eager accuracy but still needs the greedy
    Emmy run on identical inputs as the candidate rows' wrong-answer reference."""
    from types import SimpleNamespace

    import emmy.commands.compile as compile_mod
    import emmy.compiler.backend.cuda.backend as backend_mod
    from emmy.compiler.backend.cuda._bench_worker import _run_job

    class _FakeBackend:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, graph, *, input_data=None, taps=()):
            return SimpleNamespace(outputs={"n0": [2.0]}), None

    async def _fake_full_model(module, args_t, kwargs, graph, backend, *, warmup, iters, bench_backends, input_data=None):
        return {"Emmy": 1.0}, SimpleNamespace(captured=True), True

    monkeypatch.setattr(compile_mod, "load_or_trace", lambda ns: (None, None, (object(), (), {})))
    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr("emmy.compiler.loader.binder.bind_inputs", lambda g, m, a, k, checkpoint=None: {"x": [0.0]})
    monkeypatch.setattr("emmy.compiler.backend.correctness.eager_output", lambda *args: pytest.fail("eager accuracy must stay disabled"))
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_full_model_real", _fake_full_model)

    resp = asyncio.run(
        _run_job(
            {
                "graph": "G",
                "torch_spec": ("trace_args", {}),
                "bench_backends": "emmy",
                "warmup": 1,
                "iters": 2,
                "accuracy": False,
                "want_ref": True,
            }
        )
    )

    assert resp["accuracy_error"] is None
    assert resp["run_io"] == ({"x": [0.0]}, {"n0": [2.0]})
    assert resp["results"] == {"Emmy": 1.0}


def test_run_job_trace_args_strict_accuracy_records_direct_proof(monkeypatch) -> None:
    """Model-ID runs use the same strict eager proof as runnable frontend IR, and hand the pinned rows eager's outputs
    as their reference: a strict row is held to eager directly, not to the greedy pick."""
    from types import SimpleNamespace

    from emmy.compiler.backend.cuda import _bench_worker

    module = object()
    monkeypatch.setattr(
        "emmy.commands.compile.load_or_trace",
        lambda _args: (object(), "slug", (module, (), {})),
    )
    monkeypatch.setattr("emmy.compiler.loader.binder.bind_inputs", lambda *_args, **_kwargs: {"x": [0.0]})
    monkeypatch.setattr("emmy.compiler.backend.correctness.eager_output", lambda *_args, **_kwargs: ([9.0],))
    monkeypatch.setattr(
        "emmy.compiler.backend.correctness.strict_correctness_proof",
        lambda outputs, eager: {
            "status": "pass",
            "reference": "eager",
            "rtol": 1e-3,
            "atol": {"o": 1e-3},
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "max_rel_error": 0.0,
        },
    )

    class Backend:
        def __init__(self, **_kwargs):
            pass

        def run(self, *_args, **_kwargs):
            return SimpleNamespace(outputs={"n0": [2.0]}), None

    monkeypatch.setattr("emmy.compiler.backend.cuda.backend.CudaBackend", Backend)

    async def fake_bench(*_args, **_kwargs):
        return {"Eager PyTorch": 2.0, "Emmy": 3.0}, SimpleNamespace(captured=True), True

    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_full_model_real", fake_bench)
    request = {
        "graph": object(),
        "torch_spec": ("trace_args", {"input": "org/model"}),
        "strict_accuracy": True,
        "accuracy": False,
        "want_ref": False,
        "warmup": 0,
        "iters": 1,
        "bench_backends": "eager,emmy",
    }
    resp = asyncio.run(_bench_worker._run_job(request))
    assert resp["accuracy_error"] is None
    assert resp["correctness"]["status"] == "pass"
    assert resp["results"] == {"Eager PyTorch": 2.0, "Emmy": 3.0}
    assert resp["run_io"] is None
    resp = asyncio.run(_bench_worker._run_job({**request, "want_ref": True}))
    assert resp["run_io"] == ({"x": [0.0]}, {"n0": [9.0]})


@pytest.mark.parametrize("strict", [False, True])
def test_worker_returns_a_throwing_torch_reference_error(monkeypatch, strict) -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch

    from emmy.compiler.backend import torch_ref
    from emmy.compiler.backend.cuda import _bench_worker
    from emmy.compiler.backend.cuda import backend as backend_mod
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.frontend.ir import ReshapeOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,)), node_id="x")
    graph.add_node(ReshapeOp((3,)), ["x"], Tensor("out", (3,)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    class FakeBackend:
        def __init__(self, **_kwargs):
            pass

        def run(self, _graph, **_kwargs):
            return SimpleNamespace(outputs={"out": np.ones(3)}, time_ms=1.0), None

        async def benchmark_async(self, _graph, **_kwargs):
            return BenchmarkResult(time_ms=1.0, captured=True)

    monkeypatch.setattr(backend_mod, "CudaBackend", FakeBackend)
    to_cuda = "emmy.compiler.backend.cuda.compare.to_cuda_tensor"
    monkeypatch.setattr(to_cuda, lambda arr, dtype: torch.as_tensor(arr, dtype=torch_ref.torch_dtype(dtype)))
    response = asyncio.run(
        _bench_worker._run_job(
            {
                "graph": graph,
                "torch_spec": ("frontend_graph", graph),
                "bench_backends": "emmy",
                "warmup": 1,
                "iters": 1,
                "seed": 0,
                "want_ref": True,
                "strict_accuracy": strict,
            }
        )
    )

    assert "shape '[3]' is invalid for input of size 4" in response["accuracy_error"]
    assert response["run_io"] is None and response["torch_available"] is False


def test_embedded_reference_survives_later_greedy_timing_failure(monkeypatch) -> None:
    """A completed Loop reference remains usable, but its failed greedy timing remains explicit."""
    from emmy.compiler.backend.cuda import _bench_worker
    from emmy.compiler.backend.cuda import backend as backend_mod

    class _FakeBackend:
        def __init__(self, **_kwargs):
            pass

    async def _reference_then_fail(*_args, ref_out, ref_us_out, **_kwargs):
        ref_out.append(({"x": [1.0]}, {"y": [2.0]}))
        ref_us_out.append(4_000_000.0)
        raise RuntimeError("repeated greedy timing crossed the watchdog")

    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_lowered_vs_torch", _reference_then_fail)
    response = asyncio.run(
        _bench_worker._run_job(
            {
                "graph": "LOOP",
                "torch_spec": ("frontend_graph", None),
                "bench_backends": "emmy",
                "warmup": 5,
                "iters": 20,
                "seed": 0,
                "want_ref": True,
            }
        )
    )

    assert response["run_io"] == ({"x": [1.0]}, {"y": [2.0]})
    assert response["reference_run_us"] == 4_000_000.0
    assert response["greedy_error"] == "RuntimeError: repeated greedy timing crossed the watchdog"
    assert response["result"] is None and response["results"] is None


@pytest.mark.parametrize("kind", ["frontend_graph", "trace_args"])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("initial", [(True, True), (False, False)])
def test_a_strict_job_times_torch_with_its_defaults(monkeypatch, request, kind, fails, initial) -> None:
    """Only the eager forward the outputs are checked against gives up Torch's reduced-precision sums. What is timed is
    the library a user runs, so the same job times the same Torch with ``--strict`` and without, and a job that fails
    leaves the next one Torch as it was."""
    import contextlib
    from types import SimpleNamespace

    import numpy as np
    import torch

    from emmy.compiler.backend import correctness
    from emmy.compiler.backend.cuda import _bench_worker
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.tensor import Tensor

    matmul = torch.backends.cuda.matmul
    for dtype in ("fp16", "bf16"):
        flag = f"allow_{dtype}_reduced_precision_reduction"
        before = getattr(torch._C, f"_get_cublas_{flag}")()
        request.addfinalizer(lambda flag=flag, before=before: setattr(matmul, flag, before))
        setattr(matmul, flag, initial if hasattr(matmul, f"{flag}_split_k") else initial[0])

    def reduces() -> tuple:
        flags = [f"allow_{dtype}_reduced_precision_reduction" for dtype in ("fp16", "bf16")]
        return tuple((getattr(matmul, flag), getattr(matmul, f"{flag}_split_k", initial[1])) for flag in flags)

    defaults, full = (initial, initial), ((False, initial[1]),) * 2
    seen: dict[str, tuple] = {}

    def checked(*_args, **_kwargs):
        seen["checked"] = reduces()
        return torch.ones(1)

    async def timed(*_args, **_kwargs):
        seen["timed"] = reduces()
        if fails:
            raise RuntimeError("comparison failed")
        bench = SimpleNamespace(captured=True)
        return ({}, bench, True) if kind == "trace_args" else ({}, bench, True, True, None, None, None)

    graph, outputs = Graph(), {"y": np.ones(1, np.float32)}
    graph.add_node(InputOp(), [], Tensor("y", (1,)), node_id="y")
    graph.outputs = ["y"]
    backend = SimpleNamespace(run=lambda *_args, **_kwargs: (SimpleNamespace(outputs=outputs), None))
    monkeypatch.setattr("emmy.compiler.backend.cuda.backend.CudaBackend", lambda **_kwargs: backend)
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_lowered_vs_torch", timed)
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_full_model_real", timed)
    monkeypatch.setattr("emmy.commands.compile.load_or_trace", lambda _args: (object(), "slug", (object(), (), {})))
    monkeypatch.setattr("emmy.compiler.loader.binder.bind_inputs", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(correctness, "eager_output", checked)
    job = {
        "graph": graph,
        "torch_spec": (kind, "FRONTEND" if kind == "frontend_graph" else {}),
        "bench_backends": "eager,emmy",
        "warmup": 1,
        "iters": 1,
        "seed": 0,
        "strict_accuracy": True,
    }
    with pytest.raises(RuntimeError, match="comparison failed") if fails else contextlib.nullcontext():
        asyncio.run(_bench_worker._run_job(job))
    assert seen["timed"] == reduces() == defaults
    if kind == "frontend_graph":
        # The proof of a kernel runs its own eager forward, ahead of the timed ones.
        monkeypatch.setattr("emmy.compiler.backend.torch_ref.build_callable", lambda *_args, **_kwargs: (checked, ()))
        assert correctness.strict_eager_proof(graph, {}, outputs, graph, {})[0]["status"] == "pass"
    assert seen["checked"] == full and reduces() == defaults


def test_frontend_graph_worker_returns_execution_symbolic_environment(monkeypatch) -> None:
    from types import SimpleNamespace

    from emmy.compiler.backend.cuda import _bench_worker
    from emmy.compiler.backend.cuda import backend as backend_mod

    class _FakeBackend:
        def __init__(self, **_kwargs):
            pass

    async def _fake_compare(*_args, sym_env_out, **_kwargs):
        sym_env_out.append({"num_tokens": 32})
        return {"Emmy": 1.0}, SimpleNamespace(captured=True), False, True, None

    monkeypatch.setattr(backend_mod, "CudaBackend", _FakeBackend)
    monkeypatch.setattr("emmy.compiler.backend.cuda.compare.bench_lowered_vs_torch", _fake_compare)

    response = asyncio.run(
        _bench_worker._run_job(
            {
                "graph": "LOWERED",
                "torch_spec": ("frontend_graph", "FRONTEND"),
                "bench_backends": "emmy",
                "warmup": 1,
                "iters": 1,
                "seed": 0,
            }
        )
    )

    assert response["sym_env"] == {"num_tokens": 32}


@requires_cuda
def test_worker_hang_is_sigkilled_not_wedged() -> None:
    import asyncio

    import pytest

    worker = _HangWorker()
    t0 = time.time()
    # The child launches an infinite kernel and never responds; the parent must SIGKILL it at the
    # 3 s wall budget and raise — not block forever (the pre-isolation in-process failure mode).
    with pytest.raises(RuntimeError, match="wall budget"):
        asyncio.run(worker.run_job({"graph": None, "torch_spec": None, "kwargs": {}}, wall_timeout_s=3.0))
    elapsed = time.time() - t0
    assert elapsed < 30.0, f"run_job took {elapsed:.1f}s — the wall-timeout SIGKILL did not fire promptly"
    assert worker.proc is None, "the hung worker must be killed and its handle released"


async def test_worker_applies_each_requested_fast_math_policy(monkeypatch):
    from emmy.compiler.backend import BenchmarkResult
    from emmy.compiler.backend.cuda import _bench_worker, program
    from emmy.compiler.pipeline.search.space import precision_pins

    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    seen = []

    def whole_kernel() -> tuple[bool, bool]:
        pins = precision_pins()
        return pins["FLUSH_TO_ZERO"], pins["CONTRACT_FMA"]

    def benchmark(*args, **kwargs):
        seen.append(whole_kernel())
        return BenchmarkResult(time_ms=1, min_ms=1, num_launches=1, per_launch=[])

    monkeypatch.setattr(program, "benchmark_program", benchmark)
    for enabled in (False, True, False):
        await _bench_worker._run_job({"graph": None, "kwargs": {}, "precision": precision_pins({"FAST_MATH": enabled})})
        assert whole_kernel() == (True, True)
    precision = precision_pins({"FAST_MATH": False, "FLUSH_TO_ZERO": True, "CONTRACT_FMA": False})
    await _bench_worker._run_job({"graph": None, "kwargs": {}, "precision": precision})
    assert seen == [(False, True), (True, True), (False, True), (True, False)]


def test_unsupplied_inputs_fill_with_seeded_normal_values() -> None:
    """A bench with no inputs times seeded normal values, not a short periodic ramp: a kernel's
    cost can depend on its values, and the ramp drove a layer's softmax rows into the IEEE
    division's slow path. Each buffer draws its own stream, deterministically."""
    import numpy as np

    from emmy.compiler.backend.binding import host_bytes
    from emmy.compiler.backend.plan import BufferSpec
    from emmy.compiler.dim import Dim
    from emmy.compiler.dtype import F16

    def fill(name: str) -> np.ndarray:
        buf = BufferSpec(name=name, shape=(Dim(4096),), dtype=F16, role="input")
        return np.frombuffer(host_bytes(buf, (4096,), None, {}), dtype=np.float16)

    x = fill("x")
    assert np.array_equal(x, fill("x")), "the fill is deterministic"
    assert not np.array_equal(x, fill("w")), "each buffer draws its own stream"
    assert np.isfinite(x).all() and 0.8 < float(x.astype(np.float32).std()) < 1.2
    assert not np.array_equal(x[:101], x[101:202]), "no short period"


def test_the_schedules_of_one_kernel_start_from_bytes_made_once_outside_the_gpu_lock(monkeypatch) -> None:
    """Every schedule of a kernel reads the same inputs, and drawing or converting a large weight takes seconds: the
    bytes are made once, before the card is taken, and stay only until another kernel's are made. An array its owner may
    still write is converted again."""
    import contextlib

    import numpy as np

    from emmy.compiler.backend import gpu_lock
    from emmy.compiler.backend.binding import host_bindings
    from emmy.compiler.backend.cuda import program
    from emmy.compiler.backend.plan import BufferSpec, ExecutionPlan
    from emmy.compiler.dim import Dim
    from emmy.compiler.dtype import F16

    def plan(*names: str, size: int = 64) -> ExecutionPlan:
        buffers = [BufferSpec(name=name, shape=(Dim(size),), dtype=F16, role="input") for name in names]
        return ExecutionPlan("cuda", list(names), [], buffers, {}, {}, [], {})

    weight, state = (np.random.default_rng(1).standard_normal(64, dtype=np.float32) for _ in range(2))
    weight.setflags(write=False)
    kept: dict = {}
    first = host_bindings(plan("x", "w", "s"), {"w": weight, "s": state}, {}, kept=kept)
    assert first == host_bindings(plan("x", "w", "s"), {"w": weight, "s": state}, {})
    state[:] = 0
    again = host_bindings(plan("x", "w", "s"), {"w": weight, "s": state}, {}, kept=kept)
    assert again["x"] is first["x"] and again["w"] is first["w"] and again["s"] == bytes(128)
    other = host_bindings(plan("x", size=32), {}, {}, kept=kept)
    assert len(other["x"]) == 64 and kept.keys() == {"x"}, "another kernel's inputs take the store"

    @contextlib.contextmanager
    def taken():
        assert program._KEPT_BYTES.keys() == {"x"}
        raise InterruptedError
        yield

    monkeypatch.setattr(program, "_KEPT_BYTES", {})
    monkeypatch.setattr(program, "plan_from_graph", lambda _graph: plan("x"))
    monkeypatch.setattr(gpu_lock, "gpu_lock", taken)
    for launch in (program.run_program, program.benchmark_program):
        with pytest.raises(InterruptedError):
            launch(None)


def test_every_torch_forward_outside_the_timed_loop_holds_the_gpu_lock(monkeypatch) -> None:
    """Two benches with one ``EMMY_GPU_LOCK`` ran at once on a V100 and every side read twice too long: the timed loop
    held the lock, and the reference forward, Inductor's autotune and its warmup did not."""
    import contextlib
    from types import SimpleNamespace

    import torch

    import emmy.commands.compile as compile_mod
    from emmy.compiler.backend import gpu_lock, torch_ref
    from emmy.compiler.backend.cuda import backend as backend_mod
    from emmy.compiler.backend.cuda import compare
    from emmy.compiler.backend.cuda._bench_worker import _run_job
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.tensor import Tensor

    held, seen = [0], []

    @contextlib.contextmanager
    def lock():
        held[0] += 1
        yield
        held[0] -= 1

    def forward(x):
        seen.append(held[0] > 0)
        return x * x

    async def timed(*_args, torch_fns, **_kwargs):
        assert not held[0], "the timed loop takes the lock for itself"
        return dict.fromkeys(torch_fns, 1.0), BenchmarkResult(time_ms=1.0, captured=True), True

    x = torch.arange(8.0)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    graph.add_node(ElementwiseOp("multiply"), ["x", "x"], Tensor("y", (8,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    backend = SimpleNamespace(
        run=lambda _graph, *, input_data, taps=(): (SimpleNamespace(outputs={"y": (x * x).numpy()}, taps={}, time_ms=1.0), None)
    )
    monkeypatch.setattr(gpu_lock, "gpu_lock", lock)
    monkeypatch.setattr(torch, "compile", lambda module, **_kwargs: module)
    monkeypatch.setattr(compare, "to_cuda_tensor", lambda *_args: x)
    monkeypatch.setattr(torch_ref, "build_callable", lambda *_args, **_kwargs: (forward, (x,)))
    monkeypatch.setattr(compare, "_bench_interleaved", timed)
    results, *_ = asyncio.run(
        compare.bench_lowered_vs_torch(graph, graph, backend, seed=0, do_bench=True, warmup=2, iters=1, bench_backends="eager,tcompile")
    )
    assert results.keys() == {"Eager PyTorch", "torch.compile"}
    assert len(seen) == 1 + 7 + 2 and all(seen), "the reference, torch.compile's warmup and its check"

    monkeypatch.setattr(compile_mod, "load_or_trace", lambda _ns: (None, None, (forward, (x,), {})))
    monkeypatch.setattr(backend_mod, "CudaBackend", lambda **_kwargs: backend)
    monkeypatch.setattr("emmy.compiler.loader.binder.bind_inputs", lambda *_args, **_kwargs: {"x": x.numpy()})
    monkeypatch.setattr("emmy.compiler.backend.correctness.eager_output", lambda module, args, _kwargs: module(*args))
    seen.clear()
    request = {"graph": graph, "torch_spec": ("trace_args", {}), "bench_backends": "eager", "warmup": 1, "iters": 1, "accuracy": True}
    monkeypatch.setattr(compare, "bench_full_model_real", lambda *args, **kwargs: timed(torch_fns=("eager",)))
    asyncio.run(_run_job(request))
    assert seen == [True]


def test_a_kernel_alone_reads_what_the_kernels_ahead_store() -> None:
    """One kernel of a program is benched on what the kernels ahead of it computed: one draw of an input both read, and no
    value of their buffers drawn. Where one of them hangs, nothing of the kernel ran, and the worker's context is lost."""
    from types import SimpleNamespace

    import numpy as np

    from emmy.compiler.backend.cuda._bench_worker import _hung
    from emmy.compiler.backend.cuda.compare import bench_lowered_vs_torch
    from emmy.compiler.backend.cuda.program import HungKernelError, KernelAheadError
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.tensor import Tensor

    def program(reads: tuple[str, ...], out: str) -> Graph:
        graph = Graph()
        for name in reads:
            graph.add_node(InputOp(), [], Tensor(name, (8,)), node_id=name)
        graph.add_node(ElementwiseOp("multiply"), [reads[0], reads[-1]], Tensor(out, (8,)), node_id=out)
        graph.inputs, graph.outputs = list(reads), [out]
        return graph

    ran: list[dict] = []

    class Backend:
        def run(self, graph, *, input_data, taps=()):
            ran.append(input_data)
            a, b = (input_data[name] for name in graph.nodes[graph.outputs[0]].inputs)
            return SimpleNamespace(outputs={graph.outputs[0]: a * b}, taps={}, time_ms=1.0), None

    def bench(backend):
        ahead, alone = program(("x",), "squares"), program(("squares", "x"), "out")
        kwargs = {"seed": 0, "do_bench": False, "warmup": 0, "iters": 1, "bench_backends": "emmy", "ahead": (ahead,)}
        asyncio.run(bench_lowered_vs_torch(None, alone, backend, **kwargs))

    bench(Backend())
    (first, second) = ran
    assert first.keys() == {"x"} and second.keys() == {"squares", "x"}
    assert second["x"] is first["x"] and np.array_equal(second["squares"], first["x"] ** 2)

    class Hanging(Backend):
        def run(self, graph, **kwargs):
            raise HungKernelError("kernel 'ahead' did not complete")

    with pytest.raises(KernelAheadError, match="'ahead' did not complete") as hung:
        bench(Hanging())
    assert _hung(hung.value)


@requires_cuda
def test_compare_times_torch_compile_on_a_quantized_twin_after_emmy() -> None:
    """A twin that rounds a computed value into a quantized format holds torch.compile to no elementwise verdict (two
    correct evaluations land codes apart) and may trip a device-side assert in its quantize: the column is built and
    timed in a window of its own after Emmy's, so a failure there costs the record only that column."""
    from emmy.commands.run import _detect_stage, _passes_after_stage
    from emmy.compiler.backend.correctness import quantized_twin
    from emmy.compiler.dtype import F8E4M3, F16
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.pipeline import Pipeline

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (64, 128), F16), node_id="x")
    g.add_node(ElementwiseOp(op="to_f8e4m3"), ["x"], Tensor("x_bits", (64, 128), F8E4M3), node_id="x_bits")
    g.add_node(ElementwiseOp(op="from_f8e4m3"), ["x_bits"], Tensor("y", (64, 128), F16), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    fe = g.copy()
    assert quantized_twin(fe)
    tail = _passes_after_stage(_detect_stage(g))
    lowered = Pipeline.build(tail).run(g) if tail else g

    response = _compare_in_worker(lowered, fe, "eager,tcompile,emmy")
    results = response["results"]
    assert response["torch_available"] and response["result"] is not None and response["accuracy_error"] is None
    assert results.get("Emmy", 0) > 0 and results.get("Eager PyTorch", 0) > 0, results
    assert results.get("torch.compile", 0) > 0, results
