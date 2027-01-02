"""A timed launch must raise ``HungKernelError`` *promptly* on a real hung kernel.

This is the device-side half of the "bench must not get stuck" fix (the control-flow half —
``_run_bench`` skipping the per-kernel sweep once the device is poisoned — is covered CUDA-free
in ``tests/compiler/cli/test_tune_bench_hung_kernel.py``). Here we launch a genuinely
non-terminating kernel and assert the runtime's event wait gives up at its deadline and raises,
rather than blocking forever the way a plain ``cudaDeviceSynchronize`` would.

Run in a subprocess: an infinite kernel poisons the device for the rest of the process, so we
isolate it (like ``test_bench_worker_recovery``) and let process exit tear the context down.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from tests.compiler.helpers import requires_cuda

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@requires_cuda
def test_timed_launch_raises_hungkernelerror_promptly() -> None:
    # Child: launch a kernel that spins on a volatile global flag that is never set, through the
    # runtime's timed launch with a 500 ms deadline. The volatile read keeps the compiler from
    # eliding the (otherwise UB, side-effect-free) infinite loop, so the kernel never finishes —
    # a blocking sync would hang forever; the deadline must instead raise HungKernelError well
    # before our 30 s parent timeout. HUNG_OK + exit 0 is the success signal.
    # ``os._exit`` (not ``sys.exit``) on the way out: destroying a CUDA context that still has a
    # running kernel blocks on it, so a normal exit would hang here even though the wait
    # already returned. The hard exit skips that teardown; the OS reclaims the context and the
    # driver kills the kernel. ``flush=True`` because os._exit doesn't flush Python buffers.
    child = """
        import os
        from emmy.compiler.backend.cuda.program import CompiledProgram, HungKernelError
        from emmy.compiler.backend.plan import BufferSpec, ExecutionPlan, KernelSpec, LaunchSpec
        from emmy.compiler.dim import Dim
        from emmy.compiler.dtype import I32

        from emmy.compiler.backend.cuda.device import compute_capability

        major, minor = compute_capability()
        # Spin until f[0] is set, reading it from memory each time.
        source = f'''
        .version {'8.7' if major >= 10 else '7.8'}
        .target sm_{major}{minor}
        .address_size 64
        .visible .entry spin(.param .u64 f)
        {{
            .reg .pred %p;
            .reg .b32 %v;
            .reg .b64 %f;
            ld.param.u64 %f, [f];
            cvta.to.global.u64 %f, %f;
        WAIT:
            ld.volatile.global.u32 %v, [%f];
            setp.eq.u32 %p, %v, 0;
            @%p bra WAIT;
            ret;
        }}
        '''
        plan = ExecutionPlan(
            "cuda", ["f"], [], [BufferSpec("f", (Dim(1),), I32, "input")], {}, {},
            [LaunchSpec("spin", "spin", ("f",), ((1,), (1,), (1,)), ((1,), (1,), (1,)), 0, ())],
            {"spin": KernelSpec(source=source)},
        )
        prog = CompiledProgram.build_from_plan(plan, {"f": [0]})   # never set → the loop never exits
        try:
            prog.executor.time_launch(0, 1, 500.0)
        except HungKernelError:
            print('HUNG_OK', flush=True); os._exit(0)
        print('NO_RAISE', flush=True); os._exit(1)
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(child)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=PROJECT_ROOT,
        text=True,
    )
    try:
        # 30 s is generous headroom over the 500 ms deadline — if the wait were broken (blocking
        # sync behind the hung kernel) this would time out instead.
        out, err = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError("the deadline did not return — the runtime blocked on a hung kernel") from None
    assert proc.returncode == 0 and "HUNG_OK" in out, f"rc={proc.returncode} out={out!r} err={err[-500:]!r}"


@requires_cuda
def test_work_queued_ahead_of_a_launch_is_not_its_time() -> None:
    """A bench times PyTorch and Emmy in turns on one stream, and PyTorch's rounds may take longer than the deadline of a
    launch. The deadline starts when the card reaches the launch, so the wait before it is no hang."""
    import numpy as np
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.tensor import Tensor

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (64,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (64,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    prog = CompiledProgram.build(CudaBackend().compile(graph), {"x": np.ones(64, dtype=np.float32)})
    a = torch.ones(4096, 4096, device="cuda")
    with prog.on_torch_stream():
        prog.executor.time_launch(0, 1, 60_000.0)
        torch.cuda.synchronize()
        for _ in range(400):
            a @ a
        queued = torch.cuda.current_stream().record_event()
        assert not queued.query()
        prog.executor.time_launch(0, 1, 50.0)
        assert queued.query()
