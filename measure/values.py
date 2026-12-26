"""Hold the normal form of every kernel with a named size to the kernel's values, at every size up to the bound.

    python measure/values.py OUT.json [--jobs N] [--part K/N] [--steps STEPS]

A kernel and its form are run by the answer tests' host run (`Run`), over made-up numbers and again with some cells
infinite. `EMMY_SOLVER_DUMP` and `EMMY_SOLVER_DUMP_FOLLOWED`, where set, have the solver's tables of these kernels written
on the way."""

import argparse
import json
import math
import multiprocessing
import multiprocessing.connection
import os
import sys
import time
import traceback

from sized import SIZE, WRITTEN, at_size, given, made, ranged

from emmy.compiler.ir.stmt import Load, Write, parse_body
from tests.compiler.forms import test_forms
from tests.compiler.forms.kernels import _FLOATS, STARTED, Run, _place, cell
from tests.compiler.helpers import afresh

SECONDS = 15  # how long the runs of one kernel go on


class TooLong(Exception):
    """The kernel runs more statements than are run here."""


class Sized(Run):
    """The run, which also reads back what the kernel stores, and has infinities in its buffers where `infinite`. A
    kernel may be given with a reader ahead of the store it reads: `stores` is what the run before this one stored."""

    def __init__(self, kernel, infinite, steps, stores):
        self.infinite, self.left, self.stores = infinite, steps, stores
        self.loaded = set()  # the cells it did not find stored
        super().__init__(kernel)

    def _body(self, kernel, at, types, walk):
        for stmt in kernel:
            self.left -= 1
            if self.left < 0:
                raise TooLong
            super()._body((stmt,), at, types, walk)
            if isinstance(stmt, Load):
                place = _place(stmt.index, at)
                if held := next((held for held in (self.stored, self.stores) if (stmt.input, place) in held), None):
                    at[stmt.names[0]] = held[stmt.input, place]
                    continue
                self.loaded.add((stmt.input, place))
                if self.infinite and (stmt.dtype is None or stmt.dtype.name in _FLOATS) and cell(stmt.input, place) % 10 < 3:
                    at[stmt.names[0]] = math.inf if cell(stmt.input, place) % 2 else -math.inf


def run(text, infinite, steps):
    """The run of a kernel, taken again until each load reads what the kernel stores there."""
    kernel, stores = parse_body(text), {}
    stored = {stmt.output for stmt in kernel.iter() if isinstance(stmt, Write)}
    for _ in range(40):
        held = Sized(kernel, infinite, steps, stores)
        if not any(buffer in stored for buffer, _ in held.read):
            return held
        # Told by their text: no number is not itself.
        if repr(held.stored) == repr(stores):
            return held
        stores = held.stored
    raise ValueError("its stores wait on each other")


def unstored(text, held):
    """The first cell a kernel loads of a buffer it stores and does not store: it is then no whole kernel, since a load
    of a buffer the kernel stores reads what it stores there."""
    buffers = {stmt.output for stmt in parse_body(text).iter() if isinstance(stmt, Write)}
    return next((str(at) for at in sorted(held.loaded) if at[0] in buffers and at not in held.stored), None)


def differs(want, got):
    """The first cell where two runs differ and how, or `None`: `cells` where they store other cells, `infinite` where
    one value is an infinity or no number and the other is not it, `start` where both stand for a maximum of nothing."""
    for cell_ in sorted(want.stored.keys() ^ got.stored.keys()):
        return "cells", str(cell_), want.stored.get(cell_), got.stored.get(cell_)
    soft = None
    for cell_, value in want.stored.items():
        other = got.stored[cell_]
        if value == other or (math.isnan(value) and math.isnan(other)):
            continue
        held = str(cell_), value, other
        if value <= -STARTED and other <= -STARTED or value >= STARTED and other >= STARTED:
            soft = soft or ("start", *held)
        elif not (math.isfinite(value) and math.isfinite(other)):
            # No number: two infinities that cancel, whose sum is what its order left (`Run`).
            if math.isnan(value) or math.isnan(other):
                soft = soft or ("no number", *held)
            else:
                return "infinite", *held
        elif max(abs(value), abs(other)) >= STARTED or abs(value - other) > 1e-4 * max(abs(value), 1.0):
            return "value", *held
    return soft


def outside(want, got):
    """The first buffer the form reads outside what the kernel reads, by the least and the last place of a dimension."""
    for (buffer, dimension), (least, last) in got.read.items():
        start, end = want.read.get((buffer, dimension), (0, -1))
        if least < min(start, 0) or last > end:
            return f"{buffer} dimension {dimension}: {least}..={last}, the kernel {start}..={end}"
    return None


def formed(text, level):
    return test_forms.fused(text) if level == "kernels" else str(afresh(text))


def held(job):
    """One kernel: its form, and at each size how the two runs compare."""
    source, name, level, how, bound, text, steps = job
    label = f"{source}: {name}" + (f", {how} of {bound}" if how else "")
    os.environ["PYTEST_CURRENT_TEST"] = label
    out = {"label": label, "set": source, "name": name, "level": level, "how": how, "bound": bound, "text": text, "sizes": {}}
    out["ranged"] = ranged(text)
    start = time.time()
    try:
        form = formed(text, level)
        out["form"], out["forming"] = form, time.time() - start
    except Exception as error:  # noqa: BLE001 - what the normal form refuses is a finding of its own
        out["refused"] = f"{type(error).__name__}: {str(error)[:300]}"
        return out
    # The ends first: of a kernel too long to run at every size, these are.
    for size in sorted({0, 1, 2, 3, bound - 1, bound} & {*range(bound + 1)}) + [*range(4, bound - 1)] if how else [None]:
        if time.time() - start > SECONDS:
            out["cut short"] = bound + 1 - len(out["sizes"])
            break
        spelled = [text, form] if size is None else [at_size(text, size), at_size(form, size)]
        found = {}
        try:
            for infinite in (False, True):
                try:
                    want = run(spelled[0], infinite, steps)
                except TooLong:
                    raise
                except Exception as error:  # noqa: BLE001 - no valid kernel at this size
                    found["invalid"] = f"{type(error).__name__}: {str(error)[:200]}"
                    break
                if lacks := unstored(spelled[0], want):
                    found["unstored"] = lacks
                got = run(spelled[1], infinite, steps * 4)
                if level == "kernels":
                    # Fusion stores no buffer another of the kernels reads.
                    kept = {buffer for buffer, _ in got.stored}
                    want.stored = {at: value for at, value in want.stored.items() if at[0] in kept}
                fault = differs(want, got)
                if fault:
                    found["infinities" if infinite else "numbers"] = fault
                if not infinite and (beyond := outside(want, got)):
                    found["reads"] = beyond
                found["steps"] = steps - want.left
        except TooLong:
            found["long"] = True
        except Exception as error:  # noqa: BLE001 - the form does not run where the kernel does
            found["form fails"] = f"{type(error).__name__}: {str(error)[:200]}\n{traceback.format_exc()[-400:]}"
        out["sizes"][size if size is not None else "all"] = found
    out["seconds"] = time.time() - start
    return out


def jobs(steps, every, levels):
    seen = set()
    if "written" in levels:
        for name, bound, text in WRITTEN:
            yield "written", name, "body", "loop as written", bound, text, steps
    for source, name, level, text in list(given())[::every]:
        if level not in levels or (level, text) in seen:
            continue
        seen.add((level, text))
        assert SIZE not in text
        # The kernel as it is given: what differs there too is no matter of the size.
        yield source, name, level, "", 0, text, steps
        for how, bound, spelled in made(text):
            # Kernel fusion reads the shape of every buffer, which an extent with no number has not.
            if level == "body" or how.endswith("bounded"):
                yield source, name, level, how, bound, spelled, steps


def worker(pipe):
    while (job := pipe.recv()) is not None:
        pipe.send(held(job))


def takes(process):
    """The megabytes of its own a process holds, on Linux."""
    try:
        size, resident, shared, *_ = map(int, open(f"/proc/{process.pid}/statm").read().split())
    except OSError:
        return 0
    return (resident - shared) * 4096 >> 20


def every(todo, count, seconds, megabytes):
    """What `held` gives of each job, by `count` processes; one that takes longer than `seconds` is stopped and told."""
    # A process forked on Linux shares what is imported; kernel fusion, which starts threads, does not run in one.
    way = "fork" if sys.platform == "linux" and all(job[2] == "body" for job in todo) else "spawn"
    context, todo = multiprocessing.get_context(way), iter(todo)

    def started():
        own, its = context.Pipe()
        process = context.Process(target=worker, args=(its,), daemon=True)
        process.start()
        its.close()
        return own, process

    busy = {}  # the pipe of a process: the process, its job and when it took it
    for own, process in [started() for _ in range(count)]:
        if job := next(todo, None):
            own.send(job)
            busy[own] = process, job, time.time()

    def ended(job, why):
        source, name, level, how, bound, text, _ = job
        return {"label": f"{source}: {name}, {how} of {bound}", "set": source, "name": name, "level": level, "how": how,
                "bound": bound, "text": text, "ranged": ranged(text), "sizes": {}, "stopped": why}  # fmt: skip

    while busy:
        for own in multiprocessing.connection.wait(list(busy), timeout=0.3):
            process, job, _ = busy.pop(own)
            try:
                yield own.recv()
            except EOFError:
                yield ended(job, "memory")
                own, process = started()
            if job := next(todo, None):
                own.send(job)
                busy[own] = process, job, time.time()
            else:
                own.send(None)
        for own, (process, job, since) in list(busy.items()):
            why = "time" if time.time() - since > seconds else "memory" if takes(process) > megabytes else None
            if why:
                process.kill()
                del busy[own]
                yield ended(job, why)
                if job := next(todo, None):
                    own, process = started()
                    own.send(job)
                    busy[own] = process, job, time.time()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--every", type=int, default=1, help="take one of so many of the given kernels")
    parser.add_argument("--steps", type=int, default=200_000, help="the most statements one run of a kernel takes")
    parser.add_argument("--seconds", type=int, default=30, help="the longest one kernel takes, its form and all its runs")
    parser.add_argument("--megabytes", type=int, default=1200, help="the memory one process may take, on Linux")
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["body", "kernels", "written"],
        help="kernels the normal form reads, sets of them fusion joins, and `WRITTEN`",
    )
    args = parser.parse_args()
    os.environ |= {"OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "EMMY_WORKERS": "1"}
    todo = list(jobs(args.steps, args.every, args.levels))
    start = time.time()
    with open(args.out, "w") as out:
        for at, found in enumerate(every(todo, args.jobs, args.seconds, args.megabytes), 1):
            out.write(json.dumps(found) + "\n")
            out.flush()
            if at % 500 == 0:
                print(f"{at}/{len(todo)} {time.time() - start:.0f} s", flush=True)
    print(f"{len(todo)} kernels, {time.time() - start:.0f} s")
