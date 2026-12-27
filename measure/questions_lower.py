"""Lower traced programs of a golden to their kernels, and write the questions the decision was asked on the way.

    python measure/questions_lower.py GOLDEN OUT NAME JOBS [INDEX...]

Every program where no index is given. JOBS processes take the programs one at a time, and the memos are emptied after
each, so each is lowered as in a new process. With `EMMY_QUESTIONS_DUMP=OUT/real` in the environment the questions of a
program go to `OUT/real-INDEX.PID`, and a process that is on one question for a minute, or on one program for
`EMMY_QUESTIONS_WHOLE` seconds (600), writes what it has and stops: another takes its place. Writes a JSON line for each
to OUT/lowered.NAME: the program, its kernels and how long the lowering took, or why it failed."""

import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

from emmy import emmy_ir
from emmy.compiler.pipeline.search.golden.repository import document_of
from tests.compiler.forms.test_normal_form_is_final import _kernels

STOPPED = {-9: "stopped: too long on the program or on one question"}


def lower(golden: str, index: int, held: str | None) -> dict:
    if held:
        os.environ["EMMY_QUESTIONS_DUMP"] = f"{held}-{index}"
    line = {"program": index}
    try:
        program = document_of(Path(golden)).program(index)
        emmy_ir._write_questions()
        start = time.perf_counter()
        kernels = _kernels(program)
        line |= {"seconds": time.perf_counter() - start, "kernels": len(kernels)}
    except Exception as error:  # noqa: BLE001 - what fails is reported
        line["failed"] = f"{type(error).__name__}: {error}"[:300]
    emmy_ir._write_questions()
    return line


def work(pipe, golden: str, held: str | None) -> None:
    while (index := pipe.recv()) is not None:
        pipe.send(lower(golden, index, held))


def main() -> None:
    golden, out, name, jobs, *picked = sys.argv[1:]
    left = [int(index) for index in picked] or list(range(len(json.loads(Path(golden).read_text())["programs"])))
    left.reverse()
    held, context, lock = os.environ.get("EMMY_QUESTIONS_DUMP"), multiprocessing.get_context("spawn"), threading.Lock()

    def serve() -> None:
        process = None
        while True:
            with lock:
                if not left:
                    break
                index = left.pop()
            if process is None:
                pipe, theirs = context.Pipe()
                process = context.Process(target=work, args=(theirs, golden, held))
                process.start()
                theirs.close()
            pipe.send(index)
            try:
                line = pipe.recv()
            except EOFError:
                process.join()
                failed = STOPPED.get(process.exitcode, f"stopped, exit code {process.exitcode}")
                line = {"program": index, "failed": failed}
                process = None
            with lock, (Path(out) / f"lowered.{name}").open("a") as file:
                file.write(json.dumps(line) + "\n")
        if process is not None:
            pipe.send(None)
            process.join()

    threads = [threading.Thread(target=serve) for _ in range(int(jobs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
