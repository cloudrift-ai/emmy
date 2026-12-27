"""Lower traced programs of a golden to their kernels, and write the questions the decision was asked on the way.

    python measure/questions_lower.py GOLDEN OUT NAME JOBS [INDEX...]

Every program where no index is given. JOBS processes take the programs one at a time, and the memos are emptied after
each, so each is lowered as in a new process. With `EMMY_QUESTIONS_DUMP=OUT/real` in the environment the questions of a
program go to `OUT/real-INDEX.PID`. Writes a JSON line for each to OUT/lowered.NAME: the program, its kernels and how
long the lowering took, or why it failed."""

import json
import multiprocessing
import os
import signal
import sys
import time
from pathlib import Path

from emmy import emmy_ir
from emmy.compiler.pipeline.search.golden.repository import document_of
from tests.compiler.forms.test_normal_form_is_final import _kernels

SECONDS = 600


def _late(*_) -> None:
    raise TimeoutError(f"over {SECONDS} s")


def lower(golden: str, index: int, held: str | None) -> dict:
    if held:
        os.environ["EMMY_QUESTIONS_DUMP"] = f"{held}-{index}"
    signal.signal(signal.SIGALRM, _late)
    line = {"program": index}
    try:
        program = document_of(Path(golden)).program(index)
        emmy_ir._write_questions()
        signal.alarm(SECONDS)
        start = time.perf_counter()
        kernels = _kernels(program)
        line |= {"seconds": time.perf_counter() - start, "kernels": len(kernels)}
    except Exception as error:  # noqa: BLE001 - what fails is reported
        line["failed"] = f"{type(error).__name__}: {error}"[:300]
    signal.alarm(0)
    emmy_ir._write_questions()
    return line


def main() -> None:
    golden, out, name, jobs, *picked = sys.argv[1:]
    left = [int(index) for index in picked] or range(len(json.loads(Path(golden).read_text())["programs"]))
    held = os.environ.get("EMMY_QUESTIONS_DUMP")
    with multiprocessing.get_context("spawn").Pool(int(jobs)) as pool, (Path(out) / f"lowered.{name}").open("a") as file:
        for told in [pool.apply_async(lower, (golden, index, held)) for index in left]:
            file.write(json.dumps(told.get()) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
