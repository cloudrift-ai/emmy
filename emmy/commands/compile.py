"""Compile a graph IR through the structural lowering pipeline."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from emmy import config
from emmy.compiler.dim import DEFAULT_SEQ_HINT
from emmy.compiler.loader.synthesize import SCHEMES
from emmy.compiler.pipeline import (
    CUDA_PASSES,
    KERNEL_PASSES,
    LOOP_PASSES,
    TENSOR_PASSES,
    TILE_PASSES,
)
from emmy.compiler.pipeline.rule_diff import PASS_SHORTHAND

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph

logger = logging.getLogger(__name__)


class CommandError(Exception):
    """A command that cannot continue: the message for the user and the exit code. Raised by the helpers ``compile``
    and ``run`` share; the handler logs it and exits."""

    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PinnedRow:
    """One row a bench compiles under its own pins and times beside the greedy pick: a golden row (``record`` set) or
    a hand row (``--ab``, ``--tune``). ``knobs`` is the schedule row, ``pins`` the input regime, ``route`` the
    kernel-set decisions that mint the row's kernel and hold it whole, as a hand pin (``pins.held_whole``),
    ``shape`` a golden row's kernel signature, which the kernel table places it by, and ``dynamic`` the ``--dynamic``
    specs a string source is traced again under."""

    name: str
    knobs: dict = field(default_factory=dict)
    pins: dict = field(default_factory=dict)
    route: dict = field(default_factory=dict)
    shape: object = None
    dynamic: tuple | None = None
    record: object = None

    def replay_knobs(self) -> dict:
        """Every pin that reproduces the row: its regime (a golden row's with each precision gate spelled), its
        route and its schedule."""
        from emmy.compiler.pipeline.knob import tuning_knob_items  # noqa: PLC0415
        from emmy.compiler.pipeline.search.space import precision_pins  # noqa: PLC0415

        pins = dict(self.pins)
        if self.record is not None:
            pins.update(precision_pins(pins))
        return {**pins, **self.route, **dict(tuning_knob_items(self.knobs))}


@dataclass(frozen=True)
class GoldenSelection:
    """What ``--golden PATH`` with ``--realization`` / ``--kernel`` / ``--program`` selects (:func:`resolve_golden_arg`):
    the file (``document``), the program a compile starts from (``graph``: the target kernel's at the row's sizes, a
    kernel's own, or a traced program), the program that computes what a piece named alone reads (``ahead``), its Torch
    twin (``reference``), the files that are the compile's golden
    evidence (``scope``), the named rows (``rows``; none for a traced program or a kernel named without a row), the
    kernel or traced program selected (``kernel``, ``program``), and the rows ``run`` benches as pinned rows
    (``pinned``)."""

    document: object = None
    graph: Graph | None = None
    ahead: Graph | None = None
    reference: Graph | None = None
    scope: list | None = None
    rows: list | None = None
    kernel: int | None = None
    program: int | None = None
    pinned: list[PinnedRow] = field(default_factory=list)


# Each --ir stage maps to (passes to run, formatter). "graph" pretty-prints
# the whole Graph (inputs/constants/nodes/outputs). "kernels" prints just
# the post-lowering per-kernel bodies — dispatching on LoopOp / TileOp /
# CudaOp by type; the syntax itself (``for`` loops vs PTX) disambiguates
# the IR level.
_IR_STAGES = {
    "torch": ([], "graph"),
    "tensor": (TENSOR_PASSES, "graph"),
    "loop": (LOOP_PASSES, "kernels"),
    "tile": (TILE_PASSES, "kernels"),
    "kernel": (KERNEL_PASSES, "kernels"),
    "ptx": (CUDA_PASSES, "kernels"),
}

_DEFAULT_PASSES = LOOP_PASSES

# Single-letter shortcuts for each pass. Passing a contiguous string of
# these letters to --passes is equivalent to the expanded comma list
# (e.g. 'dolft' expands to the full front-to-tile pipeline). The same
# letters are used as the prefix in ``-vv`` diff markers (e.g.
# ``>>> t:005_blockify_launch``); the canonical mapping lives in
# ``compiler/pipeline/rule_diff.PASS_SHORTHAND`` so the engine can build
# the marker names without depending on the CLI layer.
_PASS_SHORTCUTS = {short: full for full, short in PASS_SHORTHAND.items()}


def resolve_tune_db() -> Path:
    """Resolve the autotune SQLite cache path: ``EMMY_TUNE_DB``
    env var → ``~/.cache/emmy/autotune.db``. Same resolution used
    by every CLI command and by :class:`CudaBackend` when constructed with ``tune_db="auto"``. A compile
    creates the file on first use and imports the golden rows in scope into it."""
    return config.tune_db_path()


def add_input_args(parser, *, include_dump_dir: bool = True) -> None:
    """Register the model/IR input arguments shared by compiler commands."""
    parser.add_argument("input", nargs="?", help="HuggingFace model ID or .json IR file. Mutually exclusive with --code.")
    parser.add_argument(
        "--adapter",
        choices=["causal-lm", "dit"],
        default="causal-lm",
        help=(
            "Model trace adapter. ``causal-lm`` preserves the existing HuggingFace text-model path; "
            "``dit`` traces one fixed-shape FP16 Diffusers DiT transformer block (requires --layer)."
        ),
    )
    parser.add_argument(
        "--code",
        "-c",
        help=(
            "Inline Python expression whose last statement is a call. 'torch', 'nn' and 'F' "
            "(torch.nn.functional) are already in scope — no import needed. The callable may be an "
            "nn.Module or a torch function. Full runnable example (SDPA): "
            'emmy compile -c "F.scaled_dot_product_attention('
            'torch.randn(1,8,128,64), torch.randn(1,8,128,64), torch.randn(1,8,128,64), is_causal=True)". '
            "Traces the expression as this command's input. Mutually exclusive with the positional input."
        ),
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Layer index (when input is a model ID). Omit to process the whole model.",
    )
    parser.add_argument(
        "--decoder",
        metavar="PATH",
        default=None,
        help=(
            "Dotted module path of the decoder stack --layer indexes, for a model that holds several "
            "(e.g. 'talker.model' in Qwen3-Omni). Omitted, the model's one text decoder is used."
        ),
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_HINT,
        help=(
            "Sequence length for full-model tracing (default: 512, matching ``DEFAULT_SEQ_HINT``). With "
            "``--dynamic``, only "
            "sizes the example tensors handed to ``torch.export``; the value doesn't appear "
            "in the resulting kernels since torch makes the dim symbolic. The tuner / planner "
            "instead tile a symbolic axis for ``Dim``'s default hint (DEFAULT_SEQ_HINT=512), "
            "emitting a masked tile (ceil-div grid + boundary guard) correct at any runtime size."
        ),
    )
    parser.add_argument(
        "--dynamic",
        action="append",
        default=None,
        metavar="NAME@INPUT:AXIS",
        help=(
            "Make a tensor dim symbolic. Form: ``NAME@INPUT:AXIS`` — axis ``AXIS`` "
            "of the traced input named ``INPUT`` becomes ``Dim(NAME)``. Repeatable for "
            "multiple dynamic dims. Forwards to ``torch.export(..., dynamic_shapes={...})``, "
            "so torch's SymInt propagation determines which downstream tensors carry the "
            "symbolic dim — no value collisions. The compiled CUDA kernel signature gains "
            "an ``int <NAME>`` runtime arg per dim. Example: ``--dynamic seq_len@x:1``."
        ),
    )
    if include_dump_dir:
        parser.add_argument("--dump-dir", default=None, help="Directory to dump intermediate compilation artifacts")

    from emmy.compiler.target import add_target_arg

    add_target_arg(parser)


def add_golden_arg(parser) -> None:
    """Register the golden flags every replaying command shares (``run`` / ``compile`` / ``serve`` spell them
    the same way): ``--golden PATH`` names the golden file whose measured rows
    feed the evidence index INSTEAD of the repository goldens, ``--realization NAME`` selects one
    realization inside it (or, without ``--golden``, inside the live card's repository corpus),
    ``--program N`` takes the file's traced program N as the input instead, ``--strict-evidence`` refuses any
    fork no measurement decides, and ``--pin-route`` (``compile`` / ``run``) compiles the named realization under
    the kernel-set decisions it records."""
    parser.add_argument(
        "--golden",
        metavar="PATH",
        help=(
            "A golden file (working or canonical) whose measured rows are the golden evidence this command deploys "
            "from, instead of the repository goldens: they join the tune DB's rows in the one measured-evidence index "
            "the greedy pick reads. Mutually exclusive with --code / positional input / --ir."
        ),
    )
    parser.add_argument(
        "--realization",
        metavar="NAME",
        help=(
            "Select one realization by exact name or an unambiguous name substring — inside --golden PATH when given, "
            "else inside the live card's repository goldens. The embedded program of that realization is the input; "
            "an ambiguous substring lists the matches and an unknown name lists what is available. With --kernel, "
            "require one exact row name and replay that kernel at its recorded sizes, regime and schedule."
        ),
    )
    parser.add_argument(
        "--strict-evidence",
        action="store_true",
        help=(
            "Fail instead of deploying a prediction: every fork must be decided by a measured row (tune DB "
            "or golden). A kernel nothing measured raises EvidenceError naming it."
        ),
    )
    parser.add_argument(
        "--pin-route",
        action="store_true",
        help=(
            "Compile the named realization under its kernel-set decisions — the cut its route records, the cross-CTA "
            "split its REDUCE spells — as a hand pin, so the kernel set the file describes is the one compiled (how "
            "--record-greedy records a set's pieces). With --program N, the kernel sets the program's rows time, for "
            "every target traced from it. Never a schedule knob. A hand pin of the same seam with another value is "
            "refused."
        ),
    )
    parser.add_argument(
        "--program",
        type=int,
        metavar="N",
        help=(
            "With --golden PATH: the golden's traced program N (its `programs` entry) — the whole layer or serving twin "
            "the file recorded — as the input, its rows the evidence; `run --bench` times it against its Torch twin."
        ),
    )


def resolve_golden_arg(args, *, pins: dict | None = None, explicit: bool = True, document=None) -> GoldenSelection | None:
    """Resolve ``--realization NAME`` (inside ``--golden PATH`` or the live card's repository goldens), ``--kernel
    NAME`` or ``--program N`` to what it selects (:class:`GoldenSelection`), or ``None`` when the command names no
    golden input.

    The pinned rows are the named realization's, except a whole-target latency without a schedule or kernel
    measurement, and under ``--record-greedy`` a row with neither. A whole-file walk passes what it knows: the
    ``document`` it parsed, the input regime (``pins``) of the target's rows it runs, and ``explicit`` false, under
    which a target's measured rows are pinned and proposals and descendant rows are left to the evidence pick.
    Nothing here installs a pin: a measured row reaches its kernel through the evidence pick — except the kernel-set
    decisions that minted it, which the compile pins under ``--pin-route``, or an isolated ``--kernel`` row, whose
    full schedule is pinned (:func:`selected_decisions`).

    ``NAME`` matches an exact row name first, else a name **substring**, and ``args.realization`` becomes the name
    matched. Because compile/run build a single graph, the substring must name **one** kernel. Raises
    :class:`CommandError` on an unknown name (listing the available names), a match spanning several kernels, or a
    conflict with ``--code`` / positional input / ``--ir`` / ``--dynamic``."""
    from emmy.compiler.pipeline.search.golden import GoldenFile, repository  # noqa: PLC0415
    from emmy.compiler.specialize import rehint_program  # noqa: PLC0415

    name = getattr(args, "realization", None)
    golden_file = getattr(args, "golden", None)
    program = getattr(args, "program", None)
    if program is not None:
        # A stored traced program as the input — the whole layer or serving twin the file recorded.
        if not golden_file or name or args.code or args.input:
            raise CommandError(
                "--program N selects a traced program inside --golden PATH and excludes --realization / --code / positional input"
            )
        document = GoldenFile.load(golden_file)
        if not 0 <= program < len(document.programs):
            raise CommandError(f"--program {program}: {golden_file} stores {len(document.programs)} program(s)")
        return GoldenSelection(document=document, graph=document.program(program), scope=[document], program=program)
    if (kernel_name := getattr(args, "kernel", None)) is not None:
        # One kernel as the whole program: its stored body, or its exact tile as its recorded decisions minted it,
        # so its own cut, layout and split forks stay open beside its schedule.
        if not golden_file or args.code or args.input:
            raise CommandError("--kernel NAME selects a kernel inside --golden PATH and excludes --code / positional input")
        from emmy.compiler.pipeline.search.golden.restamp import isolated_program, producing_program  # noqa: PLC0415

        document = GoldenFile.load(golden_file)
        document.identities()  # a kernel's name is computed from its identity: every one at once, on EMMY_WORKERS processes
        found = [k for k in document.kernels if k.name == kernel_name] or [k for k in document.kernels if kernel_name in k.name]
        if len(found) != 1:
            raise CommandError(
                f"--kernel {kernel_name!r} matches {len(found)} kernels.\nKernels: {', '.join(sorted(k.name for k in document.kernels))}"
            )
        rows = None
        if name:
            from emmy.compiler.pipeline.knob import values_equal  # noqa: PLC0415
            from emmy.compiler.pipeline.search.pins import hand_pins  # noqa: PLC0415
            from emmy.compiler.pipeline.search.space import precision_pins  # noqa: PLC0415

            rows = [row for row in document.rows_of(name) if row.kernel == found[0].ref]
            if len(rows) > 1:
                choices = [row.pins | precision_pins(row.pins) | (row.knobs or {}) for row in rows]
                live = hand_pins({key for choice in choices for key in choice})
                rows = [
                    row
                    for row, choice in zip(rows, choices, strict=True)
                    if all(key not in choice or values_equal(key, value, choice[key]) for key, value in live.items())
                ]
            if len(rows) != 1:
                raise CommandError(
                    "--kernel with --realization requires one exact owned row; explicit regime/schedule pins must resolve duplicates"
                )
            bindings = rows[0].bindings
        else:
            bindings = next((row.bindings for row in document.rows if row.kernel == found[0].ref), found[0].bindings)
        try:
            graph = isolated_program(document, found[0], bindings)
        except ValueError as exc:
            raise CommandError(f"--kernel {kernel_name!r}: {exc}") from exc
        ahead = producing_program(document, found[0], bindings)
        return GoldenSelection(document=document, graph=graph, ahead=ahead, scope=[document], rows=rows, kernel=found[0].ref)
    if golden_file and not name:
        raise CommandError("--golden PATH requires --realization NAME here (run --golden PATH alone walks every realization)")
    if not name:
        return None

    # ``compile``'s ``--ir`` is an output STAGE (a key of _IR_STAGES), not an input file — only ``run``'s ``--ir``
    # (a JSON path) conflicts with ``--golden``.
    ir_input = getattr(args, "ir", None)
    if ir_input in _IR_STAGES:
        ir_input = None
    if args.code or args.input or ir_input:
        raise CommandError("--golden is mutually exclusive with --code / positional input / --ir")
    if getattr(args, "dynamic", None):
        raise CommandError("--dynamic is incompatible with --golden (a dynamic golden's spec is part of its config)")

    if golden_file:
        # A multi-target walk hands us the document it already parsed: re-reading a model inventory per target is
        # the difference between minutes and days on a large golden.
        if document is None:
            try:
                document = GoldenFile.load(golden_file)
            except ValueError as exc:
                raise CommandError(str(exc)) from exc
        documents = [document]
    else:
        key = repository.live_gpu_key()
        documents = repository.repository_documents(*key) if key is not None else repository.repository_documents()

    rows = [(document, row) for document in documents for row in document.rows]
    exact = [(document, row) for document, row in rows if row.name == name]
    matches = exact or [(document, row) for document, row in rows if name in row.name]
    if pins is not None:
        # A walk runs a target once per input regime its rows record: only that regime's rows are this run's.
        matches = [(document, row) for document, row in matches if row.pins == pins]
    if not matches:
        raise CommandError(f"unknown golden config {name!r}.\nAvailable: {', '.join(sorted({row.name for _, row in rows}))}")
    distinct = sorted({row.name for _, row in matches})
    if len(distinct) > 1:
        raise CommandError(f"golden {name!r} is ambiguous — matches {len(distinct)} rows: {', '.join(distinct)}\nNarrow it to one.")
    # ``--realization`` accepts an unambiguous substring; working-golden mutation is exact-name only.
    args.realization = distinct[0]
    kernels = {document.kernel(row.kernel).exact_identity for document, row in matches}
    if len(kernels) != 1:
        raise CommandError(f"golden {name!r} resolves to {len(kernels)} different kernels")
    # The same kernel recorded on several cards — an off-card compile searches every repository golden — is one
    # target, and every file that records it is evidence for it.
    document, row = matches[0]
    path = document.path_to(row.kernel)
    target = document.kernel(path[0].parent if path else row.kernel)
    # The Torch twin runs at the row's sizes too: its traced program may be priced at others (a kernel's identity has no
    # sizes, so another program's row can name it).
    reference = document.reference_program(target)
    pinned = [(source, row) for source, row in matches if row.knobs or row.measured or not row.latency]
    if getattr(args, "record_greedy", False):
        # A --record-greedy run writes the greedy pick, never a pinned row. A proposal (a row with no schedule and no
        # measurement, such as a trace inventory's seed) benched beside the pick compiles the arm its route spells (on
        # a whole-target row, the fused kernel) with nothing measured to schedule it, which strict evidence refuses —
        # and that refusal would stop the record.
        pinned = [(source, row) for source, row in pinned if row.knobs or row.measured]
    if not explicit:
        whole = target.exact_identity  # a row of the target itself, in whichever file records it
        pinned = [(source, row) for source, row in matches if row.measured and source.kernel(row.kernel).exact_identity == whole]
    logger.info(
        "[golden] %s%s → kernel %s (%d matching row%s, %d automatic pin%s)",
        name,
        f" from {golden_file}" if golden_file else "",
        target.name,
        len(matches),
        "" if len(matches) == 1 else "s",
        len(pinned),
        "" if len(pinned) == 1 else "s",
    )
    return GoldenSelection(
        document=document,
        graph=document.executable(target, row.bindings),
        reference=reference and rehint_program(reference, row.bindings),
        scope=list({id(other): other for other, _ in matches}.values()),
        rows=[row for _, row in matches],
        pinned=[golden_row(source, row) for source, row in pinned],
    )


def selected_decisions(args, selection: GoldenSelection | None) -> dict:
    """For a named isolated row, its schedule and its kernel held whole (``realize.isolated_pins``); under
    ``--pin-route``, the decisions that mint the named rows — their routes and cross-CTA splits, as one hand pin — so
    the compile takes the kernel set the file describes; empty otherwise, and empty where the rows' routes disagree on a
    seam. For a traced program (``--program N``) the rows are those of every target traced from it that time a kernel
    set, so the whole program compiles under the cuts its file records. A named row that benches as no pinned row (a
    whole-target latency with no schedule and no measurement) pins the decisions that mint the kernel set its latency
    names. The pin is the same hand pin ``EMMY_KNOBS`` publishes, so one already set on a seam with another value is a
    conflict, refused."""
    from emmy.compiler.pipeline.knob import values_equal  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.realize import isolated_pins  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import hand_pins  # noqa: PLC0415

    isolated = bool(getattr(args, "kernel", None) and getattr(args, "realization", None))
    if selection is None or (not isolated and not getattr(args, "pin_route", False)):
        return {}
    decisions = isolated_pins(selection.document, selection.rows[0], selection.graph) if isolated else {}
    samples = [] if isolated else selection.pinned
    routes = [sample.route for sample in samples]
    rows = [] if isolated else [row for row in selection.rows or () if all(row != sample.record for sample in samples)]
    if selection.program is not None:
        # A traced program: the kernel sets its rows timed, for every target traced from it.
        traced = {kernel.ref for kernel in selection.document.kernels if kernel.traced == selection.program}
        rows = [row for row in selection.document.rows if row.kernel in traced and row.latency]
    for source in selection.scope or ():
        for row in rows:
            if row in source.rows:
                timed = dict.fromkeys(ref for latency in (row.latency or {}).values() for ref in latency.kernels)
                # The file stores one kernel per identity, so a re-record that reaches a stored kernel by another route
                # leaves it the child of two decisions: it takes the route of the set the latency timed.
                own = [route for route in source.routing if {route.parent, *route.children} <= timed.keys()]
                routes.extend(_route_pins(source, ref, own) for ref in (timed or {row.kernel: None}))
    for route in routes:
        for key, value in route.items():
            if decisions.setdefault(str(key), str(value)) != str(value):
                return {}
    if selection.program is not None and not decisions:
        raise CommandError(f"--program {selection.program} --pin-route: no row of the program times a kernel set with a cut")
    live = hand_pins(decisions)
    for key, value in decisions.items():
        if key in live and not values_equal(key, live[key], value):
            raise CommandError(f"the named row decides {key}={value} but the hand pin says {key}={live[key]}")
    return decisions


def _route_pins(document, ref: int, preferred=()) -> dict[str, str]:
    """The recorded decisions that mint the kernel ``ref`` points at, each as a pin on the kernel it was taken on: a
    cut as ``PLACE@<parent>/<seam>`` (a bare ``PLACE`` as ``PLACE@<parent>``), a split as ``REDUCE@<parent>``. A
    parent's name is computed from its stored body, the body a fresh lowering gives it, so each pin names the kernel
    the compile meets. A kernel two recorded routes mint takes its path through the ``preferred`` routes first."""
    route = {}
    for decision in document.path_to(ref, preferred):
        route |= kernel_pins(document.kernel(decision.parent).name, decision.arm)
    return route


def kernel_pins(kernel: str, arm: dict) -> dict[str, str]:
    """A kernel-set decision's knobs as pins on the kernel named ``kernel``, which it was taken on."""
    pins = {}
    for key, value in arm.items():
        family, _, site = str(key).partition("@")
        if family == "PLACE":
            key = f"PLACE@{kernel}" + (f"/{site}" if site else "")
        elif family == "REDUCE":
            key = f"REDUCE@{kernel}"
        pins[str(key)] = str(value)
    return pins


def golden_row(document, row) -> PinnedRow:
    """A golden row as the pinned row ``run`` benches and reports: its route is the kernel-set decisions that mint
    its kernel and hold it whole (``pins.held_whole``), its shape the kernel's structural signature. A piece of a split
    is split no further, so its route is the decisions that mint it alone. A target's row with neither a schedule nor a
    measurement names the target, whose kernel set is the evidence's to say: it holds nothing."""
    from emmy.compiler.pipeline.knob import family_of  # noqa: PLC0415
    from emmy.compiler.pipeline.search.dataset import ShapeKey  # noqa: PLC0415
    from emmy.compiler.pipeline.search.features import stamps  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import held_whole  # noqa: PLC0415

    path, kernel = document.path_to(row.kernel), document.kernel(row.kernel).op(row.bindings)
    route = _route_pins(document, row.kernel)
    scheduled = row.knobs or row.measured or (path and row.knobs is not None)
    if scheduled and not any(family_of(key) == "REDUCE" for key in (path[-1].arm if path else ())):
        # A route's pins name the kernels they cut, and a bare fuse beside them would deny those cuts.
        route |= {key: value for key, value in held_whole(document, row, kernel).items() if not path or key != "PLACE"}
    return PinnedRow(
        name=row.name,
        knobs={str(key): str(value) for key, value in (row.knobs or {}).items()},
        pins=dict(row.pins),
        route=route,
        shape=ShapeKey.from_s_features(stamps(kernel)),
        record=row,
    )


def add_quantize_arg(parser) -> None:
    """``--quantize`` — offered by the commands that ACT on it (``compile`` / ``run`` / ``trace``), not by
    every command sharing the input parser. A flag that says it will quantize and does not is
    worse than its absence."""
    parser.add_argument(
        "--quantize",
        choices=SCHEMES,
        default=None,
        help=(
            "Quantize the traced module's linear weights to this scheme before compiling or tracing the result. "
            "Writes a real checkpoint (into --dump-dir when given, else a temp dir whose path is logged) "
            "and runs the ordinary spellers over it, so the program is the one that checkpoint would give. "
            "'nvfp4' declares static 4-bit activations (W4A4, the native block-scaled path); "
            "'nvfp4-w4a16' declares weights only, leaving activations 16-bit; 'fp8-block' is the official FP8 "
            "form (e4m3 weights, one scale per 128x128 block, per-token dynamic e4m3 activations). The weight "
            "side is derived from each tensor; the NVFP4 activation scale is calibrated over the trace's ONE "
            "example input — a real calibration, and a poor one."
        ),
    )


def add_diagnostics_args(parser) -> None:
    """Register the ``-v`` / ``-q`` / diff-rendering args shared by ``compile`` and ``tune``."""
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help=(
            "Increase verbosity. Default (no flag): only the requested IR is printed. "
            "-v: also pass timings and per-rule applied counts. "
            "-vv: also a unified-diff snapshot of every rule application, bracketed by "
            "``>>> <pass>:NNN_rulename`` / ``<<< <pass>:NNN_rulename`` markers (pass shorthands: "
            "d=decomposition, o=optimization, l=lifting, f=fusion, s=stamp, t=tile/lift, "
            "p=tile/cut, h=tile/schedule, k=kernel, c=cuda). "
            "Diffs go to stdout (no ``2>&1`` needed). "
            "Slice one pass: ``... -vv | awk '/^>>> t:/,/^<<< t:/'``. "
            "Slice one rule: ``... -vv | awk '/^>>> t:005/,/^<<< t:005/'``."
        ),
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help=(
            "Quiet mode: log only errors (suppresses INFO / WARNING chatter). For ``tune`` this also "
            "disables the live progress bar; the final per-op / Σ summary still prints. Mutually exclusive with -v."
        ),
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="Colorize the -vv diff body. ``auto`` (default) uses ANSI when stdout is a tty and NO_COLOR is unset.",
    )
    parser.add_argument(
        "--diff-context",
        type=int,
        default=2,
        help="Unified-diff context lines for -vv rule snapshots (default: 2).",
    )
    parser.add_argument(
        "--diff-max-lines",
        type=int,
        default=200,
        help="If a single rule's -vv diff exceeds N lines, fall back to full before/after (default: 200).",
    )


def setup_pipeline_runtime(args) -> None:
    """Apply verbosity, diff-render config, and target overrides from parsed args."""
    from emmy.compiler.pipeline.rule_diff import RuleRenderConfig, set_config, should_use_color
    from emmy.compiler.target import apply_target_arg

    verbose = getattr(args, "verbose", 0)
    if getattr(args, "quiet", False):
        logging.getLogger().setLevel(logging.ERROR)
    elif verbose == 0:
        logging.getLogger().setLevel(logging.WARNING)
    elif verbose == 1:
        logging.getLogger().setLevel(logging.INFO)
    else:
        logging.getLogger().setLevel(logging.DEBUG)

    set_config(
        RuleRenderConfig(
            color=should_use_color(sys.stdout, args.color),
            context=args.diff_context,
            max_lines=args.diff_max_lines,
        )
    )

    apply_target_arg(args)


def register_compile_command(subparsers):
    parser = subparsers.add_parser("compile", help="Compile a model or IR through structural lowering")
    add_input_args(parser)
    add_golden_arg(parser)
    parser.add_argument(
        "--output",
        "-o",
        help=(
            "Output path for the IR. A `.json` path writes the stage as the wire a golden stores — `--ir torch`: the "
            "traced program; `--ir loop`: one Loop IR program per kernel, sorted by output set, what `emmy golden "
            "kernels PATH --program N` prints — so the two diff; any other path (or none) gets the readable listing."
        ),
    )
    parser.add_argument(
        "--ir",
        choices=list(_IR_STAGES),
        default="ptx",
        help=(
            "IR stage to print to stdout (or ``--output``) — defaults to "
            "``ptx`` (each kernel's PTX, the final lowered stage). Use a lower stage like "
            "``loop`` / ``tile`` / ``kernel`` to inspect intermediate IRs."
        ),
    )
    parser.add_argument(
        "--passes",
        default=None,
        help=(
            "Pass list to override the default. Accepts either a comma-separated list "
            "(e.g. 'decomposition,optimization,fusion') or a contiguous string of "
            "single-letter shortcuts: d=decomposition, o=optimization, l=lifting, "
            "f=fusion, s=stamp, t=tile/lift, p=tile/cut, h=tile/schedule, "
            "k=lowering/kernel, c=lowering/cuda. 'dolfstp' stops after the cut pass: every cut a kernel "
            "offers resolves by pins alone and no piece is scheduled, so the offered kernel sets can be read "
            "off the tile IR without paying for a schedule."
        ),
    )
    add_quantize_arg(parser)
    add_diagnostics_args(parser)
    parser.set_defaults(func=handle_compile)


def handle_compile(args):
    try:
        _compile(args)
    except CommandError as exc:
        logger.error("%s", exc)
        sys.exit(exc.code)


def _compile(args) -> None:
    selection = resolve_golden_arg(args)
    if args.code and args.input:
        raise CommandError("--code and positional input are mutually exclusive")
    if not args.code and not args.input and selection is None:
        raise CommandError("either a positional model ID / IR file, --code, or --golden is required")

    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.pipeline.dump import CompilerDump
    from emmy.compiler.pipeline.search.db import SearchDB

    setup_pipeline_runtime(args)
    passes = resolve_passes(args)
    graph, _, bundle = (selection.graph.copy(), None, None) if selection is not None else load_or_trace(args)
    if getattr(args, "quantize", None):
        _quantize_traced(graph, bundle, args)
    initial_count = len(graph.nodes)

    dump = CompilerDump.resolve(args.dump_dir)
    if dump:
        dump.dump_input_graph(graph)

    # The tune DB is the evidence a compile picks from: its own rows, and the card's golden rows
    # imported into it before the pick — so it is created on first use, not only by a tune.
    # ``EMMY_TUNE_DB`` env var overrides the default path.
    tune_db_path = resolve_tune_db()
    db = SearchDB.for_compile(tune_db_path)
    logger.info("Using tuning DB: %s", tune_db_path)

    from emmy.compiler.pipeline.search.golden import evidence_scope  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    # A selected golden file is the golden evidence this compile deploys from; the rows' shared input regime is
    # published so they read as live measurements, and under --pin-route the kernel-set decisions that mint the
    # named row's kernel are pinned so the compile takes the kernel set the file describes.
    with (
        pinned_knobs({**selected_regime(selection), **selected_decisions(args, selection)}),
        evidence_scope(selection.scope if selection is not None else None),
        config.strict_evidence_override(True if args.strict_evidence else None),
    ):
        result = Pipeline.build(passes).run(graph, db=db, dump=dump)

    n_compute = sum(1 for n in result.nodes.values() if not _is_boundary(n.op))
    logger.info("Lowered: %d graph nodes -> %d kernels", initial_count, n_compute)
    if args.output and args.output.endswith(".json"):
        content = wire_stage(result, args.ir)
    else:
        content = format_stage(result, args.ir)
    if args.output:
        Path(args.output).write_text(content)
        logger.info("Saved %s IR: %s", args.ir, args.output)
    else:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")


def resolve_passes(args) -> list[str]:
    if args.passes is not None:
        raw = args.passes.strip()
        # Shorthand: no commas AND every character is a known pass letter.
        if "," not in raw and raw and all(c in _PASS_SHORTCUTS for c in raw):
            return [_PASS_SHORTCUTS[c] for c in raw]
        return [p.strip() for p in raw.split(",") if p.strip()]
    if args.ir is not None:
        return _IR_STAGES[args.ir][0]
    return _DEFAULT_PASSES


def format_stage(graph, stage: str) -> str:
    from emmy.compiler.pipeline.dump import format_kernels

    formatter = _IR_STAGES[stage][1]
    if formatter == "graph":
        return graph.pretty_print()
    return format_kernels(graph)


def wire_stage(graph, stage: str) -> str:
    """The stage as the wire a golden stores: the traced program, for ``torch``. Other stages have no stored form."""
    from emmy.compiler.pipeline.search.golden import program_text  # noqa: PLC0415

    if stage == "torch":
        return program_text(graph)
    logger.error("a .json output holds the wire a golden stores, which exists for --ir torch only")
    sys.exit(2)


def selected_regime(selection: GoldenSelection | None) -> dict:
    """The input regime the selected golden rows share (``pins.golden_regime``) — the named rows, else the rows of the
    selected traced program (``--program N``) or kernel (``--kernel REF``, with the pieces its decisions mint), else the
    file's — so they read as live measurements; ``{}`` when they disagree (said once, naming the lane the replay then
    takes) or no golden is selected. A hand pin at another value is refused: a row is evidence only in its own regime,
    so the replay would see none of the rows it was asked to replay."""
    from emmy.compiler.pipeline.search.pins import golden_regime  # noqa: PLC0415

    if selection is None:
        return {}
    document, rows = selection.document, selection.rows
    if rows is None and selection.program is not None:
        targets = document.target_rows().items()
        rows = [row for (target, *_), group in targets if document.kernel(target).traced == selection.program for row in group]
    elif rows is None and selection.kernel is not None:
        rows = [row for row in document.rows if row.kernel in document.kernel_set(selection.kernel)]
    try:
        regime = golden_regime(document, rows)
    except ValueError as refused:
        raise CommandError(f"{refused} — drop the pin, or select rows of its regime") from refused
    if not regime and (document.rows if rows is None else rows):
        from emmy.compiler.pipeline.search.space import FAST_MATH, precision_pin  # noqa: PLC0415

        logger.warning(
            "the selected golden rows record more than one input regime; this replay takes the live one (FAST_MATH=%s) and "
            "sees only its rows — pin EMMY_FAST_MATH to choose",
            precision_pin(FAST_MATH),
        )
    return regime


def _quantize_traced(graph: Graph, bundle, args) -> str:
    """``--quantize``: quantize a TRACED graph's linear weights, then spell the result.

    Deliberately not a second way to build a quantized graph. It writes a real checkpoint and
    runs the ordinary spellers over it, so the resulting compile or trace is exactly what reading
    that directory would produce. ``--dump-dir`` keeps it; otherwise it lands in a temp directory
    whose path is logged."""
    import tempfile  # noqa: PLC0415

    from emmy.compiler.loader.synthesize import quantize_and_spell, summarize  # noqa: PLC0415

    if bundle is None:
        logger.error("--quantize needs a traced module: use --code, or a model that traces")
        sys.exit(2)
    out = Path(args.dump_dir) / "quantized-checkpoint" if getattr(args, "dump_dir", None) else Path(tempfile.mkdtemp(prefix="emmy-quant-"))
    try:
        ckpt, spelled, marked = quantize_and_spell(graph, bundle, out, scheme=args.quantize)
    except ValueError as e:
        logger.error("--quantize: %s", e)
        sys.exit(2)
    logger.info("%s checkpoint at %s\n%s", args.quantize, ckpt, summarize(ckpt))
    logger.info("spelled %d quantized weight(s); %d linear(s) marked for quantized activations", spelled, marked)
    # The isolated bench worker re-traces from ``--code`` and binds the packed constants through a
    # checkpoint path; this is the one it needs (``load_or_trace`` prefers ``code``, so naming the
    # directory here does not redirect the trace).
    return str(ckpt)


def _is_boundary(op) -> bool:
    from emmy.compiler.ir.base import ConstantOp, InputOp

    return isinstance(op, (InputOp, ConstantOp))


def load_or_trace(args, *, architecture_only: bool = False) -> tuple[Graph, str, tuple | None]:
    """Return ``(graph, base_name, bundle)`` where ``bundle = (module, args, kwargs)``
    is the runnable torch module + its example inputs (for ``--bench`` real-module
    timing), or ``None`` when no module is available (``--ir`` JSON path)."""
    adapter = validate_trace_adapter_args(args)
    dynamic_shapes = _resolve_dynamic_shapes(args)
    if args.code:
        from emmy.commands.trace import graph_from_code

        return graph_from_code(args.code, dynamic_shapes=dynamic_shapes)

    input_path = Path(args.input)
    if input_path.suffix == ".json" and input_path.exists():
        if dynamic_shapes is not None:
            logger.error("--dynamic is incompatible with loading debug Graph IR (the trace is already complete)")
            sys.exit(2)
        return _load_graph(input_path), input_path.stem, None

    if adapter == "dit":
        graph, bundle = _trace_dit_model(args.input, args.layer)
    else:
        graph, bundle = _trace_model(
            args.input,
            args.layer,
            args.seq_len,
            dynamic_shapes=dynamic_shapes,
            architecture_only=architecture_only,
            decoder_path=getattr(args, "decoder", None),
        )
    safe_name = args.input.replace("/", "-").lower()
    if args.layer is None:
        base_name = f"{safe_name}-full-s{args.seq_len}"
    elif adapter == "dit":
        base_name = f"{safe_name}-dit-layer{args.layer}"
    else:
        base_name = f"{safe_name}-layer{args.layer}"
    return graph, base_name, bundle


def validate_trace_adapter_args(args) -> str:
    """Validate adapter-specific CLI invariants and return the selected adapter."""
    adapter = getattr(args, "adapter", "causal-lm")
    if adapter == "causal-lm":
        return adapter
    if adapter != "dit":
        logger.error("unknown model adapter %r", adapter)
        sys.exit(2)
    if getattr(args, "code", None) is not None:
        logger.error("--adapter dit requires a positional HuggingFace model ID, not --code")
        sys.exit(2)
    if getattr(args, "input", None) is None:
        logger.error("--adapter dit requires a positional HuggingFace model ID")
        sys.exit(2)
    input_path = Path(args.input)
    if input_path.suffix == ".json" and input_path.exists():
        logger.error("--adapter dit requires a HuggingFace model ID, not debug Graph IR")
        sys.exit(2)
    layer = getattr(args, "layer", None)
    if layer is None:
        logger.error("--layer is required with --adapter dit")
        sys.exit(2)
    from emmy.compiler.trace.dit import DIT_NUM_LAYERS

    if not 0 <= layer < DIT_NUM_LAYERS:
        logger.error("DiT layer %d is out of range; expected 0-%d", layer, DIT_NUM_LAYERS - 1)
        sys.exit(2)
    if getattr(args, "dynamic", None):
        logger.error("--dynamic is not supported with --adapter dit in v1")
        sys.exit(2)
    return adapter


def _resolve_dynamic_shapes(args) -> dict | None:
    """Parse every ``--dynamic NAME@INPUT:AXIS`` spec into a torch.export
    ``dynamic_shapes`` dict. Returns ``None`` when no specs were passed."""
    specs_raw = getattr(args, "dynamic", None)
    if not specs_raw:
        return None
    from emmy.compiler.trace.dynamic import build_torch_dynamic_shapes, parse_position_specs

    try:
        specs = parse_position_specs(specs_raw)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(2)
    return build_torch_dynamic_shapes(specs)


def _load_graph(path: Path) -> Graph:
    from emmy.compiler.graph import Graph

    with open(path) as f:
        data = json.load(f)
    return Graph.from_dict(data)


def _trace_dit_model(model_id: str, layer: int) -> tuple[Graph, tuple]:
    """Load and trace one Diffusers DiT transformer block."""
    try:
        from emmy.compiler.trace.dit import trace_dit_model

        return trace_dit_model(model_id, layer)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "diffusers" or exc.name.startswith("diffusers.")):
            logger.error("The DiT adapter requires Diffusers; install it with: pip install -e '.[compile,image]'")
            sys.exit(1)
        raise


def _trace_model(
    model_id: str,
    layer: int | None,
    seq_len: int,
    *,
    dynamic_shapes: dict | None = None,
    architecture_only: bool = False,
    decoder_path: str | None = None,
) -> tuple[Graph, tuple]:
    """Trace an HF model and return ``(graph, (module, args, kwargs))``. The bundle
    is the runnable torch module + its trace-time example inputs — kept around so
    ``run --bench`` can time eager / ``torch.compile`` end-to-end
    against the lowered graph."""
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError:
        logger.error("torch and transformers are required: pip install torch transformers")
        sys.exit(1)

    from emmy.compiler.loader.safetensors import split_revision
    from emmy.compiler.trace.huggingface import (
        load_architecture_trace_twin,
        load_quantized_layer_twin,
        load_quantized_trace_twin,
        load_quantized_twin,
        quantized_checkpoint_dir,
    )
    from emmy.compiler.trace.torch import trace_module

    logger.info("Pulling %s...", model_id)
    dtype = torch.float32 if layer is None else torch.float16
    quant_dir = quantized_checkpoint_dir(model_id)
    repo, revision = split_revision(model_id)
    if quant_dir is not None:
        # Quantized checkpoint (FP8 / NVFP4 / AWQ / EXL3): trace the architecture twin from config,
        # carrying the decoded real weights (from_pretrained would engage transformers'
        # own quantizer machinery — the trace is quantization-blind; see the FP8 plan).
        if architecture_only:
            model = load_quantized_trace_twin(quant_dir, dtype, layer)
        elif layer is not None:
            model = load_quantized_layer_twin(quant_dir, dtype, layer)
        else:
            model = load_quantized_twin(quant_dir, dtype)
    elif architecture_only and layer is not None:
        # Inventory traces need shapes and module structure, not checkpoint
        # values. Constructing from config under ``meta`` avoids downloading or
        # allocating enormous source checkpoints such as Laguna-S-2.1.
        model = load_architecture_trace_twin(repo, dtype, layer, revision=revision, decoder_path=decoder_path)
    else:
        # A hub id may pin its branch or commit as ``<repo>@<revision>``, the same spelling the
        # quantized lane above resolves through — a repo publishing one rung per branch has a
        # different model on each, so the default branch is not a safe stand-in.
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=dtype)
        except ValueError as e:
            # Only fall back to executing the repo's custom modeling code when
            # transformers explicitly requires it (e.g. MiniCPM3). Models that ship
            # remote code but also have a built-in class (e.g. Phi-4-mini) must use
            # the built-in path — their remote code may not match this transformers.
            if "trust_remote_code" not in str(e):
                raise
            model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=dtype, trust_remote_code=True)
    model.eval()

    def _stamp(graph: Graph, wrapper=None) -> Graph:
        # The checkpoint's quantized weights are spelled as in-graph algebra immediately
        # after trace, before any pass runs — from here on the graph carries no
        # quantization metadata; only generic tensor algebra enters decomposition.
        # Each speller is a no-op on the other family's checkpoints.
        if quant_dir is not None:
            from emmy.compiler.loader.quant import (
                # noqa: PLC0415,
                spell_dynamic_fp8_activations,
                spell_quantized_constants,
                spell_static_fp4_activations,
                spell_static_fp8_activations,
                spell_trellis_constants,
            )
            from emmy.compiler.trace.huggingface import retarget_constants_to_model  # noqa: PLC0415

            if wrapper is not None:
                retarget_constants_to_model(graph, wrapper, model)
            spell_quantized_constants(graph, str(quant_dir))
            spell_dynamic_fp8_activations(graph, str(quant_dir))
            spell_static_fp8_activations(graph, str(quant_dir))
            spell_static_fp4_activations(graph, str(quant_dir))
            spell_trellis_constants(graph, str(quant_dir))
        return graph

    if layer is None:
        from emmy.compiler.trace.huggingface import build_causal_mask, build_full_model_wrapper, stamp_sliding_windows

        logger.info("Tracing full model (seq_len=%d)...", seq_len)
        if dynamic_shapes:
            # Dynamic mode: wrapper takes (input_ids, attention_mask, position_ids)
            # so the caller (here: the trace step + the eventual launch) can
            # supply per-call mask + position_ids sized to the runtime seq_len.
            wrapper = build_full_model_wrapper(model, seq_len, dtype, dynamic=True)
            input_ids = torch.zeros((1, seq_len), dtype=torch.long)
            attention_mask = build_causal_mask(seq_len, dtype)
            position_ids = torch.arange(seq_len).unsqueeze(0)
            args_t = (input_ids, attention_mask, position_ids)
            graph = _stamp(trace_module(wrapper, args_t, dynamic_shapes=dynamic_shapes), wrapper)
            stamp_sliding_windows(graph, _find_text_decoder(model).config)
            return graph, (wrapper, args_t, {})

        wrapper = build_full_model_wrapper(model, seq_len, dtype)
        input_ids = torch.zeros((1, seq_len), dtype=torch.long)
        graph = _stamp(trace_module(wrapper, (input_ids,), dynamic_shapes=dynamic_shapes), wrapper)
        stamp_sliding_windows(graph, _find_text_decoder(model).config)
        return graph, (wrapper, (input_ids,), {})

    decoder = _find_text_decoder(model, decoder_path)
    layers = decoder.layers
    if layer >= len(layers):
        logger.error("Layer %d not found (model has %d layers)", layer, len(layers))
        sys.exit(1)

    block = layers[layer]
    logger.info("Tracing layer %d...", layer)

    if architecture_only:
        from emmy.compiler.trace.huggingface import replace_moe_with_traceable_expert

        already_replaced = bool(getattr(getattr(block, "mlp", None), "_emmy_traceable_expert", False))
        if already_replaced or replace_moe_with_traceable_expert(block):
            logger.info("Tracing representative MoE expert compute (router/sort/combine remain host orchestration)")

    from emmy.compiler.trace.huggingface import trace_selected_layer

    graph, bundle = trace_selected_layer(model, layer, seq_len, dtype, dynamic_shapes=dynamic_shapes, decoder_path=decoder_path)
    return _stamp(graph, bundle[0]), bundle


def _find_text_decoder(model, path: str | None = None):
    """:func:`~emmy.compiler.trace.huggingface.find_text_decoder` for the CLI: its refusal exits with the message."""
    from emmy.compiler.trace.huggingface import find_text_decoder

    try:
        return find_text_decoder(model, path)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
