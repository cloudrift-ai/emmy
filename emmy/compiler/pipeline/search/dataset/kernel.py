"""``KernelDef`` — one kernel's definition: the value the ``kernel`` table stores per row and a dataset carries per
golden pool, so a pool can be enumerated from it on any machine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from types import MappingProxyType

from emmy import emmy_ir
from emmy.compiler.ir.base import buffer_types
from emmy.compiler.wire import Wire, name_of


def walk_reads(op) -> tuple[str, object, dict] | None:
    """What a walk reads of the kernel ``op``: the shape it is searched by (``emmy_ir.walk_shape``), the body its
    identity digests, and the type and shape of each of its buffers. ``None`` for an op with no body and for a
    kernel the walk does not read."""
    body = getattr(op, "loop_body", None)
    body = getattr(op, "body", None) if body is None else body
    if body is None:
        return None
    types = buffer_types(op, body)
    try:
        return emmy_ir.walk_shape(body, {buffer: dtype for buffer, (dtype, _shape) in types.items()}), body, types
    except emmy_ir.NotTold:
        return None


@lru_cache(maxsize=1)
def _lift():
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415 — the pipeline imports this module's neighbours

    return Pipeline.build(["tile/lift"])


@dataclass(frozen=True)
class KernelDef(Wire):
    """The Loop IR wire and whether it is the body the kernel was formed from (``formed``: the tile lift takes it
    back to the kernel) or the derived body of a kernel formed from no loop op, which only its parent's program
    reaches. Inputs only: the kernel's identity, its name and its stamps are computed from the wire
    (:attr:`exact_identity`, :attr:`name`, ``features.stamps`` of :meth:`op`), never stored beside it."""

    loop_ir: dict
    formed: bool

    def program(self, bindings: Mapping[str, int]):
        """The kernel's definition as a program, its symbolic dims hinted at ``bindings`` — the sizes a measurement
        of it ran at — so the program stays symbolic; binding them would make the dims static, another kernel."""
        import emmy.compiler.ir.loop.ir  # noqa: F401, PLC0415 — registers the Loop IR wire classes the body decodes through
        from emmy.compiler.graph import Graph  # noqa: PLC0415 — the graph package imports this module's neighbours
        from emmy.compiler.specialize import rehint_program  # noqa: PLC0415

        return rehint_program(Graph.from_wire(self.loop_ir), bindings)

    def op(self, bindings: Mapping[str, int] = MappingProxyType({})):
        """The kernel at ``bindings``, bound to its buffers: the tile the lift takes a formed body to, or — for a
        kernel formed from no loop op — the loop op over its derived body, which has the kernel's identity and
        stamps as it stands."""
        from emmy.compiler.ir.loop.ir import LoopOp  # noqa: PLC0415
        from emmy.compiler.ir.tile.ir import TileOp  # noqa: PLC0415
        from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415

        program = self.program(bindings)
        if self.formed:
            program, _ = Run(pipeline=_lift(), ctx=None).resolve(program, lambda fork: next(fork.leaves()))
        [node] = [node for node in program.nodes.values() if isinstance(node.op, TileOp if self.formed else LoopOp)]
        return node.op.with_io(program, node)

    @cached_property
    def _lifted(self):
        """The kernel as its wire lifts with no size bound: what its identity and its shape are both read off."""
        return self.op()

    @cached_property
    def exact_identity(self) -> str:
        """The kernel's exact identity (``identity_key(with_io=True)``), computed from the wire;
        the sizes are no part of it."""
        return self._lifted.identity_key(with_io=True)

    @cached_property
    def shape(self) -> str:
        """The shape a walk searches stored kernels by (:func:`walk_reads`), computed from the wire: empty for a
        kernel the walk does not read and for a wire that decodes to no kernel."""
        try:
            read = walk_reads(self._lifted)
        except ValueError:
            return ""
        return "" if read is None else read[0]

    @property
    def name(self) -> str:
        """The kernel's name, computed from its exact identity (:func:`~emmy.compiler.wire.name_of`)."""
        return name_of(self.exact_identity)

    def keyed(self, identity: str, shape: str | None = None) -> KernelDef:
        """This definition with its identity already known — the key the DB row holding it is stored under, or the
        identity of the live kernel it was written from — so nothing lifts the wire to learn it; and its ``shape``
        too, where the caller has it."""
        self.__dict__["exact_identity"] = identity
        if shape is not None:
            self.__dict__["shape"] = shape
        return self
