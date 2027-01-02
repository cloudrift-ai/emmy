"""``KernelDef`` — one kernel's definition: the value the ``kernel`` table stores per row and a dataset carries per
golden pool, so a pool can be enumerated from it on any machine."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from types import MappingProxyType

from emmy import emmy_ir
from emmy.compiler.ir.base import buffer_types
from emmy.compiler.wire import Wire, name_of, symbolic_vars

#: The statements one run of a kernel's key may take.
KEY_LIMIT = 2_000_000


def identity_body(op):
    """The body the identity of ``op`` digests; ``None`` for an op with none."""
    body = getattr(op, "loop_body", None)
    return getattr(op, "body", None) if body is None else body


def role_types(op) -> list[tuple[str, tuple[str, ...]]]:
    """The type and shape of each buffer of ``op``, in the order of the roles they fill."""
    types = buffer_types(op, identity_body(op))
    return [types[buffer] for buffer in op.canonical_buffers()]


@dataclass(frozen=True)
class KernelKey:
    """The key of a kernel (``emmy_ir.labelled_key``) and what matches the kernel to another of the same key.

    ``text`` says what the kernel stores, and two kernels of one ``text`` are one kernel with its buffers and sizes
    renamed: buffers of one label are one buffer, and sizes at one place are one size. ``key`` is a hash of the text,
    which finds a kernel that may have it; the texts decide. ``key`` is ``None`` for a kernel that has none, and
    ``refused`` says why.
    ``labels`` holds each buffer's label in the order of the roles the buffers fill (``Op.canonical_buffers``), so it
    names no buffer; the label is ``None`` for a buffer that no stored cell depends on. ``sizes`` holds the named sizes
    in the order the key placed them."""

    key: str | None
    text: str | None = None
    labels: tuple[int | None, ...] = ()
    sizes: tuple[str, ...] = ()
    refused: str = ""

    @classmethod
    def of(cls, op) -> KernelKey:
        """The key of the kernel ``op``, read off the body its identity digests, with its buffers at the types they
        are declared at."""
        body = identity_body(op)
        if body is None:
            return cls(None, refused="an op with no body")
        dtypes = {buffer: dtype for buffer, (dtype, _shape) in buffer_types(op, body).items()}
        try:
            key, text, labels, sizes = emmy_ir.labelled_key(body, KEY_LIMIT, dtypes)
        except emmy_ir.NotTold as refused:
            return cls(None, refused=str(refused))
        return cls(key, text, tuple(labels.get(buffer) for buffer in op.canonical_buffers()), tuple(sizes))


def sizes_as(stored: Sequence[str], sizes: Collection[str], key: Callable[[], KernelKey]) -> dict[str, str]:
    """Each of a kernel's ``sizes`` under its name in ``stored``, the sizes of the same kernel stored from another program,
    in the order of its key; empty where the names are the same. An exact identity names no size, so one kernel has the
    size ``seq_len`` in one program and ``num_tokens`` in another. The ``key`` is taken only where the names do not
    settle it."""
    if len(sizes) <= 1 and set(sizes) <= set(stored):
        return {}
    return dict(zip(key().sizes, stored, strict=True))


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
    def lifted(self):
        """The kernel as its wire lifts with no size bound: what its identity, its key and the names of the cuts it is a
        piece of are read off."""
        return self.op()

    @cached_property
    def exact_identity(self) -> str:
        """The kernel's exact identity (``identity_key(with_io=True)``), computed from the wire;
        the sizes are no part of it."""
        return self.lifted.identity_key(with_io=True)

    @cached_property
    def written_shapes(self) -> tuple:
        """The shapes of the buffers the kernel writes, a symbolic dim as ``sym``: read off the wire with no lift, and one
        for every two kernels of one exact identity, so it says which kernels are worth an identity to compare."""
        from emmy.compiler.wire import wire_writes  # noqa: PLC0415 — the wire module imports this module's neighbours

        written = wire_writes(self.loop_ir)
        outputs = {output[0]: output[2] for node in self.loop_ir["nodes"] for output in node["outputs"]}
        return tuple(sorted(tuple(str(dim) if isinstance(dim, int) else "sym" for dim in outputs[name]) for name in written))

    @cached_property
    def key(self) -> KernelKey:
        """The kernel's key (:class:`KernelKey`), computed from the wire; none for a wire that decodes to no kernel."""
        try:
            lifted = self.lifted
        except ValueError as refused:
            return KernelKey(None, refused=str(refused))
        return KernelKey.of(lifted)

    def own_sizes(self, bindings: Mapping[str, int]) -> dict[str, int]:
        """Those of ``bindings`` that are sizes of this kernel: a row names its parent's beside them."""
        own = symbolic_vars(self.loop_ir)
        return {size: value for size, value in bindings.items() if size in own or size in self.key.sizes}

    def sizes_beside(self, other: KernelDef, bindings: Mapping[str, int]) -> dict[str, int]:
        """``bindings``, which name the sizes of ``other``, with each size also under the name this definition of the
        same kernel gives it (:func:`sizes_as`): a row names the sizes of its own kernel, and those of the kernel it was
        cut from."""
        if symbolic_vars(self.loop_ir) <= bindings.keys() or self.key.text != other.key.text:
            return dict(bindings)
        names = sizes_as(self.key.sizes, other.key.sizes, lambda: other.key)
        return {**bindings, **{names.get(size, size): bindings[size] for size in other.key.sizes if size in bindings}}

    @property
    def name(self) -> str:
        """The kernel's name, computed from its exact identity (:func:`~emmy.compiler.wire.name_of`)."""
        return name_of(self.exact_identity)

    def keyed(self, identity: str, key: KernelKey | None = None) -> KernelDef:
        """This definition with its identity already known — the key the DB row holding it is stored under, or the
        identity of the live kernel it was written from — so nothing lifts the wire to learn it; and its ``key`` too,
        where the caller has it."""
        self.__dict__["exact_identity"] = identity
        if key is not None:
            self.__dict__["key"] = key
        return self
