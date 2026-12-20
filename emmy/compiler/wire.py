"""One wire for every object a golden or a tune DB row stores.

A class joins the wire through :func:`register`, with its tag, its two wire functions and the parts the rewrite goes
into. Mixing in :class:`Wire` registers a class as it is defined and supplies all of them for a dataclass: its init
fields, minus the ones it names in ``wire_skip``, written by their annotations. A field whose annotation names one
wire class holds that class's payload bare; a field whose annotation is a base class, a union of classes or ``Any``
holds ``{tag: payload}``, so the reader knows which class to build; a field at its default is omitted; a field
annotated ``dict`` is an opaque payload kept as it is (a program pool's entries). A class whose wire is not its fields
— a dim, a tensor, a graph, a leaf type, an expression or a body (each its text) — overrides ``to_wire`` /
``from_wire``. ``wire_tag`` names the class on the wire, the class name by default; every wire class registers its tag
when it is defined, so a tagged payload decodes without anyone listing the classes; a subclass that inherits its
base's codec goes by the base's tag (an expression node is its text). The walker refuses an unknown or missing key by
path.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, fields, is_dataclass
from types import UnionType
from typing import Any, ClassVar, get_args, get_origin, get_type_hints

_SCALARS = (bool, int, float, str)
_REGISTRY: dict[str, type] = {}
_TAG_OF: dict[type, str] = {}
#: The names an annotation may spell: every wire class.
_NAMESPACE: dict[str, object] = {}
_HINTS: dict[type, dict[str, object]] = {}


class Wire:
    """What any wire object can do: write itself as YAML-safe data, and come back from it."""

    #: The name this class goes by on the wire where the reader cannot tell it from the field's annotation.
    wire_tag: ClassVar[str | None] = None
    #: Init fields that never travel: runtime state a constructor accepts but the wire does not define.
    wire_skip: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        register(cls)

    @classmethod
    def from_wire(cls, value: object, where: str | None = None):
        """``value``, as parsed off the wire, as an instance of this class."""
        return _fields_from_wire(cls, value, where or cls.__name__)

    def to_wire(self):
        """The YAML-safe data the wire stores for this object."""
        return _fields_to_wire(self)

    def wire_parts(self) -> dict[str, object] | None:
        """What :func:`rewrite` goes into: the keyword arguments this object is rebuilt from — a dataclass's wire
        fields — or ``None`` for an object the rewrite takes whole."""
        return {f.name: getattr(self, f.name) for f in _wire_fields(type(self))} if is_dataclass(self) else None


def register(cls: type) -> None:
    """Put ``cls`` on the wire: the one way a class joins it, and what :class:`Wire` does for each subclass. A class
    that is no ``Wire`` brings what the base supplies: ``to_wire``, the classmethod ``from_wire(value, where)``,
    ``wire_parts``, and ``wire_tag`` when its name is not its tag."""
    _NAMESPACE[cls.__name__] = cls
    owner = next(base for base in cls.__mro__ if "to_wire" in base.__dict__)
    if owner not in (cls, Wire) and "wire_tag" not in cls.__dict__:
        # A subclass written by its base's codec goes by the base's tag: an ``Expression`` node is its text.
        _TAG_OF[cls] = _TAG_OF[owner]
        return
    tag = cls.__dict__.get("wire_tag") or cls.__name__
    if tag in _REGISTRY and _REGISTRY[tag] is not cls:
        other = _REGISTRY[tag]
        raise TypeError(f"wire tag {tag!r} is claimed by both {other.__module__}.{other.__name__} and {cls.__module__}.{cls.__name__}")
    _REGISTRY[tag] = cls
    _TAG_OF[cls] = tag


def tag_of(cls: type) -> str:
    """The tag ``cls`` goes by on the wire."""
    return _TAG_OF[cls]


def wire_class(tag: object) -> type | None:
    """The class a tag names, or ``None``."""
    return _REGISTRY.get(tag) if isinstance(tag, str) else None


def encode(value: object):
    """``value`` as tagged wire data, typed by what it is: what a field with no usable annotation holds, and what a
    standalone object (an expression, a dim) is written as."""
    return _to_wire(value, Any, type(value).__name__)


def decode(value: object):
    """The object a tagged payload spells (:func:`encode`'s inverse)."""
    return _from_wire(Any, value, "wire")


def _hints(cls: type) -> dict[str, object]:
    hints = _HINTS.get(cls)
    if hints is None:
        try:
            hints = _HINTS[cls] = get_type_hints(cls, localns=_NAMESPACE)
        except NameError as exc:
            raise TypeError(f"{cls.__name__}: an annotation names {exc.name!r}, which is no wire class or alias") from exc
    return hints


def _wire_fields(cls: type):
    return [f for f in fields(cls) if f.init and f.name not in cls.wire_skip]


def _default_of(cls: type, f) -> object:
    """The value ``f`` takes when the wire leaves it out: the dataclass default, or the class's own constructor's
    when it defines ``__init__`` itself (a Load's dtype, a Write's atomic flag)."""
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    return _init_defaults(cls).get(f.name, MISSING)


_INIT_DEFAULTS: dict[type, dict[str, object]] = {}


def _init_defaults(cls: type) -> dict[str, object]:
    """The defaults ``cls.__init__`` declares, read once per class: the signature is costly to build."""
    if cls not in _INIT_DEFAULTS:
        parameters = inspect.signature(cls.__init__).parameters.values()
        _INIT_DEFAULTS[cls] = {p.name: p.default for p in parameters if p.default is not inspect.Parameter.empty}
    return _INIT_DEFAULTS[cls]


def _fields_to_wire(obj: Wire):
    cls = type(obj)
    hints = _hints(cls)
    return declared_to_wire(obj, [(f.name, hints[f.name], _default_of(cls, f)) for f in _wire_fields(cls)])


def declared_to_wire(obj: object, declared) -> dict:
    """``obj``'s wire data over ``declared``, its fields as ``(name, annotation, default)`` with ``MISSING`` for no
    default: what a class that is no dataclass (a crate class with a Python half) writes itself as."""
    name = type(obj).__name__
    out = {}
    for field_name, hint, default in declared:
        item = getattr(obj, field_name)
        if default is not MISSING and item == default:
            continue
        out[field_name] = _to_wire(item, hint, f"{name}.{field_name}")
    return out


def _fields_from_wire(cls: type, value: object, where: str):
    hints = _hints(cls)
    return declared_from_wire(cls, value, where, [(f.name, hints[f.name], _default_of(cls, f)) for f in _wire_fields(cls)])


def declared_from_wire(cls: type, value: object, where: str, declared):
    """An instance of ``cls`` from its wire data over ``declared`` (:func:`declared_to_wire`'s inverse)."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping")
    names = {field_name: (hint, default) for field_name, hint, default in declared}
    if unknown := set(value) - set(names):
        raise ValueError(f"{where}: unknown field(s): {', '.join(sorted(unknown))}")
    required = {field_name for field_name, (_, default) in names.items() if default is MISSING}
    if missing := required - set(value):
        raise ValueError(f"{where} missing {', '.join(sorted(missing))}")
    kwargs = {field_name: _from_wire(names[field_name][0], item, f"{where}.{field_name}") for field_name, item in value.items()}
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _scalar_ok(value: object, members: Iterable[type]) -> bool:
    members = tuple(members)
    if isinstance(value, bool):
        return bool in members
    if isinstance(value, int):
        return int in members or float in members
    if isinstance(value, float):
        return float in members
    return isinstance(value, str) and str in members


def _to_wire(value: object, tp: object, where: str):
    origin, args = get_origin(tp), get_args(tp)
    if tp is Any or tp is object:
        return _tagged(value, where)
    if tp is dict:
        return value
    if origin in (UnionType, typing.Union):
        members = [arg for arg in args if arg is not type(None)]
        if value is None:
            return None
        if all(member in _SCALARS for member in members):
            return value
        if len(members) == 1:
            return _to_wire(value, members[0], where)
        return _tagged(value, where)
    if tp in _TAG_OF:
        if type(value) is tp or tp.to_wire is not Wire.to_wire:
            return value.to_wire()
        return _tagged(value, where)
    if origin in (tuple, list):
        if origin is tuple and (len(args) != 2 or args[1] is not Ellipsis):
            return [_to_wire(item, arg, f"{where}[{index}]") for index, (arg, item) in enumerate(zip(args, value, strict=True))]
        return [_to_wire(item, args[0], f"{where}[{index}]") for index, item in enumerate(value)]
    if origin is frozenset:
        return sorted((_to_wire(item, args[0], where) for item in value), key=repr)
    if origin is dict:
        if args[0] is str:
            return {key: _to_wire(item, args[1], f"{where}.{key}") for key, item in value.items()}
        return [[_to_wire(key, args[0], where), _to_wire(item, args[1], where)] for key, item in value.items()]
    if tp in _SCALARS:
        return value
    if tp in (tuple, list, frozenset, Mapping):
        return _tagged(value, where)
    raise TypeError(f"{where}: no wire for annotation {tp!r}")


def _tagged(value: object, where: str):
    """Wire data typed by the value itself, tagged where the reader could not tell."""
    if value is None or isinstance(value, _SCALARS):
        return value
    if (tag := _TAG_OF.get(type(value))) is not None:
        return {tag: value.to_wire()}
    if isinstance(value, tuple):
        return {"tuple": [_tagged(item, where) for item in value]}
    if isinstance(value, frozenset):
        return {"frozenset": sorted((_tagged(item, where) for item in value), key=repr)}
    if isinstance(value, list):
        return [_tagged(item, where) for item in value]
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: _tagged(item, where) for key, item in value.items()}
        return {"mapping": [[_tagged(key, where), _tagged(item, where)] for key, item in value.items()]}
    raise TypeError(f"{where}: no wire for a {type(value).__name__}")


def _from_wire(tp: object, value: object, where: str):
    origin, args = get_origin(tp), get_args(tp)
    if tp is Any or tp is object:
        return _untagged(value, where)
    if tp is dict:
        if not isinstance(value, dict):
            raise ValueError(f"{where} must be a mapping")
        return value
    if origin in (UnionType, typing.Union):
        members = [arg for arg in args if arg is not type(None)]
        if value is None and len(members) < len(args):
            return None
        if all(member in _SCALARS for member in members):
            if not _scalar_ok(value, members):
                raise ValueError(f"{where} must be a {' or '.join(member.__name__ for member in members)} value, got {value!r}")
            return value
        if len(members) == 1:
            return _from_wire(members[0], value, where)
        decoded = _untagged(value, where)
        if not isinstance(decoded, tuple(member for member in members if isinstance(member, type))):
            raise ValueError(f"{where} holds a {type(decoded).__name__}, not one of {', '.join(m.__name__ for m in members)}")
        return decoded
    if tp in _TAG_OF:
        # A base class annotation holds a tagged subclass payload — an op among a constant's load ops — while a
        # concrete class, or one whose wire is its own, holds its payload bare.
        if tp.to_wire is Wire.to_wire and isinstance(value, Mapping) and len(value) == 1:
            ((tag, payload),) = value.items()
            if (cls := _REGISTRY.get(tag)) is not None and cls is not tp and issubclass(cls, tp):
                return cls.from_wire(payload, f"{where}.{tag}")
        return tp.from_wire(value, where)
    if origin in (tuple, list, frozenset):
        if not isinstance(value, list):
            raise ValueError(f"{where} must be a list")
        if origin is tuple and (len(args) != 2 or args[1] is not Ellipsis):
            if len(value) != len(args):
                raise ValueError(f"{where} must be a list of {len(args)}")
            pairs = enumerate(zip(args, value, strict=True))
            return tuple(_from_wire(arg, item, f"{where}[{index}]") for index, (arg, item) in pairs)
        items = [_from_wire(args[0], item, f"{where}[{index}]") for index, item in enumerate(value)]
        return origin(items) if origin is not list else items
    if origin is dict:
        if args[0] is str:
            if not isinstance(value, Mapping):
                raise ValueError(f"{where} must be a mapping")
            return {
                _from_wire(str, key, f"{where} key {key!r}"): _from_wire(args[1], item, f"{where}.{key}") for key, item in value.items()
            }
        if not isinstance(value, list):
            raise ValueError(f"{where} must be a list of key/value pairs")
        return {_from_wire(args[0], key, where): _from_wire(args[1], item, where) for key, item in value}
    if tp in _SCALARS:
        if not _scalar_ok(value, (tp,)):
            raise ValueError(f"{where} must be a {tp.__name__}")
        return value
    if tp in (tuple, list, frozenset, Mapping):
        return _untagged(value, where)
    raise TypeError(f"{where}: no wire for annotation {tp!r}")


def _untagged(value: object, where: str):
    """The object a tagged payload spells (:func:`_tagged`'s inverse)."""
    if isinstance(value, list):
        return [_untagged(item, where) for item in value]
    if not isinstance(value, Mapping):
        return value
    if len(value) == 1:
        ((tag, payload),) = value.items()
        if tag == "tuple":
            return tuple(_untagged(item, where) for item in payload)
        if tag == "frozenset":
            return frozenset(_untagged(item, where) for item in payload)
        if tag == "mapping":
            return {_untagged(key, where): _untagged(item, where) for key, item in payload}
        if (cls := _REGISTRY.get(tag)) is not None:
            return cls.from_wire(payload, f"{where}.{tag}")
    return {key: _untagged(item, where) for key, item in value.items()}


def rewrite(value: object, fn):
    """``value`` with ``fn`` applied to every object inside it, outermost first: ``fn`` answers an object's
    replacement, or ``None`` to go on into it — a wire object's parts (``wire_parts``), a container's members. An
    object nothing inside changed is kept as it is; one that changed is rebuilt the way the reader builds it."""
    if (replaced := fn(value)) is not None:
        return replaced
    if isinstance(value, (tuple, list, frozenset)):
        items = [rewrite(item, fn) for item in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else type(value)(items)
    if isinstance(value, dict):
        items = {key: rewrite(item, fn) for key, item in value.items()}
        return value if all(items[key] is item for key, item in value.items()) else items
    if type(value) in _TAG_OF and (declared := value.wire_parts()) is not None:
        items = {name: rewrite(item, fn) for name, item in declared.items()}
        return value if all(items[name] is item for name, item in declared.items()) else type(value)(**items)
    return value


# --- graphs and kernels on the wire -----------------------------------------------------------


def intern_wire(pool: list[dict], wire: dict) -> int:
    """``wire``'s index in ``pool``, appended when no equal wire is there."""
    for index, current in enumerate(pool):
        if current == wire:
            return index
    pool.append(wire)
    return len(pool) - 1


def intern(pool: list[dict], graph) -> int:
    """``graph``'s wire in ``pool``, added when absent: the index a golden's config refers to it by."""
    return intern_wire(pool, graph.to_wire())


def kernel_tile(op):
    """The kernel ``op`` realizes: the tile its schedule fork was offered — the nearest unscheduled ``TileOp`` on
    its rewrite chain, ``op`` itself when it is one, with no serial axis — else the first tile on the chain (a tile
    built scheduled, with no fork behind it), or ``None`` for a kernel no tile stands behind. A schedule that realizes
    the kernel through another term (the kernel launched once a step, over a serial axis) does not change which tile
    that is. Every fact about a kernel is
    computed off this one tile: its exact identity (:func:`kernel_identity`), its ``S_*`` stamps, the definition a
    ``kernel`` row stores. Every kernel the tuner and ``run --bench`` measure has one, the kernel-cache replay
    included (a cached kernel's chain starts at the tile it was fetched for)."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415

    tiles = [ancestor for ancestor in op.source_chain() if isinstance(ancestor, TileOp)]
    return next((tile for tile in tiles if tile.schedule is None and not tile.place.serial), tiles[0] if tiles else None)


def kernel_identity(op) -> str | None:
    """The exact identity of the kernel ``op`` realizes (:func:`kernel_tile`) — what measured evidence is keyed by:
    a ``perf`` row, a routing row, a fork's offer and a golden's stored kernel name one kernel alike. ``None`` for a
    kernel no tile stands behind, which nothing can name."""
    tile = kernel_tile(op)
    return tile.identity_key(structural=False, with_io=True) if tile is not None else None


def kernel_name(op) -> str:
    """The name of the kernel ``op`` realizes: ``k_`` and 12 hex of its exact identity (:func:`kernel_identity`), so
    every kernel of one identity has one name and kernels of two identities have two. An op no tile stands behind
    is named by its own exact identity, and one with no body at all (a placeholder) by a digest of the op. Computed,
    never stored: pins, launches and every tool address a kernel by it."""
    from emmy.compiler.structural import digest  # noqa: PLC0415

    return name_of(kernel_identity(op) or op.identity_key(structural=False, with_io=True) or digest(repr(op)))


def name_of(identity: str) -> str:
    """The name of the kernel of exact identity ``identity``: ``k_`` and its first 12 hex."""
    return f"k_{identity[:12]}"


def formed_from(tile):
    """The loop op ``tile`` was formed from — the fused loop op the lift threads in as a kernel's ``source``,
    the loop nest a cut or split piece is re-formed through — or ``None`` for a kernel formed from no loop op:
    a piece carved from a twisted tree, whose derived body the lift does not take back."""
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415

    if getattr(tile, "loop", None) is not None:
        return tile.loop  # the kernel the lift took
    return next((op for op in tile.source_chain() if isinstance(op, LoopOp)), None)


def body_writes(body) -> frozenset[str]:
    """The buffers a Loop IR ``body`` stores to."""
    from emmy.compiler.ir.stmt import Body, Write  # noqa: PLC0415

    return frozenset(write.output for write in Body.coerce(body).iter_of_type(Write))


def wire_writes(wire: dict) -> frozenset[str]:
    """The outputs of a kernel wire its loop node's body writes — the buffers a restamp matches the fresh kernel by
    (:func:`declared_outputs` on the fresh side), whether or not the stored wire also declares a carried state's port."""
    from emmy.compiler.graph import Graph  # noqa: PLC0415
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415

    graph = Graph.from_wire(wire)
    written = frozenset().union(*(body_writes(node.op.body) for node in graph.nodes.values() if isinstance(node.op, LoopOp)))
    return frozenset(name for name in graph.outputs if name in written)


def declared_outputs(tile) -> tuple[str, ...]:
    """The outputs a kernel's wire declares (:func:`kernel_wire`): the tile's outputs that the body it was formed from
    writes. A kernel that carries a state also owns the buffer its serial realization keeps the state in — a port the
    lift adds to the node it lifts — and the wire leaves that port to the lift: declared, the lift would add it a
    second time, and the wire would not lower on its own."""
    formed = formed_from(tile)
    written = body_writes(formed.body if formed is not None else tile.loop_body)
    return tuple(name for name in tile.outputs if name in written)


def kernel_wire(tile) -> dict:
    """The Loop IR wire of one tile kernel: a one-node program holding the body the kernel was formed from
    (:func:`formed_from`), bound to the tile's own buffers. The tile lift takes that body back to the kernel —
    the lift and the twist give the same tile, so the same exact identity and ``S_*`` stamps are computed from
    it — so a kernel row's definition re-lowers on its own, a piece a cut minted included, rather than as "its
    parent plus the route". A kernel formed from no loop op holds its derived ``loop_body`` instead: a loop op
    over it has the kernel's identity and stamps as it stands, but the lift does not take it back and the Loop
    passes would normalize a size-one axis away and mint another kernel — only its parent's program reaches
    such a kernel."""
    from emmy.compiler.graph import Graph  # noqa: PLC0415
    from emmy.compiler.ir.base import InputOp  # noqa: PLC0415
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415

    graph = Graph()
    for name, tensor in tile.inputs.items():
        graph.add_node(InputOp(), [], outputs=(tensor,), node_id=name)
    # A node's primary buffer is named after the node, so the kernel node takes its primary output's
    # buffer name as id — the shape a golden's standalone slice has too.
    primary, *_ = tile.outputs
    formed = formed_from(tile)
    body = formed.body if formed is not None else tile.loop_body
    outputs = tuple(tile.outputs[name] for name in declared_outputs(tile))
    graph.add_node(LoopOp(body=body), list(tile.inputs), outputs=outputs, node_id=primary)
    graph.inputs = list(tile.inputs)
    graph.outputs = [tensor.name for tensor in outputs]
    return graph.to_wire()


def symbolic_vars(wire: dict) -> set[str]:
    """The symbolic dim vars a kernel wire's buffers name — the keys a measurement of it binds
    (:func:`kernel_bindings`), and what a piece keeps of its parent's bindings."""
    from emmy.compiler.ir.expression import Expression  # noqa: PLC0415

    out: set[str] = set()
    for node in wire["nodes"]:
        for _name, _dtype, dims, *_alias in node["outputs"]:
            for dim in dims:
                if isinstance(dim, dict) and "sym" in dim:
                    out.add(str(dim["sym"]))
                elif isinstance(dim, dict) and "expr" in dim:
                    out |= Expression.from_wire(dim["expr"]).free_vars()
    return out


def symbolic_bindings(tensors: Iterable, extents: Iterable = ()) -> dict[str, int]:
    """Each symbolic dim var of ``tensors`` and ``extents`` bound to the size a bench runs it at: the dim's hint
    (``DEFAULT_SEQ_HINT`` for a bare seq axis), which is what the backend binds when no input is
    supplied. The first hint a var is seen with wins."""
    from emmy.compiler.dim import DEFAULT_SEQ_HINT, Dim  # noqa: PLC0415

    bindings: dict[str, int] = {}
    for dim in (*(dim for tensor in tensors for dim in tensor.shape), *extents):
        if isinstance(dim, Dim) and not dim.is_static:
            for var in dim.expression.free_vars():
                bindings.setdefault(var, dim.hint or DEFAULT_SEQ_HINT)
    return bindings


def kernel_bindings(op) -> dict[str, int]:
    """The sizes a bench of ``op`` binds its symbolic dims to (:func:`symbolic_bindings` over its
    buffers and the loops its body runs: a loop may run over a size no buffer carries) — what a ``perf``
    row of a dynamic kernel records so rows at two sizes stay apart. A tile's axis table can hold an axis
    its body never runs, as a split's combine step holds the slice its partials reduced, and such an
    axis binds nothing: a combine over a fixed number of partials is one kernel at every window."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415

    if isinstance(op, TileOp) and op.op is not None:
        from emmy.compiler.ir.loop.assembly import definitions  # noqa: PLC0415

        formed = formed_from(op)
        body = formed.body if formed is not None else op.loop_body
        # A subroutine's loops are loops the kernel runs; a recurrence's are its own, as a kernel that holds one reads.
        called = (target.body for target in definitions(body) if target.seed is None)
        extents = tuple(loop.axis.extent for stmts in (body, *called) for loop in stmts.loops)
    else:
        extents = tuple(axis.extent for axis in getattr(op, "axes", ()))
    return symbolic_bindings((*op.inputs.values(), *op.outputs.values()), extents)
