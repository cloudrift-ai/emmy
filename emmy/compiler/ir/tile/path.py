"""The node walk over the stored Fold tree, and the route a scoped schedule key spells.

Grammar: ``TILE@<kind>.<i>/…/<kind>`` — a ROUTE from the root. Every segment but the last names a
node stood on and the 1-based operand taken from it (``map.1``: at the root map, take operand 1);
the last names the kind of the node arrived at. So ``TILE@map.1/twist.1/inner`` reads "root map,
first operand; the twist there, first operand: a contraction". The kinds are the term's derived
readings (``map`` a zero-axis term, ``reduce`` a planar fold, ``inner`` a bilinear one, ``twist`` a
rescaling carrier, ``scan`` an observed fold), never a stored tag.

A route is unique by construction — the tree is established by the algebra, and a position in it
moves only when the computation does — so there are no ordinals, no shortest-unique search and no
axis names. The kinds are redundant with the positions; they make a key readable and a stale one
fail loudly, at the first segment whose kind is not what stands there.

A placement key names no route: a seam is a subroutine of the kernel's Loop body, spelled by its
content (``pipeline/passes/tile/_subroutine.py``). The classic schedule codec owns which site a
schedule key resolves to; this module owns the walk and the grammar.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The node kinds a route may name — each a derived reading of the term.
KINDS = ("map", "reduce", "inner", "twist", "scan")


class UnknownSiteError(Exception):
    """A node outside the stored tree was used for a placement or lowering lookup."""


def kind(node) -> str:
    """The node's kind as a route names it — its derived reading, in the order the readings nest:
    an observed fold is a ``scan`` whatever it folds, a rescaling carrier is a ``twist`` whatever
    it carries, a bilinear planar fold is an ``inner``."""
    if node.axis is None:
        return "map"
    if node.observe is not None:
        return "scan"
    view = node.as_reduction()
    if view is not None and view.twisted:
        return "twist"
    return "inner" if node.as_contraction() is not None else "reduce"


@dataclass(frozen=True)
class Site:
    """One structural tree position: the node, its axis (``None`` for a zero-axis term), the
    ``hops`` that reach it — ``(kind of the node departed, 1-based operand taken)`` per step from
    the root, the root's own tuple empty — and ``scope``, the axes (by name) the route binds above
    the node. Every Fold but a slab is a site; residence choices on an enclosing edge never hide its
    algebra."""

    node: object
    axis: str | None
    hops: tuple[tuple[str, int], ...]
    scope: tuple[str, ...] = ()

    @property
    def depth(self) -> int:
        return len(self.hops)

    @property
    def path(self) -> str:
        """The route spelled: each departure ``kind.index``, the arrival's kind last."""
        return "/".join((*(f"{label}.{index}" for label, index in self.hops), kind(self.node)))

    def under(self, other: Site) -> bool:
        """Whether this site lies below ``other`` — ``other``'s route is a proper prefix of this one's."""
        return len(self.hops) > len(other.hops) and self.hops[: len(other.hops)] == other.hops


def sites(root) -> tuple[Site, ...]:
    """Every node of ``root``'s tree that carries a schedule decision, as a :class:`Site`, preorder,
    root first — the ONE node walk in the layer. A slab is not a site: a gmem read has no residence,
    partition or tile of its own — the atom reads it through its parent — so it takes no hop. A
    subterm reached down two paths (the epilogue's ``1/l`` cone reads the fold the root also holds)
    is ONE site at the first position that reached it: sharing is edge reuse, and a shared value has
    one schedule — the same rule ``TileOp.sites`` keeps."""
    if root is None:
        return ()
    result: list[Site] = []
    seen: set[int] = set()

    def visit(node, scope: tuple[str, ...], hops: tuple[tuple[str, int], ...]) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        result.append(Site(node=node, axis=node.axis, hops=hops, scope=scope))
        inner = scope if node.axis is None else (*scope, node.axis)
        label = kind(node)
        for position, edge in enumerate(node.operands, start=1):
            if edge.as_slab() is None:
                visit(edge, inner, (*hops, (label, position)))

    visit(root, (), ())
    return tuple(result)


@dataclass(frozen=True)
class _Key:
    family: str
    hops: tuple[tuple[str, int], ...]
    target: str | None  # the arrival's kind; ``None`` for a bare key

    @property
    def bare(self) -> bool:
        return self.target is None


def parse_key(key: str) -> _Key:
    """Split a knob key into its family, its departures and the arrival's kind, rejecting the
    reserved forms and any segment off the grammar."""
    family, at, suffix = key.partition("@")
    if not at:
        return _Key(family=family, hops=(), target=None)
    if suffix.startswith("=") or suffix == "in" or suffix.startswith("in."):
        raise ValueError(f"knob key {key!r} is a reserved form")
    if not suffix:
        raise ValueError(f"knob key {key!r} has an empty @-suffix")
    *departures, arrival = suffix.split("/")
    if arrival not in KINDS:
        raise ValueError(f"knob key {key!r}: the last segment names the node arrived at by kind, one of {KINDS}, not {arrival!r}")
    hops: list[tuple[str, int]] = []
    for comp in departures:
        label, dot, index = comp.partition(".")
        if label not in KINDS:
            raise ValueError(f"knob key {key!r}: unknown path segment {label!r} (kinds are {KINDS})")
        if not dot or not index.isdigit() or int(index) < 1 or str(int(index)) != index:
            raise ValueError(f"knob key {key!r}: departure {comp!r} needs a 1-based operand index, <kind>.<index>")
        hops.append((label, int(index)))
    return _Key(family=family, hops=tuple(hops), target=arrival)


__all__ = [
    "KINDS",
    "Site",
    "UnknownSiteError",
    "kind",
    "parse_key",
    "sites",
]
