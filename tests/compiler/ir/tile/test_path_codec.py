"""The node walk over the stored Fold tree, and the route a scoped schedule key spells.

What these pin: the grammar (``TILE@<kind>.<i>/…/<kind>``: departures with the operand taken, the
arrival's kind last; bare names no route) and the walker (every non-slab node is one site at its
first position, its route the departures that reach it, a contraction's operands taken by stored
position). Which site a schedule key resolves to is the classic schedule codec's; a placement key
names a subroutine, never a route."""

from __future__ import annotations

import pytest

from emmy.compiler.ir.pure import Fold
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile.path import kind, parse_key, sites
from emmy.compiler.pipeline.passes.tile._fromloop import fold_from_loop
from tests.compiler.terms import contraction, projection, slab


def _row_stat(k_name: str = "k", *, load: str = "x", acc: str = "acc0", val: str = "v1") -> Fold:
    """``Σ_k x[m,k]²`` — a planar reduce formed by the lift, its load a slab operand."""
    (loop,) = parse_body(
        f"""
        for {k_name} in 0..512:
            {load}_e = load {load}[m, {k_name}]
            {val} = multiply({load}_e, {load}_e)
            {acc} <- add({acc}, {val}) over {k_name}
        """
    )
    return fold_from_loop(loop)


def _norm_linear_tree() -> tuple[Fold, Fold, Fold]:
    """``root map → inner`` whose A is the normalize cone ``x · rsqrt(stat)`` and whose B is a slab:
    the norm→linear shape. Returns ``(root, product, stat)``."""
    stat = _row_stat("k")
    pro = projection((stat,), parse_body(f"rr = rsqrt({stat.exposes[0]})"))
    cone = projection((pro, slab("xc", "x", "m", "k")), parse_body("xn = multiply(xc, rr)"))
    product = contraction("k", cone, (slab("b_e", "W", "k", "n"), "acc"))
    root = projection((product,), parse_body("o = relu(acc)"))
    return root, product, stat


# ---- the grammar --------------------------------------------------------------------------------- #


def test_a_key_is_departures_then_the_arrival() -> None:
    key = parse_key("TILE@map.1/inner.2/map")
    assert key.family == "TILE" and key.hops == (("map", 1), ("inner", 2)) and key.target == "map"
    assert parse_key("TILE").bare and parse_key("REDUCE@reduce").hops == () and parse_key("REDUCE@reduce").target == "reduce"


@pytest.mark.parametrize("key", ["TILE@in.a", "TILE@in.b.fold.k", "TILE@=x17"])
def test_reserved_forms_rejected(key: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        parse_key(key)


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("TILE@cone", "names the node arrived at by kind"),
        ("TILE@map.1/fold", "names the node arrived at by kind"),
        ("TILE@map/inner", "needs a 1-based operand index"),
        ("TILE@map.0/inner", "needs a 1-based operand index"),
        ("TILE@map.01/inner", "needs a 1-based operand index"),
        ("TILE@a.1/inner", "unknown path segment"),
    ],
)
def test_a_segment_off_the_grammar_is_rejected(key: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_key(key)


# ---- the walker ---------------------------------------------------------------------------------- #


def test_the_walker_routes_by_kind_and_stored_position() -> None:
    root, product, stat = _norm_linear_tree()
    by_node = {id(s.node): s for s in sites(root)}
    assert by_node[id(root)].hops == () and by_node[id(root)].path == "map"
    assert by_node[id(product)].hops == (("map", 1),) and by_node[id(product)].path == "map.1/inner"
    cone, weight = product.operands
    assert by_node[id(cone)].path == "map.1/inner.1/map"
    # A slab is no site: the product's B takes no route, and the cone's own slab operand neither.
    assert id(weight) not in by_node and all(s.node.as_slab() is None for s in by_node.values())
    # The stat sits under the cone's prologue, its route spelling every departure on the way.
    assert by_node[id(stat)].path == "map.1/inner.1/map.1/map.1/reduce" and by_node[id(stat)].axis == "k"
    assert {kind(s.node) for s in by_node.values()} == {"map", "inner", "reduce"}


def test_a_shared_subterm_is_one_site_at_its_first_position() -> None:
    stat = _row_stat("k")
    left = projection((stat,), parse_body(f"l = rsqrt({stat.exposes[0]})"))
    right = projection((stat,), parse_body(f"r = exp({stat.exposes[0]})"))
    root = projection((left, right), parse_body("o = add(l, r)"))
    routes = [s.path for s in sites(root) if s.node is stat]
    assert routes == ["map.1/map.1/reduce"]


def test_a_site_knows_what_it_lies_under() -> None:
    root, product, stat = _norm_linear_tree()
    by_node = {id(s.node): s for s in sites(root)}
    assert by_node[id(stat)].under(by_node[id(product)]) and by_node[id(stat)].under(by_node[id(root)])
    assert not by_node[id(product)].under(by_node[id(stat)]) and not by_node[id(product)].under(by_node[id(product)])
