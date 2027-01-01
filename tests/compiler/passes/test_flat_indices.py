"""``008_flat_indices`` gives every element access one flat index, simplified under the ranges in scope, and keeps the
dimensions of the accesses they define."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from emmy.compiler.dim import DYNAMIC_DIM_MAX, Dim
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph
from emmy.compiler.ir.address import flat_index
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.kernel.ir import CpAsyncCopy, KernelOp, Tile
from emmy.compiler.ir.stmt import Body, Let, Load, Write, check_input, parse_body
from emmy.compiler.pipeline import RuleSkipped
from emmy.compiler.tensor import Tensor

_RULE = import_module("emmy.compiler.pipeline.passes.lowering.cuda.008_flat_indices")


def _flat(body: str, shapes: dict[str, tuple], paged: tuple = ()) -> KernelOp:
    """``body`` under a 4 x 132 x 8 tile ``(i, j, k)``, its buffers of ``shapes``, through the pass."""
    axes = tuple(Axis(name, extent) for name, extent in (("i", 4), ("j", 132), ("k", 8)))
    kernel = KernelOp(body=Body((Tile(axes=axes, body=parse_body(body)),)))
    tensors = {name: Tensor(name, shape, F32) for name, shape in shapes.items()}
    kernel = KernelOp(
        body=kernel.body,
        inputs={n: t for n, t in tensors.items() if n in kernel.inputs},
        outputs={n: t for n, t in tensors.items() if n in kernel.outputs},
    )
    graph = Graph()
    graph.hints.set("cuda.paged_buffers", paged)
    try:
        return _RULE.rewrite(SimpleNamespace(graph=graph), SimpleNamespace(op=kernel))
    except RuleSkipped:
        return kernel


#: Every cell of the tile ``_flat`` opens: how an index is spelled is the optimizer's, the element it names is not.
AT_I, AT_J, AT_K = np.meshgrid(np.arange(4), np.arange(132), np.arange(8), indexing="ij")


def _names(index, element) -> bool:
    """Whether ``index`` is the element ``element`` at every cell of the tile."""
    return np.array_equal(np.broadcast_to(index.eval({"i": AT_I, "j": AT_J, "k": AT_K}), AT_I.shape), element)


def _accesses(kernel: KernelOp, kind) -> list[str]:
    return [", ".join(str(part) for part in stmt.index) for stmt in kernel.body.iter() if isinstance(stmt, kind)]


def test_an_index_is_row_major_over_the_shape_with_its_symbolic_sizes() -> None:
    index = (Var("a"), Var("b"), Var("c"))
    assert str(flat_index(index, (Dim(4), Dim(132), Dim(8)))) == "a * 1056 + b * 8 + c"
    assert str(flat_index(index, (Dim(4), Dim("seq_len"), Dim(8)))) == "a * (seq_len * 8) + b * 8 + c"
    assert flat_index((Var("a"),), None) == Var("a") and flat_index((), None) == Literal(0, "int")
    with pytest.raises(ValueError, match="an index spells every dim"):
        flat_index((Var("a"), Var("b")), (Dim(4), Dim(132), Dim(8)))


def test_a_buffer_past_the_32_bit_range_widens_each_coordinate() -> None:
    """The cast sits on each coordinate before it meets its stride, never on the finished sum."""
    wide = flat_index(tuple(Var(f"a{n}") for n in range(4)), (Dim(4), Dim(512), Dim(2048), Dim(1024)))
    assert str(wide) == "(long long)a0 * 1073741824 + (long long)a1 * 2097152 + (long long)a2 * 1024 + (long long)a3"


def test_a_symbolic_size_counts_at_its_cap() -> None:
    """A run may pass the size a symbolic axis was traced at, and never its cap: 4 x 4096 x 2048 x 1024 elements pass the
    32-bit range, 4096 x 1024 do not."""
    wide = flat_index(tuple(Var(f"a{n}") for n in range(4)), (Dim(4), Dim("seq_len"), Dim(2048), Dim(1024)))
    assert all(f"(long long)a{n}" in str(wide) for n in range(4))
    assert Dim("seq_len").hint < DYNAMIC_DIM_MAX
    assert "long long" not in str(flat_index((Var("a"), Var("b")), (Dim("seq_len"), Dim(1024))))


def test_a_symbolic_stride_past_the_32_bit_range_is_taken_in_64_bits() -> None:
    """``seq_len * 2048 * 1024`` passes the range from 1,024 on, and its 32-bit product wraps whatever it is multiplied
    with. A stride that stays inside at the size's cap is a 32-bit product still."""
    index = tuple(Var(f"a{n}") for n in range(4))
    wide, narrow = (flat_index(index, (Dim(64), Dim("seq_len"), Dim(rows), Dim(1024))) for rows in (2048, 16))
    assert str(narrow).startswith("(long long)a0 * (seq_len * 16 * 1024) + ")
    assert str(wide).startswith("(long long)a0 * ((long long)seq_len * 2048 * 1024) + ")


def test_a_load_and_a_write_take_one_index() -> None:
    """``(2 * i + 1, j, k)`` into a 16 x 132 x 8 buffer is one row-major element."""
    kernel = _flat("f32 x = load A[2 * i + 1, j, k]\nf32 O[i, j, k] = x", {"A": (16, 132, 8), "O": (4, 132, 8)})
    ((loaded,),) = (stmt.index for stmt in kernel.body.iter() if isinstance(stmt, Load))
    ((stored,),) = (stmt.index for stmt in kernel.body.iter() if isinstance(stmt, Write))
    assert _names(loaded, 1056 * (2 * AT_I + 1) + 8 * AT_J + AT_K) and _names(stored, 1056 * AT_I + 8 * AT_J + AT_K)
    check_input(kernel.body, {"A": "f32", "O": "f32"})


def test_an_access_of_a_paged_buffer_keeps_its_dimensions() -> None:
    """Its index along the paged axis picks the page; a buffer one page spans is one allocation and goes flat."""
    body = "f32 x = load K[i, j, k]\nf32 K[i, j, k] = x"
    paged = _flat(body, {"K": (4, 132, 8)}, paged=(("K", 1, 16),))
    assert _accesses(paged, Load) == _accesses(paged, Write) == ["i, j, k"]
    check_input(paged.body, {"K": "f32"}, ["K"])
    with pytest.raises(ValueError, match="holds one index per dimension"):
        check_input(paged.body, {"K": "f32"})
    whole = _flat(body, {"K": (4, 132, 8)}, paged=(("K", 1, 256),))
    ((loaded,),) = (stmt.index for stmt in whole.body.iter() if isinstance(stmt, Load))
    assert _names(loaded, 1056 * AT_I + 8 * AT_J + AT_K)


def test_what_its_dimensions_define_keeps_them() -> None:
    """A Volta layout is a function of row and column, and a copy's lane offset is split over the tile's row and
    column: both keep the shared slab's coordinates. The copy's source is one allocation and goes flat."""
    body = (
        "Smem(name=s, extents=(16, 64))\n"
        "f32 x = load A[i, j, k]\n"
        "f32 s[i, k] = x swizzle=V70A\n"
        "f32 s[i, k] = x swizzle=B128\n"
        "CpAsyncCopy(smem=s, smem_index=(i, 8), src=A, src_index=(i, j, 0), nbytes=16)\n"
        "CpAsyncCopy(smem=s, smem_index=(0, 0), src=A, src_index=(i, j, 0), nbytes=16, lane_index=(i, 8), lane_rows=8)"
    )
    kernel = _flat(body, {"A": (4, 132, 8)})
    volta, linear = (stmt.index for stmt in kernel.body.iter() if isinstance(stmt, Write))
    assert [str(part) for part in volta] == ["i", "k"] and len(linear) == 1 and _names(linear[0], 64 * AT_I + AT_K)
    plain, lane = (stmt for stmt in kernel.body.iter() if isinstance(stmt, CpAsyncCopy))
    assert len(plain.smem_index) == 1 and _names(plain.smem_index[0], 64 * AT_I + 8)
    assert [str(e) for e in lane.smem_index] == ["0", "0"]
    for copy in (plain, lane):
        assert len(copy.src_index) == 1 and _names(copy.src_index[0], 1056 * AT_I + 8 * AT_J)
    check_input(kernel.body, {"A": "f32"})


def test_a_flat_index_in_a_value_becomes_its_arithmetic() -> None:
    """A staging pass binds a copy's base and its stride along K as ``FlatIndex`` values: the stride is a constant."""
    body = "let base = A[i, j, 0]\nlet stride = A[i, j + 1, 0] - A[i, j, 0]\nf32 x = load A[base + stride]\nf32 O[i, j, k] = x"
    kernel = _flat(body, {"A": (4, 132, 8), "O": (4, 132, 8)})
    (base,) = (stmt for stmt in kernel.body.iter() if isinstance(stmt, Let))
    assert base.name == "base" and _names(base.value, 1056 * AT_I + 8 * AT_J)
    assert _accesses(kernel, Load) == ["base + 8"]


def test_a_lowered_matmul_reaches_code_generation_with_flat_indices() -> None:
    """The scalar tier reads ``a[2 * (16 * block + unit) + r, k]`` of a 64-wide row at one element index, for each of
    its two rows ``r``."""
    from emmy.compiler.ir.cuda.ir import CudaOp
    from tests.compiler.realization import helpers

    case = helpers.load_case(helpers.CASES_DIR / "matmul" / "f32-epilogue-bias.json")
    graph, _ = helpers.lowered(case, case.context())
    (cuda,) = [node.op for node in graph.nodes.values() if isinstance(node.op, CudaOp)]
    kernel = next(op for op in cuda.source_chain() if isinstance(op, KernelOp))
    loads = [stmt for stmt in kernel.body.iter() if isinstance(stmt, Load)]
    assert loads and all(len(stmt.index) == 1 for stmt in loads)
    grid = [(block, unit) for block in range(4) for unit in range(16)]
    read = set()
    for index in {stmt.index[0] for stmt in loads if stmt.input == "a"}:
        row = {suffix: next(name for name in index.free_vars() if name.endswith(suffix)) for suffix in ("_b", "_u")}
        still = dict.fromkeys(index.free_vars(), 0)
        read.add(tuple(index.eval({**still, row["_b"]: block, row["_u"]: unit}) for block, unit in grid))
    for r in range(2):
        assert tuple(64 * (2 * (16 * block + unit) + r) for block, unit in grid) in read
