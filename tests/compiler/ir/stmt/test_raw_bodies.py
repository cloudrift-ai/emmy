"""The raw bodies of a corpus lowering, and the normalization rules stated over them.

A raw body is what a loop op is constructed over, before normalization; a stored kernel is what one of them
normalizes to. The rules a port of normalization has to keep are stated over these bodies: the normal form of a raw
body is final, and the stored kernel keeps its key.
"""

import pytest
from emmy.emmy_ir import NotTold

from emmy.compiler.ir.stmt import normalize_body, written_out
from tests.compiler.helpers import afresh, key
from tests.compiler.realization import helpers

#: Cases across the families whose raw bodies the rules run over; each lowers in well under a second.
CASES = [
    "attention/sdpa-hd64-wgmma-value-sm90.json",
    "attention/sdpa-hd128-softmax-v-mma.json",
    "fused/gdn-recurrence-state-kv.json",
    "fused/nvfp4-gate-up-requant-place-cut.json",
    "matmul/bf16-mma-sm120.json",
    "matmul/f16-mma-f16acc-tma.json",
    "reduce/computed-provider-coop-t-sm70.json",
    "reduce/cross-cta-sum-kernel.json",
    "reduce/online-softmax-4x128.json",
    "reduce/rms-norm-cut-sweep-work.json",
    "scan/f32-cumsum-warp-prefix.json",
]


def _key(body) -> str | None:
    try:
        return key(body)
    except NotTold:
        return None


@pytest.mark.parametrize("case_path", CASES)
def test_the_raw_bodies_of_a_lowering_normalize_to_their_stored_kernel(case_path):
    case = helpers.load_case(helpers.CASES_DIR / case_path)
    raw = helpers.raw_bodies(case)
    assert raw
    normal = [normalize_body(body) for body in raw]
    for body in normal:
        assert afresh(str(body)) == body, "the normal form is final"
    stored = case.target.op()
    # Told by the key: a raw body and the stored one may be two bodies of one kernel. A kernel with no key has its text.
    if stored.identity_key() not in {written_out(body).identity().key for body in normal}:
        assert key(stored.loop_body) in {_key(body) for body in normal}, "the stored kernel is what one raw body normalizes to"
