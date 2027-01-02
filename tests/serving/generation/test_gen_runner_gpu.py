"""Phase-2 multi-layer host-stitch test for ``EmmyGenRunner`` (no vLLM).

Needs CUDA (skips itself otherwise). Builds a tiny multi-layer Qwen3, then runs a whole-model
Python stitch — ``embed`` → per layer (emmy ``pre`` kernels → reconstruct RoPE →
reference causal GQA torch SDPA → emmy ``post`` kernels) → ``final_norm`` → lm_head —
and checks the stitched logits against eager. This is the dress rehearsal for the vLLM
forward (Phase 3) without vLLM's runner, isolating the emmy↔attention interleave.
fp32 (carve correctness is dtype-independent; the fp16 path is covered by the Phase-0 oracle).
"""

import sys

import numpy as np
import pytest

from emmy.compiler.dtype import F16
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import F32_PRODUCTS, operations, recording_kernels, requires_cuda
from tests.serving import helpers

# NOT perf-marked: these are correctness pins (the only regression guards for the serving
# runner's GPU paths), and the ``perf`` gating in the root ``tests/conftest.py`` skips every
# perf-marked item suite-wide under plain ``pytest tests/`` — a perf mark here would silently
# drop these from ``make test`` on GPU machines.
pytestmark = [pytest.mark.xdist_group("cuda")]


def _repeat_kv(x, n_rep):
    b, h, t, d = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _reference_attention(runner, q_np, k_np, v_np, cos, sin, mask, apply_rotary):
    """The carve's attention seam, reconstructed for the host stitch: 2-D q/k/v → [1,H,T,D]
    → RoPE → causal GQA SDPA → 2-D attn_out. (Phase 3 replaces this with vLLM paged attention.)"""
    import torch
    import torch.nn.functional as F

    d, hq, hkv = runner.head_dim, runner.num_heads, runner.num_kv_heads
    t = q_np.shape[0]
    q = torch.from_numpy(np.ascontiguousarray(q_np)).view(t, hq, d).transpose(0, 1).unsqueeze(0)
    k = torch.from_numpy(np.ascontiguousarray(k_np)).view(t, hkv, d).transpose(0, 1).unsqueeze(0)
    v = torch.from_numpy(np.ascontiguousarray(v_np)).view(t, hkv, d).transpose(0, 1).unsqueeze(0)
    q, k = apply_rotary(q, k, cos, sin)
    k, v = _repeat_kv(k, hq // hkv), _repeat_kv(v, hq // hkv)
    attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=runner.scaling)  # [1, Hq, T, D]
    return attn.transpose(1, 2).reshape(t, hq * d).numpy()


def test_bf16_runner_keeps_residual_and_constants_in_bf16(tmp_path):
    import copy

    import torch
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.dtype import encode_bf16
    from emmy.compiler.pipeline.passes.tile._layout import settled_layouts
    from emmy.serving.gen_runner import EmmyGenRunner
    from emmy.serving.twins import LayoutScope, capture_twin_graphs, plan_layouts

    config = Qwen3Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    runner = EmmyGenRunner.from_model(model, dtype_str="bfloat16", decode_bucket=4, max_tokens=4)
    pre = runner._pre_decode[0].program
    post = runner._post_decode[0].program

    config.save_pretrained(tmp_path)
    twins = capture_twin_graphs(str(tmp_path), decode_bucket=4, prefill_bucket=0, symbolic=False, dtype="bfloat16")
    for name, program in (("pre4", pre), ("post4", post)):
        # The runner's narrower twin settles each weight's layout before this one compiles; the twin alone compiles
        # under the same layouts, else a weight read in the other layout is another kernel.
        scope = LayoutScope()
        scope.record(name, plan_layouts(program.plan))
        with settled_layouts(scope.settled()):
            twin_plan = plan_from_graph(CudaBackend(tune_db="auto").compile(twins[name]))
        assert set(program.plan.kernels) == set(twin_plan.kernels)

    for program in (pre, post):
        buffers = {b.name: b.dtype.name for b in program.plan.buffers}
        assert all(buffers[n] == "bf16" for n in program.plan.inputs + program.plan.outputs)
    weight_name = next(n for n, w in pre.plan.weights.items() if w.source_path.endswith("input_layernorm.weight"))
    expected = encode_bf16(model.model.layers[0].input_layernorm.weight.detach().float().numpy())
    actual = pre.buffer_view(weight_name).view(torch.uint16).cpu().numpy()
    np.testing.assert_array_equal(actual, expected)
    assert expected[0] == 0x3F80

    hidden = runner.embed_device(torch.tensor([1, 2], device="cuda"))
    assert hidden.dtype == torch.bfloat16
    q, k, v = runner.forward_layer_pre_device(0, hidden)
    assert all(x.dtype == torch.bfloat16 for x in (q, k, v))
    out = runner.forward_layer_post_device(0, q, hidden)
    assert out.dtype == torch.bfloat16
    assert runner.final_norm_device(out).dtype == torch.bfloat16

    eager = copy.deepcopy(model).cuda()
    ids = torch.tensor([1, 2], device="cuda")
    positions = torch.arange(len(ids), device="cuda")[None]
    hidden = runner.embed_device(ids)

    def stitched():
        q2, k2, v2 = runner.forward_layer_pre_device(0, hidden)
        q = q2.view(1, len(ids), runner.num_heads, runner.head_dim).transpose(1, 2)
        k = k2.view(1, len(ids), runner.num_kv_heads, runner.head_dim).transpose(1, 2)
        v = v2.view(1, len(ids), runner.num_kv_heads, runner.head_dim).transpose(1, 2)
        cos, sin = eager.model.rotary_emb(hidden[None], positions)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = _repeat_kv(k, runner.num_heads // runner.num_kv_heads)
        v = _repeat_kv(v, runner.num_heads // runner.num_kv_heads)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=runner.scaling)
        attn = attn.transpose(1, 2).reshape(len(ids), -1)
        return runner.final_norm_device(runner.forward_layer_post_device(0, attn, hidden))

    with torch.no_grad():
        got = stitched()
        reference = eager.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        again = stitched()
    # Compare on the same card: CPU and CUDA BF16 kernels can round differently, and a sum the compiler
    # reassociates can land a BF16 value one or two ulps from eager's (two of 128 elements on an A100 and a
    # V100 at 2.4). Two BF16 ulps still catch a BF16 transport or cast error.
    ulp = torch.finfo(torch.bfloat16).eps
    torch.testing.assert_close(got, reference, atol=2 * ulp * reference.abs().max().item(), rtol=2 * ulp)
    assert torch.equal(got, again)

    wide = torch.full((2, config.hidden_size), 70000.0, dtype=torch.bfloat16, device="cuda")
    assert torch.isfinite(runner.forward_layer_pre_device(0, wide)[0]).all()
    assert torch.isinf(torch.tensor(70000.0, dtype=torch.float16, device="cuda"))


def test_gen_runner_stitch_matches_eager(built):
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    from emmy.compiler.trace.huggingface import build_causal_mask

    pair = built("qwen3.l3")  # fp32; build_attention_split_wrapper does NOT mutate the module
    runner, model, config = pair.runner, pair.model, pair.config
    assert runner.num_layers == config.num_hidden_layers

    t = 7
    input_ids = list(range(1, t + 1))
    position_ids = torch.arange(t).unsqueeze(0)
    mask = build_causal_mask(t, torch.float32)  # [1, 1, T, T]
    cos, sin = model.model.rotary_emb(torch.zeros(1, t, config.hidden_size), position_ids)

    # --- emmy host stitch ---
    hidden = runner.embed(input_ids)  # np [T, H]
    for layer in range(runner.num_layers):
        residual = hidden
        q, k, v = runner.forward_layer_pre(layer, hidden, position_ids)
        attn_out = _reference_attention(runner, q, k, v, cos, sin, mask, apply_rotary_pos_emb)
        hidden = runner.forward_layer_post(layer, attn_out, residual)
    hidden = runner.final_norm(hidden)
    with torch.no_grad():
        logits_dep = model.lm_head(torch.from_numpy(np.ascontiguousarray(hidden))).numpy()  # [T, vocab]

        # --- eager reference ---
        eager = model(torch.tensor([input_ids], dtype=torch.long)).logits[0].numpy()  # [T, vocab]

    assert logits_dep.shape == eager.shape
    np.testing.assert_allclose(logits_dep, eager, rtol=2e-3, atol=2e-3)
    # next-token greedy agrees too
    assert int(np.argmax(logits_dep[-1])) == int(np.argmax(eager[-1]))


@pytest.mark.skip(reason="large fused schedule composition is not yet lazy")
def test_gen_runner_gemma4_heterogeneous_stitch():
    """Gemma-4 (gap #9): global (``full_attention``) layers use a LARGER head_dim (``global_head_dim``)
    and ``attention_k_eq_v`` (no ``v_proj`` → V reuses K's projection) than the sliding layers, so the
    runner must carry PER-LAYER attention metadata — a single (num_heads, head_dim) misshapes the global
    layers' ``o_proj``. Stitches the whole tiny gemma-4 trunk with per-layer dims + per-layer-type RoPE
    (full-causal since T < sliding_window) and checks it against the HF trunk's own hidden states."""
    pytest.importorskip("transformers.models.gemma4")
    import torch
    import torch.nn.functional as F
    import transformers

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    from emmy.serving.gen_runner import EmmyGenRunner

    config = transformers.Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,  # 3 sliding + a forced-global last layer
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,  # global layers: larger head_dim than sliding (16)
        attention_k_eq_v=True,  # global layers: no v_proj (V reuses K)
        num_global_key_value_heads=2,  # required when attention_k_eq_v
        max_position_embeddings=128,
        sliding_window=64,
        hidden_size_per_layer_input=0,  # dense: no PLE
    )
    torch.manual_seed(0)
    model = transformers.Gemma4ForCausalLM(config).to(torch.float32).eval()
    trunk = model.model
    # The heterogeneity must actually be present, else the test proves nothing.
    assert trunk.layers[0].self_attn.head_dim != trunk.layers[-1].self_attn.head_dim
    assert trunk.layers[-1].self_attn.v_proj is None  # global attention_k_eq_v
    # Pin layer_scalar off 1 per layer (fresh models hold 1.0, masking a dropped multiply — the
    # 12B checkpoint ranges 0.005–0.92 and dropping it overflows fp16 by mid-network).
    for i, blk in enumerate(trunk.layers):
        blk.layer_scalar.fill_(0.6 + 0.1 * i)

    runner = EmmyGenRunner.from_model(model, dtype_str="float32", decode_bucket=16)
    assert runner.num_layers == config.num_hidden_layers

    t = 24  # > decode_bucket, < sliding_window (→ every layer is full-causal)
    ids = torch.randint(0, config.vocab_size, (1, t))
    pos = torch.arange(t).unsqueeze(0)
    with torch.no_grad():
        ref = trunk(input_ids=ids).last_hidden_state.squeeze(0)  # [T, H]
    cos_sin = {lt: trunk.rotary_emb(ref[None], pos, lt) for lt in set(config.layer_types)}
    causal = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)[None, None]

    hidden = runner.embed(ids.squeeze(0).numpy())
    for layer in range(runner.num_layers):
        hd, nh, nkv, sc = runner.layer_meta(layer)  # PER-LAYER dims
        residual = hidden
        q2, k2, v2 = runner.forward_layer_pre(layer, hidden)
        q = torch.from_numpy(np.ascontiguousarray(q2)).view(t, nh, hd).transpose(0, 1)[None]
        k = torch.from_numpy(np.ascontiguousarray(k2)).view(t, nkv, hd).transpose(0, 1)[None]
        v = torch.from_numpy(np.ascontiguousarray(v2)).view(t, nkv, hd).transpose(0, 1)[None]
        cos, sin = cos_sin[config.layer_types[layer]]  # per-layer-type rope (its own head_dim)
        q, k = apply_rotary_pos_emb(q, cos, sin), apply_rotary_pos_emb(k, cos, sin)  # per-tensor (gemma-4)
        k, v = _repeat_kv(k, nh // nkv), _repeat_kv(v, nh // nkv)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=causal, scale=sc)
        ao = ao.transpose(1, 2).reshape(t, nh * hd).contiguous().numpy()
        hidden = runner.forward_layer_post(layer, ao, residual)
    got = runner.final_norm(hidden)

    np.testing.assert_allclose(got, ref.numpy(), rtol=2e-3, atol=2e-3)


def test_gen_runner_device_path_matches_host(built):
    """The device-resident decode path (``run_device`` / ``*_device``) must match the host numpy
    path for the real ``T`` rows (``T <= decode_bucket``) — stale prefix padding never leaks
    because pre/post are per-token-independent. Regression guard for Phase A.

    This carried an ``xfail`` while the lane compiled cold: the offline-weights refit steered this
    tiny fp32 shape onto a TMA-staged pick with run-to-run last-ulp instability, so bit parity was
    not a property the test could hold. The golden decides the pick now, so the shape lands on one
    schedule every run; the two paths agree to that schedule's run-to-run order of atomic adds
    (``helpers.assert_same_schedule``)."""
    import torch

    runner = built("qwen3.l2.b16").runner
    if not runner.has_device_decode:
        pytest.skip("decode-bucket programs unavailable for this shape")

    t = 5  # <= decode_bucket
    ids = list(range(1, t + 1))
    ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
    attn_width = runner.num_heads * runner.head_dim

    # embed / pre / post run the SAME GPU kernels on both paths → equal up to an atomic split's summation order.
    h_np = runner.embed(ids)
    h_t = runner.embed_device(ids_t)
    helpers.assert_same_schedule(h_t.cpu().numpy(), h_np)

    q_np, k_np, v_np = runner.forward_layer_pre(0, h_np)
    q, k, v = runner.forward_layer_pre_device(0, h_t)
    helpers.assert_same_schedule(q.cpu().numpy(), q_np)
    helpers.assert_same_schedule(k.cpu().numpy(), k_np)
    helpers.assert_same_schedule(v.cpu().numpy(), v_np)

    attn = np.random.RandomState(0).randn(t, attn_width).astype(runner._np_dtype)
    out_np = runner.forward_layer_post(0, attn, h_np)
    out_t = runner.forward_layer_post_device(0, torch.from_numpy(attn).cuda(), h_t)
    helpers.assert_same_schedule(out_t.cpu().numpy(), out_np)

    # final_norm runs a torch module CPU (host) vs the deep-copied CUDA module (device) — fp32 ULPs.
    fn_np = runner.final_norm(h_np)
    fn_t = runner.final_norm_device(h_t)
    np.testing.assert_allclose(fn_np, fn_t.cpu().numpy(), rtol=1e-4, atol=1e-4)
    # the host final_norm must still work AFTER the device path moved nothing in place (deepcopy):
    np.testing.assert_array_equal(fn_np, runner.final_norm(h_np))


def test_gen_runner_moe_stitch_matches_eager(built):
    """MoE third seam (OLMoE): the device stitch — emmy ``pre`` → reference SDPA → emmy
    ``post_attn`` + torch router + shared expert program + weighted combine — must match eager
    logits. Also pins the program-count contract: ONE expert program serves every layer
    (weights are inputs), so program count does not scale with num_experts."""
    import torch
    import torch.nn.functional as F
    from transformers.models.olmoe.modeling_olmoe import apply_rotary_pos_emb

    pair = built("olmoe.l3.b16")
    runner, model, config = pair.runner, pair.model, pair.config
    assert runner._moe is not None and runner._expert_sym is not None
    assert runner._expert_sym.input_names == ["x", "w_gate_up", "w_down"]

    t = 7
    ids = torch.arange(1, t + 1, dtype=torch.long)
    pos = torch.arange(t).unsqueeze(0)
    cos, sin = model.model.rotary_emb(torch.zeros(1, t, config.hidden_size), pos)
    cos_d, sin_d = cos.cuda(), sin.cuda()
    mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)[None, None].cuda()
    hd, nh, nkv = runner.head_dim, runner.num_heads, runner.num_kv_heads

    hidden = runner.embed_device(ids.cuda())
    for layer in range(runner.num_layers):
        residual = hidden
        q2, k2, v2 = runner.forward_layer_pre_device(layer, hidden)
        q = q2.view(t, nh, hd).transpose(0, 1)[None]
        k = k2.view(t, nkv, hd).transpose(0, 1)[None]
        v = v2.view(t, nkv, hd).transpose(0, 1)[None]
        q, k = apply_rotary_pos_emb(q, k, cos_d, sin_d)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=runner.scaling)
        ao = ao.transpose(1, 2).reshape(t, nh * hd).contiguous()
        hidden = runner.forward_layer_post_device(layer, ao, residual)
    got = runner.final_norm_device(hidden)
    with torch.no_grad():
        logits = model.lm_head(got.cpu()).numpy()
        eager = model(ids.unsqueeze(0)).logits[0].numpy()
    np.testing.assert_allclose(logits, eager, rtol=2e-3, atol=2e-3)
    assert int(np.argmax(logits[-1])) == int(np.argmax(eager[-1]))


def test_moe_expert_program_takes_the_widest_admitted_step(built):
    """Every row of a step can route to ONE expert, and the widest step the plugin admits is the
    prefill capacity PLUS the decode-bucket rider allowance — which is exactly the width vLLM's
    profiling run uses. The pre/post twins split that step row-wise, but the routed dispatch does
    not: it hands one expert program all the rows that chose it. Sizing that program at the
    capacity alone makes every rider-width step die in ``set_sym_values``."""
    import torch

    from emmy.serving.release import EXPERT_PREFILL_M

    pair = built("olmoe.l1.rider")
    runner, config = pair.runner, pair.config
    capacity, bucket = 512, 16  # the table's ``olmoe.l1.rider`` shape
    assert runner.rider_width == bucket, "the rider split must exist for this to be the widest step"

    t = capacity + bucket
    # The launch has to land on the SYMBOLIC expert program: the static M=256 twin serves every
    # row set up to EXPERT_PREFILL_M, and a step inside that range never reaches — so never pins
    # — the capacity this test is about.
    assert t > EXPERT_PREFILL_M
    hd, nh = runner.head_dim, runner.num_heads
    residual = torch.randn(t, config.hidden_size, dtype=torch.float32).cuda()
    attn_out = torch.randn(t, nh * hd, dtype=torch.float32).cuda()

    out = runner.forward_layer_post_device(0, attn_out, residual)

    assert out.shape == (t, config.hidden_size)


def test_moe_fixed_slot_combine_matches_routed_oracle(built):
    """The fixed-slot combine (``_moe_combine_slots`` — selector write → the layer's slot program →
    score matmul) must match ``combine_routed_experts`` (the routed parity oracle) on random
    routings: random ``xn`` rows route to different top-k expert sets, so the selector write, the
    gathers from the stacked tensors, and the score combine are all exercised across routings.
    fp32 allclose — the two paths sum the k partials in different orders."""
    import torch

    pair = built("olmoe.l2.b16")
    runner, config = pair.runner, pair.config
    assert runner.has_moe_fixed_slot, "the fixed-slot tier must build for the plain OLMoE expert shape"
    runner._ensure_device()
    k = config.num_experts_per_tok
    assert runner._expert_slots["examples"][1].shape == (k,) and runner._slot_partials.shape[0] == k
    programs = [m["slots"].program for m in runner._moe]
    assert len({p.regions().get("scratch", (None,))[0] for p in programs}) == 1, "the layers' slot programs share scratch"
    assert len({p.executor.buffer("sel")[0] for p in programs}) == 1, "the layers' slot programs share the selector"
    assert {p.executor.buffer(m["slots"].output_names[0])[0] for p, m in zip(programs, runner._moe, strict=True)} == {
        runner._slot_partials.data_ptr()
    }, "every layer's slot program lands its partials in the one shared tensor"
    for p, m in zip(programs, runner._moe, strict=True):
        assert {n: p.executor.buffer(n)[0] for n in m["inputs"]} == {n: t.data_ptr() for n, t in m["inputs"].items()}
    pooled = {key.partition(":")[2] for key in runner._expert_slots["arena"]._backings}
    assert not pooled & set(runner._moe[0]["inputs"]), "the slot arena holds no copy of a layer's experts"

    torch.manual_seed(1)
    for layer in (0, 1):
        moe = runner._moe[layer]
        for _ in range(4):
            xn = torch.randn(1, config.hidden_size, device="cuda")
            got = runner._moe_combine_slots(moe, xn)
            ref = runner._moe_combine(moe, xn)
            assert got.shape == ref.shape == xn.shape
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


def test_sliced_experts_run_a_decode_step_through_the_decode_bucket_slot_program():
    """On experts sliced across ranks a decode step up to the bucket rides the fixed slots, and every row's picks go
    through ONE launch of a slot program (``slot_rows``), each row against its own picks, instead of one launch per row:
    the narrowest of the slot widths that holds the step. The rows past the step's keep an earlier step's picks and inputs and no row reads
    their partials: steps of several widths, back to back, each match the routed oracle."""
    import torch

    from emmy.compiler.backend.plan_cache import PlanTemplateCache
    from emmy.serving.gen_runner import EmmyGenRunner
    from emmy.serving.release import slot_widths

    make_model, kwargs = helpers.RUNNERS["olmoe.l2.b16"]
    model = make_model()
    # The lane golden holds no program at the bucket's width: the prior picks it beside the golden's rows.
    with helpers.evidence_scope(strict=False):
        runner = EmmyGenRunner.from_model(model, plan_cache=PlanTemplateCache(), expert_slices=2, **kwargs)
    runner._ensure_device()
    bucket, k = kwargs["decode_bucket"], model.config.num_experts_per_tok
    assert runner.moe_slot_width == bucket
    assert runner._slot_rows_partials.shape == (bucket, k, model.config.hidden_size)
    assert all(tuple(m["slot_rows"]) == slot_widths(bucket) for m in runner._moe)

    torch.manual_seed(1)
    for layer, rows in ((0, bucket), (0, 3), (1, 5), (1, 2)):
        moe = runner._moe[layer]
        xn = torch.randn(rows, model.config.hidden_size, device="cuda")
        got = runner._moe_combine_slots(moe, xn)
        assert got.shape == xn.shape
        torch.testing.assert_close(got, runner._moe_combine(moe, xn), rtol=1e-4, atol=1e-5)


def test_sliced_experts_run_a_steps_experts_through_the_grouped_prefill_programs():
    """On experts sliced across ranks, a step's experts run through the grouped prefill programs, ``EXPERT_GROUP``
    experts per launch, each launch's last padded: an expert routed up to the decode bucket's rows in one block of that
    many, a wider one in blocks of ``EXPERT_PREFILL_M`` rows. The step combines to what the per-expert tiers give, with
    experts past one block among them."""
    import torch

    from emmy.compiler.backend.plan_cache import PlanTemplateCache
    from emmy.serving.gen_runner import EmmyGenRunner
    from emmy.serving.release import EXPERT_PREFILL_M

    make_model, kwargs = helpers.RUNNERS["olmoe.l1.rider"]
    model = make_model()
    with helpers.evidence_scope(strict=False):
        runner = EmmyGenRunner.from_model(model, plan_cache=PlanTemplateCache(), expert_slices=2, **kwargs)
    runner._ensure_device()
    moe = runner._moe[0]
    assert set(moe["blocks"]) == {runner._decode_bucket, EXPERT_PREFILL_M}
    hidden = model.config.hidden_size
    torch.manual_seed(3)
    # 300 alike rows: each of their experts takes all of them, more than one block; 40 more spread thin.
    xn = torch.cat([torch.randn(1, hidden).expand(EXPERT_PREFILL_M + 44, hidden), torch.randn(40, hidden)]).cuda()
    got = runner._moe_combine(moe, xn)
    grouped = moe.pop("blocks")
    try:
        ref = runner._moe_combine(moe, xn)
    finally:
        moe["blocks"] = grouped
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


def test_paged_experts_combine_identically_and_keep_the_budget(monkeypatch, built, build_runner):
    """``EMMY_GEN_EXPERTS_GPU`` below the expert count pages the experts: a token's picks of the budget are device
    slots and the rest resident experts, the first ones, which stay on the device with no host copy. The other
    experts' weights live in pinned host memory, each layer's slot program reads them through the pager's page
    tables, and the paging program ahead of it moves each step's routed host experts into the layer's slots, evicting
    the least recently used. The output does not change by a bit against the all-resident runner, and after every
    step the device holds the budget's pages at most, among them the experts the step just routed."""
    import numpy as np
    import torch

    reference = built("olmoe.l2.b16").runner
    reference._ensure_device()  # before the budget: the reference holds every expert on the device
    num_e, k = reference._moe[0]["num_experts"], reference._moe[0]["top_k"]
    budget = k + 1
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(budget))
    pair = build_runner("olmoe.l2.b16")
    runner, config = pair.runner, pair.config
    assert runner.has_moe_fixed_slot and runner._expert_slots["paged"] == (slots := k, resident := 1)
    runner._ensure_device()
    assert all("pager" in m and m["paging"] == (slots, resident) for m in runner._moe)
    # The host holds only the experts off the device.
    assert all(raw.numel() == (num_e - resident) * m["bytes"][n] for m in runner._moe for n, (_, raw, _) in m["inputs"].items())
    plan = runner._expert_slots["plan"]
    assert plan.paged["w_gate_up"] == (0, 1, slots) and plan.paged["w_down"] == (0, 1, slots)
    assert any(".inspect." in lc.node_id for lc in plan.launches) and any(".page." in lc.node_id for lc in plan.launches)

    torch.manual_seed(3)
    for layer in (0, 1):
        m = runner._moe[layer]
        for _ in range(16):
            xn = torch.randn(1, config.hidden_size, device="cuda")
            torch.testing.assert_close(
                runner._moe_combine_slots(m, xn), reference._moe_combine_slots(reference._moe[layer], xn), rtol=0, atol=0
            )
            routed = set(runner._route(m, xn, None)[-1].reshape(-1).tolist())
            slot_page = np.frombuffer(m["slots"].program.executor.read("w_down__slot_page"), dtype=np.int64)
            held = {int(page) for page in slot_page[:slots] if page < num_e}
            assert not held & set(range(resident)) and routed <= held | set(range(resident)), (routed, held)
            # The routed path reads every expert at its home: a resident one on the device, the others in place.
            torch.testing.assert_close(runner._moe_combine(m, xn), reference._moe_combine(reference._moe[layer], xn), rtol=0, atol=0)


def test_an_expert_order_names_the_resident_experts_and_changes_no_bit(monkeypatch, tmp_path, built, build_runner):
    """``EMMY_GEN_EXPERTS_ORDER`` stores each paged layer's experts in the file's order, so the resident experts are
    the order's first and the pinned host pages hold the rest, and the router's picks are mapped to their stored
    places. The output does not change by a bit against the all-resident runner in the checkpoint's order: the
    fixed-slot decode, and the routed combine on one row and on many."""
    import json

    import torch

    reference = built("olmoe.l2.b16").runner
    reference._ensure_device()  # before the budget and the order
    num_e, k = reference._moe[0]["num_experts"], reference._moe[0]["top_k"]
    torch.manual_seed(5)
    orders = {str(m["layer"]): torch.randperm(num_e).tolist() for m in reference._moe}
    (path := tmp_path / "order.json").write_text(json.dumps({"layers": orders}))
    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(k + 3))
    monkeypatch.setenv("EMMY_GEN_EXPERTS_ORDER", str(path))
    pair = build_runner("olmoe.l2.b16")
    runner, config = pair.runner, pair.config
    runner._ensure_device()

    resident = 3
    for m, ref in zip(runner._moe, reference._moe, strict=True):
        order = orders[str(m["layer"])]
        assert m["paging"] == (k, resident) and m["position"].tolist() == torch.argsort(torch.tensor(order)).tolist()
        for n, (on_device, raw, _) in m["inputs"].items():
            checkpoint = ref["inputs"][n][order]
            torch.testing.assert_close(on_device, checkpoint[:resident], rtol=0, atol=0)
            host = checkpoint[resident:].cpu().contiguous()
            assert torch.equal(raw[: host.numel() * host.element_size()], host.view(-1).view(torch.uint8))
        for rows in (1, 1, 1, 1, 5, 5):
            xn = torch.randn(rows, config.hidden_size, device="cuda")
            torch.testing.assert_close(runner._moe_combine(m, xn), reference._moe_combine(ref, xn), rtol=0, atol=0)
            torch.testing.assert_close(runner._moe_combine_slots(m, xn[:1]), reference._moe_combine_slots(ref, xn[:1]), rtol=0, atol=0)


def test_a_streamed_expert_load_reads_shapes_first_and_places_each_layer_as_it_reads_it(tmp_path):
    """Under an expert budget a quantized checkpoint's routed experts load as their headers alone, the shapes and
    dtypes a full read gives, and the device path reads one MoE layer's values at a time and places it before the
    next: its first experts on the device, the others in pinned host memory, the values the full read gives."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.trace.huggingface import load_quantized_split
    from emmy.serving.gen_runner import _place_experts
    from tests.serving.helpers import fp8_block_checkpoint, qwen3_5_moe_model

    fp8_block_checkpoint(qwen3_5_moe_model(layer_types=["full_attention"] * 2).half(), tmp_path)
    _, whole = load_quantized_split(tmp_path, torch.float16)
    _, shapes = load_quantized_split(tmp_path, torch.float16, experts="meta")
    assert shapes["fmt"] == whole["fmt"] == "f8e4m3"
    for layer, tensors in whole["layers"].items():
        assert {n: (t.shape, t.dtype) for n, t in shapes["layers"][layer].items()} == {n: (t.shape, t.dtype) for n, t in tensors.items()}
        assert all(t.is_meta for t in shapes["layers"][layer].values())
        read = load_quantized_split(tmp_path, torch.float16, trunk=False, layer_range=(layer, layer + 1))[1]["layers"][layer]
        # Of eight experts, two picks a token: a budget of five is two slots and three resident experts.
        placed = _place_experts(read, (2, 3))
        for name, t in tensors.items():
            on_device, raw, _ = placed[name]
            assert torch.equal(on_device.cpu(), t[:3])
            assert torch.equal(raw[: t[3:].nbytes].view(t.dtype).reshape(t[3:].shape), t[3:])


def test_moe_slot_program_matches_direct_expert(built):
    """The fixed-slot program (the k experts' weights gathered from the E-stacked tensors by the selector) must
    match the DIRECT M=1 expert program on every expert of every MoE layer: the gather is an index into the same
    bytes, so both compute the same expert on the same row. Runs each expert through both paths; they agree to
    an atomic split's summation order (``helpers.assert_same_schedule``)."""
    import torch

    from emmy.compiler.backend.gpu_lock import gpu_lock

    pair = built("olmoe.l2.b16")
    runner, config = pair.runner, pair.config
    assert runner.has_moe_fixed_slot
    runner._ensure_device()

    torch.manual_seed(2)
    for moe in runner._moe:
        p = moe["slots"].program
        for e in range(config.num_experts):
            x = torch.randn(1, config.hidden_size, device="cuda")
            with gpu_lock():
                direct = _launch(runner, moe, x, [int(i == e) for i in range(config.num_experts)])  # the direct M=1 twin
                runner._slot_sel.fill_(e)  # every slot picks this expert
                with p.on_stream(torch.cuda.current_stream()):
                    p.upload_prefix_device({"x": x.detach().contiguous()})
                    p.run_once()
            torch.cuda.synchronize()
            got = runner._slot_partials[0:1]
            helpers.assert_same_schedule(got.cpu().numpy(), direct.cpu().numpy(), f"expert {e}: slot program != direct")


def test_moe_expert_shape_groups_compile_and_dispatch_per_layer(built):
    """Layers whose per-expert weight SHAPE differs need one expert program set each.

    EXL3's mixed bit allocation is the live case (K varies per layer, so the codes shape does),
    and a single shared program used to raise on it. Reproduced here without a quantized
    checkpoint by re-minting layer 1's experts at a wider intermediate size: the runner must
    build two shape groups, keep every tier per group, and route each layer's launches — routed
    and fixed-slot alike — through its OWN group's programs."""
    import torch

    from tests.serving.helpers import WIDE_EXPERT as wide

    pair = built("olmoe.l2.e4.b8.wide")
    runner, config = pair.runner, pair.config
    h = config.hidden_size
    assert len(runner._expert_tiers) == 2, "two distinct expert shapes must build two program sets"
    assert [m["group"] for m in runner._moe] == [0, 1]
    for g, tiers in enumerate(runner._expert_tiers):
        assert tiers["sym"] is not None and tiers["one"] is not None, f"group {g} lost a tier"
    assert runner.has_moe_fixed_slot, "the fixed-slot tier must build for every group"

    torch.manual_seed(1)
    for layer, inter in ((0, config.intermediate_size), (1, wide)):
        moe = runner._moe[layer]
        gu, dn = moe["inputs"]["w_gate_up"], moe["inputs"]["w_down"]
        assert gu.shape[1] == 2 * inter, "the group's store must carry that layer's own shape"
        for t in (1, 8):
            x = torch.randn(t, h, device="cuda")
            expert = 2
            got = _launch(runner, moe, x, [t if i == expert else 0 for i in range(config.num_experts)])
            gate, up = torch.nn.functional.linear(x, gu[expert].cuda()).chunk(2, dim=-1)
            ref = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, dn[expert].cuda())
            torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)
        xn = torch.randn(1, h, device="cuda")
        torch.testing.assert_close(runner._moe_combine_slots(moe, xn), runner._moe_combine(moe, xn), rtol=2e-3, atol=2e-3)


def _launch(runner, moe, x, counts):
    """``_launch_experts`` on rows already in expert order, its outputs back in that order."""
    import torch

    out, at = runner._launch_experts(moe, x, torch.arange(x.shape[0], device=x.device), counts)
    return out.index_select(0, at)


@pytest.mark.parametrize("swap,m256", [(True, True), (True, False), (False, True)], ids=["swap", "swap-symbolic", "copy"])
def test_routed_experts_run_every_tier_in_one_call(build_runner, swap, m256):
    """One ``_launch_experts`` call runs each hit expert on the tier its row count fits — the M=1
    twin, the decode-bucket twin and the static M=256 prefill twin, or the symbolic program where
    that twin is missing — and returns every expert's output in its own rows, matching the eager
    expert. Each run takes its expert's weight slices by pointer swap, or by copy as a tier with
    TMA descriptors does, so a stale swap or copy would give an expert another one's weights."""
    import torch

    from emmy.compiler.backend.gpu_lock import gpu_lock

    pair = build_runner("olmoe.l1.b4")
    runner, config = pair.runner, pair.config
    assert runner._expert_m256 is not None, "the M=256 prefill twin must build for the plain OLMoE expert shape"
    if not m256:
        runner._expert_tiers[0]["m256"] = None
    if not swap:
        runner._expert_swap_safe = dict.fromkeys(runner._expert_swap_safe, False)
    runner._ensure_device()

    moe = runner._moe[0]
    torch.manual_seed(3)
    for picks in ({0: 1, 3: 3, 7: 10}, {1: 5, 2: 1, 4: 10, 6: 2}):
        counts = [picks.get(e, 0) for e in range(config.num_experts)]
        x = torch.randn(sum(counts), config.hidden_size, device="cuda")
        with gpu_lock():
            got = _launch(runner, moe, x, counts)
        torch.cuda.synchronize()
        start = 0
        for e, t in sorted(picks.items()):
            rows = x[start : start + t]
            gate, up = torch.nn.functional.linear(rows, moe["inputs"]["w_gate_up"][e]).chunk(2, dim=-1)
            ref = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, moe["inputs"]["w_down"][e])
            torch.testing.assert_close(got[start : start + t], ref, rtol=1e-4, atol=1e-5)
            start += t


def test_decode_twin_shares_weight_buffers(built):
    """The static decode-bucket twin must NOT hold a second on-GPU copy of the layer's
    weights: every non-trivial constant buffer in a decode program shares its device
    allocation with the symbolic sibling (one upload per weight — the plan's
    duplicate-weights memory artifact, ~2× the trunk when regressed)."""
    runner = built("qwen3.l1.b16").runner
    if not runner.has_device_decode:
        pytest.skip("decode-bucket programs unavailable for this shape")

    def const_ptrs(prog):
        """{base device pointer: nbytes} of every constant buffer in a built program."""
        p = prog.program
        return {p.executor.buffer(b.name)[0]: p.buffer_nbytes(b.name) for b in p.plan.buffers if b.role == "constant"}

    for sym, dec in ((runner._pre[0], runner._pre_decode[0]), (runner._post[0], runner._post_decode[0])):
        sym_ptrs = const_ptrs(sym)
        shared = unshared = 0
        for ptr, nbytes in const_ptrs(dec).items():
            if nbytes < 1024:  # scalars / tiny synthetics may legitimately differ per build
                continue
            if ptr in sym_ptrs:
                shared += nbytes
            else:
                unshared += nbytes
        assert shared > 0, "expected the decode twin to share weight buffers with the symbolic program"
        assert unshared == 0, f"decode twin holds {unshared} bytes of duplicated weight buffers"


def test_device_residents_allocated_eagerly(build_runner):
    """Every device-resident buffer must exist right after ``from_model`` — vLLM sizes its
    KV cache from a profiling pass that runs after model construction, so a lazy allocation
    at the first small-batch decode (the ~1.9 GiB gemma-4-12B embed table) lands on memory
    the KV cache already claimed and OOMs at high --gpu-memory-utilization. Found on a real
    RTX 5090; a concurrent bench masks it (batched decode rides the symbolic path) until
    concurrency drains."""
    runner = build_runner("qwen3.l1.b16").runner
    if not runner.has_device_decode:
        pytest.skip("decode-bucket programs unavailable for this shape")

    assert getattr(runner, "_dev_ready", False), "device residents must be allocated at construction, not first decode"
    assert runner._embed_weight_dev.is_cuda and runner._embed_weight is None, "the device holds the only copy of the table"
    assert next(runner._norm_dev.parameters()).is_cuda


def test_adopted_raw_embed_table_matches_folded_gather(build_runner):
    """``adopt_embed_table`` (the tied lm_head↔embed sharing that returns ~2 GiB to the KV
    budget on gemma) must gather identically to the runner's own folded upload: the shared
    table is RAW and the embed scale re-applies at gather in fp32 — the same
    fold-at-fp32-then-cast numerics as the host table."""
    import torch

    fresh = build_runner("qwen3.l1.b16")
    runner, model = fresh.runner, fresh.model
    ids = torch.tensor([1, 3, 5], dtype=torch.long, device="cuda")
    folded = runner.embed_device(ids)

    scale = 4.0  # pretend embed_scale (Qwen has none — exercise the re-apply path explicitly)
    raw = (model.model.embed_tokens.weight.detach().to(torch.float32) / 1.0).cuda()
    runner.adopt_embed_table(raw, scale=scale)
    adopted = runner.embed_device(ids)
    np.testing.assert_allclose(adopted.cpu().numpy(), folded.cpu().numpy() * scale, rtol=1e-6, atol=1e-6)
    assert runner._embed_weight_dev.data_ptr() == raw.data_ptr(), "the adopted table must be shared, not copied"


def test_layers_share_activation_arena(built):
    """Per-layer programs must NOT each hold their own capacity-sized activation
    buffers: with the runner's shared :class:`BufferArena`, same-kind programs of
    different layers view the SAME device memory for every input/output buffer and
    the scratch slab (layers run sequentially — the ~350 MB × num_layers artifact).
    Layer 0's builds grow the arena to its stable sizes, so the identity is asserted
    between layers 1 and 2. The decode twins' hidden rows are the exception: they
    alternate between two buffers, each layer reading what the previous one wrote.
    Numerics under pooling are covered by the multi-layer stitch test above, which runs
    all layers through the shared buffers."""
    runner = built("qwen3.l3.b16").runner

    def io_ptrs(prog):
        """{(role, name): base device pointer} for the input/output buffers."""
        p = prog.program
        return {(b.role, b.name): p.executor.buffer(b.name)[0] for b in p.plan.buffers if b.role in ("input", "output")}

    def hidden_rows(kind, prog):
        """The keys of a decode twin's hidden-row buffers: the pre twin's hidden input; the post twin's residual
        input and its output."""
        if kind == "_pre_decode":
            return {("input", prog.input_names[0])}
        if kind == "_post_decode":
            return {("input", prog.input_names[1]), ("output", prog.output_names[0])}
        return set()

    for kind in ("_pre", "_post", "_pre_decode", "_post_decode"):
        programs = getattr(runner, kind)
        if programs is None:
            continue
        a, b = programs[1], programs[2]
        slab_a, slab_b = (p.program.regions().get("scratch", (None,))[0] for p in (a, b))
        assert slab_a == slab_b, f"{kind}: scratch slabs not shared"
        pa, pb = io_ptrs(a), io_ptrs(b)
        assert pa.keys() == pb.keys(), f"{kind}: layer programs disagree on buffer names"
        for key in pa.keys() - hidden_rows(kind, a):
            assert pa[key] == pb[key], f"{kind}: activation buffer {key} not shared across layers"

    pre, post = runner._pre_decode, runner._post_decode
    if pre is not None:
        reads = [io_ptrs(p)["input", p.input_names[0]] for p in pre]
        for j in range(1, len(pre)):
            assert reads[j] == io_ptrs(post[j - 1])["output", post[j - 1].output_names[0]], f"layer {j} must read what layer {j - 1} wrote"
            assert reads[j] != reads[j - 1], f"layers {j - 1} and {j} must read different hidden-row buffers"
        for j in range(len(pre)):
            assert io_ptrs(post[j])["input", post[j].input_names[1]] == reads[j], f"layer {j}: the residual is the pre twin's input"


def test_expert_program_fp8_inputs_match_reference():
    """Input-sourced fp8 (MoE M3): the expert program compiled with its weight INPUTS spelled
    as fp8 bits + scale inputs (``spell_quantized_inputs``) must match the eager expert on the
    dequantized weights, and stay within the fp8 quantization bound of the eager expert on the
    ORIGINAL fp16 weights. Weights quantize per-out-channel and apply as ``x @ W`` in the
    transposed expert layout. Runs the M=16 and M=1 static twins; the build goes
    through ``_compile_split``'s plan path, so the per-input feed binding (fp8 bits on the
    uint8 carrier from a torch fp8 tensor, f32 scales) is exercised too."""
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.loader.quant import spell_quantized_inputs
    from emmy.serving.gen_runner import _compile_split, trace_split

    class Expert(nn.Module):
        def forward(self, x, w_gate_up, w_down):
            gate, up = (x @ w_gate_up).chunk(2, dim=-1)
            return (nn.functional.silu(gate) * up) @ w_down

    h, inter = 64, 32
    torch.manual_seed(4)
    w_gu = torch.randn(h, 2 * inter, dtype=torch.float32) * 0.05
    w_dn = torch.randn(inter, h, dtype=torch.float32) * 0.05

    def quantize_per_out_channel(w):
        scale = (w.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 448.0).float()
        bits = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return bits, scale

    gu_bits, gu_scale = quantize_per_out_channel(w_gu)
    dn_bits, dn_scale = quantize_per_out_channel(w_dn)
    gu_dq = gu_bits.float() * gu_scale
    dn_dq = dn_bits.float() * dn_scale

    for m in (16, 1):
        x = torch.randn(m, h, dtype=torch.float16)
        graph = trace_split(
            Expert(),
            (x, w_gu.to(torch.float16), w_dn.to(torch.float16)),
            None,
        )
        spell_quantized_inputs(graph, {"w_gate_up": ("f8e4m3", (1, 2 * inter), "f32"), "w_down": ("f8e4m3", (1, h), "f32")})
        graph.validate()
        plan = plan_from_graph(CudaBackend(tune_db="auto").compile(graph))
        assert plan.inputs == ["x", "w_gate_up", "w_down", "w_gate_up_scale", "w_down_scale"]
        prog, _ = _compile_split(
            Expert(),
            [x, gu_bits, dn_bits, gu_scale, dn_scale],  # torch fp8 tensors: the feed must view bits
            None,
            F16,
            plan=plan,
        )
        (out,) = prog.run(
            [
                x.numpy(),
                gu_bits.view(torch.uint8).numpy(),
                dn_bits.view(torch.uint8).numpy(),
                gu_scale.numpy(),
                dn_scale.numpy(),
            ]
        )
        with torch.no_grad():
            ref_dq = Expert()(x.float(), gu_dq, dn_dq).numpy()
            ref_orig = Expert()(x.float(), w_gu, w_dn).numpy()
        got = np.asarray(out, dtype=np.float32).reshape(ref_dq.shape)
        rms = float(np.sqrt((ref_dq**2).mean()))
        assert rms > 1e-3, "reference suspiciously small; tolerance would be trivial"
        # vs the dequantized reference: only f16 kernel arithmetic separates the two.
        assert float(np.abs(got - ref_dq).max()) / rms < 2e-2, f"M={m}: kernel path deviates from the dequantized reference"
        # vs the original weights: the fp8 quantization error bound — RMS-relative, since the
        # per-element error of two chained quantized matmuls compounds past the single-cone
        # ~5% max while the aggregate stays a few percent.
        rms_orig = float(np.sqrt((ref_orig**2).mean()))
        assert float(np.sqrt(((got - ref_orig) ** 2).mean())) / max(rms_orig, 1e-6) < 5e-2, (
            f"M={m}: fp8 error exceeds the quantization bound"
        )


def test_expert_program_nvfp4_inputs_match_reference():
    """Input-sourced NVFP4 (Qwen3.8-Flash-Next's routed experts): the expert program compiled with its weight
    INPUTS spelled as packed e2m1 pairs, e4m3 block scales and per-row global scales (``spell_nvfp4_inputs``)
    must match the eager expert on the dequantized weights. Gate and up quantize separately, so the stacked
    gate/up input carries two global scales, and the experts apply as ``F.linear`` on ``(out, in)`` weights.
    Runs the M=16 and M=1 static twins through ``_compile_split``'s plan path, so the packed feed binds too."""
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.loader.quant import dequantize_nvfp4, quantize_nvfp4, spell_nvfp4_inputs
    from emmy.serving.gen_runner import _compile_split, trace_split

    class Expert(nn.Module):
        def forward(self, x, w_gate_up, w_down):
            gate, up = nn.functional.linear(x, w_gate_up).chunk(2, dim=-1)
            return nn.functional.linear(nn.functional.silu(gate) * up, w_down)

    h, inter = 64, 32
    rng = np.random.default_rng(4)
    trios = {
        name: quantize_nvfp4(rng.normal(scale=scale, size=shape).astype(np.float32))
        for name, shape, scale in (("gate", (inter, h), 0.05), ("up", (inter, h), 0.8), ("down", (h, inter), 0.1))
    }

    def stacked(*names):
        packed = np.concatenate([trios[n][0] for n in names])
        bits = np.concatenate([trios[n][1] for n in names])
        scale_2 = np.concatenate([np.full((trios[n][0].shape[0], 1), trios[n][2].item(), np.float32) for n in names])
        values = np.concatenate([dequantize_nvfp4(*trios[n]) for n in names])
        return packed, bits, scale_2, torch.from_numpy(values)

    gu, dn = stacked("gate", "up"), stacked("down")
    for m in (16, 1):
        x = torch.randn(m, h, dtype=torch.float16)
        graph = trace_split(Expert(), (x, gu[3].to(torch.float16), dn[3].to(torch.float16)), None)
        spell_nvfp4_inputs(graph, {"w_gate_up": ((2 * inter, h // 2), (2 * inter, h // 16)), "w_down": ((h, inter // 2), (h, inter // 16))})
        graph.validate()
        plan = plan_from_graph(CudaBackend(tune_db="auto").compile(graph))
        assert plan.inputs == ["x", "w_gate_up", "w_down", "w_gate_up_scale", "w_gate_up_scale_2", "w_down_scale", "w_down_scale_2"]
        feed = [x, *(torch.from_numpy(t) for t in (gu[0], dn[0], gu[1], gu[2], dn[1], dn[2]))]
        prog, _ = _compile_split(Expert(), feed, None, F16, plan=plan)
        (out,) = prog.run([t.numpy() for t in feed])
        with torch.no_grad():
            ref = Expert()(x.float(), gu[3], dn[3]).numpy()
        got = np.asarray(out, dtype=np.float32).reshape(ref.shape)
        rms = float(np.sqrt((ref**2).mean()))
        assert rms > 1e-3, "reference suspiciously small; tolerance would be trivial"
        # vs the dequantized reference: only f16 kernel arithmetic separates the two.
        assert float(np.abs(got - ref).max()) / rms < 2e-2, f"M={m}: kernel path deviates from the dequantized reference"


def test_slots_program_over_stacked_mxfp4_experts_matches_reference():
    """The fixed-slot program of the gpt-oss form (``x @ W + b``, clamped SwiGLU) over E-STACKED native MXFP4
    experts: the two weights spell as stacked blocks and E8M0 scales (``spell_mxfp4_inputs`` with a leading
    expert axis), the program gathers the row's picks from them, and every pick's partial matches the eager
    expert on the decoded weights. Runs through ``_compile_split``'s plan path, so the stacked packed feed binds."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.loader.quant import decode_mxfp4, spell_mxfp4_inputs
    from emmy.compiler.trace.huggingface import build_moe_slots_wrapper, build_moe_split_wrapper
    from emmy.serving.gen_runner import _compile_split, trace_split
    from tests.compiler.loader.test_quant import _pack_mxfp4

    e, h, inter = 4, 64, 32
    rng = np.random.default_rng(6)
    codes_gu = rng.integers(0, 16, size=(e, 2 * inter, h), dtype=np.uint8)  # (E, out, in): the stored orientation
    codes_dn = rng.integers(0, 16, size=(e, h, inter), dtype=np.uint8)
    blocks_gu, blocks_dn = _pack_mxfp4(codes_gu), _pack_mxfp4(codes_dn)
    scales_gu = rng.integers(122, 128, size=(e, 2 * inter, h // 32), dtype=np.uint8)
    scales_dn = rng.integers(122, 128, size=(e, h, inter // 32), dtype=np.uint8)
    w_gu = np.stack([decode_mxfp4(b, s) for b, s in zip(blocks_gu, scales_gu, strict=True)])  # (E, in, out): x @ W
    w_dn = np.stack([decode_mxfp4(b, s) for b, s in zip(blocks_dn, scales_dn, strict=True)])
    b_gu = (rng.normal(size=(e, 2 * inter)) * 0.1).astype(np.float32)
    b_dn = (rng.normal(size=(e, h)) * 0.1).astype(np.float32)

    transformers = pytest.importorskip("transformers")
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssDecoderLayer

    from tests.serving.test_moe_split import _tiny_gpt_oss_config

    block = GptOssDecoderLayer(_tiny_gpt_oss_config(transformers), layer_idx=0).half().eval()  # 4 experts of 64 x 32
    *_, expert = build_moe_split_wrapper(block)
    wrapper = build_moe_slots_wrapper(expert)
    x = torch.randn(1, h, dtype=torch.float16)
    sel = torch.tensor([3, 1])
    stacked = [torch.from_numpy(w_gu).half(), torch.from_numpy(w_dn).half(), torch.from_numpy(b_gu).half(), torch.from_numpy(b_dn).half()]
    graph = trace_split(wrapper, (x, sel, *stacked), None)
    assert graph.inputs == ["x", "sel", "w_gate_up", "w_down", "b_gate_up", "b_down"]
    spell_mxfp4_inputs(
        graph, {"w_gate_up": (blocks_gu.shape, scales_gu.shape), "w_down": (blocks_dn.shape, scales_dn.shape)}, transposed=True
    )
    graph.validate()
    plan = plan_from_graph(CudaBackend(tune_db="auto").compile(graph))
    feed = [
        x,
        sel,
        torch.from_numpy(blocks_gu),
        torch.from_numpy(blocks_dn),
        *stacked[2:],
        torch.from_numpy(scales_gu),
        torch.from_numpy(scales_dn),
    ]
    prog, _ = _compile_split(wrapper, feed, None, F16, plan=plan)
    for picks in ([3, 1], [0, 2], [2, 2]):
        feed[1] = torch.tensor(picks)
        (out,) = prog.run([t.numpy() for t in feed])
        with torch.no_grad():
            ref = wrapper(x.float(), torch.tensor(picks), *(t.float() for t in stacked)).numpy()
        got = np.asarray(out, dtype=np.float32).reshape(ref.shape)
        rms = float(np.sqrt((ref**2).mean()))
        assert rms > 1e-3, "reference suspiciously small; tolerance would be trivial"
        assert float(np.abs(got - ref).max()) / rms < 2e-2, f"picks {picks}: slot program deviates from the decoded reference"


def test_expert_program_fp8_paged_compose(monkeypatch):
    """A paged, E-stacked fp8 expert weight composes with input-sourced fp8: the bits tensor is paged one expert
    per page under fewer slots than experts, the gathered program reads it through the pager's page table and
    the scale from device memory, and each expert's output matches the direct dequantized matmul. The pages
    move in from pinned host memory as the picks change; after each run the pager holds the pick."""
    import numpy as np
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda.device import device
    from emmy.compiler.backend.gpu_lock import gpu_lock
    from emmy.compiler.loader.quant import spell_quantized_inputs
    from emmy.serving.gen_runner import _compile_split, trace_split

    class XW(nn.Module):
        def forward(self, x, sel, w):
            return torch.matmul(w.index_select(0, sel), x.reshape(-1, 1)).squeeze(-1)

    h, n, n_experts, slots = 64, 32, 3, 2
    torch.manual_seed(5)
    x = torch.randn(1, h, dtype=torch.float16)
    w_e = torch.randn(n_experts, n, h, dtype=torch.float32) * 0.05
    scale = (w_e.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 448.0).float()  # [E, n, 1]: per out channel
    bits = (w_e / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    sel = torch.zeros(1, dtype=torch.int64)
    graph = trace_split(XW(), (torch.zeros_like(x), sel, torch.zeros(n_experts, n, h, dtype=torch.float16)), None)
    spell_quantized_inputs(graph, {"w": ("f8e4m3", (n_experts, n, 1), "f32")})
    graph.hints.set("cuda.paged_buffers", (("w", 0, 1, slots),))

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph

    plan = plan_from_graph(CudaBackend(tune_db="auto").compile(graph))
    assert plan.paged["w"] == (0, 1, slots) and any(".w.page." in lc.node_id for lc in plan.launches)

    pinned = bits.pin_memory()
    prog, _ = _compile_split(XW(), [x, sel, pinned, scale], None, F16, plan=plan)
    p = prog.program
    pager = emmy_runtime.Pager()
    with gpu_lock():
        pager.declare(device(), "w", (0, pinned.data_ptr()), (n_experts, pinned[0].numel() * pinned.element_size(), slots, 0))
        pager.bind(p.executor, "w")
        p.alias_buffer("w_scale", scale.cuda())
    for e in (0, 1, 2, 0, 2):
        with gpu_lock(), p.on_stream(torch.cuda.current_stream()):
            p.upload_prefix_device({"x": x.cuda(), "sel": torch.tensor([e], dtype=torch.int64, device="cuda")})
            p.run_once()
            outs = p.output_prefix_device()
            got = outs[prog.output_names[0]].clone()
        torch.cuda.synchronize()
        ref = (x.float() @ (bits[e].float() * scale[e]).T).to(torch.float16)
        torch.testing.assert_close(got.cpu().reshape(ref.shape), ref, rtol=2e-2, atol=2e-2)
        slot_page = np.frombuffer(p.executor.read("w__slot_page"), dtype=np.int64)[:slots]
        assert e in slot_page.tolist(), (e, slot_page)


def test_serving_split_computes_the_declared_w4a4_program(tmp_path, monkeypatch):
    """A serving split whose weights come from a checkpoint declaring static 4-bit activations must
    COMPUTE the declared W4A4 program on the card, not merely be spelled as one.

    ``_compile_split``'s checkpoint lane stamps the weight speller and then the static activation
    speller, so the split's meaning becomes Σ x̂·ŵ — 4-bit codes on both sides. The numpy backend
    evaluating that same stamped graph is the repo-wide parity oracle for it, so the graph is
    captured at the CUDA backend seam and both backends run it: any gap is a lowering defect, not a
    quantization effect (the checkpoint's own error cancels — both sides read the same codes).

    Two marked linears read the graph input DIRECTLY, the shape a decoder block's q/k projections
    have. Fed directly, both backends reach the e2m1 encode with bit-identical values; behind a
    computed producer (a norm) an epsilon disagreement flips codes at block boundaries and parity
    becomes distributional — that case belongs to ``tests/compiler/passes/test_nvfp4_w4a4.py``.

    Tolerance is that file's block-scaled bound, since ``m=16, n=128, k=512`` is a shape the
    block-scaled tensor-core cell is offered on: the instruction takes the RAW e4m3 block scale
    where the declared program applies the two scale levels fused, one f16 rounding of a per-block
    constant apart. Both lowerings pass it — the generic reading reproduces the declared value to
    kernel noise."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.loader.synthesize import write_quantized_checkpoint
    from emmy.serving.gen_runner import _compile_split, trace_split

    class _Pre(torch.nn.Module):
        """Two marked linears over one activation — a decoder block's q/k projections at toy size."""

        def __init__(self, hidden, inner):
            super().__init__()
            self.q_proj = torch.nn.Linear(hidden, inner, bias=False)
            self.k_proj = torch.nn.Linear(hidden, inner, bias=False)

        def forward(self, x):
            return self.q_proj(x), self.k_proj(x)

    m, hidden, inner = 16, 512, 128
    torch.manual_seed(0)
    wrapper = _Pre(hidden, inner).to(torch.float16).eval()  # serving forces fp16
    x = (torch.randn(m, hidden) * 0.5).to(torch.float16)

    traced = trace_split(wrapper, (x,), None)
    param_path = {nid: op.source_path for nid, op in traced.loadable_constants()}
    ckpt = write_quantized_checkpoint(traced, (wrapper, (x,), {}), tmp_path / "ckpt")
    # What the runner threads as ``ckpt``: parameter identity → checkpoint key. The writer renames
    # each weight to its own ``l<i>``, so the keys are read off the repointed graph rather than
    # assumed — nothing here depends on which projection the trace visited first.
    params = dict(wrapper.named_parameters())
    id_to_key = {id(params[param_path[nid]]): op.source_path for nid, op in traced.loadable_constants()}
    assert len(id_to_key) == 2, "both projections must have been quantized into the checkpoint"

    stamped, lowered = [], []
    real_compile = CudaBackend.compile

    def capture(self, graph, *, ctx=None):
        stamped.append(graph.copy())  # the loader's spellings are all in; the passes have not run
        lowered.append(real_compile(self, graph, ctx=ctx))
        return lowered[-1]

    monkeypatch.setattr(CudaBackend, "compile", capture)
    with recording_kernels() as kernels_of:
        prog, _plan = _compile_split(wrapper, [x], None, F16, ckpt=(str(ckpt), id_to_key))
    (graph,) = stamped

    # The program must carry the ACTIVATION encode: a W4A16 split would pass every numeric check
    # below against its own oracle and still be the wrong program.
    weights = {n.id for n in graph.nodes.values() if n.output.dtype.name == "f4e2m1x2" and type(n.op).__name__ == "ConstantOp"}
    assert len(weights) == 2, "the weight speller did not pack both projections"
    encodes = [n for n in graph.nodes.values() if type(n.op).__name__ == "ElementwiseOp" and n.op.name == "to_f4e2m1"]
    assert len(encodes) == 1, f"one shared activation quantize expected, got {len(encodes)}"
    assert [n for n in graph.nodes.values() if n.output.dtype.name == "f4e2m1x2" and n.id not in weights], (
        "no packed f4e2m1x2 activation buffer: only the weight side is spelled"
    )
    assert "to_f4e2m1" in operations(kernels_of(lowered[0])), "the activation encode never reached a kernel"

    feed = {prog.input_names[0]: x.numpy()}
    ref, _ = NumpyBackend().run(graph, input_data={**load_constants_from_safetensors(graph, str(ckpt)), **feed})
    got = prog.run([x.numpy()])

    for name, c in zip(prog.output_names, got, strict=True):
        r = ref.outputs[name].astype(np.float32).reshape(-1)
        c = np.asarray(c).astype(np.float32).reshape(-1)
        assert float(np.abs(r).max()) > 1e-3, f"{name}: reference suspiciously small; the bound would be trivial"
        rel = np.abs(c - r) / float(np.abs(r).max())
        assert float(np.median(rel)) < 1e-4, f"{name}: a systematic shift, not the fused-scale rounding"
        assert float(rel.max()) < 2e-3, f"{name}: past one fused-scale rounding per side"


@pytest.mark.parametrize("m", [1, 16])
def test_serving_split_runs_a_dynamic_fp8_checkpoint_weight_only(tmp_path, monkeypatch, m):
    """A checkpoint declaring block FP8 weights with dynamic activations serves its trunk coded: the
    split's weights stay e4m3 bits under their block scales, and the activations stay 16-bit — no
    encode, the form a card without FP8 arithmetic runs. The numpy backend evaluating the same
    stamped graph is the oracle, so any gap is a lowering defect."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.loader.synthesize import write_quantized_checkpoint
    from emmy.serving.gen_runner import _compile_split, trace_split

    class _Mlp(torch.nn.Module):
        def __init__(self, hidden, inner):
            super().__init__()
            self.up_proj = torch.nn.Linear(hidden, inner, bias=False)
            self.down_proj = torch.nn.Linear(inner, hidden, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.up_proj(x))) + x

    torch.manual_seed(0)
    wrapper = _Mlp(256, 512).to(torch.float16).eval()
    x = (torch.randn(m, 256) * 0.5).to(torch.float16)

    traced = trace_split(wrapper, (x,), None)
    param_path = {nid: op.source_path for nid, op in traced.loadable_constants()}
    ckpt = write_quantized_checkpoint(traced, (wrapper, (x,), {}), tmp_path / "ckpt", scheme="fp8-block")
    params = dict(wrapper.named_parameters())
    id_to_key = {id(params[param_path[nid]]): op.source_path for nid, op in traced.loadable_constants()}

    stamped = []
    real_compile = CudaBackend.compile

    def capture(self, graph, *, ctx=None):
        stamped.append(graph.copy())
        return real_compile(self, graph, ctx=ctx)

    monkeypatch.setattr(CudaBackend, "compile", capture)
    prog, _plan = _compile_split(wrapper, [x], None, F16, ckpt=(str(ckpt), id_to_key))
    (graph,) = stamped
    weights = [n for n in graph.nodes.values() if n.output.dtype.name == "f8e4m3" and type(n.op).__name__ == "ConstantOp"]
    assert len(weights) == 2, "both projections must stay e4m3 codes"
    assert not [n for n in graph.nodes.values() if n.output.dtype.name == "f8e4m3" and type(n.op).__name__ != "ConstantOp"], (
        "an activation was quantized: a dynamic checkpoint serves weight-only"
    )

    ref, _ = NumpyBackend().run(graph, input_data={**load_constants_from_safetensors(graph, str(ckpt)), prog.input_names[0]: x.numpy()})
    (got,) = prog.run([x.numpy()])
    r = ref.outputs[prog.output_names[0]].astype(np.float32)
    rel = np.abs(np.asarray(got).astype(np.float32) - r) / float(np.abs(r).max())
    assert float(rel.max()) < 5e-3


@pytest.mark.parametrize("signed", [False, True])
def test_bf16_nvfp4_post_matches_numpy(tmp_path, monkeypatch, signed):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.dtype import BF16, decode_bf16, decode_f4x2, decode_f8, encode_bf16
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.loader.synthesize import write_quantized_checkpoint
    from emmy.serving.gen_runner import _compile_split, trace_split

    class Post(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Linear(64, 64, bias=False)

        def forward(self, attn_out, residual):
            return self.o_proj(attn_out) + residual

    torch.manual_seed(0)
    wrapper = Post().to(torch.bfloat16).eval()
    if not signed:
        wrapper.o_proj.weight.data.abs_()
    attn = torch.randn(8, 64, dtype=torch.bfloat16) if signed else torch.rand(8, 64, dtype=torch.bfloat16)
    if signed:
        attn[0, :16] = 0
        attn[0, 0] = -0.0
    residual = torch.zeros(8, 64, dtype=torch.bfloat16)
    examples = (attn, residual)
    traced = trace_split(wrapper, examples, None)
    param_path = {nid: op.source_path for nid, op in traced.loadable_constants()}
    ckpt = write_quantized_checkpoint(traced, (wrapper, examples, {}), tmp_path / "ckpt")
    params = dict(wrapper.named_parameters())
    id_to_key = {id(params[param_path[nid]]): op.source_path for nid, op in traced.loadable_constants()}

    stamped, lowered = [], []
    real_compile = CudaBackend.compile

    def capture(self, graph, *, ctx=None):
        stamped.append(graph.copy())
        lowered.append(real_compile(self, graph, ctx=ctx))
        return lowered[-1]

    monkeypatch.setattr(CudaBackend, "compile", capture)
    with recording_kernels() as kernels_of:
        prog, plan = _compile_split(wrapper, list(examples), None, BF16, ckpt=(str(ckpt), id_to_key))
    (graph,) = stamped
    assert all(b.dtype.name == "bf16" for b in plan.buffers if b.name in plan.inputs + plan.outputs)
    assert any(type(n.op).__name__ == "ElementwiseOp" and n.op.name == "to_f4e2m1" for n in graph.nodes.values())
    assert any(n.output.dtype.name == "f4e2m1x2" for n in graph.nodes.values())
    assert "to_f4e2m1" in operations(kernels_of(lowered[0]))

    feed = {n: encode_bf16(t.float().numpy()) for n, t in zip(prog.input_names, examples, strict=True)}
    probe = graph.copy()
    probes = ("attn_out_static_fp4_bits", "attn_out_static_fp4_scale_bits")
    probe.outputs.extend(probes)
    constants = load_constants_from_safetensors(graph, str(ckpt))
    ref, _ = NumpyBackend().run(probe, input_data={**constants, **feed})
    (got_bits,) = prog.run(list(feed.values()))
    for name in probes:
        np.testing.assert_array_equal(prog.program.buffer_view(name).cpu().numpy(), ref.outputs[name])
    if signed:
        assert ref.outputs[probes[0]][0, 0] == 8  # negative zero, then positive zero
        assert ref.outputs[probes[1]][0, 0, 0] == 0  # all-zero block
        # The format rounds the fused scale to FP16, then the BF16 decode
        # rounds that scale and the signed code product separately.
        codes = decode_f4x2(constants["p_o_proj_weight_bits"]).astype(np.float64).reshape(64, 4, 16)
        block_scale = decode_f8(constants["p_o_proj_weight_scale_bits"], "f8e4m3").astype(np.float64)
        tensor_scale = constants["p_o_proj_weight_scale_2"].astype(np.float64).reshape(())
        fused_f16 = (block_scale * tensor_scale).astype(np.float16)
        fused_bf16 = decode_bf16(encode_bf16(fused_f16.astype(np.float32))).astype(np.float64)
        weight_ref = encode_bf16((codes * fused_bf16[..., None]).reshape(64, 64).astype(np.float32))
        weight_graph = graph.copy()
        weight_graph.outputs = ["p_o_proj_weight"]
        weight_numpy, _ = NumpyBackend().run(weight_graph, input_data={**constants, **feed})
        weight_backend = CudaBackend(tune_db="auto")
        weight_cuda, _ = weight_backend.run(weight_backend.compile(weight_graph), input_data={**constants, **feed})
        np.testing.assert_array_equal(weight_numpy.outputs["p_o_proj_weight"], weight_ref)
        np.testing.assert_array_equal(weight_cuda.outputs["p_o_proj_weight"], weight_ref)
    expected = ref.outputs[prog.output_names[0]]
    expected = decode_bf16(expected) if expected.dtype == np.uint16 else expected.astype(np.float32)
    got = decode_bf16(got_bits)
    bits = encode_bf16(expected)
    rounded = decode_bf16(bits)
    ulp = np.maximum(np.abs(decode_bf16(bits + np.uint16(1)) - rounded), np.abs(decode_bf16(bits - np.uint16(1)) - rounded))
    error = np.abs(got - expected)
    # The reference is NumPy evaluation of this quantized graph, not HF.
    # This bound covers CUDA accumulation order after NVFP4 decoding, not
    # the plain BF16 transport checked by the unquantized Qwen3 test.
    # Adjacent BF16 codes give one unit in the last place at each reference value.
    assert np.all(error <= ulp), (np.count_nonzero(error > ulp), float(np.max(error / ulp)))


def test_bf16_nvfp4_native_mma_matches_numpy_with_quantization_tolerance(tmp_path, monkeypatch):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("native FP4 MMA requires sm_120")

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.dtype import BF16, decode_bf16, encode_bf16
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.loader.synthesize import write_quantized_checkpoint
    from emmy.serving.gen_runner import _compile_split, trace_split

    class Post(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Linear(256, 256, bias=False)

        def forward(self, attn_out, residual):
            return self.o_proj(attn_out) + residual

    torch.manual_seed(0)
    wrapper = Post().to(torch.bfloat16).eval()
    attn = torch.randn(64, 256, dtype=torch.bfloat16)
    attn[0, :16] = 0
    attn[0, 0] = -0.0
    residual = torch.zeros_like(attn)
    examples = (attn, residual)
    traced = trace_split(wrapper, examples, None)
    param_path = {nid: op.source_path for nid, op in traced.loadable_constants()}
    ckpt = write_quantized_checkpoint(traced, (wrapper, examples, {}), tmp_path / "ckpt")
    params = dict(wrapper.named_parameters())
    id_to_key = {id(params[param_path[nid]]): op.source_path for nid, op in traced.loadable_constants()}

    stamped, lowered = [], []
    real_compile = CudaBackend.compile

    def capture(self, graph, *, ctx=None):
        stamped.append(graph.copy())
        lowered.append(real_compile(self, graph, ctx=ctx))
        return lowered[-1]

    monkeypatch.setattr(CudaBackend, "compile", capture)
    tile = "mma_m16n8k64_e2m1_f32/f1x2/k4"
    # Bare pins: the matrix output is the one kernel a tile reaches, and the activation encoder realizes under them.
    # A site pin names a path inside a kernel, never a node, so ``@node_add`` reached nothing. The tile's K chunk is
    # the whole K of 256, so the stream is one chunk and its ring one slot.
    with pinned_knobs({"TILE": tile, "WORK": "w2x2", "STAGE": "d1/smem-tma", "REDUCE": ""}):
        prog, _ = _compile_split(wrapper, list(examples), None, BF16, ckpt=(str(ckpt), id_to_key))
    assert any((getattr(node.op, "knobs", None) or {}).get("TILE") == tile for node in lowered[0].nodes.values())

    feed = {n: encode_bf16(t.float().numpy()) for n, t in zip(prog.input_names, examples, strict=True)}
    ref, _ = NumpyBackend().run(stamped[0], input_data={**load_constants_from_safetensors(stamped[0], str(ckpt)), **feed})
    (got_bits,) = prog.run(list(feed.values()))
    expected = decode_bf16(ref.outputs[prog.output_names[0]])
    got = decode_bf16(got_bits)
    error = np.abs(got - expected)
    peak = float(np.max(np.abs(expected)))
    # The reference evaluates the same quantized graph in NumPy, not HF.
    # This bound covers native code×scale precision versus BF16-decoded
    # operands, not plain BF16 trunk handling: on sm_120 the signed case
    # differed by 0.00685 peak-relative max and 0.000521 mean.
    assert float(error.max()) / peak < 8e-3
    assert float(error.mean()) / peak < 8e-4


def test_an_embed_table_with_no_device_pages_gathers_identically_from_host_memory(monkeypatch, built, build_runner):
    """``EMMY_GEN_EMBED_GPU=0`` pages the vocab table with no device slots: its home is pinned host memory mapped
    into the device's address space, and the gather is one compiled program reading every row there through the
    page table, with no paging program ahead of it. The rows do not change, the host gather reads a view of the
    same allocation rather than a second copy, and the table the MTP drafter shares is that home.

    The runner builds under the lane's golden with its table on the device, then places the table again under the
    budget: no golden holds the gather program's row, so it compiles under the prior, outside the lane's scope."""
    import torch

    from emmy.compiler.backend.cuda.device import device

    ids = torch.tensor([1, 3, 5, 63], dtype=torch.long, device="cuda")
    device_runner = built("qwen3.l1.b16").runner
    if not device_runner.has_device_decode:
        pytest.skip("decode-bucket programs unavailable for this shape")
    expected = device_runner.embed_device(ids).cpu().numpy()

    runner = build_runner("qwen3.l1.b16").runner
    monkeypatch.setenv("EMMY_GEN_EMBED_GPU", "0")
    # The device holds the only copy; the host table is what the budget places again.
    runner._embed_weight = runner._embed_weight_dev.cpu().numpy()
    runner._embed_weight_dev, runner._dev_ready = None, False
    runner._ensure_device()
    np.testing.assert_array_equal(runner.embed_device(ids).cpu().numpy(), expected)
    np.testing.assert_array_equal(runner.embed(ids.cpu().numpy()), expected)

    pages = runner._embed_pages
    assert len(pages.gather.program.plan.launches) == 1, "no slot, so no paging program: the gather alone"
    table = runner._embed_weight_dev
    assert table.data_ptr() == pages.pinned.data_ptr(), "the drafter's table is the pager's home"
    host, device_ptr = device().pointer_attributes(table.data_ptr())
    assert host and device_ptr == table.data_ptr(), "the table must be host memory mapped into the device space"
    assert runner._embed_weight.ctypes.data == table.data_ptr(), "the numpy view must alias the mapped buffer, not copy it"


@requires_cuda
def test_a_paged_embed_table_gathers_identically_and_keeps_its_budget():
    """Below its page count the table's pages move into the pager's device slots as gathers touch them, the least
    recently used out, and a page with no slot is read in place. Every gather equals torch's indexing of the table,
    at zero slots and at two of five, and the slots hold the pages least-recently-used placement leaves there."""
    import torch

    from emmy.serving.gen_runner import EMBED_PAGE_ROWS, _PagedTable

    rows = EMBED_PAGE_ROWS
    torch.manual_seed(0)
    table = torch.randn(5 * rows - 7, 32).to(torch.bfloat16)
    # Pages 0, then 1 beside it; 4 evicts 0 (both used a step ago, 0 in the lower slot); 0 and 2 miss beside 4's hit,
    # and 0, the lower page, takes 1's slot while 2 is read in place; then hits on 0.
    steps = ([3], [rows + 1, 7], [4 * rows], [2 * rows, 9, 5, 4 * rows + 3], [0], [1, 2, 3])
    for slots, residency in ((0, None), (2, [{0}, {0, 1}, {1, 4}, {0, 4}, {0, 4}, {0, 4}])):
        paged = _PagedTable(table, slots, capacity=4)
        assert torch.equal(paged.view.cpu(), table)
        held = []
        for step in steps:
            ids = torch.tensor(step, device="cuda")
            assert torch.equal(paged.gather.run_device_sym([ids])[0].cpu(), table[ids.cpu()])
            if slots:
                slot_page = np.frombuffer(paged.gather.program.executor.read("weight__slot_page"), dtype=np.int64)
                held.append({int(page) for page in slot_page[:slots] if page < 5})
        assert slots == 0 or held == residency, held


@requires_cuda
@pytest.mark.skipif(sys.platform != "linux", reason="reads the process's mappings from /proc")
def test_pinned_bytes_take_their_own_size():
    """Pinned, mapped host memory (the pager's expert pages and embedding table pages) takes the bytes it holds,
    rounded up to a page. torch's pinned allocator rounds every allocation up to a power of two, which put a
    2.37 GiB embedding table in 4 GiB. The device reads the same bytes at the host address."""
    import mmap

    import torch

    from emmy.serving.gen_runner import _pinned

    source = torch.arange(5 * mmap.PAGESIZE // 4 + 2, dtype=torch.int32)  # five pages and 8 bytes
    raw, view = _pinned(source)
    with open("/proc/self/maps") as maps:
        spans = [[int(address, 16) for address in line.split()[0].split("-")] for line in maps]
    start, end = next(span for span in spans if span[0] <= raw.data_ptr() < span[1])
    assert (start, end - start) == (raw.data_ptr(), 6 * mmap.PAGESIZE)
    assert view.data_ptr() == raw.data_ptr()
    assert torch.equal(view.view(torch.int32).cpu(), source)


@requires_cuda
def test_a_pinned_view_is_on_the_current_device():
    """A tensor-parallel rank reads its pinned pages through a view on its own device. A view on device 0 opened a
    CUDA context on rank 0's card from every other rank, about 0.3 GiB each."""
    import torch

    from emmy.serving.gen_runner import _pinned

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two devices")
    with torch.cuda.device(1):
        _, view = _pinned(torch.arange(8, dtype=torch.int32))
    assert view.device == torch.device("cuda", 1)


@pytest.fixture(scope="module")
def gated_runner():
    """A tiny Qwen3.5 whose layers are all full attention — the layer whose query projection also
    carries an attention output gate — built with every tier: the single-token twin, decode bucket
    4, prefill bucket 16 (so 17..20 is the rider split) and the symbolic program up to 32 tokens.
    Not in the lane's golden: it compiles cold, with serial reductions for exact host/device parity."""
    return _build_gated_runner("float32")


def _build_gated_runner(dtype_str):
    pytest.importorskip("transformers.models.qwen3_5")
    import torch
    import transformers

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from emmy.serving.gen_runner import EmmyGenRunner
    from tests.serving.generation.test_gen_runner import _qwen3_5_full_attention_config

    torch.manual_seed(0)
    model = transformers.Qwen3_5ForCausalLM(_qwen3_5_full_attention_config()).eval()
    with torch.no_grad():
        for block in model.model.layers:
            # At init the gate half of q_proj gives |gate| < 0.5, where sigmoid(gate) is nearly the
            # 0.5 a zero gate gives: a dropped gate would pass. q itself goes through q_norm, so
            # scaling the whole projection only moves the gate.
            block.self_attn.q_proj.weight.mul_(10)
    model = model.to(getattr(torch, dtype_str))
    # Atomic accumulation can vary its addition order; these fixtures also assert bitwise host/device parity.
    with pinned_knobs({"REDUCE": ""}):
        runner = EmmyGenRunner.from_model(model, dtype_str=dtype_str, decode_bucket=4, prefill_bucket=16, max_tokens=32)
    return runner, model


@pytest.fixture(scope="module")
def bf16_gated_runner():
    return _build_gated_runner("bfloat16")


def _gated_stitch(runner, model, t, *, gate_fn=lambda gate: gate):
    """Per layer, on the same input: the runner's ``pre`` → the Hugging Face rotary and causal GQA
    attention → the runner's ``post``, beside the Hugging Face layer's own forward. Returns
    ``[(runner output, Hugging Face output)]`` per layer, as numpy."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    from emmy.compiler.trace.huggingface import build_causal_mask

    torch.manual_seed(t)
    hidden = torch.randn(t, model.config.hidden_size).to(model.dtype)
    cos, sin = model.model.rotary_emb(hidden[None], torch.arange(t)[None])
    mask = build_causal_mask(t, model.dtype)
    out = []
    for layer, block in enumerate(model.model.layers):
        hd, nh, nkv, scaling = runner.layer_meta(layer)
        q, k, v, gate = runner.forward_layer_pre_device(layer, hidden.cuda())
        q = q.view(t, nh, hd).transpose(0, 1)[None]
        k = k.view(t, nkv, hd).transpose(0, 1)[None]
        v = v.view(t, nkv, hd).transpose(0, 1)[None]
        q, k = apply_rotary_pos_emb(q, k, cos.cuda(), sin.cuda())
        k, v = _repeat_kv(k, nh // nkv), _repeat_kv(v, nh // nkv)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.cuda(), scale=scaling).transpose(1, 2).reshape(t, nh * hd)
        got = runner.forward_layer_post_device(layer, attn.contiguous(), hidden.cuda(), gate_fn(gate))
        with torch.no_grad():
            expected = block(hidden[None], position_embeddings=(cos, sin), attention_mask=mask)[0]
        out.append((got.float().cpu().numpy(), expected.float().numpy()))
        hidden = expected
    return out


# 1: the single-token twin; 3: the decode bucket; 9: the symbolic program; 16: the prefill bucket;
# 18: the rider split (16 rows on the prefill twin, 2 on the decode twin). The single-token twin and
# the symbolic program fold each norm's ``1 + weight`` into one constant computed from the weight.
@pytest.mark.parametrize("t", [1, 3, 9, 16, 18])
def test_gated_attention_layer_matches_hugging_face(gated_runner, t):
    """The attention output gate travels from ``pre`` to ``post`` on every device tier, and each
    layer matches the Hugging Face layer on the same input. Replacing the gate with zeros must break
    the match — otherwise the comparison could not see a dropped gate."""
    import torch

    runner, model = gated_runner
    assert runner.layer_meta(0)[1] == 4 and runner._output_gates == (True, True)
    for got, expected in _gated_stitch(runner, model, t):
        np.testing.assert_allclose(got, expected, rtol=2e-3, atol=2e-3)
    for got, expected in _gated_stitch(runner, model, t, gate_fn=torch.zeros_like):
        assert not np.allclose(got, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("t", [1, 3, 9, 16, 18])
def test_bf16_gated_attention_layer_matches_hugging_face(bf16_gated_runner, t):
    """BF16 retains the attention output gate across every serving width tier."""
    import torch

    runner, model = bf16_gated_runner
    assert runner._output_gates == (True, True)
    for got, expected in _gated_stitch(runner, model, t):
        np.testing.assert_allclose(got, expected, rtol=1e-2, atol=1e-2)
    for got, expected in _gated_stitch(runner, model, t, gate_fn=torch.zeros_like):
        assert not np.allclose(got, expected, rtol=1e-2, atol=1e-2)


def test_bf16_gated_attention_host_gate_matches_device(bf16_gated_runner):
    """A float32 host gate is encoded as BF16 bits before entering the post program."""
    import torch

    from emmy.compiler.dtype import decode_bf16

    runner, _model = bf16_gated_runner
    hidden = torch.randn(3, 64, dtype=torch.bfloat16, device="cuda")
    q, _k, _v, gate = runner.forward_layer_pre_device(0, hidden)
    host_hidden = hidden.view(torch.uint16).cpu().numpy()
    host_attn = q.view(torch.uint16).cpu().numpy()
    host_gate = decode_bf16(gate.view(torch.uint16).cpu().numpy())
    got = runner.forward_layer_post(0, host_attn, host_hidden, host_gate)
    expected = runner.forward_layer_post_device(0, q, hidden, gate)
    np.testing.assert_array_equal(got, expected.view(torch.uint16).cpu().numpy())


def test_gated_attention_layer_host_path_matches_device(gated_runner):
    """The host numpy path carries the gate as well, and runs the same programs as the device path."""
    import torch

    runner, _model = gated_runner
    t = 3
    hidden = np.random.RandomState(0).randn(t, 64).astype(np.float32)
    host = runner.forward_layer_pre(0, hidden)
    device = runner.forward_layer_pre_device(0, torch.from_numpy(hidden).cuda())
    assert len(host) == len(device) == 4
    for h, d in zip(host, device, strict=True):
        np.testing.assert_array_equal(h, d.cpu().numpy())
    attn = np.random.RandomState(1).randn(t, 64).astype(np.float32)
    out_host = runner.forward_layer_post(0, attn, hidden, host[3])
    out_device = runner.forward_layer_post_device(0, torch.from_numpy(attn).cuda(), torch.from_numpy(hidden).cuda(), device[3])
    np.testing.assert_array_equal(out_host, out_device.cpu().numpy())


def test_gemma3_single_token_pre_matches_torch():
    """Gemma-3's norms also scale by ``1 + weight``, and at one row the compiler folds that into a
    constant computed from the weight. The compiled single-token ``pre`` must match the wrapper's
    own torch forward — the folded constant reached the device with its values, not zeros."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from emmy.compiler.dtype import F32
    from emmy.serving.gen_runner import _compile_split
    from tests.serving.generation.test_gen_runner import _offset_norm_pre

    pre = _offset_norm_pre("gemma3")
    with pinned_knobs(F32_PRODUCTS):  # the outputs are held to torch's f32, which a TF32 product is not
        program, plan = _compile_split(pre, [torch.zeros(1, 64)], None, F32)
    assert any(w.load_ops and w.load_ops[0][0] == "record" for w in plan.weights.values()), "the fold did not happen"
    hidden = torch.randn(1, 64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = pre(hidden)
    for got, want in zip(program.run([hidden.numpy()]), expected, strict=True):
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5)
