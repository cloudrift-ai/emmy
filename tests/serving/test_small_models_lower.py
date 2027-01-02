"""A small model of each family serving traces, built in code from its config (no download), traces its width-1 and
any-width serving twins at f16 and bf16, and every twin lowers to Loop IR (CPU-only).

The stored goldens hold programs traced when they were recorded, so a fault in the trace shows only in a fresh
trace: a bf16 trace once took ``cat(..., dim=-1)`` for an axis of 65535, and every new Gated DeltaNet twin was
refused while every stored program still lowered. This test is the fresh trace."""

from __future__ import annotations

import pytest

from tests.serving.helpers import QWEN3_5_TINY, QWEN4_EXP_TINY, qwen3_config

_SMALL = dict(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=64,
)
_EXPERTS = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32)

#: Each family's config, from the ``transformers`` module.
FAMILIES = {
    "llama": lambda t: t.LlamaConfig(**_SMALL),
    "mistral": lambda t: t.MistralConfig(**_SMALL),
    "qwen2": lambda t: t.Qwen2Config(**_SMALL),
    "qwen3": lambda t: qwen3_config(1),
    "qwen3_moe": lambda t: t.Qwen3MoeConfig(**_SMALL, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32),
    "gemma3": lambda t: t.Gemma3TextConfig(**_SMALL, sliding_window=16, sliding_window_pattern=1),
    "gemma4": lambda t: t.Gemma4TextConfig(**_SMALL, hidden_size_per_layer_input=0),
    "laguna": lambda t: t.LagunaConfig(
        **_SMALL,
        sliding_window=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        layer_types=["full_attention"],
        mlp_layer_types=["dense"],
        num_attention_heads_per_layer=[4],
        gating="per-head",
    ),
    "olmoe": lambda t: t.OlmoeConfig(**_SMALL, num_experts=4, num_experts_per_tok=2),
    "gpt_oss": lambda t: t.GptOssConfig(**_SMALL, num_local_experts=4, num_experts_per_tok=2, sliding_window=16),
    "minimax_m2": lambda t: t.MiniMaxM2Config(**_SMALL, num_local_experts=4, num_experts_per_tok=2, rotary_dim=8),
    "glm4_moe": lambda t: t.Glm4MoeConfig(
        **(_SMALL | dict(vocab_size=128, num_hidden_layers=2)),
        moe_intermediate_size=32,
        first_k_dense_replace=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        use_qk_norm=False,
        partial_rotary_factor=0.5,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    ),
    "qwen3_5": lambda t: t.Qwen3_5TextConfig(**QWEN3_5_TINY),
    "qwen3_5_moe": lambda t: t.Qwen3_5MoeTextConfig(**(QWEN3_5_TINY | _EXPERTS)),
    "deepseek_v4": lambda t: t.DeepseekV4Config(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=8,
        q_lora_rank=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        o_groups=1,
        o_lora_rank=16,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=2,
        hc_mult=2,
        hc_sinkhorn_iters=2,
        layer_types=["sliding_attention", "heavily_compressed_attention", "compressed_sparse_attention"],
        mlp_layer_types=["hash_moe", "moe", "moe"],
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 4},
        sliding_window=4,
        swiglu_limit=10.0,
        max_position_embeddings=64,
    ),
    "qwen4_exp": lambda t: t.Qwen4ExpConfig(
        text_config=QWEN4_EXP_TINY, vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    ),
}


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_small_model_of_each_family_traces_and_lowers(tmp_path, family, dtype):
    transformers = pytest.importorskip("transformers")
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.serving.twins import capture_twin_graphs

    try:
        config = FAMILIES[family](transformers)
    except AttributeError:
        pytest.skip(f"this transformers has no {family} config")
    config.save_pretrained(tmp_path)
    graphs = capture_twin_graphs(str(tmp_path), decode_bucket=1, prefill_bucket=0, dtype=dtype)
    assert graphs
    for name, graph in graphs.items():
        try:
            Pipeline.build(LOOP_PASSES).run(graph)
        except Exception as error:
            raise AssertionError(f"{family} twin {name} at {dtype} does not lower") from error
