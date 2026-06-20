# type: ignore
# Port of mlx-lm PR #1410 test_glm_moe_dsa (tests/test_models.py).

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from exo.worker.engines.mlx.patches import apply_mlx_patches


def test_glm_moe_dsa_indexer_sharing_schedule() -> None:
    apply_mlx_patches()

    from mlx_lm.models import glm_moe_dsa

    arguments = glm_moe_dsa.ModelArgs(
        model_type="glm_moe_dsa",
        vocab_size=1024,
        hidden_size=128,
        index_head_dim=16,
        index_n_heads=4,
        index_topk=4,
        intermediate_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=2.5,
        kv_lora_rank=16,
        q_lora_rank=24,
        qk_rope_head_dim=16,
        v_head_dim=32,
        qk_nope_head_dim=16,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 10000.0},
        attention_bias=False,
        index_topk_pattern="FSFSFS",
    )
    assert arguments.indexer_types == [
        "full",
        "shared",
        "full",
        "shared",
        "full",
        "shared",
    ]

    model = glm_moe_dsa.Model(arguments)

    has_indexer = [
        layer.self_attn.indexer is not None for layer in model.model.layers
    ]
    assert has_indexer == [True, False, True, False, True, False]

    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    cache = make_prompt_cache(model)
    logits = model(prompt, cache=cache)
    assert logits.shape == (1, 8, arguments.vocab_size)

    next_token = mx.argmax(logits[0, -1:, :], keepdims=True)
    logits = model(next_token, cache=cache)
    assert logits.shape == (1, 1, arguments.vocab_size)
    assert bool(mx.all(mx.isfinite(logits)).item())

    # Exercises cache serialization — crashes without make_cache fix for shared layers.
    mx.eval([cache_entry.state for cache_entry in cache])
