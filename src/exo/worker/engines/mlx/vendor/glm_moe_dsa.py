# type: ignore
# Copyright © 2025 Apple Inc.
# Ported from mlx-lm PR #1410 (3cb18b5) — GLM-5.2 DSA cross-layer indexer sharing.

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mlx.core as mx
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.deepseek_v32 import (
    DeepseekV32Attention,
    DeepseekV32DecoderLayer,
    DeepseekV32Model,
)
from mlx_lm.models.deepseek_v32 import Model as DSV32Model


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    index_head_dim: int
    index_n_heads: int
    index_topk: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    n_shared_experts: int | None
    n_routed_experts: int | None
    routed_scaling_factor: float
    kv_lora_rank: int
    q_lora_rank: int
    qk_rope_head_dim: int
    v_head_dim: int
    qk_nope_head_dim: int
    topk_method: str
    scoring_func: str
    norm_topk_prob: bool
    n_group: int
    topk_group: int
    num_experts_per_tok: int
    moe_layer_freq: int
    first_k_dense_replace: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_parameters: dict[str, Any]
    attention_bias: bool
    rope_scaling: Dict = None
    rope_theta: Optional[float] = None
    indexer_types: Optional[List[str]] = None
    index_topk_pattern: Optional[Any] = None
    index_topk_freq: int = 1
    index_skip_topk_offset: int = 2

    def __post_init__(self):
        self.rope_scaling = self.rope_parameters
        self.rope_theta = self.rope_parameters["rope_theta"]

        if self.indexer_types is None:
            if self.index_topk_pattern is not None:
                pattern = self.index_topk_pattern
                if isinstance(pattern, str):
                    self.indexer_types = [
                        {"F": "full", "S": "shared"}[c] for c in pattern
                    ]
                else:
                    self.indexer_types = list(pattern)
            else:
                freq = max(self.index_topk_freq, 1)
                offset = self.index_skip_topk_offset
                self.indexer_types = [
                    "full" if (max(i - offset + 1, 0) % freq) == 0 else "shared"
                    for i in range(self.num_hidden_layers)
                ]


class GlmMoeDsaAttention(DeepseekV32Attention):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config)
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        if self.skip_topk:
            self.indexer = None

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch_size, sequence_length, _hidden_size = x.shape

        query_rank = self.q_a_layernorm(self.q_a_proj(x))
        query = self.q_b_proj(query_rank)

        query = query.reshape(
            batch_size, sequence_length, self.num_heads, self.q_head_dim
        ).transpose(0, 2, 1, 3)
        query_nope, query_pe = mx.split(query, [self.qk_nope_head_dim], axis=-1)
        compressed_key_value = self.kv_a_proj_with_mqa(x)
        compressed_key_value, key_pe = mx.split(
            compressed_key_value, [self.kv_lora_rank], axis=-1
        )
        key_pe = key_pe.reshape(
            batch_size, sequence_length, 1, self.qk_rope_head_dim
        ).transpose(0, 2, 1, 3)
        key_value_latent = self.kv_a_layernorm(compressed_key_value)

        offset = cache[0].offset if cache is not None else 0
        query_pe = self.rope(query_pe, offset)
        key_pe = self.rope(key_pe, offset)

        key_value_latent = mx.expand_dims(key_value_latent, axis=1)

        if cache is not None:
            key_value_latent, key_pe = cache[0].update_and_fetch(
                key_value_latent, key_pe
            )
        else:
            cache = [None] * 2

        if self.indexer is not None:
            topk_indices = self.indexer(x, query_rank, mask, cache=cache[1])
        else:
            topk_indices = prev_topk_indices

        if topk_indices is not None:
            if sequence_length == 1:
                index = topk_indices[:, :, 0, :, None]
                key_value_latent = mx.take_along_axis(
                    key_value_latent,
                    mx.broadcast_to(
                        index, index.shape[:-1] + (key_value_latent.shape[-1],)
                    ),
                    axis=2,
                )
                key_pe = mx.take_along_axis(
                    key_pe,
                    mx.broadcast_to(index, index.shape[:-1] + (key_pe.shape[-1],)),
                    axis=2,
                )
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk_indices, axis=-1)
            else:
                sparse_shape = list(topk_indices.shape)
                sparse_shape[-1] = key_value_latent.shape[2]
                sparse_mask = mx.zeros(sparse_shape, dtype=mx.bool_)
                sparse_mask = mx.put_along_axis(
                    sparse_mask, topk_indices, mx.array(True), axis=-1
                )
                if mask is not None:
                    sparse_mask = sparse_mask & mask
                mask = sparse_mask

        if self.indexer is not None and cache is not None and cache[0] is not None:
            cache[0].keys = mx.depends(cache[0].keys, (cache[1].keys, cache[1].values))

        position_scores = (query_pe * self.scale) @ key_pe.swapaxes(-1, -2)
        if mask is not None:
            position_scores = mx.where(
                mask,
                position_scores,
                mx.array(mx.finfo(position_scores.dtype).min, position_scores.dtype),
            )

        if sequence_length == 1:
            query_nope = self.embed_q(query_nope)
            key = value = key_value_latent
        else:
            key = self.embed_q(key_value_latent, transpose=False)
            value = self.unembed_out(key_value_latent)

        output = scaled_dot_product_attention(
            query_nope, key, value, cache=cache, scale=self.scale, mask=position_scores
        )
        if sequence_length == 1:
            output = self.unembed_out(output)

        output = output.transpose(0, 2, 1, 3).reshape(batch_size, sequence_length, -1)
        return self.o_proj(output), topk_indices


class GlmMoeDsaDecoderLayer(DeepseekV32DecoderLayer):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        residual, topk_indices = self.self_attn(
            self.input_layernorm(x), mask, cache, prev_topk_indices
        )
        hidden = x + residual
        residual = self.mlp(self.post_attention_layernorm(hidden))
        return hidden + residual, topk_indices


class GlmMoeDsaModel(DeepseekV32Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.layers = [
            GlmMoeDsaDecoderLayer(config, layer_index)
            for layer_index in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        x: mx.array,
        cache: Any | None = None,
    ) -> mx.array:
        hidden = self.embed_tokens(x)

        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size

        if cache is None:
            cache = [None] * self.num_layers
        mask = create_attention_mask(
            hidden, cache[0][0] if cache[0] else None, return_array=True
        )

        if pipeline_rank < pipeline_size - 1:
            hidden = mx.distributed.recv_like(hidden, (pipeline_rank + 1))

        prev_topk_indices: mx.array | None = None
        for layer_index in range(self.num_layers):
            hidden, prev_topk_indices = self.layers[self.start_idx + layer_index](
                hidden, mask, cache[layer_index], prev_topk_indices
            )

        if pipeline_rank != 0:
            hidden = mx.distributed.send(hidden, (pipeline_rank - 1) % pipeline_size)
            if cache[-1] is not None:
                cache[-1][0].keys = mx.depends(cache[-1][0].keys, hidden)

        if pipeline_size > 1:
            hidden = mx.distributed.all_gather(hidden)[: hidden.shape[0]]

        return self.norm(hidden)


class Model(DSV32Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.model = GlmMoeDsaModel(config)

    def make_cache(self) -> list[CacheList]:
        caches: list[CacheList] = []
        for layer in self.layers:
            if getattr(layer.self_attn, "skip_topk", False):
                caches.append(CacheList(KVCache()))
            else:
                caches.append(CacheList(KVCache(), KVCache()))
        return caches
