"""Type stubs for mlx_lm.models.glm_moe_dsa"""

from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from .base import BaseModelArgs
from .cache import CacheList
from .deepseek_v32 import (
    DeepseekV32Attention,
    DeepseekV32DecoderLayer,
    DeepseekV32Model,
    Model as DSV32Model,
)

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
    rope_scaling: dict[str, Any] | None = None
    rope_theta: float | None = None
    indexer_types: list[str] | None = None
    index_topk_pattern: Any | None = None
    index_topk_freq: int = 1
    index_skip_topk_offset: int = 2

class GlmMoeDsaAttention(DeepseekV32Attention):
    skip_topk: bool
    def __init__(self, config: ModelArgs, layer_idx: int) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = ...,
        cache: Any | None = ...,
        prev_topk_indices: mx.array | None = ...,
    ) -> tuple[mx.array, mx.array | None]: ...

class GlmMoeDsaDecoderLayer(DeepseekV32DecoderLayer):
    self_attn: GlmMoeDsaAttention
    def __init__(self, config: ModelArgs, layer_idx: int) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = ...,
        cache: Any | None = ...,
        prev_topk_indices: mx.array | None = ...,
    ) -> tuple[mx.array, mx.array | None]: ...

class GlmMoeDsaModel(DeepseekV32Model):
    layers: list[GlmMoeDsaDecoderLayer]
    def __init__(self, config: ModelArgs) -> None: ...
    def __call__(self, x: mx.array, cache: Any | None = ...) -> mx.array: ...

class Model(DSV32Model):
    model: GlmMoeDsaModel
    def __init__(self, config: ModelArgs) -> None: ...
    def make_cache(self) -> list[CacheList]: ...
