"""Apply mlx-lm PR #1410 GLM-5.2 DSA cross-layer indexer sharing before model load."""

from typing import Final

_GLM_MOE_DSA_EXPORTS: Final[tuple[str, ...]] = (
    "ModelArgs",
    "GlmMoeDsaAttention",
    "GlmMoeDsaDecoderLayer",
    "GlmMoeDsaModel",
    "Model",
)

_applied = False


def apply_glm_moe_dsa_indexer_sharing_patch() -> None:
    """Replace mlx_lm.models.glm_moe_dsa with exo's PR #1410 port."""
    global _applied
    if _applied:
        return
    _applied = True

    import mlx_lm.models.glm_moe_dsa as registered_module  # pyright: ignore[reportMissingModuleSource]

    from exo.worker.engines.mlx.vendor import glm_moe_dsa as patched_module

    for export_name in _GLM_MOE_DSA_EXPORTS:
        setattr(registered_module, export_name, getattr(patched_module, export_name))
