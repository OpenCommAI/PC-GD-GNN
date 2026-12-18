from __future__ import annotations

from collections.abc import Mapping

import torch

from ._ops import batch_scalar


@torch.no_grad()
def fold_constant_sc_input(
    state_dict: Mapping[str, torch.Tensor],
    g_target: torch.Tensor,
    sensing_thresholds: torch.Tensor,
    total_power: torch.Tensor | float,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    if g_target.ndim != 3 or sensing_thresholds.shape != g_target.shape[:2]:
        raise ValueError("Expected g_target [B,K,N] and sensing_thresholds [B,K]")
    power = batch_scalar(
        total_power, len(g_target), g_target.real.dtype, g_target.device, "total_power"
    )
    norm = g_target.norm(dim=-1).clamp_min(eps)
    feature = torch.log1p(sensing_thresholds / (power[:, None] * norm.square()).clamp_min(eps))
    if not feature.numel() or not torch.isfinite(feature).all():
        raise ValueError("Expected finite legacy features for at least one target")
    constant = feature.flatten()[0]
    if not torch.allclose(feature, constant.expand_as(feature), rtol=1e-6, atol=0):
        raise ValueError("The fourth SC feature varies. Retrain the three-input model.")

    result = dict(state_dict)
    keys = [name for name in result if name.endswith("sc_attention.physics_encoder.0.weight")]
    if not keys:
        raise ValueError("No SC encoder found. Supply the model state dict.")
    for key in keys:
        weight = result[key]
        if weight.ndim != 2 or weight.shape[1] != 4:
            raise ValueError(f"{key} is not a four-input SC encoder")
        bias_key = key.removesuffix("weight") + "bias"
        result[bias_key] = result[bias_key] + weight[:, 3] * constant.to(weight)
        result[key] = weight[:, :3].clone()
    return result
