"""Tensor operations for the complex-valued message and readout layers."""

from __future__ import annotations

import torch
from torch import nn


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def _finite(value: torch.Tensor) -> torch.Tensor:
    if value.is_complex():
        return torch.complex(
            torch.nan_to_num(value.real, nan=0.0, posinf=1e4, neginf=-1e4),
            torch.nan_to_num(value.imag, nan=0.0, posinf=1e4, neginf=-1e4),
        )
    return torch.nan_to_num(value, nan=0.0, posinf=1e4, neginf=-1e4)


def _complex_tanh(value: torch.Tensor, eps: float) -> torch.Tensor:
    magnitude = value.abs()
    return value * (torch.tanh(magnitude) / magnitude.clamp_min(eps))


def _masked_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor | None,
    dim: int,
) -> torch.Tensor:
    if mask is None:
        return torch.softmax(logits, dim=dim)
    boolean = mask.to(torch.bool)
    while boolean.ndim < logits.ndim:
        boolean = boolean.unsqueeze(-1)
    masked = logits.masked_fill(~boolean, torch.finfo(logits.dtype).min)
    weights = torch.softmax(masked, dim=dim) * boolean.to(logits.dtype)
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def normalize_joint_preferences(
    communication_weights: torch.Tensor,
    sensing_rewards: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    communication = communication_weights.clamp_min(0.0)
    sensing = sensing_rewards.clamp_min(0.0)
    total = communication.sum(dim=-1, keepdim=True) + sensing.sum(dim=-1, keepdim=True)
    active = total > eps
    return (
        torch.where(
            active,
            communication / total.clamp_min(eps),
            torch.zeros_like(communication),
        ),
        torch.where(
            active,
            sensing / total.clamp_min(eps),
            torch.zeros_like(sensing),
        ),
    )


def project_power_boundary(
    beams: torch.Tensor,
    total_power: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    energy = beams.abs().square().sum(dim=(-2, -1))
    scale = total_power.sqrt() / (energy + float(eps) ** 2).sqrt()
    return beams * scale[:, None, None]


def physical_sensing_ratio(
    beams: torch.Tensor,
    normalized_g_target: torch.Tensor,
) -> torch.Tensor:
    interaction = torch.einsum("bmn,bkn->bkm", normalized_g_target.conj(), beams)
    return interaction.abs().square().sum(dim=1)


def communication_physics(
    beams: torch.Tensor,
    h_user: torch.Tensor,
    noise_power: torch.Tensor | float,
    queue_lengths: torch.Tensor | None,
    packet_rate_scale: torch.Tensor | float,
    eps: float,
) -> dict[str, torch.Tensor]:
    batch = beams.shape[0]
    interaction = torch.einsum("bin,bkn->bik", h_user.conj(), beams)
    received_power = interaction.abs().square()
    desired = received_power.diagonal(dim1=-2, dim2=-1)
    noise = batch_scalar(
        noise_power,
        batch,
        beams.real.dtype,
        beams.device,
        "noise_power",
    )[:, None]
    interference = (received_power.sum(dim=-1) - desired).clamp_min(0.0)
    sinr = desired / (interference + noise).clamp_min(eps)
    rate = torch.log1p(sinr)
    scale = batch_scalar(
        packet_rate_scale,
        batch,
        beams.real.dtype,
        beams.device,
        "packet_rate_scale",
    )[:, None]
    potential_departures = scale * rate
    served_packets = (
        potential_departures
        if queue_lengths is None
        else torch.minimum(queue_lengths.clamp_min(0.0), potential_departures)
    )
    return {
        "sinr": sinr,
        "rate": rate,
        "potential_departures": potential_departures,
        "served_packets": served_packets,
    }


def batch_scalar(
    value: torch.Tensor | float,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=dtype, device=device)
    if tensor.ndim == 0:
        return tensor.expand(batch)
    tensor = tensor.reshape(-1)
    if tensor.numel() != batch:
        raise ValueError(f"{name} must be scalar or contain one value per sample")
    return tensor
