"""Priority-conditioned gradient-driven GNN for joint beamforming and sensing scheduling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ._ops import (
    _complex_tanh,
    _finite,
    _masked_softmax,
    _mlp,
    batch_scalar,
    communication_physics,
    normalize_joint_preferences,
    physical_sensing_ratio,
    project_power_boundary,
)


@dataclass
class PCGDGNNConfig:
    """Architecture and numerical settings for the PC-GD-GNN backbone."""

    num_layers: int = 4
    hidden_channels: int = 8
    attention_heads: int = 8
    attention_hidden_dim: int = 64
    preference_hidden_dim: int = 32
    film_strength: float = 0.5
    attention_temperature: float = 0.25
    value_coefficient_bound: float = 2.0
    total_power: float = 1.0
    eps: float = 1e-8
    physical_probe_normalization: bool = True


class PriorityEncoder(nn.Module):
    """Embed relative communication and sensing priorities and pool a graph context."""

    def __init__(self, cfg: PCGDGNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        width = cfg.preference_hidden_dim
        self.communication_encoder = _mlp(2, width, width)
        self.sensing_encoder = _mlp(2, width, width)
        self.global_encoder = _mlp(2 * width + 1, width, width)

    def forward(self, communication, sensing, active):
        active_communication = torch.ones_like(communication)
        count = (
            active_communication.sum(-1, keepdim=True) + active.sum(-1, keepdim=True)
        ).clamp_min(1.0)
        log_c = torch.log(communication.clamp_min(self.cfg.eps))
        log_s = torch.log(sensing.clamp_min(self.cfg.eps))
        mean_log = (
            (log_c * active_communication).sum(-1, keepdim=True)
            + (log_s * active).sum(-1, keepdim=True)
        ) / count
        c_node = self.communication_encoder(torch.stack((communication, log_c - mean_log), -1))
        s_node = (
            self.sensing_encoder(torch.stack((sensing, (log_s - mean_log) * active), -1))
            * active[..., None]
        )
        c_pool = c_node.mean(1)
        s_pool = s_node.sum(1) / active.sum(-1, keepdim=True).clamp_min(1.0)
        global_context = self.global_encoder(
            torch.cat((c_pool, s_pool, sensing.sum(-1, keepdim=True)), -1)
        )
        return c_node, s_node, global_context


class EdgeFiLMAttention(nn.Module):
    """Modulate physical edge features before predicting attention and complex values."""

    def __init__(self, cfg: PCGDGNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        width, heads = cfg.attention_hidden_dim, cfg.attention_heads
        self.physics_encoder = _mlp(4, width, width)
        self.film = nn.Linear(3 * cfg.preference_hidden_dim, 2 * width)
        self.score_head = nn.Linear(width, heads)
        self.value_head = nn.Linear(width, 2 * heads)
        nn.init.xavier_uniform_(self.film.weight, gain=0.02)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)
        nn.init.xavier_uniform_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, physical, context, mask=None):
        encoded = self.physics_encoder(_finite(physical))
        gamma_raw, beta_raw = self.film(context).chunk(2, -1)
        gamma = torch.exp(self.cfg.film_strength * torch.tanh(gamma_raw))
        beta = self.cfg.film_strength * torch.tanh(beta_raw)
        conditioned = F.silu(gamma * encoded + beta)
        scores = self.score_head(conditioned) / self.cfg.attention_temperature
        attention = _masked_softmax(scores, mask, dim=2)
        values = self.value_head(conditioned).reshape(
            *conditioned.shape[:-1], self.cfg.attention_heads, 2
        )
        values = self.cfg.value_coefficient_bound * torch.tanh(values)
        return attention, torch.complex(values[..., 0], values[..., 1])


class GradientFiLMLayer(nn.Module):
    """Combine self, user-to-user and target-to-user messages in antenna space."""

    def __init__(self, cfg: PCGDGNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        channels, heads = cfg.hidden_channels, cfg.attention_heads
        self.probe = nn.Parameter(torch.zeros(channels))
        self.self_mixing = nn.Parameter(torch.eye(channels))
        self.cc_mixing = nn.Parameter(torch.randn(heads, channels) * 0.02)
        self.sc_mixing = nn.Parameter(torch.randn(heads, channels) * 0.02)
        self.cc_attention = EdgeFiLMAttention(cfg)
        self.sc_attention = EdgeFiLMAttention(cfg)
        with torch.no_grad():
            self.probe[0] = 1.0

    def forward(self, latent, h, g, normalized_g, thresholds, noise, power, active, preference):
        cfg = self.cfg
        size, users, _, _ = latent.shape
        targets = g.shape[1]
        c_node, s_node, global_context = preference
        probe = torch.einsum("bknc,c->bkn", latent, self.probe.to(latent.dtype))
        query = (
            project_power_boundary(probe, power, cfg.eps)
            if cfg.physical_probe_normalization
            else probe
        )
        # Edge axes are [batch, receiving stream, source user or target].
        interaction = torch.einsum("bin,bkn->bki", h.conj(), query)
        coupling = interaction.abs().square()
        index = torch.arange(users, device=latent.device)
        desired = coupling[:, index, index]
        interference = (coupling.sum(1) - desired + noise[:, None]).clamp_min(cfg.eps)
        received = (desired + interference).clamp_min(cfg.eps)
        normalized_interaction = interaction / received.sqrt()[:, None, :]
        identity = torch.eye(users, dtype=h.real.dtype, device=h.device)[None]
        cc_features = torch.stack(
            (
                normalized_interaction.real,
                normalized_interaction.imag,
                (desired / received)[:, None, :].expand(size, users, users),
                identity.expand(size, users, users),
            ),
            -1,
        )
        cc_context = torch.cat(
            (
                c_node[:, None].expand(size, users, users, -1),
                c_node[:, :, None].expand(size, users, users, -1),
                global_context[:, None, None].expand(size, users, users, -1),
            ),
            -1,
        )
        cc_attention, cc_value = self.cc_attention(cc_features, cc_context)
        cc_message = torch.einsum(
            "bkih,bkih,bin->bknh", cc_attention.to(latent.dtype), cc_value.to(latent.dtype), h
        )
        # Target features aggregate received power over all streams.
        target_interaction = torch.einsum("bmn,bkn->bkm", normalized_g.conj(), query)
        ratio = target_interaction.abs().square().sum(1)
        normalized_target = target_interaction / ratio.clamp_min(1.0).sqrt()[:, None, :]
        g_norm = g.norm(dim=-1).clamp_min(cfg.eps)
        difficulty = thresholds / (power[:, None] * g_norm.square()).clamp_min(cfg.eps)
        sc_features = torch.stack(
            (
                normalized_target.real,
                normalized_target.imag,
                torch.log1p(ratio)[:, None, :].expand(size, users, targets),
                torch.log1p(difficulty)[:, None, :].expand(size, users, targets),
            ),
            -1,
        )
        sc_context = torch.cat(
            (
                s_node[:, None].expand(size, users, targets, -1),
                c_node[:, :, None].expand(size, users, targets, -1),
                global_context[:, None, None].expand(size, users, targets, -1),
            ),
            -1,
        )
        mask = active[:, None, :].expand(size, users, targets)
        sc_attention, sc_value = self.sc_attention(sc_features, sc_context, mask)
        sc_message = torch.einsum(
            "bkmh,bkmh,bmn->bknh",
            sc_attention.to(latent.dtype),
            sc_value.to(latent.dtype),
            normalized_g,
        )
        self_term = torch.einsum("bknc,cd->bknd", latent, self.self_mixing.to(latent.dtype))
        cc_term = torch.einsum("bknh,hc->bknc", cc_message, self.cc_mixing.to(latent.dtype))
        sc_term = torch.einsum("bknh,hc->bknc", sc_message, self.sc_mixing.to(latent.dtype))
        return _complex_tanh(_finite(self_term + cc_term + sc_term), cfg.eps)


class PCGDGNN(nn.Module):
    """Map batched complex channels and task priorities to beams and a sensing schedule."""

    def __init__(self, cfg: PCGDGNNConfig | None = None) -> None:
        super().__init__()
        self.cfg = PCGDGNNConfig() if cfg is None else cfg
        self.preference_encoder = PriorityEncoder(self.cfg)
        self.input_embedding = nn.Parameter(torch.zeros(self.cfg.hidden_channels))
        self.layers = nn.ModuleList(GradientFiLMLayer(self.cfg) for _ in range(self.cfg.num_layers))
        self.decoder = nn.Parameter(torch.zeros(self.cfg.hidden_channels))
        with torch.no_grad():
            self.input_embedding[0] = 1.0
            self.decoder[0] = 1.0

    def forward(
        self,
        h_user: torch.Tensor,
        g_target: torch.Tensor,
        communication_weights: torch.Tensor,
        sensing_rewards: torch.Tensor,
        sensing_thresholds: torch.Tensor,
        noise_power: torch.Tensor | float,
        *,
        queue_lengths: torch.Tensor | None = None,
        sensing_queue_lengths: torch.Tensor | None = None,
        packet_rate_scale: torch.Tensor | float = 1.0,
        total_power: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute a beam per user and one binary decision per target.

        Pass complex user and target channels of shape [B, M, N] and [B, K, N].
        The real priority tensors have shape [B, M] and [B, K]. The network
        schedules a target when its sensing reward is positive and its echo
        power reaches the target's threshold.
        """
        cfg = self.cfg
        size = h_user.shape[0]
        power = batch_scalar(
            cfg.total_power if total_power is None else total_power,
            size,
            h_user.real.dtype,
            h_user.device,
            "total_power",
        )
        noise = batch_scalar(noise_power, size, h_user.real.dtype, h_user.device, "noise_power")
        c_probability, s_probability = normalize_joint_preferences(
            communication_weights, sensing_rewards, cfg.eps
        )
        active = (sensing_rewards > 0).to(h_user.real.dtype)
        preference = self.preference_encoder(c_probability, s_probability, active)
        normalized_g = g_target / sensing_thresholds.clamp_min(cfg.eps).sqrt()[..., None]
        latent = h_user[..., None] * self.input_embedding[None, None, None, :].to(h_user.dtype)
        for layer in self.layers:
            latent = layer(
                latent,
                h_user,
                g_target,
                normalized_g,
                sensing_thresholds,
                noise,
                power,
                active,
                preference,
            )
        raw = torch.einsum("bknc,c->bkn", latent, self.decoder.to(latent.dtype))
        beams = project_power_boundary(raw, power, cfg.eps)
        ratio = physical_sensing_ratio(beams, normalized_g)
        return {
            "beams": beams,
            "raw_beams": raw,
            "sensing_ratio": ratio,
            "hard_schedule": active * (ratio >= 1.0).to(active.dtype),
            "physical_completion": active * ratio.clamp(0.0, 1.0),
            "raw_communication_preferences": communication_weights,
            "raw_sensing_preferences": sensing_rewards,
            "total_power": beams.abs().square().sum((-2, -1)),
            **communication_physics(
                beams, h_user, noise_power, queue_lengths, packet_rate_scale, cfg.eps
            ),
        }
