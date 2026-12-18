from __future__ import annotations

import torch

from ._ops import batch_scalar, communication_physics, physical_sensing_ratio


def _project(w, g, required, power, iterations):
    dtype = w.real.dtype
    tiny = torch.finfo(dtype).tiny

    margin = max(1e-7, 32 * torch.finfo(dtype).eps)
    radius = power.sqrt() * (1 - margin)
    norm = torch.linalg.vector_norm(g, dim=-1).clamp_min(tiny)
    direction = g / norm[..., None]
    response = direction.conj() @ w.transpose(-1, -2)
    amp = torch.linalg.vector_norm(response, dim=-1)

    u = torch.where(
        (amp > 0)[..., None], response / amp.clamp_min(tiny)[..., None],
        torch.full_like(response, w.shape[1] ** -0.5),
    )

    u = u * required[..., None]
    rhs = torch.where(required, (1 + margin) / norm, 0.0)
    initial = amp * required


    row = torch.arange(len(w), device=w.device)
    k = (rhs - initial).argmax(-1)
    normal = u[row, k, :, None] * direction[row, k, None, :]
    b = rhs[row, k].minimum(power.sqrt())
    residual = w - initial[row, k, None, None] * normal
    remaining = (radius.square() - b.square()).clamp_min(0).sqrt()
    length = torch.linalg.vector_norm(residual, dim=(-2, -1)).clamp_min(tiny)
    scale = (remaining / length).clamp_max(1)
    candidate = b[:, None, None] * normal + scale[:, None, None] * residual
    projected = direction.conj() @ candidate.transpose(-1, -2)
    lhs = (u.conj() * projected).real.sum(-1)
    joint = (lhs < rhs * (1 - margin / 2)).any(-1) & (required.sum(-1) > 1)
    if not joint.any():
        return candidate

    w, u, direction = w[joint], u[joint], direction[joint]
    rhs, initial, radius = rhs[joint], initial[joint], radius[joint]
    gram = ((u @ u.mH) * (direction @ direction.mH)).real
    energy = w.abs().square().sum((-2, -1))[:, None]

    step = gram.abs().sum(-1).amax(-1, keepdim=True).clamp_min(1).reciprocal()
    dual = extrapolated = torch.zeros_like(rhs)
    for t in range(iterations):
        shift = (gram @ extrapolated[..., None]).squeeze(-1)
        squared_norm = energy + (extrapolated * (2 * initial + shift)).sum(-1, keepdim=True)
        scale = (radius[:, None] / squared_norm.clamp_min(tiny).sqrt()).clamp_max(1)
        gradient = rhs - scale * (initial + shift)
        updated = (extrapolated + step * gradient).clamp_min(0)

        age = t % 16
        extrapolated = updated + (age / (age + 3)) * (updated - dual)
        dual = updated

    shifted = w + (dual[..., None] * u).transpose(-1, -2) @ direction
    length = torch.linalg.vector_norm(shifted, dim=(-2, -1)).clamp_min(tiny)
    candidate[joint] = shifted * (radius / length).clamp_max(1)[:, None, None]
    return candidate


@torch.no_grad()
def refine_beams(
    beams: torch.Tensor,
    h_user: torch.Tensor,
    normalized_g: torch.Tensor,
    communication_weights: torch.Tensor,
    sensing_rewards: torch.Tensor,
    noise_power: torch.Tensor | float,
    total_power: torch.Tensor | float,
    *,
    queue_lengths: torch.Tensor | None = None,
    packet_rate_scale: torch.Tensor | float = 1.0,
    iterations: int = 64,
    eps: float = 1e-8,
) -> torch.Tensor:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    batch, targets = sensing_rewards.shape
    dtype, device = beams.real.dtype, beams.device
    power = batch_scalar(total_power, batch, dtype, device, "total_power")
    noise = batch_scalar(noise_power, batch, dtype, device, "noise_power")
    rate_scale = batch_scalar(packet_rate_scale, batch, dtype, device, "packet_rate_scale")
    active = sensing_rewards > 0
    reachable = normalized_g.abs().square().sum(-1) * power[:, None] >= 1
    result = beams.clone()
    rows = torch.arange(batch, device=device)

    def utility(w, idx, schedule):
        q = None if queue_lengths is None else queue_lengths[idx]
        metrics = communication_physics(w, h_user[idx], noise[idx], q, rate_scale[idx], eps)
        return (communication_weights[idx] * metrics["served_packets"]).sum(-1) + (
            sensing_rewards[idx] * schedule
        ).sum(-1)

    scheduled = active & (physical_sensing_ratio(result, normalized_g) >= 1)
    score = utility(result, rows, scheduled)
    for _ in range(targets):
        idx, target = (
            active[rows] & ~scheduled[rows] & reachable[rows]
        ).nonzero(as_tuple=True)
        if idx.numel() == 0:
            break
        idx = rows[idx]
        required = scheduled[idx]
        required.scatter_(1, target[:, None], True)
        proposal = _project(result[idx], normalized_g[idx], required, power[idx], iterations)
        ratio = physical_sensing_ratio(proposal, normalized_g[idx])
        detected = active[idx] & (ratio >= 1)
        valid = (~required | detected).all(-1)
        valid &= proposal.abs().square().sum((-2, -1)) <= power[idx]
        proposed_score = utility(proposal, idx, detected)
        gain = proposed_score - score[idx]

        gains = score.new_full((batch, targets), -torch.inf)
        gains[idx, target] = torch.where(valid & torch.isfinite(gain), gain, -torch.inf)
        best, choice = gains.max(dim=1)
        keep = (best[idx] > 0) & (choice[idx] == target)
        rows = idx[keep]
        if rows.numel() == 0:
            break
        result[rows] = proposal[keep]
        scheduled[rows] = detected[keep]
        score[rows] = proposed_score[keep]
    return result
