from __future__ import annotations

import torch


def negative_binomial_nll(mu: torch.Tensor, r: torch.Tensor, target: torch.Tensor,
                           beta: float = 0.0, r_reference: float = 10.0) -> torch.Tensor:


    eps = 1e-8
    log_r = torch.log(r + eps)
    log_mu = torch.log(mu + eps)
    log_r_mu = torch.log(r + mu + eps)

    ll_per_cell = (
        torch.lgamma(target + r)
        - torch.lgamma(r)
        - torch.lgamma(target + 1)
        + r * (log_r - log_r_mu)
        + target * (log_mu - log_r_mu)
    )
    nll_per_cell = -ll_per_cell

    if beta > 0:
        reweight = ((r.detach() + eps) / r_reference) ** (-beta)
        nll_per_cell = nll_per_cell * reweight

    return nll_per_cell.mean()


def masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    return torch.nn.functional.huber_loss(pred, target, delta=delta)


def weighted_point_loss(pred: torch.Tensor, target: torch.Tensor, weight_power: float = 0.5,
                         delta: float = 1.0) -> torch.Tensor:


    weight = torch.clamp(target, min=1.0) ** weight_power
    weight = weight / weight.mean()                                                         

    diff = pred - target
    abs_diff = torch.abs(diff)
    quad = torch.clamp(abs_diff, max=delta)
    lin = abs_diff - quad
    per_example = 0.5 * quad ** 2 + delta * lin
    return (per_example * weight).mean()


def combined_nb_loss(mu: torch.Tensor, r: torch.Tensor, target: torch.Tensor,
                      aux_weight: float = 0.15, weight_power: float = 0.5,
                      beta: float = 0.0, r_reference: float = 10.0) -> torch.Tensor:


    nll = negative_binomial_nll(mu, r, target, beta=beta, r_reference=r_reference)
    aux = weighted_point_loss(mu, target, weight_power=weight_power)
    return nll + aux_weight * aux
