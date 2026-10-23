"""Loss terms of the three stages (Section 2.4-2.5; Supplementary Section S1).

Stage 1 (Eq. S5)::

    L_S1 = ||V - V_hat||^2 + ||E - E_hat||^2 + L_dis + lambda_r * ||R* - H_psi(z)||^2
    L_dis = beta * KL(q(z) || N(0, I))
          + lambda_TC * KL(q(z) || prod_k q(z^k))
          + lambda_a * sum_{(i,j) in P_k} L_align^k(z_i, z_j)

Stage 2 (Eqs. S9-S10)::

    L_MSM = E[ sum_{n in M_mask} ||x_n - x_hat_n||^2 ],  |M_mask| = floor(0.4 N_i)
    L_S2  = ||V_hat - V||^2 + ||E_hat - E||^2 + lambda_z * ||z_gt - z_sens||^2
            + lambda_r * ||R* - R_hat||^2

``GaussianNLL`` trains the predicted sigma under ``V_hat ~ N(mu_V, sigma_V)``
and can be switched off. The total-correlation term is the minibatch
density-ratio estimate of Chen et al. (2018).

Every term validates its inputs before computing: tensor ranks and matching
shapes, a non-empty batch, finite values, mask dimensions, in-range pair
indices and non-negative loss weights. A term that produces a non-finite value
raises :class:`verdi.errors.ModelError` naming the stage and term instead of
returning NaN to the optimiser.
"""

from __future__ import annotations

import math
from collections.abc import Sequence as AbcSequence
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..errors import ModelError
from .contracts import (
    require_batch,
    require_device,
    require_finite,
    require_finite_loss,
    require_floating,
    require_integer_tensor,
    require_real,
    require_same_device,
    require_same_dtype,
    require_same_shape,
    require_shape,
    require_tensor,
    require_unit_interval,
)


def _require_aligned(
    tensors: Tuple[Tuple[str, torch.Tensor], ...],
    *,
    stage: str,
) -> None:
    """Require floating tensors that share one dtype and one device."""
    first_name, first = tensors[0]
    require_floating(first, name=first_name, stage=stage)
    for name, tensor in tensors[1:]:
        require_floating(tensor, name=name, stage=stage)
        require_same_dtype(first, first_name, tensor, name, stage=stage)
        require_same_device(first, first_name, tensor, name, stage=stage)


def _require_weight(value: object, *, name: str, stage: str) -> float:
    """Validate a loss weight: finite and non-negative."""
    return require_real(value, name=name, stage=stage, minimum=0.0)


def _require_flag(value: object, *, name: str, stage: str) -> bool:
    if not isinstance(value, bool):
        raise ModelError(
            f"{name} must be True or False, got {value!r} ({type(value).__name__})",
            stage=stage,
            field=name,
        )
    return value


def _validate_gaussian_factors(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    *,
    z: Optional[torch.Tensor] = None,
    stage: str,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Check the ``(B, K)`` Gaussian factor tensors share shapes and are finite."""
    mu = require_shape(mu, name="mu", stage=stage, ndim=2)
    _, log_var = require_same_shape(mu, "mu", log_var, "log_var", stage=stage)
    require_floating(mu, name="mu", stage=stage)
    require_floating(log_var, name="log_var", stage=stage)
    require_same_dtype(mu, "mu", log_var, "log_var", stage=stage)
    require_same_device(mu, "mu", log_var, "log_var", stage=stage)
    require_finite(mu, name="mu", stage=stage)
    require_finite(log_var, name="log_var", stage=stage)
    if z is not None:
        _, z = require_same_shape(mu, "mu", z, "z", stage=stage)
        require_floating(z, name="z", stage=stage)
        require_same_dtype(mu, "mu", z, "z", stage=stage)
        require_same_device(mu, "mu", z, "z", stage=stage)
        require_finite(z, name="z", stage=stage)
    return mu, log_var, z


def kl_to_standard_normal(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """KL( q(z) || N(0, I) ) for a diagonal Gaussian q, summed over factors."""
    mu, log_var, _ = _validate_gaussian_factors(mu, log_var, stage="loss")
    kl = 0.5 * torch.sum(mu ** 2 + torch.exp(log_var) - 1.0 - log_var, dim=-1)
    return require_finite_loss(kl, name="kl_to_standard_normal", stage="loss")


def total_correlation(z: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Minibatch estimate of total correlation, per sample.

    ``log q(z) - sum_k log q(z_k)``, where ``q(z) = (1/B) sum_i q(z | x_i)`` is
    the minibatch aggregate posterior (Chen et al. 2018, Eq. 6).
    """
    mu, log_var, z = _validate_gaussian_factors(mu, log_var, z=z, stage="loss")
    # log q(z_j) under the minibatch aggregate posterior, shape (B,).
    log_qz = _log_density(z, mu, log_var, batch_mean=True, per_factor=False)
    # sum_k log q(z_{j,k}) under each factor marginal, shape (B,).
    log_qz_factor = _log_density(z, mu, log_var, batch_mean=True, per_factor=True).sum(dim=-1)
    tc = log_qz - log_qz_factor
    return require_finite_loss(tc, name="total_correlation", stage="loss")


def _log_density(z: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor,
                 batch_mean: bool = True, per_factor: bool = False) -> torch.Tensor:
    """Evaluate log N(z_j; mu_i, var_i) across the minibatch mixture.

    Returns shape ``(B,)`` (or ``(B, K)`` when ``per_factor=True``) if
    ``batch_mean`` is set, reducing over mixture component ``i`` via
    ``logsumexp - log(B)``; otherwise returns the full pairwise matrix.
    """
    batch_size = z.shape[0]
    z_expanded = z.unsqueeze(1)             # B (sample j) x 1 x K
    mu_expanded = mu.unsqueeze(0)           # 1 x B (component i) x K
    log_var_expanded = log_var.unsqueeze(0)  # 1 x B x K
    var = torch.exp(log_var_expanded)
    log2pi = math.log(2.0 * math.pi)
    value = -0.5 * (log2pi + log_var_expanded + (z_expanded - mu_expanded) ** 2 / var)  # B x B x K
    if not per_factor:
        value = value.sum(dim=-1)           # B x B
    if batch_mean:
        return torch.logsumexp(value, dim=1) - math.log(max(batch_size, 1))
    return value


def weak_supervision_align(z: torch.Tensor, pairs_i: torch.Tensor,
                           pairs_j: torch.Tensor, *,
                           allow_empty: bool = False) -> torch.Tensor:
    """Weak-supervision alignment over spatial pairs that differ in one factor.

    ``pairs_i`` / ``pairs_j`` index rows of ``z``; the term pulls those
    embeddings together, which is the "weak supervision" component of L_dis.
    ``L_align^k`` is the squared distance. Pair indices must be integer
    tensors of equal length inside ``[0, B)``; an empty pair set is rejected
    unless ``allow_empty`` is set, so a mis-wired weak-supervision batch does
    not silently contribute zero.
    """
    stage = "loss"
    allow_empty = _require_flag(allow_empty, name="allow_empty", stage=stage)
    z = require_shape(z, name="z", stage=stage, ndim=2)
    require_floating(z, name="z", stage=stage)
    require_finite(z, name="z", stage=stage)
    pairs_i = require_integer_tensor(pairs_i, name="pairs_i", stage=stage, ndim=1)
    pairs_j = require_integer_tensor(pairs_j, name="pairs_j", stage=stage, ndim=1)
    require_device(pairs_i, name="pairs_i", stage=stage, device=z.device)
    require_device(pairs_j, name="pairs_j", stage=stage, device=z.device)
    if pairs_i.shape != pairs_j.shape:
        raise ModelError(
            f"pairs_j must match pairs_i length {pairs_i.shape[0]}, "
            f"got {pairs_j.shape[0]}",
            stage=stage,
            field="pairs_j",
            value=tuple(pairs_j.shape),
        )
    if pairs_i.numel() == 0:
        if allow_empty:
            return z.new_zeros(())
        raise ModelError(
            "weak-supervision pairs must select at least one pair; pass "
            "pairs=None (or allow_empty=True) when no pairs are available",
            stage=stage,
            field="pairs_i",
            value=tuple(pairs_i.shape),
        )
    batch_size = z.shape[0]
    for name, indices in (("pairs_i", pairs_i), ("pairs_j", pairs_j)):
        low = int(indices.min())
        high = int(indices.max())
        if low < 0 or high >= batch_size:
            raise ModelError(
                f"{name} indices must lie in [0, {batch_size}), got range "
                f"[{low}, {high}]",
                stage="loss",
                field=name,
                value=(low, high),
            )
    align = F.mse_loss(z[pairs_i], z[pairs_j])
    return require_finite_loss(align, name="alignment", stage="loss")


def _resilience_mse(
    r_star: Optional[torch.Tensor],
    r_hat: Optional[torch.Tensor],
    *,
    batch_size: int,
    stage: str,
    reference: Optional[torch.Tensor] = None,
    reference_name: str = "z",
) -> Optional[torch.Tensor]:
    """Validate the resilience target/prediction handoff and return its MSE."""
    if r_star is None and r_hat is None:
        return None
    if (r_star is None) != (r_hat is None):
        missing = "r_star" if r_star is None else "r_hat"
        raise ModelError(
            f"r_star and r_hat must be provided together; {missing} is missing",
            stage=stage,
            field=missing,
        )
    r_star = require_shape(r_star, name="r_star", stage=stage, ndim=1)
    require_batch(r_star, name="r_star", stage=stage, batch_size=batch_size)
    r_hat = require_shape(r_hat, name="r_hat", stage=stage, min_batch=1)
    if tuple(r_hat.shape) not in ((batch_size,), (batch_size, 1)):
        raise ModelError(
            f"r_hat must have shape ({batch_size},) or ({batch_size}, 1), "
            f"got {tuple(r_hat.shape)}",
            stage=stage,
            field="r_hat",
            value=tuple(r_hat.shape),
        )
    require_floating(r_star, name="r_star", stage=stage)
    require_floating(r_hat, name="r_hat", stage=stage)
    require_same_dtype(r_star, "r_star", r_hat, "r_hat", stage=stage)
    require_same_device(r_star, "r_star", r_hat, "r_hat", stage=stage)
    if reference is not None:
        require_same_dtype(reference, reference_name, r_star, "r_star", stage=stage)
        require_same_device(reference, reference_name, r_star, "r_star", stage=stage)
        require_same_dtype(reference, reference_name, r_hat, "r_hat", stage=stage)
        require_same_device(reference, reference_name, r_hat, "r_hat", stage=stage)
    require_finite(r_star, name="r_star", stage=stage)
    require_finite(r_hat, name="r_hat", stage=stage)
    loss = F.mse_loss(r_hat.reshape(-1), r_star)
    return require_finite_loss(loss, name="resilience", stage=stage)


class StageOneLoss(nn.Module):
    """L_S1: reconstruction, disentanglement and resilience terms."""

    def __init__(self, lambda_tc: float = 1.0, lambda_align: float = 0.5,
                 lambda_resilience: float = 1.0, beta: float = 1.0) -> None:
        super().__init__()
        self.lambda_tc = _require_weight(lambda_tc, name="lambda_tc", stage="stage1")
        self.lambda_align = _require_weight(lambda_align, name="lambda_align", stage="stage1")
        self.lambda_resilience = _require_weight(
            lambda_resilience, name="lambda_resilience", stage="stage1"
        )
        self.beta = _require_weight(beta, name="beta", stage="stage1")

    def set_beta(self, beta: float) -> None:
        self.beta = _require_weight(beta, name="beta", stage="stage1")

    def forward(
        self,
        v: torch.Tensor,
        v_hat: torch.Tensor,
        e: torch.Tensor,
        e_hat: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        z: torch.Tensor,
        r_star: Optional[torch.Tensor] = None,
        r_hat: Optional[torch.Tensor] = None,
        pairs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        stage = "stage1"
        v = require_shape(v, name="v", stage=stage, ndim=2)
        v = require_same_shape(v, "v", v_hat, "v_hat", stage=stage)[0]
        e = require_shape(e, name="e", stage=stage, ndim=2)
        e = require_same_shape(e, "e", e_hat, "e_hat", stage=stage)[0]
        batch_size = v.shape[0]
        require_batch(e, name="e", stage=stage, batch_size=batch_size)

        mu, log_var, z = _validate_gaussian_factors(mu, log_var, z=z, stage=stage)
        require_batch(mu, name="mu", stage=stage, batch_size=batch_size)
        require_batch(log_var, name="log_var", stage=stage, batch_size=batch_size)
        require_batch(z, name="z", stage=stage, batch_size=batch_size)
        _require_aligned(
            (("v", v), ("v_hat", v_hat), ("e", e), ("e_hat", e_hat),
             ("mu", mu), ("log_var", log_var), ("z", z)),
            stage=stage,
        )
        for name, tensor in (("v", v), ("v_hat", v_hat), ("e", e), ("e_hat", e_hat)):
            require_finite(tensor, name=name, stage=stage)

        reconstruction = F.mse_loss(v_hat, v) + F.mse_loss(e_hat, e)
        require_finite_loss(reconstruction, name="reconstruction", stage=stage)

        kl = kl_to_standard_normal(mu, log_var).mean()
        tc = total_correlation(z, mu, log_var).mean()
        require_finite_loss(kl, name="kl", stage=stage)
        require_finite_loss(tc, name="total_correlation", stage=stage)

        if pairs is not None:
            if not isinstance(pairs, tuple) or len(pairs) != 2:
                raise ModelError(
                    "pairs must be a (pairs_i, pairs_j) tuple of index tensors",
                    stage=stage,
                    field="pairs",
                    value=type(pairs).__name__,
                )
            align = weak_supervision_align(z, pairs[0], pairs[1])
        else:
            align = z.new_zeros(())
        require_finite_loss(align, name="alignment", stage=stage)

        resilience = _resilience_mse(
            r_star, r_hat, batch_size=batch_size, stage=stage,
            reference=z, reference_name="z",
        )
        if resilience is None:
            resilience = z.new_zeros(())
        require_finite_loss(resilience, name="resilience", stage=stage)

        disentanglement = self.beta * kl + self.lambda_tc * tc + self.lambda_align * align
        total = reconstruction + disentanglement + self.lambda_resilience * resilience
        require_finite_loss(total, name="StageOneLoss", stage=stage)

        parts = {
            "reconstruction": float(reconstruction.detach()),
            "kl": float(kl.detach()),
            "total_correlation": float(tc.detach()),
            "align": float(align.detach()),
            "resilience": float(resilience.detach()),
            "beta": self.beta,
        }
        return total, parts


def masked_sensor_loss(x: torch.Tensor, x_hat: torch.Tensor, mask: torch.Tensor,
                       *, allow_empty: bool = False) -> torch.Tensor:
    """L_MSM over the masked positions.

    ``x``, ``x_hat`` and ``mask`` must share one shape with ``mask`` boolean
    and selecting at least one position, so an empty valid-pixel set fails
    instead of contributing a silent zero.
    """
    stage = "stage2"
    allow_empty = _require_flag(allow_empty, name="allow_empty", stage=stage)
    x = require_shape(x, name="x", stage=stage, min_batch=1)
    x = require_same_shape(x, "x", x_hat, "x_hat", stage=stage)[0]
    require_floating(x, name="x", stage=stage)
    require_floating(x_hat, name="x_hat", stage=stage)
    require_same_dtype(x, "x", x_hat, "x_hat", stage=stage)
    require_same_device(x, "x", x_hat, "x_hat", stage=stage)
    require_finite(x, name="x", stage=stage)
    require_finite(x_hat, name="x_hat", stage=stage)

    mask = require_tensor(mask, name="mask", stage=stage)
    if mask.dtype != torch.bool:
        raise ModelError(
            f"mask must be a boolean tensor, got dtype {mask.dtype}",
            stage=stage,
            field="mask",
            value=str(mask.dtype),
        )
    if tuple(mask.shape) != tuple(x.shape):
        raise ModelError(
            f"mask shape must match x shape {tuple(x.shape)}, got {tuple(mask.shape)}",
            stage=stage,
            field="mask",
            value=tuple(mask.shape),
        )
    require_same_device(x, "x", mask, "mask", stage=stage)
    if not bool(mask.any()):
        if allow_empty:
            return x.new_zeros(())
        raise ModelError(
            "mask selects no valid positions; pass allow_empty=True when an "
            "empty masked set is intentional",
            stage=stage,
            field="mask",
            value=tuple(mask.shape),
        )
    loss = F.mse_loss(x_hat[mask], x[mask])
    return require_finite_loss(loss, name="masked_sensor_loss", stage=stage)


def gaussian_nll(target: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of a diagonal Gaussian (see module docstring)."""
    stage = "stage2"
    target = require_shape(target, name="target", stage=stage, ndim=2)
    _, mu = require_same_shape(target, "target", mu, "mu", stage=stage)
    _, log_var = require_same_shape(target, "target", log_var, "log_var", stage=stage)
    _require_aligned(
        (("target", target), ("mu", mu), ("log_var", log_var)), stage=stage
    )
    require_finite(target, name="target", stage=stage)
    require_finite(mu, name="mu", stage=stage)
    require_finite(log_var, name="log_var", stage=stage)
    loss = F.gaussian_nll_loss(mu, target, torch.exp(log_var), reduction="mean")
    return require_finite_loss(loss, name="gaussian_nll", stage=stage)


class StageTwoLoss(nn.Module):
    """L_S2: state reconstruction, latent consistency and resilience fidelity."""

    def __init__(self, lambda_latent: float = 1.0, lambda_resilience: float = 1.0,
                 use_gaussian_nll: bool = True) -> None:
        super().__init__()
        self.lambda_latent = _require_weight(lambda_latent, name="lambda_latent", stage="stage2")
        self.lambda_resilience = _require_weight(
            lambda_resilience, name="lambda_resilience", stage="stage2"
        )
        self.use_gaussian_nll = _require_flag(
            use_gaussian_nll, name="use_gaussian_nll", stage="stage2"
        )

    def forward(
        self,
        v: torch.Tensor,
        v_mu: torch.Tensor,
        v_log_var: torch.Tensor,
        e: torch.Tensor,
        e_mu: torch.Tensor,
        e_log_var: torch.Tensor,
        z_gt: Optional[torch.Tensor] = None,
        z_sens: Optional[torch.Tensor] = None,
        r_star: Optional[torch.Tensor] = None,
        r_hat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        stage = "stage2"
        v = require_shape(v, name="v", stage=stage, ndim=2)
        _, v_mu = require_same_shape(v, "v", v_mu, "v_mu", stage=stage)
        _, v_log_var = require_same_shape(v, "v", v_log_var, "v_log_var", stage=stage)

        e = require_shape(e, name="e", stage=stage, ndim=2)
        _, e_mu = require_same_shape(e, "e", e_mu, "e_mu", stage=stage)
        _, e_log_var = require_same_shape(e, "e", e_log_var, "e_log_var", stage=stage)

        batch_size = v.shape[0]
        require_batch(e, name="e", stage=stage, batch_size=batch_size)
        require_batch(e_mu, name="e_mu", stage=stage, batch_size=batch_size)
        require_batch(e_log_var, name="e_log_var", stage=stage, batch_size=batch_size)
        _require_aligned(
            (("v", v), ("v_mu", v_mu), ("v_log_var", v_log_var),
             ("e", e), ("e_mu", e_mu), ("e_log_var", e_log_var)),
            stage=stage,
        )

        if (z_gt is None) != (z_sens is None):
            missing = "z_gt" if z_gt is None else "z_sens"
            raise ModelError(
                f"z_gt and z_sens must be provided together; {missing} is missing",
                stage=stage,
                field=missing,
            )
        if z_gt is not None:
            z_gt = require_shape(z_gt, name="z_gt", stage=stage, ndim=2)
            _, z_sens = require_same_shape(z_gt, "z_gt", z_sens, "z_sens", stage=stage)
            require_batch(z_gt, name="z_gt", stage=stage, batch_size=batch_size)
            require_batch(z_sens, name="z_sens", stage=stage, batch_size=batch_size)
            require_floating(z_gt, name="z_gt", stage=stage)
            require_floating(z_sens, name="z_sens", stage=stage)
            require_same_dtype(z_gt, "z_gt", z_sens, "z_sens", stage=stage)
            require_same_device(z_gt, "z_gt", z_sens, "z_sens", stage=stage)
            require_same_dtype(v, "v", z_gt, "z_gt", stage=stage)
            require_same_device(v, "v", z_gt, "z_gt", stage=stage)
            require_same_dtype(v, "v", z_sens, "z_sens", stage=stage)
            require_same_device(v, "v", z_sens, "z_sens", stage=stage)
            require_finite(z_gt, name="z_gt", stage=stage)
            require_finite(z_sens, name="z_sens", stage=stage)
        for name, tensor in (
            ("v", v), ("v_mu", v_mu), ("v_log_var", v_log_var),
            ("e", e), ("e_mu", e_mu), ("e_log_var", e_log_var),
        ):
            require_finite(tensor, name=name, stage=stage)

        if self.use_gaussian_nll:
            state = gaussian_nll(v, v_mu, v_log_var) + gaussian_nll(e, e_mu, e_log_var)
        else:
            state = F.mse_loss(v_mu, v) + F.mse_loss(e_mu, e)
        require_finite_loss(state, name="state", stage=stage)

        if z_gt is not None and z_sens is not None:
            consistency = F.mse_loss(z_sens, z_gt)
        else:
            consistency = state.new_zeros(())
        require_finite_loss(consistency, name="latent_consistency", stage=stage)

        resilience = _resilience_mse(
            r_star, r_hat, batch_size=batch_size, stage=stage,
            reference=v, reference_name="v",
        )
        if resilience is None:
            resilience = state.new_zeros(())
        require_finite_loss(resilience, name="resilience", stage=stage)

        total = state + self.lambda_latent * consistency + self.lambda_resilience * resilience
        require_finite_loss(total, name="StageTwoLoss", stage=stage)
        return total, {
            "state": float(state.detach()),
            "latent_consistency": float(consistency.detach()),
            "resilience": float(resilience.detach()),
        }


class CrossStageConsistency(nn.Module):
    """L_cons of the end-to-end objective: align the two latent estimates.

    ``L_E2E = lambda_1 L_S1 + lambda_2 L_S2 + lambda_3 L_cons``, with the
    consistency weight exposed as ``eta``.
    """

    def __init__(self, eta: float = 1e-5) -> None:
        super().__init__()
        self.eta = _require_weight(eta, name="eta", stage="e2e")

    def forward(self, z_world: torch.Tensor, z_sensor: torch.Tensor) -> torch.Tensor:
        z_world, z_sensor = require_same_shape(
            z_world, "z_world", z_sensor, "z_sensor", stage="e2e", ndim=2
        )
        require_floating(z_world, name="z_world", stage="e2e")
        require_floating(z_sensor, name="z_sensor", stage="e2e")
        require_same_dtype(z_world, "z_world", z_sensor, "z_sensor", stage="e2e")
        require_same_device(z_world, "z_world", z_sensor, "z_sensor", stage="e2e")
        require_finite(z_world, name="z_world", stage="e2e")
        require_finite(z_sensor, name="z_sensor", stage="e2e")
        loss = self.eta * F.mse_loss(z_sensor, z_world)
        return require_finite_loss(loss, name="stage_consistency", stage="e2e")


def _validate_e2e_weights(
    weights: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Validate the ``lambda_1..3`` weights of the end-to-end objective."""
    if isinstance(weights, (str, bytes)) or not isinstance(weights, AbcSequence):
        raise ModelError(
            "weights must be a sequence of three non-negative finite numbers",
            stage="e2e",
            field="weights",
            value=type(weights).__name__,
        )
    if len(weights) != 3:
        raise ModelError(
            f"weights must contain three entries (lambda_1, lambda_2, lambda_3), "
            f"got {len(weights)}",
            stage="e2e",
            field="weights",
            value=tuple(weights),
        )
    values = tuple(
        require_real(weight, name=f"weights[{index}]", stage="e2e", minimum=0.0)
        for index, weight in enumerate(weights)
    )
    if sum(values) <= 0.0:
        raise ModelError(
            "weights must not all be zero",
            stage="e2e",
            field="weights",
            value=values,
        )
    return values  # type: ignore[return-value]


def end_to_end_loss(loss_s1: torch.Tensor, loss_s2: torch.Tensor,
                    loss_cons: torch.Tensor,
                    weights: Tuple[float, float, float] = (0.4, 0.4, 0.2)) -> torch.Tensor:
    """lambda_1 L_S1 + lambda_2 L_S2 + lambda_3 L_cons with the 0.4/0.4/0.2 weights."""
    w1, w2, w3 = _validate_e2e_weights(weights)
    loss_s1 = require_shape(loss_s1, name="loss_s1", stage="e2e", ndim=0, min_batch=0)
    _, loss_s2 = require_same_shape(
        loss_s1, "loss_s1", loss_s2, "loss_s2", stage="e2e", min_batch=0
    )
    _, loss_cons = require_same_shape(
        loss_s1, "loss_s1", loss_cons, "loss_cons", stage="e2e", min_batch=0
    )
    _require_aligned(
        (("loss_s1", loss_s1), ("loss_s2", loss_s2), ("loss_cons", loss_cons)),
        stage="e2e",
    )
    require_finite_loss(loss_s1, name="loss_s1", stage="e2e")
    require_finite_loss(loss_s2, name="loss_s2", stage="e2e")
    require_finite_loss(loss_cons, name="loss_cons", stage="e2e")
    total = w1 * loss_s1 + w2 * loss_s2 + w3 * loss_cons
    return require_finite_loss(total, name="end_to_end_loss", stage="e2e")
