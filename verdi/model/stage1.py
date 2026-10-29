"""Stage 1, Spatial World Model (Section 2.4.1; Supplementary Section S1.1, Table S23):

* dual encoders ``F_V`` and ``F_E``, ``d -> 128 -> 128`` with LayerNorm and ReLU;
* bidirectional cross-attention, 2 layers, 4 heads, ``d_model = 128``;
* ``G_phi: 256 -> 2K`` emitting ``mu`` and ``log sigma^2`` with ``K = 6``;
* a decoder ``K -> 128 -> 256 -> (d_V + d_E)``;
* ``H_psi: K -> 64 -> 32 -> 1`` with a sigmoid output.

The six latent factors are thermal stress, water stress, wind exposure, soil
quality, competition and a residual term. The resilience head ``H_psi`` is a
lightweight MLP trained jointly with the encoder.

The stage validates its inputs before the forward pass: vegetation and
environment batches must be 2-D with the declared feature widths, share a
non-empty batch dimension and contain only finite values. Latent handoffs
carry shape ``(B, 6)`` matching :data:`verdi.config.LATENT_FACTORS`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import LATENT_FACTORS, Stage1Config
from ..errors import ModelError
from .contracts import (
    require_batch,
    require_device,
    require_dtype,
    require_finite,
    require_floating,
    require_integer_tensor,
    require_positive_int,
    require_real,
    require_same_device,
    require_same_dtype,
    require_same_shape,
    require_shape,
)

_STAGE = "stage1"


def mlp(sizes, norm: bool = True, activation: bool = True) -> nn.Sequential:
    """Feed-forward stack with optional LayerNorm and ReLU on hidden layers."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        last = i == len(sizes) - 2
        if not last and norm:
            layers.append(nn.LayerNorm(sizes[i + 1]))
        if not last and activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class CrossAttention(nn.Module):
    """Bidirectional cross-attention block (2 layers, 4 heads, d_model = 128)."""

    def __init__(self, dim: int = 128, heads: int = 4, layers: int = 2,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = require_positive_int(dim, name="dim", stage=_STAGE)
        self.heads = require_positive_int(heads, name="heads", stage=_STAGE)
        self.layers = require_positive_int(layers, name="layers", stage=_STAGE)
        require_real(dropout, name="dropout", stage=_STAGE, minimum=0.0, maximum=1.0)
        if self.dim % self.heads != 0:
            raise ModelError(
                f"attn_dim {self.dim} must be divisible by attn_heads {self.heads}",
                stage=_STAGE,
                field="dim",
                value=(self.dim, self.heads),
            )
        self.v_to_e = nn.ModuleList(
            [nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
             for _ in range(layers)]
        )
        self.e_to_v = nn.ModuleList(
            [nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
             for _ in range(layers)]
        )
        self.norm_v = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.norm_e = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])

    def forward(self, h_v: torch.Tensor, h_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_v = require_shape(
            h_v, name="h_v", stage=_STAGE, ndim=3, shape=(None, None, self.dim)
        )
        h_v, h_e = require_same_shape(h_v, "h_v", h_e, "h_e", stage=_STAGE, ndim=3)
        reference = next(self.parameters())
        for name, tensor in (("h_v", h_v), ("h_e", h_e)):
            require_floating(tensor, name=name, stage=_STAGE)
            require_dtype(tensor, name=name, stage=_STAGE, dtype=reference.dtype)
            require_device(tensor, name=name, stage=_STAGE, device=reference.device)
            require_finite(tensor, name=name, stage=_STAGE)
        for i in range(len(self.v_to_e)):
            v_attended, _ = self.v_to_e[i](h_v, h_e, h_e, need_weights=False)
            h_v = self.norm_v[i](h_v + v_attended)
            e_attended, _ = self.e_to_v[i](h_e, h_v, h_v, need_weights=False)
            h_e = self.norm_e[i](h_e + e_attended)
        return h_v, h_e


class Stage1(nn.Module):
    """Coupled vegetation-environment world model."""

    def __init__(self, d_v: int, d_e: int, config: Stage1Config = Stage1Config()) -> None:
        super().__init__()
        self.config = config
        self.d_v = require_positive_int(d_v, name="d_v", stage=_STAGE)
        self.d_e = require_positive_int(d_e, name="d_e", stage=_STAGE)
        self.K = require_positive_int(config.latent_dim, name="latent_dim", stage=_STAGE)
        if self.K != len(LATENT_FACTORS):
            raise ModelError(
                f"latent_dim must match the {len(LATENT_FACTORS)} named latent "
                f"factors {LATENT_FACTORS}, got {self.K}",
                stage=_STAGE,
                field="latent_dim",
                value=self.K,
            )

        self.encoder_v = mlp([d_v, *config.hidden])
        self.encoder_e = mlp([d_e, *config.hidden])
        self.cross = CrossAttention(dim=config.attn_dim, heads=config.attn_heads,
                                    layers=config.attn_layers)
        merged = 2 * config.attn_dim
        self.to_latent = nn.Linear(merged, 2 * self.K)
        self.decoder = mlp([self.K, *config.decoder_hidden, d_v + d_e])
        self.resilience_head = nn.Sequential(
            mlp([self.K, *config.head_hidden, 1]),
            nn.Sigmoid(),
        )

    # -- helpers -----------------------------------------------------------
    def _reference(self) -> torch.Tensor:
        """First parameter, used to check input dtype and device."""
        return next(self.parameters())

    @staticmethod
    def reparameterise(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        mu, log_var = require_same_shape(
            mu, "mu", log_var, "log_var", stage=_STAGE, ndim=2
        )
        require_floating(mu, name="mu", stage=_STAGE)
        require_floating(log_var, name="log_var", stage=_STAGE)
        require_same_dtype(mu, "mu", log_var, "log_var", stage=_STAGE)
        require_same_device(mu, "mu", log_var, "log_var", stage=_STAGE)
        require_finite(mu, name="mu", stage=_STAGE)
        require_finite(log_var, name="log_var", stage=_STAGE)
        if not torch.is_grad_enabled():
            return mu
        std = torch.exp(0.5 * log_var)
        return require_finite(
            mu + std * torch.randn_like(std), name="z", stage=_STAGE
        )

    def _validate_inputs(self, v: torch.Tensor, e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v = require_shape(
            v, name="v", stage=_STAGE, ndim=2, shape=(None, self.d_v)
        )
        e = require_shape(
            e, name="e", stage=_STAGE, ndim=2, shape=(None, self.d_e)
        )
        require_batch(e, name="e", stage=_STAGE, batch_size=v.shape[0])
        reference = self._reference()
        for name, tensor in (("v", v), ("e", e)):
            require_floating(tensor, name=name, stage=_STAGE)
            require_dtype(tensor, name=name, stage=_STAGE, dtype=reference.dtype)
            require_device(tensor, name=name, stage=_STAGE, device=reference.device)
            require_finite(tensor, name=name, stage=_STAGE)
        return v, e

    def _validate_latent(self, z: torch.Tensor, *, name: str = "z") -> torch.Tensor:
        z = require_shape(
            z, name=name, stage=_STAGE, ndim=2, shape=(None, self.K)
        )
        reference = self._reference()
        require_floating(z, name=name, stage=_STAGE)
        require_dtype(z, name=name, stage=_STAGE, dtype=reference.dtype)
        require_device(z, name=name, stage=_STAGE, device=reference.device)
        return require_finite(z, name=name, stage=_STAGE)

    def encode(self, v: torch.Tensor, e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v, e = self._validate_inputs(v, e)
        h_v = self.encoder_v(v).unsqueeze(1)
        h_e = self.encoder_e(e).unsqueeze(1)
        h_v, h_e = self.cross(h_v, h_e)
        merged = torch.cat([h_v.squeeze(1), h_e.squeeze(1)], dim=-1)
        mu, log_var = self.to_latent(merged).chunk(2, dim=-1)
        mu = require_shape(
            mu, name="mu", stage=_STAGE, ndim=2, shape=(v.shape[0], self.K)
        )
        log_var = require_shape(
            log_var, name="log_var", stage=_STAGE, ndim=2, shape=(v.shape[0], self.K)
        )
        require_finite(mu, name="mu", stage=_STAGE)
        require_finite(log_var, name="log_var", stage=_STAGE)
        return mu, log_var

    def decode(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self._validate_latent(z)
        out = self.decoder(z)
        v_hat, e_hat = out[:, :self.d_v], out[:, self.d_v:]
        v_hat = require_shape(
            v_hat, name="v_hat", stage=_STAGE, ndim=2, shape=(z.shape[0], self.d_v)
        )
        e_hat = require_shape(
            e_hat, name="e_hat", stage=_STAGE, ndim=2, shape=(z.shape[0], self.d_e)
        )
        require_finite(v_hat, name="v_hat", stage=_STAGE)
        require_finite(e_hat, name="e_hat", stage=_STAGE)
        return v_hat, e_hat

    def resilience(self, z: torch.Tensor) -> torch.Tensor:
        z = self._validate_latent(z)
        r_hat = self.resilience_head(z)
        if not bool(torch.isfinite(r_hat).all()):
            raise ModelError(
                "resilience head produced non-finite values",
                stage=_STAGE,
                field="r_hat",
                value=tuple(r_hat.shape),
            )
        return r_hat

    def forward(self, v: torch.Tensor, e: torch.Tensor,
                sample: bool = True) -> Dict[str, torch.Tensor]:
        if not isinstance(sample, bool):
            raise ModelError(
                f"sample must be True or False, got {sample!r} ({type(sample).__name__})",
                stage=_STAGE,
                field="sample",
            )
        v, e = self._validate_inputs(v, e)
        mu, log_var = self.encode(v, e)
        z = self.reparameterise(mu, log_var) if sample else mu
        v_hat, e_hat = self.decode(z)
        return {
            "mu": mu,
            "log_var": log_var,
            "z": z,
            "v_hat": v_hat,
            "e_hat": e_hat,
            "r_hat": self.resilience(z),
        }

    def latent_dict(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Named latent factors, for reporting and the typology step."""
        z = self._validate_latent(z)
        return {name: z[:, i] for i, name in enumerate(LATENT_FACTORS)}

    def z_base(self, z: torch.Tensor, r_hat: torch.Tensor, species: torch.Tensor,
               tau: float = 0.5) -> torch.Tensor:
        """Per-species baseline ``z_base(s) = E[z | H_psi(z) > tau, species = s]`` over the batch."""
        z = self._validate_latent(z)
        batch_size = z.shape[0]
        r_hat = require_shape(r_hat, name="r_hat", stage=_STAGE, min_batch=1)
        if tuple(r_hat.shape) not in ((batch_size,), (batch_size, 1)):
            raise ModelError(
                f"r_hat must have shape ({batch_size},) or ({batch_size}, 1), "
                f"got {tuple(r_hat.shape)}",
                stage=_STAGE,
                field="r_hat",
                value=tuple(r_hat.shape),
            )
        require_floating(r_hat, name="r_hat", stage=_STAGE)
        require_same_dtype(z, "z", r_hat, "r_hat", stage=_STAGE)
        require_same_device(z, "z", r_hat, "r_hat", stage=_STAGE)
        require_finite(r_hat, name="r_hat", stage=_STAGE)
        species = require_integer_tensor(
            species, name="species", stage=_STAGE, ndim=1, min_batch=1
        )
        require_batch(species, name="species", stage=_STAGE, batch_size=batch_size)
        require_same_device(z, "z", species, "species", stage=_STAGE)
        tau = require_real(tau, name="tau", stage=_STAGE, minimum=0.0, maximum=1.0)

        scores = r_hat.reshape(-1)
        out = torch.zeros_like(z)
        for s in torch.unique(species):
            mask = (species == s) & (scores > tau)
            if mask.any():
                out[species == s] = z[mask].mean(dim=0, keepdim=True)
            else:
                out[species == s] = z[species == s].mean(dim=0, keepdim=True)
        return require_finite(out, name="z_base", stage=_STAGE)
