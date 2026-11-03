"""Stage 2, Masked Sensor Transformer (Section 2.4.2; Supplementary Section S1.2, Table S23):

* token assembly::

      T_i^(t) = (+)_{n in M_i} ( W_m(x_n) + e_m + gamma(x_n^loc, y_n^loc) + tau(t_n - t_ref) )

  with ``W_m`` a modality-specific projection to ``d = 256``, ``e_m`` a
  learnable modality embedding, ``gamma`` Fourier features of the location and
  ``tau`` a sinusoidal staleness embedding; ``(+)`` concatenates
  variable-length sequences with no padding and no imputation.

* a Transformer with 6 layers, 8 heads, FFN width 1024 and dropout 0.1,
  attending over three learnable queries ``q_V``, ``q_E`` and ``q_R``;
* Gaussian state heads, then the frozen Stage 1 encoder::

      z_i = G_phi(V_hat_i, E_hat_i),  R_hat_i = H_psi(z_i),  Phi_i = z_i - z_base(s_i)

* masked-sensor pretraining with ``|M_mask| = floor(0.4 N_i)``.

Optional text metadata enters as precomputed embeddings from a frozen
language-model encoder, declared through ``text_embed_dim``.

Observations are validated before token assembly: every ``(x_n, xy_n,
age_days)`` triple must carry the declared batch size, feature width,
coordinates in ``R^2`` and finite values, and an episode must contribute at
least one observation. A text embedding must match the declared dimension and
batch size. Violations raise :class:`verdi.errors.ModelError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..config import Stage2Config
from ..errors import ModelError
from .contracts import (
    require_device,
    require_dtype,
    require_finite,
    require_floating,
    require_positive_int,
    require_real,
    require_same_device,
    require_same_dtype,
    require_same_shape,
    require_shape,
    require_tensor,
    require_unit_interval,
)

_STAGE = "stage2"


class FourierFeatures(nn.Module):
    """``gamma(x, y)``: sinusoidal features of the cell coordinates.

    ``bands`` geometric frequencies over the normalised coordinate, followed
    by a linear projection so the features can be added to the
    ``d_model``-wide modality tokens.
    """

    def __init__(self, bands: int = 8, out_dim: Optional[int] = None) -> None:
        super().__init__()
        self.bands = require_positive_int(bands, name="bands", stage=_STAGE)
        if out_dim is not None:
            out_dim = require_positive_int(out_dim, name="out_dim", stage=_STAGE)
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(self.bands, dtype=torch.float32)
        )
        self.raw_dim = 2 * 2 * self.bands
        self.proj = nn.Linear(self.raw_dim, out_dim) if out_dim is not None else None

    @property
    def out_dim(self) -> int:
        return self.proj.out_features if self.proj is not None else self.raw_dim

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        xy = require_shape(xy, name="xy", stage=_STAGE, ndim=2, shape=(None, 2))
        require_floating(xy, name="xy", stage=_STAGE)
        require_dtype(xy, name="xy", stage=_STAGE, dtype=self.frequencies.dtype)
        require_device(xy, name="xy", stage=_STAGE, device=self.frequencies.device)
        require_finite(xy, name="xy", stage=_STAGE)
        scaled = xy.unsqueeze(-1) * self.frequencies  # B x 2 x bands
        features = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).flatten(start_dim=1)
        out = self.proj(features) if self.proj is not None else features
        return require_finite(out, name="location", stage=_STAGE)


class StalenessEmbedding(nn.Module):
    """``tau(t - t_ref)``: sinusoidal embedding of the observation age.

    The time scale is a configurable half-life in days.
    """

    def __init__(self, dim: int, half_life_days: float = 5.0) -> None:
        super().__init__()
        self.dim = require_positive_int(dim, name="dim", stage=_STAGE)
        self.half_life_days = require_real(
            half_life_days, name="half_life_days", stage=_STAGE,
            minimum=0.0, exclusive_min=True,
        )
        self.proj = nn.Linear(1, self.dim)

    def forward(self, age_days: torch.Tensor) -> torch.Tensor:
        age_days = require_shape(age_days, name="age_days", stage=_STAGE, ndim=1)
        require_floating(age_days, name="age_days", stage=_STAGE)
        require_dtype(age_days, name="age_days", stage=_STAGE,
                      dtype=self.proj.weight.dtype)
        require_device(age_days, name="age_days", stage=_STAGE,
                       device=self.proj.weight.device)
        require_finite(age_days, name="age_days", stage=_STAGE)
        decayed = torch.exp(-age_days / self.half_life_days).unsqueeze(-1)
        out = torch.sin(self.proj(decayed))
        return require_finite(out, name="staleness", stage=_STAGE)


class ModalityProjection(nn.Module):
    """``W_m`` plus the learnable modality embedding ``e_m`` (per modality)."""

    def __init__(self, modality_dims: Dict[str, int], d_model: int) -> None:
        super().__init__()
        self.d_model = require_positive_int(d_model, name="d_model", stage=_STAGE)
        if not isinstance(modality_dims, Mapping) or not modality_dims:
            raise ModelError(
                "modality_dims must be a non-empty mapping of modality name to width",
                stage=_STAGE,
                field="modality_dims",
                value=type(modality_dims).__name__,
            )
        cleaned: Dict[str, int] = {}
        for name, dim in modality_dims.items():
            if not isinstance(name, str) or not name.strip():
                raise ModelError(
                    f"modality names must be non-empty strings, got {name!r}",
                    stage=_STAGE,
                    field="modality_dims",
                    value=name,
                )
            cleaned[name] = require_positive_int(
                dim, name=f"modality_dims[{name!r}]", stage=_STAGE
            )
        self.projections = nn.ModuleDict(
            {name: nn.Linear(dim, self.d_model) for name, dim in cleaned.items()}
        )
        self.embeddings = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(self.d_model)) for name in cleaned}
        )
        self.names: List[str] = list(cleaned)

    def input_dim(self, name: str) -> int:
        """Declared feature width of modality ``name``."""
        if name not in self.projections:
            raise ModelError(
                f"unknown modality {name!r}; expected one of {self.names}",
                stage=_STAGE,
                field="modality",
                value=name,
            )
        return self.projections[name].in_features

    def forward(self, name: str, x: torch.Tensor) -> torch.Tensor:
        dim = self.input_dim(name)
        label = f"observations[{name}].x"
        x = require_shape(x, name=label, stage=_STAGE, ndim=2, shape=(None, dim))
        require_floating(x, name=label, stage=_STAGE)
        require_dtype(x, name=label, stage=_STAGE, dtype=self.projections[name].weight.dtype)
        require_device(x, name=label, stage=_STAGE, device=self.projections[name].weight.device)
        require_finite(x, name=label, stage=_STAGE)
        out = self.projections[name](x) + self.embeddings[name]
        return require_finite(out, name=label, stage=_STAGE)


class Stage2(nn.Module):
    """Masked sensor transformer over heterogeneous, incomplete observations."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        d_v: int,
        d_e: int,
        text_embed_dim: Optional[int] = None,
        config: Stage2Config = Stage2Config(),
    ) -> None:
        super().__init__()
        self.config = config
        self.d_model = require_positive_int(config.d_model, name="d_model", stage=_STAGE)
        self.d_v = require_positive_int(d_v, name="d_v", stage=_STAGE)
        self.d_e = require_positive_int(d_e, name="d_e", stage=_STAGE)
        if config.query_tokens < 3:
            raise ModelError(
                "query_tokens must be at least 3 for the q_V, q_E and q_R queries, "
                f"got {config.query_tokens}",
                stage=_STAGE,
                field="query_tokens",
                value=config.query_tokens,
            )
        if self.d_model % config.heads != 0:
            raise ModelError(
                f"d_model {self.d_model} must be divisible by heads {config.heads}",
                stage=_STAGE,
                field="d_model",
                value=(self.d_model, config.heads),
            )

        self.modalities = ModalityProjection(modality_dims, self.d_model)
        self.location = FourierFeatures(config.fourier_bands, out_dim=self.d_model)
        self.staleness = StalenessEmbedding(self.d_model, config.staleness_half_life_days)

        self.token_norm = nn.LayerNorm(self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=config.heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.layers,
            enable_nested_tensor=False,
        )

        # Learnable state queries, plus the per-token decode head.
        self.queries = nn.Parameter(torch.randn(config.query_tokens, self.d_model) * 0.02)
        self.token_head = nn.Linear(self.d_model, self.d_model)

        self.v_mu = nn.Linear(self.d_model, self.d_v)
        self.v_log_var = nn.Linear(self.d_model, self.d_v)
        self.e_mu = nn.Linear(self.d_model, self.d_e)
        self.e_log_var = nn.Linear(self.d_model, self.d_e)
        self.r_head = nn.Sequential(nn.Linear(self.d_model, 1), nn.Sigmoid())

        self.text_embed_dim = (
            require_positive_int(text_embed_dim, name="text_embed_dim", stage=_STAGE)
            if text_embed_dim is not None else None
        )
        if self.text_embed_dim is not None:
            # Accepts precomputed embeddings from an external frozen encoder.
            self.text_proj = nn.Linear(self.text_embed_dim, self.d_model)

    # -- helpers -----------------------------------------------------------
    def _reference(self) -> torch.Tensor:
        """First parameter, used to check observation dtype and device."""
        return next(self.parameters())

    # -- token assembly ----------------------------------------------------
    def _observation_entries(self, observations) -> List:
        if isinstance(observations, (str, bytes)):
            raise ModelError(
                "observations must be a sequence of (modality, x, xy, age_days) entries",
                stage=_STAGE,
                field="observations",
                value=type(observations).__name__,
            )
        try:
            entries = list(observations)
        except TypeError:
            raise ModelError(
                "observations must be a sequence of (modality, x, xy, age_days) entries",
                stage=_STAGE,
                field="observations",
                value=type(observations).__name__,
            ) from None
        if not entries:
            raise ModelError(
                "observations must contain at least one (modality, x, xy, age_days) entry",
                stage=_STAGE,
                field="observations",
                value=0,
            )
        for index, entry in enumerate(entries):
            if not isinstance(entry, (tuple, list)) or len(entry) != 4:
                raise ModelError(
                    "each observation must be a (modality_name, x_n, xy_n, age_days) tuple",
                    stage=_STAGE,
                    field=f"observations[{index}]",
                    value=type(entry).__name__,
                )
            if not isinstance(entry[0], str):
                raise ModelError(
                    f"observation modality must be a string, got {type(entry[0]).__name__}",
                    stage=_STAGE,
                    field=f"observations[{index}].modality",
                )
        return entries

    def build_tokens(
        self,
        observations: Sequence[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
        batch_size: int,
    ) -> torch.Tensor:
        """Assemble ``T_i`` from per-modality observations.

        ``observations`` is a sequence of ``(modality_name, x_n, xy_n, age_days)``
        with shapes ``(B, dim)``, ``(B, 2)`` and ``(B,)``. Sequence length is
        whatever the caller supplies, so an episode with fewer available
        modalities simply produces fewer tokens; no padding is introduced.
        """
        batch_size = require_positive_int(batch_size, name="batch_size", stage=_STAGE)
        entries = self._observation_entries(observations)
        reference = self._reference()
        tokens = []
        for index, (name, x_n, xy_n, age_days) in enumerate(entries):
            dim = self.modalities.input_dim(name)
            x_n = require_shape(
                x_n, name=f"observations[{index}].x", stage=_STAGE,
                ndim=2, shape=(batch_size, dim),
            )
            xy_n = require_shape(
                xy_n, name=f"observations[{index}].xy", stage=_STAGE,
                ndim=2, shape=(batch_size, 2),
            )
            age_days = require_shape(
                age_days, name=f"observations[{index}].age_days", stage=_STAGE,
                ndim=1, shape=(batch_size,),
            )
            for suffix, tensor in (("x", x_n), ("xy", xy_n), ("age_days", age_days)):
                label = f"observations[{index}].{suffix}"
                require_floating(tensor, name=label, stage=_STAGE)
                require_dtype(tensor, name=label, stage=_STAGE, dtype=reference.dtype)
                require_device(tensor, name=label, stage=_STAGE,
                               device=reference.device)
                require_finite(tensor, name=label, stage=_STAGE)
            projected = self.modalities(name, x_n)
            tokens.append(
                projected
                + self.location(xy_n)
                + self.staleness(age_days)
            )
        stacked = torch.stack(tokens, dim=1)  # B x N x d_model
        normalized = self.token_norm(stacked)
        return require_finite(normalized, name="tokens", stage=_STAGE)

    def forward(
        self,
        observations: Sequence[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
        text_embedding: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        reference = self._reference()
        entries = self._observation_entries(observations)
        if batch_size is None:
            first = entries[0][1]
            first = require_tensor(first, name="observations[0].x", stage=_STAGE)
            if first.ndim == 0:
                raise ModelError(
                    "observations[0].x must carry a batch dimension",
                    stage=_STAGE,
                    field="observations[0].x",
                )
            batch_size = first.shape[0]
        batch_size = require_positive_int(batch_size, name="batch_size", stage=_STAGE)
        tokens = self.build_tokens(entries, batch_size)

        if text_embedding is not None:
            if self.text_embed_dim is None:
                raise ModelError(
                    "text_embedding was supplied but the model was built without "
                    "text_embed_dim; declare the embedding dimension explicitly",
                    stage=_STAGE,
                    field="text_embedding",
                )
            text_embedding = require_shape(
                text_embedding, name="text_embedding", stage=_STAGE,
                ndim=2, shape=(batch_size, self.text_embed_dim),
            )
            require_floating(text_embedding, name="text_embedding", stage=_STAGE)
            require_dtype(text_embedding, name="text_embedding", stage=_STAGE,
                          dtype=reference.dtype)
            require_device(text_embedding, name="text_embedding", stage=_STAGE,
                           device=reference.device)
            require_finite(text_embedding, name="text_embedding", stage=_STAGE)
            tokens = torch.cat([tokens, self.text_proj(text_embedding).unsqueeze(1)], dim=1)

        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)
        sequence = torch.cat([queries, tokens], dim=1)
        encoded = self.transformer(sequence)
        if not bool(torch.isfinite(encoded).all()):
            raise ModelError(
                "transformer produced non-finite activations",
                stage=_STAGE,
                field="encoded",
                value=tuple(encoded.shape),
            )

        n_queries = self.config.query_tokens
        q_v, q_e, q_r = encoded[:, 0], encoded[:, 1], encoded[:, 2]
        token_out = self.token_head(encoded[:, n_queries:])

        out = {
            "v_mu": self.v_mu(q_v),
            "v_log_var": self.v_log_var(q_v),
            "e_mu": self.e_mu(q_e),
            "e_log_var": self.e_log_var(q_e),
            "r_hat": self.r_head(q_r),
            "token_out": token_out,
            "tokens": tokens,
        }
        n_tokens = len(entries) + (1 if text_embedding is not None else 0)
        expected_shapes = {
            "v_mu": (batch_size, self.d_v),
            "v_log_var": (batch_size, self.d_v),
            "e_mu": (batch_size, self.d_e),
            "e_log_var": (batch_size, self.d_e),
            "r_hat": (batch_size, 1),
            "token_out": (batch_size, n_tokens, self.d_model),
            "tokens": (batch_size, n_tokens, self.d_model),
        }
        for key, expected in expected_shapes.items():
            require_shape(out[key], name=key, stage=_STAGE, shape=expected)
            require_finite(out[key], name=key, stage=_STAGE)
        return out

    def sample_state(self, out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw ``V_hat`` and ``E_hat`` from the Gaussian heads.

        Uses the mean when gradients are disabled, so evaluation is
        deterministic.
        """
        if not isinstance(out, Mapping):
            raise ModelError(
                "out must be the mapping returned by Stage2.forward",
                stage=_STAGE,
                field="out",
                value=type(out).__name__,
            )
        for key in ("v_mu", "v_log_var", "e_mu", "e_log_var"):
            if key not in out:
                raise ModelError(
                    f"out is missing the {key!r} head required for sampling",
                    stage=_STAGE,
                    field=key,
                )
        v_mu, v_log_var = require_same_shape(
            out["v_mu"], "v_mu", out["v_log_var"], "v_log_var", stage=_STAGE, ndim=2
        )
        e_mu, e_log_var = require_same_shape(
            out["e_mu"], "e_mu", out["e_log_var"], "e_log_var", stage=_STAGE, ndim=2
        )
        v_mu = require_shape(v_mu, name="v_mu", stage=_STAGE, shape=(None, self.d_v))
        e_mu = require_shape(e_mu, name="e_mu", stage=_STAGE, shape=(None, self.d_e))
        if v_mu.shape[0] != e_mu.shape[0]:
            raise ModelError(
                f"e_mu batch size {e_mu.shape[0]} does not match v_mu batch size {v_mu.shape[0]}",
                stage=_STAGE,
                field="e_mu",
                value=tuple(e_mu.shape),
            )
        reference = self._reference()
        for name, tensor in (
            ("v_mu", v_mu), ("v_log_var", v_log_var),
            ("e_mu", e_mu), ("e_log_var", e_log_var),
        ):
            require_floating(tensor, name=name, stage=_STAGE)
            require_dtype(tensor, name=name, stage=_STAGE, dtype=reference.dtype)
            require_device(tensor, name=name, stage=_STAGE,
                           device=reference.device)
            require_finite(tensor, name=name, stage=_STAGE)
        require_same_dtype(v_mu, "v_mu", v_log_var, "v_log_var", stage=_STAGE)
        require_same_device(v_mu, "v_mu", v_log_var, "v_log_var", stage=_STAGE)
        require_same_dtype(e_mu, "e_mu", e_log_var, "e_log_var", stage=_STAGE)
        require_same_device(e_mu, "e_mu", e_log_var, "e_log_var", stage=_STAGE)
        if not torch.is_grad_enabled():
            return v_mu, e_mu
        v = v_mu + torch.exp(0.5 * v_log_var) * torch.randn_like(v_mu)
        e = e_mu + torch.exp(0.5 * e_log_var) * torch.randn_like(e_mu)
        require_finite(v, name="v_sample", stage=_STAGE)
        require_finite(e, name="e_sample", stage=_STAGE)
        return v, e

    def sigma(self, out: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Scalar predictive uncertainty ``sigma_i``.

        The mean standard deviation of the vegetation head.
        """
        if not isinstance(out, Mapping) or "v_log_var" not in out:
            raise ModelError(
                "out must contain the 'v_log_var' head returned by Stage2.forward",
                stage=_STAGE,
                field="v_log_var",
            )
        log_var = require_shape(
            out["v_log_var"], name="v_log_var", stage=_STAGE,
            ndim=2, shape=(None, self.d_v),
        )
        reference = self._reference()
        require_floating(log_var, name="v_log_var", stage=_STAGE)
        require_dtype(log_var, name="v_log_var", stage=_STAGE,
                      dtype=reference.dtype)
        require_device(log_var, name="v_log_var", stage=_STAGE,
                       device=reference.device)
        require_finite(log_var, name="v_log_var", stage=_STAGE)
        return require_finite(
            torch.exp(0.5 * log_var).mean(dim=-1), name="sigma", stage=_STAGE
        )


def make_mask(batch: int, n_tokens: int, ratio: float = 0.4,
              generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Boolean mask with ``floor(ratio * n_tokens)`` positions set per row."""
    batch = require_positive_int(batch, name="batch", stage=_STAGE)
    n_tokens = require_positive_int(n_tokens, name="n_tokens", stage=_STAGE)
    ratio = require_unit_interval(ratio, name="ratio", stage=_STAGE)
    if generator is not None and not isinstance(generator, torch.Generator):
        raise ModelError(
            "generator must be a torch.Generator or None",
            stage=_STAGE,
            field="generator",
            value=type(generator).__name__,
        )
    n_mask = int(ratio * n_tokens)
    mask = torch.zeros(batch, n_tokens, dtype=torch.bool)
    if n_mask == 0:
        return mask
    for b in range(batch):
        idx = torch.randperm(n_tokens, generator=generator)[:n_mask]
        mask[b, idx] = True
    return mask
