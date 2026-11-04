"""Stage 3, diagnostic reasoning: factor attribution, typology, prompt building.

Section 2.4.3 and Supplementary Section S1.3 (Table S23):

* attribution ``Phi_i = z_i - z_base(s_i)``;
* a Gaussian-mixture typology over ``Phi_i`` for units below a vulnerability
  threshold;
* a three-level prompt cascade::

      Prompt_l = Evidence(D_c) (+) History(r_<l) (+) Instruction_l

  with the cluster context ``D_c``.

The module returns the prompts. The language model (LLaMA-3-8B with LoRA,
r = 16, alpha = 32, 4-bit quantization) is configured in ``Stage3Config``.

Attribution vectors must be 2-D with one column per latent factor; a fitted
:class:`Typology` validates its mixture weights (strictly positive), component
means and covariances on construction; :func:`compile_context` checks that
every per-unit vector carries the same non-empty unit count before indexing.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..config import COVARIANCE_TYPES, LATENT_FACTORS, Stage3Config
from ..errors import ModelError
from .contracts import (
    require_finite,
    require_floating,
    require_positive_int,
    require_real,
    require_same_device,
    require_same_dtype,
    require_shape,
)

_STAGE = "stage3"


def _as_numpy(value, *, name: str, dtype=None) -> np.ndarray:
    try:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ModelError(
            f"{name} could not be converted to a numeric array: {exc}",
            stage=_STAGE,
            field=name,
            value=type(value).__name__,
        ) from exc


def _require_cluster(value: object, n_components: int, *, field_name: str = "cluster") -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ModelError(
            f"{field_name} must be an integer index, got {value!r} "
            f"({type(value).__name__})",
            stage=_STAGE,
            field=field_name,
        )
    index = int(value)
    if not 0 <= index < n_components:
        raise ModelError(
            f"{field_name} must lie in [0, {n_components}), got {index}",
            stage=_STAGE,
            field=field_name,
            value=index,
        )
    return index


def factor_attribution(z: torch.Tensor, z_base: torch.Tensor) -> torch.Tensor:
    """Factor attribution ``Phi_i = z_i - z_base(s_i)``."""
    z, z_base = require_same_shape(
        z, "z", z_base, "z_base", stage=_STAGE, ndim=2
    )
    require_floating(z, name="z", stage=_STAGE)
    require_floating(z_base, name="z_base", stage=_STAGE)
    require_same_dtype(z, "z", z_base, "z_base", stage=_STAGE)
    require_same_device(z, "z", z_base, "z_base", stage=_STAGE)
    if z.shape[1] != len(LATENT_FACTORS):
        raise ModelError(
            f"attribution vectors must have one column per latent factor "
            f"({len(LATENT_FACTORS)}), got {z.shape[1]}",
            stage=_STAGE,
            field="z",
            value=tuple(z.shape),
        )
    require_finite(z, name="z", stage=_STAGE)
    require_finite(z_base, name="z_base", stage=_STAGE)
    phi = z - z_base
    require_finite(phi, name="phi", stage=_STAGE)
    return phi


def vulnerable_units(r_hat: torch.Tensor, tau_vuln: float = 0.4) -> torch.Tensor:
    """Indices of units below the vulnerability threshold ``tau_vuln``."""
    r_hat = require_shape(r_hat, name="r_hat", stage=_STAGE, min_batch=1)
    if r_hat.ndim not in (1, 2) or (r_hat.ndim == 2 and r_hat.shape[1] != 1):
        raise ModelError(
            f"r_hat must have shape (N,) or (N, 1), got {tuple(r_hat.shape)}",
            stage=_STAGE,
            field="r_hat",
            value=tuple(r_hat.shape),
        )
    require_floating(r_hat, name="r_hat", stage=_STAGE)
    require_finite(r_hat, name="r_hat", stage=_STAGE)
    tau_vuln = require_real(
        tau_vuln, name="tau_vuln", stage=_STAGE, minimum=0.0, maximum=1.0
    )
    return torch.nonzero(r_hat.reshape(-1) < tau_vuln, as_tuple=False).squeeze(-1)


@dataclass
class Typology:
    """A fitted Gaussian mixture over the attribution vectors."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    n_components: int
    covariance_type: str

    def __post_init__(self) -> None:
        n_components = require_positive_int(
            self.n_components, name="n_components", stage=_STAGE
        )
        if self.covariance_type not in COVARIANCE_TYPES:
            raise ModelError(
                f"covariance_type must be one of {COVARIANCE_TYPES}, "
                f"got {self.covariance_type!r}",
                stage=_STAGE,
                field="covariance_type",
                value=self.covariance_type,
            )
        weights = _as_numpy(self.weights, name="weights", dtype=float)
        if weights.ndim != 1 or weights.size != n_components:
            raise ModelError(
                f"weights must have shape ({n_components},), got {weights.shape}",
                stage=_STAGE,
                field="weights",
                value=tuple(weights.shape),
            )
        if not np.all(np.isfinite(weights)):
            raise ModelError(
                "component weights must be finite",
                stage=_STAGE,
                field="weights",
            )
        if np.any(weights <= 0.0):
            raise ModelError(
                "component weights must be strictly positive",
                stage=_STAGE,
                field="weights",
                value=weights.tolist(),
            )
        if not np.isclose(float(weights.sum()), 1.0, atol=1e-6, rtol=1e-6):
            raise ModelError(
                f"component weights must sum to 1, got {float(weights.sum()):g}",
                stage=_STAGE,
                field="weights",
                value=weights.tolist(),
            )
        means = _as_numpy(self.means, name="means", dtype=float)
        if means.ndim != 2 or means.shape[0] != n_components or means.shape[1] == 0:
            raise ModelError(
                f"means must have shape ({n_components}, d) with d >= 1, "
                f"got {means.shape}",
                stage=_STAGE,
                field="means",
                value=tuple(means.shape),
            )
        if not np.all(np.isfinite(means)):
            raise ModelError("component means must be finite", stage=_STAGE, field="means")
        dim = means.shape[1]
        covariances = _as_numpy(self.covariances, name="covariances", dtype=float)
        expected = {
            "full": (n_components, dim, dim),
            "tied": (dim, dim),
            "diag": (n_components, dim),
            "spherical": (n_components,),
        }[self.covariance_type]
        if covariances.shape != expected:
            raise ModelError(
                f"covariances for covariance_type={self.covariance_type!r} must "
                f"have shape {expected}, got {covariances.shape}",
                stage=_STAGE,
                field="covariances",
                value=tuple(covariances.shape),
            )
        if not np.all(np.isfinite(covariances)):
            raise ModelError(
                "component covariances must be finite",
                stage=_STAGE,
                field="covariances",
            )
        self.weights = weights
        self.means = means
        self.covariances = covariances
        self.n_components = n_components

    @property
    def dim(self) -> int:
        """Dimension of the attribution vectors."""
        return int(self.means.shape[1])

    def component_covariance(self, cluster: int) -> np.ndarray:
        """Full covariance matrix of one component, expanded for every type."""
        cluster = _require_cluster(cluster, self.n_components)
        dim = self.dim
        if self.covariance_type == "full":
            return self.covariances[cluster]
        if self.covariance_type == "tied":
            return self.covariances
        if self.covariance_type == "diag":
            return np.diag(self.covariances[cluster])
        return self.covariances[cluster] * np.eye(dim)

    def density(self, phi: np.ndarray) -> np.ndarray:
        """Per-component weighted density, shape ``(n_units, n_components)``."""
        from scipy.stats import multivariate_normal

        values = _as_numpy(phi, name="phi", dtype=float)
        if values.ndim != 2 or values.shape[1] != self.dim:
            raise ModelError(
                f"phi must have shape (n_units, {self.dim}), got {values.shape}",
                stage=_STAGE,
                field="phi",
                value=tuple(values.shape),
            )
        if values.shape[0] == 0:
            raise ModelError(
                "phi must contain at least one unit",
                stage=_STAGE,
                field="phi",
                value=tuple(values.shape),
            )
        if not np.all(np.isfinite(values)):
            raise ModelError(
                "phi contains NaN or infinite values",
                stage=_STAGE,
                field="phi",
                value=tuple(values.shape),
            )
        scores = []
        for c in range(self.n_components):
            covariance = self.component_covariance(c)
            scores.append(
                self.weights[c]
                * multivariate_normal.pdf(values, mean=self.means[c], cov=covariance)
            )
        return np.stack(scores, axis=-1)

    def assign(self, phi: np.ndarray) -> np.ndarray:
        """Hard cluster assignment by the component with the highest density."""
        return np.argmax(self.density(phi), axis=-1)

    def extent(self, labels: np.ndarray,
               coordinates: Optional[np.ndarray] = None) -> Dict[int, Dict[str, float]]:
        """``extent(c)`` of the context ``D_c``.

        Reported as the number of units per cluster and, when coordinates are
        supplied, the larger side of the bounding box in metres.
        """
        labels = _as_numpy(labels, name="labels")
        if labels.ndim != 1 or labels.size == 0:
            raise ModelError(
                f"labels must be a non-empty 1-D array, got shape {labels.shape}",
                stage=_STAGE,
                field="labels",
                value=tuple(labels.shape),
            )
        if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
            raise ModelError(
                f"labels must be integer cluster ids, got dtype {labels.dtype}",
                stage=_STAGE,
                field="labels",
                value=str(labels.dtype),
            )
        low, high = int(labels.min()), int(labels.max())
        if low < 0 or high >= self.n_components:
            raise ModelError(
                f"labels must lie in [0, {self.n_components}), got range "
                f"[{low}, {high}]",
                stage=_STAGE,
                field="labels",
                value=(low, high),
            )
        xy = None
        if coordinates is not None:
            xy = _as_numpy(coordinates, name="coordinates", dtype=float)
            if xy.ndim != 2 or xy.shape != (labels.size, 2):
                raise ModelError(
                    f"coordinates must have shape ({labels.size}, 2), got {xy.shape}",
                    stage=_STAGE,
                    field="coordinates",
                    value=tuple(xy.shape),
                )
            if not np.all(np.isfinite(xy)):
                raise ModelError(
                    "coordinates contain NaN or infinite values",
                    stage=_STAGE,
                    field="coordinates",
                )
        out: Dict[int, Dict[str, float]] = {}
        for c in range(self.n_components):
            mask = labels == c
            entry = {"n_units": float(mask.sum())}
            if xy is not None and mask.any():
                entry["extent_m"] = float(max(np.ptp(xy[mask, 0]), np.ptp(xy[mask, 1])))
            out[c] = entry
        return out


def fit_typology(phi, config: Stage3Config = Stage3Config(), seed: int = 0) -> Typology:
    """Fit the GMM typology.

    ``n_clusters = 0`` selects the number of components by BIC over
    ``range(2, 10)``.
    """
    from sklearn.mixture import GaussianMixture

    values = _as_numpy(phi, name="phi", dtype=float)
    if values.ndim != 2:
        raise ModelError(
            f"phi must be a 2-D array of attribution vectors, got shape {values.shape}",
            stage=_STAGE,
            field="phi",
            value=tuple(values.shape),
        )
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ModelError(
            "phi must contain at least one unit and one factor",
            stage=_STAGE,
            field="phi",
            value=tuple(values.shape),
        )
    if not np.all(np.isfinite(values)):
        raise ModelError(
            "phi contains NaN or infinite values",
            stage=_STAGE,
            field="phi",
            value=tuple(values.shape),
        )
    if config.covariance_type not in COVARIANCE_TYPES:
        raise ModelError(
            f"covariance_type must be one of {COVARIANCE_TYPES}, "
            f"got {config.covariance_type!r}",
            stage=_STAGE,
            field="covariance_type",
            value=config.covariance_type,
        )
    n_units = values.shape[0]
    n_components = require_positive_int(
        config.n_clusters, name="n_clusters", stage=_STAGE, minimum=0
    )
    seed = require_positive_int(seed, name="seed", stage=_STAGE, minimum=0)

    try:
        if n_components == 0:
            if n_units <= 2:
                raise ModelError(
                    f"not enough units ({n_units}) to fit a typology; need at least 3",
                    stage=_STAGE,
                    field="phi",
                    value=n_units,
                )
            best, best_bic = None, np.inf
            for k in range(2, min(10, n_units)):
                model = GaussianMixture(
                    n_components=k,
                    covariance_type=config.covariance_type,
                    random_state=seed,
                ).fit(values)
                bic = model.bic(values)
                if bic < best_bic:
                    best, best_bic = model, bic
            if best is None:
                raise ModelError(
                    "not enough units to fit a typology",
                    stage=_STAGE,
                    field="phi",
                    value=n_units,
                )
            model = best
        else:
            if n_components > n_units:
                raise ModelError(
                    f"n_clusters ({n_components}) cannot exceed the number of "
                    f"units ({n_units})",
                    stage=_STAGE,
                    field="n_clusters",
                    value=n_components,
                )
            model = GaussianMixture(
                n_components=n_components,
                covariance_type=config.covariance_type,
                random_state=seed,
            ).fit(values)
    except ModelError:
        raise
    except ValueError as exc:
        raise ModelError(
            f"failed to fit the Gaussian-mixture typology: {exc}",
            stage=_STAGE,
            field="phi",
            value=tuple(values.shape),
        ) from exc

    return Typology(
        weights=model.weights_,
        means=model.means_,
        covariances=model.covariances_,
        n_components=model.n_components,
        covariance_type=config.covariance_type,
    )


@dataclass
class ClusterContext:
    """Context ``D_c`` for one cluster."""
    cluster: int
    weight: float
    mean: Sequence[float]
    covariance: Sequence[Sequence[float]]
    extent: Dict[str, float]
    units: List[Dict[str, float]] = field(default_factory=list)


def _vector(value, *, name: str, n_units: int) -> np.ndarray:
    array = _as_numpy(value, name=name, dtype=float)
    if array.ndim == 0 or array.ndim > 2 or (array.ndim == 2 and array.shape[1] != 1):
        raise ModelError(
            f"{name} must be a 1-D vector of length {n_units}, got shape {array.shape}",
            stage=_STAGE,
            field=name,
            value=tuple(array.shape),
        )
    flat = array.reshape(-1)
    if flat.size != n_units:
        raise ModelError(
            f"{name} has length {flat.size}, expected {n_units} units",
            stage=_STAGE,
            field=name,
            value=tuple(array.shape),
        )
    if not np.all(np.isfinite(flat)):
        raise ModelError(
            f"{name} contains NaN or infinite values",
            stage=_STAGE,
            field=name,
            value=tuple(array.shape),
        )
    return flat


def _matrix(value, *, name: str, n_units: int) -> np.ndarray:
    array = _as_numpy(value, name=name, dtype=float)
    if array.ndim != 2 or array.shape[0] != n_units or array.shape[1] == 0:
        raise ModelError(
            f"{name} must have shape ({n_units}, d) with d >= 1, got {array.shape}",
            stage=_STAGE,
            field=name,
            value=tuple(array.shape),
        )
    if not np.all(np.isfinite(array)):
        raise ModelError(
            f"{name} contains NaN or infinite values",
            stage=_STAGE,
            field=name,
            value=tuple(array.shape),
        )
    return array


def compile_context(
    typology: Typology,
    cluster: int,
    phi,
    r_hat,
    sigma,
    species: Sequence[str],
    v,
    e,
    coordinates: Optional[np.ndarray] = None,
    max_units: int = 20,
) -> ClusterContext:
    """Assemble ``D_c = {mu_c, Sigma_c, pi_c, extent(c), {R_i, Phi_i, sigma_i, s_i, V_i, E_i}}``.

    ``max_units`` caps the per-unit listing so a prompt stays a reasonable
    size; the units kept are the most vulnerable in the cluster.
    """
    if not isinstance(typology, Typology):
        raise ModelError(
            "typology must be a Typology instance",
            stage=_STAGE,
            field="typology",
            value=type(typology).__name__,
        )
    cluster = _require_cluster(cluster, typology.n_components)
    max_units = require_positive_int(max_units, name="max_units", stage=_STAGE)

    phi_np = _as_numpy(phi, name="phi", dtype=float)
    if phi_np.ndim != 2 or phi_np.shape[1] != typology.dim:
        raise ModelError(
            f"phi must have shape (n_units, {typology.dim}), got {phi_np.shape}",
            stage=_STAGE,
            field="phi",
            value=tuple(phi_np.shape),
        )
    n_units = phi_np.shape[0]
    if n_units == 0:
        raise ModelError(
            "phi must contain at least one unit",
            stage=_STAGE,
            field="phi",
            value=tuple(phi_np.shape),
        )
    if not np.all(np.isfinite(phi_np)):
        raise ModelError(
            "phi contains NaN or infinite values",
            stage=_STAGE,
            field="phi",
            value=tuple(phi_np.shape),
        )

    r_np = _vector(r_hat, name="r_hat", n_units=n_units)
    sigma_np = _vector(sigma, name="sigma", n_units=n_units)
    v_np = _matrix(v, name="v", n_units=n_units)
    e_np = _matrix(e, name="e", n_units=n_units)
    if isinstance(species, (str, bytes)):
        raise ModelError(
            "species must be a sequence of species names, one per unit",
            stage=_STAGE,
            field="species",
            value=type(species).__name__,
        )
    try:
        species_list = list(species)
    except TypeError:
        raise ModelError(
            "species must be a sequence of species names, one per unit",
            stage=_STAGE,
            field="species",
            value=type(species).__name__,
        ) from None
    if len(species_list) != n_units:
        raise ModelError(
            f"species has {len(species_list)} entries, expected {n_units} units",
            stage=_STAGE,
            field="species",
            value=len(species_list),
        )
    for position, name in enumerate(species_list):
        if not isinstance(name, str) or not name.strip():
            raise ModelError(
                f"species[{position}] must be a non-empty species name, got {name!r}",
                stage=_STAGE,
                field=f"species[{position}]",
                value=name,
            )

    xy = None
    if coordinates is not None:
        xy = _as_numpy(coordinates, name="coordinates", dtype=float)
        if xy.ndim != 2 or xy.shape != (n_units, 2):
            raise ModelError(
                f"coordinates must have shape ({n_units}, 2), got {xy.shape}",
                stage=_STAGE,
                field="coordinates",
                value=tuple(xy.shape),
            )
        if not np.all(np.isfinite(xy)):
            raise ModelError(
                "coordinates contain NaN or infinite values",
                stage=_STAGE,
                field="coordinates",
            )

    labels = typology.assign(phi_np)
    idx = np.flatnonzero(labels == cluster)
    if idx.size:
        idx = idx[np.argsort(r_np[idx])][:max_units]

    units = [
        {
            "index": int(i),
            "R": float(r_np[i]),
            "sigma": float(sigma_np[i]),
            "species": species_list[int(i)],
            "phi": phi_np[i].tolist(),
            "V": v_np[i].tolist(),
            "E": e_np[i].tolist(),
        }
        for i in idx
    ]
    extent = typology.extent(labels, xy)[cluster]
    return ClusterContext(
        cluster=cluster,
        weight=float(typology.weights[cluster]),
        mean=np.asarray(typology.means[cluster]).tolist(),
        covariance=typology.component_covariance(cluster).tolist(),
        extent=extent,
        units=units,
    )


LEVEL_TASKS: Dict[int, str] = {
    1: "Explain the dominant stress factors for this cluster, conditional on the evidence above.",
    2: "Synthesise the spatial pattern of the cluster across the units listed above.",
    3: "Propose a management action for this cluster and state what would need to be verified first.",
}
#: Instructions for levels r1 (explanation), r2 (synthesis) and r3
#: (management suggestion).


def build_prompt(context: ClusterContext, level: int,
                 history: Optional[Sequence[str]] = None) -> str:
    """``Prompt_l = Evidence(D_c) (+) History(r_<l) (+) Instruction_l``.

    The output is a plain string so it can be inspected, logged, or handed to
    any model; nothing here calls one.
    """
    if not isinstance(context, ClusterContext):
        raise ModelError(
            "context must be a ClusterContext produced by compile_context",
            stage=_STAGE,
            field="context",
            value=type(context).__name__,
        )
    cluster = require_positive_int(
        context.cluster, name="context.cluster", stage=_STAGE, minimum=0
    )
    level = require_positive_int(level, name="level", stage=_STAGE)
    if level not in LEVEL_TASKS:
        raise ModelError(
            f"level must be one of {sorted(LEVEL_TASKS)}, got {level}",
            stage=_STAGE,
            field="level",
            value=level,
        )
    weight = require_real(
        context.weight, name="context.weight", stage=_STAGE, minimum=0.0, maximum=1.0
    )
    mean = _as_numpy(context.mean, name="context.mean", dtype=float).reshape(-1)
    if mean.size != len(LATENT_FACTORS):
        raise ModelError(
            f"context.mean must have {len(LATENT_FACTORS)} entries, got {mean.size}",
            stage=_STAGE,
            field="context.mean",
            value=mean.size,
        )
    if not np.all(np.isfinite(mean)):
        raise ModelError(
            "context.mean contains NaN or infinite values",
            stage=_STAGE,
            field="context.mean",
        )

    factor_names = ", ".join(LATENT_FACTORS)
    lines = [
        f"Cluster {cluster} (weight {weight:.2f}); extent {context.extent}.",
        f"Attribution mean over the {len(LATENT_FACTORS)} factors [{factor_names}]: "
        + ", ".join(f"{value:+.2f}" for value in mean),
    ]
    for unit in context.units:
        if not isinstance(unit, dict):
            raise ModelError(
                "each context unit must be a mapping with R, sigma, species and phi",
                stage=_STAGE,
                field="context.units",
                value=type(unit).__name__,
            )
        for key in ("index", "R", "sigma", "species", "phi"):
            if key not in unit:
                raise ModelError(
                    f"context unit is missing the {key!r} entry",
                    stage=_STAGE,
                    field=f"context.units[{key}]",
                )
        index = require_positive_int(
            unit["index"], name="unit.index", stage=_STAGE, minimum=0
        )
        unit_r = require_real(unit["R"], name="unit.R", stage=_STAGE)
        unit_sigma = require_real(
            unit["sigma"], name="unit.sigma", stage=_STAGE, minimum=0.0
        )
        if not isinstance(unit["species"], str) or not unit["species"].strip():
            raise ModelError(
                "unit.species must be a non-empty species name",
                stage=_STAGE,
                field="context.units.species",
                value=unit["species"],
            )
        if isinstance(unit["phi"], (str, bytes)):
            raise ModelError(
                "unit.phi must be a sequence of attribution values",
                stage=_STAGE,
                field="context.units.phi",
                value=type(unit["phi"]).__name__,
            )
        try:
            unit_phi = list(unit["phi"])
        except TypeError:
            raise ModelError(
                "unit.phi must be a sequence of attribution values",
                stage=_STAGE,
                field="context.units.phi",
                value=type(unit["phi"]).__name__,
            ) from None
        if len(unit_phi) != len(LATENT_FACTORS):
            raise ModelError(
                f"unit {index} must carry {len(LATENT_FACTORS)} "
                f"attribution values, got {len(unit_phi)}",
                stage=_STAGE,
                field="context.units.phi",
                value=len(unit_phi),
            )
        phi_values = [
            require_real(value, name=f"unit[{index}].phi", stage=_STAGE)
            for value in unit_phi
        ]
        lines.append(
            f"- unit {index}: R={unit_r:.2f}, sigma={unit_sigma:.2f}, "
            f"species={unit['species']}, attribution="
            + ", ".join(f"{value:+.2f}" for value in phi_values)
        )

    parts = ["Evidence:\n" + "\n".join(lines)]
    if history is not None:
        if isinstance(history, (str, bytes)):
            raise ModelError(
                "history must be a sequence of prior reasoning strings",
                stage=_STAGE,
                field="history",
                value=type(history).__name__,
            )
        try:
            history_lines = list(history)
        except TypeError:
            raise ModelError(
                "history must be a sequence of prior reasoning strings",
                stage=_STAGE,
                field="history",
                value=type(history).__name__,
            ) from None
        for position, entry in enumerate(history_lines):
            if not isinstance(entry, str):
                raise ModelError(
                    f"history[{position}] must be a string, got {type(entry).__name__}",
                    stage=_STAGE,
                    field=f"history[{position}]",
                    value=type(entry).__name__,
                )
        if history_lines:
            parts.append("Prior reasoning:\n" + "\n".join(history_lines))
    parts.append("Task:\n" + LEVEL_TASKS[level])
    parts.append(
        "Report associations supported by the evidence above. These are "
        "decision-support suggestions, not causal diagnoses or validated "
        "interventions."
    )
    return "\n\n".join(parts)


def reasoning_cascade(context: ClusterContext, levels: int = 3) -> List[Dict[str, str]]:
    """Build the r1..r3 prompts, passing earlier outputs as history.

    Returns ``{"level", "prompt"}`` records. The responses themselves are
    produced by the language model outside this function.
    """
    levels = require_positive_int(levels, name="levels", stage=_STAGE)
    if levels > max(LEVEL_TASKS):
        raise ModelError(
            f"levels must lie in [1, {max(LEVEL_TASKS)}], got {levels}",
            stage=_STAGE,
            field="levels",
            value=levels,
        )
    out: List[Dict[str, str]] = []
    history: List[str] = []
    for level in range(1, levels + 1):
        out.append({"level": str(level), "prompt": build_prompt(context, level,
                                                               history=history or None)})
        history.append(f"(r{level} response omitted: no model is called here)")
    return out
