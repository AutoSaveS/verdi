# Model

`verdi/model/` implements the three stages of Section 2.4 and Supplementary
Sections S1 and S8. Trained weights and the fine-tuned Stage 3 language model
are not included; Stage 3 returns the diagnostic prompts. Section defaults live
in `Stage1Config`, `Stage2Config`, `Stage3Config`, `TrainingConfig` and
`MetricsConfig` in `verdi/config.py`.

Every stage and loss term validates its inputs before computing and raises
`verdi.errors.ModelError` (a `ValueError`) naming the `stage`, the `field` and
the observed shape or value. The shared guards live in
`verdi/model/contracts.py`:

| Helper | Rejects |
|---|---|
| `require_tensor` | Anything that is not a `torch.Tensor` |
| `require_shape` | Wrong rank or wrong extent on a named dimension |
| `require_same_shape` | Tensors that must match element-wise but do not |
| `require_dtype` | A tensor of the wrong dtype, or a non-floating tensor when `floating=True` |
| `require_floating` | Integer, boolean or complex tensors where arithmetic expects floats |
| `require_device` | A tensor on a different device from the model parameter or reference |
| `require_same_dtype` | Two tensors that must share one dtype but do not |
| `require_same_device` | Two tensors that must share one device but do not |
| `require_batch` | Empty batches and mismatched batch dimensions |
| `require_finite` | `NaN`, infinite or `meta` tensors with no values |
| `require_finite_loss` | A non-floating or non-finite loss; the error names the term |
| `require_positive_int` | Non-integers, booleans, zero and negatives |
| `require_real` | Non-numeric, non-finite or out-of-range scalars |
| `require_unit_interval` | Values outside `[0, 1]` |
| `require_integer_tensor` | Floating, boolean or out-of-range index tensors |

Dtype and device checks run before any arithmetic or finiteness scan, so a
mixed-precision handoff (`float64` target with a `float32` head, an integer
batch, a CPU batch fed to a model parameterised with another device) raises
`ModelError` naming the offending field instead of a backend broadcast error.
Floating stage inputs and loss terms must match the model's parameter dtype and
device (or one another when no model is involved); index tensors and masks must
live on the same device as the tensor they index.

`ModelError.from_problems(problems, header=..., stage=...)` aggregates a
multi-issue validation pass into one error, like `ConfigError` and `DataError`.
Every failure carries the stable code `VERDI_MODEL_ERROR`, and `to_dict()`
returns a JSON-friendly record with the stage, field, value and problem list.

## Stage 1 - Spatial World Model

| Element | Setting (`Stage1Config`) |
|---|---|
| Vegetation encoder | `d_V -> 128 -> 128`, LayerNorm, ReLU (`hidden`) |
| Environment encoder | `d_E -> 128 -> 128` |
| Cross-attention | bidirectional, `attn_layers = 2`, `attn_heads = 4`, `attn_dim = 128` |
| Latent | `G_phi: 256 -> 2K`, `latent_dim = K = 6` |
| Factors | `LATENT_FACTORS`: thermal, water, wind, soil, competition, residual |
| Decoder | `K -> 128 -> 256 -> (d_V + d_E)` (`decoder_hidden`) |
| Resilience head | `H_psi: K -> 64 -> 32 -> 1`, sigmoid (`head_hidden`) |

Loss: dual reconstruction + disentanglement (marginal KL, total correlation,
weak supervision) + resilience prediction, with `beta` annealed 1 to 4
(`beta_start`, `beta_end`) and `lambda_tc = 1`, `lambda_align = 0.5`.

`lambda_resilience` defaults to 1.0. The weak-supervision term uses pairs that
differ in one factor; `verdi.model.losses.weak_supervision_align` takes them as
explicit index pairs `(pairs_i, pairs_j)`.

```python
from verdi.model import Stage1, StageOneLoss

model = Stage1(d_v=12, d_e=14)                 # config: Stage1Config()
mu, log_var = model.encode(v, e)
z = model.reparameterise(mu, log_var)          # (B, 6)
out = model(v, e)                              # dict of reconstructions and r_hat
loss, terms = StageOneLoss()(v, v_hat, e, e_hat, mu, log_var, z,
                             r_star=r_star, r_hat=r_hat, pairs=(i, j))
```

## Stage 2 - Masked Sensor Transformer

| Element | Setting (`Stage2Config`) |
|---|---|
| Token | `W_m(x_n) + e_m + gamma(location) + tau(age)` |
| Projection | modality-specific linear to `d = d_model = 256` |
| Position | Fourier features of the cell coordinates (`fourier_bands = 8`) |
| Staleness | sinusoidal embedding of the observation age (`staleness_half_life_days = 5.0`) |
| Sequence | variable length, concatenated without padding |
| Transformer | `layers = 6`, `heads = 8`, `ffn_dim = 1024`, `dropout = 0.1` |
| Queries | `query_tokens = 3` learnable tokens `q_V`, `q_E`, `q_R` |
| State heads | Gaussian `V`, `E`; scalar `R` |
| Masking | `floor(mask_ratio * N_i)` tokens per episode for MSM pretraining (`mask_ratio = 0.4`) |

Fourier band count and staleness half-life are configured in `Stage2Config`.
Text metadata from a frozen language-model encoder enters as precomputed
embeddings through `text_embed_dim`.

`use_gaussian_nll` (default on) trains `sigma` with the negative
log-likelihood of `V_hat ~ N(mu_V, sigma_V)`; `sample_state` draws a state from
the Gaussian heads and `sigma` returns the predicted standard deviations.

```python
from verdi.model import Stage2, StageTwoLoss, make_mask

model = Stage2(modality_dims={"m1": 10, "m4": 8, "m6": 6}, d_v=12, d_e=14,
               text_embed_dim=768)
out = model([(x_n, xy_n, age_days) for ...])   # one (x_n, xy_n, age_days) per modality
mask = make_mask(batch=B, n_tokens=N, ratio=0.4, generator=torch.Generator())
loss, terms = StageTwoLoss()(v, v_mu, v_log_var, e, e_mu, e_log_var,
                             z_gt=z_gt, z_sens=z_sens, r_star=r_star, r_hat=r_hat)
```

## Stage 3 - diagnostic reasoning

* `Phi_i = z_i - z_base(s_i)`, with `z_base` the species mean of units above
  the healthy-baseline threshold (`tau_baseline = 0.5`).
* A Gaussian mixture over `Phi_i` for units below the vulnerability threshold
  (`tau_vuln = 0.4`), fitted with scikit-learn; the number of components
  defaults to a BIC search (`n_clusters = 0`).
* A three-level prompt cascade (`reasoning_levels = 3`): evidence (cluster
  mean, extent, per-unit attributions, uncertainties), prior reasoning,
  instruction. `LEVEL_TASKS` holds the instruction wording for levels 1-3
  (explanation, synthesis, management suggestion).

```python
from verdi.model import (factor_attribution, vulnerable_units, fit_typology,
                         compile_context, build_prompt, reasoning_cascade)

phi = factor_attribution(z, z_base)                  # (N, 6)
mask = vulnerable_units(r_hat, tau_vuln=0.4)         # boolean (N,)
typology = fit_typology(phi[mask], Stage3Config())   # BIC-selected mixture
context = compile_context(typology, phi, ...)        # per-cluster evidence
prompt = build_prompt(context, level=1)              # one prompt string
cascade = reasoning_cascade(context, levels=3)       # r1, r2, r3
```

Both thresholds, the covariance type (`COVARIANCE_TYPES = ("full", "tied",
"diag", "spherical")`) and the instruction wording are arguments with stated
defaults. The fine-tuning configuration (LLaMA-3-8B, LoRA rank 16, alpha 32,
4-bit GPTQ) is recorded in `Stage3Config`.

## Stage contracts

Each stage validates its inputs before computing and raises `ModelError`
naming the `stage`, `field` and observed shape or value:

* **Stage 1**: `v` and `e` must be 2-D with widths `d_v` and `d_e`, share a
  non-empty batch, be floating, finite and on the model's parameter dtype and
  device; latent tensors are `(B, 6)` with the same dtype/device and match
  `LATENT_FACTORS` (`latent_dict` checks finiteness too); `reparameterise`
  requires matching `mu`/`log_var` dtype and device and returns a finite `z`;
  `forward(sample=...)` must be a bool; the constructor checks the feature
  widths and the config dimensions (`hidden`, `attn_*`, `decoder_hidden`,
  `head_hidden`, `latent_dim` > 0, `beta_end >= beta_start`); `CrossAttention`
  checks the 3-D `(B, L, dim)` shapes, dtype and device; `z_base` checks
  `r_hat` (`(B,)` or `(B, 1)`, floating, same dtype/device as `z`, finite),
  integer `species` on the same device and `tau in [0, 1]`.
* **Stage 2**: the modality table must be non-empty with positive widths,
  `query_tokens >= 3` and `d_model` divisible by `heads`; every observation
  `(x_n, xy_n, age_days)` must match the batch size, declared modality width,
  `(B, 2)` coordinates and `(B,)` ages, with finite values and the model's
  floating dtype/device; an episode needs at least one observation;
  `text_embedding` must match `(B, text_embed_dim)`, dtype/device and finite
  values; `FourierFeatures`, `StalenessEmbedding` and `ModalityProjection`
  check their coordinate/age/feature dtype and device against their buffers
  and weights; `forward` checks the head shapes `(B, d_v)`, `(B, d_e)`,
  `(B, 1)` and `(B, N, d_model)`; `make_mask` checks `ratio in [0, 1]` and
  positive dimensions; `sample_state` and `sigma` check the Gaussian heads'
  shapes, dtype, device and finiteness.
* **Stage 3**: `phi` is `(N, 6)` and finite with `z`/`z_base` sharing dtype and
  device; `vulnerable_units` requires a floating finite `r_hat`; a `Typology`
  needs strictly positive component weights summing to 1, matching means and
  covariance layouts for `full`, `tied`, `diag` or `spherical` (expanded by
  `Typology.component_covariance` and preserved in `ClusterContext`);
  `Typology.extent` requires integer labels inside `[0, n_components)` and
  finite coordinates; `compile_context` requires aligned per-unit finite
  vectors/matrices, non-empty string species names and finite coordinates;
  `_as_numpy` converts malformed arrays into `ModelError` naming the field;
  prompt `level` is 1-3, `context.cluster` is a non-negative integer, each unit
  carries finite `R`/`sigma`/`phi` values and a string species, `history` is a
  sequence of strings (never a bare string), and the cascade length lies in
  `[1, 3]`.

## Loss guards

The loss terms validate shapes, masks and weights before computing, so a
violation surfaces as `ModelError` rather than as a silent NaN:

| Term | Guard |
|---|---|
| `kl_to_standard_normal`, `total_correlation` | Floating Gaussian factor tensors of shape `(B, K)` sharing dtype/device and finiteness |
| `weak_supervision_align` | Floating `z`; non-empty pair sets of in-range integer indices on `z`'s device; `allow_empty` must be a bool, and `True` opts into a zero |
| `masked_sensor_loss` | Floating `x`/`x_hat` of one dtype/device; `mask` boolean on the same device with the state shape and at least one `True` position; `allow_empty` must be a bool, and `True` opts into a zero |
| `gaussian_nll` | Floating `target`, `mu` and `log_var` sharing shape, dtype and device |
| `StageOneLoss`, `StageTwoLoss` | All state, Gaussian, latent and resilience tensors share one floating dtype and device; `r_star`/`r_hat` and `z_gt`/`z_sens` supplied in pairs; loss weights and `eta` finite and non-negative |
| `CrossStageConsistency`, `end_to_end_loss` | Non-negative finite `eta`; non-negative finite stage weights; both latent inputs share dtype/device; end-to-end terms are finite floating scalars sharing dtype/device |
| every term | A non-floating or NaN/infinite result raises `ModelError` naming the offending term (`require_finite_loss`) |

See [labels.md](labels.md) for the label contract and
[processing.md](processing.md) for the data guards the stages consume.
