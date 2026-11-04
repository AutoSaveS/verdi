"""Forward-shape and contract checks for Stages 1-3 and their loss terms."""

import numpy as np
import pytest

# The stages and losses run on PyTorch; skip the module where it is unavailable
# so the rest of the suite still collects and runs.
torch = pytest.importorskip("torch")

from verdi.config import Stage3Config
from verdi.errors import ModelError
from verdi.model import (
    CrossAttention,
    FourierFeatures,
    StalenessEmbedding,
    Stage1,
    Stage2,
    Typology,
    ClusterContext,
    build_prompt,
    compile_context,
    factor_attribution,
    fit_typology,
    make_mask,
    reasoning_cascade,
    vulnerable_units,
)
from verdi.model.losses import (
    CrossStageConsistency,
    StageOneLoss,
    StageTwoLoss,
    end_to_end_loss,
    gaussian_nll,
    kl_to_standard_normal,
    masked_sensor_loss,
    total_correlation,
    weak_supervision_align,
)


def test_stage1_forward_shapes():
    model = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(8, 12), torch.randn(8, 14)
    out = model(v, e)
    assert out["z"].shape == (8, 6)
    assert out["mu"].shape == (8, 6) and out["log_var"].shape == (8, 6)
    assert out["v_hat"].shape == v.shape and out["e_hat"].shape == e.shape
    assert out["r_hat"].shape == (8, 1)
    assert torch.all((out["r_hat"] >= 0) & (out["r_hat"] <= 1))


def test_stage1_rejects_shape_batch_and_nonfinite_inputs():
    model = Stage1(d_v=12, d_e=14)
    with pytest.raises(ModelError, match=r"v must have shape"):
        model(torch.randn(4, 11), torch.randn(4, 14))
    with pytest.raises(ModelError, match="batch size"):
        model(torch.randn(4, 12), torch.randn(5, 14))
    with pytest.raises(ModelError, match="at least 1 batch"):
        model(torch.zeros(0, 12), torch.zeros(0, 14))
    bad = torch.randn(4, 12)
    bad[0, 0] = float("nan")
    with pytest.raises(ModelError, match="NaN"):
        model(bad, torch.randn(4, 14))
    with pytest.raises(ModelError, match="d_v"):
        Stage1(d_v=0, d_e=14)


def test_stage1_latent_dict_names_the_six_factors():
    model = Stage1(d_v=12, d_e=14)
    out = model(torch.randn(4, 12), torch.randn(4, 14))
    names = model.latent_dict(out["z"])
    assert list(names) == ["thermal", "water", "wind", "soil", "competition", "residual"]


def test_stage1_latent_handoff_shapes():
    model = Stage1(d_v=12, d_e=14)
    out = model(torch.randn(4, 12), torch.randn(4, 14))
    with pytest.raises(ModelError, match=r"z must have shape"):
        model.latent_dict(torch.randn(3, 5))
    with pytest.raises(ModelError, match="r_hat must have shape"):
        model.z_base(out["z"], out["r_hat"][:3], torch.zeros(4, dtype=torch.long))
    with pytest.raises(ModelError, match="species"):
        model.z_base(out["z"], out["r_hat"], torch.zeros(3, dtype=torch.long))
    with pytest.raises(ModelError, match="tau"):
        model.z_base(out["z"], out["r_hat"], torch.zeros(4, dtype=torch.long), tau=1.5)


def test_stage1_loss_terms_are_finite():
    model = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(8, 12), torch.randn(8, 14)
    r_star = torch.rand(8)
    out = model(v, e)
    loss, parts = StageOneLoss()(v, out["v_hat"], e, out["e_hat"], out["mu"],
                                 out["log_var"], out["z"], r_star, out["r_hat"])
    assert torch.isfinite(loss)
    assert {"reconstruction", "kl", "total_correlation", "resilience"} <= set(parts)


def test_stage1_loss_weight_and_handoff_guards():
    with pytest.raises(ModelError, match="lambda_tc"):
        StageOneLoss(lambda_tc=-1.0)
    with pytest.raises(ModelError, match="beta"):
        StageOneLoss(beta=float("nan"))
    loss = StageOneLoss()
    with pytest.raises(ModelError, match="beta"):
        loss.set_beta(-0.5)

    torch.manual_seed(0)
    model = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(6, 12), torch.randn(6, 14)
    out = model(v, e)
    with pytest.raises(ModelError, match="r_star and r_hat"):
        loss(v, out["v_hat"], e, out["e_hat"], out["mu"], out["log_var"],
             out["z"], r_star=torch.rand(6))
    with pytest.raises(ModelError, match="r_hat must have shape"):
        loss(v, out["v_hat"], e, out["e_hat"], out["mu"], out["log_var"],
             out["z"], r_star=torch.rand(6), r_hat=torch.rand(5, 1))
    with pytest.raises(ModelError, match="pairs"):
        loss(v, out["v_hat"], e, out["e_hat"], out["mu"], out["log_var"],
             out["z"], pairs=[torch.tensor([0]), torch.tensor([1])])
    bad_z = out["z"].clone()
    bad_z[0, 0] = float("inf")
    with pytest.raises(ModelError, match="z"):
        loss(v, out["v_hat"], e, out["e_hat"], out["mu"], out["log_var"], bad_z)


def test_total_correlation_detects_correlated_factors():
    torch.manual_seed(0)
    log_var = torch.full((64, 6), -4.0)
    shared = torch.randn(64, 1).expand(64, 6).contiguous()
    independent = torch.randn(64, 6)
    tc_corr = total_correlation(shared, shared, log_var).mean()
    tc_indep = total_correlation(independent, independent, log_var).mean()
    assert tc_corr > 1.0
    assert tc_corr > tc_indep + 0.5


def test_kl_and_total_correlation_shape_guards():
    mu, log_var = torch.zeros(4, 6), torch.zeros(4, 6)
    assert torch.isfinite(kl_to_standard_normal(mu, log_var)).all()
    with pytest.raises(ModelError, match="log_var"):
        kl_to_standard_normal(mu, torch.zeros(4, 5))
    with pytest.raises(ModelError, match="z"):
        total_correlation(torch.zeros(4, 5), mu, log_var)
    bad = log_var.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ModelError, match="NaN"):
        kl_to_standard_normal(mu, bad)


def test_weak_supervision_alignment_guards():
    z = torch.randn(4, 6)
    pairs = (torch.tensor([0, 1]), torch.tensor([2, 3]))
    value = weak_supervision_align(z, *pairs)
    assert torch.isfinite(value)

    empty = torch.empty(0, dtype=torch.long)
    with pytest.raises(ModelError, match="at least one pair"):
        weak_supervision_align(z, empty, empty)
    assert weak_supervision_align(z, empty, empty, allow_empty=True).item() == 0.0
    with pytest.raises(ModelError, match="must lie"):
        weak_supervision_align(z, torch.tensor([0, 4]), torch.tensor([1, 2]))
    with pytest.raises(ModelError, match="integer"):
        weak_supervision_align(z, torch.tensor([0.0]), torch.tensor([1.0]))
    with pytest.raises(ModelError, match="match pairs_i length"):
        weak_supervision_align(z, torch.tensor([0, 1]), torch.tensor([1]))


def test_stage1_loss_alignment_and_finite_guard():
    torch.manual_seed(0)
    model = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(6, 12), torch.randn(6, 14)
    out = model(v, e)
    pairs = (torch.tensor([0, 2]), torch.tensor([1, 3]))
    total, parts = StageOneLoss()(
        v, out["v_hat"], e, out["e_hat"], out["mu"], out["log_var"], out["z"],
        pairs=pairs,
    )
    assert torch.isfinite(total)
    assert parts["align"] >= 0.0

    bad_mu = out["mu"].clone()
    bad_mu[0, 0] = float("nan")
    with pytest.raises(ModelError, match="mu"):
        StageOneLoss()(v, out["v_hat"], e, out["e_hat"], bad_mu,
                       out["log_var"], out["z"], pairs=pairs)


def test_masked_sensor_loss_validates_mask_and_finite_inputs():
    x = torch.randn(2, 4)
    x_hat = x + 0.1
    mask = torch.tensor([[True, False, False, True], [False, True, False, False]])
    assert torch.isfinite(masked_sensor_loss(x, x_hat, mask))

    empty = torch.zeros(2, 4, dtype=torch.bool)
    with pytest.raises(ModelError, match="no valid positions"):
        masked_sensor_loss(x, x_hat, empty)
    assert masked_sensor_loss(x, x_hat, empty, allow_empty=True).item() == 0.0
    with pytest.raises(ModelError, match="shape"):
        masked_sensor_loss(x, x_hat, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ModelError, match="boolean"):
        masked_sensor_loss(x, x_hat, torch.ones(2, 4))
    bad_hat = x_hat.clone()
    bad_hat[0, 0] = float("nan")
    with pytest.raises(ModelError, match="x_hat"):
        masked_sensor_loss(x, bad_hat, mask)


def test_gaussian_nll_and_stage2_loss_guards():
    target = torch.randn(4, 3)
    mu = torch.randn(4, 3)
    log_var = torch.full((4, 3), -2.0)
    assert torch.isfinite(gaussian_nll(target, mu, log_var))
    with pytest.raises(ModelError, match="log_var"):
        gaussian_nll(target, mu, log_var[:, :2])

    loss = StageTwoLoss()
    v, e = torch.randn(4, 12), torch.randn(4, 14)
    v_mu, e_mu = torch.randn(4, 12), torch.randn(4, 14)
    v_log_var = torch.full((4, 12), -2.0)
    e_log_var = torch.full((4, 14), -2.0)
    with pytest.raises(ModelError, match="z_sens"):
        loss(v, v_mu, v_log_var, e, e_mu, e_log_var, z_gt=torch.randn(4, 6))
    with pytest.raises(ModelError, match="batch size"):
        loss(v, v_mu, v_log_var, e[:3], e_mu[:3], e_log_var[:3])
    bad = v_log_var.clone()
    bad[0, 0] = float("inf")
    with pytest.raises(ModelError, match="v_log_var"):
        loss(v, v_mu, bad, e, e_mu, e_log_var)
    with pytest.raises(ModelError, match="lambda_latent"):
        StageTwoLoss(lambda_latent=-0.1)
    with pytest.raises(ModelError, match="use_gaussian_nll"):
        StageTwoLoss(use_gaussian_nll="yes")


def test_cross_stage_and_end_to_end_guards():
    z = torch.randn(3, 6)
    consistency = CrossStageConsistency(eta=0.5)
    assert torch.isfinite(consistency(z, z + 0.1))
    with pytest.raises(ModelError, match="eta"):
        CrossStageConsistency(eta=-1.0)
    with pytest.raises(ModelError, match="z_sensor"):
        consistency(z, torch.randn(3, 5))

    loss = torch.tensor(1.0)
    assert torch.isfinite(end_to_end_loss(loss, loss, loss))
    with pytest.raises(ModelError, match="weights"):
        end_to_end_loss(loss, loss, loss, weights=(0.5, 0.5))
    with pytest.raises(ModelError, match="weights"):
        end_to_end_loss(loss, loss, loss, weights=(-0.4, 0.4, 0.2))
    with pytest.raises(ModelError, match="weights"):
        end_to_end_loss(loss, loss, loss, weights=(0.0, 0.0, 0.0))
    with pytest.raises(ModelError, match="loss_s2"):
        end_to_end_loss(loss, torch.tensor(float("nan")), loss)


def test_stage2_zero_padding_and_variable_length():
    """Token count follows the available modalities; no padding is added."""
    model = Stage2({"m1": 3, "m4": 2}, d_v=12, d_e=14)
    for names in (["m1"], ["m1", "m4"]):
        obs = [(name, torch.randn(5, 3 if name == "m1" else 2), torch.rand(5, 2), torch.rand(5))
               for name in names]
        out = model(obs)
        assert out["tokens"].shape[1] == len(names)
        assert out["v_mu"].shape == (5, 12)
        assert model.sigma(out).shape == (5,)


def test_stage2_requires_declared_text_dimension():
    model = Stage2({"m1": 3}, d_v=12, d_e=14)
    with pytest.raises(ValueError):
        model([("m1", torch.randn(2, 3), torch.rand(2, 2), torch.rand(2))],
              text_embedding=torch.randn(2, 8))


def test_stage2_validates_observations_and_text_embedding():
    model = Stage2({"m1": 3}, d_v=12, d_e=14)
    with pytest.raises(ModelError, match="observations"):
        model([])
    with pytest.raises(ModelError, match="unknown modality"):
        model([("m9", torch.randn(2, 3), torch.rand(2, 2), torch.rand(2))])
    with pytest.raises(ModelError, match=r"observations\[0\]\.x"):
        model([("m1", torch.randn(2, 4), torch.rand(2, 2), torch.rand(2))])
    with pytest.raises(ModelError, match=r"observations\[0\]\.xy"):
        model([("m1", torch.randn(2, 3), torch.rand(2, 3), torch.rand(2))])
    with pytest.raises(ModelError, match="age_days"):
        model([("m1", torch.randn(2, 3), torch.rand(2, 2), torch.rand(3))])
    bad_x = torch.randn(2, 3)
    bad_x[1, 1] = float("nan")
    with pytest.raises(ModelError, match="NaN"):
        model([("m1", bad_x, torch.rand(2, 2), torch.rand(2))])

    text_model = Stage2({"m1": 3}, d_v=12, d_e=14, text_embed_dim=8)
    with pytest.raises(ModelError, match="text_embedding"):
        text_model([("m1", torch.randn(2, 3), torch.rand(2, 2), torch.rand(2))],
                   text_embedding=torch.randn(2, 7))
    out = text_model([("m1", torch.randn(2, 3), torch.rand(2, 2), torch.rand(2))],
                     text_embedding=torch.randn(2, 8))
    assert out["tokens"].shape == (2, 2, 256)


def test_stage2_handoff_and_mask_guards():
    model = Stage2({"m1": 3, "m4": 2}, d_v=12, d_e=14)
    obs = [("m1", torch.randn(4, 3), torch.rand(4, 2), torch.rand(4)),
           ("m4", torch.randn(4, 2), torch.rand(4, 2), torch.rand(4))]
    out = model(obs)
    v, e = model.sample_state(out)
    assert v.shape == (4, 12) and e.shape == (4, 14)
    assert torch.isfinite(model.sigma(out)).all()
    with pytest.raises(ModelError, match="v_log_var"):
        model.sigma({"v_mu": out["v_mu"]})
    with pytest.raises(ModelError, match="v_mu"):
        model.sample_state({k: value for k, value in out.items() if k != "v_mu"})

    with pytest.raises(ModelError, match="batch"):
        make_mask(0, 10)
    with pytest.raises(ModelError, match="n_tokens"):
        make_mask(2, 0)
    with pytest.raises(ModelError, match="ratio"):
        make_mask(2, 10, ratio=1.5)
    with pytest.raises(ModelError, match="d_v"):
        Stage2({"m1": 3}, d_v=0, d_e=14)
    with pytest.raises(ModelError, match="modality_dims"):
        Stage2({}, d_v=12, d_e=14)


def test_masked_sensor_mask_size():
    mask = make_mask(4, 10, ratio=0.4)
    assert mask.shape == (4, 10)
    assert mask.sum(dim=1).tolist() == [4, 4, 4, 4]


def test_stage2_loss_is_finite():
    model = Stage2({"m1": 3}, d_v=12, d_e=14)
    out = model([("m1", torch.randn(6, 3), torch.rand(6, 2), torch.rand(6))])
    loss, parts = StageTwoLoss()(torch.randn(6, 12), out["v_mu"], out["v_log_var"],
                                 torch.randn(6, 14), out["e_mu"], out["e_log_var"])
    assert torch.isfinite(loss)
    assert torch.isfinite(end_to_end_loss(loss, loss, CrossStageConsistency()(torch.randn(2, 6), torch.randn(2, 6))))


def test_stage3_attribution_and_prompts():
    torch.manual_seed(0)
    stage1 = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(24, 12), torch.randn(24, 14)
    out = stage1(v, e)
    z_base = stage1.z_base(out["z"], out["r_hat"], torch.zeros(24, dtype=torch.long))
    phi = factor_attribution(out["z"], z_base)
    assert phi.shape == out["z"].shape

    typology = fit_typology(phi.detach(), seed=0)
    sigma = torch.rand(24)
    context = compile_context(typology, 0, phi.detach(), out["r_hat"], sigma,
                              ["Platanus"] * 24, v, e)
    assert context.units, "at least one unit should be listed for a cluster"
    assert len(context.units[0]["phi"]) == 6
    prompt = build_prompt(context, 1)
    assert "Evidence:" in prompt and "Task:" in prompt
    cascade = reasoning_cascade(context)
    assert [record["level"] for record in cascade] == ["1", "2", "3"]
    with pytest.raises(ValueError):
        build_prompt(context, 4)
    with pytest.raises(ModelError, match="level"):
        build_prompt(context, 4)
    with pytest.raises(ModelError, match="levels"):
        reasoning_cascade(context, levels=0)
    with pytest.raises(ModelError, match="levels"):
        reasoning_cascade(context, levels=4)


def test_stage3_contract_guards():
    torch.manual_seed(0)
    model = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(12, 12), torch.randn(12, 14)
    out = model(v, e)
    z_base = model.z_base(out["z"], out["r_hat"], torch.zeros(12, dtype=torch.long))
    phi = factor_attribution(out["z"], z_base)

    with pytest.raises(ModelError, match="z_base"):
        factor_attribution(out["z"], z_base[:6])
    with pytest.raises(ModelError, match="tau_vuln"):
        vulnerable_units(out["r_hat"], tau_vuln=1.5)

    typology = fit_typology(phi.detach(), seed=0)
    with pytest.raises(ModelError, match="cluster"):
        compile_context(typology, typology.n_components, phi.detach(), out["r_hat"],
                        torch.rand(12), ["Platanus"] * 12, v, e)
    with pytest.raises(ModelError, match="species"):
        compile_context(typology, 0, phi.detach(), out["r_hat"], torch.rand(12),
                        ["Platanus"] * 11, v, e)
    with pytest.raises(ModelError, match="r_hat"):
        compile_context(typology, 0, phi.detach(), out["r_hat"][:6], torch.rand(12),
                        ["Platanus"] * 12, v, e)
    with pytest.raises(ModelError, match="max_units"):
        compile_context(typology, 0, phi.detach(), out["r_hat"], torch.rand(12),
                        ["Platanus"] * 12, v, e, max_units=0)


def test_typology_requires_positive_component_weights():
    weights = np.array([0.5, 0.5])
    means = np.zeros((2, 6))
    covariances = np.stack([np.eye(6), np.eye(6)])
    valid = Typology(weights, means, covariances, 2, "full")
    phi = np.random.default_rng(0).normal(size=(4, 6))
    assert valid.density(phi).shape == (4, 2)

    with pytest.raises(ModelError, match="weights"):
        Typology(np.array([1.0, 0.0]), means, covariances, 2, "full")
    with pytest.raises(ModelError, match="weights"):
        Typology(np.array([0.7, 0.2]), means, covariances, 2, "full")
    with pytest.raises(ModelError, match="covariances"):
        Typology(weights, means, np.zeros((2, 5, 5)), 2, "full")
    with pytest.raises(ModelError, match="covariance_type"):
        Typology(weights, means, covariances, 2, "banana")
    with pytest.raises(ModelError, match="phi"):
        valid.density(phi[:, :5])


def test_fit_typology_rejects_bad_inputs():
    with pytest.raises(ModelError, match="2-D"):
        fit_typology(torch.randn(4))
    bad = torch.randn(12, 6)
    bad[0, 0] = float("nan")
    with pytest.raises(ModelError, match="NaN"):
        fit_typology(bad)
    with pytest.raises(ModelError, match="n_clusters"):
        fit_typology(torch.randn(4, 6), config=Stage3Config(n_clusters=5))


def test_model_error_is_a_value_error():
    assert issubclass(ModelError, ValueError)
    error = ModelError.from_problems(["bad shape", "missing key"], stage="stage2")
    assert error.stage == "stage2"
    assert error.problems == ("bad shape", "missing key")


# ---------------------------------------------------------------------------
# End-to-end model smoke test
# ---------------------------------------------------------------------------

def test_model_pipeline_from_stage1_to_prompt_is_finite(seeded_torch):
    torch = seeded_torch
    batch = 16
    stage1 = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(batch, 12), torch.randn(batch, 14)
    out1 = stage1(v, e)
    z_base = stage1.z_base(out1["z"], out1["r_hat"], torch.zeros(batch, dtype=torch.long))
    phi = factor_attribution(out1["z"], z_base)
    loss1, _ = StageOneLoss()(
        v, out1["v_hat"], e, out1["e_hat"], out1["mu"], out1["log_var"], out1["z"]
    )

    stage2 = Stage2({"m1": 12, "m4": 14}, d_v=12, d_e=14)
    observations = [
        ("m1", v, torch.rand(batch, 2), torch.rand(batch)),
        ("m4", e, torch.rand(batch, 2), torch.rand(batch)),
    ]
    out2 = stage2(observations)
    v_hat, e_hat = stage2.sample_state(out2)
    loss2, _ = StageTwoLoss()(
        v, out2["v_mu"], out2["v_log_var"], e, out2["e_mu"], out2["e_log_var"]
    )
    consistency = CrossStageConsistency()(out1["z"], out1["z"])
    total = end_to_end_loss(loss1, loss2, consistency)
    assert torch.isfinite(total)
    assert torch.isfinite(v_hat).all() and torch.isfinite(e_hat).all()

    typology = fit_typology(phi.detach(), seed=0)
    context = compile_context(
        typology, 0, phi.detach(), out1["r_hat"], torch.rand(batch),
        ["Platanus"] * batch, v, e,
    )
    prompt = build_prompt(context, 1)
    assert "Evidence:" in prompt and "Task:" in prompt
    cascade = reasoning_cascade(context)
    assert [record["level"] for record in cascade] == ["1", "2", "3"]
