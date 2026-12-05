"""E8 recovery + SBC with a correlated 2x2 state-shock block under an
inverse-Wishart (df, mode) prior (ENGINEERING.md rungs 2-3; DECISIONS.md
2026-12-05, E8, where these constants were pre-registered BEFORE any run).

Model ``e8_tr2`` -- two random-walk trends with correlated shocks, each
seen through a noisy observable::

    y1 = tau1 + e1,  y2 = tau2 + e2,  tau1 = tau1[-1] + eta1,  tau2 = tau2[-1] + eta2
    (eta1, eta2) ~ N(0, Sig_tr),  Sig_tr ~ IW(df 8, mode [[0.04, 0.02], [0.02, 0.04]])
    s1, s2 ~ half_normal(0.5);  tau1_0, tau2_0 ~ N(0, 2^2);  complete data, T = 150

Scored: Sig_tr[1,1], Sig_tr[1,2], Sig_tr[2,2], corr_eta1_eta2, s1, s2.

Recovery: 20 datasets, seed base 20261410, 2 chains x 500/500,
adapt_delta 0.95, max_treedepth 12; PASS when pooled 90%-CI coverage of
the six is in [0.80, 0.97], each >= 0.6, no |bias t| >= 3, AND pooled
pointwise 90%-band coverage of the TRUE tau1 and tau2 paths (DK draws at
200 thinned posterior draws per dataset) in [0.80, 0.97].

SBC: 100 replications, seed base 20261500, same sampler, rank_draws 99,
rank_bins 10, chi^2 p-floor 0.001 on each of the six.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from e8_models import N_DATASETS, N_SBC, P00, RECOVERY_SEED_BASE, SAMPLER, SBC_SEED_BASE, SCORED, T_REC, XI00, tr2_options

STATE_DRAWS = 200
ARTIFACTS = Path(__file__).resolve().parent / "artifacts" / "e8"


def spec():
    from e8_models import authored_spec

    return authored_spec(tr2_options(), observables=("y1", "y2"))


def recovery_design(n_datasets: int = N_DATASETS):
    from macrotoolkit.authoring.validation import recovery_design as rd

    return rd(spec(), name="e8_tr2_recovery", T=T_REC, xi00=XI00, P00=P00, n_datasets=n_datasets,
              seed_base=RECOVERY_SEED_BASE, bias_params=SCORED, **SAMPLER)


def sbc_design():
    from macrotoolkit.authoring.validation import sbc_design as sd

    return sd(spec(), name="e8_tr2_sbc", T=T_REC, xi00=XI00, P00=P00, n_replications=N_SBC, rank_draws=99, rank_bins=10,
              seed_base=SBC_SEED_BASE, **SAMPLER)


def _draws_of(fit, entry) -> np.ndarray:
    if isinstance(entry, str):
        return np.asarray(fit.stan_variable(entry))
    return np.asarray(entry[1](fit))


def run_recovery_with_states(n_datasets: int = N_DATASETS) -> dict:
    """The parameter-recovery gate (the generic engine's arithmetic) plus
    STATE recovery (DK draws at thinned posterior draws scored against the
    true tau1/tau2 paths) -- the E7 recovery harness's shape."""
    from macrotoolkit.authoring.compile import compile_model
    from macrotoolkit.authoring.validation import simulate_dataset
    from macrotoolkit.smoother import simulate_smoother_draw
    from macrotoolkit.validation.recovery import RecoveryResult, _as_sbc_like, evaluate_recovery
    from macrotoolkit.validation.sbc import render_design_model

    design = recovery_design(n_datasets)
    c = compile_model(tr2_options())
    model = render_design_model(_as_sbc_like(design))
    labels = design.param_labels
    assert set(labels) == set(SCORED), labels
    inside = np.zeros((n_datasets, len(labels)), dtype=bool)
    errs = {p: [] for p in design.bias_params}
    divs, state_in, rmse = [], [], []
    for i in range(n_datasets):
        rng = np.random.default_rng(design.seed_base + i)
        truth = design.draw_truth(rng)
        ds = simulate_dataset(c, truth, rng, T_REC, xi00=XI00, P00=P00, return_states=True)
        tau_true = ds.pop("_states")[:T_REC, :2]
        data = design.stan_data(ds)
        fit = model.sample(data=data, chains=design.chains, parallel_chains=design.chains, iter_warmup=design.iter_warmup,
                           iter_sampling=design.iter_sampling, adapt_delta=design.adapt_delta, max_treedepth=design.max_treedepth,
                           seed=design.seed_base + i, show_progress=False)
        post = {lab: _draws_of(fit, entry) for lab, entry in zip(labels, design.params)}
        for j, p in enumerate(labels):
            lo, hi = np.quantile(post[p], [0.05, 0.95])
            inside[i, j] = lo <= truth[p] <= hi
            if p in errs:
                errs[p].append(float(np.median(post[p])) - truth[p])
        divs.append(int(np.sum(fit.method_variables()["divergent__"])))
        Sig = np.asarray(fit.stan_variable("Sig_tr"))
        s1, s2 = np.asarray(fit.stan_variable("s1")), np.asarray(fit.stan_variable("s2"))
        idx = np.linspace(0, len(s1) - 1, STATE_DRAWS).round().astype(int)
        draws = np.empty((STATE_DRAWS, T_REC, 2))
        srng = np.random.default_rng(design.seed_base + 10_000 + i)
        x = np.zeros((T_REC, 0))
        for k, d in enumerate(idx):
            params = {"s1": float(s1[d]), "s2": float(s2[d]), **c.block_params("Sig_tr", Sig[d])}
            F, Q, A, Z, R = c.build_matrices(params, T=T_REC, x=x)
            draws[k] = simulate_smoother_draw(data["yobs"], x, F, Q, A, Z, R, XI00, P00, srng, meta=c.meta).xi_draw[:, :2]
        lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
        state_in.append(((lo <= tau_true) & (tau_true <= hi)).reshape(-1))
        rmse.append(float(np.sqrt(np.mean((np.median(draws, axis=0) - tau_true) ** 2))))
        print(f"  dataset {i}: divergences {divs[-1]}", flush=True)
    result = RecoveryResult(inside=inside, median_error=errs, divergences=divs)
    verdict, reasons, metrics = evaluate_recovery(design, result)
    cov_all = float(np.mean(np.concatenate(state_in)))
    if not 0.80 <= cov_all <= 0.97:
        verdict = "FAIL"
        reasons.append(f"state band coverage {cov_all:.3f} outside [0.80, 0.97]")
    metrics.update({"state_coverage_tau1_tau2": cov_all, "state_rmse_median": float(np.median(rmse)), "n_datasets": n_datasets})
    return {"verdict": verdict, "reasons": reasons, "metrics": metrics}


def test_design_scores_the_preregistered_quantities() -> None:
    d = recovery_design()
    assert set(d.param_labels) == set(SCORED) and tuple(d.bias_params) == SCORED
    assert set(sbc_design().param_labels) == set(SCORED)
    truth = d.draw_truth(np.random.default_rng(0))
    assert set(SCORED) <= set(truth)


def test_e8_recovery_smoke() -> None:
    """2-dataset smoke of the pre-registered design (the production render
    with a cov_matrix block, its extraction and DK state draws). Not the gate."""
    out = run_recovery_with_states(n_datasets=2)
    assert out["metrics"]["n_datasets"] == 2
    assert 0.5 <= out["metrics"]["state_coverage_tau1_tau2"] <= 1.0


@pytest.mark.slow
def test_e8_recovery_gate() -> None:
    out = run_recovery_with_states()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "recovery.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    assert out["verdict"] == "PASS", out["reasons"]


@pytest.mark.slow
def test_e8_sbc_gate() -> None:
    from macrotoolkit.authoring.validation import sbc_gate_for

    gate = sbc_gate_for(sbc_design(), artifact_root=ARTIFACTS / "sbc")
    res = gate.run(ARTIFACTS / "sbc")
    out = {"verdict": res.verdict, "reasons": res.reasons, "metrics": res.metrics}
    (ARTIFACTS / "sbc.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    assert res.verdict == "PASS", res.reasons
