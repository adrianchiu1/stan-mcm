"""E7 recovery + SBC on simulated data WITH MISSING OBSERVATIONS
(ENGINEERING.md rungs 2-3; DECISIONS.md 2026-12-05, where these constants
were pre-registered BEFORE any run).

Model ``e7_ll2`` -- a common random-walk trend seen through two noisy
observables (the GE2 shape in miniature: a trend shared across an
unbalanced panel)::

    y1 = tau + e1,   y2 = tau + e2,   tau = tau[-1] + eta
    s_eta ~ inv_gamma(df=6, mode=0.04)  [a prior on the VARIANCE s_eta^2, E7/IG]
    s1, s2 ~ half_normal(1.0);  tau_0 ~ N(0, 2^2);  missing_observables: [y1, y2]

Missingness pattern (fixed, T = 120, seed 20261211): ~10% scattered per
series, y2 missing over rows 40-59 (a block), y1 missing over rows 0-9
(a late start), rows 80-82 fully missing.

Recovery (pre-registered): 20 datasets, seed base 20261212, 2 chains x
500/500, adapt_delta 0.95, max_treedepth 12; PASS when pooled 90%-CI
coverage of (s_eta, s1, s2) is in [0.80, 0.97], each parameter >= 0.6,
no |bias t| >= 3; plus the STATE: pooled pointwise 90%-band coverage of
the true tau_t (DK draws at 200 thinned posterior draws per dataset) in
[0.80, 0.97] over all periods AND over the periods with a missing entry.

SBC (pre-registered): 100 replications, seed base 20261300, same
sampler, rank_draws 99, rank_bins 10, chi^2 p-floor 0.001 on s_eta, s1,
s2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

T_REC = 120
MASK_SEED = 20261211
RECOVERY_SEED_BASE = 20261212
N_DATASETS = 20
SBC_SEED_BASE = 20261300
N_SBC = 100
SAMPLER = {"chains": 2, "iter_warmup": 500, "iter_sampling": 500, "adapt_delta": 0.95, "max_treedepth": 12}
XI00 = np.array([0.0])
P00 = np.array([[4.0]])
STATE_DRAWS = 200
ARTIFACTS = Path(__file__).resolve().parent / "artifacts" / "e7"


def model_options() -> dict:
    from macrotoolkit import authoring as au

    return au.Model(
        "e7_ll2", observables=["y1", "y2"], measurement=["y1 = tau + e1", "y2 = tau + e2"],
        transition=["tau = tau[-1] + eta"],
        parameters={"s_eta": au.inv_gamma(6, 0.04), "s1": au.half_normal(1.0), "s2": au.half_normal(1.0)},
        shocks={"eta": au.shock("s_eta"), "e1": au.shock("s1"), "e2": au.shock("s2")},
        initial_state={"tau": au.init(0.0, 2.0)}, missing_observables=["y1", "y2"],
    ).to_dict()


def obs_mask(T: int = T_REC, seed: int = MASK_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = (rng.uniform(size=(T, 2)) > 0.10).astype(np.int64)
    mask[40:60, 1] = 0
    mask[0:10, 0] = 0
    mask[80:83, :] = 0
    return mask


def spec():
    from specs.schema.base import RunSpec

    return RunSpec.model_validate({
        "model": {"family": "authored", "options": model_options()},
        "data": {"file": "unused.csv", "date_column": "date", "mapping": {"y1": "y1", "y2": "y2"}},
    })


def recovery_design(n_datasets: int = N_DATASETS):
    from macrotoolkit.authoring.validation import recovery_design as rd

    return rd(spec(), name="e7_ll2_recovery", T=T_REC, xi00=XI00, P00=P00, n_datasets=n_datasets,
              seed_base=RECOVERY_SEED_BASE, obs_mask=obs_mask(), bias_params=("s_eta", "s1", "s2"), **SAMPLER)


def sbc_design():
    from macrotoolkit.authoring.validation import sbc_design as sd

    return sd(spec(), name="e7_ll2_sbc", T=T_REC, xi00=XI00, P00=P00, n_replications=N_SBC, rank_draws=99, rank_bins=10,
              seed_base=SBC_SEED_BASE, obs_mask=obs_mask(), **SAMPLER)


def run_recovery_with_states(n_datasets: int = N_DATASETS) -> dict:
    """The parameter-recovery gate (the generic engine's arithmetic) plus
    STATE recovery: the design's own simulator with the true state path
    kept, the production render fitted per dataset, DK draws (masked) at
    thinned posterior draws scored against the true tau path."""
    from macrotoolkit.authoring.compile import compile_model
    from macrotoolkit.authoring.validation import simulate_dataset
    from macrotoolkit.smoother import simulate_smoother_draw
    from macrotoolkit.validation.recovery import RecoveryResult, evaluate_recovery
    from macrotoolkit.validation.sbc import render_design_model

    design = recovery_design(n_datasets)
    c = compile_model(model_options())
    model = render_design_model(_sbc_like(design))
    mask = obs_mask()
    any_missing = (mask == 0).any(axis=1)
    labels = design.param_labels
    inside = np.zeros((n_datasets, len(labels)), dtype=bool)
    errs = {p: [] for p in design.bias_params}
    divs = []
    state_in, state_in_missing, rmse = [], [], []
    for i in range(n_datasets):
        rng = np.random.default_rng(design.seed_base + i)
        truth = design.draw_truth(rng)
        ds = simulate_dataset(c, truth, rng, T_REC, xi00=XI00, P00=P00, return_states=True)
        tau_true = ds.pop("_states")[:T_REC, 0]
        data = design.stan_data(ds)
        fit = model.sample(data=data, chains=design.chains, parallel_chains=design.chains, iter_warmup=design.iter_warmup,
                           iter_sampling=design.iter_sampling, adapt_delta=design.adapt_delta, max_treedepth=design.max_treedepth,
                           seed=design.seed_base + i, show_progress=False)
        post = {p: np.asarray(fit.stan_variable(p)) for p in labels}
        for j, p in enumerate(labels):
            lo, hi = np.quantile(post[p], [0.05, 0.95])
            inside[i, j] = lo <= truth[p] <= hi
            if p in errs:
                errs[p].append(float(np.median(post[p])) - truth[p])
        divs.append(int(np.sum(fit.method_variables()["divergent__"])))
        idx = np.linspace(0, len(post["s_eta"]) - 1, STATE_DRAWS).round().astype(int)
        draws = np.empty((STATE_DRAWS, T_REC))
        srng = np.random.default_rng(design.seed_base + 10_000 + i)
        yobs = data["yobs"]
        x = np.zeros((T_REC, 0))
        for k, d in enumerate(idx):
            params = {p: float(post[p][d]) for p in labels}
            F, Q, A, Z, R = c.build_matrices(params, T=T_REC, x=x)
            draws[k] = simulate_smoother_draw(yobs, x, F, Q, A, Z, R, XI00, P00, srng, meta=c.meta, mask=mask).xi_draw[:, 0]
        lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
        ins = (lo <= tau_true) & (tau_true <= hi)
        state_in.append(ins)
        state_in_missing.append(ins[any_missing])
        rmse.append(float(np.sqrt(np.mean((np.median(draws, axis=0) - tau_true) ** 2))))
    result = RecoveryResult(inside=inside, median_error=errs, divergences=divs)
    verdict, reasons, metrics = evaluate_recovery(design, result)
    cov_all = float(np.mean(np.concatenate(state_in)))
    cov_miss = float(np.mean(np.concatenate(state_in_missing)))
    state_ok = 0.80 <= cov_all <= 0.97 and 0.80 <= cov_miss <= 0.97
    if not state_ok:
        verdict = "FAIL"
        reasons.append(f"state band coverage {cov_all:.3f} (all) / {cov_miss:.3f} (missing periods) outside [0.80, 0.97]")
    metrics.update({"state_coverage_all": cov_all, "state_coverage_missing_periods": cov_miss,
                    "state_rmse_median": float(np.median(rmse)), "n_datasets": n_datasets,
                    "missing_fraction": float(1.0 - mask.mean()), "periods_with_missing": int(any_missing.sum())})
    return {"verdict": verdict, "reasons": reasons, "metrics": metrics}


def _sbc_like(design):
    from macrotoolkit.validation.recovery import _as_sbc_like

    return _as_sbc_like(design)


def test_design_mask_shape() -> None:
    m = obs_mask()
    frac = 1.0 - m.mean()
    assert m.shape == (T_REC, 2)
    assert 0.12 < frac < 0.25
    assert (m[80:83] == 0).all() and (m[40:60, 1] == 0).all() and (m[:10, 0] == 0).all()


def test_e7_recovery_smoke() -> None:
    """2-dataset smoke of the pre-registered design (the fast suite's
    end-to-end exercise of the production render with obs_mask + the IG
    statement + masked DK draws). Not the gate."""
    out = run_recovery_with_states(n_datasets=2)
    m = out["metrics"]
    assert m["n_datasets"] == 2
    assert 0.5 <= m["state_coverage_all"] <= 1.0


@pytest.mark.slow
def test_e7_recovery_gate() -> None:
    out = run_recovery_with_states()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "recovery.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    assert out["verdict"] == "PASS", out["reasons"]


@pytest.mark.slow
def test_e7_sbc_gate() -> None:
    from macrotoolkit.authoring.validation import sbc_gate_for

    gate = sbc_gate_for(sbc_design(), artifact_root=ARTIFACTS / "sbc")
    res = gate.run(ARTIFACTS / "sbc")
    out = {"verdict": res.verdict, "reasons": res.reasons, "metrics": res.metrics}
    (ARTIFACTS / "sbc.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    assert res.verdict == "PASS", res.reasons
