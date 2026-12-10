"""Issue #19 (check): HLW-SV-V3a's Phillips curve -- a constant and FREE
weights on the own lag and on the mean of lags 2..4,

    p_t = k + rho1 p_{t-1} + rho2 mean(p_{t-2}, p_{t-3}, p_{t-4}) + b (y_{t-1} - y*_{t-1}) + e_pi,

with the gap written as data minus state as V3a writes it -- is already
expressible in the authored grammar (a ``Const`` column, an ``ObsLag``
and an ``ObsLagMean`` regressor, each with its own parameter, and a
measurement loading of ``-b`` on y*'s lag slot). No core code changes, so
the ladder is: the compiled measurement row equals V3a's row computed
independently from the equation (``hlw_obs`` / ``hlw_h_pc`` in rstar's
program, restated here from the equation, not copied), at random
parameters, states and data; the rendered program's ``kf_loglik`` equals
the Python mirror at 50 prior draws; the free weights are not silently
tied (rho1 + rho2 != 1 changes the density); and a short fit runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macrotoolkit import api as mtk
from macrotoolkit import authoring as au
from macrotoolkit.authoring.family import python_kf_loglik, stan_inits_and_h
from macrotoolkit.authoring.stan import TEMPLATE_NAME, render_context
from macrotoolkit.families.base import Const, ObsLag, ObsLagMean
from macrotoolkit.qc import MirrorPoint, stan_kf_loglik_at_points
from macrotoolkit.render import compile_model, render_stan_source

pytestmark = pytest.mark.authored

SEED = 20261227
PC = "p = k + rho1*p[-1] + rho2*mean(p[-2], p[-3], p[-4]) + b*(y[-1] - ystar[-1]) + e_pi"
IS = "y = ystar + a1*(y[-1] - ystar[-1]) + e_is"


def pc_model() -> au.Model:
    return au.Model(
        "e19_pc", observables=["y", "p"],
        measurement=[IS, PC],
        transition=["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g"],
        parameters={
            "k": au.normal(0.0, 0.5), "rho1": au.normal(0.5, 0.2), "rho2": au.normal(0.3, 0.2), "b": au.normal(0.1, 0.05),
            "a1": au.normal(0.6, 0.1),
            "s_pi": au.half_normal(1.0), "s_is": au.half_normal(0.5), "s_eta": au.half_normal(0.5), "s_g": au.half_normal(0.1),
        },
        shocks={"e_pi": au.shock("s_pi"), "e_is": au.shock("s_is"), "eta": au.shock("s_eta"), "e_g": au.shock("s_g")},
        initial_state={"ystar": au.init(0.0, 5.0), "g": au.init(2.0, 1.0)},
    )


def _data(T: int = 100, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = 2.0 + np.cumsum(rng.normal(0, 0.05, T))
    ystar = np.cumsum(np.concatenate([[0.0], g[:-1] / 4]) + rng.normal(0, 0.3, T))
    gap = np.zeros(T)
    p = np.full(T, 2.0)
    for t in range(1, T):
        gap[t] = 0.6 * gap[t - 1] + rng.normal(0, 0.5)
    for t in range(4, T):
        p[t] = 0.3 + 0.55 * p[t - 1] + 0.3 * p[t - 4 : t - 1].mean() + 0.1 * gap[t - 1] + rng.normal(0, 0.7)
    return pd.DataFrame({"date": pd.period_range("1980Q1", periods=T, freq="Q").to_timestamp(), "y": ystar + gap, "p": p})


def _v3a_pc_residual(p, y, ystar_lag1, t, k, rho1, rho2, b):
    """V3a's PC innovation at estimation row t (data row t + L), from the
    equation: p_t - k - rho1 p_{t-1} - rho2 mean(p_{t-2..t-4}) - b (y_{t-1} - y*_{t-1})."""
    return p[t] - k - rho1 * p[t - 1] - rho2 * np.mean(p[t - 4 : t - 1]) - b * (y[t - 1] - ystar_lag1)


def test_the_pc_row_compiles_to_v3a_algebra() -> None:
    compiled = pc_model().compiled()
    fmap = compiled.meta.feedback_map
    assert Const() in fmap and ObsLag("p", 1) in fmap and ObsLagMean("p", (2, 3, 4)) in fmap and ObsLag("y", 1) in fmap
    df = _data()
    series = compiled.series_arrays(df)
    yobs, x = compiled.regressors(series)
    L = compiled.lag_depth
    assert L == 4
    labels = compiled.meta.state_labels
    j_pc = list(compiled.meta.obs_names).index("p")
    rng = np.random.default_rng(1)
    for _ in range(20):
        params = {"k": rng.normal(0, 1), "rho1": rng.uniform(-0.9, 0.9), "rho2": rng.uniform(-0.9, 0.9), "b": rng.normal(0.1, 0.2),
                  "a1": rng.uniform(-0.9, 0.9), "s_pi": 1.0, "s_is": 1.0, "s_eta": 1.0, "s_g": 1.0}
        A, Z = compiled.build_A(params), compiled.build_Z(params)
        # free weights: each lag column carries its own parameter (no 1 - rho1 tie)
        assert A[fmap.index(Const()), j_pc] == params["k"]
        assert A[fmap.index(ObsLag("p", 1)), j_pc] == params["rho1"]
        assert A[fmap.index(ObsLagMean("p", (2, 3, 4))), j_pc] == params["rho2"]
        for t in rng.integers(0, yobs.shape[0], 5):
            xi = rng.normal(size=compiled.meta.n_state)
            fitted = x[t] @ A[:, j_pc] + Z[j_pc] @ xi
            resid = yobs[t, j_pc] - fitted
            ref = _v3a_pc_residual(series["p"], series["y"], xi[labels.index(("ystar", -1))], t + L,
                                   params["k"], params["rho1"], params["rho2"], params["b"])
            assert abs(resid - ref) < 1e-12 * max(1.0, abs(ref))


def test_rendered_program_mirrors_python_with_the_v3a_pc() -> None:
    compiled = pc_model().compiled()
    priors = compiled.resolve_priors({})
    source = render_stan_source(TEMPLATE_NAME, render_context(compiled, priors))
    stan_model, _ = compile_model(source)
    data = compiled.stan_data(_data())
    rng = np.random.default_rng(SEED)
    inits, py, tied = [], [], []
    for _ in range(50):
        params = compiled.sample_prior_params(priors, rng, {})
        ia, h = stan_inits_and_h(compiled, params, priors, {}, rng, data["T"])
        inits.append(ia)
        py.append(python_kf_loglik(compiled, params, data, h))
        tied.append(python_kf_loglik(compiled, {**params, "rho2": 1.0 - params["rho1"]}, data, h))
    ll = stan_kf_loglik_at_points(stan_model, data, [MirrorPoint(inits=i, loglik_python=float("nan")) for i in inits], seed=SEED)
    py = np.asarray(py)
    diffs = np.abs(ll - py)
    assert np.all(np.isfinite(ll)) and np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(py))), np.max(diffs)
    # the weights are free: imposing the HLW tie rho2 = 1 - rho1 moves the density
    assert np.min(np.abs(py - np.asarray(tied))) > 1e-6
    print(f"#19 authored mirror max |diff| {np.max(diffs):.2e}")


def test_fit_with_the_v3a_pc(tmp_path: Path) -> None:
    df = _data()
    spec = mtk.spec("authored", options=pc_model(),
                    data={"file": "dataframe.csv", "date_column": "date", "mapping": {"y": "y", "p": "p"}},
                    sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                    outputs={"smoother_draws": {"thin": 10}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    draws = run.outputs().compute("states").states["ystar"]
    assert np.all(np.isfinite(draws))
