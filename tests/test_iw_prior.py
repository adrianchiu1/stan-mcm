"""E7/IG -- the inverse-gamma (df, mode) prior on a shock VARIANCE
(DECISIONS.md 2026-12-05): the scalar case of the inverse-Wishart that the
Del Negro, Giannone, Giannoni & Tambalotti world-real-rate package puts on
its trend-innovation covariance (``CovarianceDraw.m``: scale = mode *
(df + n + 1), "From mode to scale").

Gated here: the (df, mode) -> Stan ``inv_gamma(alpha, beta)`` mapping
(analytic mode = ``mode``; the density equals the p = 1 inverse-Wishart's);
PRIOR-PREDICTIVE checks on both sides -- the Python prior sampler and the
STAMPED Stan statement (sampled prior-only with NUTS) reproduce the
analytic mode and quantiles of the variance; schema rules.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from specs.schema.authored import AuthoredOptions, InvGammaPrior, inv_gamma_alpha_beta

CASES = [(100.0, 0.01), (10.0, 0.25), (4.0, 1.0)]
PROBS = np.array([0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])


def _options(prior: dict, **kw) -> dict:
    base = {
        "name": "ig_ll", "observables": ["y"],
        "equations": {"measurement": ["y = tau + e"], "transition": ["tau = tau[-1] + eta"]},
        "parameters": {"s_eta": prior, "s_e": {"dist": "half_normal", "sd": 1.0}},
        "shocks": {"eta": {"sd": "s_eta"}, "e": {"sd": "s_e"}},
        "initial_state": {"tau": {"mean": 0.0, "sd": 5.0}},
    }
    base.update(kw)
    return base


@pytest.mark.parametrize("df, mode", CASES)
def test_mapping_mode_and_scalar_inverse_wishart(df: float, mode: float) -> None:
    a, b = inv_gamma_alpha_beta(df, mode)
    assert a == df / 2.0 and b == mode * (df + 2.0) / 2.0
    ig = stats.invgamma(a, scale=b)
    assert b / (a + 1.0) == pytest.approx(mode, rel=1e-15)  # analytic IG mode
    grid = np.linspace(0.2 * mode, 5 * mode, 400)
    assert grid[np.argmax(ig.pdf(grid))] == pytest.approx(mode, rel=0.02)
    # p = 1 inverse-Wishart IW(df, S = mode * (df + p + 1)) is the same density.
    iw = stats.invwishart(df=df, scale=mode * (df + 2.0))
    assert np.allclose(iw.pdf(grid), ig.pdf(grid), rtol=1e-10)
    p = InvGammaPrior(dist="inv_gamma", df=df, mode=mode)
    assert (p.alpha, p.beta) == (a, b)


@pytest.mark.parametrize("df, mode", CASES)
def test_python_prior_sampler_matches_analytic_quantiles(df: float, mode: float) -> None:
    from macrotoolkit.authoring.compile import compile_model

    c = compile_model(_options({"dist": "inv_gamma", "df": df, "mode": mode}))
    priors = c.resolve_priors({})
    rng = np.random.default_rng(20261209)
    n = 100_000
    v = np.array([c.sample_prior_params(priors, rng)["s_eta"] ** 2 for _ in range(n)])
    a, b = inv_gamma_alpha_beta(df, mode)
    ig = stats.invgamma(a, scale=b)
    emp = np.quantile(v, PROBS)
    ana = ig.ppf(PROBS)
    # MC sd of a sample quantile: sqrt(p(1-p)/n) / f(q).
    se = np.sqrt(PROBS * (1 - PROBS) / n) / ig.pdf(ana)
    assert np.all(np.abs(emp - ana) < 5 * se), np.c_[PROBS, emp, ana, se]
    # KS against the analytic CDF.
    assert stats.kstest(v, ig.cdf).pvalue > 1e-3


def _stamped_prior_program(stmt: str) -> str:
    return (
        "parameters {\n  real<lower=0> s_eta;\n}\n"
        f"model {{\n  {stmt}\n}}\n"
        "generated quantities {\n  real v = square(s_eta);\n}\n"
    )


@pytest.mark.parametrize("df, mode", CASES)
def test_stamped_stan_statement_prior_predictive(df: float, mode: float) -> None:
    """The EXACT statement the authored template stamps, sampled
    prior-only with NUTS: the variance's quantiles match the analytic IG
    (tolerance from the draws' effective sample size) -- this checks the
    Jacobian term, without which the sampled variance would be wrong."""
    from macrotoolkit.authoring.stan import _prior_stmt
    from macrotoolkit.render import compile_model as compile_stan

    stmt = _prior_stmt("s_eta", {"dist": "inv_gamma", "df": df, "mode": mode})
    model, _ = compile_stan(_stamped_prior_program(stmt))
    fit = model.sample(chains=4, parallel_chains=1, iter_warmup=1000, iter_sampling=5000, seed=20261210, show_progress=False)
    v = fit.stan_variable("v")
    a, b = inv_gamma_alpha_beta(df, mode)
    ig = stats.invgamma(a, scale=b)
    ana = ig.ppf(PROBS)
    emp = np.quantile(v, PROBS)
    ess = float(fit.summary().loc["v", [c for c in fit.summary().columns if c.lower().startswith("ess_bulk")][0]])
    se = np.sqrt(PROBS * (1 - PROBS) / ess) / ig.pdf(ana)
    print(f"IG(df={df}, mode={mode}) Stan prior check: ESS {ess:.0f}; quantiles emp {np.round(emp, 6)} vs analytic {np.round(ana, 6)}")
    assert np.all(np.abs(emp - ana) < 5 * se), np.c_[PROBS, emp, ana, se]
    # Mode: a kernel-density peak of the sampled variance (bandwidth 0.1 of the
    # analytic interquartile range) sits within 0.2 IQR of the analytic mode.
    # A sanity check only: the quantile test above is the one that detects a
    # missing Jacobian. (The first version used a 120-bin histogram argmax,
    # which is too noisy: iid draws from the analytic IG(100, 0.01) itself miss
    # by up to 0.00022 against a bound of 0.00032. Over seeds 1, 2, 3 and
    # 20261210 and all three cases, this estimator misses by at most 0.102 IQR.
    # DECISIONS.md, E7.)
    iqr = ig.ppf(0.75) - ig.ppf(0.25)
    grid = np.linspace(ig.ppf(0.01), ig.ppf(0.9), 2001)
    peak = grid[np.argmax(stats.gaussian_kde(v, bw_method=0.1 * iqr / np.std(v))(grid))]
    assert abs(peak - mode) < 0.2 * iqr, (peak, mode)


def test_stamp_text() -> None:
    from macrotoolkit.authoring.stan import _prior_stmt

    stmt = _prior_stmt("s_eta", {"dist": "inv_gamma", "df": 100.0, "mode": 0.01})
    assert stmt.startswith("target += inv_gamma_lpdf(square(s_eta) | 50.0, 0.51) + log(2 * s_eta);")


def test_schema_rules() -> None:
    o = AuthoredOptions.model_validate(_options({"dist": "inv_gamma", "df": 100, "mode": 0.01}))
    assert o.bounds()["s_eta"] == (0.0, None)
    assert o.prior_table()["s_eta"] == {"dist": "inv_gamma", "df": 100.0, "mode": 0.01}
    # Not a shock scale -> rejected.
    bad = _options({"dist": "half_normal", "sd": 0.3})
    bad["parameters"]["b"] = {"dist": "inv_gamma", "df": 10, "mode": 0.1}
    bad["equations"]["measurement"] = ["y = b*tau + e"]
    with pytest.raises(ValueError, match="only be declared on a parameter used as some shock's 'sd'"):
        AuthoredOptions.model_validate(bad)
    with pytest.raises(ValueError):
        AuthoredOptions.model_validate(_options({"dist": "inv_gamma", "df": 0, "mode": 0.01}))
    with pytest.raises(ValueError):
        AuthoredOptions.model_validate(_options({"dist": "inv_gamma", "df": 10, "mode": -1}))
    # Overrides: df/mode are fields; the family is structure.
    from macrotoolkit.authoring.compile import compile_model

    c = compile_model(o)
    assert c.resolve_priors({"s_eta": {"mode": 0.04}})["s_eta"] == {"dist": "inv_gamma", "df": 100.0, "mode": 0.04}
    with pytest.raises(ValueError, match="structure"):
        c.resolve_priors({"s_eta": {"dist": "half_normal"}})
    # The half_normal and truncated-normal options are untouched.
    AuthoredOptions.model_validate(_options({"dist": "half_normal", "sd": 0.3}))
