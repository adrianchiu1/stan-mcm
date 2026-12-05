"""E8 -- the inverse-Wishart (df, mode) prior on a shock block's covariance
and the truncated-normal prior on a shock scale: prior checks on BOTH
sides, as pre-registered in DECISIONS.md 2026-12-05 (E8), in the E7
prior-test style (``tests/test_iw_prior.py``).

The IW prior is IW_p(df, S) with S = mode * (df + p + 1) (the Del Negro et
al. package's "from mode to scale"), so its mode is exactly ``mode``.

Analytic: the mapping; the analytic density's mode is ``mode`` (a local
maximum against random symmetric perturbations); for p = 1 the IW and IG
densities agree and the block's scale is 2 x the ``inv_gamma`` beta;
Stan's ``inv_wishart_lpdf`` of a 1x1 matrix equals ``inv_gamma_lpdf``.

Sampled (Python sampler, 100,000 iid draws; the STAMPED Stan statement,
NUTS 4 x 1000/5000): (i) each marginal variance against IG((df-p+1)/2,
S_aa/2) -- quantiles within 5 Monte Carlo sd (+ KS on the iid side); (ii)
the Wishart moments of W = Sigma^-1 (E W = df S^-1, Var W_ij = df (V_ij^2
+ V_ii V_jj)); (iii) each correlation against a 200,000-draw
``scipy.stats.invwishart`` reference; (iv) for p = 1 only, E7's robust
kernel-density mode check. For p >= 2 the joint mode is checked
analytically, not estimated from draws (see the DECISIONS entry).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from specs.schema.authored import inv_gamma_alpha_beta, inv_wishart_mode_matrix, inv_wishart_scale

PROBS = np.array([0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])
CASES = {
    "A": (10.0, [0.25]),
    "B": (10.0, [0.04, 0.01]),
    "C": (6.0, [[1.0, 0.5], [0.5, 2.0]]),
    "D": (100.0, [[0.01, 0.004, -0.002], [0.004, 0.02, 0.0], [-0.002, 0.0, 0.015]]),
}
N_PY = 100_000
PY_SEED = 20261401
REF_SEED = 20261402
STAN_SEED = 20261403
TN_SEED = 20261404
TN_CASES = [(0.114, 0.02), (0.1, 0.2)]


def _S(df, mode) -> np.ndarray:
    return np.asarray(inv_wishart_scale(df, mode), dtype=np.float64)


def _reference(df, mode, n=200_000) -> np.ndarray:
    S = _S(df, mode)
    draws = stats.invwishart(df=df, scale=S).rvs(size=n, random_state=np.random.default_rng(REF_SEED))
    return np.asarray(draws).reshape(n, S.shape[0], S.shape[0])


def _corr(draws: np.ndarray, a: int, b: int) -> np.ndarray:
    return draws[:, a, b] / np.sqrt(draws[:, a, a] * draws[:, b, b])


def _quantile_check(emp, ana, dens, n_eff) -> np.ndarray:
    se = np.sqrt(PROBS * (1 - PROBS) / n_eff) / dens
    ok = np.abs(emp - ana) < 5 * se
    assert np.all(ok), np.c_[PROBS, emp, ana, se]
    return se


# ---------------------------------------------------------------------------
# Analytic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(CASES))
def test_mapping_and_analytic_mode(case: str) -> None:
    df, mode = CASES[case]
    M = np.asarray(inv_wishart_mode_matrix(mode))
    p = M.shape[0]
    S = _S(df, mode)
    assert np.array_equal(S, M * (df + p + 1.0))
    assert np.allclose(S / (df + p + 1), M, rtol=1e-15)
    iw = stats.invwishart(df=df, scale=S)
    rng = np.random.default_rng(20261413)
    at_mode = iw.logpdf(M) if p > 1 else iw.logpdf(M[0, 0])
    for _ in range(200):
        E = rng.normal(size=(p, p))
        E = 0.5 * (E + E.T)
        X = M + 1e-3 * np.abs(M).max() * E
        if np.min(np.linalg.eigvalsh(X)) <= 0:
            continue
        assert (iw.logpdf(X) if p > 1 else iw.logpdf(X[0, 0])) < at_mode


def test_p1_reduces_to_the_inverse_gamma_mapping() -> None:
    for df, mode in [(100.0, 0.01), (10.0, 0.25), (4.0, 1.0)]:
        a, b = inv_gamma_alpha_beta(df, mode)
        S = _S(df, [mode])
        assert S.shape == (1, 1) and S[0, 0] == pytest.approx(2.0 * b, rel=1e-15) and df / 2.0 == a
        grid = np.linspace(0.2 * mode, 5 * mode, 400)
        assert np.allclose(stats.invwishart(df=df, scale=S[0, 0]).pdf(grid), stats.invgamma(a, scale=b).pdf(grid), rtol=1e-10)
        # Diagonal vector and 1x1 matrix modes are the same prior.
        assert np.array_equal(_S(df, [mode]), _S(df, [[mode]]))


def test_stan_inv_wishart_1x1_equals_inv_gamma_lpdf() -> None:
    from macrotoolkit.render import compile_model as compile_stan

    prog = (
        "data { int N; vector[N] v; real df; real S; }\n"
        "generated quantities {\n  vector[N] d;\n"
        "  for (i in 1:N) d[i] = inv_wishart_lpdf(rep_matrix(v[i], 1, 1) | df, rep_matrix(S, 1, 1))"
        " - inv_gamma_lpdf(v[i] | df / 2, S / 2);\n}\n"
    )
    model, _ = compile_stan(prog)
    for df, mode in [(100.0, 0.01), (10.0, 0.25), (4.0, 1.0)]:
        S = float(_S(df, [mode])[0, 0])
        v = np.linspace(0.2 * mode, 5 * mode, 20)
        fit = model.sample(data={"N": 20, "v": v, "df": df, "S": S}, fixed_param=True, chains=1, iter_sampling=1, sig_figs=18,
                           show_progress=False, seed=1)
        d = np.asarray(fit.stan_variable("d")).reshape(-1)
        print(f"p=1 lpdf identity at (df={df}, mode={mode}): max |IW - IG| = {np.max(np.abs(d)):.2e}")
        assert np.max(np.abs(d)) < 1e-12


# ---------------------------------------------------------------------------
# Python sampler
# ---------------------------------------------------------------------------


def _python_draws(df, mode, n=N_PY) -> np.ndarray:
    from macrotoolkit.authoring.compile import draw_inv_wishart

    S = _S(df, mode)
    rng = np.random.default_rng(PY_SEED)
    return np.stack([draw_inv_wishart(df, S, rng) for _ in range(n)])


def _marginal_ig(df, S, a):
    p = S.shape[0]
    return stats.invgamma((df - p + 1) / 2.0, scale=S[a, a] / 2.0)


def _wishart_check(draws: np.ndarray, df, S, n_eff) -> None:
    V = np.linalg.inv(S)
    W = np.linalg.inv(draws)
    p = S.shape[0]
    for i in range(p):
        for j in range(i, p):
            n_ij = n_eff[i][j] if isinstance(n_eff, list) else n_eff
            sd = np.sqrt(df * (V[i, j] ** 2 + V[i, i] * V[j, j]) / n_ij)
            assert abs(W[:, i, j].mean() - df * V[i, j]) < 5 * sd, (i, j, W[:, i, j].mean(), df * V[i, j], sd)


@pytest.mark.parametrize("case", sorted(CASES))
def test_python_sampler_matches_the_analytic_iw(case: str) -> None:
    df, mode = CASES[case]
    S = _S(df, mode)
    p = S.shape[0]
    draws = _python_draws(df, mode)
    assert np.all(np.linalg.eigvalsh(draws) > 0)
    for a in range(p):
        ig = _marginal_ig(df, S, a)
        ana = ig.ppf(PROBS)
        _quantile_check(np.quantile(draws[:, a, a], PROBS), ana, ig.pdf(ana), N_PY)
        assert stats.kstest(draws[:, a, a], ig.cdf).pvalue > 1e-3
    _wishart_check(draws, df, S, N_PY)
    if p > 1:
        ref = _reference(df, mode)
        for a in range(p):
            for b in range(a + 1, p):
                assert stats.ks_2samp(_corr(draws, a, b), _corr(ref, a, b)).pvalue > 1e-3


def test_block_prior_sampler_is_the_compiled_models() -> None:
    """``CompiledModel.sample_prior_params`` draws a block through
    ``draw_inv_wishart`` at the RESOLVED (df, mode), carried as flat keys."""
    from e8_models import tr2_options
    from macrotoolkit.authoring.compile import compile_model, draw_inv_wishart

    c = compile_model(tr2_options())
    pri = c.resolve_priors({"Sig_tr": {"df": 12}})
    p = c.sample_prior_params(pri, np.random.default_rng(5))
    assert set(c.block_keys) <= set(p) and c.block_keys == ("Sig_tr[1,1]", "Sig_tr[1,2]", "Sig_tr[2,2]")
    rng = np.random.default_rng(5)
    for name in c.param_names:  # the scalar draws come first, in the same stream
        abs(rng.normal(0.0, pri[name]["sd"]))
    want = draw_inv_wishart(12.0, _S(12.0, pri["Sig_tr"]["mode"]), rng)
    assert np.array_equal(c.block_matrix(p, "Sig_tr"), want)


# ---------------------------------------------------------------------------
# The STAMPED Stan statement, prior-only with NUTS
# ---------------------------------------------------------------------------


def _stamped_program(p: int, stmt: str) -> str:
    corr = "".join(
        f"  real corr_{a}_{b} = Sigma[{a + 1}, {b + 1}] / sqrt(Sigma[{a + 1}, {a + 1}] * Sigma[{b + 1}, {b + 1}]);\n"
        for a in range(p) for b in range(a + 1, p)
    )
    return (
        f"parameters {{\n  cov_matrix[{p}] Sigma;\n}}\n"
        f"model {{\n  {stmt}\n}}\n"
        f"generated quantities {{\n  matrix[{p}, {p}] W = inverse_spd(Sigma);\n{corr}}}\n"
    )


def _ess(summary, name: str) -> float:
    col = [c for c in summary.columns if c.lower().startswith("ess_bulk")][0]
    return float(summary.loc[name, col])


@pytest.mark.parametrize("case", sorted(CASES))
def test_stamped_stan_statement_prior_predictive(case: str) -> None:
    from macrotoolkit.authoring.stan import _prior_stmt
    from macrotoolkit.render import compile_model as compile_stan

    df, mode = CASES[case]
    S = _S(df, mode)
    p = S.shape[0]
    stmt = _prior_stmt("Sigma", {"dist": "inv_wishart", "df": df, "mode": mode})
    assert stmt.startswith(f"Sigma ~ inv_wishart({df!r}, [[")
    model, _ = compile_stan(_stamped_program(p, stmt))
    fit = model.sample(chains=4, parallel_chains=1, iter_warmup=1000, iter_sampling=5000, seed=STAN_SEED, show_progress=False)
    summ = fit.summary()
    draws = np.asarray(fit.stan_variable("Sigma"))
    report = [f"IW case {case} (p={p}, df={df}) Stan prior check:"]
    for a in range(p):
        ig = _marginal_ig(df, S, a)
        ana = ig.ppf(PROBS)
        ess = _ess(summ, f"Sigma[{a + 1},{a + 1}]")
        emp = np.quantile(draws[:, a, a], PROBS)
        report.append(f"  Sigma[{a + 1},{a + 1}] ESS {ess:.0f}; quantiles {np.round(emp, 6)} vs analytic {np.round(ana, 6)}")
        _quantile_check(emp, ana, ig.pdf(ana), ess)
    n_eff = [[_ess(summ, f"W[{i + 1},{j + 1}]") for j in range(p)] for i in range(p)]
    _wishart_check(draws, df, S, n_eff)
    if p > 1:
        ref = _reference(df, mode)
        for a in range(p):
            for b in range(a + 1, p):
                r = _corr(ref, a, b)
                ana = np.quantile(r, PROBS)
                dens = stats.gaussian_kde(r[:20_000])(ana)
                ess = _ess(summ, f"corr_{a}_{b}")
                emp = np.quantile(np.asarray(fit.stan_variable(f"corr_{a}_{b}")), PROBS)
                report.append(f"  corr[{a + 1},{b + 1}] ESS {ess:.0f}; quantiles {np.round(emp, 4)} vs reference {np.round(ana, 4)}")
                _quantile_check(emp, ana, dens, ess)
    else:
        # E7's robust mode check (p = 1 only): a kernel-density peak of the
        # sampled variance within 0.2 IQR of the analytic mode.
        ig = _marginal_ig(df, S, 0)
        iqr = ig.ppf(0.75) - ig.ppf(0.25)
        v = draws[:, 0, 0]
        grid = np.linspace(ig.ppf(0.01), ig.ppf(0.9), 2001)
        peak = grid[np.argmax(stats.gaussian_kde(v, bw_method=0.1 * iqr / np.std(v))(grid))]
        report.append(f"  KDE mode {peak:.5f} vs analytic {mode[0]} ({abs(peak - mode[0]) / iqr:.3f} IQR)")
        assert abs(peak - mode[0]) < 0.2 * iqr, (peak, mode)
    print("\n".join(report))


# ---------------------------------------------------------------------------
# The truncated normal on a shock scale
# ---------------------------------------------------------------------------


def _tn_options(mu: float, sd: float) -> dict:
    return {
        "name": "tn_ll", "observables": ["y"],
        "equations": {"measurement": ["y = tau + e"], "transition": ["tau = tau[-1] + eta"]},
        "parameters": {"s_eta": {"dist": "normal", "mu": mu, "sd": sd, "lower": 0}, "s_e": {"dist": "half_normal", "sd": 1.0}},
        "shocks": {"eta": {"sd": "s_eta"}, "e": {"sd": "s_e"}},
        "initial_state": {"tau": {"mean": 0.0, "sd": 5.0}},
    }


def _truncnorm(mu, sd):
    return stats.truncnorm((0.0 - mu) / sd, np.inf, loc=mu, scale=sd)


@pytest.mark.parametrize("mu, sd", TN_CASES)
def test_truncated_normal_python_sampler(mu: float, sd: float) -> None:
    from macrotoolkit.authoring.compile import compile_model

    c = compile_model(_tn_options(mu, sd))
    pri = c.resolve_priors({})
    rng = np.random.default_rng(TN_SEED)
    v = np.array([c.sample_prior_params(pri, rng)["s_eta"] for _ in range(N_PY)])
    tn = _truncnorm(mu, sd)
    ana = tn.ppf(PROBS)
    _quantile_check(np.quantile(v, PROBS), ana, tn.pdf(ana), N_PY)
    assert v.min() > 0 and stats.kstest(v, tn.cdf).pvalue > 1e-3


@pytest.mark.parametrize("mu, sd", TN_CASES)
def test_truncated_normal_stamped_stan_statement(mu: float, sd: float) -> None:
    from macrotoolkit.authoring.compile import compile_model
    from macrotoolkit.authoring.stan import _param_decl, _prior_stmt
    from macrotoolkit.render import compile_model as compile_stan

    c = compile_model(_tn_options(mu, sd))
    pri = c.resolve_priors({})
    decl = _param_decl("s_eta", pri["s_eta"], c.bounds["s_eta"])
    stmt = _prior_stmt("s_eta", pri["s_eta"])
    assert decl == "real<lower=0.0> s_eta;" and stmt == f"s_eta ~ normal({mu!r}, {sd!r});"
    model, _ = compile_stan(f"parameters {{\n  {decl}\n}}\nmodel {{\n  {stmt}\n}}\n")
    fit = model.sample(chains=4, parallel_chains=1, iter_warmup=1000, iter_sampling=5000, seed=TN_SEED, show_progress=False)
    v = np.asarray(fit.stan_variable("s_eta"))
    ess = _ess(fit.summary(), "s_eta")
    tn = _truncnorm(mu, sd)
    ana = tn.ppf(PROBS)
    emp = np.quantile(v, PROBS)
    print(f"truncated normal ({mu}, {sd}) Stan prior check: ESS {ess:.0f}; quantiles {np.round(emp, 5)} vs analytic {np.round(ana, 5)}")
    _quantile_check(emp, ana, tn.pdf(ana), ess)
