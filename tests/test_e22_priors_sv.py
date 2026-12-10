"""Issue #22: the prior and SV forms HLW-SV-V3a uses --

* inverse-gamma priors on VARIANCES, with a shock declared by its variance
  parameter (``var:``);
* dependent truncation bounds (``a1`` in (a2 - 1, 1 - a2); ``rho1 <
  fmin(1, 1 - rho2)``), declared after the parameters they reference and
  sampled by joint rejection;
* fixed-start SV (``h0: fixed``: h_0 = mu_h0 exactly) with the prior on the
  walk's variance (``var_h``: inverse gamma), and the ``log_var`` anchor
  (ln Var of the levels over the first N estimation rows);
* per-slot initial states (``slots``) with ``presample`` and ``mean_diff``
  means.

Every new field is omitted from the serialization at its default, so
existing models keep their identity (tests/test_authored_hashes_pinned.py
and the render pins are the identity gate). Ladder here: declarations and
refusals; the data rules against direct computation; the rendered program
against the Python mirror at 50 prior draws; the Python prior sampler
against the target densities; a fit; and the pre-registered recovery and
SBC (constants in DECISIONS.md, registered before any run).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from macrotoolkit import api as mtk
from macrotoolkit import authoring as au
from macrotoolkit.authoring.family import python_kf_loglik, stan_inits_and_h
from macrotoolkit.authoring.stan import TEMPLATE_NAME, render_context
from macrotoolkit.qc import MirrorPoint, stan_kf_loglik_at_points
from macrotoolkit.render import compile_model, render_stan_source

pytestmark = pytest.mark.authored

SEED = 20261230
IS = "y = ystar + a1*(y[-1] - ystar[-1]) + a2*(y[-2] - ystar[-2]) + e_is"
PC = "p = k + rho1*p[-1] + rho2*p[-2] + b*(y[-1] - ystar[-1]) + e_pi"


def gate_model(*, h0_is: float | dict = float(np.log(0.5)), slots: bool = False) -> au.Model:
    """The #22 gate model: an HLW-shaped IS / PC pair carrying every #22
    form -- inverse-gamma variances on three constant shocks, dependent
    bounds on (a1, a2) and (rho1, rho2), fixed-start SV with an
    inverse-gamma walk variance on the IS shock."""
    init = ({"ystar": au.init_slots((au.presample("y", 1), 2.0), (au.presample("y", 2), 2.0), (au.presample("y", 2), 2.0)),
             "g": au.init_slots((au.mean_diff("y", 20, 4.0), 0.7))}
            if slots else {"ystar": au.init(0.0, 2.0), "g": au.init(2.0, 0.7)})
    return au.Model(
        "e22_gate", observables=["y", "p"],
        measurement=[IS, PC],
        transition=["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g"],
        parameters={
            "a1": au.normal(1.2, 0.3, lower="a2 - 1", upper="1 - a2"),
            "a2": au.normal(-0.3, 0.3, lower=-1.0, upper=1.0),
            "k": au.normal(0.0, 0.5),
            "rho1": au.normal(0.5, 0.2, lower=-1.0, upper=[1.0, "1 - rho2"]),
            "rho2": au.normal(0.2, 0.2, lower=-1.0, upper=1.0),
            "b": au.normal(0.1, 0.1, lower=0.0),
            "v_ys": au.inv_gamma(3.0, 0.5), "v_g": au.inv_gamma(3.0, 0.02), "v_pi": au.inv_gamma(3.0, 1.0),
        },
        shocks={"eta": au.variance_shock("v_ys"), "e_g": au.variance_shock("v_g"), "e_pi": au.variance_shock("v_pi"),
                "e_is": au.sv(mu_h0=h0_is, var_h=au.inv_gamma(3.0, 0.045), h0="fixed")},
        initial_state=init,
    )


def _data(T: int = 120, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = 2.0 + np.cumsum(rng.normal(0, 0.05, T))
    ystar = 500.0 + np.cumsum(np.concatenate([[0.0], g[:-1] / 4]) + rng.normal(0, 0.4, T))
    gap, p = np.zeros(T), np.zeros(T)
    for t in range(2, T):
        gap[t] = 1.2 * gap[t - 1] - 0.3 * gap[t - 2] + rng.normal(0, 0.6 if t < 70 else 1.2)
        p[t] = 0.5 * p[t - 1] + 0.2 * p[t - 2] + 0.1 * gap[t - 1] + rng.normal(0, 0.8)
    return pd.DataFrame({"date": pd.period_range("1990Q1", periods=T, freq="Q").to_timestamp(), "y": ystar + gap, "p": p})


# ---------------------------------------------------------------------------
# Declarations, refusals, identity
# ---------------------------------------------------------------------------


def _kw(**over):
    m = gate_model()
    o = m.options
    base = {"name": o.name, "observables": list(o.observables), "measurement": [IS, PC],
            "transition": ["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g"],
            "parameters": {k: v.model_dump(mode="json", exclude_none=True) for k, v in o.parameters.items()},
            "shocks": {k: v.model_dump(mode="json", exclude_none=True) for k, v in o.shocks.items()},
            "initial_state": {k: v.model_dump(mode="json") for k, v in o.initial_state.items()}}
    base.update(over)
    return base


def test_declarations_validate_and_serialize_without_unused_fields() -> None:
    m = gate_model()
    d = m.to_dict()
    assert d["shocks"]["eta"] == {"sd": None, "sv": None, "var": "v_ys"}
    assert d["shocks"]["e_is"]["sv"]["h0"] == "fixed" and d["shocks"]["e_is"]["sv"]["var_h"]["dist"] == "inv_gamma"
    assert "sigma_h" not in d["shocks"]["e_is"]["sv"] and "h0_sd" not in d["shocks"]["e_is"]["sv"]
    # a saved spec re-loads to the same options (the run store reads spec.yaml back)
    from specs.schema.authored import AuthoredOptions

    assert AuthoredOptions.model_validate(d).model_dump(mode="json") == m.options.model_dump(mode="json")
    assert d["parameters"]["a1"]["lower"] == "a2 - 1" and d["parameters"]["rho1"]["upper"] == [1.0, "1 - rho2"]
    # the pre-#22 forms serialize exactly as before (no var / h0 / var_h / slots keys)
    old = au.Model("old", observables=["y"], measurement=["y = tau + e"], transition=["tau = tau[-1] + eta"],
                   parameters={"s": au.half_normal(1.0)}, shocks={"e": au.shock("s"), "eta": au.sv()},
                   initial_state={"tau": au.init(0.0, 1.0)}).to_dict()
    assert old["shocks"]["e"] == {"sd": "s", "sv": None}
    assert set(old["shocks"]["eta"]["sv"]) == {"sigma_h", "h0_sd", "mu_h0"}
    assert old["initial_state"]["tau"] == {"mean": 0.0, "sd": 1.0}
    c = m.compiled()
    assert c.param_names[-1] == "v_h_e_is" and c.shock_variance_expr("eta") == "v_ys"
    assert "mu_h0_e_is" not in c.prior_table and c.prior_table["v_h_e_is"] == {"dist": "inv_gamma", "alpha": 3.0, "beta": 0.045}
    assert c.options.parameter_order()[:2] == ["a2", "a1"]
    assert c.options.parameter_order().index("rho1") > c.options.parameter_order().index("rho2")


@pytest.mark.parametrize("change, match", [
    ({"shocks": {"eta": {"var": "nope"}}, "drop": "v_ys"}, "nope"),
    ({"shocks": {"eta": {"var": "q"}}, "drop": "v_ys", "parameters": {"q": {"dist": "normal", "mu": 0, "sd": 1}}}, "must be a positive parameter"),
    ({"shocks": {"eta": {"sd": "v_ys", "var": "v_ys"}}}, "exactly one of"),
    ({"parameters": {"a1": {"dist": "normal", "mu": 0, "sd": 1, "lower": "zz - 1"}}}, "must be other declared parameters"),
    ({"parameters": {"a1": {"dist": "normal", "mu": 0, "sd": 1, "lower": "a1 - 1"}}}, "must be other declared parameters"),
    ({"parameters": {"a1": {"dist": "normal", "mu": 0, "sd": 1, "upper": "1 - a2"},
                     "a2": {"dist": "normal", "mu": 0, "sd": 1, "upper": "1 - a1"}}}, "form a cycle"),
    ({"parameters": {"a1": {"dist": "normal", "mu": 0, "sd": 1, "upper": "1 - y[-1]"}}}, "may not reference lagged series"),
    ({"parameters": {"a1": {"dist": "normal", "mu": 0, "sd": 1, "upper": "1 -"}}}, "bound"),
    ({"shocks": {"e_is": {"sv": {"var_h": {"dist": "inv_gamma", "alpha": 1, "beta": 1}, "sigma_h": {"dist": "half_normal", "sd": 0.2}}}}}, "declares its walk's prior once"),
    ({"shocks": {"e_is": {"sv": {"h0": "fixed", "h0_sd": 2.0}}}}, "has no h_0 prior"),
    ({"initial_state": {"ystar": {"slots": [{"mean": 0.0, "sd": 1.0}]}, "g": {"mean": 0.0, "sd": 1.0}}}, "gives 1 slot"),
    ({"initial_state": {"ystar": {"slots": [{"mean": {"presample": "q", "lag": 1}, "sd": 1.0}] * 3}, "g": {"mean": 0.0, "sd": 1.0}}}, "is not an observable"),
    ({"initial_state": {"ystar": {"mean": 0.0, "sd": 1.0, "slots": [{"mean": 0.0, "sd": 1.0}] * 3}, "g": {"mean": 0.0, "sd": 1.0}}}, "not both"),
])
def test_refusals(change, match) -> None:
    from specs.schema.authored import AuthoredOptions

    kw = _kw()
    change = dict(change)
    drop = change.pop("drop", None)
    if drop:
        kw["parameters"] = {k: v for k, v in kw["parameters"].items() if k != drop}
    for key, val in change.items():
        if key in ("shocks", "parameters"):
            kw[key] = {**kw[key], **val}
        else:
            kw[key] = val
    raw = {"name": kw["name"], "observables": kw["observables"],
           "equations": {"measurement": kw["measurement"], "transition": kw["transition"]},
           "parameters": kw["parameters"], "shocks": kw["shocks"], "initial_state": kw["initial_state"]}
    with pytest.raises(ValueError, match=match):
        AuthoredOptions.model_validate(raw)


# ---------------------------------------------------------------------------
# Data rules
# ---------------------------------------------------------------------------


def test_slot_means_and_the_log_var_anchor_from_the_data() -> None:
    c = gate_model(h0_is=au.log_var("p", 40), slots=True).compiled()
    df = _data()
    s = c.series_arrays(df)
    L = c.lag_depth
    assert L == 2
    xi00, P00 = c.initial_state(s)
    labels = list(c.meta.state_labels)
    y = df["y"].to_numpy()
    assert xi00[labels.index(("ystar", 0))] == y[L - 1] and xi00[labels.index(("ystar", -1))] == y[L - 2]
    g0 = 4.0 * float(pd.Series(y).diff().iloc[L : L + 20].mean())
    assert xi00[labels.index(("g", 0))] == pytest.approx(g0, abs=1e-12)
    assert xi00[labels.index(("ystar", -2))] == y[L - 2]
    np.testing.assert_allclose(np.diag(P00), [4.0, 4.0, 4.0, 0.49])
    anchor = c.anchors(s)["mu_h0_e_is"]
    assert anchor == pytest.approx(float(np.log(pd.Series(df["p"].to_numpy()[L : L + 40]).var())), abs=1e-14)
    too_deep = au.Model("deep", observables=["y"], measurement=["y = tau + e"], transition=["tau = tau[-1] + eta"],
                        parameters={"s": au.half_normal(1.0), "q": au.half_normal(1.0)},
                        shocks={"e": au.shock("s"), "eta": au.shock("q")},
                        initial_state={"tau": au.init_slots((au.presample("y", 1), 1.0))}).compiled()
    with pytest.raises(ValueError, match="needs 1 pre-sample rows"):
        too_deep.initial_state(too_deep.series_arrays(df))
    short = gate_model(h0_is=au.log_var("p", 400)).compiled()
    with pytest.raises(ValueError, match="needs 400 estimation rows"):
        short.anchors(short.series_arrays(df))


# ---------------------------------------------------------------------------
# The prior sampler against the target densities
# ---------------------------------------------------------------------------


def test_prior_sampler_matches_the_stamped_priors() -> None:
    c = gate_model().compiled()
    priors = c.resolve_priors({})
    rng = np.random.default_rng(SEED)
    pts = [c.sample_prior_params(priors, rng, {"mu_h0_e_is": -0.7}) for _ in range(4000)]
    col = {k: np.array([p[k] for p in pts]) for k in pts[0]}
    for name in ("v_ys", "v_g", "v_pi", "v_h_e_is"):
        e = priors[name]
        assert stats.kstest(col[name], stats.invgamma(e["alpha"], scale=e["beta"]).cdf).pvalue > 1e-3, name
    np.testing.assert_array_equal(col["sigma_h_e_is"], np.sqrt(col["v_h_e_is"]))
    assert np.all(col["h0_e_is"] == -0.7)
    a1, a2, r1, r2 = col["a1"], col["a2"], col["rho1"], col["rho2"]
    assert np.all((a1 > a2 - 1) & (a1 < 1 - a2) & (np.abs(a2) < 1))
    assert np.all((r1 > -1) & (r1 < np.minimum(1, 1 - r2)) & (np.abs(r2) < 1))
    # joint truncation: (a1, a2) is the product of the two normals restricted to the region
    # -- a2's marginal is reweighted by the region's a1-mass, checked against quadrature
    grid = np.linspace(-0.999, 0.999, 4001)
    mass = stats.norm(1.2, 0.3).cdf(1 - grid) - stats.norm(1.2, 0.3).cdf(grid - 1)
    dens = stats.norm(-0.3, 0.3).pdf(grid) * mass
    dens /= np.trapezoid(dens, grid)
    mean_a2 = float(np.trapezoid(grid * dens, grid))
    assert abs(np.mean(a2) - mean_a2) < 4 * np.std(a2) / np.sqrt(len(a2)), (np.mean(a2), mean_a2)


def test_simulators_draw_a_var_shock_with_sd_sqrt_v() -> None:
    """A ``var:`` shock's parameter is a variance everywhere a simulator
    reads it (the dataset simulator behind recovery and SBC, the forecast
    and prior-predictive noise, the IRF size): sd = sqrt(v), not v.
    v < 1 and v > 1 are both used, so the wrong reading fails either way."""
    from macrotoolkit.authoring.results import DrawMatrices, irf_shock_size
    from macrotoolkit.authoring.validation import simulate_dataset

    m = au.Model("e22_var_sim", observables=["y"], measurement=["y = tau + e"], transition=["tau = tau[-1] + eta"],
                 parameters={"v_e": au.inv_gamma(3.0, 2.0), "v_eta": au.inv_gamma(3.0, 0.02)},
                 shocks={"e": au.variance_shock("v_e"), "eta": au.variance_shock("v_eta")},
                 initial_state={"tau": au.init(0.0, 1.0)})
    c = m.compiled()
    params = {"v_e": 4.0, "v_eta": 0.01}
    data, states = simulate_dataset(c, params, np.random.default_rng(SEED), 20_000, xi00=np.zeros(1), P00=np.zeros((1, 1)),
                                    return_states=True)
    tau = states[:, 0]
    assert np.std(np.diff(tau)) == pytest.approx(0.1, rel=0.03)
    assert np.std(data["y"] - tau) == pytest.approx(2.0, rel=0.03)
    dm = DrawMatrices(F=c.build_F(params), Q=c.build_Q(params), A=c.build_A(params), Z=c.build_Z(params), R=c.build_R(params),
                      extras=dict(params))
    assert irf_shock_size(c, "eta", dm, "end_of_sample") == pytest.approx(0.1)
    assert c.shock_sd("e", params) == 2.0 and c.shock_sd("eta", params) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# The rendered program vs the Python mirror
# ---------------------------------------------------------------------------


def test_rendered_program_mirrors_python() -> None:
    c = gate_model(h0_is=au.log_var("p", 40), slots=True).compiled()
    priors = c.resolve_priors({})
    source = render_stan_source(TEMPLATE_NAME, render_context(c, priors))
    for text in ("real<lower=a2 - 1.0, upper=1.0 - a2> a1;", "upper=fmin(1.0, 1.0 - rho2)> rho1;",
                 "v_ys ~ inv_gamma(3.0, 0.5);", "mu_h0_e_is, sqrt(v_h_e_is), nu_e_is);", "Q[1, 1] = v_ys;"):
        assert text in source, text
    assert "h0_e_is_raw" not in source and source.index(" a2;") < source.index(" a1;")
    stan_model, _ = compile_model(source)
    df = _data()
    data = c.stan_data(df)
    anchors = c.anchors(c.series_arrays(df))
    rng = np.random.default_rng(SEED)
    inits, py = [], []
    for _ in range(50):
        params = c.sample_prior_params(priors, rng, anchors)
        ia, h = stan_inits_and_h(c, params, priors, anchors, rng, data["T"])
        assert "h0_e_is_raw" not in ia
        inits.append(ia)
        py.append(python_kf_loglik(c, params, data, h))
    ll = stan_kf_loglik_at_points(stan_model, data, [MirrorPoint(inits=i, loglik_python=float("nan")) for i in inits], seed=SEED)
    py = np.asarray(py)
    diffs = np.abs(ll - py)
    assert np.all(np.isfinite(ll)) and np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(py))), np.max(diffs)
    print(f"#22 authored mirror max |diff| {np.max(diffs):.2e}")


def test_fit_with_the_22_forms(tmp_path: Path) -> None:
    df = _data()
    spec = mtk.spec("authored", options=gate_model(h0_is=au.log_var("p", 40), slots=True),
                    data={"file": "dataframe.csv", "date_column": "date", "mapping": {"y": "y", "p": "p"}},
                    sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                    outputs={"smoother_draws": {"thin": 20}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    post = run.idata.posterior
    a1, a2 = np.asarray(post["a1"]).ravel(), np.asarray(post["a2"]).ravel()
    assert np.all((a1 > a2 - 1) & (a1 < 1 - a2))
    assert "h0_e_is_raw" not in post and "v_h_e_is" in post
    run.outputs().compute("states")
    run.outputs().compute("prior_predictive")


# ---------------------------------------------------------------------------
# Recovery and SBC (pre-registered in DECISIONS.md before any run)
# ---------------------------------------------------------------------------

#: Pre-registered constants (DECISIONS.md, 2026-12-10, #22).
RECOVERY_T = 160
RECOVERY_N = 20
RECOVERY_SEED_BASE = 20261231
SBC_T = 100
SBC_N = 100
SBC_SEED_BASE = 20270101
SBC_RANK_DRAWS = 99
SBC_BINS = 10
SBC_P_FLOOR = 0.001
SBC_DIVERGENCE_CEILING = 100  # 0.1% of 100 x 1,000 post-warmup draws
DESIGN_H0_IS = float(np.log(0.5))


def _design_state():
    c = gate_model().compiled()
    labels = c.meta.state_labels
    xi00 = np.array([2.0 if name == "g" else 0.0 for name, _ in labels])
    P00 = np.diag([4.0 if name == "ystar" else 0.49 for name, _ in labels])
    return xi00, P00


def _spec():
    return mtk.spec("authored", options=gate_model(),
                    data={"file": "dataframe.csv", "date_column": "date", "mapping": {"y": "y", "p": "p"}})


def _recovery_design(n: int, **sampler):
    from macrotoolkit.authoring.validation import recovery_design

    xi00, P00 = _design_state()
    return recovery_design(_spec(), name="e22_recovery", T=RECOVERY_T, xi00=xi00, P00=P00, n_datasets=n,
                           seed_base=RECOVERY_SEED_BASE, anchors={"mu_h0_e_is": DESIGN_H0_IS}, **sampler)


def _sbc_design(n: int, **sampler):
    from macrotoolkit.authoring.validation import sbc_design

    xi00, P00 = _design_state()
    return sbc_design(_spec(), name="e22_sbc", T=SBC_T, xi00=xi00, P00=P00, n_replications=n,
                      rank_draws=SBC_RANK_DRAWS, rank_bins=SBC_BINS, seed_base=SBC_SEED_BASE,
                      anchors={"mu_h0_e_is": DESIGN_H0_IS}, **sampler)


def test_designs_rank_the_new_parameters_and_skip_the_fixed_h0() -> None:
    sbc = _sbc_design(2, chains=2, iter_warmup=100, iter_sampling=100)
    assert "v_h_e_is" in sbc.param_labels and "h0_e_is" not in sbc.param_labels
    rng = np.random.default_rng(0)
    truth = sbc.draw_prior(rng)
    ds = sbc.simulate(truth, rng)
    data = sbc.stan_data(ds)
    assert data["mu_h0_e_is"] == DESIGN_H0_IS and data["T"] == SBC_T


@pytest.mark.slow
def test_recovery_gate(tmp_path: Path) -> None:
    from macrotoolkit.validation.recovery import evaluate_recovery, run_recovery, write_coverage_csv

    design = _recovery_design(RECOVERY_N, chains=2, iter_warmup=500, iter_sampling=500)
    res = run_recovery(design)
    verdict, reasons, metrics = evaluate_recovery(design, res)
    write_coverage_csv(tmp_path / "coverage.csv", design, res)
    print(f"#22 recovery: {verdict} {metrics} {reasons}")
    assert verdict == "PASS", reasons


@pytest.mark.slow
def test_sbc_gate(tmp_path: Path) -> None:
    from macrotoolkit.validation.sbc import chi2_pvalues, run_sbc

    design = _sbc_design(SBC_N, chains=2, iter_warmup=500, iter_sampling=500)
    res = run_sbc(design, tmp_path / "sbc")
    pvals = chi2_pvalues(design, res.ranks)
    div = int(sum(res.divergences))
    print(f"#22 SBC: p-values {pvals}; divergences {div}")
    assert all(p >= SBC_P_FLOOR for p in pvals.values()), pvals
    assert div <= SBC_DIVERGENCE_CEILING, div
