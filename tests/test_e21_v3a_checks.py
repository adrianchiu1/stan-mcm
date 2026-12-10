"""Issue #21 (check): the rest of HLW-SV-V3a's structure needs no new
code -- the 2020Q2-Q4 pulse dummies in the IS curve (contemporaneous
exogenous regressors with their own coefficients), c = 1 (r* = g + z
written out in the equation, so r* needs no state of its own), and SV on
the IS and PC shocks (the established non-centred random-walk block; its
fixed-start variant with an inverse-gamma prior is #22).

Ladder: the compiled state vector is V3a's nine structural slots in V3a's
order; the compiled IS row equals V3a's IS innovation computed from the
equation (``hlw_obs`` column 1 and ``hlw_h_is``, restated from the
equation, not copied) at random points; the rendered program with both SV
blocks equals the Python mirror at 50 prior draws, with the dummies
biting; and a short fit runs.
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
from macrotoolkit.families.base import ExogLag
from macrotoolkit.qc import MirrorPoint, stan_kf_loglik_at_points
from macrotoolkit.render import compile_model, render_stan_source

pytestmark = pytest.mark.authored

SEED = 20261229
PULSES = ("2020Q2", "2020Q3", "2020Q4")
IS = ("y = ystar + a1*(y[-1] - ystar[-1]) + a2*(y[-2] - ystar[-2]) + a_r/2*(r[-1] + r[-2])"
      " - a_r/2*(g[-1] + z[-1] + g[-2] + z[-2]) + phi1*d1 + phi2*d2 + phi3*d3 + e_is")
PC = "p = k + rho1*p[-1] + rho2*mean(p[-2], p[-3], p[-4]) + b*(y[-1] - ystar[-1]) + e_pi"


def v3a_structure(*, sv: bool = True) -> au.Model:
    shocks = {"eta": au.shock("s_ys"), "e_g": au.shock("s_g"), "e_z": au.shock("s_z")}
    params = {"a1": au.normal(1.2, 0.5), "a2": au.normal(-0.3, 0.5), "a_r": au.normal(-0.05, 0.1, upper=0.0),
              "phi1": au.normal(0.0, 10.0), "phi2": au.normal(0.0, 10.0), "phi3": au.normal(0.0, 10.0),
              "k": au.normal(0.0, 1.0), "rho1": au.normal(0.5, 0.3), "rho2": au.normal(0.3, 0.3),
              "b": au.normal(0.1, 0.5, lower=0.0),
              "s_ys": au.half_normal(0.5), "s_g": au.half_normal(0.1), "s_z": au.half_normal(0.1)}
    if sv:
        shocks |= {"e_is": au.sv(mu_h0=float(np.log(0.25))), "e_pi": au.sv(mu_h0=0.0)}
    else:
        shocks |= {"e_is": au.shock("s_is"), "e_pi": au.shock("s_pi")}
        params |= {"s_is": au.half_normal(1.0), "s_pi": au.half_normal(1.0)}
    return au.Model(
        "e21_v3a_structure", observables=["y", "p"], exogenous=["r", "d1", "d2", "d3"],
        measurement=[IS, PC],
        transition=["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g", "z = z[-1] + e_z"],
        parameters=params, shocks=shocks,
        initial_state={"ystar": au.init(800.0, 2.0), "g": au.init(3.0, 0.7), "z": au.init(0.0, 10.0)},
    )


def _data(T: int = 96, seed: int = SEED) -> pd.DataFrame:
    """1999Q1 onwards, so the three pulse quarters are inside the sample."""
    rng = np.random.default_rng(seed)
    dates = pd.period_range("1999Q1", periods=T, freq="Q")
    g = 3.0 + np.cumsum(rng.normal(0, 0.05, T))
    z = np.cumsum(rng.normal(0, 0.05, T))
    ystar = 800.0 + np.cumsum(np.concatenate([[0.0], g[:-1] / 4]) + rng.normal(0, 0.4, T))
    r = 1.0 + np.cumsum(rng.normal(0, 0.3, T))
    gap = np.zeros(T)
    p = np.zeros(T)
    for t in range(2, T):
        gap[t] = 1.2 * gap[t - 1] - 0.3 * gap[t - 2] - 0.05 * ((r[t - 1] + r[t - 2]) / 2 - (g[t - 1] + z[t - 1] + g[t - 2] + z[t - 2]) / 2) + rng.normal(0, 0.4)
    for t in range(4, T):
        p[t] = 0.5 * p[t - 1] + 0.3 * p[t - 4 : t - 1].mean() + 0.1 * gap[t - 1] + rng.normal(0, 0.7)
    df = pd.DataFrame({"date": dates.to_timestamp(), "y": ystar + gap, "p": p, "r": r})
    for j, q in enumerate(PULSES, start=1):
        df[f"d{j}"] = (dates == pd.Period(q, "Q")).astype(float)
    gap[dates.get_loc(pd.Period("2020Q2", "Q"))] -= 9.0  # the pandemic quarter the dummy absorbs
    df["y"] = ystar + gap
    return df


def test_the_state_vector_is_v3a_nine_slots_in_order() -> None:
    c = v3a_structure().compiled()
    assert c.meta.state_labels == (("ystar", 0), ("ystar", -1), ("ystar", -2), ("g", 0), ("g", -1), ("g", -2),
                                   ("z", 0), ("z", -1), ("z", -2))
    fmap = c.meta.feedback_map
    for j in (1, 2, 3):
        assert ExogLag(f"d{j}", 0) in fmap
    assert set(c.sv_shocks) == {"e_is", "e_pi"}
    assert "c" not in c.param_names  # c = 1: r* = g + z is written out, not estimated


def _v3a_is_residual(s, t, xi_lag, th):
    """V3a's IS innovation at data row t from the equation (c = 1):
    (y_t - y*_t) - a1 (y_{t-1} - y*_{t-1}) - a2 (y_{t-2} - y*_{t-2})
      - a_r [ (r_{t-1} + r_{t-2})/2 - (r*_{t-1} + r*_{t-2})/2 ] - phi' d_t,  r* = g + z;
    ``xi_lag`` holds y*_t, y*_{t-1}, y*_{t-2}, g_{t-1}, g_{t-2}, z_{t-1}, z_{t-2}."""
    ys0, ys1, ys2, g1, g2, z1, z2 = xi_lag
    rbar = (s["r"][t - 1] + s["r"][t - 2]) / 2
    rsbar = (g1 + z1 + g2 + z2) / 2
    dum = sum(th[f"phi{j}"] * s[f"d{j}"][t] for j in (1, 2, 3))
    return ((s["y"][t] - ys0) - th["a1"] * (s["y"][t - 1] - ys1) - th["a2"] * (s["y"][t - 2] - ys2)
            - th["a_r"] * (rbar - rsbar) - dum)


def test_the_is_row_compiles_to_v3a_algebra() -> None:
    c = v3a_structure(sv=False).compiled()
    df = _data()
    s = c.series_arrays(df)
    yobs, x = c.regressors(s)
    L = c.lag_depth
    labels = c.meta.state_labels
    j_is = list(c.meta.obs_names).index("y")
    pulse_rows = [int(np.flatnonzero(s["d1"] == 1.0)[0]) - L]
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(20):
        th = {name: float(rng.normal(0, 0.5)) for name in c.param_names}
        th["a_r"] = -abs(th["a_r"])
        A, Z = c.build_A(th), c.build_Z(th)
        for t in list(rng.integers(0, yobs.shape[0], 5)) + pulse_rows:
            xi = rng.normal(size=c.meta.n_state)
            resid = yobs[t, j_is] - (x[t] @ A[:, j_is] + Z[j_is] @ xi)
            idx = [labels.index(lab) for lab in (("ystar", 0), ("ystar", -1), ("ystar", -2), ("g", -1), ("g", -2), ("z", -1), ("z", -2))]
            ref = _v3a_is_residual(s, t + L, xi[idx], th)
            worst = max(worst, abs(resid - ref))
            assert abs(resid - ref) < 1e-10 * max(1.0, abs(ref)), (t, resid, ref)
    print(f"#21 IS-row algebra max |diff| {worst:.2e}")


def test_rendered_program_with_sv_on_is_and_pc_mirrors_python() -> None:
    c = v3a_structure().compiled()
    priors = c.resolve_priors({})
    source = render_stan_source(TEMPLATE_NAME, render_context(c, priors))
    stan_model, _ = compile_model(source)
    data = c.stan_data(_data())
    rng = np.random.default_rng(SEED)
    inits, py, no_dummy = [], [], []
    for _ in range(50):
        params = c.sample_prior_params(priors, rng, c.anchors(c.series_arrays(_data())))
        ia, h = stan_inits_and_h(c, params, priors, c.anchors(c.series_arrays(_data())), rng, data["T"])
        inits.append(ia)
        py.append(python_kf_loglik(c, params, data, h))
        no_dummy.append(python_kf_loglik(c, {**params, "phi1": 0.0}, data, h))
    ll = stan_kf_loglik_at_points(stan_model, data, [MirrorPoint(inits=i, loglik_python=float("nan")) for i in inits], seed=SEED)
    py = np.asarray(py)
    diffs = np.abs(ll - py)
    assert np.all(np.isfinite(ll)) and np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(py))), np.max(diffs)
    assert np.min(np.abs(py - np.asarray(no_dummy))) > 1e-6  # the 2020Q2 dummy enters every point's density
    print(f"#21 authored mirror (SV on IS and PC) max |diff| {np.max(diffs):.2e}")


def test_fit_with_the_v3a_structure(tmp_path: Path) -> None:
    df = _data()
    spec = mtk.spec("authored", options=v3a_structure(),
                    data={"file": "dataframe.csv", "date_column": "date",
                          "mapping": {k: k for k in ("y", "p", "r", "d1", "d2", "d3")}},
                    sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                    outputs={"smoother_draws": {"thin": 20}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    phi1 = np.asarray(run.idata.posterior["phi1"]).ravel()
    assert np.median(phi1) < -3.0  # the dummy absorbs the 2020Q2 drop
