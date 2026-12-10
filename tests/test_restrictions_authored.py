"""Issue #17 (a window-mean linear restriction as a pseudo-observation)
through the authored pipeline: the ``restrictions`` declaration and its
rejections, the accumulator layout the compiled model builds from the
data's dates, the rendered program's ``kf_loglik`` against the Python
mirror at 50 prior draws, a fitted run (the fit-time mirror check, state
draws conditioned on the restriction, the HD identity), and the
parameter-recovery gate (G2's shape; a smoke in the fast suite, the
registered design under ``slow``, constants pre-registered in
DECISIONS.md).

The model is a local linear trend whose drift ``d`` is anchored by its
mean over a window -- the shape of HLW-SV-V3a's z anchor.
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
from macrotoolkit.qc import MirrorPoint, stan_kf_loglik_at_points
from macrotoolkit.render import compile_model, render_stan_source

pytestmark = pytest.mark.authored

SEED = 20261223
START = "1990Q1"
WINDOW = ("1995Q1", "2004Q4")  # 40 quarters inside a 120-quarter sample


def drift_trend(*, restrictions=None, of="d") -> au.Model:
    if restrictions is None:
        restrictions = {"d_anchor": au.window_mean(of, start=WINDOW[0], end=WINDOW[1], value=0.5, sd=0.01)}
    return au.Model(
        "r17_drift", observables=["y"],
        measurement=["y = tau + e_y"], transition=["tau = tau[-1] + d[-1] + eta", "d = d[-1] + zeta"],
        parameters={"s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "d": au.init(0.5, 1.0)},
        restrictions=restrictions,
    )


def _data(T: int = 120, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = 0.5 + np.cumsum(rng.normal(0, 0.05, T))
    tau = np.cumsum(np.concatenate([[0.0], d[:-1]]) + rng.normal(0, 0.3, T))
    y = tau + rng.normal(0, 0.8, T)
    return pd.DataFrame({"date": pd.period_range(START, periods=T, freq="Q").to_timestamp(), "y": y})


def _spec(model: au.Model, **kw):
    return mtk.spec("authored", options=model, data={"file": "dataframe.csv", "date_column": "date", "mapping": {"y": "y"}}, **kw)


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


def test_restriction_declaration_validates_and_rejects() -> None:
    m = drift_trend()
    assert list(m.options.restrictions) == ["d_anchor"]
    assert m.to_dict()["restrictions"]["d_anchor"]["of"] == {"d": 1.0}
    with pytest.raises(ValueError, match="is not a state slot"):
        drift_trend(of="zz")
    with pytest.raises(ValueError, match="must be an identifier"):
        drift_trend(restrictions={"bad name": au.window_mean("d", start="1995Q1", end="1996Q4", value=0.0, sd=0.1)})
    with pytest.raises(ValueError):
        drift_trend(restrictions={"r": au.window_mean("d", start="1995Q1", end="1996Q4", value=0.0, sd=0.0)})
    # no restrictions -> nothing serialized (the pre-#17 identity)
    assert "restrictions" not in drift_trend(restrictions={}).to_dict()


def test_accumulator_layout_from_the_data_dates() -> None:
    compiled = drift_trend().compiled()
    df = _data()
    acc = compiled.accumulators(df)
    dates = pd.DatetimeIndex(df["date"])
    a = int(np.flatnonzero(dates == pd.Timestamp("1995-01-01"))[0])
    b = int(np.flatnonzero(dates == pd.Timestamp("2004-10-01"))[0])
    assert acc.r == 1 and b - a + 1 == 40
    np.testing.assert_allclose(acc.u[a : b + 1, 0], 1.0 / 40)
    assert np.all(acc.u[:a, 0] == 0) and np.all(acc.u[b + 1 :, 0] == 0)
    assert acc.c[a, 0] == 0.0 and np.sum(acc.c[:, 0] == 0.0) == 1
    assert np.flatnonzero(~np.isnan(acc.ypseudo[:, 0])).tolist() == [b] and acc.ypseudo[b, 0] == 0.5
    slot = compiled.meta.state_labels.index(("d", 0))
    assert acc.Lw[0, slot] == 1.0 and acc.Lw.sum() == 1.0
    data = compiled.stan_data(df)
    assert data["n_acc"] == 1 and data["ypseudo"].shape == (120, 1)
    with pytest.raises(ValueError, match="must lie inside the estimation sample"):
        drift_trend(restrictions={"r": au.window_mean("d", start="1985Q1", end="1996Q4", value=0.0, sd=0.1)}).compiled().stan_data(df)


# ---------------------------------------------------------------------------
# The rendered program vs the Python mirror
# ---------------------------------------------------------------------------


def test_rendered_program_mirrors_python_with_a_restriction() -> None:
    compiled = drift_trend().compiled()
    priors = compiled.resolve_priors({})
    source = render_stan_source(TEMPLATE_NAME, render_context(compiled, priors))
    assert "accumulator_F(F, acc_load, acc_u, acc_c)" in source
    stan_model, _ = compile_model(source)
    data = compiled.stan_data(_data())
    rng = np.random.default_rng(SEED)
    inits, py = [], []
    for _ in range(50):
        params = compiled.sample_prior_params(priors, rng, {})
        ia, h = stan_inits_and_h(compiled, params, priors, {}, rng, data["T"])
        inits.append(ia)
        py.append(python_kf_loglik(compiled, params, data, h))
    ll = stan_kf_loglik_at_points(stan_model, data, [MirrorPoint(inits=i, loglik_python=float("nan")) for i in inits], seed=SEED)
    py = np.asarray(py)
    assert np.all(np.isfinite(ll)) and np.all(np.isfinite(py))
    diffs = np.abs(ll - py)
    assert np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(py))), np.max(diffs)
    # the restriction must bite in the program too
    plain = drift_trend(restrictions={}).compiled()
    assert "accumulator_F(" not in render_stan_source(TEMPLATE_NAME, render_context(plain, plain.resolve_priors({})))
    print(f"#17 authored mirror max |diff| {np.max(diffs):.2e}")


# ---------------------------------------------------------------------------
# A fitted run
# ---------------------------------------------------------------------------


def test_fit_with_a_restriction(tmp_path: Path) -> None:
    from macrotoolkit.authoring.results import hd_reconstruction_error
    from macrotoolkit.authoring.validation import suite_for

    df = _data()
    spec = _spec(drift_trend(), sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                 outputs={"smoother_draws": {"thin": 10}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    st = run.outputs().compute("states")
    d = st.states["d"]
    assert np.all(np.isfinite(d))
    dates = pd.DatetimeIndex(st.dates)
    win = (dates >= pd.Timestamp("1995-01-01")) & (dates <= pd.Timestamp("2004-10-01"))
    window_means = d[:, win].mean(axis=1)
    # sd 0.01 on the window mean: every draw's window mean sits near 0.5
    assert np.max(np.abs(window_means - 0.5)) < 0.06, window_means
    err, scale = hd_reconstruction_error(spec, df, 0)
    assert err < 1e-8 * max(1.0, scale)
    assert [g.name for g in suite_for(spec, data=df).gates] == ["mirror", "hd_identity"]


# ---------------------------------------------------------------------------
# Parameter recovery (G2's shape)
# ---------------------------------------------------------------------------


#: Pre-registered (DECISIONS.md 2026-12-10, before any run): T = 160
#: quarters from 1990Q1, the window 1995Q1..2009Q4 (60 quarters), sd 0.01,
#: the pseudo-observation simulated from each dataset's own drift path,
#: xi00 = (0, 0.5, 0.5) on (tau, d, d[-1]), P00 = diag(4, 0.25, 0.25),
#: 20 datasets, 2 chains x 500/500, seed base 20261224, the recovery
#: engine's default band [0.80, 0.97] and floor.
RECOVERY_T = 160
RECOVERY_SEED_BASE = 20261224
RECOVERY_WINDOW = ("1995Q1", "2009Q4")


def _recovery_design(n_datasets: int, **sampler):
    from macrotoolkit.authoring.validation import recovery_design

    model = drift_trend(restrictions={"d_anchor": au.window_mean("d", start=RECOVERY_WINDOW[0], end=RECOVERY_WINDOW[1],
                                                                 value=0.0, sd=0.01)})
    compiled = model.compiled()
    n = compiled.meta.n_state
    labels = compiled.meta.state_labels
    xi00 = np.array([0.5 if name == "d" else 0.0 for name, _ in labels])
    P00 = np.diag([4.0 if name == "tau" else 0.25 for name, _ in labels])
    assert xi00.shape == (n,)
    dates = pd.period_range(START, periods=RECOVERY_T, freq="Q").to_timestamp()
    return recovery_design(_spec(model), name="r17_window_mean_recovery", T=RECOVERY_T, xi00=xi00, P00=P00,
                           n_datasets=n_datasets, seed_base=RECOVERY_SEED_BASE, dates=dates, **sampler)


def test_recovery_design_with_a_restriction_smoke() -> None:
    from macrotoolkit.validation.recovery import run_recovery

    design = _recovery_design(2, chains=2, iter_warmup=200, iter_sampling=200)
    rng = np.random.default_rng(0)
    ds = design.simulate(design.draw_truth(rng), rng)
    data = design.stan_data(ds)
    assert data["n_acc"] == 1 and np.sum(~np.isnan(data["ypseudo"])) == 1
    res = run_recovery(design)
    assert res.inside.shape == (2, len(design.param_labels))


@pytest.mark.slow
def test_recovery_gate_with_a_restriction(tmp_path: Path) -> None:
    from macrotoolkit.validation.recovery import evaluate_recovery, run_recovery, write_coverage_csv

    design = _recovery_design(20, chains=2, iter_warmup=500, iter_sampling=500)
    res = run_recovery(design)
    verdict, reasons, metrics = evaluate_recovery(design, res)
    write_coverage_csv(tmp_path / "coverage.csv", design, res)
    print(f"#17 recovery: {verdict} {metrics} {reasons}")
    assert verdict == "PASS", reasons


def test_window_placement_is_by_period_for_any_date_stamp() -> None:
    """Review M1: period-start and period-end date stamps, and a
    year-quarter or ISO end bound, place the same 40-quarter window."""
    df = _data()
    ends = df.assign(date=pd.period_range(START, periods=len(df), freq="Q").to_timestamp(how="end").normalize())
    ref = drift_trend().compiled().accumulators(df)
    for frame, end in ((ends, WINDOW[1]), (df, "2004-12-31"), (ends, "2004-12-31")):
        model = drift_trend(restrictions={"d_anchor": au.window_mean("d", start=WINDOW[0], end=end, value=0.5, sd=0.01)})
        acc = model.compiled().accumulators(frame)
        np.testing.assert_array_equal(acc.u, ref.u)
        np.testing.assert_array_equal(acc.c, ref.c)
        np.testing.assert_array_equal(np.isnan(acc.ypseudo), np.isnan(ref.ypseudo))


def test_restriction_values_and_dates_are_validated_at_parse_time() -> None:
    for kw in ({"value": float("nan")}, {"value": float("inf")}, {"sd": float("inf")}):
        args = {"start": "1995Q1", "end": "1996Q4", "value": 0.0, "sd": 0.1, **kw}
        with pytest.raises(ValueError):
            drift_trend(restrictions={"r": au.window_mean("d", **args)})
    with pytest.raises(ValueError, match="is after end"):
        drift_trend(restrictions={"r": au.window_mean("d", start="1997Q1", end="1996Q4", value=0.0, sd=0.1)})
    with pytest.raises(ValueError, match="is not a date"):
        drift_trend(restrictions={"r": au.window_mean("d", start="soon", end="1996Q4", value=0.0, sd=0.1)})
    with pytest.raises(ValueError, match="all zero"):
        drift_trend(restrictions={"r": au.window_mean({"d": 0.0}, start="1995Q1", end="1996Q4", value=0.0, sd=0.1)})
