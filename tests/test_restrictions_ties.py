"""Issue #18 (temporal-aggregate ties: a calendar-year mean of states as a
pseudo-observation, the HLW-SV-V3a yearly y* tie) through the authored
pipeline: the ``period_mean`` declaration and the ``auxiliary`` series,
the accumulator layout and the data-built targets, the rendered program's
``kf_loglik`` against the Python mirror at 50 prior draws, the data
loader's handling of an auxiliary series with empty cells, a fitted run,
and the parameter-recovery gate (constants pre-registered in DECISIONS.md).

The accumulator algebra itself (one accumulator observed once per tied
year) is checked against dense joint-Gaussian algebra in
tests/test_restrictions_core.py; the Stan functions are #17's, gated in
tests/test_g1_mirror.py.

The model is #17's local linear trend: ``tau`` (the trend) is tied to the
year's mean of ``y`` minus an external estimate of the year's mean
deviation ``y - tau`` (V3a: y* tied to mean(y) minus the official output
gap), with the drift anchored by its window mean as in V3a.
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

SEED = 20261225
START = "1990Q1"
YEARS = list(range(1995, 2005))  # 10 tied years inside a 120-quarter sample
TIE_SD = 0.25


def tie(years=YEARS, *, sd=TIE_SD, minus="gap_ext", value=None, of="tau") -> dict:
    if value is not None:
        return au.period_mean(of, years=years, sd=sd, value=value)
    return au.period_mean(of, years=years, sd=sd, mean_of="y", minus=minus)


def tied_trend(*, restrictions=None, auxiliary=("gap_ext",), anchor=("1995Q1", "2004Q4")) -> au.Model:
    if restrictions is None:
        restrictions = {"tau_tie": tie()}
        if anchor is not None:
            restrictions = {"d_anchor": au.window_mean("d", start=anchor[0], end=anchor[1], value=0.5, sd=0.01),
                            **restrictions}
    return au.Model(
        "r18_tied", observables=["y"],
        measurement=["y = tau + e_y"], transition=["tau = tau[-1] + d[-1] + eta", "d = d[-1] + zeta"],
        parameters={"s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "d": au.init(0.5, 1.0)},
        restrictions=restrictions, auxiliary=list(auxiliary),
    )


def _data(T: int = 120, seed: int = SEED, *, aux_cells: str = "q4") -> pd.DataFrame:
    """y = tau + e_y; ``gap_ext`` = the year's mean of e_y plus N(0, 0.2^2)
    noise, in Q4 only (``aux_cells="q4"``), repeated in every quarter
    (``"all"``); empty outside the tied years either way."""
    rng = np.random.default_rng(seed)
    d = 0.5 + np.cumsum(rng.normal(0, 0.05, T))
    tau = np.cumsum(np.concatenate([[0.0], d[:-1]]) + rng.normal(0, 0.3, T))
    e = rng.normal(0, 0.8, T)
    dates = pd.period_range(START, periods=T, freq="Q")
    gap = np.full(T, np.nan)
    for year in YEARS:
        rows = np.flatnonzero(dates.year == year)
        val = float(np.mean(e[rows])) + rng.normal(0, 0.2)
        gap[rows if aux_cells == "all" else rows[-1:]] = val
    return pd.DataFrame({"date": dates.to_timestamp(), "y": tau + e, "gap_ext": gap})


def _spec(model: au.Model, **kw):
    mapping = {"y": "y", **{a: a for a in model.options.auxiliary}}
    return mtk.spec("authored", options=model, data={"file": "dataframe.csv", "date_column": "date", "mapping": mapping}, **kw)


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


def test_period_mean_declaration_validates_and_rejects() -> None:
    m = tied_trend()
    d = m.to_dict()
    assert d["restrictions"]["tau_tie"] == {"kind": "period_mean", "of": {"tau": 1.0}, "period": "year", "years": YEARS,
                                            "value": None, "target": {"mean_of": "y", "minus": "gap_ext"}, "sd": TIE_SD}
    assert d["auxiliary"] == ["gap_ext"]
    from specs.schema.authored import missing_allowed, required_mapping

    assert required_mapping(m.options) == ("y", "gap_ext") and missing_allowed(m.options) == ("gap_ext",)
    # a constant target needs no auxiliary series
    assert "auxiliary" not in tied_trend(restrictions={"t": tie(value=1.0)}, auxiliary=()).to_dict()
    with pytest.raises(ValueError, match="exactly one of"):
        tied_trend(restrictions={"t": {**tie(), "value": 1.0}})
    with pytest.raises(ValueError, match="exactly one of"):
        tied_trend(restrictions={"t": {k: v for k, v in tie().items() if k != "target"}})
    with pytest.raises(ValueError, match="not declared under `auxiliary`"):
        tied_trend(restrictions={"t": tie(minus="other")})
    with pytest.raises(ValueError, match="not used by any restriction"):
        tied_trend(restrictions={"t": tie(value=1.0)})
    with pytest.raises(ValueError, match="is not an observable"):
        tied_trend(restrictions={"t": {**tie(), "target": {"mean_of": "gap_ext", "minus": "gap_ext"}}})
    with pytest.raises(ValueError, match="names that are observables"):
        tied_trend(auxiliary=("gap_ext", "y"), restrictions={"t": tie()})
    with pytest.raises(ValueError, match="duplicates"):
        tied_trend(restrictions={"t": tie(years=[1995, 1995])})
    with pytest.raises(ValueError, match="is not a state slot"):
        tied_trend(restrictions={"t": tie(of="zz")})
    for bad in ({"sd": 0.0}, {"sd": float("inf")}, {"years": []}, {"period": "quarter"}):
        with pytest.raises(ValueError):
            tied_trend(restrictions={"t": {**tie(), **bad}})


# ---------------------------------------------------------------------------
# The accumulator layout and the data-built targets
# ---------------------------------------------------------------------------


def _year_rows(df: pd.DataFrame, year: int) -> np.ndarray:
    return np.flatnonzero(pd.DatetimeIndex(df["date"]).year == year)


def test_tie_layout_and_targets_from_the_data() -> None:
    df = _data()
    compiled = tied_trend(anchor=None).compiled()
    acc = compiled.accumulators(df)
    assert acc.r == 1
    slot = compiled.meta.state_labels.index(("tau", 0))
    assert acc.Lw[0, slot] == 1.0 and acc.Lw.sum() == 1.0 and acc.sd.tolist() == [TIE_SD]
    tied = np.zeros(len(df), dtype=bool)
    for year in YEARS:
        rows = _year_rows(df, year)
        assert rows.size == 4
        tied[rows] = True
        np.testing.assert_array_equal(acc.u[rows, 0], 0.25)
        assert acc.c[rows[0], 0] == 0.0 and np.all(acc.c[rows[1:], 0] == 1.0)
        target = float(np.mean(df["y"].to_numpy()[rows])) - float(df["gap_ext"].to_numpy()[rows[-1]])
        assert acc.ypseudo[rows[-1], 0] == target
        assert np.all(np.isnan(acc.ypseudo[rows[:-1], 0]))
    assert np.all(acc.u[~tied, 0] == 0.0) and np.all(acc.c[~tied, 0] == 1.0)
    assert np.sum(~np.isnan(acc.ypseudo)) == len(YEARS)
    # one yearly value repeated in every quarter builds the same targets
    np.testing.assert_array_equal(compiled.accumulators(_data(aux_cells="all")).ypseudo, acc.ypseudo)
    # a constant target
    const = tied_trend(restrictions={"t": tie(value=2.0)}, auxiliary=()).compiled().accumulators(df)
    np.testing.assert_array_equal(np.isnan(const.ypseudo), np.isnan(acc.ypseudo))
    assert np.all(const.ypseudo[~np.isnan(const.ypseudo)] == 2.0)
    # without the series a data-built target is refused (review S1); the
    # simulation design asks for placeholders in the same cells
    with pytest.raises(ValueError, match="placeholder_targets"):
        compiled.accumulators_for_dates(pd.DatetimeIndex(df["date"]))
    sim = compiled.accumulators_for_dates(pd.DatetimeIndex(df["date"]), placeholder_targets=True)
    np.testing.assert_array_equal(np.isnan(sim.ypseudo), np.isnan(acc.ypseudo))
    data = compiled.stan_data(df)
    assert data["n_acc"] == 1 and np.array_equal(data["ypseudo"], acc.ypseudo, equal_nan=True)


def test_ties_with_the_anchor_use_two_accumulators() -> None:
    df = _data()
    acc = tied_trend().compiled().accumulators(df)
    assert acc.r == 2
    assert np.sum(~np.isnan(acc.ypseudo[:, 0])) == 1 and np.sum(~np.isnan(acc.ypseudo[:, 1])) == len(YEARS)


def test_tie_targets_and_years_are_checked_against_the_data() -> None:
    compiled = tied_trend(anchor=None).compiled()
    df = _data(aux_cells="all")
    rows = _year_rows(df, 1997)
    bad = df.copy()
    bad.loc[rows[0], "gap_ext"] += 0.1
    with pytest.raises(ValueError, match="takes more than one value in year 1997"):
        compiled.accumulators(bad)
    bad = df.copy()
    bad.loc[rows, "gap_ext"] = np.nan
    with pytest.raises(ValueError, match="has no value in year 1997"):
        compiled.accumulators(bad)
    bad = df.copy()
    bad.loc[rows[1], "y"] = np.nan
    with pytest.raises(ValueError, match="missing in year 1997"):
        compiled.accumulators(bad)
    # a tied year must lie wholly inside the estimation sample
    with pytest.raises(ValueError, match="year 1989 has 0 of its 4 periods"):
        tied_trend(restrictions={"t": tie(years=[1989])}).compiled().accumulators(df)
    partial = df.iloc[_year_rows(df, 1995)[2] :].reset_index(drop=True)  # 1995Q3 onwards
    with pytest.raises(ValueError, match="year 1995 has 2 of its 4 periods"):
        compiled.accumulators(partial)


def test_monthly_data_tie_twelve_months_and_period_end_stamps() -> None:
    T = 12 * 15
    rng = np.random.default_rng(1)
    dates = pd.period_range("1990-01", periods=T, freq="M")
    df = pd.DataFrame({"date": dates.to_timestamp(how="end").normalize(), "y": rng.normal(size=T),
                       "gap_ext": np.where(dates.month == 12, 0.1, np.nan)})
    acc = tied_trend(anchor=None).compiled().accumulators(df)
    rows = np.flatnonzero(dates.year == 1995)
    assert rows.size == 12
    np.testing.assert_allclose(acc.u[rows, 0], 1.0 / 12)
    assert acc.c[rows[0], 0] == 0.0 and not np.isnan(acc.ypseudo[rows[-1], 0])
    assert acc.ypseudo[rows[-1], 0] == pytest.approx(float(np.mean(df["y"].to_numpy()[rows])) - 0.1, abs=1e-15)


def _lagged(years) -> au.Model:
    """The tied trend with an observable lag in its measurement (lag depth 2)."""
    return au.Model(
        "r18_lagged", observables=["y"],
        measurement=["y = tau + a*y[-2] + e_y"], transition=["tau = tau[-1] + d[-1] + eta", "d = d[-1] + zeta"],
        parameters={"a": au.normal(0.0, 0.1), "s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "d": au.init(0.5, 1.0)},
        restrictions={"tau_tie": tie(years)}, auxiliary=["gap_ext"],
    )


def test_targets_read_the_estimation_rows_when_the_model_has_lag_rows() -> None:
    """Review S2: with lag depth 2 the first two data rows are pre-sample;
    the tie's rows, its mean of y and its aux value are those of the
    ESTIMATION rows, and a year reaching into the lag rows is refused."""
    df = _data()
    df["gap_ext"] = np.where(pd.DatetimeIndex(df["date"]).quarter == 4, 0.25, np.nan)
    with pytest.raises(ValueError, match="year 1990 has 2 of its 4 periods"):
        _lagged([1990, 1995]).compiled().accumulators(df)
    compiled = _lagged([1995]).compiled()
    assert compiled.lag_depth == 2
    acc = compiled.accumulators(df)
    assert acc.u.shape[0] == len(df) - 2
    rows = _year_rows(df, 1995)
    np.testing.assert_array_equal(acc.u[rows - 2, 0], 0.25)
    assert acc.c[rows[0] - 2, 0] == 0.0
    assert acc.ypseudo[rows[-1] - 2, 0] == float(np.mean(df["y"].to_numpy()[rows])) - 0.25
    assert np.sum(~np.isnan(acc.ypseudo)) == 1


def test_period_mean_refuses_weekly_and_daily_data() -> None:
    T = 400
    df = pd.DataFrame({"date": pd.date_range("1994-01-03", periods=T, freq="W-MON"), "y": np.zeros(T),
                       "gap_ext": np.full(T, 0.0)})
    with pytest.raises(ValueError, match="quarterly, monthly or annual"):
        tied_trend(anchor=None).compiled().accumulators(df)


# ---------------------------------------------------------------------------
# The rendered program vs the Python mirror
# ---------------------------------------------------------------------------


def test_rendered_program_mirrors_python_with_ties() -> None:
    compiled = tied_trend().compiled()
    priors = compiled.resolve_priors({})
    source = render_stan_source(TEMPLATE_NAME, render_context(compiled, priors))
    assert "accumulator_F(F, acc_load, acc_u, acc_c)" in source
    stan_model, _ = compile_model(source)
    data = compiled.stan_data(_data())
    rng = np.random.default_rng(SEED)
    inits, py, plain = [], [], []
    no_ties = dict(data, ypseudo=np.where(np.arange(2)[None, :] == 1, np.nan, data["ypseudo"]))
    for _ in range(50):
        params = compiled.sample_prior_params(priors, rng, {})
        ia, h = stan_inits_and_h(compiled, params, priors, {}, rng, data["T"])
        inits.append(ia)
        py.append(python_kf_loglik(compiled, params, data, h))
        plain.append(python_kf_loglik(compiled, params, no_ties, h))
    ll = stan_kf_loglik_at_points(stan_model, data, [MirrorPoint(inits=i, loglik_python=float("nan")) for i in inits], seed=SEED)
    py = np.asarray(py)
    assert np.all(np.isfinite(ll)) and np.all(np.isfinite(py))
    diffs = np.abs(ll - py)
    assert np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(py))), np.max(diffs)
    # the ties bite: dropping their cells changes every point's density
    assert np.min(np.abs(py - np.asarray(plain))) > 1e-3
    print(f"#18 authored mirror max |diff| {np.max(diffs):.2e}")


# ---------------------------------------------------------------------------
# The data loader and a fitted run
# ---------------------------------------------------------------------------


def test_the_loader_reads_an_auxiliary_series_with_empty_cells(tmp_path: Path) -> None:
    from macrotoolkit.data import load_data

    df = _data()
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    spec = mtk.spec("authored", options=tied_trend(), data={"file": "data.csv", "date_column": "date",
                                                             "mapping": {"y": "y", "gap_ext": "gap_ext"}})
    loaded = load_data(spec, base_dir=tmp_path)[0]
    assert int(loaded["gap_ext"].isna().sum()) == len(df) - len(YEARS)
    np.testing.assert_array_equal(tied_trend().compiled().accumulators(loaded).ypseudo,
                                  tied_trend().compiled().accumulators(df).ypseudo)
    with pytest.raises(ValueError, match="gap_ext"):
        mtk.spec("authored", options=tied_trend(), data={"file": "data.csv", "date_column": "date", "mapping": {"y": "y"}})


def test_fit_with_ties(tmp_path: Path) -> None:
    from macrotoolkit.authoring.results import hd_reconstruction_error

    df = _data()
    spec = _spec(tied_trend(), sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                 outputs={"smoother_draws": {"thin": 10}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    st = run.outputs().compute("states")
    tau = st.states["tau"]
    assert np.all(np.isfinite(tau))
    dates = pd.DatetimeIndex(st.dates)
    acc = tied_trend().compiled().accumulators(df)
    gaps = []
    for year in YEARS:
        rows = np.flatnonzero(dates.year == year)
        target = acc.ypseudo[_year_rows(df, year)[-1], 1]
        gaps.append(np.abs(tau[:, rows].mean(axis=1) - target))
    # each draw's yearly mean of tau sits within ~4 tie sd of its target
    assert np.max(gaps) < 4 * TIE_SD + 0.5, np.max(gaps)
    err, scale = hd_reconstruction_error(spec, df, 0)
    assert err < 1e-8 * max(1.0, scale)


# ---------------------------------------------------------------------------
# Parameter recovery (G2's shape; constants pre-registered in DECISIONS.md)
# ---------------------------------------------------------------------------


#: Pre-registered (DECISIONS.md 2026-12-10, before any run).
RECOVERY_T = 160
RECOVERY_SEED_BASE = 20261226
RECOVERY_WINDOW = ("1995Q1", "2009Q4")
RECOVERY_YEARS = list(range(1995, 2010))


def _recovery_design(n_datasets: int, **sampler):
    from macrotoolkit.authoring.validation import recovery_design

    model = tied_trend(restrictions={
        "d_anchor": au.window_mean("d", start=RECOVERY_WINDOW[0], end=RECOVERY_WINDOW[1], value=0.0, sd=0.01),
        "tau_tie": tie(RECOVERY_YEARS, sd=TIE_SD),
    })
    compiled = model.compiled()
    labels = compiled.meta.state_labels
    xi00 = np.array([0.5 if name == "d" else 0.0 for name, _ in labels])
    P00 = np.diag([4.0 if name == "tau" else 0.25 for name, _ in labels])
    dates = pd.period_range(START, periods=RECOVERY_T, freq="Q").to_timestamp()
    return recovery_design(_spec(model), name="r18_year_tie_recovery", T=RECOVERY_T, xi00=xi00, P00=P00,
                           n_datasets=n_datasets, seed_base=RECOVERY_SEED_BASE, dates=dates, **sampler)


def test_recovery_design_with_ties_smoke() -> None:
    from macrotoolkit.validation.recovery import run_recovery

    design = _recovery_design(2, chains=2, iter_warmup=200, iter_sampling=200)
    rng = np.random.default_rng(0)
    ds = design.simulate(design.draw_truth(rng), rng)
    data = design.stan_data(ds)
    assert data["n_acc"] == 2 and np.sum(~np.isnan(data["ypseudo"])) == 1 + len(RECOVERY_YEARS)
    res = run_recovery(design)
    assert res.inside.shape == (2, len(design.param_labels))


@pytest.mark.slow
def test_recovery_gate_with_ties(tmp_path: Path) -> None:
    from macrotoolkit.validation.recovery import evaluate_recovery, run_recovery, write_coverage_csv

    design = _recovery_design(20, chains=2, iter_warmup=500, iter_sampling=500)
    res = run_recovery(design)
    verdict, reasons, metrics = evaluate_recovery(design, res)
    write_coverage_csv(tmp_path / "coverage.csv", design, res)
    print(f"#18 recovery: {verdict} {metrics} {reasons}")
    assert verdict == "PASS", reasons
