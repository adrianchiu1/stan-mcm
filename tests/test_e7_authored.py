"""E7 (missing observations, issue #15) through the authored pipeline: the
``model.options.missing`` declaration and its rejections, the loader
accepting empty cells only where declared, the rendered program's
``kf_loglik`` against the Python mirror at 50 prior draws on a sparse
pattern, a fitted run (the fit-time mirror check on NaN data, the HD module
omitted with its reason), and the parameter-recovery gate (G2's shape) on
a mixed-frequency trend model (a smoke in the fast suite; the registered
design under ``slow``, constants pre-registered in DECISIONS.md).
"""
from __future__ import annotations

import dataclasses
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

SEED = 20261213


def mf_trend(missing=("q",), *, q_eq: str = "q = tau + e_q", init_mean=0.0) -> au.Model:
    """A common random-walk trend measured by a monthly-style series ``m``
    and a sparsely observed series ``q`` (observed one quarter in four plus
    scattered gaps) -- the mixed-frequency shape E7 exists for."""
    return au.Model(
        "e7_trend", observables=["m", "q"],
        measurement=["m = tau + e_m", q_eq], transition=["tau = tau[-1] + eta"],
        parameters={"s_m": au.half_normal(1.0), "s_q": au.half_normal(0.5), "s_eta": au.half_normal(0.5)},
        shocks={"e_m": au.shock("s_m"), "e_q": au.shock("s_q"), "eta": au.shock("s_eta")},
        initial_state={"tau": au.init(init_mean, 2.0)},
        missing=list(missing),
    )


def _pattern(T: int, rng: np.random.Generator) -> np.ndarray:
    """(T, 2) MISSING pattern: q observed only every 4th period; m missing
    at ~10% of periods; at least one period with nothing observed."""
    miss = np.zeros((T, 2), bool)
    miss[:, 1] = (np.arange(T) % 4) != 3
    miss[:, 0] = rng.random(T) < 0.1
    miss[7] = (True, True)
    return miss


def _data(T: int = 120, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tau = np.cumsum(rng.normal(0, 0.3, T))
    m = tau + rng.normal(0, 0.8, T)
    q = tau + rng.normal(0, 0.3, T)
    miss = _pattern(T, rng)
    m[miss[:, 0]] = np.nan
    q[miss[:, 1]] = np.nan
    return pd.DataFrame({"date": pd.period_range("1990Q1", periods=T, freq="Q").to_timestamp(), "m": m, "q": q})


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


def test_missing_declaration_validates_and_rejects_data_uses() -> None:
    assert mf_trend().options.missing == ["q"]
    with pytest.raises(ValueError, match="not an observable"):
        mf_trend(missing=("z",))
    with pytest.raises(ValueError, match="duplicate"):
        mf_trend(missing=("q", "q"))
    with pytest.raises(ValueError, match=r"cannot enter the model as data; it is used as \['m\[-1\]'\]"):
        mf_trend(missing=("m",), q_eq="q = tau + 0.5*m[-1] + e_q")
    with pytest.raises(ValueError, match="first_obs"):
        mf_trend(missing=("q",), init_mean=au.first_obs("q"))
    # a contemporaneous reference (E5) is a joint measurement, not a data use: allowed
    assert mf_trend(missing=("m",), q_eq="q = 0.5*m + tau + e_q").options.missing == ["m"]


def test_loader_accepts_empty_cells_only_where_declared(tmp_path: Path) -> None:
    from macrotoolkit.data import load_data

    df = _data()
    df.to_csv(tmp_path / "d.csv", index=False)
    mapping = {"m": "m", "q": "q"}
    spec = mtk.spec("authored", options=mf_trend(missing=("m", "q")), data={"file": "d.csv", "date_column": "date", "mapping": mapping})
    out, _, _ = load_data(spec, base_dir=tmp_path)
    assert out["q"].isna().sum() == df["q"].isna().sum() > 0
    spec_q = mtk.spec("authored", options=mf_trend(missing=("q",)), data={"file": "d.csv", "date_column": "date", "mapping": mapping})
    with pytest.raises(ValueError, match=r"data.mapping\['m'\].*missing or not numeric"):
        load_data(spec_q, base_dir=tmp_path)
    bad = df.astype({"q": object})
    bad.loc[3, "q"] = "x1"  # (pandas reads "n/a", "NA", "" as empty)
    bad.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        load_data(spec, base_dir=tmp_path)


def test_compiled_data_path_is_loud_about_undeclared_or_empty_series() -> None:
    """The filter reads NaN as "not observed", so the authored data path
    (shared by the fit and by ``validate(data=DataFrame)``, which bypasses
    the loader) allows NaN only in a declared column, and refuses a declared
    column with no observed value in the estimation rows."""
    df = _data()
    with pytest.raises(ValueError, match=r"observable 'm' has \d+ missing/NaN value\(s\).*not declared under `missing`"):
        mf_trend(missing=("q",)).compiled().stan_data(df)
    empty = df.assign(q=np.nan)
    with pytest.raises(ValueError, match=r"observable 'q' \(declared missing\) has no observed value"):
        mf_trend(missing=("m", "q")).compiled().stan_data(empty)
    assert np.isnan(mf_trend(missing=("m", "q")).compiled().stan_data(df)["yobs"]).any()


# ---------------------------------------------------------------------------
# The rendered program vs the Python mirror on a sparse pattern
# ---------------------------------------------------------------------------


def test_rendered_program_mirrors_python_on_missing_data() -> None:
    model = mf_trend(missing=("m", "q"))
    compiled = model.compiled()
    priors = compiled.resolve_priors({})
    stan_model, _ = compile_model(render_stan_source(TEMPLATE_NAME, render_context(compiled, priors)))
    data = compiled.stan_data(_data())
    assert np.isnan(data["yobs"]).any()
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
    print(f"E7 authored mirror max |diff| {np.max(diffs):.2e}")


# ---------------------------------------------------------------------------
# A fitted run
# ---------------------------------------------------------------------------


def test_fit_on_missing_data_passes_the_mirror_check_and_omits_hd(tmp_path: Path) -> None:
    from macrotoolkit.authoring.validation import suite_for

    df = _data()
    spec = mtk.spec("authored", options=mf_trend(missing=("m", "q")),
                    data={"file": "dataframe.csv", "date_column": "date", "mapping": {"m": "m", "q": "q"}},
                    sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                    outputs={"smoother_draws": {"thin": 10}, "prior_predictive_draws": 5, "horizon": 4})
    run = mtk.fit(spec, df, runs_root=tmp_path / "runs")
    assert run.mirror_check["passed"]
    outs = run.outputs()
    tau = outs.compute("states").states["tau"]
    assert np.all(np.isfinite(tau))
    with pytest.raises(Exception, match="may be missing"):
        outs.compute("hd")
    gates = [g.name for g in suite_for(spec, data=df).gates]
    assert gates == ["mirror"]


# ---------------------------------------------------------------------------
# Parameter recovery (G2's shape) with the mixed-frequency pattern
# ---------------------------------------------------------------------------


#: Pre-registered (DECISIONS.md 2026-12-10, before any run): T = 160, the
#: pattern of :func:`_pattern` drawn per dataset, xi00 = 0, P00 = 4,
#: 20 datasets, 2 chains x 500/500, seed base 20261214, the recovery
#: engine's default band [0.80, 0.97] and floor.
RECOVERY_T = 160
RECOVERY_SEED_BASE = 20261214


def _recovery_design(n_datasets: int, **sampler):
    from macrotoolkit.authoring.validation import recovery_design

    spec = mtk.spec("authored", options=mf_trend(missing=("m", "q")),
                    data={"file": "dataframe.csv", "date_column": "date", "mapping": {"m": "m", "q": "q"}})
    design = recovery_design(spec, name="e7_mf_trend_recovery", T=RECOVERY_T, xi00=np.zeros(1), P00=np.eye(1) * 4.0,
                             n_datasets=n_datasets, seed_base=RECOVERY_SEED_BASE, **sampler)
    simulate = design.simulate

    def masked(truth, rng):
        ds = dict(simulate(truth, rng))
        miss = _pattern(RECOVERY_T, rng)
        for j, name in enumerate(("m", "q")):
            ds[name] = np.where(miss[:, j], np.nan, ds[name])
        return ds

    return dataclasses.replace(design, simulate=masked)


def test_recovery_design_on_missing_data_smoke() -> None:
    from macrotoolkit.validation.recovery import run_recovery

    design = _recovery_design(2, chains=2, iter_warmup=200, iter_sampling=200)
    rng = np.random.default_rng(0)
    ds = design.simulate(design.draw_truth(rng), rng)
    assert np.isnan(ds["q"]).mean() > 0.7 and np.isnan(design.stan_data(ds)["yobs"]).any()
    res = run_recovery(design)
    assert res.inside.shape == (2, len(design.param_labels))


@pytest.mark.slow
def test_recovery_gate_on_missing_data(tmp_path: Path) -> None:
    from macrotoolkit.validation.recovery import evaluate_recovery, run_recovery, write_coverage_csv

    design = _recovery_design(20, chains=2, iter_warmup=500, iter_sampling=500)
    res = run_recovery(design)
    verdict, reasons, metrics = evaluate_recovery(design, res)
    write_coverage_csv(tmp_path / "coverage.csv", design, res)
    print(f"e7 recovery: {verdict} {metrics} {reasons}")
    assert verdict == "PASS", reasons
