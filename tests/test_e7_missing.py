"""E7 -- missing observations in the shared Kalman machinery (DECISIONS.md
2026-12-05).

What is gated here:

1. **G1 with missingness** (ENGINEERING.md rung 1): the Stan row-selection
   filter (``stan/functions/kalman_loglik_tv_missing.stan``) against the
   Python mirror (``smoother._kf_core_missing``) at 50 random generic
   systems x 7 mask patterns (all observed, scattered 15%, a whole series
   missing, a missing stretch, leading/trailing blocks, fully missing
   periods incl. the first and the last, all combined), on the full
   time-varying core AND a constant-case overload -- gate 1e-8.
2. **Exactness pins**: the all-observed mask reproduces the complete filter
   EXACTLY (0.0) on both sides; NaN at masked entries of the Stan data
   gives the same values as 0.0 (the masked value is never read).
3. **An independent oracle**: the masked filter's log-likelihood, and the
   RTS smoother's means and covariances, equal the dense joint-Gaussian
   computation (stack every observed entry, condition) -- for every mask.
4. **The DK simulation smoother with a mask**: the zero-noise seam
   collapses to the smoothed mean exactly; Monte Carlo draws converge to
   the RTS moments; measurement shocks are NaN at missing entries.
5. **Identity**: every committed example spec renders, serializes and
   hashes to its pre-E7 run id (fixture captured before any E7 edit).
6. **Schema / loader** rules for ``missing_observables``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from g1_missing_harness import (
    LOGLIK_TOL,
    MASK_NAMES,
    generate_data,
    generate_masks,
    generate_systems,
    python_loglik,
    stan_batch,
)
from macrotoolkit.smoother import kalman_loglik, kalman_smoother, simulate_smoother_draw

REPO_ROOT = Path(__file__).resolve().parents[1]
IDENTITY_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "render" / "pre_e7_example_identities.json"


# ---------------------------------------------------------------------------
# Python-side exactness + the dense-Gaussian oracle
# ---------------------------------------------------------------------------


def dense_gaussian_oracle(s: dict, yobs: np.ndarray, x: np.ndarray, mask: np.ndarray):
    """Log-likelihood of the observed entries and the smoothed state moments
    by brute force: the joint Gaussian of (xi_1..xi_T, y_1..y_T) built from
    the system matrices, restricted to the observed entries, conditioned
    densely. Independent of the filter recursion."""
    T, m = yobs.shape
    n = s["F"].shape[0]
    F = s["F"]
    mu, V = [], []
    mprev, Vprev = s["xi00"], s["P00"]
    for t in range(T):
        Vt = F @ Vprev @ F.T + s["Q"][t]
        mt = F @ mprev
        mu.append(mt)
        V.append(Vt)
        mprev, Vprev = mt, Vt
    powers = [np.linalg.matrix_power(F, j) for j in range(T)]
    Cxx = np.zeros((T * n, T * n))
    for t in range(T):
        for u in range(t + 1):
            C = powers[t - u] @ V[u]
            Cxx[t * n:(t + 1) * n, u * n:(u + 1) * n] = C
            Cxx[u * n:(u + 1) * n, t * n:(t + 1) * n] = C.T
    Zb = np.zeros((T * m, T * n))
    Rb = np.zeros((T * m, T * m))
    ym = np.zeros(T * m)
    for t in range(T):
        Zb[t * m:(t + 1) * m, t * n:(t + 1) * n] = s["Z"][t]
        Rb[t * m:(t + 1) * m, t * m:(t + 1) * m] = s["R"][t]
        ym[t * m:(t + 1) * m] = s["A"].T @ x[t] + s["Z"][t] @ mu[t]
    sel = mask.reshape(-1) != 0
    S = (Zb @ Cxx @ Zb.T + Rb)[np.ix_(sel, sel)]
    d = yobs.reshape(-1)[sel] - ym[sel]
    _, logdet = np.linalg.slogdet(S)
    ll = -0.5 * (sel.sum() * np.log(2 * np.pi) + logdet + d @ np.linalg.solve(S, d))
    Cxy = Cxx @ Zb.T[:, sel]
    xs = np.concatenate(mu) + Cxy @ np.linalg.solve(S, d)
    Ps = Cxx - Cxy @ np.linalg.solve(S, Cxy.T)
    P_diag = np.array([Ps[t * n:(t + 1) * n, t * n:(t + 1) * n] for t in range(T)])
    return float(ll), xs.reshape(T, n), P_diag


@pytest.fixture(scope="module")
def systems():
    return generate_systems()


@pytest.fixture(scope="module")
def data():
    return generate_data()


@pytest.fixture(scope="module")
def masks():
    return generate_masks()


def test_mask_patterns_cover_the_brief(masks) -> None:
    assert masks.shape[0] == len(MASK_NAMES)
    by = dict(zip(MASK_NAMES, masks))
    assert by["all_observed"].all()
    assert (by["series_missing_whole_sample"][:, 2] == 0).all()
    fully = by["fully_missing_periods"]
    assert (fully[0] == 0).all() and (fully[-1] == 0).all() and (fully[20:23] == 0).all()
    assert (by["leading_trailing_blocks"][:15, 0] == 0).all() and (by["leading_trailing_blocks"][50:, 1] == 0).all()
    frac = 1.0 - by["scattered_15pct"].mean()
    assert 0.08 < frac < 0.25
    assert (by["combined"].sum(axis=1) == 0).any()


def test_all_observed_mask_is_the_complete_filter_exactly(systems, data) -> None:
    yobs, x = data
    ones = np.ones_like(yobs)
    for s in systems[:10]:
        args = (yobs, x, s["F"], s["Q"], s["A"], s["Z"], s["R"], s["xi00"], s["P00"])
        assert kalman_loglik(*args) == kalman_loglik(*args, mask=ones)
        a, b = kalman_smoother(*args), kalman_smoother(*args, mask=ones)
        for key in ("xi_filt", "P_filt", "xi_smooth", "P_smooth"):
            assert np.array_equal(a[key], b[key]), key


def test_masked_values_are_never_read(systems, data, masks) -> None:
    yobs, x = data
    s = systems[0]
    mk = masks[-1]
    junk = yobs.copy()
    junk[mk == 0] = 1e6
    nan = yobs.copy()
    nan[mk == 0] = np.nan
    args = (x, s["F"], s["Q"], s["A"], s["Z"], s["R"], s["xi00"], s["P00"])
    ref = kalman_loglik(yobs, *args, mask=mk)
    assert kalman_loglik(junk, *args, mask=mk) == ref
    assert kalman_loglik(nan, *args, mask=mk) == ref
    assert kalman_loglik(nan, *args, mask="nan") == ref


def test_masked_filter_and_smoother_equal_the_dense_gaussian_oracle(systems, data, masks) -> None:
    yobs, x = data
    worst = {"ll": 0.0, "xs": 0.0, "Ps": 0.0}
    for s in systems[:4]:
        for name, mk in zip(MASK_NAMES, masks):
            ll_or, xs_or, Ps_or = dense_gaussian_oracle(s, yobs, x, mk)
            sm = kalman_smoother(yobs, x, s["F"], s["Q"], s["A"], s["Z"], s["R"], s["xi00"], s["P00"], mask=mk)
            worst["ll"] = max(worst["ll"], abs(sm["loglik"] - ll_or) / max(1.0, abs(ll_or)))
            worst["xs"] = max(worst["xs"], float(np.max(np.abs(sm["xi_smooth"] - xs_or))))
            worst["Ps"] = max(worst["Ps"], float(np.max(np.abs(sm["P_smooth"] - Ps_or))))
    assert worst["ll"] < 1e-11, worst
    assert worst["xs"] < 1e-10, worst
    assert worst["Ps"] < 1e-10, worst


def test_fully_missing_period_is_a_pure_prediction_step(systems, data, masks) -> None:
    yobs, x = data
    s = systems[1]
    mk = dict(zip(MASK_NAMES, masks))["fully_missing_periods"]
    sm = kalman_smoother(yobs, x, s["F"], s["Q"], s["A"], s["Z"], s["R"], s["xi00"], s["P00"], mask=mk)
    for t in (0, 20, 21, 22, yobs.shape[0] - 1):
        assert np.array_equal(sm["xi_filt"][t], sm["xi_pred"][t])
        assert np.array_equal(sm["P_filt"][t], sm["P_pred"][t])
    # Dropping every row is the prior predictive: zero likelihood contribution.
    none = np.zeros_like(yobs)
    assert kalman_loglik(yobs, x, s["F"], s["Q"], s["A"], s["Z"], s["R"], s["xi00"], s["P00"], mask=none) == 0.0


def _llt_three_obs():
    """A local linear trend seen through three noisy observables (an
    authored model, so the DK draw recovers named shocks generically)."""
    from macrotoolkit import authoring as au

    model = au.Model(
        "e7_llt3", observables=["y1", "y2", "y3"],
        measurement=["y1 = mu + e1", "y2 = mu + e2", "y3 = mu + e3"],
        transition=["mu = mu[-1] + g[-1] + eta_mu", "g = g[-1] + eta_g"],
        parameters={"s_mu": au.half_normal(0.3), "s_g": au.half_normal(0.1), "s1": au.half_normal(1.0),
                    "s2": au.half_normal(1.0), "s3": au.half_normal(1.0)},
        shocks={"eta_mu": au.shock("s_mu"), "eta_g": au.shock("s_g"), "e1": au.shock("s1"), "e2": au.shock("s2"),
                "e3": au.shock("s3")},
        initial_state={"mu": au.init(0.0, 5.0), "g": au.init(0.0, 1.0)},
        missing_observables=["y1", "y2", "y3"],
    )
    return model.compiled()


def test_dk_simulation_smoother_with_missing(masks) -> None:
    """Zero-noise seam: xi_draw == xi_smooth exactly; Monte Carlo moments
    converge to the RTS smoother's (masked) moments; the whole mask set."""
    c = _llt_three_obs()
    p = {"s_mu": 0.4, "s_g": 0.1, "s1": 0.5, "s2": 0.8, "s3": 1.1}
    T = masks.shape[1]
    x = np.zeros((T, 0))
    F, Q, A, Z, R = c.build_matrices(p, T=T, x=x)
    xi00 = np.zeros(c.meta.n_state)
    P00 = np.diag([25.0, 1.0])[: c.meta.n_state, : c.meta.n_state]
    rng = np.random.default_rng(20261208)
    yobs = np.cumsum(rng.normal(size=(T, 3)), axis=0)
    for mk in masks[1:]:
        args = (yobs, x, F, Q, A, Z, R, xi00, P00)
        sm = kalman_smoother(*args, mask=mk)
        d0 = simulate_smoother_draw(*args, np.random.default_rng(1), zero_noise=True, meta=c.meta, mask=mk)
        assert np.allclose(d0.xi_draw, sm["xi_smooth"], rtol=0, atol=1e-12)
    mk = masks[-1]
    args = (yobs, x, F, Q, A, Z, R, xi00, P00)
    sm = kalman_smoother(*args, mask=mk)
    n = 3000
    draws = np.stack([simulate_smoother_draw(*args, rng, xi_smooth=sm["xi_smooth"], meta=c.meta, mask=mk).xi_draw for _ in range(n)])
    var = np.einsum("tii->ti", sm["P_smooth"])
    mean_err = np.abs(draws.mean(axis=0) - sm["xi_smooth"]) / np.sqrt(var / n)
    assert np.max(mean_err) < 5.0  # standardized MC error over the T*n cells
    var_ratio = draws.var(axis=0) / var
    assert np.all(np.abs(var_ratio - 1.0) < 0.2), (var_ratio.min(), var_ratio.max())


def test_recovered_measurement_shocks_are_nan_where_missing() -> None:
    from macrotoolkit import authoring as au

    model = au.Model(
        "e7_ll", observables=["y1", "y2"], measurement=["y1 = mu + e1", "y2 = mu + e2"],
        transition=["mu = mu[-1] + eta"],
        parameters={"s_eta": au.half_normal(0.3), "s1": au.half_normal(1.0), "s2": au.half_normal(1.0)},
        shocks={"eta": au.shock("s_eta"), "e1": au.shock("s1"), "e2": au.shock("s2")},
        initial_state={"mu": au.init(0.0, 5.0)}, missing_observables=["y1", "y2"],
    )
    c = model.compiled()
    p = {"s_eta": 0.3, "s1": 0.5, "s2": 0.7}
    T = 30
    rng = np.random.default_rng(3)
    yobs = np.cumsum(rng.normal(size=(T, 2)), axis=0)
    mask = np.ones((T, 2), dtype=int)
    mask[5:9, 0] = 0
    mask[12, :] = 0
    F, Q, A, Z, R = c.build_matrices(p, T=T, x=np.zeros((T, 0)))
    yn = yobs.copy()
    yn[mask == 0] = np.nan
    d = simulate_smoother_draw(yn, np.zeros((T, 0)), F, Q, A, Z, R, np.zeros(1), np.eye(1) * 25, rng, meta=c.meta, mask=mask)
    assert np.all(np.isfinite(d.xi_draw))
    assert np.all(np.isfinite(d.state_shocks["eta"]))
    assert np.array_equal(np.isnan(d.meas_shocks["e1"]), mask[:, 0] == 0)
    assert np.array_equal(np.isnan(d.meas_shocks["e2"]), mask[:, 1] == 0)


# ---------------------------------------------------------------------------
# G1 with missingness: Stan vs Python
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stan_vals(systems, data, masks):
    yobs, x = data
    return stan_batch(systems, yobs, x, masks)


def test_g1_missing_stan_matches_python_mirror(stan_vals, systems, data, masks) -> None:
    yobs, x = data
    worst: dict[str, float] = {}
    for si, (name, mk) in enumerate(zip(MASK_NAMES, masks)):
        for i, s in enumerate(systems):
            for key, const in (("ll_tv", False), ("ll_const", True)):
                py = python_loglik(s, yobs, x, mk, const)
                st = float(stan_vals[key][si, i])
                diff = abs(st - py)
                worst[f"{name}/{key}"] = max(worst.get(f"{name}/{key}", 0.0), diff)
                assert diff < LOGLIK_TOL, f"mask {name}, point {i}, {key}: Stan {st!r} vs Python {py!r}"
    print("G1-missing max |Stan - Python| by mask/path:", json.dumps(worst, indent=1))
    print("overall max:", max(worst.values()))


def test_g1_missing_all_observed_equals_complete_filter_exactly_in_stan(stan_vals) -> None:
    np.testing.assert_array_equal(stan_vals["ll_tv"][0], stan_vals["ll_complete_tv"])
    np.testing.assert_array_equal(stan_vals["ll_const"][0], stan_vals["ll_complete_const"])


def test_g1_missing_nan_in_stan_data_is_never_read(stan_vals, systems, data, masks) -> None:
    """cmdstanpy writes NaN to the JSON data file as NaN and CmdStan accepts
    it in a ``matrix`` -- the filter never reads a masked entry, so NaN at
    the LAST mask's missing entries changes nothing for that mask. (The
    production path still writes 0.0 there: ``smoother.zero_masked``.)"""
    yobs, x = data
    with_nan = stan_batch(systems[:5], yobs, x, masks, nan_at_masked=True)
    np.testing.assert_array_equal(with_nan["ll_tv"][-1], stan_vals["ll_tv"][-1][:5])


# ---------------------------------------------------------------------------
# Identity: the default (complete-data) renders and run ids are unchanged
# ---------------------------------------------------------------------------


def _identity(rel: str) -> dict:
    from macrotoolkit.data import load_data
    from macrotoolkit.render import render_stan_source, stan_source_hash
    from macrotoolkit.run import build_render_context, compute_run_id
    from specs.schema import get_family
    from specs.schema.base import load_spec

    path = REPO_ROOT / rel
    spec = load_spec(str(path))
    src = render_stan_source(get_family(spec.model.family).template, build_render_context(spec))
    sh = stan_source_hash(src)
    _, raw, _ = load_data(spec, path)
    return {
        "stan": sh,
        "est": hashlib.sha256(spec.to_estimation_yaml().encode()).hexdigest(),
        "run_id": compute_run_id(spec, raw, sh, "2.36.0")[1],
    }


@pytest.mark.parametrize("rel", sorted(json.loads(IDENTITY_FIXTURE.read_text())))
def test_every_example_spec_keeps_its_pre_e7_render_and_run_id(rel: str) -> None:
    pinned = json.loads(IDENTITY_FIXTURE.read_text())[rel]
    assert _identity(rel) == pinned


# ---------------------------------------------------------------------------
# Schema / loader
# ---------------------------------------------------------------------------


def _ll_options(**kw) -> dict:
    base = {
        "name": "e7_ll", "observables": ["y1", "y2"],
        "equations": {"measurement": ["y1 = mu + e1", "y2 = mu + e2"], "transition": ["mu = mu[-1] + eta"]},
        "parameters": {"s_eta": {"dist": "half_normal", "sd": 0.3}, "s1": {"dist": "half_normal", "sd": 1.0},
                       "s2": {"dist": "half_normal", "sd": 1.0}},
        "shocks": {"eta": {"sd": "s_eta"}, "e1": {"sd": "s1"}, "e2": {"sd": "s2"}},
        "initial_state": {"mu": {"mean": 0.0, "sd": 5.0}},
    }
    base.update(kw)
    return base


def test_missing_observables_empty_is_omitted_from_serialization() -> None:
    from specs.schema.authored import AuthoredOptions

    a = AuthoredOptions.model_validate(_ll_options())
    b = AuthoredOptions.model_validate(_ll_options(missing_observables=[]))
    assert "missing_observables" not in a.model_dump(mode="json")
    assert a.model_dump(mode="json") == b.model_dump(mode="json")
    c = AuthoredOptions.model_validate(_ll_options(missing_observables=["y2"]))
    assert c.model_dump(mode="json")["missing_observables"] == ["y2"]
    assert AuthoredOptions.model_validate(c.model_dump(mode="json")).missing_observables == ["y2"]


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"missing_observables": ["nope"]}, "is not an observable"),
        ({"missing_observables": ["y1", "y1"]}, "twice"),
        (
            {"missing_observables": ["y1"], "equations": {"measurement": ["y1 = b*y1[-1] + mu + e1", "y2 = mu + e2"],
                                                          "transition": ["mu = mu[-1] + eta"]},
             "parameters": {"b": {"dist": "normal", "mu": 0.0, "sd": 0.5}, "s_eta": {"dist": "half_normal", "sd": 0.3},
                            "s1": {"dist": "half_normal", "sd": 1.0}, "s2": {"dist": "half_normal", "sd": 1.0}}},
            "regressor matrix",
        ),
    ],
)
def test_missing_observables_validation(kw, msg) -> None:
    from specs.schema.authored import AuthoredOptions

    with pytest.raises(ValueError, match=msg):
        AuthoredOptions.model_validate(_ll_options(**kw))


def test_loader_accepts_nan_only_in_declared_columns(tmp_path: Path) -> None:
    from macrotoolkit.data import load_data
    from specs.schema.base import RunSpec

    df = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=6, freq="YS").strftime("%Y-%m-%d"),
                       "a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0], "b": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})
    df.to_csv(tmp_path / "d.csv", index=False)

    def spec(missing):
        return RunSpec.model_validate({
            "model": {"family": "authored", "options": _ll_options(missing_observables=missing)},
            "data": {"file": "d.csv", "date_column": "date", "mapping": {"y1": "a", "y2": "b"}},
        })

    out, _, _ = load_data(spec(["y1", "y2"]), base_dir=tmp_path)
    assert out["y1"].isna().sum() == 1 and out["y2"].isna().sum() == 1
    with pytest.raises(ValueError, match="missing or not numeric"):
        load_data(spec(["y1"]), base_dir=tmp_path)
    with pytest.raises(ValueError, match="missing or not numeric"):
        load_data(spec([]), base_dir=tmp_path)
    (tmp_path / "d.csv").write_text((tmp_path / "d.csv").read_text().replace("3.0", "oops", 1))
    with pytest.raises(ValueError, match="not numeric"):
        load_data(spec(["y1", "y2"]), base_dir=tmp_path)


def test_authored_stan_data_carries_mask_and_zeroed_yobs() -> None:
    from macrotoolkit.authoring.compile import compile_model

    c = compile_model(_ll_options(missing_observables=["y1", "y2"]))
    df = pd.DataFrame({"y1": [1.0, np.nan, 3.0], "y2": [np.nan, 2.0, 3.0]})
    d = c.stan_data(df)
    assert d["obs_mask"].tolist() == [[1, 0], [0, 1], [1, 1]]
    assert np.all(np.isfinite(d["yobs"])) and d["yobs"][1, 0] == 0.0 and d["yobs"][0, 1] == 0.0
    c0 = compile_model(_ll_options())
    assert "obs_mask" not in c0.stan_data(df.fillna(0.0))
