"""Issue #20: filtered (one-sided) state output that leaves out the
restrictions' pseudo-observations -- HLW-SV-V3a exports r* as the
filtered path without its z-anchor and year-tie rows, with z started at
the draw's smoothed pre-sample value at variance 0.

Ladder: ``kalman_filter`` against dense joint-Gaussian algebra (the
conditional moments of xi_t given y_1..t, masked data and an F_t path);
the initial-state recipe; the per-period draw against its moments (Monte
Carlo); and on a fitted run with both #17/#18 restrictions, the output
against a direct filter call on the structural system, its smoothed
start against the run's own state draws, and the pseudo-observations
demonstrably left out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from g1_harness import apply_mask
from macrotoolkit.accumulators import Accumulators, augment_system
from macrotoolkit.smoother import kalman_filter, kalman_smoother
from test_restrictions_core import _MISS, _N, _P00, _T, _X, _XI00, _YOBS, _joint_gaussian, _system

SEED = 20261228


def lagged_drift():
    """#18's tied trend with the drift entering at two lags, so d carries a
    lag slot (as V3a's z does) and its pre-sample value is in the smoothed
    path; both restrictions (the d window mean and the yearly tau tie)."""
    from macrotoolkit import authoring as au
    from test_restrictions_ties import tie

    return au.Model(
        "e20_lagged_drift", observables=["y"],
        measurement=["y = tau + e_y"], transition=["tau = tau[-1] + 0.5*d[-1] + 0.5*d[-2] + eta", "d = d[-1] + zeta"],
        parameters={"s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "d": au.init(0.5, 1.0)},
        restrictions={"d_anchor": au.window_mean("d", start="1995Q1", end="2004Q4", value=0.5, sd=0.01), "tau_tie": tie()},
        auxiliary=["gap_ext"],
    )


def _no_restrictions(T: int) -> Accumulators:
    return Accumulators(Lw=np.zeros((0, _N)), u=np.zeros((T, 0)), c=np.ones((T, 0)), sd=np.zeros(0),
                        ypseudo=np.zeros((T, 0)))


@pytest.mark.parametrize("masked", [False, True])
def test_kalman_filter_equals_the_one_sided_conditional_moments(masked: bool) -> None:
    yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
    F, Q, A, Z, R = _system(1, tv_f=masked)
    kf = kalman_filter(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
    sm = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
    for key in ("loglik", "xi_filt", "P_filt", "xi_pred", "P_pred"):
        np.testing.assert_array_equal(kf[key], sm[key])
    worst = 0.0
    for t in (0, 5, 17, 30, _T - 1):
        Ft = F if F.ndim == 2 else F[: t + 1]
        _, mean, var = _joint_gaussian(yobs[: t + 1], _X[: t + 1], Ft, Q, A, Z, R, _XI00, _P00, _no_restrictions(t + 1))
        sd = np.sqrt(np.maximum(var[t], 1e-12))
        d_mean = np.max(np.abs(kf["xi_filt"][t] - mean[t]) / sd)
        d_var = np.max(np.abs(np.diag(kf["P_filt"][t]) - var[t]) / np.maximum(var[t], 1e-12))
        assert d_mean < 1e-6 and d_var < 1e-6, (t, d_mean, d_var)
        worst = max(worst, d_mean, d_var)
    print(f"#20 filter oracle (masked={masked}): worst {worst:.2e}")


def test_draw_from_filtered_matches_its_moments() -> None:
    from macrotoolkit.authoring.results import draw_from_filtered

    rng = np.random.default_rng(SEED)
    T, n = 3, 4
    B = rng.normal(size=(T, n, n))
    P = np.einsum("tij,tkj->tik", B, B)
    P[1, 2, :] = P[1, :, 2] = 0.0  # a period with one slot known exactly
    mean = rng.normal(size=(T, n))
    slots = [0, 2, 3]
    draws = np.stack([draw_from_filtered(mean, P, slots, rng) for _ in range(6000)])
    for t in range(T):
        C = P[t][np.ix_(slots, slots)]
        se = np.sqrt(np.diag(C) / draws.shape[0])
        # the known slot draws with the 1e-12 jitter variance (sd 1e-6)
        assert np.all(np.abs(draws[:, t].mean(axis=0) - mean[t, slots]) < 4.5 * se + 1e-6)
        np.testing.assert_allclose(np.cov(draws[:, t].T), C, atol=0.1 * np.max(np.diag(C)))
    assert np.std(draws[:, 1, 1]) < 1e-5  # the known slot stays (almost) put


def test_filtered_initial_state_recipe() -> None:
    from macrotoolkit.authoring.results import filtered_initial_state
    c = lagged_drift().compiled()
    labels = list(c.meta.state_labels)
    rng = np.random.default_rng(1)
    xi00 = rng.normal(size=len(labels))
    P00 = np.diag(rng.uniform(1, 2, len(labels)))
    xi_draw = rng.normal(size=(10, len(labels)))
    xi0, P0 = filtered_initial_state(c, xi00, P00, xi_draw, ["d"])
    d_slots = [i for i, (nm, _) in enumerate(labels) if nm == "d"]
    assert len(d_slots) == 2
    assert np.all(xi0[d_slots] == xi_draw[0, labels.index(("d", -1))])
    assert np.all(P0[d_slots, :] == 0.0) and np.all(P0[:, d_slots] == 0.0)
    other = [i for i in range(len(labels)) if i not in d_slots]
    np.testing.assert_array_equal(xi0[other], xi00[other])
    np.testing.assert_array_equal(P0[np.ix_(other, other)], P00[np.ix_(other, other)])
    np.testing.assert_array_equal(filtered_initial_state(c, xi00, P00, xi_draw, [])[0], xi00)
    with pytest.raises(ValueError, match="carries no lag slot"):
        filtered_initial_state(c, xi00, P00, xi_draw, ["tau"])
    with pytest.raises(ValueError, match="is not a state"):
        filtered_initial_state(c, xi00, P00, xi_draw, ["zz"])
    # review S1: a state carried lagged has no defined pre-sample start here
    from macrotoolkit import authoring as au

    lagged = au.Model(
        "e20_carried_lagged", observables=["y"], measurement=["y = tau + 0.5*g[-1] + e_y"],
        transition=["tau = tau[-1] + eta", "g[-1] = g[-2] + zeta"],
        parameters={"s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "g": au.init(0.0, 1.0)},
    ).compiled()
    assert lagged.structure.head_offset["g"] == 1
    n = lagged.meta.n_state
    with pytest.raises(ValueError, match="is carried lagged"):
        filtered_initial_state(lagged, np.zeros(n), np.eye(n), np.zeros((3, n)), ["g"])


def test_filtered_moments_build_the_z_path_for_data_loadings() -> None:
    """Review: the data-loadings branch (Z_t = Z0 + sum_j x_tj Zx_j) is the
    one the run test does not reach; checked against a direct call with the
    compiled Z path."""
    from macrotoolkit import authoring as au
    from macrotoolkit.authoring.results import filtered_moments_for_draw
    from macrotoolkit.results_core import DrawMatrices

    m = au.Model(
        "e20_loadings", observables=["y"], exogenous=["w"],
        measurement=["y = tau + beta*w + e_y"], transition=["tau = tau[-1] + eta", "beta = beta[-1] + zeta"],
        parameters={"s_y": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_zeta": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "eta": au.shock("s_eta"), "zeta": au.shock("s_zeta")},
        initial_state={"tau": au.init(0.0, 5.0), "beta": au.init(1.0, 1.0)},
    )
    c = m.compiled()
    assert c.has_data_loadings
    rng = np.random.default_rng(3)
    T = 40
    w = rng.normal(size=T)
    df = __import__("pandas").DataFrame({"y": np.cumsum(rng.normal(size=T)) + 1.5 * w, "w": w})
    yobs, x = c.regressors(c.series_arrays(df))
    params = {"s_y": 0.7, "s_eta": 0.3, "s_zeta": 0.05}
    dm = DrawMatrices(F=c.build_F(params), Q=c.build_Q(params), A=c.build_A(params), Z=c.build_Z(params),
                      R=c.build_R(params), extras=dict(params), M=c.build_M(params), loadings=c.build_loadings(params))
    xi00, P00 = np.array([0.0, 1.0]), np.diag([25.0, 1.0])
    got = filtered_moments_for_draw(c, yobs, x, dm, xi00, P00, np.zeros((T, 2)), [])
    want = kalman_filter(yobs, x, dm.F, dm.Q, dm.A, c.build_Z_path(params, x), dm.R, xi00, P00)
    np.testing.assert_array_equal(got["xi_filt"], want["xi_filt"])
    const_Z = kalman_filter(yobs, x, dm.F, dm.Q, dm.A, dm.Z, dm.R, xi00, P00)
    assert np.max(np.abs(const_Z["xi_filt"] - want["xi_filt"])) > 1e-3  # the path matters


def test_a_singular_block_is_an_error_naming_the_period() -> None:
    from macrotoolkit.authoring.results import draw_from_filtered

    P = np.tile(np.eye(2), (3, 1, 1))
    P[2] = np.array([[1.0, 0.0], [0.0, -1e-6]])
    with pytest.raises(np.linalg.LinAlgError, match="at period 2 is not positive definite"):
        draw_from_filtered(np.zeros((3, 2)), P, [0, 1], np.random.default_rng(0), where=" (posterior draw 5)")


@pytest.mark.authored
def test_filtered_output_on_a_run_with_restrictions(tmp_path: Path) -> None:
    from macrotoolkit import api as mtk
    from macrotoolkit.authoring.results import (
        _draw_loop,
        _head_slot,
        compute_filtered_state_draws,
        compute_state_draws,
        filtered_initial_state,
        load_authored_run,
    )
    from test_restrictions_ties import _data, _spec

    df = _data()
    spec = _spec(lagged_drift(), sampler={"chains": 2, "warmup": 300, "sampling": 300, "seed": SEED},
                 outputs={"smoother_draws": {"thin": 50}, "prior_predictive_draws": 5, "horizon": 4})
    run = load_authored_run(mtk.fit(spec, df, runs_root=tmp_path / "runs").run_dir)
    assert run.accumulators is not None and run.accumulators.r == 2
    fil = compute_filtered_state_draws(run, start_at_smoothed=["d"], seed=7)
    smoothed = compute_state_draws(run, seed=7)
    c = run.compiled
    n_draws = len(fil.draw_indices)
    assert n_draws >= 10 and fil.states["tau"].shape == (n_draws, run.T)
    np.testing.assert_array_equal(fil.draw_indices, smoothed.draw_indices)
    _, _, _, it = _draw_loop(run, 7)
    moved, started = [], []
    for j, (_, dm, sim) in enumerate(it):
        # the smoothed draw behind the start value is the run's own state draw
        np.testing.assert_array_equal(sim.xi_draw[:, _head_slot(c, "d")], smoothed.states["d"][j])
        xi0, P0 = filtered_initial_state(c, run.xi00, run.P00, sim.xi_draw, ["d"])
        direct = kalman_filter(run.yobs, run.x, dm.F, dm.Q, dm.A, dm.Z, dm.R, xi0, P0)
        for name in ("tau", "d"):
            slot = _head_slot(c, name)
            np.testing.assert_array_equal(fil.mean[name][j], direct["xi_filt"][:, slot])
            np.testing.assert_array_equal(fil.sd[name][j], np.sqrt(direct["P_filt"][:, slot, slot]))
        # with the pseudo-observations the one-sided path would differ
        aug = kalman_filter(*augment_system(run.yobs, run.x, dm.F, dm.Q, dm.A, dm.Z, dm.R, xi0, P0, run.accumulators))
        moved.append(np.max(np.abs(aug["xi_filt"][:, _head_slot(c, "tau")] - fil.mean["tau"][j])))
        # the start recipe is what the output used: the plain (xi00, P00) start differs
        plain = kalman_filter(run.yobs, run.x, dm.F, dm.Q, dm.A, dm.Z, dm.R, run.xi00, run.P00)
        started.append(np.max(np.abs(plain["xi_filt"][:, _head_slot(c, "d")] - fil.mean["d"][j])))
    assert min(moved) > 1e-6, moved
    assert min(started) > 1e-6, started
    assert all(np.all(np.isfinite(v)) for v in fil.states.values())
    z = (fil.states["tau"] - fil.mean["tau"]) / fil.sd["tau"]
    assert abs(float(np.mean(z))) < 0.2 and 0.8 < float(np.std(z)) < 1.2
