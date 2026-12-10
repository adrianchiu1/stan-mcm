"""E6 (time-varying transition F_t, issue #16): Python-side oracles for the
filter, the RTS smoother, the Durbin-Koopman simulation smoother, the
shock recovery and the state-shock propagation on an F_t path. The
Stan-vs-Python gate and the constant-F pin live in tests/test_g1_mirror.py;
this file checks the mirror against algebra it does not share:

1. **Joint-Gaussian oracle.** Stack the states as a linear map of
   (xi_0, w_1..w_T) through the F_t path and the observations through Z;
   the filter's log-likelihood equals log N(y_obs | mu, Sigma), and the RTS
   smoothed mean/variance equal the Gaussian conditional moments
   E[xi | y_obs], Var[xi | y_obs] -- which pins the smoother's use of
   F[t + 1] in the gain at t. Complete and masked (E7) data.
2. **DK.** The zero-noise seam reproduces the RTS smooth on an F_t path.
3. **Shocks.** A state path simulated from known shocks through an F_t
   path is inverted back to those shocks; the per-shock components
   propagated through the path sum to the drawn path (the HD identity).
"""
from __future__ import annotations

import numpy as np
import pytest

from g1_harness import (
    C_FIXED,
    SYNTHETIC_DATA,
    _lw_F_path,
    apply_mask,
    generate_f_scales,
    generate_mask,
    generate_parameter_points,
)
from macrotoolkit.smoother import (
    _as_F_path,
    build_lw_matrices,
    build_lw_regressors,
    default_initial_state,
    kalman_loglik,
    kalman_smoother,
    recover_shocks,
    simulate_smoother_draw,
)

_POINTS = generate_parameter_points(4, seed=20261216)
_YOBS, _X = build_lw_regressors(SYNTHETIC_DATA.y, SYNTHETIC_DATA.pi, SYNTHETIC_DATA.r)
_T = _YOBS.shape[0]
_XI00, _P00 = default_initial_state(float(SYNTHETIC_DATA.y[4]))
_MISS = generate_mask(_T)
# a wider F_t path than G1's (its scales to the 4th power, about four times
# the spread) so a wrong F index is not hidden in rounding
_FS = generate_f_scales(_POINTS, _T, seed=20261217) ** 4


def _system(i: int):
    F, Q, A, Z, R = build_lw_matrices(_POINTS[i], c=_POINTS[i].get("c", C_FIXED))
    return _lw_F_path(F, _FS[i]), Q, A, Z, R


def _joint_gaussian(yobs, x, F_path, Q, A, Z, R, xi00, P00):
    """(loglik, E[xi | y_obs], Var[xi_t | y_obs] per t) by dense algebra on
    the stacked innovation vector (xi_0 - xi00, w_1, ..., w_T)."""
    T, m = yobs.shape
    n = xi00.shape[0]
    N = n + T * n
    G = np.zeros((T * n, N))
    mean_xi = np.zeros((T, n))
    blk = np.zeros((n, N))
    blk[:, :n] = np.eye(n)
    mprev = xi00.copy()
    for t in range(T):
        blk = F_path[t] @ blk
        blk[:, n + t * n : n + (t + 1) * n] += np.eye(n)
        G[t * n : (t + 1) * n] = blk
        mprev = F_path[t] @ mprev
        mean_xi[t] = mprev
    D = np.zeros((N, N))
    D[:n, :n] = P00
    for t in range(T):
        D[n + t * n : n + (t + 1) * n, n + t * n : n + (t + 1) * n] = Q
    Zb = np.kron(np.eye(T), Z)
    Rb = np.kron(np.eye(T), R)
    mu = (x @ A).reshape(-1) + Zb @ mean_xi.reshape(-1)
    Sxx = G @ D @ G.T
    Syy = Zb @ Sxx @ Zb.T + Rb
    Sxy = Sxx @ Zb.T
    y = yobs.reshape(-1)
    keep = ~np.isnan(y)
    S = Syy[np.ix_(keep, keep)]
    r = y[keep] - mu[keep]
    L = np.linalg.cholesky(0.5 * (S + S.T))
    u = np.linalg.solve(L, r)
    ll = float(-0.5 * (keep.sum() * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + u @ u))
    K = np.linalg.solve(S, Sxy[:, keep].T).T
    cond_mean = mean_xi.reshape(-1) + K @ r
    cond_var = Sxx - K @ Sxy[:, keep].T
    var_t = np.array([np.diag(cond_var[t * n : (t + 1) * n, t * n : (t + 1) * n]) for t in range(T)])
    return ll, cond_mean.reshape(T, n), var_t


@pytest.mark.parametrize("masked", [False, True], ids=["complete", "masked"])
def test_filter_and_rts_smoother_equal_joint_gaussian_on_F_path(masked: bool) -> None:
    yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
    worst_ll = worst_mean = worst_var = 0.0
    for i in range(len(_POINTS)):
        F_path, Q, A, Z, R = _system(i)
        out = kalman_smoother(yobs, _X, F_path, Q, A, Z, R, _XI00, _P00)
        ll, mean, var = _joint_gaussian(yobs, _X, F_path, Q, A, Z, R, _XI00, _P00)
        assert out["loglik"] == kalman_loglik(yobs, _X, F_path, Q, A, Z, R, _XI00, _P00)
        rel = abs(out["loglik"] - ll) / abs(ll)
        worst_ll = max(worst_ll, rel)
        assert rel < 1e-9, f"point {i}: KF {out['loglik']!r} vs joint Gaussian {ll!r}"
        scale = np.sqrt(np.maximum(var, 1e-12))
        d_mean = np.max(np.abs(out["xi_smooth"] - mean) / scale)
        d_var = np.max(np.abs(np.diagonal(out["P_smooth"], axis1=1, axis2=2) - var) / np.maximum(var, 1e-12))
        worst_mean, worst_var = max(worst_mean, d_mean), max(worst_var, d_var)
        assert d_mean < 1e-6, f"point {i}: smoothed mean off by {d_mean:.2e} sd"
        assert d_var < 1e-6, f"point {i}: smoothed variance off by {d_var:.2e} (relative)"
    print(f"E6 oracle ({'masked' if masked else 'complete'}): loglik rel {worst_ll:.2e}, "
          f"smoothed mean {worst_mean:.2e} sd, variance rel {worst_var:.2e}")


def test_a_constant_F_path_is_the_constant_F() -> None:
    """T copies of F through the path argument == the matrix argument, bit
    for bit (the wrappers' tiling is the only difference)."""
    F, Q, A, Z, R = build_lw_matrices(_POINTS[0], c=C_FIXED)
    tiled = np.repeat(F[None], _T, axis=0)
    a = kalman_smoother(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00)
    b = kalman_smoother(_YOBS, _X, tiled, Q, A, Z, R, _XI00, _P00)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_F_path_length_is_validated() -> None:
    F, *_ = build_lw_matrices(_POINTS[0], c=C_FIXED)
    with pytest.raises(ValueError, match="Time-varying F has 3 entries but yobs has T="):
        _as_F_path(np.repeat(F[None], 3, axis=0), _T)
    with pytest.raises(ValueError, match="F must be"):
        _as_F_path(np.zeros(3), _T)


def test_dk_zero_noise_reproduces_rts_smooth_on_F_path() -> None:
    from macrotoolkit.families.lw_sv import LW_STATE_META

    for masked in (False, True):
        yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
        F_path, Q, A, Z, R = _system(1)
        sm = kalman_smoother(yobs, _X, F_path, Q, A, Z, R, _XI00, _P00)["xi_smooth"]
        d = simulate_smoother_draw(yobs, _X, F_path, Q, A, Z, R, _XI00, _P00, np.random.default_rng(0),
                                   zero_noise=True, meta=LW_STATE_META)
        np.testing.assert_allclose(d.xi_draw, sm, rtol=0, atol=1e-9)


def test_dk_with_F_path_needs_the_generic_shock_recovery() -> None:
    F_path, Q, A, Z, R = _system(0)
    with pytest.raises(ValueError, match="needs `meta`"):
        simulate_smoother_draw(_YOBS, _X, F_path, Q, A, Z, R, _XI00, _P00, np.random.default_rng(0))


def test_shocks_recovered_through_F_path_and_components_sum_to_path() -> None:
    """Simulate xi_t = F_t xi_{t-1} + B eps_t from known shocks, recover
    them through the F_t path, and decompose the path into per-shock
    components propagated through the same path (+ the init residual)."""
    from macrotoolkit.families.lw_sv import LW_STATE_META
    from macrotoolkit.results_core import state_components

    meta = LW_STATE_META
    F_path, Q, A, Z, R = _system(2)
    rng = np.random.default_rng(20261218)
    eps = {s: rng.normal(0.0, 0.5, _T) for s in meta.state_shocks}
    xi = np.zeros((_T, meta.n_state))
    prev = _XI00.copy()
    for t in range(_T):
        prev = F_path[t] @ prev + sum(meta.injection_vector(s) * eps[s][t] for s in meta.state_shocks)
        xi[t] = prev
    state, _ = recover_shocks(xi, _XI00, _YOBS, _X, A, Z, F_path, meta)
    for s in meta.state_shocks:
        np.testing.assert_allclose(state[s], eps[s], rtol=0, atol=1e-9)
    comps = state_components(F_path, meta, xi, state)
    np.testing.assert_allclose(sum(comps.values()), xi, rtol=0, atol=1e-9)
    # the init residual is the prior mean propagated through the path
    prop = np.zeros_like(xi)
    prev = _XI00.copy()
    for t in range(_T):
        prev = F_path[t] @ prev
        prop[t] = prev
    np.testing.assert_allclose(comps["init"], prop, rtol=0, atol=1e-8)


def test_impulse_response_refuses_an_F_path() -> None:
    from macrotoolkit.families.lw_sv import LW_STATE_META
    from macrotoolkit.results_core import impulse_response

    F_path, Q, A, Z, R = _system(0)
    with pytest.raises(ValueError, match="no single impulse response"):
        impulse_response(F_path, A, Z, LW_STATE_META, LW_STATE_META.state_shocks[0], 1.0, 8)


def test_constant_F_smoother_outputs_reproduce_pre_ft_fixture_exactly() -> None:
    """The E6 SMOOTHER PIN (numerics review S1): the RTS smooth (mean and
    covariance), a seeded DK draw and its recovered shocks at five G1
    points, complete and masked, captured from the pre-E6 commit
    (scripts/capture_smoother_pin.py -> tests/fixtures/g1/pre_ft_smoother.npz)
    and reproduced with difference EXACTLY 0.0 (NaN where E7 makes a
    measurement shock unidentified)."""
    import importlib.util
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("capture_smoother_pin", root / "scripts" / "capture_smoother_pin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pinned = np.load(root / "tests" / "fixtures" / "g1" / "pre_ft_smoother.npz")
    with tempfile.TemporaryDirectory() as tmp:
        dest = str(Path(tmp) / "now.npz")
        mod.main(str(root), dest)
        now = np.load(dest)
        assert sorted(now.files) == sorted(pinned.files)
        for k in pinned.files:
            np.testing.assert_array_equal(now[k], pinned[k], err_msg=f"E6 smoother pin: {k}")


def test_simulate_forward_refuses_an_F_path() -> None:
    from macrotoolkit.engine import simulate_forward

    F_path, Q, A, Z, R = _system(0)
    with pytest.raises(ValueError, match="needs a constant transition F"):
        simulate_forward(F_path, Q, A, Z, None, None, None, None, None, None, 4, np.random.default_rng(0))
