"""E7 (missing observations, issue #15): Python-side oracles for the
row-selecting Kalman filter and the Durbin-Koopman smoother on a sparse
observation pattern. The Stan-vs-Python gate and the complete-data pin live
in tests/test_g1_mirror.py; this file checks the mirror against algebra it
does not share:

1. **Joint-Gaussian oracle.** The KF log-likelihood of the observed cells
   equals log N(y_obs | mu, Sigma) of the stacked observed cells, with mu
   and Sigma built directly from the state-space form (no recursion shared
   with the filter).
2. **Structural identities.** Nothing observed -> loglik 0 and the filtered
   state equals the prediction; a row missing in EVERY period equals the
   model with that row deleted.
3. **DK smoother.** The zero-noise seam reproduces the RTS smooth exactly on
   masked data; DK draws converge to the masked RTS mean/variance; the
   recovered measurement shocks are NaN exactly where the data are.
"""
from __future__ import annotations

import numpy as np

from g1_harness import (
    C_FIXED,
    SYNTHETIC_DATA,
    apply_mask,
    generate_h_paths,
    generate_mask,
    generate_parameter_points,
)
from macrotoolkit.smoother import (
    build_lw_matrices,
    build_lw_regressors,
    default_initial_state,
    kalman_loglik,
    kalman_smoother,
    simulate_smoother_draw,
)

_POINTS = generate_parameter_points(5, seed=20261211)
_YOBS, _X = build_lw_regressors(SYNTHETIC_DATA.y, SYNTHETIC_DATA.pi, SYNTHETIC_DATA.r)
_T = _YOBS.shape[0]
_XI00, _P00 = default_initial_state(float(SYNTHETIC_DATA.y[4]))
_MISS = generate_mask(_T)


def _matrices(p):
    return build_lw_matrices(p, c=p.get("c", C_FIXED))


def _joint_gaussian_loglik(yobs, x, F, Q, A, Z, R_path, xi00, P00) -> float:
    """log N(y_obs | mu, Sigma) over the OBSERVED cells, built by stacking:
    xi_t = F^t xi00 + F^t u_0 + sum_{s<=t} F^{t-s} w_s with u_0 ~ N(0, P00),
    w_s ~ N(0, Q); y_t = A'x_t + Z xi_t + e_t. Dense algebra on the
    (n + T n)-dimensional innovation vector -- shares nothing with the
    filter's recursion."""
    T, m = yobs.shape
    n = F.shape[0]
    N = n + T * n
    G = np.zeros((T * n, N))            # stacked states as a linear map of (u_0, w_1..w_T)
    mean_xi = np.zeros((T, n))
    m_prev = xi00.copy()
    blk = np.zeros((n, N))
    blk[:, :n] = np.eye(n)              # xi_0 - xi00 = u_0
    for t in range(T):
        blk = F @ blk
        blk[:, n + t * n : n + (t + 1) * n] += np.eye(n)
        G[t * n : (t + 1) * n] = blk
        m_prev = F @ m_prev
        mean_xi[t] = m_prev
    D = np.zeros((N, N))
    D[:n, :n] = P00
    for t in range(T):
        D[n + t * n : n + (t + 1) * n, n + t * n : n + (t + 1) * n] = Q
    Zb = np.zeros((T * m, T * n))
    Rb = np.zeros((T * m, T * m))
    mu = np.zeros(T * m)
    for t in range(T):
        Zt = Z[t] if Z.ndim == 3 else Z
        Zb[t * m : (t + 1) * m, t * n : (t + 1) * n] = Zt
        Rb[t * m : (t + 1) * m, t * m : (t + 1) * m] = R_path[t]
        mu[t * m : (t + 1) * m] = A.T @ x[t] + Zt @ mean_xi[t]
    ZG = Zb @ G
    Sigma = ZG @ D @ ZG.T + Rb
    y = yobs.reshape(-1)
    keep = ~np.isnan(y)
    S = Sigma[np.ix_(keep, keep)]
    r = y[keep] - mu[keep]
    L = np.linalg.cholesky(0.5 * (S + S.T))
    u = np.linalg.solve(L, r)
    return float(-0.5 * (keep.sum() * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + u @ u))


def _R_path(R, h=None):
    if h is None:
        return np.repeat(R[None], _T, axis=0)
    out = np.zeros((_T, 2, 2))
    out[:, 0, 0] = np.exp(h[:, 0])
    out[:, 1, 1] = np.exp(h[:, 1])
    return out


def _dense_R_and_Z_paths(p, R, seed):
    """A non-diagonal R_t path (R_t = M D_t M', the S8 E5 form, with an
    off-diagonal loading) and a Z_t path (the constant Z with a per-period
    perturbation of every loading) -- the parts of the masked core the
    constant-Z, diagonal-R oracle above does not reach."""
    rng = np.random.default_rng(seed)
    M = np.array([[1.0, 0.0], [0.4, 1.0]])
    d = np.exp(rng.normal(0.0, 0.3, size=(_T, 2))) * np.diag(R)
    R_path = np.einsum("ij,tj,kj->tik", M, d, M)
    F, Q, A, Z, _ = _matrices(p)
    Z_path = Z[None] + rng.normal(0.0, 0.05, size=(_T,) + Z.shape)
    return R_path, Z_path


def test_masked_kf_equals_joint_gaussian_of_observed_cells() -> None:
    """Oracle 1: constant R and an SV-style R_t path, at five prior points;
    relative agreement 1e-9 (two different float algorithms)."""
    yobs = apply_mask(_YOBS, _MISS)
    h = generate_h_paths(_POINTS, _T)
    worst = 0.0
    for i, p in enumerate(_POINTS):
        F, Q, A, Z, R = _matrices(p)
        for R_path in (_R_path(R), _R_path(R, h[i])):
            kf = kalman_loglik(yobs, _X, F, Q, A, Z, R_path, _XI00, _P00)
            ref = _joint_gaussian_loglik(yobs, _X, F, Q, A, Z, R_path, _XI00, _P00)
            rel = abs(kf - ref) / abs(ref)
            worst = max(worst, rel)
            assert rel < 1e-9, f"point {i}: masked KF {kf!r} vs joint Gaussian {ref!r} (rel {rel:.2e})"
    # and the complete-data case through the same oracle
    F, Q, A, Z, R = _matrices(_POINTS[0])
    kf = kalman_loglik(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00)
    ref = _joint_gaussian_loglik(_YOBS, _X, F, Q, A, Z, _R_path(R), _XI00, _P00)
    assert abs(kf - ref) / abs(ref) < 1e-9
    print(f"E7 joint-Gaussian oracle: worst relative difference {worst:.2e}")


def test_masked_kf_with_dense_R_and_Z_path_equals_joint_gaussian() -> None:
    """Oracle 1 on the full core: a non-diagonal R_t path (so ``R[o, o]`` is
    a genuine marginal, not a diagonal pick) and a Z_t path, masked."""
    yobs = apply_mask(_YOBS, _MISS)
    worst = 0.0
    for i, p in enumerate(_POINTS):
        F, Q, A, Z, R = _matrices(p)
        R_path, Z_path = _dense_R_and_Z_paths(p, R, seed=100 + i)
        kf = kalman_loglik(yobs, _X, F, Q, A, Z_path, R_path, _XI00, _P00)
        ref = _joint_gaussian_loglik(yobs, _X, F, Q, A, Z_path, R_path, _XI00, _P00)
        rel = abs(kf - ref) / abs(ref)
        worst = max(worst, rel)
        assert rel < 1e-9, f"point {i}: masked KF {kf!r} vs joint Gaussian {ref!r} (rel {rel:.2e})"
    print(f"E7 joint-Gaussian oracle (dense R_t, Z_t): worst relative difference {worst:.2e}")


def test_nothing_observed_gives_zero_loglik_and_filtered_equals_predicted() -> None:
    F, Q, A, Z, R = _matrices(_POINTS[0])
    yobs = np.full_like(_YOBS, np.nan)
    out = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
    assert out["loglik"] == 0.0
    np.testing.assert_array_equal(out["xi_filt"], out["xi_pred"])
    np.testing.assert_array_equal(out["P_filt"], out["P_pred"])
    # with no data the smoothed mean is the prior mean propagated
    xi = _XI00.copy()
    for t in range(_T):
        xi = F @ xi
        np.testing.assert_allclose(out["xi_smooth"][t], xi, rtol=0, atol=1e-9)


def test_row_missing_everywhere_equals_the_model_without_that_row() -> None:
    """Oracle 2: pi missing in every period == the y-only model (rows,
    loadings, covariances and A columns deleted)."""
    for p in _POINTS:
        F, Q, A, Z, R = _matrices(p)
        yobs = _YOBS.copy()
        yobs[:, 1] = np.nan
        masked = kalman_loglik(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
        dropped = kalman_loglik(_YOBS[:, :1], _X, F, Q, A[:, :1], Z[:1], R[:1, :1], _XI00, _P00)
        assert abs(masked - dropped) < 1e-12 * max(1.0, abs(dropped))


def test_dk_zero_noise_reproduces_masked_rts_smooth() -> None:
    p = _POINTS[1]
    F, Q, A, Z, R = _matrices(p)
    yobs = apply_mask(_YOBS, _MISS)
    sm = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00)["xi_smooth"]
    d = simulate_smoother_draw(yobs, _X, F, Q, A, Z, R, _XI00, _P00, np.random.default_rng(0), zero_noise=True)
    np.testing.assert_allclose(d.xi_draw, sm, rtol=0, atol=1e-9)


def test_dk_zero_noise_reproduces_masked_rts_smooth_with_dense_R_and_Z_path() -> None:
    p = _POINTS[4]
    F, Q, A, Z, R = _matrices(p)
    R_path, Z_path = _dense_R_and_Z_paths(p, R, seed=200)
    yobs = apply_mask(_YOBS, _MISS)
    sm = kalman_smoother(yobs, _X, F, Q, A, Z_path, R_path, _XI00, _P00)["xi_smooth"]
    from macrotoolkit.families.lw_sv import LW_STATE_META  # the meta-driven shock recovery handles a Z_t path

    d = simulate_smoother_draw(
        yobs, _X, F, Q, A, Z_path, R_path, _XI00, _P00, np.random.default_rng(0), zero_noise=True, meta=LW_STATE_META
    )
    np.testing.assert_allclose(d.xi_draw, sm, rtol=0, atol=1e-9)


def test_dk_draws_converge_to_masked_rts_smoother() -> None:
    """Monte Carlo mean/variance of DK draws on masked data vs the masked
    RTS smoother (the S4 gate's margins: 5 se on the mean, 6 se on the
    variance), and the plus path must carry the mask (without it the draws
    would be conditioned on simulated values in the missing cells)."""
    p = _POINTS[2]
    F, Q, A, Z, R = _matrices(p)
    yobs = apply_mask(_YOBS, _MISS)
    real = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
    xs, Ps = real["xi_smooth"], real["P_smooth"]
    n_draws = 3000
    rng = np.random.default_rng(20261212)
    draws = np.empty((n_draws,) + xs.shape)
    for i in range(n_draws):
        draws[i] = simulate_smoother_draw(yobs, _X, F, Q, A, Z, R, _XI00, _P00, rng, xi_smooth=xs).xi_draw
    v = np.diagonal(Ps, axis1=1, axis2=2)
    z_mean = np.abs(draws.mean(0) - xs) / np.sqrt(v / n_draws)
    z_var = np.abs(draws.var(0, ddof=1) - v) / (v * np.sqrt(2.0 / (n_draws - 1)))
    assert z_mean.max() <= 5.0, f"worst mean z {z_mean.max():.2f}"
    assert z_var.max() <= 6.0, f"worst variance z {z_var.max():.2f}"


def test_recovered_measurement_shocks_are_nan_exactly_where_missing() -> None:
    from macrotoolkit.families.lw_sv import LW_STATE_META  # the hand family's declared metadata

    p = _POINTS[3]
    F, Q, A, Z, R = _matrices(p)
    yobs = apply_mask(_YOBS, _MISS)
    d = simulate_smoother_draw(yobs, _X, F, Q, A, Z, R, _XI00, _P00, np.random.default_rng(1), meta=LW_STATE_META)
    for j, name in enumerate(("is", "pc")):
        np.testing.assert_array_equal(np.isnan(d.meas_shocks[name]), _MISS[:, j])
    for s in d.state_shocks.values():
        assert np.all(np.isfinite(s))
