"""Issue #17 (a window-mean linear restriction as a pseudo-observation):
Python-side oracles for the accumulator algebra
(``macrotoolkit.accumulators``) and the backward state smoother it needs
(``kalman_smoother(method="dk")``). The Stan-vs-Python gate lives in
tests/test_g1_mirror.py; this file checks the mirror against algebra it
does not share:

1. **Joint-Gaussian oracle.** A window-mean restriction is an extra
   Gaussian observation ``(1/n) sum_{t in W} Lw xi_t + e``, ``e ~ N(0,
   sd^2)``, of the stacked states. The augmented filter's log-likelihood
   equals log N of the observed cells and the pseudo-observation, built
   directly from the state-space form; the structural part of the
   augmented smooth equals the Gaussian conditional moments given both.
2. **The backward smoother** equals the RTS smoother wherever RTS works
   (positive-definite P_{t+1|t}), and stays exact where it does not: an
   accumulator reset onto a slot makes P_{t|t-1} singular.
3. **DK** with accumulators: the zero-noise seam reproduces the smooth,
   and the draws converge to the conditional moments.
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
from macrotoolkit.accumulators import Accumulators, augment_system
from macrotoolkit.smoother import (
    build_lw_matrices,
    build_lw_regressors,
    default_initial_state,
    kalman_loglik,
    kalman_smoother,
    simulate_smoother_draw,
)

_POINTS = generate_parameter_points(4, seed=20261220)
_YOBS, _X = build_lw_regressors(SYNTHETIC_DATA.y, SYNTHETIC_DATA.pi, SYNTHETIC_DATA.r)
_T = _YOBS.shape[0]
_XI00, _P00 = default_initial_state(float(SYNTHETIC_DATA.y[4]))
_MISS = generate_mask(_T)
_N = _XI00.shape[0]
_Z_SLOT = 5  # lw_sv's z head slot (("z", 0)); slot 6 is its lag copy
_WIN = (10, 30)  # window [start, end): 20 of the 46 periods


def _window_mean(value: float, sd: float, slot: int = _Z_SLOT, win=_WIN, n: int = _N) -> Accumulators:
    """One window-mean restriction on ``slot``: reset at the window start,
    weight 1/len inside, observed at the window's last period."""
    a, b = win
    Lw = np.zeros((1, n))
    Lw[0, slot] = 1.0
    u = np.zeros((_T, 1))
    u[a:b, 0] = 1.0 / (b - a)
    c = np.ones((_T, 1))
    c[a, 0] = 0.0
    y = np.full((_T, 1), np.nan)
    y[b - 1, 0] = value
    return Accumulators(Lw=Lw, u=u, c=c, sd=np.array([sd]), ypseudo=y)


def _two_restrictions() -> Accumulators:
    """A window mean on z and a second, overlapping one on y* (slot 0),
    reset at the same period -- two accumulators at once."""
    one = _window_mean(0.3, 0.05)
    two = _window_mean(float(SYNTHETIC_DATA.y[24]), 0.5, slot=0, win=(18, 26))
    return Accumulators(
        Lw=np.vstack([one.Lw, two.Lw]), u=np.hstack([one.u, two.u]), c=np.hstack([one.c, two.c]),
        sd=np.concatenate([one.sd, two.sd]), ypseudo=np.hstack([one.ypseudo, two.ypseudo]),
    )


_TIE_BLOCKS = [(a, a + 4) for a in range(8, 40, 4)]  # eight 4-period "years" inside T = 46


def _year_ties(sd: float = 0.5, slot: int = 0) -> Accumulators:
    """Issue #18: a temporal-aggregate tie on ``slot`` (y*'s head): one
    accumulator reset at each block's first period, weight 1/4 inside the
    blocks, observed at each block's last period -- the V3a yearly tie."""
    Lw = np.zeros((1, _N))
    Lw[0, slot] = 1.0
    u = np.zeros((_T, 1))
    c = np.ones((_T, 1))
    y = np.full((_T, 1), np.nan)
    for k, (a, b) in enumerate(_TIE_BLOCKS):
        u[a:b, 0] = 0.25
        c[a, 0] = 0.0
        y[b - 1, 0] = float(np.mean(SYNTHETIC_DATA.y[4 + a : 4 + b])) - 0.3 * (k % 3 - 1)
    return Accumulators(Lw=Lw, u=u, c=c, sd=np.array([sd]), ypseudo=y)


def _anchor_and_ties() -> Accumulators:
    """The V3a pair: the z window mean and the yearly y* ties, overlapping."""
    one, two = _window_mean(0.3, 0.05), _year_ties()
    return Accumulators(
        Lw=np.vstack([one.Lw, two.Lw]), u=np.hstack([one.u, two.u]), c=np.hstack([one.c, two.c]),
        sd=np.concatenate([one.sd, two.sd]), ypseudo=np.hstack([one.ypseudo, two.ypseudo]),
    )


def _system(i: int, tv_f: bool = False):
    F, Q, A, Z, R = build_lw_matrices(_POINTS[i], c=_POINTS[i].get("c", C_FIXED))
    if tv_f:
        F = _lw_F_path(F, generate_f_scales(_POINTS, _T, seed=20261221)[i])
    return F, Q, A, Z, R


def _joint_gaussian(yobs, x, F, Q, A, Z, R, xi00, P00, acc: Accumulators):
    """(loglik, E[xi | y, pseudo], Var[xi_t | y, pseudo]) by dense algebra:
    the stacked structural states as a linear map of (xi_0 - xi00, w_1..T);
    the real observations through Z; each restriction as sum_t u[t] Lw xi_t
    over its window (the reset makes the accumulator exactly that sum at
    its observation period) plus N(0, sd^2)."""
    T, m = yobs.shape
    n = xi00.shape[0]
    Fp = np.broadcast_to(F, (T, n, n)) if F.ndim == 2 else F
    N = n + T * n
    G = np.zeros((T * n, N))
    mean_xi = np.zeros((T, n))
    blk = np.zeros((n, N))
    blk[:, :n] = np.eye(n)
    mprev = xi00.copy()
    for t in range(T):
        blk = Fp[t] @ blk
        blk[:, n + t * n : n + (t + 1) * n] += np.eye(n)
        G[t * n : (t + 1) * n] = blk
        mprev = Fp[t] @ mprev
        mean_xi[t] = mprev
    D = np.zeros((N, N))
    D[:n, :n] = P00
    for t in range(T):
        D[n + t * n : n + (t + 1) * n, n + t * n : n + (t + 1) * n] = Q
    # observation operator over the stacked states: real rows, then pseudo rows
    rows, mu, y, noise = [], [], [], []
    for t in range(T):
        for j in range(m):
            if np.isnan(yobs[t, j]):
                continue
            h = np.zeros(T * n)
            h[t * n : (t + 1) * n] = Z[j]
            rows.append(h)
            mu.append(A[:, j] @ x[t])
            y.append(yobs[t, j])
            noise.append(("R", t, j))
    for i in range(acc.r):
        # every observation of the accumulator (issue #18: one per tied year)
        for tau in np.flatnonzero(~np.isnan(acc.ypseudo[:, i])):
            start = int(np.flatnonzero(acc.c[: tau + 1, i] == 0.0)[-1])
            h = np.zeros(T * n)
            for t in range(start, tau + 1):
                h[t * n : (t + 1) * n] += acc.u[t, i] * acc.Lw[i]
            rows.append(h)
            mu.append(0.0)
            y.append(acc.ypseudo[tau, i])
            noise.append(("S", i, int(tau)))
    H = np.array(rows)
    mu = np.array(mu) + H @ mean_xi.reshape(-1)
    Rn = np.zeros((len(noise), len(noise)))
    for a_, na in enumerate(noise):
        for b_, nb in enumerate(noise):
            if na[0] == "R" and nb[0] == "R" and na[1] == nb[1]:
                Rn[a_, b_] = R[na[2], nb[2]]
            elif na[0] == "S" and na == nb:
                Rn[a_, b_] = acc.sd[na[1]] ** 2
    Sxx = G @ D @ G.T
    Syy = H @ Sxx @ H.T + Rn
    Sxy = Sxx @ H.T
    r = np.array(y) - mu
    L = np.linalg.cholesky(0.5 * (Syy + Syy.T))
    u = np.linalg.solve(L, r)
    ll = float(-0.5 * (len(y) * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + u @ u))
    K = np.linalg.solve(Syy, Sxy.T).T
    cond_mean = mean_xi.reshape(-1) + K @ r
    cond_var = Sxx - K @ Sxy.T
    var_t = np.array([np.diag(cond_var[t * n : (t + 1) * n, t * n : (t + 1) * n]) for t in range(T)])
    return ll, cond_mean.reshape(T, n), var_t


@pytest.mark.parametrize("case", ["one", "two", "one_masked_tvF", "ties", "anchor_ties_masked_tvF"])
def test_augmented_filter_and_smoother_equal_joint_gaussian(case: str) -> None:
    acc = {"two": _two_restrictions, "ties": _year_ties, "anchor_ties_masked_tvF": _anchor_and_ties}.get(
        case, lambda: _window_mean(0.3, 0.05))()
    masked = case.endswith("masked_tvF")
    yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
    worst = [0.0, 0.0, 0.0]
    for i in range(len(_POINTS)):
        F, Q, A, Z, R = _system(i, tv_f=masked)
        aug = augment_system(yobs, _X, F, Q, A, Z, R, _XI00, _P00, acc)
        ll_kf = kalman_loglik(*aug)
        sm = kalman_smoother(*aug, method="dk")
        ll, mean, var = _joint_gaussian(yobs, _X, F, Q, A, Z, R, _XI00, _P00, acc)
        rel = abs(ll_kf - ll) / abs(ll)
        assert rel < 1e-9, f"point {i}: augmented KF {ll_kf!r} vs joint Gaussian {ll!r}"
        assert sm["loglik"] == ll_kf
        sd = np.sqrt(np.maximum(var, 1e-12))
        d_mean = np.max(np.abs(sm["xi_smooth"][:, :_N] - mean) / sd)
        d_var = np.max(np.abs(np.diagonal(sm["P_smooth"], axis1=1, axis2=2)[:, :_N] - var) / np.maximum(var, 1e-12))
        assert d_mean < 1e-6 and d_var < 1e-6, f"point {i}: mean {d_mean:.2e} sd, var {d_var:.2e}"
        worst = [max(worst[0], rel), max(worst[1], d_mean), max(worst[2], d_var)]
    if case.startswith(("ties", "anchor_ties")):
        assert np.sum(~np.isnan(acc.ypseudo)) >= len(_TIE_BLOCKS)
    print(f"#17/#18 oracle ({case}): loglik rel {worst[0]:.2e}, smoothed mean {worst[1]:.2e} sd, variance rel {worst[2]:.2e}")


def test_the_restriction_bites() -> None:
    """The pseudo-observation must move the likelihood and the z path (a
    wiring bug that drops it would pass the oracle trivially only if the
    oracle dropped it too)."""
    F, Q, A, Z, R = _system(0)
    acc = _window_mean(0.3, 0.05)
    plain = kalman_smoother(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00)
    aug = kalman_smoother(*augment_system(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, acc), method="dk")
    assert abs(aug["loglik"] - plain["loglik"]) > 1e-3
    a, b = _WIN
    assert abs(aug["xi_smooth"][a:b, _Z_SLOT].mean() - plain["xi_smooth"][a:b, _Z_SLOT].mean()) > 1e-3


def test_backward_smoother_equals_rts_where_rts_works() -> None:
    worst = 0.0
    for masked in (False, True):
        yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
        for i in range(len(_POINTS)):
            for tv_f in (False, True):
                F, Q, A, Z, R = _system(i, tv_f=tv_f)
                a = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00)
                b = kalman_smoother(yobs, _X, F, Q, A, Z, R, _XI00, _P00, method="dk")
                scale = np.sqrt(np.diagonal(a["P_smooth"], axis1=1, axis2=2))
                d = np.max(np.abs(a["xi_smooth"] - b["xi_smooth"]) / scale)
                dv = np.max(np.abs(a["P_smooth"] - b["P_smooth"])) / np.max(np.abs(a["P_smooth"]))
                worst = max(worst, d)
                assert d < 1e-7 and dv < 1e-7, f"RTS vs backward: mean {d:.2e} sd, cov {dv:.2e}"
    print(f"#17 backward smoother vs RTS: worst {worst:.2e} sd")


def test_the_reset_makes_the_predicted_covariance_singular() -> None:
    """The case the backward smoother exists for: at the reset period the
    accumulator is exactly 1/n times the z slot, so P_{t|t-1} is singular
    (rank-deficient with non-zero diagonals)."""
    F, Q, A, Z, R = _system(0)
    aug = augment_system(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, _window_mean(0.3, 0.05))
    P = kalman_smoother(*aug, method="dk")["P_pred"][_WIN[0]]
    w = np.linalg.eigvalsh(0.5 * (P + P.T))
    assert P[_N, _N] > 0.0 and w.min() < 1e-12 * w.max()


def test_dk_zero_noise_reproduces_augmented_smooth() -> None:
    from macrotoolkit.families.lw_sv import LW_STATE_META

    for masked in (False, True):
        yobs = apply_mask(_YOBS, _MISS) if masked else _YOBS
        acc = _two_restrictions()
        F, Q, A, Z, R = _system(1)
        sm = kalman_smoother(*augment_system(yobs, _X, F, Q, A, Z, R, _XI00, _P00, acc), method="dk")["xi_smooth"]
        d = simulate_smoother_draw(yobs, _X, F, Q, A, Z, R, _XI00, _P00, np.random.default_rng(0),
                                   zero_noise=True, meta=LW_STATE_META, accumulators=acc)
        assert d.xi_draw.shape == (_T, _N)
        np.testing.assert_allclose(d.xi_draw, sm[:, :_N], rtol=0, atol=1e-9)


def test_dk_draws_converge_to_the_conditional_moments() -> None:
    """Monte Carlo mean/variance of DK draws with a restriction vs the
    joint-Gaussian conditional moments (the S4 gate's margins: 5 se on the
    mean, 6 se on the variance)."""
    from macrotoolkit.families.lw_sv import LW_STATE_META

    acc = _window_mean(0.3, 0.05)
    F, Q, A, Z, R = _system(2)
    _, mean, var = _joint_gaussian(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, acc)
    aug = augment_system(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, acc)
    xs = kalman_smoother(*aug, method="dk")["xi_smooth"]
    n_draws = 2000
    rng = np.random.default_rng(20261222)
    draws = np.empty((n_draws, _T, _N))
    for k in range(n_draws):
        draws[k] = simulate_smoother_draw(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, rng, xi_smooth=xs,
                                          meta=LW_STATE_META, accumulators=acc).xi_draw
    z_mean = np.abs(draws.mean(0) - mean) / np.sqrt(var / n_draws)
    z_var = np.abs(draws.var(0, ddof=1) - var) / (var * np.sqrt(2.0 / (n_draws - 1)))
    assert z_mean.max() <= 5.0, f"worst mean z {z_mean.max():.2f}"
    assert z_var.max() <= 6.0, f"worst variance z {z_var.max():.2f}"


def test_a_structural_xi_smooth_is_refused_with_accumulators() -> None:
    from macrotoolkit.families.lw_sv import LW_STATE_META

    F, Q, A, Z, R = _system(0)
    xs = kalman_smoother(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00)["xi_smooth"]
    with pytest.raises(ValueError, match="AUGMENTED smooth"):
        simulate_smoother_draw(_YOBS, _X, F, Q, A, Z, R, _XI00, _P00, np.random.default_rng(0), xi_smooth=xs,
                               meta=LW_STATE_META, accumulators=_window_mean(0.3, 0.05))
