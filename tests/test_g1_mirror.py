"""G1 gate (lw-sv-spec.md §5, G1 row): "Python KF vs Stan KF log-likelihood,
50 random parameter points | max abs diff < 1e-8."

LIVE as of S2: `macrotoolkit.smoother` (the Python KF mirror) and the Stan
KF (`stan/functions/kalman_loglik_tv.stan` + `ssm_matrices_lw.stan`,
exposed through the test-only harness program
`stan/templates/g1_loglik_harness.stan.j2`) both exist, and the comparison
test below runs them against each other on the harness's fixed synthetic
dataset. The Stan side is evaluated in ONE compile + one fixed_param run for
all 50 points (`g1_harness.stan_kf_loglik_batch`); per-point agreement is
then asserted through `g1_harness.compare_loglik`, whose failure message
names the offending parameter point.

Requires a working CmdStan (pinned 2.36.0; see DECISIONS.md) -- the same
requirement the S1 acceptance tests already have.
"""
from __future__ import annotations

import numpy as np

from g1_harness import (
    C_FIXED,
    LOGLIK_TOL,
    N_PARAM_POINTS,
    PARAM_NAMES,
    PARAM_SEED,
    PRE_QT_FIXTURE,
    PRE_QT_TOL,
    PRE_MASK_FIXTURE,
    PRE_ZT_FIXTURE,
    SYNTHETIC_DATA,
    compare_loglik,
    generate_h_paths,
    generate_mask,
    generate_parameter_points,
    generate_q_paths,
    generate_q_sv_inputs,
    generate_sv_inputs,
    generate_z_scales,
    python_kf_loglik,
    python_kf_loglik_mask,
    python_kf_loglik_masktvzqr,
    python_kf_loglik_sv,
    python_kf_loglik_svq,
    python_kf_loglik_tv,
    python_kf_loglik_tvq,
    python_kf_loglik_tvz,
    python_kf_loglik_tvzqr,
    stan_kf_loglik_batch,
)


def test_generate_parameter_points_returns_requested_count() -> None:
    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    assert len(points) == N_PARAM_POINTS


def test_generate_parameter_points_is_reproducible_given_same_seed() -> None:
    # G1 failures must be reproducible: same (n, seed) -> byte-identical
    # points, every time.
    points_a = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    points_b = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    assert points_a == points_b


def test_generated_parameter_points_satisfy_all_prior_constraints() -> None:
    """Every one of the 50 generated points satisfies every constraint the
    priors (spec §1.6 + the confirmed sigma_is/sigma_pc entry, see
    specs/schema/lw_sv.py) and structural equations (§1.2) impose."""
    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    assert len(points) == N_PARAM_POINTS

    for p in points:
        assert set(p.keys()) == set(PARAM_NAMES) | {"c"}

        a1, a2 = p["a1"], p["a2"]

        # AR(2) stationarity triangle (spec §1.2's gap equation, §1.6's
        # "joint stationarity check via prior predictive").
        assert -1.0 < a2 < 1.0, p
        assert a1 + a2 < 1.0, p
        assert a2 - a1 < 1.0, p

        # Sign constraints enforced by prior support (spec §1.2, §1.6):
        # a_r < 0 (IS slope sign identification), b_y > 0 (Phillips slope
        # sign identification), b_pi on [0, 1] (Beta(8,2) support).
        assert p["a_r"] < 0.0, p
        assert p["b_y"] > 0.0, p
        assert 0.0 <= p["b_pi"] <= 1.0, p

        # Half-Normal scale parameters: strictly positive (P(X=0) = 0 for a
        # continuous half-normal; this also guards against an accidental
        # sign-flip bug turning "abs()" into a no-op).
        for scale in ("sigma_ystar", "sigma_g", "sigma_z", "sigma_is", "sigma_pc"):
            assert p[scale] > 0.0, (scale, p)

        # c fixed at 1.0, not sampled (spec default estimate_c: false).
        assert p["c"] == C_FIXED


def test_time_varying_R_shape_mismatch_raises() -> None:
    """The (T, m, m) R-path validation must fail loudly on a wrong length
    or rank (numerics-review suggestion 2026-08-31: the guard itself needs
    a negative test so a refactor can't silently drop it). The Stan-side
    twin is the reject() in kalman_loglik_tv.stan; it is exercised only at
    the reject site's expense of a compile, so only the Python side is
    pinned here."""
    import pytest

    from macrotoolkit.smoother import _as_R_path

    R_ok = np.eye(2)
    assert _as_R_path(R_ok, 5).shape == (5, 2, 2)
    with pytest.raises(ValueError, match="7 entries but yobs has T=5"):
        _as_R_path(np.zeros((7, 2, 2)), 5)
    with pytest.raises(ValueError, match="must be"):
        _as_R_path(np.zeros(3), 5)


def test_q_path_normalization_and_constant_q_bit_identity() -> None:
    """S6 Q_t generalization, Python side: ``_as_Q_path`` tiles a constant
    Q / validates a path (the ``_as_R_path`` twin), and a (T, n, n) path
    whose every entry IS the constant Q yields a BIT-IDENTICAL log-
    likelihood to the constant call -- the arithmetic ``F P F' + Q[t]``
    is the same operation on the same values."""
    import pytest

    from macrotoolkit.smoother import (
        _as_Q_path,
        build_lw_matrices,
        build_lw_regressors,
        default_initial_state,
        kalman_loglik,
    )

    assert _as_Q_path(np.eye(7), 5).shape == (5, 7, 7)
    with pytest.raises(ValueError, match="7 entries but yobs has T=5"):
        _as_Q_path(np.zeros((7, 7, 7)), 5)
    with pytest.raises(ValueError, match="must be"):
        _as_Q_path(np.zeros(3), 5)

    p = generate_parameter_points(3, seed=PARAM_SEED)[0]
    yobs, x = build_lw_regressors(SYNTHETIC_DATA.y, SYNTHETIC_DATA.pi, SYNTHETIC_DATA.r)
    F, Q, A, Z, R = build_lw_matrices(p, c=C_FIXED)
    xi00, P00 = default_initial_state(float(SYNTHETIC_DATA.y[4]))
    ll_const = kalman_loglik(yobs, x, F, Q, A, Z, R, xi00, P00)
    ll_path = kalman_loglik(yobs, x, F, np.repeat(Q[None], yobs.shape[0], axis=0), A, Z, R, xi00, P00)
    assert ll_const == ll_path


def test_constant_q_stan_loglik_reproduces_pre_generalization_fixture() -> None:
    """The constant-Q REGRESSION PIN (plans/S6-plan.md conflict item 1):
    the generalized Stan filter's constant-Q values -- all three pre-S6
    paths (constant R, time-varying R, production SV composition) -- must
    reproduce the log-likelihoods captured from the UNTOUCHED S5 program
    at the same 50 points (tests/fixtures/g1/pre_qt_stan_loglik.csv,
    captured 2026-09-04 before any stan/ edit) to CmdStan's 18-sig-fig
    output resolution. This is what "the Q_t generalization does not change
    constant-Q numerics" means, on the Stan side, independently of the
    Python mirror."""
    import csv
    from pathlib import Path

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    stan_ll, stan_ll_tv, stan_ll_sv, _, _, _, _ = stan_kf_loglik_batch(points, SYNTHETIC_DATA)
    rows = list(csv.DictReader((Path(__file__).parent / PRE_QT_FIXTURE).open()))
    assert len(rows) == N_PARAM_POINTS
    for i, row in enumerate(rows):
        assert int(row["point"]) == i
        for got, key in ((stan_ll[i], "loglik"), (stan_ll_tv[i], "loglik_tv"), (stan_ll_sv[i], "loglik_sv")):
            want = float(row[key])
            assert abs(float(got) - want) < PRE_QT_TOL, (
                f"constant-Q regression pin failed at point {i}, path {key}: "
                f"got {got!r}, pre-generalization fixture {want!r}"
            )


def test_constant_z_stan_loglik_reproduces_pre_zt_fixture_exactly() -> None:
    """The constant-Z REGRESSION PIN (plans/S9-plan.md decision 1): the
    Z_t-generalized Stan filter's constant-Z values on ALL FIVE S8 paths
    (constant, time-varying R, the R_t SV composition, time-varying Q, the
    Q_t SV composition) must reproduce the log-likelihoods captured from
    the UNTOUCHED S8 program at the same 50 points
    (tests/fixtures/g1/pre_zt_stan_loglik.csv, captured 2026-09-05 before
    any stan/ edit) with difference EXACTLY 0.0: ``Z[t] P Z[t]'`` with
    every ``Z[t]`` the same matrix is the same arithmetic as ``Z P Z'``."""
    import csv
    from pathlib import Path

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    got = stan_kf_loglik_batch(points, SYNTHETIC_DATA)[:5]
    rows = list(csv.DictReader((Path(__file__).parent / PRE_ZT_FIXTURE).open()))
    assert len(rows) == N_PARAM_POINTS
    worst = 0.0
    for i, row in enumerate(rows):
        assert int(row["point"]) == i
        for arr, key in zip(got, ("loglik", "loglik_tv", "loglik_sv", "loglik_tvq", "loglik_svq")):
            want = float(row[key])
            worst = max(worst, abs(float(arr[i]) - want))
            assert float(arr[i]) == want, (
                f"constant-Z regression pin failed at point {i}, path {key}: got {float(arr[i])!r}, pre-S9 fixture {want!r}"
            )
    assert worst == 0.0


def test_g1_python_kf_matches_stan_kf_loglik() -> None:
    """The G1 gate proper, covering all FIVE filter paths of the
    generalized KF: the constant-Q/constant-R overload, the time-varying
    R_t = diag(exp(h)) array form, the production R_t SV-helper composition
    (sv_rw_noncentered -> sv_diag_variance_path -> KF) -- S3 -- and, S6,
    the time-varying Q_t path (the g shock's scale through lw_Q per
    period) and the production Q_t SV composition (sv_rw_noncentered ->
    sv_scalar_variance_path on Q's z slot), each Python-vs-Stan at all 50
    points. The Stan side runs once for all points and paths; each value is
    then compared against the Python mirror through `compare_loglik`, so a
    mismatch fails loudly naming the point.

    Seeds are `PARAM_SEED`/`H_PATH_SEED`/`SV_INPUT_SEED`/`Q_PATH_SEED`/
    `Q_SV_INPUT_SEED` (recorded in `tests/g1_harness.py`); if this ever
    fails for real, re-run the generators at those seeds to reproduce the
    exact failing inputs.
    """
    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    h_paths = generate_h_paths(points, SYNTHETIC_DATA.T - 4)
    sv_inputs = generate_sv_inputs(points, SYNTHETIC_DATA.T - 4)
    q_paths = generate_q_paths(points, SYNTHETIC_DATA.T - 4)
    q_sv_inputs = generate_q_sv_inputs(points, SYNTHETIC_DATA.T - 4)
    z_scales = generate_z_scales(points, SYNTHETIC_DATA.T - 4)
    stan_ll, stan_ll_tv, stan_ll_sv, stan_ll_tvq, stan_ll_svq, stan_ll_tvz, stan_ll_tvzqr = stan_kf_loglik_batch(
        points, SYNTHETIC_DATA, h_paths, sv_inputs, q_paths, q_sv_inputs, z_scales
    )
    for arr in (stan_ll, stan_ll_tv, stan_ll_sv, stan_ll_tvq, stan_ll_svq, stan_ll_tvz, stan_ll_tvzqr):
        assert arr.shape == (N_PARAM_POINTS,)
        assert np.all(np.isfinite(arr))
    # The tv/sv paths must actually differ from the constant path (a wiring
    # bug returning the constant loglik would otherwise pass trivially).
    assert np.max(np.abs(stan_ll - stan_ll_tv)) > 1.0
    assert np.max(np.abs(stan_ll - stan_ll_sv)) > 1.0
    assert np.max(np.abs(stan_ll - stan_ll_tvq)) > 1e-3
    assert np.max(np.abs(stan_ll - stan_ll_svq)) > 1e-3
    assert np.max(np.abs(stan_ll - stan_ll_tvz)) > 1e-3
    assert np.max(np.abs(stan_ll_tv - stan_ll_tvzqr)) > 1e-3

    diffs = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            python_kf_loglik,
            lambda _p, _d, i=i: float(stan_ll[i]),  # precomputed Stan value
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs) < LOGLIK_TOL

    diffs_tv = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_tv(_p, h_paths[i], _d),
            lambda _p, _d, i=i: float(stan_ll_tv[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_tv) < LOGLIK_TOL

    diffs_sv = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_sv(_p, sv_inputs, i, _d),
            lambda _p, _d, i=i: float(stan_ll_sv[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_sv) < LOGLIK_TOL

    diffs_tvq = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_tvq(_p, q_paths[i], _d),
            lambda _p, _d, i=i: float(stan_ll_tvq[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_tvq) < LOGLIK_TOL

    diffs_svq = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_svq(_p, q_sv_inputs, i, _d),
            lambda _p, _d, i=i: float(stan_ll_svq[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_svq) < LOGLIK_TOL

    # S9: the Z_t path (constant Q, R) and the full time-varying core.
    diffs_tvz = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_tvz(_p, z_scales[i], _d),
            lambda _p, _d, i=i: float(stan_ll_tvz[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_tvz) < LOGLIK_TOL

    diffs_tvzqr = [
        compare_loglik(
            p,
            SYNTHETIC_DATA,
            lambda _p, _d, i=i: python_kf_loglik_tvzqr(_p, z_scales[i], q_paths[i], h_paths[i], _d),
            lambda _p, _d, i=i: float(stan_ll_tvzqr[i]),
            tol=LOGLIK_TOL,
        )
        for i, p in enumerate(points)
    ]
    assert max(diffs_tvzqr) < LOGLIK_TOL
    print(f"G1 max |Stan - Python|: const {max(diffs):.2e} tvR {max(diffs_tv):.2e} svR {max(diffs_sv):.2e} "
          f"tvQ {max(diffs_tvq):.2e} svQ {max(diffs_svq):.2e} tvZ {max(diffs_tvz):.2e} tvZQR {max(diffs_tvzqr):.2e}")


# ---------------------------------------------------------------------------
# E7 (missing observations, issue #15)
# ---------------------------------------------------------------------------

_PIN_PATHS = ("loglik", "loglik_tv", "loglik_sv", "loglik_tvq", "loglik_svq", "loglik_tvz", "loglik_tvzqr")


def test_complete_data_loglik_reproduces_pre_mask_fixture_exactly() -> None:
    """The E7 REGRESSION PIN: on complete data the row-selecting filter must
    reproduce the log-likelihoods captured from the UNTOUCHED pre-E7 tree
    (tests/fixtures/g1/pre_mask_loglik.csv, scripts/capture_g1_pin.py) on
    ALL SEVEN G1 paths, Stan AND Python, with difference EXACTLY 0.0:
    selecting every row is the identity, and the Python mirror keeps the
    original arrays when every row is observed."""
    import csv
    from pathlib import Path

    import g1_harness as G

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    stan = stan_kf_loglik_batch(points, SYNTHETIC_DATA)
    T = SYNTHETIC_DATA.T - 4
    h, sv, q = G.generate_h_paths(points, T), G.generate_sv_inputs(points, T), G.generate_q_paths(points, T)
    qsv, zs = G.generate_q_sv_inputs(points, T), G.generate_z_scales(points, T)
    rows = list(csv.DictReader((Path(__file__).parent / PRE_MASK_FIXTURE).open()))
    assert len(rows) == N_PARAM_POINTS
    for i, (p, row) in enumerate(zip(points, rows)):
        assert int(row["point"]) == i
        py = (
            G.python_kf_loglik(p, SYNTHETIC_DATA),
            G.python_kf_loglik_tv(p, h[i], SYNTHETIC_DATA),
            G.python_kf_loglik_sv(p, sv, i, SYNTHETIC_DATA),
            G.python_kf_loglik_tvq(p, q[i], SYNTHETIC_DATA),
            G.python_kf_loglik_svq(p, qsv, i, SYNTHETIC_DATA),
            G.python_kf_loglik_tvz(p, zs[i], SYNTHETIC_DATA),
            G.python_kf_loglik_tvzqr(p, zs[i], q[i], h[i], SYNTHETIC_DATA),
        )
        for k, key in enumerate(_PIN_PATHS):
            assert float(stan[k][i]) == float(row[key]), (
                f"E7 Stan pin failed at point {i}, path {key}: got {float(stan[k][i])!r}, pre-E7 {row[key]}")
            assert float(py[k]) == float(row["py_" + key]), (
                f"E7 Python pin failed at point {i}, path {key}: got {float(py[k])!r}, pre-E7 {row['py_' + key]}")


def test_g1_masked_paths_python_matches_stan() -> None:
    """G1 on a SPARSE observation pattern (E7): the constant path and the
    full time-varying core, each on the synthetic data with ~30% of cells
    missing (incl. a period with nothing observed and periods with only one
    row), Stan vs Python at all 50 points to G1's 1e-8."""
    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    T = SYNTHETIC_DATA.T - 4
    miss = generate_mask(T)
    h_paths, q_paths, z_scales = generate_h_paths(points, T), generate_q_paths(points, T), generate_z_scales(points, T)
    out = stan_kf_loglik_batch(points, SYNTHETIC_DATA, h_paths=h_paths, q_paths=q_paths, z_scales=z_scales,
                               miss=miss, with_mask=True)
    stan_ll, stan_tvzqr, stan_mask, stan_masktvzqr = out[0], out[6], out[7], out[8]
    assert np.all(np.isfinite(stan_mask)) and np.all(np.isfinite(stan_masktvzqr))
    # the mask must bite (a wiring bug returning the complete-data value would pass trivially)
    assert np.min(np.abs(stan_ll - stan_mask)) > 1.0
    assert np.min(np.abs(stan_tvzqr - stan_masktvzqr)) > 1.0
    d1 = [compare_loglik(p, SYNTHETIC_DATA, lambda _p, _d: python_kf_loglik_mask(_p, miss, _d),
                         lambda _p, _d, i=i: float(stan_mask[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    d2 = [compare_loglik(p, SYNTHETIC_DATA,
                         lambda _p, _d, i=i: python_kf_loglik_masktvzqr(_p, miss, z_scales[i], q_paths[i], h_paths[i], _d),
                         lambda _p, _d, i=i: float(stan_masktvzqr[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    print(f"E7 G1 max |Stan - Python|: mask {max(d1):.2e} mask+tvZQR {max(d2):.2e}")


# ---------------------------------------------------------------------------
# E6 (time-varying transition F_t, issue #16)
# ---------------------------------------------------------------------------

_PRE_FT_PATHS = _PIN_PATHS + ("loglik_mask", "loglik_masktvzqr")


def test_constant_F_reproduces_pre_ft_fixture_exactly() -> None:
    """The E6 REGRESSION PIN: with a constant F (every pre-E6 call site,
    now T copies through the delegating overload / ``_as_F_path``) the
    filter must reproduce the log-likelihoods captured BEFORE the E6 edit
    (tests/fixtures/g1/pre_ft_loglik.csv, scripts/capture_g1_pin.py, its
    own commit) on all NINE G1 paths -- the seven complete-data paths and
    the two E7 masked paths -- Stan AND Python, difference EXACTLY 0.0."""
    import csv
    from pathlib import Path

    import g1_harness as G

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    T = SYNTHETIC_DATA.T - 4
    miss = generate_mask(T)
    stan = stan_kf_loglik_batch(points, SYNTHETIC_DATA, miss=miss, with_mask=True)
    h, sv, q = G.generate_h_paths(points, T), G.generate_sv_inputs(points, T), G.generate_q_paths(points, T)
    qsv, zs = G.generate_q_sv_inputs(points, T), G.generate_z_scales(points, T)
    rows = list(csv.DictReader((Path(__file__).parent / G.PRE_FT_FIXTURE).open()))
    assert len(rows) == N_PARAM_POINTS
    for i, (p, row) in enumerate(zip(points, rows)):
        assert int(row["point"]) == i
        py = (
            G.python_kf_loglik(p, SYNTHETIC_DATA),
            G.python_kf_loglik_tv(p, h[i], SYNTHETIC_DATA),
            G.python_kf_loglik_sv(p, sv, i, SYNTHETIC_DATA),
            G.python_kf_loglik_tvq(p, q[i], SYNTHETIC_DATA),
            G.python_kf_loglik_svq(p, qsv, i, SYNTHETIC_DATA),
            G.python_kf_loglik_tvz(p, zs[i], SYNTHETIC_DATA),
            G.python_kf_loglik_tvzqr(p, zs[i], q[i], h[i], SYNTHETIC_DATA),
            G.python_kf_loglik_mask(p, miss, SYNTHETIC_DATA),
            G.python_kf_loglik_masktvzqr(p, miss, zs[i], q[i], h[i], SYNTHETIC_DATA),
        )
        for k, key in enumerate(_PRE_FT_PATHS):
            assert float(stan[k][i]) == float(row[key]), (
                f"E6 Stan pin failed at point {i}, path {key}: got {float(stan[k][i])!r}, pre-E6 {row[key]}")
            assert float(py[k]) == float(row["py_" + key]), (
                f"E6 Python pin failed at point {i}, path {key}: got {float(py[k])!r}, pre-E6 {row['py_' + key]}")


def test_g1_time_varying_F_paths_python_matches_stan() -> None:
    """G1 on an F_t path (E6): F_t alone (constant Q, Z, R -- a delegating
    overload), and F_t with Z_t, Q_t and R_t through the full core on the
    complete and on the masked data, Stan vs Python at all 50 points to
    G1's 1e-8. The F_t path must bite."""
    import g1_harness as G

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    T = SYNTHETIC_DATA.T - 4
    miss = generate_mask(T)
    h, q, zs, fs = generate_h_paths(points, T), generate_q_paths(points, T), generate_z_scales(points, T), \
        G.generate_f_scales(points, T)
    out = stan_kf_loglik_batch(points, SYNTHETIC_DATA, h_paths=h, q_paths=q, z_scales=zs, miss=miss,
                               with_mask=True, f_scales=fs, with_ft=True)
    stan_ll, stan_tvzqr, stan_masktvzqr = out[0], out[6], out[8]
    stan_tvf, stan_tvfzqr, stan_masktvfzqr = out[9], out[10], out[11]
    for a in (stan_tvf, stan_tvfzqr, stan_masktvfzqr):
        assert np.all(np.isfinite(a))
    # the F_t path must bite (a wiring bug passing the constant F would pass trivially)
    assert np.min(np.abs(stan_ll - stan_tvf)) > 1e-3
    assert np.min(np.abs(stan_tvzqr - stan_tvfzqr)) > 1e-3
    assert np.min(np.abs(stan_masktvzqr - stan_masktvfzqr)) > 1e-3
    d1 = [compare_loglik(p, SYNTHETIC_DATA, lambda _p, _d, i=i: G.python_kf_loglik_tvf(_p, fs[i], _d),
                         lambda _p, _d, i=i: float(stan_tvf[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    d2 = [compare_loglik(p, SYNTHETIC_DATA,
                         lambda _p, _d, i=i: G.python_kf_loglik_tvfzqr(_p, fs[i], zs[i], q[i], h[i], _d),
                         lambda _p, _d, i=i: float(stan_tvfzqr[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    d3 = [compare_loglik(p, SYNTHETIC_DATA,
                         lambda _p, _d, i=i: G.python_kf_loglik_tvfzqr(_p, fs[i], zs[i], q[i], h[i], _d, miss=miss),
                         lambda _p, _d, i=i: float(stan_masktvfzqr[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    print(f"E6 G1 max |Stan - Python|: tvF {max(d1):.2e} tvFZQR {max(d2):.2e} mask+tvFZQR {max(d3):.2e}")
    print(f"E6 F_t bite: min |ll - ll_tvF| {np.min(np.abs(stan_ll - stan_tvf)):.3f}")


# ---------------------------------------------------------------------------
# Issue #17 (restrictions as accumulator pseudo-observations)
# ---------------------------------------------------------------------------


def test_g1_accumulator_paths_python_matches_stan() -> None:
    """G1 for the shared accumulator functions (stan/functions/
    accumulators.stan vs macrotoolkit.accumulators): two overlapping
    window-mean restrictions around the constant LW system, and around the
    full time-varying core (F_t, Q_t, Z_t, R_t) on the masked data, at all
    50 points to G1's 1e-8. The restrictions must bite."""
    import g1_harness as G

    points = generate_parameter_points(N_PARAM_POINTS, seed=PARAM_SEED)
    T = SYNTHETIC_DATA.T - 4
    miss = generate_mask(T)
    h, q, zs, fs = generate_h_paths(points, T), generate_q_paths(points, T), generate_z_scales(points, T), \
        G.generate_f_scales(points, T)
    out = stan_kf_loglik_batch(points, SYNTHETIC_DATA, h_paths=h, q_paths=q, z_scales=zs, miss=miss,
                               with_mask=True, f_scales=fs, with_ft=True, with_acc=True)
    stan_ll, stan_masktvfzqr, stan_acc, stan_accfull = out[0], out[11], out[12], out[13]
    assert np.all(np.isfinite(stan_acc)) and np.all(np.isfinite(stan_accfull))
    assert np.min(np.abs(stan_ll - stan_acc)) > 1e-2
    assert np.min(np.abs(stan_masktvfzqr - stan_accfull)) > 1e-2
    d1 = [compare_loglik(p, SYNTHETIC_DATA, lambda _p, _d: G.python_kf_loglik_acc(_p, _d),
                         lambda _p, _d, i=i: float(stan_acc[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    d2 = [compare_loglik(p, SYNTHETIC_DATA,
                         lambda _p, _d, i=i: G.python_kf_loglik_acc(_p, _d, full=(miss, fs[i], zs[i], q[i], h[i])),
                         lambda _p, _d, i=i: float(stan_accfull[i]), tol=LOGLIK_TOL) for i, p in enumerate(points)]
    print(f"#17 G1 max |Stan - Python|: acc {max(d1):.2e} acc+full masked core {max(d2):.2e}")
