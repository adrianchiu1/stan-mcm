"""G1 mirror harness for MISSING OBSERVATIONS (E7): random generic
state-space systems + a fixed set of observed masks, evaluated on both
sides of the mirror -- the Stan row-selection filter
(``stan/functions/kalman_loglik_tv_missing.stan`` through the test-only
program ``stan/templates/g1_missing_harness.stan.j2``) and the Python
``macrotoolkit.smoother._kf_core_missing``.

Support module (no ``test_*`` functions). Seeds and sizes are fixed here
so any failure is reproducible.
"""
from __future__ import annotations

import numpy as np

#: Sizes: T periods, m observables, n states, k exogenous columns.
T_SYN, M_SYN, N_SYN, K_SYN = 60, 3, 4, 2
N_POINTS = 50
SYSTEM_SEED = 20261205
DATA_SEED = 20261206
MASK_SEED = 20261207
LOGLIK_TOL = 1e-8  # G1's gate (observed ~1e-12)


def _random_pd(rng: np.random.Generator, d: int, scale: float) -> np.ndarray:
    B = rng.normal(0.0, 1.0, size=(d, d))
    return scale * (B @ B.T / d + 0.2 * np.eye(d))


def generate_systems(n_points: int = N_POINTS, seed: int = SYSTEM_SEED) -> list[dict]:
    """``n_points`` random systems: a stable F (spectral radius <= 0.95),
    a time-varying Q_t / Z_t / R_t path (random-walk perturbations around a
    random base; R_t has non-zero off-diagonals), random A, xi00, P00."""
    rng = np.random.default_rng(seed)
    T, m, n, k = T_SYN, M_SYN, N_SYN, K_SYN
    out = []
    for _ in range(n_points):
        F = rng.normal(0.0, 0.5, size=(n, n))
        rho = np.max(np.abs(np.linalg.eigvals(F)))
        F = F * (rng.uniform(0.5, 0.95) / rho)
        A = rng.normal(0.0, 0.5, size=(k, m))
        xi00 = rng.normal(0.0, 1.0, size=n)
        P00 = _random_pd(rng, n, 1.0)
        Q0, R0 = _random_pd(rng, n, 0.3), _random_pd(rng, m, 0.5)
        Z0 = rng.normal(0.0, 1.0, size=(m, n))
        sq = np.exp(np.cumsum(rng.normal(0.0, 0.05, size=T)))
        sr = np.exp(np.cumsum(rng.normal(0.0, 0.05, size=T)))
        zp = np.cumsum(rng.normal(0.0, 0.02, size=(T, m, n)), axis=0)
        Q = np.stack([Q0 * sq[t] for t in range(T)])
        R = np.stack([R0 * sr[t] for t in range(T)])
        Z = Z0[None, :, :] + zp
        out.append({"F": F, "A": A, "xi00": xi00, "P00": P00, "Q": Q, "Z": Z, "R": R})
    return out


def generate_data(seed: int = DATA_SEED) -> tuple[np.ndarray, np.ndarray]:
    """A fixed (yobs, x) panel of plausible magnitudes (KF algebra only)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(T_SYN, K_SYN))
    yobs = np.cumsum(rng.normal(0.0, 0.5, size=(T_SYN, M_SYN)), axis=0) + 1.0
    return yobs, x


#: Mask names, in the order :func:`generate_masks` returns them.
MASK_NAMES = (
    "all_observed",
    "scattered_15pct",
    "series_missing_whole_sample",
    "series_missing_stretch",
    "leading_trailing_blocks",
    "fully_missing_periods",
    "combined",
)


def generate_masks(seed: int = MASK_SEED) -> np.ndarray:
    """(n_masks, T, m) int masks, 1 = observed -- the patterns of the E7
    brief: scattered, a whole series (row of the panel) missing, a missing
    stretch, leading/trailing blocks (late start / early end, the
    unbalanced-panel shape), fully missing periods (incl. the first and
    the last period) and everything together."""
    rng = np.random.default_rng(seed)
    T, m = T_SYN, M_SYN
    masks = []
    full = np.ones((T, m), dtype=np.int64)
    masks.append(full.copy())
    scat = (rng.uniform(size=(T, m)) > 0.15).astype(np.int64)
    masks.append(scat)
    whole = full.copy()
    whole[:, 2] = 0
    masks.append(whole)
    stretch = full.copy()
    stretch[10:31, 1] = 0
    masks.append(stretch)
    blocks = full.copy()
    blocks[:15, 0] = 0      # series 1 starts late
    blocks[50:, 1] = 0      # series 2 ends early
    blocks[:5, 2] = 0
    blocks[55:, 2] = 0
    masks.append(blocks)
    fully = full.copy()
    fully[0, :] = 0
    fully[20:23, :] = 0
    fully[T - 1, :] = 0
    masks.append(fully)
    comb = scat * blocks * fully * stretch
    masks.append(comb)
    return np.stack(masks)


def python_loglik(sysd: dict, yobs: np.ndarray, x: np.ndarray, mask: np.ndarray, constant: bool) -> float:
    from macrotoolkit.smoother import kalman_loglik

    if constant:
        return kalman_loglik(yobs, x, sysd["F"], sysd["Q"][0], sysd["A"], sysd["Z"][0], sysd["R"][0], sysd["xi00"], sysd["P00"], mask=mask)
    return kalman_loglik(yobs, x, sysd["F"], sysd["Q"], sysd["A"], sysd["Z"], sysd["R"], sysd["xi00"], sysd["P00"], mask=mask)


def stan_batch(systems: list[dict], yobs: np.ndarray, x: np.ndarray, masks: np.ndarray, *, nan_at_masked: bool = False) -> dict:
    """One compile + one fixed_param iteration of the harness: every mask x
    every point, the time-varying core and a constant overload, plus the
    complete filter at the same inputs. ``yobs`` is passed as given (each
    mask selects per evaluation); with ``nan_at_masked`` the entries
    masked by the LAST mask are written as NaN (the CmdStan JSON NaN
    check: those values must never be read for that mask)."""
    from macrotoolkit.render import compile_model, render_stan_source

    y = np.array(yobs, dtype=np.float64, copy=True)
    if nan_at_masked:
        y[masks[-1] == 0] = np.nan
    source = render_stan_source("g1_missing_harness.stan.j2", {})
    model, _ = compile_model(source)
    fit = model.sample(
        data={
            "T": T_SYN, "m": M_SYN, "n": N_SYN, "k": K_SYN,
            "yobs": y, "x": x,
            "n_points": len(systems), "n_masks": int(masks.shape[0]), "obs": masks,
            "F": np.stack([s["F"] for s in systems]),
            "A": np.stack([s["A"] for s in systems]),
            "xi00": np.stack([s["xi00"] for s in systems]),
            "P00": np.stack([s["P00"] for s in systems]),
            "Q": np.stack([s["Q"] for s in systems]),
            "Z": np.stack([s["Z"] for s in systems]),
            "R": np.stack([s["R"] for s in systems]),
        },
        fixed_param=True, chains=1, iter_sampling=1, seed=SYSTEM_SEED, sig_figs=18, show_progress=False,
    )
    return {name: fit.stan_variable(name)[0] for name in ("ll_tv", "ll_const", "ll_complete_tv", "ll_complete_const")}
