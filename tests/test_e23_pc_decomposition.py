"""The Phillips-curve decomposition in examples/v3a/pc_decomposition.py: its
components sum to p, each obeys the PC's lag recursion, and the constant's
contribution converges to k / (1 - rho1 - rho2)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "v3a"))
from pc_decomposition import COMPONENTS, decompose  # noqa: E402


def _simulate(T, k, rho1, rho2, b, rng):
    gap = np.cumsum(rng.normal(0, 0.5, T)) * 0.3
    e = rng.normal(0, 1, T)
    p = np.zeros(T)
    p[:4] = rng.normal(0, 1, 4)
    for t in range(4, T):
        p[t] = k + rho1 * p[t - 1] + rho2 * p[t - 4:t - 1].mean() + b * gap[t - 1] + e[t]
    return p, gap, e


def test_components_sum_and_recover_the_inputs():
    rng = np.random.default_rng(3)
    k, rho1, rho2, b = -0.3, 0.35, 0.2, 0.25
    p, gap, e = _simulate(400, k, rho1, rho2, b, rng)
    comps = decompose(p, gap, k, rho1, rho2, b, start=4)
    total = sum(comps[c] for c in COMPONENTS)[0]
    np.testing.assert_allclose(total, p, atol=1e-10)
    # the gap component is the gap's own path through the lags, built by hand
    g = np.zeros(400)
    for t in range(4, 400):
        g[t] = rho1 * g[t - 1] + rho2 * g[t - 4:t - 1].mean() + b * gap[t - 1]
    np.testing.assert_allclose(comps["gap"][0], g, atol=1e-12)
    # the shock input is the simulated residual
    s = np.zeros(400)
    for t in range(4, 400):
        s[t] = rho1 * s[t - 1] + rho2 * s[t - 4:t - 1].mean() + e[t]
    np.testing.assert_allclose(comps["shock"][0], s, atol=1e-10)
    assert abs(comps["const"][0, -1] - k / (1 - rho1 - rho2)) < 1e-10
    assert abs(comps["init"][0, -1]) < 1e-10


def test_per_draw_coefficients_broadcast():
    rng = np.random.default_rng(4)
    p, gap, _ = _simulate(120, -0.3, 0.35, 0.2, 0.25, rng)
    k = np.array([-0.3, 0.0, 0.1])
    rho1 = np.array([0.35, 0.5, 0.1])
    rho2 = np.array([0.2, 0.1, 0.3])
    b = np.array([0.25, 0.0, 0.4])
    gaps = np.stack([gap, gap + 1, gap - 1])
    comps = decompose(p, gaps, k, rho1, rho2, b, start=4)
    for j in range(3):
        one = decompose(p, gaps[j], k[j], rho1[j], rho2[j], b[j], start=4)
        for c in COMPONENTS:
            np.testing.assert_allclose(comps[c][j], one[c][0], atol=1e-12)
    assert np.all(comps["gap"][1] == 0.0)
