"""HLW's stage-2 and Buncic's corrected break tests for z, on a V3b ``zconst`` run (k = 0).

Re-implemented from the formulas rstar states in
``notebooks/models/le1/truth/is_only/stage2_lambda_z.py`` (owner's question, 7 Dec 2026:
what HLW's stage 2 and a Buncic procedure say s_z should be). There the gap was observed
(IS-only model, official gaps); here it is the model's own (V3b's smoothed gap).

Also ``ig_for_interval``: the inverse gamma on s_z^2 whose s_z has a given 95% interval.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def ig_for_interval(lower: float, upper: float = 0.15) -> tuple[float, float]:
    """(alpha, beta) of s^2 ~ IG(alpha, beta) with P(s < lower) = 0.025 and P(s < upper) = 0.975."""

    def f(x):
        a, b = np.exp(x)
        d = stats.invgamma(a, scale=b)
        return [d.cdf(lower ** 2) - 0.025, d.cdf(upper ** 2) - 0.975]

    sol = optimize.root(f, [0.3, -6.0], method="hybr", tol=1e-13)
    if max(abs(v) for v in f(sol.x)) > 1e-12:
        raise RuntimeError(f"no inverse gamma with s in [{lower}, {upper}]: {sol.message}")
    a, b = np.exp(sol.x)
    return float(a), float(b)
