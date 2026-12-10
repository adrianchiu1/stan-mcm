"""Build ``data/us_v3a.csv`` -- HLW-SV-V3a's US inputs, from an rstar-mcm
checkout (READ-ONLY: this script imports rstar's own data code and writes
nothing there).

    RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/make_data.py [US CA UK EA JP AU G6]

(every market by default; ``data/<market>_v3a.csv``).

The checkout must be on a commit that holds
``notebooks/models/le1/truth/hlw_sv_v3a_stan`` (and its siblings
``hlw_sv_v3_stan``, ``hlw_sv_v2a_stan``, ``hlw_sv_v1_standalone``).

Columns (one row per quarter, the four pre-sample quarters first, so the
first estimation row is row 5 -- the authored model's lag depth is 4, from
``p[-4]``):

* ``y``   100 ln real GDP (rstar's ``frame().y``)
* ``p``   detrended headline inflation, pi - tau (rstar's ``frame().z``)
* ``r``   real short rate, i - tau (rstar's ``frame().r``)
* ``d1, d2, d3``  pulse dummies at 2020Q2, Q3, Q4
* ``gap_off``  the year's official average output gap (log points), on
  every quarter of 1985-2005 and empty elsewhere (rstar's
  ``v3a.official_years``, from ``hlw_sv_v3_stan/inputs/gap_anchor_years.csv``,
  source ``average (equal weight)``)

The rows are rstar's estimation sample (``v3a.make("US").est``, 1951Q2 to
2025Q4) plus the four quarters before it. The script checks that the
regressors rstar's Stan data carry (``yl1``, ``yl2``, ``rbar``, ``PL``, the
dummies, the tie targets, x0) are reproduced exactly from these columns by
the lags the authored model takes, and stops if any is not.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3A_REL = Path("notebooks/models/le1/truth/hlw_sv_v3a_stan")
L = 4  # the authored model's lag depth (p[-4])
FIRST = 40  # estimation rows for g0 (mean_diff) and hP0 (log_var)


def rstar_v3a_dir() -> Path:
    root = os.environ.get("RSTAR_MCM_ROOT")
    if not root:
        raise SystemExit("set RSTAR_MCM_ROOT to an rstar-mcm checkout holding " + str(V3A_REL))
    d = Path(root).resolve() / V3A_REL
    if not d.is_dir():
        raise SystemExit(f"{d} not found: check out the rstar-mcm commit that holds the V3a folder")
    return d


MARKETS = ("US", "CA", "UK", "EA", "JP", "AU", "G6")


def rstar_model(v3a_dir: Path, market: str = "US"):
    """rstar's V3a model object for ``market`` (its own code, imported read-only)."""
    sys.dont_write_bytecode = True  # leave no __pycache__ in the rstar checkout
    sys.path.insert(0, str(v3a_dir))
    import v3a as A  # noqa: E402  (rstar-mcm)

    return A, A.make(market)


def data_path(market: str) -> Path:
    return HERE / "data" / f"{market.lower()}_v3a.csv"


def build(v3a_dir: Path, market: str = "US") -> pd.DataFrame:
    A, M = rstar_model(v3a_dir, market)
    full = A.A2.V.frame(market)
    est = M.est
    rows = full.loc[est.index[0] - L : est.index[-1]]
    if len(rows) != M.T + L:
        raise SystemExit(f"expected {M.T + L} rows, got {len(rows)}: the frame has a gap")
    out = pd.DataFrame({"date": rows.index.to_timestamp().strftime("%Y-%m-%d"), "y": rows.y.values,
                        "p": rows.z.values, "r": rows.r.values})
    for j, q in enumerate(A.A2.V.PULSES, start=1):
        out[f"d{j}"] = (rows.index == pd.Period(q, "Q")).astype(float)
    off = M.ties["official"]
    out["gap_off"] = [off.get(p.year, np.nan) for p in rows.index]
    check(out, M)
    return out


def check(df: pd.DataFrame, M) -> None:
    """rstar's Stan regressors from these columns, by the authored lags."""
    y, p, r = df.y.values, df.p.values, df.r.values
    e = slice(L, None)
    lag = lambda x, k: x[L - k : len(x) - k]  # noqa: E731
    pairs = {
        "y": (y[e], M.y), "p": (p[e], M.p), "yl1": (lag(y, 1), M.yl1), "yl2": (lag(y, 2), M.yl2),
        "rbar": ((lag(r, 1) + lag(r, 2)) / 2, M.rbar), "PL1": (lag(p, 1), M.PL[:, 0]),
        "PL2": ((lag(p, 2) + lag(p, 3) + lag(p, 4)) / 3, M.PL[:, 1]),
        "D": (df[["d1", "d2", "d3"]].values[e], M.D),
        # rstar takes y_{-2} for the third slot where y_{-3} is missing (CA, EA, JP)
        "x0 y*": (np.array([y[L - 1], y[L - 2], y[L - 3] if np.isfinite(y[L - 3]) else y[L - 2]]), M.x0[:3]),
        "g0": (4 * np.mean(y[L : L + FIRST] - y[L - 1 : L - 1 + FIRST]), M.pre["g0"]),
        "hP0": (np.log(np.var(p[L : L + FIRST], ddof=1)), M.pre["hP0"]),
    }
    tB = np.zeros(M.T)
    g = df.gap_off.values[e]
    yr = pd.to_datetime(df.date.values[e]).year
    for t in np.flatnonzero(M.obsB):
        tB[t] = y[e][yr == yr[t]].mean() - g[t]
    pairs["tB"] = (tB, M.tB)
    for k, (mine, theirs) in pairs.items():
        d = float(np.max(np.abs(np.asarray(mine, float) - np.asarray(theirs, float))))
        if not d <= 1e-12 * max(1.0, float(np.max(np.abs(theirs)))):
            raise SystemExit(f"{k}: rebuilt from the columns differs from rstar's by {d:.3e}")
        print(f"  {k:6s} matches rstar (max |diff| {d:.1e})")


def main() -> None:
    markets = sys.argv[1:] or MARKETS
    for m in markets:
        print(m)
        df = build(rstar_v3a_dir(), m)
        out = data_path(m)
        out.parent.mkdir(exist_ok=True)
        df.to_csv(out, index=False, float_format="%.17g")
        print(f"wrote {out} ({len(df)} rows, {df.date.iloc[0]} to {df.date.iloc[-1]})")


if __name__ == "__main__":
    main()
