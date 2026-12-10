"""Phillips-curve decomposition of US detrended inflation under HLW-SV-V3a.

V3a's Phillips curve (examples/v3a/build_spec.py) is

    p_t = k + rho1 p_{t-1} + rho2 mean(p_{t-2}, p_{t-3}, p_{t-4}) + b gap_{t-1} + e_t,

with p = pi - tau detrended headline inflation (tau the 0.95^j-weighted mean of the
past 40 quarters of inflation) and gap = y - y* the model's own output gap.

Iterating the lag polynomial from a start quarter s splits p_t exactly into

    init   the actual p before s, carried forward with no new input
    const  k, cumulated through the lags (k / (1 - rho1 - rho2) in the long run)
    gap    b gap_{t-1}, cumulated through the lags
    shock  e_t, the Phillips-curve residual, cumulated through the lags

Each component obeys c_t = rho1 c_{t-1} + rho2 mean(c_{t-2..t-4}) + input_t, so by
linearity they sum to p_t in every quarter and for every draw. The gap is taken as
given: this asks how much of p the PC attributes to the gap path, not which shocks
moved the gap (that is the historical decomposition's question).

``--preview`` uses rstar's stored posterior medians (coefficients from
US.params.npz, the gap's median path from US.csv). It is a point decomposition with
no bands: rstar does not store gap draws. ``--run`` decomposes per posterior draw of
a stan-mcm V3a run (coefficients and smoothed gap drawn jointly).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

COMPONENTS = ("init", "const", "gap", "shock")
WINDOWS = {"2005-2007": ("2005Q1", "2007Q4"), "2008-2009": ("2008Q1", "2009Q4"), "2010-2014": ("2010Q1", "2014Q4"),
           "2015-2019": ("2015Q1", "2019Q4"), "2008-2019": ("2008Q1", "2019Q4"), "2020-2021": ("2020Q1", "2021Q4"),
           "2022-2025": ("2022Q1", "2025Q4")}


def decompose(p: np.ndarray, gap: np.ndarray, k, rho1, rho2, b, start: int) -> dict[str, np.ndarray]:
    """Split p into COMPONENTS, per draw.

    p, gap: (T,) or (n, T) on the same quarters (gap may be NaN before start - 1).
    k, rho1, rho2, b: scalars or (n,). start: first decomposed index (>= 4).
    Returns each component (n, T); before ``start`` init = p and the rest are 0.
    """
    p = np.atleast_2d(np.asarray(p, float))
    gap = np.atleast_2d(np.asarray(gap, float))
    n = max(p.shape[0], gap.shape[0], np.size(k))
    T = p.shape[1]
    p = np.broadcast_to(p, (n, T))
    gap = np.broadcast_to(gap, (n, T))
    k, rho1, rho2, b = (np.broadcast_to(np.asarray(v, float), (n,)) for v in (k, rho1, rho2, b))
    if start < 4:
        raise ValueError("start must leave four lags of p")
    out = {c: np.zeros((n, T)) for c in COMPONENTS}
    out["init"][:, :start] = p[:, :start]
    resid = np.full((n, T), np.nan)
    for t in range(start, T):
        resid[:, t] = (p[:, t] - k - rho1 * p[:, t - 1] - rho2 * p[:, t - 4:t - 1].mean(axis=1) - b * gap[:, t - 1])
    inputs = {"init": np.zeros(n), "const": k, "gap": None, "shock": None}
    for t in range(start, T):
        inputs["gap"] = b * gap[:, t - 1]
        inputs["shock"] = resid[:, t]
        for c in COMPONENTS:
            x = out[c]
            x[:, t] = rho1 * x[:, t - 1] + rho2 * x[:, t - 4:t - 1].mean(axis=1) + inputs[c]
    total = sum(out[c] for c in COMPONENTS)
    err = np.nanmax(np.abs(total[:, start:] - p[:, start:]))
    if not err < 1e-9:
        raise AssertionError(f"components do not sum to p (max error {err})")
    return out


def summarise(dates: pd.PeriodIndex, p: np.ndarray, comps: dict[str, np.ndarray]) -> pd.DataFrame:
    """Window means: p and each component, median and 5/95% over draws."""
    rows = []
    p = np.atleast_2d(p)
    for name, (a, z) in WINDOWS.items():
        m = (dates >= pd.Period(a, "Q")) & (dates <= pd.Period(z, "Q"))
        if not m.any():
            continue
        for label, arr in (("p", p), *comps.items()):
            w = np.broadcast_to(arr, comps["gap"].shape)[:, m].mean(axis=1)
            rows.append({"window": name, "series": label, "median": np.median(w), "q05": np.quantile(w, 0.05),
                         "q95": np.quantile(w, 0.95)})
    return pd.DataFrame(rows)


def load_p() -> tuple[pd.PeriodIndex, np.ndarray, np.ndarray]:
    """p, and the official-gap-free quarters, from the example's data file (presample included)."""
    d = pd.read_csv(HERE / "data" / "us_v3a.csv")
    dates = pd.PeriodIndex(pd.to_datetime(d["date"]), freq="Q")
    return dates, d["p"].to_numpy(float), d


def preview() -> tuple[pd.PeriodIndex, np.ndarray, dict]:
    from make_data import rstar_v3a_dir

    out = rstar_v3a_dir() / "out" / "v3a"
    dates, p, _ = load_p()
    st = pd.read_csv(out / "US.csv")
    gdates = pd.PeriodIndex(st["period"], freq="Q")
    gap = pd.Series(st["gap_median"].to_numpy(float), index=gdates).reindex(dates).to_numpy()
    par = np.load(out / "US.params.npz")
    med = {k: float(np.median(par[k])) for k in ("kp", "rho1", "rho2", "b")}
    start = int(np.argmax(~np.isnan(gap))) + 1  # first quarter whose lagged gap exists
    comps = decompose(p, gap, med["kp"], med["rho1"], med["rho2"], med["b"], start)
    return dates, p, comps, {"coefficients (posterior medians)": med, "start": str(dates[start])}


def from_run(run_dir: Path) -> tuple[pd.PeriodIndex, np.ndarray, dict]:
    """Per posterior draw of a stan-mcm V3a or V3b run: the coefficients and the smoothed gap of the same draw."""
    from macrotoolkit.authoring.results import _flatten, compute_state_draws, load_authored_run

    dates, p, _ = load_p()
    arun = load_authored_run(run_dir)
    sm = compute_state_draws(arun)
    flat = _flatten(arun)
    idx = np.asarray(sm.draw_indices)
    est = pd.PeriodIndex(arun.dates, freq="Q")
    pos = dates.get_indexer(est)
    if (pos < 0).any() or not np.array_equal(p[pos], np.asarray(sm.observables["p"], float)):
        raise RuntimeError("the run's p is not the data file's p on the estimation quarters")
    gap = np.full((len(idx), len(dates)), np.nan)
    gap[:, pos] = np.asarray(sm.observables["y"], float)[None, :] - sm.states["ystar"]
    # V3b fixes k = 0 (its spec has no k): the constant component is then zero
    coef = {k: (np.asarray(flat[k], float)[idx] if k in flat else np.zeros(len(idx))) for k in ("k", "rho1", "rho2", "b")}
    start = int(pos[0]) + 1
    comps = decompose(p, gap, coef["k"], coef["rho1"], coef["rho2"], coef["b"], start)
    meta = {"run_dir": str(run_dir), "n_draws": int(len(idx)), "start": str(dates[start]),
            "coefficients (posterior medians)": {k: float(np.median(v)) for k, v in coef.items()}}
    return dates, p, comps, meta, gap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preview", action="store_true", help="rstar's posterior medians, no bands")
    ap.add_argument("--run", type=Path, help="a completed stan-mcm V3a run directory")
    ap.add_argument("--out", type=Path, default=HERE / "pc_decomposition")
    args = ap.parse_args()
    if args.preview == bool(args.run):
        raise SystemExit("give exactly one of --preview and --run")
    if args.preview:
        dates, p, comps, meta = preview()
        tag = "preview"
        q = pd.DataFrame({"period": dates.astype(str), "p": p, **{c: comps[c][0] for c in COMPONENTS}})
    else:
        dates, p, comps, meta, gap = from_run(args.run)
        tag = "posterior"
        cols = {"period": dates.astype(str), "p": p, "gap_median": np.nanmedian(gap, axis=0)}
        for c in COMPONENTS:
            for lab, qq in (("q05", 0.05), ("median", 0.5), ("q95", 0.95)):
                cols[f"{c}_{lab}"] = np.quantile(comps[c], qq, axis=0)
        q = pd.DataFrame(cols)
    args.out.mkdir(parents=True, exist_ok=True)
    q.to_csv(args.out / f"{tag}_quarterly.csv", index=False, float_format="%.6f")
    s = summarise(dates, p, comps)
    s.to_csv(args.out / f"{tag}_windows.csv", index=False, float_format="%.4f")
    (args.out / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(s.pivot(index="window", columns="series", values="median")[["p", *COMPONENTS]].loc[list(WINDOWS)].round(2))


if __name__ == "__main__":
    main()
