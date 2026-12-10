"""Issue #23's full-fit comparison: stan-mcm's V3a (``spec.yaml``, 4 chains x
1500 warmup + 1500 draws, rstar's settings and seed) against rstar-mcm's
stored US posterior (``hlw_sv_v3a_stan/out/v3a/US.params.npz`` and
``US.csv``), read-only.

    RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/compare_fit.py [--runs-root DIR]

Writes ``examples/v3a/comparison/`` (``params.csv``, ``states.csv``,
``summary.json``) and prints the summary. It REPORTS; it does not tune.

What "within MC error" is taken to mean here:

* Parameters: both sides have draws by chain, so each side's Monte Carlo
  standard error of the posterior mean (and of the 5/50/95% quantiles) comes
  from ArviZ (``mcse``), and ``z = (ours - theirs) / sqrt(mcse_ours^2 +
  mcse_theirs^2)``. With 16 parameters x 4 statistics, a few |z| > 2 are
  expected by chance; |z| > 3 is flagged.
* States (smoothed and filtered, by quarter): rstar stored only the 5/16/50/
  84/95% quantiles (to 4 decimals), not draws, so its MC error is not
  available. It is taken to equal ours: the same posterior, the same sampler
  settings and the same number of draws. Ours comes from ArviZ ``mcse`` of
  each quantile on our draws by chain, so ``z = diff / (sqrt(2) mcse_ours)``.
  The share of quarters with |z| > 2 and > 3 is reported for each series,
  where about 4.6% and 0.3% are expected by chance if the draws were
  independent across quarters (they are not, so runs of neighbouring
  quarters move together).
* The filtered series follow rstar's recipe (``hlw_sv_v3a.stan``,
  generated quantities): z and its lags start at the draw's smoothed z_0
  with variance 0, the z anchor and the year ties are dropped, and one
  draw per quarter is taken from N(filtered mean, filtered covariance)
  (``compute_filtered_state_draws(start_at_smoothed=["z"])``, issue #20).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_data import rstar_v3a_dir  # noqa: E402

QS = (5, 16, 50, 84, 95)
QLAB = ("q05", "q16", "median", "q84", "q95")
#: ours -> rstar's key in US.params.npz; a "sqrt" entry is a variance whose sd rstar stores.
PARAMS = {"v_ys": ("s_ys", "sqrt"), "v_g": ("s_g", "sqrt"), "v_z": ("s_x", "sqrt"), "a1": ("a1", None),
          "a2": ("a2", None), "a_r": ("a_r", None), "phi1": ("phi0", None), "phi2": ("phi1", None),
          "phi3": ("phi2", None), "k": ("kp", None), "rho1": ("rho1", None), "rho2": ("rho2", None), "b": ("b", None),
          "v_h_e_is": ("s_hI", "sqrt"), "v_h_e_pi": ("s_hP", "sqrt")}


def _mcse(x: np.ndarray, prob: float | None) -> float:
    """MCSE of the mean (prob None) or of a quantile, x shaped (chain, draw)."""
    if prob is None:
        return float(np.ravel(az.mcse(x, method="mean"))[0])
    return float(np.ravel(az.mcse(x, method="quantile", prob=prob))[0])


def compare_params(post, saved) -> pd.DataFrame:
    rows = []
    for ours_name, (theirs_name, tr) in PARAMS.items():
        a = np.asarray(post[ours_name])  # (chain, draw)
        if tr == "sqrt":
            a = np.sqrt(a)
        b = np.asarray(saved[theirs_name], dtype=float)
        label = theirs_name if tr is None else f"{theirs_name} (sqrt {ours_name})"
        for stat, prob in (("mean", None), ("q05", 0.05), ("median", 0.5), ("q95", 0.95)):
            va = float(a.mean()) if prob is None else float(np.quantile(a, prob))
            vb = float(b.mean()) if prob is None else float(np.quantile(b, prob))
            se = float(np.hypot(_mcse(a, prob), _mcse(b, prob)))
            rows.append({"parameter": label, "stat": stat, "stan_mcm": va, "rstar": vb, "diff": va - vb,
                         "mcse_combined": se, "z": (va - vb) / se, "posterior_sd_rstar": float(b.std())})
    return pd.DataFrame(rows)


def state_arrays(arun, sm=None) -> tuple[dict, np.ndarray]:
    """Our draws of rstar's STATE_KEYS, each (n_draws, T), and each draw's chain (``sm``: the
    smoothed state draws, if already computed)."""
    from macrotoolkit.authoring.results import compute_filtered_state_draws, compute_state_draws

    sm = sm if sm is not None else compute_state_draws(arun)
    fl = compute_filtered_state_draws(arun, start_at_smoothed=["z"])
    if not np.array_equal(sm.draw_indices, fl.draw_indices):
        raise RuntimeError("smoothed and filtered draws are not the same posterior draws")
    y = sm.observables["y"][None, :]
    S = {"gap": y - sm.states["ystar"], "g": sm.states["g"], "x": sm.states["z"],
         "rstar": sm.states["g"] + sm.states["z"], "ys": sm.states["ystar"],
         "hI": 2 * np.log(sm.vol["e_is"]), "hP": 2 * np.log(sm.vol["e_pi"]),
         "g_fl": fl.states["g"], "x_fl": fl.states["z"], "rstar_fl": fl.states["g"] + fl.states["z"],
         "ys_fl": fl.states["ystar"], "gap_fl": y - fl.states["ystar"]}
    per_chain = arun.spec.sampler.sampling
    return S, np.asarray(sm.draw_indices) // per_chain


def compare_states(S: dict, chain: np.ndarray, stored: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_chain = int(chain.max()) + 1
    counts = np.bincount(chain, minlength=n_chain)
    if len(set(counts)) != 1:
        raise RuntimeError(f"unequal kept draws by chain: {counts}")
    rows, summary = [], {}
    for key, v in S.items():
        by_chain = np.stack([v[chain == c] for c in range(n_chain)])  # (chain, draw, T)
        ours = np.percentile(v, QS, axis=0)
        zs = []
        for qi, (q, lab) in enumerate(zip(QS, QLAB)):
            theirs = stored[f"{key}_{lab}"].values
            se = np.array([_mcse(by_chain[:, :, t], q / 100) for t in range(v.shape[1])])
            z = (ours[qi] - theirs) / (np.sqrt(2) * se)
            zs.append(z)
            rows.append(pd.DataFrame({"period": stored.period, "series": key, "quantile": lab, "stan_mcm": ours[qi],
                                      "rstar": theirs, "diff": ours[qi] - theirs, "mcse_ours": se, "z": z}))
        zs = np.concatenate(zs)
        med = ours[2] - stored[f"{key}_median"].values
        halfwidth = (stored[f"{key}_q84"].values - stored[f"{key}_q16"].values) / 2
        summary[key] = {"share_abs_z_gt_2": float(np.mean(np.abs(zs) > 2)), "share_abs_z_gt_3": float(np.mean(np.abs(zs) > 3)),
                        "max_abs_z": float(np.max(np.abs(zs))), "max_abs_median_diff": float(np.max(np.abs(med))),
                        "max_abs_median_diff_over_halfwidth": float(np.max(np.abs(med) / halfwidth)),
                        "end_median_stan_mcm": float(ours[2][-1]), "end_median_rstar": float(stored[f"{key}_median"].values[-1])}
    return pd.concat(rows, ignore_index=True), summary


def main() -> None:
    from macrotoolkit import api as mtk
    from macrotoolkit.authoring.results import load_authored_run

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--out", default=str(HERE / "comparison"))
    args = ap.parse_args()
    v3a = rstar_v3a_dir()
    saved = np.load(v3a / "out" / "v3a" / "US.params.npz")
    stored = pd.read_csv(v3a / "out" / "v3a" / "US.csv")
    rdiag = json.loads((v3a / "out" / "v3a" / "US.diag.json").read_text())

    run = mtk.fit(HERE / "spec.yaml", runs_root=args.runs_root)
    arun = load_authored_run(run.run_dir)
    dates = pd.PeriodIndex(arun.dates, freq="Q").astype(str)
    if list(dates) != list(stored.period):
        raise RuntimeError("the run's quarters are not rstar's")
    params = compare_params(run.idata.posterior, saved)
    S, chain = state_arrays(arun)
    states, ssum = compare_states(S, chain, stored)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params.to_csv(out / "params.csv", index=False, float_format="%.6g")
    states.to_csv(out / "states.csv", index=False, float_format="%.6g")
    d = run.diagnostics
    summary = {
        "run": {"hash": run.hash, "verdict": run.verdict, "mirror_check_passed": (run.mirror_check or {}).get("passed"),
                "diagnostics": d},
        "rstar": {k: rdiag.get(k) for k in ("settings", "divergences", "treedepth_hits", "rhat_max_scalars",
                                            "ess_bulk_min_scalars", "ess_tail_min_scalars", "wall_seconds")},
        "params": {"n_stats": int(len(params)), "share_abs_z_gt_2": float(np.mean(np.abs(params.z) > 2)),
                   "share_abs_z_gt_3": float(np.mean(np.abs(params.z) > 3)), "max_abs_z": float(np.max(np.abs(params.z))),
                   "flagged": params.loc[np.abs(params.z) > 3, ["parameter", "stat", "stan_mcm", "rstar", "z"]].to_dict("records")},
        "states": ssum,
        "n_state_draws": int(len(chain)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(params.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(json.dumps({k: summary[k] for k in ("params", "states")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
