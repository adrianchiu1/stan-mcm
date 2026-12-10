"""Diagnostics for a stan-mcm HLW-SV-V3b run (US), set beside V3a, HLW and the official gaps.

V3a is rstar's locked production run (``hlw_sv_v3a_stan/out/v3a/US.csv`` and ``US.params.npz``,
read-only through ``RSTAR_MCM_ROOT``); stan-mcm's own V3a fit matches it (examples/v3a/comparison/).
HLW is the New York Fed's published one-sided estimate, read with rstar's own loader
(``compare.hlw_estimates``). The official gaps are rstar's: each tied year 1985-2005 (in the model)
and 2006-2025 from the same sources (not in the model). Raw: nothing is adjusted.

Writes to ``--out``:
  states.png        r*, output gap, trend growth g, z (V3b smoothed with 68% band, V3b filtered,
                    V3a smoothed, HLW; official gaps as dots)
  vol.png           IS and PC log variances hI, hP (V3b and V3a, 68% bands)
  states.csv        V3b quantiles in rstar's US.csv layout
  params.csv        V3b against V3a, every parameter (median, 5%, 95%)
  diagnostics.csv   sampler diagnostics, V3b and V3a
  years.csv         each tied year's official gap against V3a's and V3b's annual mean gap
  summary.json      the above in brief
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3a"))
sys.dont_write_bytecode = True  # never write into rstar's tree
from make_data import rstar_v3a_dir  # noqa: E402

# categorical slots 1-5 of the reference palette, in order (validated: scripts/validate_palette.js)
V3B_S, V3B_F, V3A, HLW, POST = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
QS = (5, 16, 50, 84, 95)
QLAB = ("q05", "q16", "median", "q84", "q95")
PARAMS = {"v_ys": ("s_ys", "sqrt"), "v_g": ("s_g", "sqrt"), "v_z": ("s_x", "sqrt"), "a1": ("a1", None),
          "a2": ("a2", None), "a_r": ("a_r", None), "phi1": ("phi0", None), "phi2": ("phi1", None),
          "phi3": ("phi2", None), "k": ("kp", None), "rho1": ("rho1", None), "rho2": ("rho2", None), "b": ("b", None),
          "v_h_e_is": ("s_hI", "sqrt"), "v_h_e_pi": ("s_hP", "sqrt")}
WINDOW = ("1985Q1", "2005Q4")


# ------------------------------------------------------------------ inputs
def v3b_quantiles(arun) -> pd.DataFrame:
    """V3b's state quantiles in rstar's US.csv layout, from the run's own draws."""
    from compare_fit import state_arrays

    S, _ = state_arrays(arun)
    out = {"period": pd.PeriodIndex(arun.dates, freq="Q").astype(str)}
    for key, arr in S.items():
        for q, lab in zip(QS, QLAB):
            out[f"{key}_{lab}"] = np.percentile(arr, q, axis=0)
    return pd.DataFrame(out)


def hlw_us() -> dict[str, pd.Series]:
    sys.path.insert(0, str(rstar_v3a_dir()))
    import compare as C  # rstar's own reader of the New York Fed workbook

    return C.hlw_estimates()["US"]


def official_gaps() -> tuple[pd.DataFrame, pd.DataFrame]:
    cmp = rstar_v3a_dir() / "compare" / "v3a"
    years = pd.read_csv(cmp / "years.csv")
    years = years[years.market == "US"][["year", "official", "v3a_stan"]].reset_index(drop=True)
    after = pd.read_csv(cmp / "official_gap_after2005.csv")
    after = after[after.market == "US"][["year", "average (equal weight)"]].rename(
        columns={"average (equal weight)": "official"})
    return years, after


def sampler_diagnostics(arun, run_dir: Path) -> dict:
    import arviz as az

    idata = arun.idata
    names = [n for n in PARAMS if n in idata.posterior]
    summ = az.summary(idata, var_names=names, kind="diagnostics")
    ss = idata.sample_stats
    td = np.asarray(ss["tree_depth"]) if "tree_depth" in ss else np.asarray(ss["treedepth__"])
    ebfmi = np.asarray(az.bfmi(idata))
    log = (run_dir / "log.txt").read_text()
    stamps = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log, flags=re.M)
    wall = (pd.Timestamp(stamps[-1]) - pd.Timestamp(stamps[0])).total_seconds() / 60 if len(stamps) > 1 else None
    return {"rhat_max": float(summ["r_hat"].max()), "ess_bulk_min": float(summ["ess_bulk"].min()),
            "ess_tail_min": float(summ["ess_tail"].min()), "divergences": int(np.asarray(ss["diverging"]).sum()),
            "treedepth_hits": int((td >= arun.spec.sampler.max_treedepth).sum()), "mean_treedepth": float(td.mean()),
            "ebfmi_min": float(ebfmi.min()), "wall_min": wall}


def params_table(arun, saved) -> pd.DataFrame:
    rows = []
    for ours, (theirs, tr) in PARAMS.items():
        b = np.asarray(saved[theirs], float).ravel()
        if ours in arun.idata.posterior:
            a = np.asarray(arun.idata.posterior[ours]).ravel()
            a = np.sqrt(a) if tr == "sqrt" else a
            qa = np.percentile(a, (5, 50, 95))
        else:
            qa = (0.0, 0.0, 0.0) if ours == "k" else (np.nan,) * 3
        qb = np.percentile(b, (5, 50, 95))
        rows.append({"parameter": theirs if tr is None else f"{theirs} (sd)", "v3b_median": qa[1], "v3b_q05": qa[0],
                     "v3b_q95": qa[2], "v3a_median": qb[1], "v3a_q05": qb[0], "v3a_q95": qb[2],
                     "note": "fixed at 0 in V3b" if ours == "k" else ""})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ charts
def _ts(periods) -> pd.DatetimeIndex:
    return pd.PeriodIndex(periods, freq="Q").to_timestamp()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axhline(0, color=MUTED, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.axvspan(pd.Period(WINDOW[0]).to_timestamp(), pd.Period(WINDOW[1]).end_time, color="#f2f2f2", zorder=0)


def states_chart(b: pd.DataFrame, a: pd.DataFrame, hlw, years, after, path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    panels = (("rstar", "r* (% a.r.)", "rstar"), ("gap", "output gap (%)", "gap"), ("g", "trend growth g (% a.r.)", "g"),
              ("x", "z (r* = g + z)", "z"))
    tb, ta = _ts(b.period), _ts(a.period)
    for ax, (key, label, hkey) in zip(axes.ravel(), panels):
        _style(ax, label)
        ax.fill_between(tb, b[f"{key}_q16"], b[f"{key}_q84"], color=V3B_S, alpha=0.18, lw=0)
        ax.plot(ta, a[f"{key}_median"], color=V3A, lw=1.6, ls=(0, (5, 2)), label="V3a (k free) smoothed median")
        h = hlw.get(hkey)
        if h is not None:
            ax.plot(h.index.to_timestamp(), h.values, color=HLW, lw=1.2, label="HLW (NY Fed), one-sided")
        ax.plot(tb, b[f"{key}_fl_median"], color=V3B_F, lw=1.0, label="V3b filtered median")
        ax.plot(tb, b[f"{key}_median"], color=V3B_S, lw=2.0, label="V3b (k = 0) smoothed median, 68% band")
        if key == "gap":
            ax.scatter(pd.to_datetime(years.year.astype(str) + "-07-01"), years.official, s=16, color=INK, zorder=5,
                       label="official gap, tied year (in the model)")
            ax.scatter(pd.to_datetime(after.year.astype(str) + "-07-01"), after.official, s=16, color=POST, zorder=5,
                       label="official gap after 2005 (not in the model)")
    handles, labels = [], []
    for ax in axes.ravel():
        for hnd, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(hnd); labels.append(lab)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(title, fontsize=11.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def vol_chart(b: pd.DataFrame, a: pd.DataFrame, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharex=True)
    tb, ta = _ts(b.period), _ts(a.period)
    for ax, (key, label) in zip(axes, (("hI", "IS log variance hI"), ("hP", "PC log variance hP"))):
        _style(ax, label)
        ax.fill_between(ta, a[f"{key}_q16"], a[f"{key}_q84"], color=V3A, alpha=0.15, lw=0)
        ax.fill_between(tb, b[f"{key}_q16"], b[f"{key}_q84"], color=V3B_S, alpha=0.18, lw=0)
        ax.plot(ta, a[f"{key}_median"], color=V3A, lw=1.6, ls=(0, (5, 2)), label="V3a (k free) median, 68% band")
        ax.plot(tb, b[f"{key}_median"], color=V3B_S, lw=2.0, label="V3b (k = 0) median, 68% band")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(title, fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def years_table(b: pd.DataFrame, years: pd.DataFrame) -> pd.DataFrame:
    q = b.assign(year=pd.PeriodIndex(b.period, freq="Q").year)
    ann = q.groupby("year")["gap_median"].mean()
    t = years.assign(v3b=years.year.map(ann))
    t["dev_v3a"], t["dev_v3b"] = t.v3a_stan - t.official, t.v3b - t.official
    return t


# ------------------------------------------------------------------ main
def build(b: pd.DataFrame, out: Path, run_info: dict | None = None, params: pd.DataFrame | None = None) -> dict:
    v3a_dir = rstar_v3a_dir() / "out" / "v3a"
    a = pd.read_csv(v3a_dir / "US.csv")
    if list(a.period) != list(b.period):
        raise RuntimeError("V3b's quarters are not V3a's")
    years, after = official_gaps()
    out.mkdir(parents=True, exist_ok=True)
    states_chart(b, a, hlw_us(), years, after, out / "states.png",
                 "US: HLW-SV-V3b (V3a with the Phillips-curve constant k = 0) against V3a and HLW; % ; raw; "
                 "shaded 1985-2005 (z anchor and gap ties)")
    vol_chart(b, a, out / "vol.png", "US: HLW-SV-V3b against V3a, volatility paths (log variances)")
    b.to_csv(out / "states.csv", index=False, float_format="%.4f")
    yt = years_table(b, years)
    yt.to_csv(out / "years.csv", index=False, float_format="%.4f")
    end = {k: {"v3b": float(b[f"{k}_median"].iloc[-1]), "v3a": float(a[f"{k}_median"].iloc[-1])}
           for k in ("rstar", "gap", "g", "x")}
    mean_gap = {w: {"v3b": float(b.gap_median[m].mean()), "v3a": float(a.gap_median[m].mean())}
                for w, m in (("full sample", slice(None)),
                             ("1985-2005", (b.period >= "1985Q1") & (b.period <= "2005Q4")),
                             ("2006-2025", b.period >= "2006Q1"))}
    summary = {"end_2025Q4_smoothed_median": end, "mean_gap": mean_gap,
               "tied_years_rms": {"v3a": float(np.sqrt((yt.dev_v3a ** 2).mean())),
                                  "v3b": float(np.sqrt((yt.dev_v3b ** 2).mean()))},
               "run": run_info}
    if params is not None:
        params.to_csv(out / "params.csv", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True, help="a completed stan-mcm V3b run directory")
    ap.add_argument("--out", type=Path, default=HERE / "diagnostics")
    args = ap.parse_args()
    from macrotoolkit.authoring.results import load_authored_run

    arun = load_authored_run(args.run)
    saved = np.load(rstar_v3a_dir() / "out" / "v3a" / "US.params.npz")
    rdiag = json.loads((rstar_v3a_dir() / "out" / "v3a" / "US.diag.json").read_text())
    diag = sampler_diagnostics(arun, args.run)
    pd.DataFrame([{"version": "v3b (stan-mcm)", **diag},
                  {"version": "v3a (rstar, locked)", "rhat_max": rdiag.get("rhat_max_scalars"),
                   "ess_bulk_min": rdiag.get("ess_bulk_min_scalars"), "ess_tail_min": rdiag.get("ess_tail_min_scalars"),
                   "divergences": rdiag.get("divergences"), "treedepth_hits": rdiag.get("treedepth_hits"),
                   "wall_min": (rdiag.get("wall_seconds") or 0) / 60}]).to_csv(
        (args.out.mkdir(parents=True, exist_ok=True), args.out / "diagnostics.csv")[1], index=False, float_format="%.4f")
    summary = build(v3b_quantiles(arun), args.out, run_info=diag, params=params_table(arun, saved))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
