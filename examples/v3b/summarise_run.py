"""Summarise one completed V3b-family run into small files (the draws stay in the run store).

    python examples/v3b/summarise_run.py --run <run_dir> --out examples/v3b/results/<variant>/<market>

Writes:
  run.json      variant, market, run hash and directory, sampler diagnostics, wall time
  params.csv    every scalar parameter: mean, sd, 5/50/95%, R-hat, bulk and tail ESS
  states.csv    smoothed and filtered state quantiles in rstar's out/v3a/<M>.csv layout
  years.csv     each tied year's official gap against the run's annual mean (median) gap
  pc_annual.csv the Phillips-curve decomposition of detrended inflation, annual, per draw
                (examples/v3a/pc_decomposition.py)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3a"))
sys.dont_write_bytecode = True
from compare_fit import state_arrays  # noqa: E402
from make_data import rstar_v3a_dir  # noqa: E402
from pc_decomposition import annual, from_run  # noqa: E402

QS = (5, 16, 50, 84, 95)
QLAB = ("q05", "q16", "median", "q84", "q95")


def sampler_diagnostics(arun, run_dir: Path, names: list[str]) -> dict:
    import arviz as az

    idata = arun.idata
    summ = az.summary(idata, var_names=names, kind="diagnostics")
    ss = idata.sample_stats
    td = np.asarray(ss["tree_depth"]) if "tree_depth" in ss else np.asarray(ss["treedepth__"])
    log = (run_dir / "log.txt").read_text()
    stamps = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log, flags=re.M)
    wall = (pd.Timestamp(stamps[-1]) - pd.Timestamp(stamps[0])).total_seconds() / 60 if len(stamps) > 1 else None
    return {"rhat_max": float(summ["r_hat"].max()), "ess_bulk_min": float(summ["ess_bulk"].min()),
            "ess_tail_min": float(summ["ess_tail"].min()), "divergences": int(np.asarray(ss["diverging"]).sum()),
            "treedepth_hits": int((td >= arun.spec.sampler.max_treedepth).sum()), "mean_treedepth": float(td.mean()),
            "ebfmi_min": float(np.min(az.bfmi(idata))), "wall_min_logged": wall}


def params_table(arun, names: list[str]) -> pd.DataFrame:
    import arviz as az

    summ = az.summary(arun.idata, var_names=names, kind="diagnostics")
    rows = []
    for n in names:
        a = np.asarray(arun.idata.posterior[n]).ravel()
        q = np.percentile(a, (5, 50, 95))
        rows.append({"parameter": n, "mean": a.mean(), "sd": a.std(), "q05": q[0], "median": q[1], "q95": q[2],
                     "r_hat": summ.loc[n, "r_hat"], "ess_bulk": summ.loc[n, "ess_bulk"], "ess_tail": summ.loc[n, "ess_tail"]})
    return pd.DataFrame(rows)


def main() -> None:
    from macrotoolkit.authoring.results import compute_state_draws, load_authored_run

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    arun = load_authored_run(args.run)
    data_file = Path(arun.spec.data.file)
    market = data_file.name.split("_")[0].upper()
    if not data_file.is_absolute():
        data_file = (HERE.parent / "v3a" / "data" / data_file.name)
    names = list(arun.compiled.param_names)

    diag = sampler_diagnostics(arun, args.run, names)
    params_table(arun, names).to_csv(out / "params.csv", index=False, float_format="%.6g")

    sm = compute_state_draws(arun)
    S, _ = state_arrays(arun, sm=sm)
    st = {"period": pd.PeriodIndex(arun.dates, freq="Q").astype(str)}
    for key, arr in S.items():
        for q, lab in zip(QS, QLAB):
            st[f"{key}_{lab}"] = np.percentile(arr, q, axis=0)
    st = pd.DataFrame(st)
    st.to_csv(out / "states.csv", index=False, float_format="%.5f")

    off = pd.read_csv(rstar_v3a_dir() / "compare" / "v3a" / "years.csv")
    off = off[off.market == market][["year", "official"]]
    ann = st.assign(year=pd.PeriodIndex(st.period, freq="Q").year).groupby("year").gap_median.mean()
    yt = off.assign(model=off.year.map(ann))
    yt["dev"] = yt.model - yt.official
    yt.to_csv(out / "years.csv", index=False, float_format="%.4f")

    dates, p, comps, meta, _ = from_run(args.run, data_file=data_file, arun=arun, sm=sm)
    annual(dates, p, comps).to_csv(out / "pc_annual.csv", index=False, float_format="%.4f")

    info = {"variant": out.parent.name, "market": market, "run_dir": str(args.run), "run_hash": args.run.name,
            "spec_name": arun.compiled.meta.name if hasattr(arun.compiled.meta, "name") else None,
            "diagnostics": diag, "tied_years_rms": float(np.sqrt((yt.dev ** 2).mean())),
            "end": {k: float(st[f"{k}_median"].iloc[-1]) for k in ("rstar", "gap", "g", "x")},
            "pc_decomposition_start": meta["start"]}
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
