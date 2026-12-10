"""Build ``tests/fixtures/v3a/us_rstar_points.json``: 20 parameter points
and rstar-mcm's own V3a log density at each, for issue #23's density gate.

    RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/make_reference.py

READ-ONLY on rstar: its ``hlw_sv_v3a.stan`` and ``.stanfunctions`` are
copied to a temporary directory and compiled there (so no executable is left
in the checkout), its data come from its own ``run_stan.stan_data``, and the
points are made the way its ``tests/test_density.py`` makes them: the Gibbs
start, then 19 draws of the stored posterior (``out/v3a/US.params.npz``, a
random chain and iteration each, ``default_rng(1)``) with fresh volatility
paths h = h0 + s_h cumsum(N(0, 1)). The density is CmdStan's ``log_prob``
with ``jacobian=False``, 18 significant figures: rstar's program writes
every term with ``target +=``, so its value keeps all constants.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_data import rstar_v3a_dir  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "v3a" / "us_rstar_points.json"
N_POINTS = 20


def main() -> None:
    import cmdstanpy

    v3a = rstar_v3a_dir()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(v3a))
    import run_stan as R  # noqa: E402  (rstar-mcm)

    M = R.A.make("US", "v3a")
    th0 = M.start()
    saved = np.load(v3a / "out" / "v3a" / "US.params.npz")
    rng = np.random.default_rng(1)
    pts = [("gibbs_start", th0)]
    for j in range(N_POINTS - 1):
        c, i = j % 4, int(rng.integers(saved["a1"].shape[1]))
        th = dict(th0)
        for k in ("s_ys", "s_g", "s_x", "a1", "a2", "a_r", "kp", "b", "s_hI", "s_hP"):
            th[k] = float(saved[k][c, i])
        th["rho"] = np.array([saved["rho1"][c, i], saved["rho2"][c, i]])
        th["phi"] = np.array([saved[f"phi{q}"][c, i] for q in range(M.k)])
        th["hI"] = th["hI0"] + th["s_hI"] * np.cumsum(rng.standard_normal(M.T))
        th["hP"] = th["hP0"] + th["s_hP"] * np.cumsum(rng.standard_normal(M.T))
        pts.append((f"v3a_US_chain{c + 1}_iter{i}", th))
    data = R.jsonable(R.stan_data("US", "v3a", M))
    with tempfile.TemporaryDirectory(prefix="rstar_v3a_") as tmp:
        for f in ("hlw_sv_v3a.stan", "hlw_sv_v3a.stanfunctions"):
            shutil.copy(v3a / f, tmp)
        mod = cmdstanpy.CmdStanModel(stan_file=str(Path(tmp) / "hlw_sv_v3a.stan"), stanc_options={"include-paths": [tmp]})
        out = []
        for lab, th in pts:
            par = R.jsonable(R.stan_point(M, th))
            lp = float(mod.log_prob(params=par, data=data, jacobian=False, sig_figs=18)["lp__"].iloc[0])
            out.append({"label": lab, "params": par, "rstar_stan_lp": lp})
            print(lab, repr(lp))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": "rstar-mcm notebooks/models/le1/truth/hlw_sv_v3a_stan (hlw_sv_v3a.stan, "
                                         "log_prob jacobian=False)", "T": int(M.T), "points": out}))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
