"""Write ``spec.yaml``: HLW-SV-V3a (rstar-mcm's production LE1/GE1 model,
``notebooks/models/le1/truth/hlw_sv_v3a_stan``) in the authored grammar.

    python examples/v3a/build_spec.py

Nothing of rstar's Stan program is used: the model is stated in equations
and the capabilities of issues #15-#22 compile it. The correspondence, item
by item (rstar's names on the left):

* IS: y - a1 yl1 - a2 yl2 - a_r rbar - D phi = y* - a1 y*[-1] - a2 y*[-2]
  - a_r/2 (r*[-1] + r*[-2]) + e_I with r* = g + z (c = 1), written out.
* PC: p = kp + rho1 p[-1] + rho2 mean(p[-2..-4]) + b (y[-1] - y*[-1]) + e_P.
* y* = y*[-1] + g[-1]/4 + e_y*;  g = g[-1] + e_g;  z = z[-1] + e_z.
* v_ys, v_g, v_z ~ inverse gamma (PRIORS ys, g, x), declared as variances.
* e_I, e_P: fixed-start SV, h_t = h_0 + sqrt(v_h) cumsum(eta), eta ~ N(0, 1);
  h_0 = ln 0.25 (IS) and ln Var(p, first 40 estimation quarters) (PC);
  v_h ~ inverse gamma (PRIORS hI, hP).
* a1, a2, a_r, phi, kp, rho1, rho2, b: independent normals, truncated
  jointly by the declared bounds (a2 in (-1, 1), a1 in (a2 - 1, 1 - a2),
  a_r < 0, rho2 in (-1, 1), rho1 in (-1, min(1, 1 - rho2)), b > 0).
* x0 = (y_{-1}, y_{-2}, y_{-3}, g0 x 3, 0 x 3), P0 = diag(4 x 3, 0.5 x 3,
  100 x 3); g0 = 4 x the mean first difference of y over the first 40
  estimation quarters.
* z anchor: the mean of z over 1985Q1-2005Q4 observed as 0, sd 0.001.
* Year ties: in each year 1985-2005, the year's mean of y* observed as the
  year's mean of y less the official average gap (``gap_off``), sd 1.0.
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml

from macrotoolkit import api as mtk
from macrotoolkit import authoring as au

HERE = Path(__file__).resolve().parent
FIRST = 40
WINDOW = ("1985Q1", "2005Q4")
#: rstar's per-market rules: the tied years (EA and G6 from 1991, where their official series start;
#: rstar register M-129) and the presample lag in y*'s third initial slot (rstar takes y_{-2} where
#: y_{-3} is missing: CA, EA, JP). tests/test_e23_markets.py checks both against the data files.
MARKET_RULES = {"US": (1985, 3), "CA": (1985, 2), "UK": (1985, 3), "EA": (1991, 2), "JP": (1985, 2),
                "AU": (1985, 3), "G6": (1991, 3)}

IS = ("y = ystar + a1*(y[-1] - ystar[-1]) + a2*(y[-2] - ystar[-2]) + a_r/2*(r[-1] + r[-2])"
      " - a_r/2*(g[-1] + z[-1] + g[-2] + z[-2]) + phi1*d1 + phi2*d2 + phi3*d3 + e_is")
PC = "p = k + rho1*p[-1] + rho2*mean(p[-2], p[-3], p[-4]) + b*(y[-1] - ystar[-1]) + e_pi"
#: V3b (examples/v3b): the same curve with k = 0 exactly, as HLW's has no constant.
PC_NO_CONSTANT = "p = rho1*p[-1] + rho2*mean(p[-2], p[-3], p[-4]) + b*(y[-1] - ystar[-1]) + e_pi"

#: rstar's hlw_sv_v1.PRIORS (inverse gamma: shape, scale; normals: mean, sd).
IG = {"ys": (1.1168, 0.039302), "g": (1.620334, 0.012241), "z": (1.3562433435960242, 0.0017609268462307017),
      "hI": (1.1168, 0.009826), "hP": (3.0, 2 * 0.15 ** 2)}


def v3a_model(pc_constant: bool = True, name: str = "hlw_sv_v3a", market: str = "US") -> au.Model:
    """V3a for ``market``; with ``pc_constant=False`` the Phillips curve has no k (V3b)."""
    return au.Model(name, **v3a_parts(pc_constant, market))


def v3a_parts(pc_constant: bool = True, market: str = "US") -> dict:
    """``au.Model``'s keyword arguments for V3a (V3b without k), for variants to edit."""
    first_year, ys3 = MARKET_RULES[market]
    g0 = au.mean_diff("y", FIRST, 4.0)
    k_prior = {"k": au.normal(0.0, 1.0)} if pc_constant else {}
    return dict(
        observables=["y", "p"], exogenous=["r", "d1", "d2", "d3"], auxiliary=["gap_off"],
        measurement=[IS, PC if pc_constant else PC_NO_CONSTANT],
        transition=["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g", "z = z[-1] + e_z"],
        parameters={
            "v_ys": au.inv_gamma(*IG["ys"]), "v_g": au.inv_gamma(*IG["g"]), "v_z": au.inv_gamma(*IG["z"]),
            "a2": au.normal(-0.3, 0.5, lower=-1.0, upper=1.0),
            "a1": au.normal(1.2, 0.5, lower="a2 - 1", upper="1 - a2"),
            "a_r": au.normal(-0.05, 0.1, upper=0.0),
            "phi1": au.normal(0.0, 10.0), "phi2": au.normal(0.0, 10.0), "phi3": au.normal(0.0, 10.0),
            **k_prior,
            "rho2": au.normal(0.3, 0.3, lower=-1.0, upper=1.0),
            "rho1": au.normal(0.5, 0.3, lower=-1.0, upper=[1.0, "1 - rho2"]),
            "b": au.normal(0.1, 0.5, lower=0.0),
        },
        shocks={"eta": au.variance_shock("v_ys"), "e_g": au.variance_shock("v_g"), "e_z": au.variance_shock("v_z"),
                "e_is": au.sv(mu_h0=math.log(0.5 ** 2), var_h=au.inv_gamma(*IG["hI"]), h0="fixed"),
                "e_pi": au.sv(mu_h0=au.log_var("p", FIRST), var_h=au.inv_gamma(*IG["hP"]), h0="fixed")},
        initial_state={
            "ystar": au.init_slots((au.presample("y", 1), 2.0), (au.presample("y", 2), 2.0), (au.presample("y", ys3), 2.0)),
            "g": au.init_slots(*[(g0, math.sqrt(0.5))] * 3),
            "z": au.init_slots(*[(0.0, 10.0)] * 3),
        },
        restrictions={
            "z_anchor": au.window_mean("z", start=WINDOW[0], end=WINDOW[1], value=0.0, sd=0.001),
            "gap_ties": au.period_mean("ystar", years=list(range(first_year, 2006)), sd=1.0, mean_of="y", minus="gap_off"),
        },
    )


def v3a_spec(model: au.Model | None = None, data_file: str = "data/us_v3a.csv", **sampler):
    return mtk.spec(
        "authored", options=model if model is not None else v3a_model(),
        data={"file": data_file, "date_column": "date",
              "mapping": {s: s for s in ("y", "p", "r", "d1", "d2", "d3", "gap_off")}},
        # rstar's settings (run_stan.SETTINGS) and its base seed (hlw_sv_v1.SEED)
        sampler={"chains": 4, "warmup": 1500, "sampling": 1500, "adapt_delta": 0.95, "max_treedepth": 12,
                 "seed": 20261207, **sampler},
        outputs={"smoother_draws": {"thin": 1}, "horizon": 8},
    )


def main() -> None:
    out = HERE / "spec.yaml"
    out.write_text(yaml.safe_dump(v3a_spec().model_dump(mode="json"), sort_keys=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
