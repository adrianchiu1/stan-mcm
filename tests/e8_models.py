"""E8 model definitions and helpers (DECISIONS.md 2026-12-05, E8): the
authored models with correlated state-shock blocks under an inverse-Wishart
(df, mode) prior that the G1 mirror gate and the recovery/SBC designs use.

Support module (no ``test_*`` functions). Seeds and sizes are fixed here,
as pre-registered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: G1: T periods, prior points per render, the data / mask seeds, the gate.
T_G1 = 80
N_G1_POINTS = 25
G1_DATA_SEED = 20261405
G1_MASK_SEED = 20261406
G1_MIRROR_SEED = 20261407
LOGLIK_TOL = 1e-8

MODE_A = [[0.04, 0.02], [0.02, 0.09]]
MODE_B = [[0.04, 0.01, -0.005], [0.01, 0.02, 0.0], [-0.005, 0.0, 0.03]]


def g1_model_a(missing: bool = False) -> dict:
    """Two random-walk trends with correlated shocks (a 2x2 block, full
    mode) plus an AR(1) cycle with its own shock; e2's sd under the
    truncated normal, e3's under inv_gamma."""
    from macrotoolkit import authoring as au

    return au.Model(
        "e8_g1_a" + ("_missing" if missing else ""),
        observables=["y1", "y2", "y3"],
        measurement=["y1 = tau1 + c + e1", "y2 = tau2 + b*c + e2", "y3 = 0.5*tau1 + 0.5*tau2 + e3"],
        transition=["tau1 = tau1[-1] + eta1", "tau2 = tau2[-1] + eta2", "c = phi*c[-1] + eta_c"],
        parameters={"phi": au.normal(0.5, 0.2, lower=-0.95, upper=0.95), "b": au.normal(1.0, 0.3), "s_c": au.half_normal(0.5),
                    "s1": au.half_normal(0.5), "s2": au.normal(0.3, 0.1, lower=0), "s3": au.inv_gamma(10, 0.04)},
        shocks={"eta1": au.block("Sig_a"), "eta2": au.block("Sig_a"), "eta_c": au.shock("s_c"),
                "e1": au.shock("s1"), "e2": au.shock("s2"), "e3": au.shock("s3")},
        shock_blocks={"Sig_a": au.shock_block(["eta1", "eta2"], au.inv_wishart(6, MODE_A))},
        initial_state={"tau1": au.init(0.0, 2.0), "tau2": au.init(0.0, 2.0), "c": au.init(0.0, 1.0)},
        missing_observables=["y1", "y2", "y3"] if missing else None,
    ).to_dict()


def g1_model_b(missing: bool = False) -> dict:
    """A 3x3 block whose first member loads two states (coefficients 1 and
    2), plus an SV state shock -- the block's terms enter the Q_t path."""
    from macrotoolkit import authoring as au

    return au.Model(
        "e8_g1_b" + ("_missing" if missing else ""),
        observables=["y1", "y2", "y3"],
        measurement=["y1 = a + d + e1", "y2 = bb + e2", "y3 = g + a + e3"],
        transition=["a = a[-1] + eta1", "bb = 0.8*bb[-1] + 2*eta1 + eta2", "g = g[-1] + eta3", "d = 0.5*d[-1] + eta_d"],
        parameters={"s1": au.half_normal(0.5), "s2": au.half_normal(0.5), "s3": au.half_normal(0.5)},
        shocks={"eta1": au.block("Sig_b"), "eta2": au.block("Sig_b"), "eta3": au.block("Sig_b"),
                "eta_d": au.sv(sigma_h=0.2, mu_h0=-2.0), "e1": au.shock("s1"), "e2": au.shock("s2"), "e3": au.shock("s3")},
        shock_blocks={"Sig_b": au.shock_block(["eta1", "eta2", "eta3"], au.inv_wishart(10, MODE_B))},
        initial_state={"a": au.init(0.0, 2.0), "bb": au.init(0.0, 2.0), "g": au.init(0.0, 2.0), "d": au.init(0.0, 1.0)},
        missing_observables=["y1", "y2", "y3"] if missing else None,
    ).to_dict()


G1_MODELS = {"a": g1_model_a, "b": g1_model_b}


def authored_spec(options: dict, observables=("y1", "y2", "y3")):
    from specs.schema.base import RunSpec

    return RunSpec.model_validate({
        "model": {"family": "authored", "options": options},
        "data": {"file": "unused.csv", "date_column": "date", "mapping": {o: o for o in observables}},
    })


def g1_mask(T: int = T_G1, seed: int = G1_MASK_SEED) -> np.ndarray:
    """~15% scattered, y2 missing over rows 30-44, row 60 fully missing."""
    rng = np.random.default_rng(seed)
    mask = (rng.uniform(size=(T, 3)) > 0.15).astype(np.int64)
    mask[30:45, 1] = 0
    mask[60, :] = 0
    return mask


def g1_frame(key: str, missing: bool) -> pd.DataFrame:
    """The model's own simulated data at one prior draw (seed
    G1_DATA_SEED), NaN at the mask's zeros for the missing variant."""
    from macrotoolkit.authoring.compile import compile_model
    from macrotoolkit.authoring.validation import simulate_dataset

    c = compile_model(G1_MODELS[key](missing=False))
    rng = np.random.default_rng(G1_DATA_SEED)
    priors = c.resolve_priors({})
    params = c.sample_prior_params(priors, rng, {f"mu_h0_{s}": -2.0 for s in c.sv_shocks})
    n = c.meta.n_state
    xi00 = np.zeros(n)
    P00 = np.eye(n)
    ds = simulate_dataset(c, params, rng, T_G1, xi00=xi00, P00=P00)
    df = pd.DataFrame({"date": pd.period_range("2000Q1", periods=T_G1, freq="Q").to_timestamp(), **{o: ds[o] for o in c.meta.obs_names}})
    if missing:
        mask = g1_mask()
        for j, o in enumerate(c.meta.obs_names):
            df.loc[mask[:, j] == 0, o] = np.nan
    return df


# ---------------------------------------------------------------------------
# Recovery / SBC model (pre-registered)
# ---------------------------------------------------------------------------

T_REC = 150
RECOVERY_SEED_BASE = 20261410
N_DATASETS = 20
SBC_SEED_BASE = 20261500
N_SBC = 100
SAMPLER = {"chains": 2, "iter_warmup": 500, "iter_sampling": 500, "adapt_delta": 0.95, "max_treedepth": 12}
XI00 = np.array([0.0, 0.0])
P00 = np.diag([4.0, 4.0])
SCORED = ("Sig_tr[1,1]", "Sig_tr[1,2]", "Sig_tr[2,2]", "corr_eta1_eta2", "s1", "s2")


def tr2_options() -> dict:
    from macrotoolkit import authoring as au

    return au.Model(
        "e8_tr2", observables=["y1", "y2"], measurement=["y1 = tau1 + e1", "y2 = tau2 + e2"],
        transition=["tau1 = tau1[-1] + eta1", "tau2 = tau2[-1] + eta2"],
        parameters={"s1": au.half_normal(0.5), "s2": au.half_normal(0.5)},
        shocks={"eta1": au.block("Sig_tr"), "eta2": au.block("Sig_tr"), "e1": au.shock("s1"), "e2": au.shock("s2")},
        shock_blocks={"Sig_tr": au.shock_block(["eta1", "eta2"], au.inv_wishart(8, [[0.04, 0.02], [0.02, 0.04]]))},
        initial_state={"tau1": au.init(0.0, 2.0), "tau2": au.init(0.0, 2.0)},
    ).to_dict()


# ---------------------------------------------------------------------------
# Owner's added requirement (5 Dec 2026): the IW block as the coefficient-drift
# prior of a TVP-VAR (Primiceri 2005's Q ~ IW(k_Q^2 tau V(B_OLS), tau)).
# ---------------------------------------------------------------------------


def drift_block(options: dict, block: str, prior: dict, members: list[str] | None = None) -> dict:
    """Put the drift shocks of an authored TVP model (every state shock, by
    default, in equation order) into ONE correlated block under ``prior``,
    and drop the per-shock scale parameters they used (when nothing else
    uses them). Other shocks (e.g. SV observation shocks) are untouched."""
    from specs.schema.authored import AuthoredOptions

    o = AuthoredOptions.model_validate(options)
    if members is None:
        members = list(o.structure.state_shocks)
    out = o.model_dump(mode="json")
    used_before = {out["shocks"][s]["sd"] for s in members if out["shocks"][s].get("sd")}
    for s in members:
        out["shocks"][s] = {"block": block}
    still = {d.get("sd") for d in out["shocks"].values() if d.get("sd")}
    for p in used_before - still:
        out["parameters"].pop(p, None)
    out["shock_blocks"] = {block: {"shocks": members, "prior": prior}}
    return out


def tvp_var_sv_iw(df: float = 10.0, scale_diag: float = 1e-3) -> dict:
    """The S9 TVP-VAR (2 variables, VAR(1) with constants: 6 coefficient
    states) with SV observation shocks and the 6 drift shocks in one block
    under Primiceri's (df, scale) form."""
    from macrotoolkit import authoring as au
    from s9_models import tvp_var

    base = tvp_var(("y", "pi"), 1).to_dict()
    for yi in ("y", "pi"):
        base["shocks"][f"e_{yi}"] = au.sv(sigma_h=0.2, mu_h0=-1.0)
        base["parameters"].pop(f"s_{yi}")
    base["name"] = "tvp_var_sv_iw"
    return drift_block(base, "Q_drift", au.inv_wishart(df, scale=[scale_diag] * 6))
