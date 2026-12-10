"""HLW-SV-V3b: V3a (examples/v3a) with the Phillips-curve constant k fixed at 0
(owner, 10 December 2026). ``examples/v3b/build_spec.py`` writes the spec.

* neither the IS curve nor the Phillips curve has an intercept: no regressor
  is constant, and the only regressors that are not lags are the three
  COVID pulse dummies (one quarter each); in V3a the one constant regressor
  feeds the Phillips curve only;
* V3b's log density at the 20 points of the V3a gate (k dropped) equals
  V3a's at the same points with k = 0, to 1e-8. V3a's equals rstar's at
  those points (tests/test_e23_v3a_e2e.py), and k's N(0, 1) prior adds
  nothing to the ``~`` density at k = 0, so V3b is V3a restricted to k = 0.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from macrotoolkit.authoring.compile import compiled_for_spec
from macrotoolkit.authoring.stan import TEMPLATE_NAME, render_context
from macrotoolkit.data import load_data
from macrotoolkit.render import compile_model, render_stan_source
from specs.schema.base import load_spec

pytestmark = pytest.mark.authored

REPO = Path(__file__).resolve().parents[1]
V3A = REPO / "examples" / "v3a" / "spec.yaml"
V3B = REPO / "examples" / "v3b" / "specs" / "v3b" / "us.yaml"
POINTS = REPO / "tests" / "fixtures" / "v3a" / "us_rstar_points.json"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _system(path: Path):
    spec = load_spec(str(path))
    c = compiled_for_spec(spec)
    df, _, _ = load_data(spec, path)
    return c, c.stan_data(df), df


def test_every_spec_is_the_builders_output() -> None:
    mod = _module(REPO / "examples" / "v3b" / "build_specs.py", "v3b_build_specs")
    for v in mod.VARIANTS:
        for m in mod.MARKETS:
            path = mod.spec_path(v, m)
            assert yaml.safe_load(path.read_text()) == mod.variant_spec(v, m).model_dump(mode="json"), path


def test_alternative_s_z_priors_are_solved_from_their_intervals() -> None:
    mod = _module(REPO / "examples" / "v3b" / "build_specs.py", "v3b_build_specs")
    st = _module(REPO / "examples" / "v3b" / "stage2.py", "v3b_stage2")
    # the solver gives the model's own [0.02, 0.15] prior, rstar's IG(1.3562433435960242, 0.0017609268462307017)
    np.testing.assert_allclose(st.ig_for_interval(0.02), (1.3562433435960242, 0.0017609268462307017), rtol=1e-12)
    for name, lower in (("sz_ig01", 0.01), ("sz_ig03", 0.03), ("sz_ig05", 0.05)):
        np.testing.assert_allclose(st.ig_for_interval(lower), mod.IG_SZ[name], rtol=1e-12)


def test_variants_change_only_what_they_name() -> None:
    mod = _module(REPO / "examples" / "v3b" / "build_specs.py", "v3b_build_specs")
    base = yaml.safe_load(mod.spec_path("v3b", "US").read_text())["model"]["options"]
    expect = {"zconst": {"equations", "parameters", "shocks", "restrictions"}, "sz_hn": {"parameters", "shocks"},
              "sz_ig01": {"parameters"}, "sz_ig03": {"parameters"}, "sz_ig05": {"parameters"},
              "noties": {"restrictions", "auxiliary"}, "noanchor": {"restrictions"}, "pc_wide": {"parameters"},
              "pc_narrow": {"parameters"}}
    for v, keys in expect.items():
        o = yaml.safe_load(mod.spec_path(v, "US").read_text())["model"]["options"]
        changed = {k for k in base if k != "name" and base[k] != o.get(k)}
        assert changed == keys, (v, changed)


def test_v3b_is_v3a_without_k() -> None:
    a, b = yaml.safe_load(V3A.read_text()), yaml.safe_load(V3B.read_text())
    pa, pb = a["model"]["options"]["parameters"], b["model"]["options"]["parameters"]
    assert set(pa) - set(pb) == {"k"} and set(pb) <= set(pa)
    assert all(pa[n] == pb[n] for n in pb)
    ma, mb = a["model"]["options"]["equations"]["measurement"], b["model"]["options"]["equations"]["measurement"]
    assert ma[0] == mb[0]  # the IS curve is unchanged
    assert ma[1].replace("p = k + ", "p = ") == mb[1]
    assert a["model"]["options"]["equations"]["transition"] == b["model"]["options"]["equations"]["transition"]
    for key in ("shocks", "initial_state", "restrictions", "exogenous", "auxiliary"):
        assert a["model"]["options"][key] == b["model"]["options"][key], key
    assert a["sampler"] == b["sampler"]


def test_neither_equation_has_an_intercept() -> None:
    cb, db, _ = _system(V3B)
    x = np.asarray(db["x"], float)
    assert not any(np.all(x[:, j] == x[0, j]) for j in range(x.shape[1])), "V3b has a constant regressor"
    pulses = [j for j in range(x.shape[1]) if np.count_nonzero(x[:, j]) == 1]
    assert len(pulses) == 3  # d1-d3: 2020Q2, 2020Q3, 2020Q4
    # V3a: exactly one constant column, loaded on p only (the IS curve has no intercept there either)
    ca, da, _ = _system(V3A)
    xa = np.asarray(da["x"], float)
    const = [j for j in range(xa.shape[1]) if np.all(xa[:, j] == 1.0)]
    assert len(const) == 1
    rng = np.random.default_rng(0)
    A = np.asarray(ca.build_A({n: float(rng.uniform(0.1, 0.4)) for n in ca.param_names}))
    iy, ip = ca.meta.obs_names.index("y"), ca.meta.obs_names.index("p")
    assert A[const[0], iy] == 0.0 and A[const[0], ip] != 0.0


def _stan_params(q: dict, with_k: bool) -> dict:
    out = {"v_ys": q["v_ys"], "v_g": q["v_g"], "v_z": q["v_z"], "a1": q["a1"], "a2": q["a2"], "a_r": q["a_r"],
           "phi1": q["phi"][0], "phi2": q["phi"][1], "phi3": q["phi"][2], "rho1": q["rho1"], "rho2": q["rho2"],
           "b": q["b"], "v_h_e_is": q["v_hI"], "v_h_e_pi": q["v_hP"], "nu_e_is": q["eta_I"], "nu_e_pi": q["eta_P"]}
    if with_k:
        out["k"] = 0.0
    return out


def test_log_density_is_v3as_at_k_zero() -> None:
    lps = {}
    pts = json.loads(POINTS.read_text())["points"]
    for name, path in (("v3a", V3A), ("v3b", V3B)):
        c, d, _ = _system(path)
        data = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        model, _ = compile_model(render_stan_source(TEMPLATE_NAME, render_context(c, c.resolve_priors({}))))
        lps[name] = np.array([float(model.log_prob(params=_stan_params(p["params"], name == "v3a"), data=data,
                                                   jacobian=False, sig_figs=18)["lp__"].iloc[0]) for p in pts])
    diffs = np.abs(lps["v3b"] - lps["v3a"])
    print(f"V3b vs V3a at k = 0: max |diff| {diffs.max():.2e} over {len(pts)} points")
    assert np.all(diffs < np.maximum(1e-8, 1e-11 * np.abs(lps["v3a"]))), diffs
