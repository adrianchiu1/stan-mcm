"""Issue #23: HLW-SV-V3a (rstar-mcm's production LE1/GE1 model) end to end.

``examples/v3a/spec.yaml`` states V3a in the authored grammar (issues
#15-#22 compile it; ``examples/v3a/build_spec.py`` writes it and lists the
correspondence). ``examples/v3a/data/us_v3a.csv`` holds rstar's US inputs
(``examples/v3a/make_data.py``, read-only on rstar, checks every regressor
it rebuilds against rstar's own), and
``tests/fixtures/v3a/us_rstar_points.json`` holds rstar's own log density
at 20 parameter points (``examples/v3a/make_reference.py``: rstar's program
compiled from a copy, CmdStan ``log_prob``, ``jacobian=False``).

The gate: stan-mcm's program, rendered from ``spec.yaml`` and fed the CSV,
gives rstar's log density at every point to 1e-8, once the constants its
``~`` statements drop are restored (rstar writes ``target +=``). The
constant is computed from the prior table, not fitted: per normal prior
-0.5 ln 2 pi - ln sd, per inverse-gamma prior alpha ln beta - lgamma(alpha),
per standard-normal SV innovation -0.5 ln 2 pi (2T of them).

With ``RSTAR_MCM_ROOT`` set to an rstar checkout holding the V3a folder,
two more tests rebuild the CSV and the 20 points from rstar and require the
committed files to equal them; without it they skip. The full-fit
comparison with rstar's stored posterior is ``examples/v3a/compare_fit.py``
(a 4 x 1500/1500 run; not a test).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.special import gammaln

from macrotoolkit.authoring.compile import compiled_for_spec
from macrotoolkit.authoring.stan import TEMPLATE_NAME, render_context
from macrotoolkit.data import load_data
from macrotoolkit.render import compile_model, render_stan_source
from specs.schema.base import load_spec

pytestmark = pytest.mark.authored

REPO = Path(__file__).resolve().parents[1]
EX = REPO / "examples" / "v3a"
SPEC = EX / "spec.yaml"
POINTS = REPO / "tests" / "fixtures" / "v3a" / "us_rstar_points.json"
RSTAR = os.environ.get("RSTAR_MCM_ROOT")
needs_rstar = pytest.mark.skipif(not RSTAR, reason="RSTAR_MCM_ROOT is not set (an rstar-mcm checkout with the V3a folder)")


def _example(name: str):
    spec = importlib.util.spec_from_file_location(f"v3a_{name}", EX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stan_params(q: dict) -> dict:
    """rstar's Stan parameter names -> the authored program's."""
    return {"v_ys": q["v_ys"], "v_g": q["v_g"], "v_z": q["v_z"], "a1": q["a1"], "a2": q["a2"], "a_r": q["a_r"],
            "phi1": q["phi"][0], "phi2": q["phi"][1], "phi3": q["phi"][2], "k": q["kp"], "rho1": q["rho1"],
            "rho2": q["rho2"], "b": q["b"], "v_h_e_is": q["v_hI"], "v_h_e_pi": q["v_hP"],
            "nu_e_is": q["eta_I"], "nu_e_pi": q["eta_P"]}


def dropped_constant(compiled, T: int) -> float:
    """What the authored program's ``~`` statements leave out of lp__."""
    l2pi = math.log(2 * math.pi)
    c = 0.0
    for name, p in compiled.prior_table.items():
        if p["dist"] == "normal":
            c += -0.5 * l2pi - math.log(p["sd"])
        elif p["dist"] == "inv_gamma":
            c += p["alpha"] * math.log(p["beta"]) - gammaln(p["alpha"])
        else:
            raise AssertionError(f"{name}: no constant rule for {p['dist']!r}")
    return c + len(compiled.sv_shocks) * T * (-0.5 * l2pi)


def test_spec_yaml_is_the_builders_output() -> None:
    assert yaml.safe_load(SPEC.read_text()) == _example("build_spec").v3a_spec().model_dump(mode="json")


def test_compiled_layout_is_v3a() -> None:
    spec = load_spec(str(SPEC))
    c = compiled_for_spec(spec)
    df, _, _ = load_data(spec, SPEC)
    d = c.stan_data(df)
    assert c.lag_depth == 4 and d["T"] == 299 and str(df.date.iloc[4].date()) == "1951-04-01"
    assert set(c.prior_table) == {"v_ys", "v_g", "v_z", "a1", "a2", "a_r", "phi1", "phi2", "phi3", "k", "rho1", "rho2", "b",
                                  "v_h_e_is", "v_h_e_pi"}
    # rstar's fixed SV starts (hI0 = ln 0.25, hP0 = ln var(p, first 40 quarters)), x0 and P0 (structural block)
    assert d["mu_h0_e_is"] == math.log(0.25)
    assert d["mu_h0_e_pi"] == pytest.approx(0.8390488014086765, abs=1e-15)
    y = df.y.values
    np.testing.assert_array_equal(np.asarray(d["xi00"])[:3], [y[3], y[2], y[1]])
    np.testing.assert_allclose(np.diag(d["P00"]), [4.0] * 3 + [0.5] * 3 + [100.0] * 3, rtol=1e-15)
    # 21 year ties at Q4 1985-2005, the z anchor once
    assert int(np.isfinite(np.asarray(d["ypseudo"])[:, 1]).sum()) == 21
    assert int(np.isfinite(np.asarray(d["ypseudo"])[:, 0]).sum()) == 1


def test_log_density_equals_rstars_at_20_points() -> None:
    spec = load_spec(str(SPEC))
    c = compiled_for_spec(spec)
    df, _, _ = load_data(spec, SPEC)
    data = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.stan_data(df).items()}
    model, _ = compile_model(render_stan_source(TEMPLATE_NAME, render_context(c, c.resolve_priors({}))))
    ref = json.loads(POINTS.read_text())
    assert ref["T"] == data["T"] and len(ref["points"]) == 20
    const = dropped_constant(c, data["T"])
    diffs = []
    for p in ref["points"]:
        lp = float(model.log_prob(params=stan_params(p["params"]), data=data, jacobian=False, sig_figs=18)["lp__"].iloc[0])
        diffs.append(lp + const - p["rstar_stan_lp"])
    diffs = np.abs(diffs)
    print(f"#23 V3a log density vs rstar: max |diff| {diffs.max():.2e} over 20 points (constant restored {const:.10f})")
    assert np.all(diffs < 1e-8), diffs


@needs_rstar
def test_committed_csv_is_rstars_inputs(tmp_path: Path) -> None:
    md = _example("make_data")
    fresh = md.build(md.rstar_v3a_dir())  # also checks every regressor against rstar's own
    fresh.to_csv(tmp_path / "us_v3a.csv", index=False, float_format="%.17g")
    assert (tmp_path / "us_v3a.csv").read_bytes() == (EX / "data" / "us_v3a.csv").read_bytes()


@needs_rstar
def test_committed_points_are_rstars(tmp_path: Path, monkeypatch) -> None:
    mr = _example("make_reference")
    monkeypatch.setattr(mr, "OUT", tmp_path / "points.json")
    mr.main()
    assert json.loads((tmp_path / "points.json").read_text()) == json.loads(POINTS.read_text())
