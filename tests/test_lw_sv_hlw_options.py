"""The three lw_sv options added to approach HLW 2023 (DECISIONS.md
2026-12-04): ``estimate_c: true``, ``model.options.fixed``, and centred
truncated-normal priors for the trend-shock scales.

1. **Unchanged-run pin.** With none of the options used, every example
   spec renders the byte-identical Stan program and maps to the identical
   run id it had on main at 4a3e2ea (the values below were computed there,
   before any of this change, with CmdStan version string "2.36.0").
2. Schema and prior-override validation (hard errors, never silent no-ops).
3. **Mirror gate** (ENGINEERING.md rung 1) for the new configurations: the
   rendered Stan program's KF log-likelihood vs the Python mirror at random
   prior points (c != 1 throughout under estimate_c), to the G1 tolerance.
4. r* = c*g + z downstream at c != 1: the G6 HD identity, the IRF r*
   response, and the fan chart's neutral rule / r* path / IS-curve term
   against hand-derived zero-noise references.
5. One tiny real run (no-SV, 1 chain, 100+100 iterations, synthetic data)
   with estimate_c on and sigma_g/sigma_z fixed, through every output
   module and the parameter table.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from macrotoolkit.families.lw_sv import MIRROR, build_render_context, build_stan_data, mirror_points
from specs.schema.base import RunSpec, load_spec

pytestmark = pytest.mark.lw_sv

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO / "examples" / "us_lw_sv"

# ---------------------------------------------------------------------------
# 1. Unchanged-run pin (computed on main 4a3e2ea before this change)
# ---------------------------------------------------------------------------

_NO_SV_SRC = "3faef5b5ff201a82205c3eae56482793a471d4cdeaba59c8dd10cada2d38adab"
_SV_SRC = "e9bf893a98003f9f8a808444014fab1bcfbdb82a0efc5c7ca492d3ae964b5891"
PINNED = {
    "spec.yaml": (_NO_SV_SRC, "5b6e46d54c88"),
    "spec_sv.yaml": (_SV_SRC, "08e472b94cda"),
    "spec_full_vintage.yaml": (_NO_SV_SRC, "39e70ef8cf85"),
    "spec_sv_full_vintage.yaml": (_SV_SRC, "cd4a876dd00e"),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_existing_specs_render_and_hash_unchanged(name: str) -> None:
    from macrotoolkit.data import load_data
    from macrotoolkit.render import render_stan_source, stan_source_hash
    from macrotoolkit.run import compute_run_id

    spec = load_spec(str(EXAMPLE_DIR / name))
    source = render_stan_source("lw_sv.stan.j2", build_render_context(spec))
    src_hash = stan_source_hash(source)
    _, data_hash, _ = load_data(spec, base_dir=EXAMPLE_DIR)
    _, run_id = compute_run_id(spec, data_hash, src_hash, "2.36.0")
    assert (src_hash, run_id) == PINNED[name]
    # An unused `fixed` never reaches the serialized spec.
    assert "fixed" not in spec.to_estimation_yaml()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _spec(options: dict | None = None, priors: dict | None = None, **extra) -> RunSpec:
    raw = {
        "model": {"family": "lw_sv", "options": options or {}},
        "data": {
            "file": "data/us_quarterly.csv",
            "date_column": "date",
            "mapping": {"y": "lgdp100", "pi": "core_pce_ann", "r": "real_rate"},
        },
        "priors": priors or {},
    }
    raw.update(extra)
    return RunSpec.model_validate(raw)


def _render(spec: RunSpec) -> str:
    from macrotoolkit.render import render_stan_source

    return render_stan_source("lw_sv.stan.j2", build_render_context(spec))


# ---------------------------------------------------------------------------
# 2. Schema / override validation
# ---------------------------------------------------------------------------


def test_fixed_is_canonical_and_validated() -> None:
    a = _spec({"fixed": {"sigma_z": 0.114, "sigma_g": 0.137}})
    b = _spec({"fixed": {"sigma_g": 0.137, "sigma_z": 0.114}})
    assert a.to_estimation_yaml() == b.to_estimation_yaml()
    assert "fixed" in a.to_estimation_yaml()
    assert _spec({"fixed": {"sigma_g": 0.1}}).to_estimation_yaml() != _spec({"fixed": {"sigma_g": 0.2}}).to_estimation_yaml()
    for bad in ({"sigma_g": 0.0}, {"sigma_g": -1.0}, {"sigma_g": float("nan")}, {"a1": 1.0}, {"sigma_is": 1.0}):
        with pytest.raises(ValueError):
            _spec({"fixed": bad})
    with pytest.raises(ValueError, match="contradict"):
        _spec({"estimate_c": True, "fixed": {"c": 1.2}})


def test_prior_override_rules() -> None:
    with pytest.raises(ValueError, match="fixed parameter has no prior"):
        build_render_context(_spec({"fixed": {"sigma_g": 0.137}}, {"sigma_g": {"sd": 0.1}}))
    with pytest.raises(ValueError, match="c is not"):
        build_render_context(_spec({}, {"c": {"sd": 0.1}}))
    with pytest.raises(ValueError, match="fixed parameter has no prior"):
        build_render_context(_spec({"fixed": {"c": 0.8}}, {"c": {"sd": 0.1}}))
    ctx = build_render_context(_spec({"estimate_c": True}, {"c": {"sd": 0.1}}))
    assert ctx["priors"]["c"] == {"dist": "normal", "mu": 1.0, "sd": 0.1}

    ctx = build_render_context(_spec({}, {"sigma_z": {"dist": "normal", "mu": 0.114, "sd": 0.02, "lower": 0}}))
    assert ctx["priors"]["sigma_z"] == {"dist": "normal", "mu": 0.114, "sd": 0.02, "lower": 0.0}
    ctx = build_render_context(_spec({}, {"sigma_g": {"dist": "normal", "mu": 0.137, "sd": 0.03}}))
    assert ctx["priors"]["sigma_g"]["mu"] == 0.137
    for bad in (
        {"dist": "normal", "sd": 0.02},                    # mu missing
        {"dist": "normal", "mu": 0.1},                     # sd missing
        {"dist": "normal", "mu": 0.1, "sd": 0.02, "lower": 0.05},
        {"dist": "normal", "mu": 0.1, "sd": 0.0},
        {"dist": "normal", "mu": 0.1, "sd": 0.02, "upper": 1},
        {"dist": "beta", "a": 1, "b": 1},
        {"mu": 0.1, "sd": 0.02},                           # mu on a half-normal
    ):
        with pytest.raises(ValueError):
            build_render_context(_spec({}, {"sigma_z": bad}))
    # Centred priors are offered for the trend scales only.
    with pytest.raises(ValueError):
        build_render_context(_spec({}, {"sigma_is": {"dist": "normal", "mu": 1.0, "sd": 0.1}}))


def test_rendered_program_declares_the_options() -> None:
    src = _render(_spec(
        {"estimate_c": True, "fixed": {"sigma_g": 0.137, "sigma_z": 0.114}},
        {"sigma_ystar": {"dist": "normal", "mu": 0.5, "sd": 0.1}},
    ))
    data_block = src.split("\ndata {", 1)[1].split("\n}", 1)[0]
    params_block = src.split("\nparameters {", 1)[1].split("\n}", 1)[0]
    model_block = src.split("\nmodel {", 1)[1]
    assert "real<lower=0> sigma_g;" in data_block and "real<lower=0> sigma_z;" in data_block
    assert "sigma_g" not in params_block and "sigma_z" not in params_block
    assert "real<lower=0> c;" in params_block
    assert "real c = " not in src
    assert "c ~ normal(1.0, 0.25);" in model_block
    assert "sigma_ystar ~ normal(0.5, 0.1);" in model_block
    assert "sigma_g ~" not in model_block and "sigma_z ~" not in model_block

    src_c = _render(_spec({"fixed": {"c": 0.8}}))
    assert "real<lower=0> c;" in src_c.split("\ndata {", 1)[1].split("\n}", 1)[0]
    assert "real c = " not in src_c and "\n  c ~" not in src_c


# ---------------------------------------------------------------------------
# 3. Mirror gate for the new configurations
# ---------------------------------------------------------------------------

MIRROR_CONFIGS = {
    "no_sv_estimate_c": ({"sv_shocks": [], "estimate_c": True}, {}),
    "sv_estimate_c_fixed_g_z": (
        {"sv_shocks": ["is", "pc"], "estimate_c": True, "fixed": {"sigma_g": 0.137, "sigma_z": 0.114}},
        {"sigma_ystar": {"dist": "normal", "mu": 0.5, "sd": 0.1}},
    ),
    "no_sv_fixed_c_and_ystar_centred_z": (
        {"sv_shocks": [], "fixed": {"c": 0.8, "sigma_ystar": 0.4}},
        {"sigma_z": {"dist": "normal", "mu": 0.114, "sd": 0.02, "lower": 0}},
    ),
}


@pytest.mark.parametrize("label", sorted(MIRROR_CONFIGS))
def test_mirror_gate_new_configurations(label: str) -> None:
    from macrotoolkit.data import load_data
    from macrotoolkit.qc import run_mirror_check
    from macrotoolkit.render import compile_model, get_cmdstan_version

    options, priors = MIRROR_CONFIGS[label]
    spec = _spec(options, priors, qc={"mirror_points": 12, "mirror_seed": 20261204})
    df, _, _ = load_data(spec, base_dir=EXAMPLE_DIR)
    stan_data = build_stan_data(df, spec=spec)
    for name, value in options.get("fixed", {}).items():
        assert stan_data[name] == value
    model, _ = compile_model(_render(spec), get_cmdstan_version())

    if options.get("estimate_c"):
        pts = mirror_points(spec, stan_data, 12, np.random.default_rng(20261204))
        cs = [p.inits["c"] for p in pts]
        assert all(c > 0 and abs(c - 1.0) > 1e-6 for c in cs)
    record = run_mirror_check(spec, stan_data, model, MIRROR)
    assert record["passed"], record
    assert record["max_abs_diff"] < 1e-8, record


# ---------------------------------------------------------------------------
# 4. r* = c*g + z downstream at c != 1 (no MCMC)
# ---------------------------------------------------------------------------

C_TEST = 1.3


def test_g6_hd_identity_holds_at_c_not_one() -> None:
    """G6 (exact HD reconstruction, 1e-6 per period per draw) with the
    system matrices built at c = 1.3 -- the identity the former
    require_c_is_one guard in gap_pi_shock_decomposition stood in for."""
    from g1_harness import SYNTHETIC_DATA, generate_parameter_points
    from macrotoolkit.families.lw_sv import LW_STATE_META
    from macrotoolkit.results_lw import historical_decomposition_draw
    from macrotoolkit.smoother import (
        build_lw_matrices,
        build_lw_regressors,
        default_initial_state,
        simulate_smoother_draw,
    )

    y, pi, r = (np.asarray(a, dtype=np.float64) for a in (SYNTHETIC_DATA.y, SYNTHETIC_DATA.pi, SYNTHETIC_DATA.r))
    yobs, x = build_lw_regressors(y, pi, r)
    xi00, P00 = default_initial_state(float(y[4]))
    s_ystar = LW_STATE_META.slot("ystar", 0)
    rng = np.random.default_rng(20261204)
    for params in generate_parameter_points(3, seed=20261204):
        F, Q, A, Z, R = build_lw_matrices(params, c=C_TEST)
        for _ in range(2):
            sim = simulate_smoother_draw(yobs, x, F, Q, A, Z, R, xi00, P00, rng)
            hd = historical_decomposition_draw(
                F, A, Z, x, y, pi, sim.xi_draw,
                sim.eps_ystar, sim.eps_g, sim.eps_z, sim.eps_is, sim.eps_pc,
            )
            np.testing.assert_allclose(sum(hd.state_components.values()), sim.xi_draw, atol=1e-9, rtol=0)
            np.testing.assert_allclose(sum(hd.gap.values()), yobs[:, 0] - sim.xi_draw[:, s_ystar], atol=1e-6, rtol=0)
            np.testing.assert_allclose(sum(hd.pi.values()), yobs[:, 1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(sum(hd.y.values()), yobs[:, 0], atol=1e-6, rtol=0)


def test_irf_rstar_response_weights_g_by_c() -> None:
    from g1_harness import generate_parameter_points
    from macrotoolkit.results_lw import impulse_response_for_shock
    from macrotoolkit.smoother import build_lw_matrices

    params = generate_parameter_points(1, seed=20261205)[0]
    F, Q, A, Z, R = build_lw_matrices(params, c=C_TEST)
    g_resp = impulse_response_for_shock(F, A, Z, "g", 0.1, 12, c=C_TEST)
    np.testing.assert_array_equal(g_resp["rstar"], C_TEST * g_resp["g"])
    z_resp = impulse_response_for_shock(F, A, Z, "z", 0.1, 12, c=C_TEST)
    np.testing.assert_allclose(z_resp["rstar"][1:], 0.1, atol=1e-15)
    # c recovered from Z when not passed: within float rounding.
    g_resp2 = impulse_response_for_shock(F, A, Z, "g", 0.1, 12)
    np.testing.assert_allclose(g_resp2["rstar"], g_resp["rstar"], rtol=1e-12)


class _ZeroNoiseRNG:
    def standard_normal(self, size=None):
        return np.zeros(size) if size is not None else 0.0

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.full(size, loc) if size is not None else loc


_FAN_PARAMS = {
    "a1": 0.6, "a2": 0.2, "a_r": -0.1, "b_pi": 0.7, "b_y": 0.05,
    "sigma_ystar": 0.5, "sigma_g": 0.03, "sigma_z": 0.08,
    "sigma_is": 0.4, "sigma_pc": 0.8,
}


def _fan(c: float, rule: str, horizon: int = 3, xi_last=None, r_last: float = 3.0):
    from macrotoolkit.results_lw import simulate_fan_draw
    from macrotoolkit.smoother import build_lw_matrices

    F, Q, A, Z, R = build_lw_matrices(_FAN_PARAMS, c=c)
    if xi_last is None:
        xi_last = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0])  # g == 2, z == 0, y* == 0
    out = simulate_fan_draw(
        F, Q, A, Z, xi_last,
        gap_lag1=1.0, gap_lag2=0.5,
        pi_lag1=2.0, pi_lag2=1.8, pi_lag3=1.6, pi_lag4=1.4,
        rate_gap_seed=-1.0, y_hist_last4=np.zeros(4),
        r_last=r_last, forecast_r_rule=rule,
        sv_on=False, sigma_is=0.4, sigma_pc=0.8,
        h_is_last=None, h_pc_last=None, sigma_h_is=None, sigma_h_pc=None,
        horizon=horizon, rng=_ZeroNoiseRNG(), c=c,
    )
    return F, out


def test_fan_is_curve_rate_gap_uses_c_weighted_rstar() -> None:
    """Zero noise, g == 2 and z == 0 held constant, r held at 3.0 and the
    lag-2 rate gap seeded at -1.0: gap_{T+1} = 0.6*1.0 + 0.2*0.5 +
    (-0.1/2)*((3 - c*2) + (-1)). At c = 1.5: 0.7 + 0.05 = 0.75 (the
    unweighted r* = g + z would give 0.7)."""
    _, out = _fan(1.5, "last_value", horizon=1)
    assert out["gap"][0] == pytest.approx(0.75, abs=1e-12)
    assert out["rate_gap"][0] == pytest.approx(0.0, abs=1e-12)
    assert out["rstar"][0] == pytest.approx(3.0, abs=1e-12)


def test_fan_neutral_rule_and_rstar_alignment_at_c_not_one() -> None:
    xi_last = np.array([100.0, 99.9, 99.8, 2.5, 2.4, 0.3, 0.2])
    F, out = _fan(C_TEST, "neutral", horizon=3, xi_last=xi_last)
    assert np.all(out["rate_gap"] == 0.0)
    for t in range(3):
        xi_future = np.linalg.matrix_power(F, t + 2) @ xi_last
        assert out["rstar"][t] == pytest.approx(C_TEST * xi_future[3] + xi_future[5], abs=1e-12)


def test_fan_c_one_default_is_bit_identical() -> None:
    _, a = _fan(1.0, "neutral")
    from macrotoolkit.results_lw import simulate_fan_draw
    from macrotoolkit.smoother import build_lw_matrices

    F, Q, A, Z, R = build_lw_matrices(_FAN_PARAMS, c=1.0)
    b = simulate_fan_draw(
        F, Q, A, Z, np.array([0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0]),
        gap_lag1=1.0, gap_lag2=0.5,
        pi_lag1=2.0, pi_lag2=1.8, pi_lag3=1.6, pi_lag4=1.4,
        rate_gap_seed=-1.0, y_hist_last4=np.zeros(4),
        r_last=3.0, forecast_r_rule="neutral",
        sv_on=False, sigma_is=0.4, sigma_pc=0.8,
        h_is_last=None, h_pc_last=None, sigma_h_is=None, sigma_h_pc=None,
        horizon=3, rng=_ZeroNoiseRNG(),
    )
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


# ---------------------------------------------------------------------------
# 5. A tiny real run: estimate_c on, sigma_g/sigma_z fixed
# ---------------------------------------------------------------------------

FIXED_G, FIXED_Z = 0.137, 0.114


@pytest.fixture(scope="module")
def hlw_option_run(s4_lw_sv_data_csv: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    from macrotoolkit.run import run

    spec_dict = {
        "model": {"family": "lw_sv", "options": {
            "sv_shocks": [], "estimate_c": True, "fixed": {"sigma_g": FIXED_G, "sigma_z": FIXED_Z},
        }},
        "data": {
            "file": s4_lw_sv_data_csv.name,
            "date_column": "date",
            "mapping": {"y": "gdp_log100", "pi": "core_infl", "r": "real_short_rate"},
        },
        "priors": {"sigma_ystar": {"dist": "normal", "mu": 0.4, "sd": 0.2, "lower": 0}},
        "sampler": {"chains": 1, "warmup": 100, "sampling": 100, "seed": 20261204},
        "outputs": {"prior_predictive_draws": 10, "smoother_draws": {"thin": 10}},
    }
    spec_path = s4_lw_sv_data_csv.parent / "spec_hlw_options.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False))
    result = run(spec_path, runs_root=tmp_path_factory.mktemp("hlw_option_runs"))
    return result.run_dir


def test_real_run_with_estimated_c_and_fixed_scales(hlw_option_run: Path) -> None:
    import json

    from macrotoolkit import api
    from macrotoolkit.results_lw import (
        compute_fan_draws,
        compute_historical_decomposition_draws,
        compute_irf_draws,
        compute_prior_predictive_draws,
        compute_trend_cycle_draws,
        load_lw_run,
    )

    diag = json.loads((hlw_option_run / "diagnostics.json").read_text())
    assert diag["mirror_check"]["passed"] and diag["mirror_check"]["max_abs_diff"] < 1e-8

    lw_run = load_lw_run(hlw_option_run)
    post = lw_run.idata.posterior
    assert "c" in post.data_vars
    assert "sigma_g" not in post.data_vars and "sigma_z" not in post.data_vars
    c_flat = np.asarray(post["c"].values).reshape(-1)
    assert np.all(c_flat > 0) and np.std(c_flat) > 0

    tcd = compute_trend_cycle_draws(lw_run)
    c_sel = c_flat[tcd.draw_indices]
    np.testing.assert_array_equal(tcd.rstar, c_sel[:, None] * tcd.g + tcd.z)

    irf = compute_irf_draws(lw_run)
    np.testing.assert_allclose(irf.responses["g"]["rstar"], c_sel[:, None] * irf.responses["g"]["g"], rtol=0, atol=1e-15)
    # The g shock's size is the FIXED sigma_g.
    np.testing.assert_allclose(irf.responses["g"]["g"][:, 0], FIXED_G, rtol=1e-12)

    fans = compute_fan_draws(lw_run)
    assert np.all(fans.rate_gap == 0.0) and np.all(np.isfinite(fans.rstar))
    hd = compute_historical_decomposition_draws(lw_run)
    assert all(np.all(np.isfinite(v)) for v in hd.gap.values())
    pp = compute_prior_predictive_draws(lw_run)
    assert np.all(np.isfinite(pp.y))

    table = api.load_run(hlw_option_run).param_table()
    assert "c" in table.index and not table.loc["c", "fixed"]
    for name, value in (("sigma_g", FIXED_G), ("sigma_z", FIXED_Z)):
        assert table.loc[name, "fixed"]
        assert table.loc[name, "median"] == table.loc[name, "ci_lo"] == table.loc[name, "ci_hi"] == value

    from macrotoolkit.report import _render_param_table

    html = _render_param_table(lw_run)
    assert "sigma_g (fixed)" in html and "<td>c</td>" in html
