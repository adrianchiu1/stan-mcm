"""Per-run outputs for AUTHORED models (S7 M3/M4) -- a generic DECLARATION
over the results core (:mod:`macrotoolkit.results_core`), the DK
simulation smoother and the ONE generic simulate/IRF/HD engine, driven
entirely by the compiled model's :class:`StateSpaceMeta`. No recursion is
written here; the family contributes only

- how to load a run (which posterior variables: the prior table's scalar
  parameters and, per SV shock, the saved ``h_<shock>`` path -- never
  re-derived from ``nu``), and how to build one draw's ``(F, Q, A, Z, R)``
  through :meth:`CompiledModel.build_matrices`;
- the reporting mapping in NAMES: every state's head slot as its series,
  ``exp(h/2)`` volatility paths for SV shocks (h is log-VARIANCE);
- the IRF shock sizes (the draw's constant scale, or ``exp(h_ref/2)`` at
  the reference point -- the established "average h, then convert once"
  rule for ``sample_mean``); for a model with data-dependent loadings
  (S9 E4) the IRFs are conditional on the coefficient state at each of
  ``outputs.irf_dates`` (the DK-drawn state at that row, per draw) and
  the coefficient-only shocks are omitted with the reason stated;
- the historical decomposition holds the time-varying coefficients at
  the drawn path while every bar feeds its own observables back through
  them (plans/S9-plan.md decision 6), so the G6 identity is exact;
- the fan chart's noise models (SV shocks continue their log-variance
  random walks through the S6 ``StateNoise``/``MeasurementNoise``
  protocols) and the exogenous forecast rules declared in the model
  definition -- fan charts exist only when EVERY exogenous series the
  feedback map lags has a rule (:func:`fan_unavailable_reason`);
- the prior-predictive check from the run's own resolved priors.

Output objects mirror ``results_ucsv``'s shapes (per-draw ``(n_draws, T)``
arrays keyed by NAME, no banding) so the same output-module/report
plumbing consumes them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from macrotoolkit.authoring.compile import CompiledModel, compiled_for_spec
from macrotoolkit.engine import (
    ConstantExogRule,
    DataPathExogRule,
    RandomWalkLogVarianceStateNoise,
    StateLinearExogRule,
    simulate_forward,
)
from macrotoolkit.results_core import (
    DrawMatrices,
    flatten_posterior,
    hd_bar_names,
    impulse_response,
    load_run_dataframe,
    observable_bars,
    select_draw_indices,
    smoother_draws,
    state_components,
)
from specs.schema.authored import parse_slot_key
from specs.schema.base import RunSpec


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class AuthoredRun:
    """A loaded, completed authored run (the ``results_loader`` capability's
    return value). Exposes ``spec``/``dates``/``idata`` (what the generic
    report/API read) plus the compiled model and the system inputs."""

    run_dir: Path
    spec: RunSpec
    idata: object
    compiled: CompiledModel
    series: dict[str, np.ndarray]  # every observable/exogenous series, ALL trimmed rows
    yobs: np.ndarray  # (T, m)
    x: np.ndarray  # (T, k)
    xi00: np.ndarray
    P00: np.ndarray
    anchors: dict[str, float]
    dates: pd.DatetimeIndex  # the T estimation rows
    accumulators: object = None  # issue #17: the restrictions' Accumulators (None without)

    @property
    def sv_on(self) -> bool:
        return self.compiled.sv_on

    @property
    def meta(self):
        return self.compiled.meta

    @property
    def T(self) -> int:
        return int(self.yobs.shape[0])


def load_authored_run(run_dir: str | Path) -> AuthoredRun:
    import arviz as az

    from macrotoolkit.run import load_run_spec

    run_dir = Path(run_dir)
    for name in ("spec.yaml", "draws.nc"):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"{run_dir / name} not found -- {run_dir} does not look like a completed run directory.")
    spec = load_run_spec(run_dir)
    if spec.model.family != "authored":
        raise ValueError(f"load_authored_run only supports model.family 'authored'; run {run_dir} has family {spec.model.family!r}.")
    compiled = compiled_for_spec(spec)
    df = load_run_dataframe(run_dir, spec)
    series = compiled.series_arrays(df)
    yobs, x = compiled.regressors(series)
    xi00, P00 = compiled.initial_state(series)
    L = compiled.lag_depth
    return AuthoredRun(
        run_dir=run_dir,
        spec=spec,
        idata=az.from_netcdf(str(run_dir / "draws.nc")),
        compiled=compiled,
        series=series,
        yobs=yobs,
        x=x,
        xi00=xi00,
        P00=P00,
        anchors=compiled.anchors(series),
        dates=pd.DatetimeIndex(df["date"].to_numpy()[L:]),
        accumulators=compiled.accumulators(df),
    )


def posterior_variable_names(compiled: CompiledModel) -> list[str]:
    return list(compiled.param_names) + [f"h_{s}" for s in compiled.sv_shocks]


def _flatten(run: AuthoredRun) -> dict[str, np.ndarray]:
    return flatten_posterior(run.idata, posterior_variable_names(run.compiled), run.run_dir)


def matrices_for_draw(compiled: CompiledModel, flat: Mapping[str, np.ndarray], i: int, T: int) -> DrawMatrices:
    """One draw's ``(F, Q, A, Z, R)`` from its OWN saved scalar parameters
    and ``h_<shock>`` paths."""
    params = {name: float(flat[name][i]) for name in compiled.param_names}
    h = {s: np.asarray(flat[f"h_{s}"][i], dtype=np.float64) for s in compiled.sv_shocks}
    F, Q, A, Z, R = compiled.build_F(params), compiled.build_Q(params, h or None, T), compiled.build_A(params), compiled.build_Z(params), compiled.build_R(params, h or None, T)
    extras: dict[str, Any] = dict(params)
    for s in compiled.sv_shocks:  # issue #22: the walk's sd under either parameterization
        extras[f"sigma_h_{s}"] = compiled.sigma_h_value(s, params)
    for s, path in h.items():
        extras[f"h_{s}"] = path
    # S9 E4: ``Z`` is the constant part; the KF's Z_t path is built by the
    # smoother loop from ``loadings`` and the real regressors.
    return DrawMatrices(F=F, Q=Q, A=A, Z=Z, R=R, extras=extras, M=compiled.build_M(params), loadings=compiled.build_loadings(params))


def _draw_loop(run: AuthoredRun, seed: int | None):
    flat = _flatten(run)
    n_total = next(iter(flat.values())).shape[0]
    idx = select_draw_indices(n_total, run.spec.outputs.smoother_draws)
    rng = np.random.default_rng(seed if seed is not None else run.spec.sampler.seed)
    it = smoother_draws(run.yobs, run.x, run.xi00, run.P00, run.meta, flat, idx,
                        lambda f, i: matrices_for_draw(run.compiled, f, i, run.T), rng,
                        accumulators=run.accumulators)
    return flat, idx, rng, it


def state_series_names(compiled: CompiledModel) -> list[str]:
    return list(compiled.structure.state_names)


def _head_slot(compiled: CompiledModel, name: str) -> int:
    return compiled.structure.head_slot(name)


def state_label(compiled: CompiledModel, name: str) -> str:
    """``g`` carried lagged reads ``g[-1]`` -- the figure stamps the offset."""
    d = compiled.structure.head_offset[name]
    return name if d == 0 else f"{name}[-{d}]"


# ---------------------------------------------------------------------------
# State paths (the trend-cycle analogue)
# ---------------------------------------------------------------------------


@dataclass
class StateDraws:
    """``states[name]`` is ``(n_draws, T)`` for every state's head slot;
    ``vol[shock]`` = ``exp(h/2)`` (the shock STANDARD DEVIATION) for SV
    shocks; ``observables[name]`` the data (T,)."""

    draw_indices: np.ndarray
    dates: pd.DatetimeIndex
    observables: dict[str, np.ndarray]
    states: dict[str, np.ndarray]
    vol: dict[str, np.ndarray]
    labels: dict[str, str]


def compute_state_draws(run: AuthoredRun, *, seed: int | None = None) -> StateDraws:
    c = run.compiled
    _, idx, _, it = _draw_loop(run, seed)
    n, T = len(idx), run.T
    states = {name: np.empty((n, T)) for name in state_series_names(c)}
    vol = {s: np.empty((n, T)) for s in c.sv_shocks}
    slots = {name: _head_slot(c, name) for name in states}
    for j, (_, dm, sim) in enumerate(it):
        for name, slot in slots.items():
            states[name][j] = sim.xi_draw[:, slot]
        for s in c.sv_shocks:
            vol[s][j] = np.exp(dm.extras[f"h_{s}"] / 2.0)  # h is log-VARIANCE
    observables = {name: run.yobs[:, i].copy() for i, name in enumerate(c.meta.obs_names)}
    return StateDraws(draw_indices=idx, dates=run.dates, observables=observables, states=states, vol=vol,
                      labels={name: state_label(c, name) for name in states})


# ---------------------------------------------------------------------------
# Filtered (one-sided) states without the pseudo-observations (issue #20)
# ---------------------------------------------------------------------------


@dataclass
class FilteredStateDraws:
    """Per posterior draw, the FILTERED (one-sided) state moments and one
    draw from them, every state at its carried (head) slot: ``mean[name]``
    and ``sd[name]`` are ``(n_draws, T)`` -- E[xi_t | y_1..t] and its sd at
    that draw's own matrices -- and ``states[name]`` one draw per period
    from the joint N(mean_t, P_t|t) over all head slots (independent across
    periods, as HLW-SV-V3a's recipe draws them). The restrictions'
    pseudo-observations are NOT conditioned on. ``start_at_smoothed`` names
    the states whose every slot started at the draw's smoothed pre-sample
    value with variance 0."""

    draw_indices: np.ndarray
    dates: pd.DatetimeIndex
    states: dict[str, np.ndarray]
    mean: dict[str, np.ndarray]
    sd: dict[str, np.ndarray]
    start_at_smoothed: tuple[str, ...]
    labels: dict[str, str]


#: Added to the filtered covariance block before its Cholesky factor (as
#: HLW-SV-V3a's recipe does), so a period whose block is singular (a state
#: known exactly) still draws.
FILTERED_DRAW_JITTER = 1e-12


def filtered_initial_state(compiled: CompiledModel, xi00: np.ndarray, P00: np.ndarray, xi_draw: np.ndarray,
                           start_at_smoothed: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """``(xi00, P00)`` with every slot of each state in ``start_at_smoothed``
    set to the draw's smoothed PRE-SAMPLE value -- its first lag slot at the
    first period, ``xi_draw[0, (name, -1)]`` -- and its rows and columns of
    P00 zeroed (HLW-SV-V3a's filtered recipe for z)."""
    labels = list(compiled.meta.state_labels)
    xi0, P0 = np.array(xi00, dtype=np.float64), np.array(P00, dtype=np.float64)
    for name in start_at_smoothed:
        if name not in compiled.structure.state_names:
            raise ValueError(f"start_at_smoothed: {name!r} is not a state of {compiled.name!r} ({list(compiled.structure.state_names)}).")
        if compiled.structure.head_offset[name] != 0:
            # #20 review S1: for a state carried lagged the "pre-sample value"
            # is not defined by V3a's recipe (which starts z, carried at
            # head 0); refused rather than guessed.
            raise ValueError(
                f"start_at_smoothed: state {name!r} is carried lagged (its head slot is "
                f"{name}[-{compiled.structure.head_offset[name]}]); only a state carried at its current value can "
                f"start at its smoothed pre-sample value."
            )
        lag = (name, -1)
        if lag not in labels:
            raise ValueError(
                f"start_at_smoothed: state {name!r} carries no lag slot {lag[0]}[{lag[1]}], so its pre-sample "
                f"value is not in the smoothed path."
            )
        value = float(xi_draw[0, labels.index(lag)])
        slots = [i for i, (nm, _) in enumerate(labels) if nm == name]
        xi0[slots] = value
        P0[slots, :] = 0.0
        P0[:, slots] = 0.0
    return xi0, P0


def draw_from_filtered(xi_filt: np.ndarray, P_filt: np.ndarray, slots: Sequence[int], rng: np.random.Generator,
                       *, where: str = "") -> np.ndarray:
    """One draw per period of the ``slots`` block from N(xi_t|t, P_t|t)
    (symmetrized, plus :data:`FILTERED_DRAW_JITTER`); ``(T, len(slots))``.
    A block that is not positive definite even with the jitter is an error
    naming the period (#20 review S2), never a silent fallback."""
    ix = np.asarray(slots, dtype=np.int64)
    T, k = xi_filt.shape[0], ix.size
    out = np.empty((T, k))
    for t in range(T):
        C = P_filt[t][np.ix_(ix, ix)]
        C = 0.5 * (C + C.T) + FILTERED_DRAW_JITTER * np.eye(k)
        try:
            chol = np.linalg.cholesky(C)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"filtered state draw{where}: the filtered covariance block at period {t} is not positive definite "
                f"(smallest eigenvalue {np.linalg.eigvalsh(C).min():.3e}, jitter {FILTERED_DRAW_JITTER:g})."
            ) from exc
        out[t] = xi_filt[t, ix] + chol @ rng.standard_normal(k)
    return out


def filtered_moments_for_draw(compiled: CompiledModel, yobs: np.ndarray, x: np.ndarray, dm: DrawMatrices,
                              xi00: np.ndarray, P00: np.ndarray, xi_draw: np.ndarray,
                              start_at_smoothed: Sequence[str]) -> dict:
    """One posterior draw's :func:`~macrotoolkit.smoother.kalman_filter` on
    the STRUCTURAL system (no restriction pseudo-observations), at the
    draw's own matrices -- the Z_t path built from the regressors when the
    model has data loadings, as :func:`smoother_draws` builds it -- from the
    :func:`filtered_initial_state` recipe."""
    from macrotoolkit.smoother import kalman_filter

    xi0, P0 = filtered_initial_state(compiled, xi00, P00, xi_draw, start_at_smoothed)
    Z = dm.Z if dm.loadings is None else dm.loadings.path(np.asarray(x, dtype=np.float64))
    return kalman_filter(yobs, x, dm.F, dm.Q, dm.A, Z, dm.R, xi0, P0)


def compute_filtered_state_draws(run: AuthoredRun, *, start_at_smoothed: Sequence[str] = (),
                                 seed: int | None = None) -> FilteredStateDraws:
    """Issue #20: the filtered states per kept posterior draw, conditioned on
    the real observations only (a restriction's pseudo-observation is a
    prior device, not data, so it is dropped), at the draw's own matrices
    and volatility paths. The smoothed draw that supplies the
    ``start_at_smoothed`` values is the one :func:`compute_state_draws`
    returns for the same ``seed`` (it is conditioned on the restrictions);
    the filtered draws use an independent stream."""
    c = run.compiled
    _, idx, rng, it = _draw_loop(run, seed)
    base = int(seed if seed is not None else run.spec.sampler.seed)
    fil_rng = np.random.default_rng([base & 0xFFFFFFFF, 20])  # review S3: any int seed
    names = state_series_names(c)
    slots = [_head_slot(c, name) for name in names]
    n, T = len(idx), run.T
    states = {name: np.empty((n, T)) for name in names}
    mean = {name: np.empty((n, T)) for name in names}
    sd = {name: np.empty((n, T)) for name in names}
    for j, (i, dm, sim) in enumerate(it):
        kf = filtered_moments_for_draw(c, run.yobs, run.x, dm, run.xi00, run.P00, sim.xi_draw, start_at_smoothed)
        drawn = draw_from_filtered(kf["xi_filt"], kf["P_filt"], slots, fil_rng, where=f" (posterior draw {i})")
        var = np.diagonal(kf["P_filt"], axis1=1, axis2=2)
        for k, (name, slot) in enumerate(zip(names, slots)):
            states[name][j] = drawn[:, k]
            mean[name][j] = kf["xi_filt"][:, slot]
            sd[name][j] = np.sqrt(np.maximum(var[:, slot], 0.0))
    return FilteredStateDraws(draw_indices=idx, dates=run.dates, states=states, mean=mean, sd=sd,
                              start_at_smoothed=tuple(start_at_smoothed),
                              labels={name: state_label(c, name) for name in names})


# ---------------------------------------------------------------------------
# Historical decomposition -- the G6 identity per observable
# ---------------------------------------------------------------------------


@dataclass
class HDDraws:
    """``obs[name][bar]`` is ``(n_draws, T)`` and sums over bars to the
    observed series per period per draw (G6); ``states[name][bar]`` the
    state components (init + each state shock) summing to the drawn path."""

    draw_indices: np.ndarray
    dates: pd.DatetimeIndex
    bars: tuple[str, ...]
    obs: dict[str, dict[str, np.ndarray]]
    states: dict[str, dict[str, np.ndarray]]


def init_obs_seeds(run_or_compiled, series: Mapping[str, np.ndarray]) -> dict[str, dict[int, float]]:
    """The REAL pre-sample observable values feeding the ``init`` bar's
    feedback registers: lag k of observable ``o`` is row ``L - k``."""
    c = run_or_compiled.compiled if isinstance(run_or_compiled, AuthoredRun) else run_or_compiled
    L = c.lag_depth
    seeds: dict[str, dict[int, float]] = {}
    for o in c.meta.obs_names:
        depth = c.meta.obs_lag_depth(o)
        if depth:
            seeds[o] = {k: float(series[o][L - k]) for k in range(1, depth + 1)}
    return seeds


def historical_decomposition_draw(compiled: CompiledModel, dm: DrawMatrices, xi_draw, state_shocks, meas_shocks, x, seeds):
    comps = state_components(dm.F, compiled.meta, xi_draw, state_shocks)
    bars = observable_bars(dm.A, dm.Z, compiled.meta, comps, meas_shocks, x, seeds, M=dm.M, loadings=dm.loadings, coef_path=xi_draw)
    return comps, bars


def compute_historical_decomposition_draws(run: AuthoredRun, *, seed: int | None = None) -> HDDraws:
    c = run.compiled
    meta = c.meta
    _, idx, _, it = _draw_loop(run, seed)
    n, T = len(idx), run.T
    bar_names = hd_bar_names(meta)
    obs = {o: {b: np.empty((n, T)) for b in bar_names} for o in meta.obs_names}
    state_bars = ("init", *meta.state_shocks)
    states = {s: {b: np.empty((n, T)) for b in state_bars} for s in state_series_names(c)}
    seeds = init_obs_seeds(run, run.series)
    for j, (_, dm, sim) in enumerate(it):
        comps, bars = historical_decomposition_draw(c, dm, sim.xi_draw, sim.state_shocks, sim.meas_shocks, run.x, seeds)
        for i, o in enumerate(meta.obs_names):
            for b in bar_names:
                obs[o][b][j] = bars[b][:, i]
        for s in states:
            slot = _head_slot(c, s)
            for b in state_bars:
                states[s][b][j] = comps[b][:, slot]
    return HDDraws(draw_indices=idx, dates=run.dates, bars=bar_names, obs=obs, states=states)


# ---------------------------------------------------------------------------
# IRFs
# ---------------------------------------------------------------------------


@dataclass
class IRFDraws:
    draw_indices: np.ndarray
    horizon: int
    shocks: tuple[str, ...]
    targets: tuple[str, ...]  # observables then states
    responses: dict[str, dict[str, np.ndarray]]  # shock -> target -> (n_draws, H); the LAST reference date's for a dated IRF
    #: S9 E4: for a model with data-dependent loadings, the reference dates
    #: (ISO) the responses condition on, ``by_date[date][shock][target]``
    #: per date, and the shocks omitted (coefficient-only) with the reason.
    reference_dates: tuple[str, ...] = ()
    by_date: dict[str, dict[str, dict[str, np.ndarray]]] | None = None
    omitted_shocks: tuple[str, ...] = ()
    omitted_reason: str | None = None


def irf_shock_size(compiled: CompiledModel, shock: str, dm: DrawMatrices, irf_vol_reference: str) -> float:
    """One-sd shock: the draw's constant scale, or ``exp(h_ref/2)`` with
    ``h_ref`` = h[-1] (end_of_sample) or mean(h) (sample_mean)."""
    if shock not in compiled.sv_shocks:
        return float(dm.extras[compiled.structure.shock_scale_param[shock]])
    h = dm.extras[f"h_{shock}"]
    if irf_vol_reference == "end_of_sample":
        h_ref = float(h[-1])
    elif irf_vol_reference == "sample_mean":
        h_ref = float(np.mean(h))
    else:
        raise ValueError(f"outputs.irf_vol_reference must be 'end_of_sample' or 'sample_mean'; got {irf_vol_reference!r}.")
    return float(np.exp(h_ref / 2.0))


def irf_reference_rows(run: AuthoredRun) -> list[int]:
    """The estimation-row indices of ``outputs.irf_dates`` (the last row
    when none are given); a date outside the estimation rows is an error
    naming the sample."""
    dates = run.spec.outputs.irf_dates
    if not dates:
        return [run.T - 1]
    rows = []
    for d in dates:
        ts = pd.Timestamp(d)
        hits = np.flatnonzero(run.dates == ts)
        if len(hits) != 1:
            raise ValueError(
                f"outputs.irf_dates entry {d!r} is not an estimation row of run {run.run_dir.name} "
                f"({run.dates[0].date()} .. {run.dates[-1].date()}, {run.T} rows)."
            )
        rows.append(int(hits[0]))
    return rows


def compute_irf_draws(run: AuthoredRun, *, seed: int | None = None) -> IRFDraws:
    c = run.compiled
    meta = c.meta
    H = run.spec.outputs.irf_horizon
    vol_ref = run.spec.outputs.irf_vol_reference
    targets = tuple(meta.obs_names) + tuple(state_series_names(c))
    if not meta.has_data_loadings:
        flat = _flatten(run)
        n_total = next(iter(flat.values())).shape[0]
        idx = select_draw_indices(n_total, run.spec.outputs.smoother_draws)
        shocks = tuple(meta.state_shocks) + tuple(meta.measurement_shocks)
        responses = {s: {t: np.empty((len(idx), H)) for t in targets} for s in shocks}
        for j, i in enumerate(idx):
            dm = matrices_for_draw(c, flat, int(i), run.T)
            for s in shocks:
                comp, obs = impulse_response(dm.F, dm.A, dm.Z, meta, s, irf_shock_size(c, s, dm, vol_ref), H, M=dm.M)
                for oi, o in enumerate(meta.obs_names):
                    responses[s][o][j] = obs[:, oi]
                for st in state_series_names(c):
                    responses[s][st][j] = comp[:, _head_slot(c, st)]
        return IRFDraws(draw_indices=idx, horizon=H, shocks=shocks, targets=targets, responses=responses)
    # S9 E4: conditional on the DK-drawn coefficient state at each reference
    # date; the coefficient-only shocks have no response from rest.
    rows = irf_reference_rows(run)
    labels = tuple(str(run.dates[r].date()) for r in rows)
    shocks = tuple(meta.additive_state_shocks()) + tuple(meta.measurement_shocks)
    _, idx, _, it = _draw_loop(run, seed)
    by_date = {lab: {s: {t: np.empty((len(idx), H)) for t in targets} for s in shocks} for lab in labels}
    for j, (_, dm, sim) in enumerate(it):
        for r, lab in zip(rows, labels):
            for s in shocks:
                comp, obs = impulse_response(dm.F, dm.A, dm.Z, meta, s, irf_shock_size(c, s, dm, vol_ref), H, M=dm.M,
                                             loadings=dm.loadings, coef_state=sim.xi_draw[r])
                for oi, o in enumerate(meta.obs_names):
                    by_date[lab][s][o][j] = obs[:, oi]
                for st in state_series_names(c):
                    by_date[lab][s][st][j] = comp[:, _head_slot(c, st)]
    omitted = tuple(meta.coefficient_shocks)
    reason = (
        f"shocks {list(omitted)} move only time-varying coefficients (their loaded states enter the observables "
        f"through the data-dependent loadings); a coefficient deviation from rest multiplies a zero regressor path, "
        f"so they have no impulse response from rest and are omitted."
    ) if omitted else None
    return IRFDraws(draw_indices=idx, horizon=H, shocks=shocks, targets=targets, responses=by_date[labels[-1]],
                    reference_dates=labels, by_date=by_date, omitted_shocks=omitted, omitted_reason=reason)


@dataclass
class FEVDDraws:
    """``shares[target][shock]`` is ``(n_draws, H)``: shock ``shock``'s
    share of ``target``'s h-step forecast-error variance (S8 WP2, from
    the structural IRFs at one-sd sizes -- under a recursive ordering the
    Cholesky FEVD)."""

    draw_indices: np.ndarray
    horizon: int
    shocks: tuple[str, ...]
    targets: tuple[str, ...]
    shares: dict[str, dict[str, np.ndarray]]


def compute_fevd_draws(run: AuthoredRun, irf: IRFDraws | None = None) -> FEVDDraws:
    from macrotoolkit.results_core import fevd

    irf = compute_irf_draws(run) if irf is None else irf
    n = len(irf.draw_indices)
    shares = {t: {s: np.empty((n, irf.horizon)) for s in irf.shocks} for t in irf.targets}
    for t in irf.targets:
        for j in range(n):
            out = fevd({s: irf.responses[s][t][j] for s in irf.shocks})
            for s in irf.shocks:
                shares[t][s][j] = out[s]
    return FEVDDraws(draw_indices=irf.draw_indices, horizon=irf.horizon, shocks=irf.shocks, targets=irf.targets, shares=shares)


# ---------------------------------------------------------------------------
# Fan charts (only with a forecast rule for every lagged exogenous series)
# ---------------------------------------------------------------------------


class MixedMeasurementNoise:
    """Per-SHOCK measurement draws (index = position in
    ``meta.measurement_shocks``; the engine maps shocks to rows through
    the loading matrix, S8 E5): SV shocks continue their log-variance
    random walk (all h innovations first in shock order, then all eps
    draws in shock order -- ``RandomWalkLogVarianceNoise``'s RNG order),
    constant shocks draw at a fixed sd. h is log-VARIANCE (sd = exp(h/2))."""

    def __init__(self, sds: Mapping[int, float], h_last: Mapping[int, float], sigma_h: Mapping[int, float], m: int) -> None:
        self._m = m
        self._sds = dict(sds)
        self._h = dict(h_last)
        self._sigma_h = dict(sigma_h)

    def step(self, rng: np.random.Generator) -> np.ndarray:
        for j in sorted(self._h):
            self._h[j] = self._h[j] + self._sigma_h[j] * rng.standard_normal()
        eps = np.empty(self._m)
        for j in range(self._m):
            # sd = sqrt(exp(h)) exactly as RandomWalkLogVarianceNoise writes it
            # (h is log-VARIANCE); a constant shock draws at its fixed sd.
            sd = float(np.sqrt(np.exp(self._h[j]))) if j in self._h else self._sds[j]
            eps[j] = rng.normal(0.0, sd)
        return eps


def hd_unavailable_reason(compiled: CompiledModel) -> str | None:
    """``None`` unless the model declares observables that may be missing
    (E7): the historical decomposition reconstructs every observable per
    period from the bars, and a missing cell has no value to reconstruct
    and no identified measurement shock, so the module is omitted."""
    if compiled.options.missing:
        return (
            f"the historical decomposition reconstructs every observable in every period, but "
            f"{list(compiled.options.missing)} may be missing (model.options.missing): a missing cell has no value to "
            f"decompose and no identified measurement shock."
        )
    return None


def fan_unavailable_reason(compiled: CompiledModel) -> str | None:
    """``None`` when every exogenous series the feedback map references
    has a declared forecast rule; else the reason the fan chart is
    omitted."""
    missing = [e for e in compiled.meta.exog_names if compiled.meta.exog_is_referenced(e) and e not in compiled.options.forecast_rules]
    if missing:
        return (
            f"fan charts need a forecast rule for every exogenous series entering the model; none declared for "
            f"{missing} (add model.options.forecast_rules[<series>] = {{rule: last_value | constant | state_linear}})."
        )
    return None


def _noise_models(compiled: CompiledModel, dm: DrawMatrices, h_last: Mapping[str, float] | None = None):
    """The forward-simulation noise models for one draw: SV shocks continue
    from the draw's terminal h (or the supplied ``h_last``), constant
    shocks at the draw's scale."""
    meta = compiled.meta
    st = compiled.structure

    def h_of(s: str) -> float:
        return float(h_last[s]) if h_last is not None else float(dm.extras[f"h_{s}"][-1])

    sv_state = {s: h_of(s) for s in meta.state_shocks if s in compiled.sv_shocks}
    sigma_h_state = {s: float(dm.extras[f"sigma_h_{s}"]) for s in sv_state}
    const_state = {s: float(dm.extras[st.shock_scale_param[s]]) for s in meta.state_shocks if s not in compiled.sv_shocks}
    state_noise = RandomWalkLogVarianceStateNoise(meta, sv_state, sigma_h_state, const_state)
    sds, hl, sh = {}, {}, {}
    for j, s in enumerate(meta.measurement_shocks):
        if s in compiled.sv_shocks:
            hl[j] = h_of(s)
            sh[j] = float(dm.extras[f"sigma_h_{s}"])
        else:
            sds[j] = float(dm.extras[st.shock_scale_param[s]])
    meas_noise = MixedMeasurementNoise(sds, hl, sh, meta.n_meas_shocks)
    return state_noise, meas_noise


def exog_rules_for(compiled: CompiledModel, series: Mapping[str, np.ndarray], t_last: int):
    """The engine's rule objects per referenced exogenous series from the
    model's ``forecast_rules``; ``last_value`` holds the series at row
    ``t_last`` (the last trimmed row)."""
    rules = {}
    for e in compiled.meta.exog_names:
        if not compiled.meta.exog_is_referenced(e):
            continue
        decl = compiled.options.forecast_rules[e]
        if decl.rule == "last_value":
            rules[e] = ConstantExogRule(float(series[e][t_last]))
        elif decl.rule == "constant":
            rules[e] = ConstantExogRule(float(decl.value))
        else:
            rules[e] = StateLinearExogRule(compiled.meta, {parse_slot_key(k): float(v) for k, v in decl.terms.items()})
    return rules


def _terminal_seeds(compiled: CompiledModel, series: Mapping[str, np.ndarray]):
    """Registers seeded from the run's own last rows, with the engine's
    natural lag semantics relative to the FIRST forecast period (row
    ``n_rows``): lag k of any series is row ``n_rows - k``. Observables
    seed lags 1..depth; exogenous series seed lags 2..depth only -- the
    lag-1 value is always the forecast rule's resolution inside the loop
    (the S4 timing lesson, structural in ``simulate_forward``) -- except
    a series referenced at lag 0 (S8 E2), whose rule resolves the CURRENT
    value and whose register is seeded at lags 1..depth."""
    meta = compiled.meta
    n_rows = len(next(iter(series.values())))
    obs_seeds = {o: {k: float(series[o][n_rows - k]) for k in range(1, meta.obs_lag_depth(o) + 1)} for o in meta.obs_names if meta.obs_lag_depth(o)}
    exog_seeds = {}
    for e in meta.exog_names:
        depth = meta.exog_lag_depth(e)
        lo = 1 if meta.exog_contemporaneous(e) else 2
        if depth >= lo:
            exog_seeds[e] = {k: float(series[e][n_rows - k]) for k in range(lo, depth + 1)}
    return obs_seeds, exog_seeds


def presample_exog_seeds(compiled: CompiledModel, series: Mapping[str, np.ndarray]) -> dict[str, dict[int, float]]:
    """Exogenous register seeds for an IN-SAMPLE simulation starting at
    the first estimation row ``L``: lag k is row ``L - k``, over lags
    2..depth (1..depth for a series referenced at lag 0)."""
    meta = compiled.meta
    L = compiled.lag_depth
    out: dict[str, dict[int, float]] = {}
    for e in meta.exog_names:
        depth = meta.exog_lag_depth(e)
        lo = 1 if meta.exog_contemporaneous(e) else 2
        if depth >= lo:
            out[e] = {k: float(series[e][L - k]) for k in range(lo, depth + 1)}
    return out


def data_path_rules(compiled: CompiledModel, series: Mapping[str, np.ndarray], T: int) -> dict[str, DataPathExogRule]:
    """``DataPathExogRule`` per referenced exogenous series for an
    in-sample simulation of ``T`` steps from row ``L``: the rule supplies
    the lag-1 value (rows ``L-1 ..``), or the current value (rows
    ``L ..``) for a series referenced at lag 0 (S8 E2)."""
    L = compiled.lag_depth
    out = {}
    for e in compiled.meta.exog_names:
        if not compiled.meta.exog_is_referenced(e):
            continue
        start = L if compiled.meta.exog_contemporaneous(e) else L - 1
        out[e] = DataPathExogRule(series[e][start : start + T])
    return out


@dataclass
class FanDraws:
    draw_indices: np.ndarray
    horizon: int
    obs: dict[str, np.ndarray]  # (n_draws, H)
    states: dict[str, np.ndarray]


def compute_fan_draws(run: AuthoredRun, *, seed: int | None = None) -> FanDraws:
    c = run.compiled
    reason = fan_unavailable_reason(c)
    if reason is not None:
        raise ValueError(reason)
    meta = c.meta
    _, idx, rng, it = _draw_loop(run, seed)
    H = run.spec.outputs.horizon
    n = len(idx)
    obs = {o: np.empty((n, H)) for o in meta.obs_names}
    states = {s: np.empty((n, H)) for s in state_series_names(c)}
    obs_seeds, exog_seeds = _terminal_seeds(c, run.series)
    n_rows = len(next(iter(run.series.values())))
    for j, (_, dm, sim) in enumerate(it):
        state_noise, meas_noise = _noise_models(c, dm)
        # The engine's Q argument is only consulted when no state_noise is
        # given; every authored simulation supplies one (SV continuation +
        # constant shocks by name), so a placeholder is passed explicitly.
        Q_const = dm.Q if dm.Q.ndim == 2 else dm.Q[-1]
        out = simulate_forward(dm.F, Q_const, dm.A, dm.Z, meta, sim.xi_draw[-1], obs_seeds, exog_seeds,
                               exog_rules_for(c, run.series, n_rows - 1), meas_noise, H, rng, state_noise=state_noise, meas_loading=dm.M,
                               loadings=dm.loadings)
        for oi, o in enumerate(meta.obs_names):
            obs[o][j] = out["obs"][:, oi]
        for s in states:
            states[s][j] = out["states"][:H, _head_slot(c, s)]
    return FanDraws(draw_indices=idx, horizon=H, obs=obs, states=states)


# ---------------------------------------------------------------------------
# Prior-predictive check
# ---------------------------------------------------------------------------


@dataclass
class PriorPredictiveDraws:
    n_draws: int
    dates: pd.DatetimeIndex
    obs: dict[str, np.ndarray]  # (n_draws, T)
    obs_actual: dict[str, np.ndarray]


def compute_prior_predictive_draws(run: AuthoredRun, *, seed: int | None = None) -> PriorPredictiveDraws:
    """Observable paths from the run's own RESOLVED priors through the
    same matrices/engine the run used: parameters via the prior sampler
    (h_0 at the data anchors), ``xi_0 ~ N(xi00, P00)``, SV random walks
    from h_0 through the noise models, exogenous series at their REAL
    in-sample values (``DataPathExogRule``) with the pre-sample rows
    seeding the registers."""
    from macrotoolkit.smoother import _psd_sqrt

    c = run.compiled
    meta = c.meta
    L = c.lag_depth
    T = run.T
    n_draws = run.spec.outputs.prior_predictive_draws
    priors = c.resolve_priors(run.spec.priors)
    sqrt_P00 = _psd_sqrt(run.P00)
    rng = np.random.default_rng(seed if seed is not None else run.spec.sampler.seed)
    obs = {o: np.empty((n_draws, T)) for o in meta.obs_names}
    obs_seeds = {o: {k: float(run.series[o][L - k]) for k in range(1, meta.obs_lag_depth(o) + 1)} for o in meta.obs_names if meta.obs_lag_depth(o)}
    exog_seeds = presample_exog_seeds(c, run.series)
    for j in range(n_draws):
        params = c.sample_prior_params(priors, rng, run.anchors)
        h0 = {s: params[f"h0_{s}"] for s in c.sv_shocks}
        dm_params = {**params, **{f"h_{s}": np.array([h0[s]]) for s in c.sv_shocks}}
        hh = {s: np.array([h0[s]]) for s in c.sv_shocks} or None
        F, Q, A, Z, R = c.build_F(params), c.build_Q(params, hh, 1), c.build_A(params), c.build_Z(params), c.build_R(params, hh, 1)
        dm = DrawMatrices(F=F, Q=Q if Q.ndim == 2 else Q[0], A=A, Z=Z, R=R if R.ndim == 2 else R[0], extras=dm_params, M=c.build_M(params),
                          loadings=c.build_loadings(params))
        state_noise, meas_noise = _noise_models(c, dm, h_last=h0)
        rules = data_path_rules(c, run.series, T)
        xi_init = run.xi00 + sqrt_P00 @ rng.standard_normal(len(run.xi00))
        out = simulate_forward(F, dm.Q, A, Z, meta, xi_init, obs_seeds, exog_seeds, rules, meas_noise, T, rng, state_noise=state_noise, meas_loading=dm.M,
                               loadings=dm.loadings)
        for oi, o in enumerate(meta.obs_names):
            obs[o][j] = out["obs"][:, oi]
    actual = {o: run.yobs[:, i].copy() for i, o in enumerate(meta.obs_names)}
    return PriorPredictiveDraws(n_draws=n_draws, dates=run.dates, obs=obs, obs_actual=actual)


# ---------------------------------------------------------------------------
# The G6 identity at a PRIOR point (the fast validation tier's gate)
# ---------------------------------------------------------------------------


def hd_reconstruction_error(spec: RunSpec, df, draw_index: int, *, seed_base: int = 20260923, max_attempts: int = 200) -> tuple[float, float]:
    """G6's shape at a STATIONARY prior point (``CompiledModel.is_stationary``,
    the S6 lesson): one simulation-smoother draw on the real data ->
    generic bars -> ``(max |sum of bars - observable| over observables and
    periods, the largest bar magnitude)``. The scale lets the gate judge
    a draw whose time-varying coefficients (S9) wander explosive along
    the sample -- the bars then cancel at 1e9 and the identity is a
    float64 measurement (``validation.suite.hd_identity_gate``)."""
    from macrotoolkit.smoother import simulate_smoother_draw, sv_rw_noncentered

    c = compiled_for_spec(spec)
    series = c.series_arrays(df)
    yobs, x = c.regressors(series)
    xi00, P00 = c.initial_state(series)
    anchors = c.anchors(series)
    priors = c.resolve_priors(spec.priors)
    T = yobs.shape[0]
    rng = np.random.default_rng(seed_base + draw_index)
    for _ in range(max_attempts):
        params = c.sample_prior_params(priors, rng, anchors)
        if c.is_stationary(params, xi_ref=xi00):
            break
    else:
        raise RuntimeError(f"No stationary prior draw in {max_attempts} attempts for authored model {c.name!r}.")
    h = {s: sv_rw_noncentered(params[f"h0_{s}"], params[f"sigma_h_{s}"], rng.standard_normal(T)) for s in c.sv_shocks}
    F, Q, A, Z, R = c.build_matrices(params, h=h or None, T=T, x=x)  # Z is the Z_t path with data loadings (S9)
    M = c.build_M(params)
    loadings = c.build_loadings(params)
    sim = simulate_smoother_draw(yobs, x, F, Q, A, Z, R, xi00, P00, rng, meta=c.meta, M=M, accumulators=c.accumulators(df))
    comps = state_components(F, c.meta, sim.xi_draw, sim.state_shocks)
    Z0 = Z if loadings is None else loadings.Z0
    bars = observable_bars(A, Z0, c.meta, comps, sim.meas_shocks, x, init_obs_seeds(c, series), M=M, loadings=loadings, coef_path=sim.xi_draw)
    total = sum(bars.values())
    scale = max(float(np.max(np.abs(b))) for b in bars.values())
    return float(np.max(np.abs(total - yobs))), scale
