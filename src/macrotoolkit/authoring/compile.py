"""The numpy side of authored-model compilation (S7 M1): from the
validated options (whose ``structure`` already holds the layout and the
SYMBOLIC matrices, ``specs/schema/authored_structure.py``) to the numeric
declaration surface a hand-written family provides:

- :attr:`CompiledModel.meta` -- the family's :class:`StateSpaceMeta`
  (named slots with time offsets, shock loadings, feedback map);
- :meth:`CompiledModel.build_matrices` -- ``(F, Q, A, Z, R)`` at a
  parameter point, ``Q``/``R`` constant or ``(T, ., .)`` paths for SV
  shocks (a measurement shock's SV through ``R_t``, a state shock's
  through the S6 ``Q_t`` machinery), ``Z`` constant or -- S9 E4, a state
  multiplied by data -- the ``(T, m, n)`` path ``Z_t = Z0 + sum_j x_t[j]
  Zx_j`` from the regressor matrix (:meth:`build_loadings` /
  :meth:`build_Z_path`), performing EXACTLY the operations the
  generic Stan template performs in the same order (see
  :mod:`macrotoolkit.authoring.stan`), so the two sides agree to G1's
  tolerance rather than approximately;
- :meth:`CompiledModel.regressors` / :meth:`initial_state` /
  :meth:`anchors` / :meth:`stan_data` -- the data side (pre-sample lag rows
  = the feedback map's depth; ``first_obs`` anchors on the first
  estimation row; explicit ``(xi00, P00)``);
- :meth:`CompiledModel.resolve_priors` (defaults + variant-checked
  overrides, the hand families' exact discipline) and
  :meth:`sample_prior_params` (the template's own distribution
  semantics: truncated normals by rejection, half_normal = |N|, beta);
- :meth:`CompiledModel.is_stationary` -- the identity gate's stationary-
  prior-point filter (the S6 lesson) as a structural check: spectral
  radius of ``F`` <= 1 (random walks allowed) and of the endogenous
  feedback's companion matrix < 1.

Nothing here re-derives structure: the symbolic entries are evaluated with
:func:`specs.schema.equations.evaluate`, the same tree the Stan emitter
prints.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from macrotoolkit.families.base import Const, ExogLag, ObsLag, ObsLagMean, StateSpaceMeta
from specs.schema.authored import (
    AuthoredOptions,
    FirstObs,
    LogVarAnchor,
    LogVarDiffAnchor,
    MeanDiffAnchor,
    PresampleObs,
    parse_slot_key,
)
from specs.schema.authored_structure import CONST_STATE, ModelStructure
from specs.schema.equations import Expr, Num, evaluate


def feedback_terms(structure: ModelStructure):
    """The structure's plain feedback tuples as the engine's typed terms."""
    out = []
    for term in structure.feedback_map:
        kind = term[0]
        if kind == "const":
            out.append(Const())
        elif kind == "obs_lag":
            out.append(ObsLag(term[1], term[2]))
        elif kind == "obs_lag_mean":
            out.append(ObsLagMean(term[1], tuple(term[2])))
        else:
            out.append(ExogLag(term[1], term[2]))
    return tuple(out)


def build_meta(structure: ModelStructure) -> StateSpaceMeta:
    """The compiled :class:`StateSpaceMeta`; its constructor validates the
    declaration and :meth:`recovery_order` is evaluated once so a
    non-triangular loading pattern fails at compile time, not inside the
    smoother."""
    meta = StateSpaceMeta(
        state_labels=tuple(structure.state_labels),
        state_shocks=tuple(structure.state_shocks),
        shock_loadings={s: dict(loads) for s, loads in structure.shock_loadings.items()},
        measurement_shocks=tuple(structure.measurement_shocks),
        obs_names=tuple(structure.obs_names),
        exog_names=tuple(structure.exog_names),
        feedback_map=feedback_terms(structure),
        # S8 E3/E5: declared only when the measurement side is NOT the
        # pre-S8 "one own shock per row" identity, so an S7 model's meta
        # (and every consumer's code path) is unchanged.
        measurement_loadings=None if structure.meas_loading_is_identity() else {s: tuple(rows) for s, rows in structure.meas_loadings.items()},
        # S9 E4: empty for every model without a state x data product.
        data_loadings=structure.data_loading_pattern(),
        coefficient_shocks=tuple(structure.coefficient_shocks),
    )
    meta.recovery_order()
    meta.meas_recovery_order()
    return meta


@dataclass(frozen=True)
class _QTerm:
    """One ``coef * var_shock`` term of a Q entry (``coef = B[i,s]*B[j,s]``)."""

    coef: float
    shock: str


def _q_terms(meta: StateSpaceMeta) -> dict[tuple[int, int], tuple[_QTerm, ...]]:
    """``Q = sum_s var_s b_s b_s'`` entry by entry, shocks in declared
    order, zero products dropped; the SAME term lists the Stan emitter
    prints, so both sides accumulate identical operations in identical
    order (lower triangle mirrored)."""
    n = meta.n_state
    B = meta.loading_matrix()
    out: dict[tuple[int, int], tuple[_QTerm, ...]] = {}
    for i in range(n):
        for j in range(i, n):
            terms = []
            for k, s in enumerate(meta.state_shocks):
                c = B[i, k] * B[j, k]
                if c != 0.0:
                    terms.append(_QTerm(float(c), s))
            if terms:
                out[(i, j)] = tuple(terms)
    return out


@dataclass(frozen=True)
class _RTerm:
    """One ``coef * var_shock`` term of an R entry (S8 E5): ``coef`` is the
    coefficient TREE ``M[i,s]*M[k,s]`` (unit factors dropped), evaluated
    in Python and printed into Stan from the same tree."""

    coef: Expr
    shock: str


def _r_terms(structure: ModelStructure) -> dict[tuple[int, int], tuple[_RTerm, ...]]:
    """``R = sum_s var_s m_s m_s'`` entry by entry (upper triangle), shocks
    in declared order -- the measurement-side twin of :func:`_q_terms`.
    For the pre-S8 identity loading every entry is the diagonal
    ``var_s`` alone (coefficient ``1.0``, printed as the bare variance,
    so an S7 program's text is unchanged)."""
    from specs.schema.equations import _simplify_mul

    m = structure.n_obs
    out: dict[tuple[int, int], tuple[_RTerm, ...]] = {}
    for i in range(m):
        for k in range(i, m):
            terms = []
            for j, s in enumerate(structure.measurement_shocks):
                a, b = structure.M.get((i, j)), structure.M.get((k, j))
                if a is None or b is None:
                    continue
                terms.append(_RTerm(_simplify_mul(a, b), s))
            if terms:
                out[(i, k)] = tuple(terms)
    return out


@dataclass
class CompiledModel:
    """The compiled bundle for one authored model (see module doc)."""

    options: AuthoredOptions
    structure: ModelStructure
    meta: StateSpaceMeta
    prior_table: dict[str, dict[str, Any]]
    bounds: dict[str, tuple[Any, Any]]
    q_terms: dict[tuple[int, int], tuple[_QTerm, ...]]
    canonical_id: str
    r_terms: dict[tuple[int, int], tuple[_RTerm, ...]] = None  # type: ignore[assignment]

    # --- convenience --------------------------------------------------
    @property
    def name(self) -> str:
        return self.options.name

    @property
    def sv_shocks(self) -> tuple[str, ...]:
        return self.structure.sv_shocks

    @property
    def sv_on(self) -> bool:
        return bool(self.structure.sv_shocks)

    @property
    def lag_depth(self) -> int:
        return self.structure.lag_depth

    @property
    def param_names(self) -> tuple[str, ...]:
        """Every scalar parameter of the rendered program's ``parameters``
        block that the prior sampler draws, in prior-table order: the
        declared parameters plus ``sigma_h_<s>`` per SV shock (``h0_<s>``
        is drawn too but enters the program non-centered as
        ``h0_<s>_raw``)."""
        return tuple(self.structure.params) + tuple(self.sv_scale_param(s) for s in self.sv_shocks)

    def sv_scale_param(self, shock: str) -> str:
        """The SV walk's parameter: ``sigma_h_<s>`` (half-normal scale) or,
        issue #22, ``v_h_<s>`` (inverse-gamma variance; sigma_h = sqrt)."""
        return f"{self.options.shocks[shock].sv.scale_param_prefix}_{shock}"

    def sv_h0_fixed(self, shock: str) -> bool:
        """Issue #22: ``h_0 = mu_h0`` exactly (no h_0 parameter)."""
        return self.options.shocks[shock].sv.h0 == "fixed"

    def sigma_h_value(self, shock: str, params: Mapping[str, float]) -> float:
        """The walk's sd at a parameter point, either parameterization."""
        if self.options.shocks[shock].sv.var_h is not None:
            return float(np.sqrt(float(params[f"v_h_{shock}"])))
        return float(params[f"sigma_h_{shock}"])

    def shock_is_variance(self, shock: str) -> bool:
        """Issue #22: the shock's parameter carries its VARIANCE (``var:``)."""
        return self.options.shocks[shock].var is not None

    def shock_sd(self, shock: str, params: Mapping[str, float]) -> float:
        """A constant shock's STANDARD DEVIATION at a parameter point (or a
        draw's extras): the scale parameter itself, or the square root of a
        ``var:`` shock's variance parameter (issue #22). The one place a
        simulator turns the declared parameter into an sd."""
        if shock in self.sv_shocks:
            raise ValueError(f"shock_sd: shock {shock!r} has SV; its sd is exp(h/2) along the path.")
        value = float(params[self.structure.shock_scale_param[shock]])
        return float(np.sqrt(value)) if self.shock_is_variance(shock) else value

    def shock_variance_expr(self, shock: str) -> str:
        """How the shock's VARIANCE is written in Stan: ``square(sigma)``
        for a constant scale, the parameter itself for a ``var:`` shock
        (issue #22), ``exp(h_<shock>[t])`` for SV (h is log-VARIANCE)."""
        if shock in self.sv_shocks:
            return f"exp(h_{shock}[t])"
        if self.shock_is_variance(shock):
            return self.structure.shock_scale_param[shock]
        return f"square({self.structure.shock_scale_param[shock]})"

    def check_sequential_filter(self) -> None:
        """Issue #25: ``filter: sequential`` needs a diagonal R (no
        measurement shock loads on two observables) and a constant Z (no
        data-dependent loadings). Raises otherwise."""
        off = sorted((i, k) for (i, k) in self.r_terms if i != k)
        if off:
            names = self.meta.obs_names
            pairs = ", ".join(f"({names[i]}, {names[k]})" for i, k in off)
            raise ValueError(
                f"authored model {self.name!r}: filter: sequential needs a diagonal measurement covariance; "
                f"R has off-diagonal terms at {pairs} (a measurement shock loads on more than one observable). "
                f"Use filter: joint."
            )
        if self.structure.has_data_loadings:
            raise ValueError(
                f"authored model {self.name!r}: filter: sequential needs loadings Z that do not depend on the data; "
                f"this model multiplies a state by a data series (Z_t). Use filter: joint."
            )

    # --- numeric matrices ---------------------------------------------
    def _dense(self, entries: Mapping[tuple[int, int], Expr], shape: tuple[int, int], params: Mapping[str, float]) -> np.ndarray:
        M = np.zeros(shape)
        for (i, j), expr in entries.items():
            M[i, j] = evaluate(expr, params)
        return M

    def build_F(self, params: Mapping[str, float]) -> np.ndarray:
        n = self.meta.n_state
        return self._dense(self.structure.F, (n, n), params)

    def build_A(self, params: Mapping[str, float]) -> np.ndarray:
        return self._dense(self.structure.A, (self.structure.n_exog_cols, self.meta.n_obs), params)

    def build_Z(self, params: Mapping[str, float]) -> np.ndarray:
        """The CONSTANT part of the measurement loading, ``Z0`` (m, n) --
        the whole loading for every model without a state x data product."""
        return self._dense(self.structure.Z, (self.meta.n_obs, self.meta.n_state), params)

    @property
    def has_data_loadings(self) -> bool:
        return self.structure.has_data_loadings

    def build_Zx(self, params: Mapping[str, float]) -> dict[int, np.ndarray]:
        """S9 E4: the data-dependent loading coefficients per x column,
        ``{column: (m, n)}`` in ascending column order (an empty dict
        without products)."""
        m, n = self.meta.n_obs, self.meta.n_state
        out: dict[int, np.ndarray] = {}
        for (i, k), terms in self.structure.Zx.items():
            for j, expr in terms:
                out.setdefault(j, np.zeros((m, n)))[i, k] = evaluate(expr, params)
        return {j: out[j] for j in sorted(out)}

    def build_loadings(self, params: Mapping[str, float]):
        """The engine's :class:`macrotoolkit.engine.DataLoadings` at a
        parameter point (``Z0`` + the per-column ``Zx_j``), or ``None`` for
        a model without data-dependent loadings (every consumer then keeps
        its pre-S9 path)."""
        if not self.has_data_loadings:
            return None
        from macrotoolkit.engine import DataLoadings

        return DataLoadings(self.build_Z(params), tuple(self.build_Zx(params).items()))

    def build_Z_path(self, params: Mapping[str, float], x: np.ndarray) -> np.ndarray:
        """``Z_t = Z0 + sum_j x[t, j] * Zx_j`` as the (T, m, n) path the KF
        consumes, accumulated in ascending column order -- entry by entry
        the SAME floating-point operations the template prints
        (``z0 + (c_1) * x[t, j_1] + (c_2) * x[t, j_2]``: ``+ 0.0`` and
        ``* 1.0`` are exact, so the dense accumulation equals the sparse
        text bit for bit)."""
        loadings = self.build_loadings(params)
        if loadings is None:
            raise ValueError(f"authored model {self.name!r} has no data-dependent loadings; its Z is constant (build_Z).")
        return loadings.path(np.asarray(x, dtype=np.float64))

    def build_M(self, params: Mapping[str, float]) -> np.ndarray | None:
        """The measurement-shock loading matrix ``(m, n_meas_shocks)``
        (S8 E5) at a parameter point, or ``None`` when it is the pre-S8
        identity (every consumer then keeps its bit-identical path)."""
        if self.structure.meas_loading_is_identity():
            return None
        return self._dense(self.structure.M, (self.meta.n_obs, self.meta.n_meas_shocks), params)

    def _shock_variance(self, shock: str, params: Mapping[str, float], h: Mapping[str, np.ndarray] | None):
        if shock in self.sv_shocks:
            if h is None or shock not in h:
                raise ValueError(
                    f"build_matrices: shock {shock!r} has SV; pass its log-variance path in h={{'{shock}': (T,)}}."
                )
            return np.exp(np.asarray(h[shock], dtype=np.float64))  # h is log-VARIANCE
        value = float(params[self.structure.shock_scale_param[shock]])
        if self.shock_is_variance(shock):
            return value  # issue #22: the parameter is the variance
        return value * value  # Stan's square()

    def build_Q(self, params: Mapping[str, float], h: Mapping[str, np.ndarray] | None = None, T: int | None = None) -> np.ndarray:
        """``Q`` (n, n) when no state shock has SV, else the (T, n, n)
        path; each entry accumulates ``coef * var_s`` in shock order."""
        n = self.meta.n_state
        tv = any(s in self.sv_shocks for s in self.meta.state_shocks)
        if tv:
            if T is None:
                T = len(next(iter(np.asarray(h[s]) for s in self.meta.state_shocks if s in self.sv_shocks)))
            Q = np.zeros((T, n, n))
        else:
            Q = np.zeros((n, n))
        for (i, j), terms in self.q_terms.items():
            acc = None
            for term in terms:
                contrib = term.coef * self._shock_variance(term.shock, params, h)
                acc = contrib if acc is None else acc + contrib
            if tv:
                Q[:, i, j] = acc
                Q[:, j, i] = acc
            else:
                Q[i, j] = acc
                Q[j, i] = acc
        return Q

    def build_R(self, params: Mapping[str, float], h: Mapping[str, np.ndarray] | None = None, T: int | None = None) -> np.ndarray:
        """``R = sum_s var_s m_s m_s'`` (m, m), or the (T, m, m) path when a
        measurement shock has SV; each entry accumulates ``coef * var_s``
        in shock order exactly as the template prints it (a unit
        coefficient is not multiplied -- ``1.0 * v == v`` exactly, and the
        template prints the bare variance). Rows without a shock (S8 E3)
        stay exactly zero."""
        m = self.meta.n_obs
        tv = any(s in self.sv_shocks for s in self.meta.measurement_shocks)
        if tv:
            if T is None:
                T = len(next(iter(np.asarray(h[s]) for s in self.meta.measurement_shocks if s in self.sv_shocks)))
            R = np.zeros((T, m, m))
        else:
            R = np.zeros((m, m))
        for (i, k), terms in self.r_terms.items():
            acc = None
            for term in terms:
                var = self._shock_variance(term.shock, params, h)
                if isinstance(term.coef, Num) and term.coef.value == 1.0:
                    contrib = var
                else:
                    contrib = evaluate(term.coef, params) * var
                acc = contrib if acc is None else acc + contrib
            if tv:
                R[:, i, k] = acc
                R[:, k, i] = acc
            else:
                R[i, k] = acc
                R[k, i] = acc
        return R

    def build_matrices(self, params: Mapping[str, float], h: Mapping[str, np.ndarray] | None = None, T: int | None = None, x: np.ndarray | None = None):
        """``(F, Q, A, Z, R)`` at ``params`` (scales in sd units); ``h``
        supplies the log-variance path of every SV shock. For a model with
        data-dependent loadings (S9 E4) ``x`` (the regressor matrix) is
        required and ``Z`` is returned as the (T, m, n) path; otherwise
        ``x`` is ignored and ``Z`` is the constant matrix."""
        if self.has_data_loadings:
            if x is None:
                raise ValueError(
                    f"authored model {self.name!r} has data-dependent loadings (a state multiplied by data): "
                    f"build_matrices needs the regressor matrix x to build the Z_t path."
                )
            Z = self.build_Z_path(params, x)
        else:
            Z = self.build_Z(params)
        return self.build_F(params), self.build_Q(params, h, T), self.build_A(params), Z, self.build_R(params, h, T)

    # --- data side ----------------------------------------------------
    def presample_reads(self) -> dict[str, dict[int, str]]:
        """Issue #24: the pre-sample rows the model reads, ``{series: {k:
        reference}}`` where ``k`` >= 1 is the row ``k`` before the first
        estimation row (data row ``L - k``) and ``reference`` names what
        reads it. Exactly the references the data side evaluates:
        feedback-map lags (``x[-j]`` reaches rows ``L-j .. L-1``, the single
        lag ``j`` of a ``mean()`` likewise per listed lag), ``presample(s, k)``
        initial means (row ``L-k``) and ``mean_diff`` initial means (the
        first difference at the first estimation row reads row ``L-1``).
        ``first_obs``, the SV anchors and the restriction targets read
        estimation rows only."""
        # A lag-j regressor over estimation rows t = 0..T-1 reads data rows L+t-j, so it reaches the
        # pre-sample rows L-j .. L-1: EVERY k in 1..j, not only k = j.
        reads: dict[str, dict[int, str]] = {}
        for term in self.meta.feedback_map:
            if isinstance(term, (ObsLag, ExogLag)):
                for k in range(1, term.lag + 1):
                    reads.setdefault(term.name, {}).setdefault(k, f"{term.name}[-{term.lag}]")
            elif isinstance(term, ObsLagMean):
                for j in term.lags:
                    for k in range(1, j + 1):
                        reads.setdefault(term.name, {}).setdefault(k, f"mean(... {term.name}[-{j}] ...)")
        for state, init in self.options.initial_state.items():
            means = [init.mean] if init.slots is None else [slot.mean for slot in init.slots]
            for mean in means:
                if isinstance(mean, PresampleObs):
                    reads.setdefault(mean.presample, {}).setdefault(mean.lag, f"initial_state[{state!r}] presample({mean.presample}, {mean.lag})")
                elif isinstance(mean, MeanDiffAnchor):
                    reads.setdefault(mean.mean_diff, {}).setdefault(1, f"initial_state[{state!r}] mean_diff({mean.mean_diff}, {mean.first})")
        return reads

    def series_arrays(self, df) -> dict[str, np.ndarray]:
        """The model's observables and exogenous series as float arrays.
        Issue #24: for a series declared under ``presample_missing`` the
        empty cells must lie in the pre-sample rows (the first
        ``lag_depth``) and none of them may be read by the model
        (:meth:`presample_reads`); a violation raises naming the column,
        the row and date, and the reference."""
        out = {}
        for name in tuple(self.meta.obs_names) + tuple(self.meta.exog_names):
            if name not in df.columns:
                raise ValueError(f"The model-ready data has no column {name!r}; columns: {list(df.columns)}.")
            out[name] = np.asarray(df[name].to_numpy(), dtype=np.float64)
        self._check_presample_gaps(df, out)
        return out

    def _check_presample_gaps(self, df, series: Mapping[str, np.ndarray]) -> None:
        L = self.lag_depth
        reads = self.presample_reads()
        dates = df["date"].to_numpy() if "date" in df.columns else None

        def where(i: int) -> str:
            return f"data row {i}" + (f" ({str(dates[i])[:10]})" if dates is not None else "")

        for name in self.options.presample_missing:
            if name not in series:
                continue  # unreferenced series are not in the arrays; nothing reads them
            nan = np.isnan(series[name])
            if name not in self.options.missing:
                bad = np.flatnonzero(nan[L:]) + L
                if bad.size:
                    raise ValueError(
                        f"authored model {self.name!r}: {name!r} (declared under presample_missing) is empty in an "
                        f"ESTIMATION row ({where(int(bad[0]))}; {bad.size} such cell(s)). presample_missing allows empty "
                        f"cells only in the first {L} (pre-sample) rows; fill the data, or declare an observable under "
                        f"`missing` if the gaps are real."
                    )
            for k, ref in sorted(reads.get(name, {}).items()):
                if k <= L and nan[L - k]:
                    raise ValueError(
                        f"authored model {self.name!r}: {name!r} is empty at {where(L - k)} (pre-sample lag {k}), but "
                        f"the model reads it there via {ref}. Fill that cell; presample_missing covers only pre-sample "
                        f"cells that no lag, presample() or mean_diff() reference reads."
                    )

    def regressors(self, series: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """``(yobs, x)``: rows ``L..`` of the observables (``L`` = the
        feedback map's lag depth, the pre-sample rows) and the regressor
        matrix column by column per the feedback map -- lag ``k`` of a
        series is its rows ``L-k .. L-k+T`` (``k = 0``, S8 E2, the
        estimation rows themselves); the ``Const`` column is ones; a mean
        column sums its lags in the listed order and divides once."""
        L = self.lag_depth
        n_rows = len(next(iter(series.values())))
        T = n_rows - L
        if T < 1:
            raise ValueError(
                f"authored model {self.name!r} needs at least {L + 1} data rows ({L} pre-sample lag rows for its "
                f"feedback map + 1 estimation row); the trimmed data has {n_rows}. data.sample.start must include the lag rows."
            )
        yobs = np.column_stack([series[name][L : L + T] for name in self.meta.obs_names])
        # E7 review: NaN in yobs is read by the filter as "not observed", so
        # it is allowed only in a column the spec declares under `missing`,
        # and a declared column must still be observed at least once in the
        # estimation rows (an all-empty column would fit the prior silently).
        declared = set(self.options.missing)
        for j, name in enumerate(self.meta.obs_names):
            n_nan = int(np.isnan(yobs[:, j]).sum())
            if name not in declared and n_nan:
                raise ValueError(
                    f"authored model {self.name!r}: observable {name!r} has {n_nan} missing/NaN value(s) in the "
                    f"estimation rows but is not declared under `missing`. Declare it there if the gaps are real "
                    f"(the filter then skips those cells), or fix the data."
                )
            if name in declared and n_nan == T:
                raise ValueError(
                    f"authored model {self.name!r}: observable {name!r} (declared missing) has no observed value in "
                    f"the {T} estimation rows -- the fit would return the prior for everything it informs. "
                    f"Check the data mapping."
                )
        cols = []
        for term in self.meta.feedback_map:
            if isinstance(term, Const):
                cols.append(np.ones(T))
            elif isinstance(term, ObsLagMean):
                total = None
                for k in term.lags:
                    sl = series[term.name][L - k : L - k + T]
                    total = sl.copy() if total is None else total + sl
                cols.append(total / float(len(term.lags)))
            else:
                cols.append(series[term.name][L - term.lag : L - term.lag + T].copy())
        x = np.column_stack(cols) if cols else np.zeros((T, 0))
        return yobs, x

    def initial_state(self, series: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Explicit ``(xi00, P00)``: every slot of a state gets its declared
        marginal (``first_obs`` = the observable's first ESTIMATION-row
        value), a priori independent -- lw_sv's documented simplification.
        Issue #22: per-slot marginals (``slots``), with means from the data
        (:meth:`_slot_mean`)."""
        L = self.lag_depth
        xi00 = np.zeros(self.meta.n_state)
        P00 = np.zeros((self.meta.n_state, self.meta.n_state))
        seen: dict[str, int] = {}
        for i, (name, _) in enumerate(self.meta.state_labels):
            if name == CONST_STATE:  # S8 E1: the deterministic unit state carrying drifts
                xi00[i] = 1.0
                continue
            init = self.options.initial_state[name]
            if init.slots is None:
                mean = float(series[init.mean.first_obs][L]) if isinstance(init.mean, FirstObs) else float(init.mean)
                sd = float(init.sd)
            else:
                j = seen.get(name, 0)
                seen[name] = j + 1
                slot = init.slots[j]
                mean, sd = self._slot_mean(name, slot.mean, series), float(slot.sd)
            xi00[i] = mean
            P00[i, i] = sd ** 2
        return xi00, P00

    def _slot_mean(self, state: str, mean, series: Mapping[str, np.ndarray]) -> float:
        """Issue #22: a slot mean -- a number, ``first_obs`` (the first
        estimation row), ``presample`` (``lag`` rows before it) or
        ``mean_diff`` (``scale`` x the mean first difference over the first
        ``first`` estimation rows)."""
        L = self.lag_depth
        if isinstance(mean, FirstObs):
            return float(series[mean.first_obs][L])
        if isinstance(mean, PresampleObs):
            if mean.lag > L:
                raise ValueError(
                    f"initial_state[{state!r}]: presample {mean.presample}[-{mean.lag}] needs {mean.lag} pre-sample rows; "
                    f"the model's lag depth gives {L}."
                )
            value = float(series[mean.presample][L - mean.lag])
            if not np.isfinite(value):
                raise ValueError(f"initial_state[{state!r}]: presample {mean.presample}[-{mean.lag}] is missing.")
            return value
        if isinstance(mean, MeanDiffAnchor):
            x = np.asarray(series[mean.mean_diff], dtype=np.float64)
            if L < 1 or mean.first > x.shape[0] - L:
                raise ValueError(
                    f"initial_state[{state!r}]: mean_diff over the first {mean.first} estimation rows needs one pre-sample "
                    f"row and {mean.first} estimation rows; the data have {L} and {x.shape[0] - L}."
                )
            d = x[L : L + mean.first] - x[L - 1 : L - 1 + mean.first]
            if not np.all(np.isfinite(d)):
                raise ValueError(f"initial_state[{state!r}]: mean_diff of {mean.mean_diff!r} meets a missing value.")
            return float(mean.scale * np.mean(d))
        return float(mean)

    def anchors(self, series: Mapping[str, np.ndarray]) -> dict[str, float]:
        """``{mu_h0_<shock>: value}`` per SV shock: the declared constant, or
        ``ln(fraction * Var(Delta series))`` over the estimation rows."""
        L = self.lag_depth
        out: dict[str, float] = {}
        for shock in self.sv_shocks:
            anchor = self.options.shocks[shock].sv.mu_h0
            if isinstance(anchor, LogVarDiffAnchor):
                s = series[anchor.series][L:]
                if s.shape[0] < 3:
                    raise ValueError(f"mu_h0 anchor for shock {shock!r} needs at least 3 estimation rows of {anchor.series!r}; got {s.shape[0]}.")
                v = float(np.var(np.diff(s), ddof=1))
                if not (np.isfinite(v) and v > 0.0):
                    raise ValueError(f"mu_h0 anchor for shock {shock!r}: Var(Delta {anchor.series}) = {v!r} is not positive/finite -- degenerate data?")
                out[f"mu_h0_{shock}"] = float(np.log(anchor.fraction * v))
            elif isinstance(anchor, LogVarAnchor):  # issue #22: levels, the first `first` estimation rows
                s = series[anchor.series][L : L + anchor.first]
                if s.shape[0] < anchor.first:
                    raise ValueError(f"mu_h0 anchor for shock {shock!r} needs {anchor.first} estimation rows of {anchor.series!r}; got {s.shape[0]}.")
                v = float(np.var(s, ddof=1))
                if not (np.isfinite(v) and v > 0.0):
                    raise ValueError(f"mu_h0 anchor for shock {shock!r}: Var({anchor.series}) = {v!r} over the first {anchor.first} rows is not positive/finite.")
                out[f"mu_h0_{shock}"] = float(np.log(v))
            else:
                out[f"mu_h0_{shock}"] = float(anchor)
        return out

    # --- restrictions (issue #17) --------------------------------------
    @property
    def restriction_names(self) -> tuple[str, ...]:
        return tuple(self.options.restrictions)

    def accumulators(self, df):
        """The :class:`~macrotoolkit.accumulators.Accumulators` of the
        declared restrictions over the estimation rows of the model-ready
        DataFrame (its ``date`` column), or ``None`` without restrictions.
        A window mean over periods ``a..b`` (inclusive): the accumulator
        resets at ``a`` (``c = 0``), weighs each period ``1/(b - a + 1)``,
        and is observed at ``b``. A period mean (issue #18) does the same
        once per listed year, on one accumulator, with the year's target
        taken from the data when it is not a constant."""
        if not self.options.restrictions:
            return None
        import pandas as pd

        if "date" not in df.columns:
            raise ValueError("authored restrictions need the model-ready data's 'date' column to place their windows.")
        L = self.lag_depth
        series = {}
        for name in self._target_series():
            if name not in df.columns:
                raise ValueError(f"The model-ready data has no column {name!r} (a restriction target); columns: {list(df.columns)}.")
            series[name] = np.asarray(df[name].to_numpy(), dtype=np.float64)[L:]
        return self.accumulators_for_dates(pd.to_datetime(df["date"].to_numpy()[L:]), series)

    def _target_series(self) -> tuple[str, ...]:
        """The data series the restriction targets read (issue #18)."""
        names: list[str] = []
        for res in self.options.restrictions.values():
            target = getattr(res, "target", None)
            if target is not None:
                for name in (target.mean_of, target.minus):
                    if name is not None and name not in names:
                        names.append(name)
        return tuple(names)

    def accumulators_for_dates(self, dates, series: Mapping[str, np.ndarray] | None = None, *,
                               placeholder_targets: bool = False):
        """:meth:`accumulators` for the ESTIMATION-row dates themselves.
        ``series`` holds the estimation rows of the series a data-built
        target reads. Without it a data-built target is refused, unless
        ``placeholder_targets`` (a simulation design, which overwrites
        every pseudo-observation with one drawn from the states) asks for
        0.0 in its observed cells (#18 review S1)."""
        if not self.options.restrictions:
            return None
        import pandas as pd

        from macrotoolkit.accumulators import Accumulators

        from macrotoolkit.data import _parse_sample_bound
        from specs.schema.authored import PeriodMeanRestriction

        dates = pd.DatetimeIndex(dates)
        freq = _period_freq(dates)
        periods = dates.to_period(freq)
        T, n, r = len(dates), self.meta.n_state, len(self.options.restrictions)
        Lw = np.zeros((r, n))
        u = np.zeros((T, r))
        c = np.ones((T, r))
        sd = np.zeros(r)
        y = np.full((T, r), np.nan)
        slots = {lab: i for i, lab in enumerate(self.meta.state_labels)}
        for i, (name, res) in enumerate(self.options.restrictions.items()):
            for key, coef in res.of.items():
                Lw[i, slots[parse_slot_key(key)]] += float(coef)
            sd[i] = float(res.sd)
            if isinstance(res, PeriodMeanRestriction):
                self._place_period_mean(name, res, periods, freq, series, placeholder_targets, u[:, i], c[:, i], y[:, i])
                continue
            # Bounds are parsed as the data loader parses data.sample (a
            # year-quarter's END bound is its last instant), then compared as
            # PERIODS at the data's own frequency, so period-start and
            # period-end date stamps place the same window (review M1).
            start_p = _parse_sample_bound(res.start, f"restrictions[{name!r}].start").to_period(freq)
            end_p = _parse_sample_bound(res.end, f"restrictions[{name!r}].end", end=True).to_period(freq)
            inside = np.flatnonzero((periods >= start_p) & (periods <= end_p))
            if inside.size == 0 or start_p < periods[0] or end_p > periods[-1]:
                raise ValueError(
                    f"restriction {name!r}: the window {res.start}..{res.end} must lie inside the estimation sample "
                    f"{periods[0]}..{periods[-1]} and cover at least one period."
                )
            a, b = int(inside[0]), int(inside[-1])
            u[a : b + 1, i] = 1.0 / float(b - a + 1)
            c[a, i] = 0.0
            y[b, i] = float(res.value)
        return Accumulators(Lw=Lw, u=u, c=c, sd=sd, ypseudo=y)

    @staticmethod
    def _place_period_mean(name, res, periods, freq, series, placeholder_targets, u, c, y) -> None:
        """Issue #18: one block per listed year -- reset at the year's first
        period, weight ``1/(periods in the year)``, observed at its last.
        Writes into the column views ``u``, ``c``, ``y``. Quarterly, monthly
        and annual data only (a calendar year has a fixed number of those
        periods; #18 review S3)."""
        import pandas as pd

        if freq not in ("Q", "M", "Y"):
            raise ValueError(
                f"restriction {name!r}: period_mean ties need quarterly, monthly or annual data; the estimation "
                f"dates are at frequency {freq!r}."
            )
        if res.target is not None and series is None and not placeholder_targets:
            raise ValueError(
                f"restriction {name!r}: its target is built from the data ({res.target.mean_of!r} minus "
                f"{res.target.minus!r}); pass the estimation-row series (or placeholder_targets=True in a "
                f"simulation design that draws the pseudo-observations from the states)."
            )
        for year in res.years:
            yr = pd.Period(year=int(year), freq="Y")
            need = len(pd.period_range(yr.asfreq(freq, how="start"), yr.asfreq(freq, how="end"), freq=freq))
            rows = np.flatnonzero(periods.year == int(year))
            if rows.size != need:
                raise ValueError(
                    f"restriction {name!r}: year {year} has {rows.size} of its {need} periods in the estimation "
                    f"sample {periods[0]}..{periods[-1]}; every tied year must lie wholly inside it."
                )
            a, b = int(rows[0]), int(rows[-1])
            u[a : b + 1] = 1.0 / float(need)
            c[a] = 0.0
            if res.value is not None:
                y[b] = float(res.value)
                continue
            if series is None:
                y[b] = 0.0  # placeholder_targets: the design draws the pseudo-observation from the states
                continue
            obs = series[res.target.mean_of][rows]
            if np.isnan(obs).any():
                raise ValueError(
                    f"restriction {name!r}: the target's {res.target.mean_of!r} is missing in year {year}; "
                    f"its yearly mean is undefined."
                )
            target = float(np.mean(obs))
            if res.target.minus is not None:
                aux = series[res.target.minus][rows]
                vals = aux[~np.isnan(aux)]
                if vals.size == 0:
                    raise ValueError(
                        f"restriction {name!r}: auxiliary series {res.target.minus!r} has no value in year {year}."
                    )
                if np.any(vals != vals[0]):
                    raise ValueError(
                        f"restriction {name!r}: auxiliary series {res.target.minus!r} takes more than one value in "
                        f"year {year} ({sorted(set(vals.tolist()))}); it must hold one yearly value (repeated, or in "
                        f"some periods with the rest empty)."
                    )
                target -= float(vals[0])
            y[b] = target

    @staticmethod
    def accumulator_stan_data(acc) -> dict:
        """The template's restriction data entries (issue #17)."""
        return {"n_acc": int(acc.r), "ypseudo": acc.ypseudo, "acc_load": acc.Lw, "acc_u": acc.u, "acc_c": acc.c,
                "acc_sd": acc.sd}

    def stan_data(self, df) -> dict:
        """The generic template's ``data`` block from the model-ready
        DataFrame (``T``, ``yobs``, ``x`` when k > 0, ``xi00``, ``P00``,
        the SV anchors, and the restriction entries when declared)."""
        series = self.series_arrays(df)
        yobs, x = self.regressors(series)
        xi00, P00 = self.initial_state(series)
        data = {"T": int(yobs.shape[0]), "yobs": yobs}
        acc = self.accumulators(df)
        if acc is not None:
            data.update(self.accumulator_stan_data(acc))
        if self.meta.n_state > 0:  # n == 0 (S8 E0): the template builds the zero-size objects in transformed data
            data["xi00"], data["P00"] = xi00, P00
        if x.shape[1] > 0:
            data["x"] = x
        data.update(self.anchors(series))
        return data

    # --- priors -------------------------------------------------------
    def resolve_priors(self, overrides: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Defaults + per-run overrides with the hand families' exact
        discipline: unknown prior name or unknown field = hard error."""
        priors = {name: dict(entry) for name, entry in self.prior_table.items()}
        for name, override in overrides.items():
            if name not in priors:
                raise ValueError(
                    f"priors[{name!r}] is not a parameter of authored model {self.name!r}. Valid names: {sorted(priors)}."
                )
            if not isinstance(override, Mapping):
                raise ValueError(f"priors[{name!r}] must be a mapping of prior fields to override (e.g. {{sd: 0.5}}), got {override!r}.")
            merged = {**priors[name], **dict(override)}
            unknown = set(merged) - set(priors[name])
            if unknown:
                raise ValueError(
                    f"priors[{name!r}] has unknown field(s) {sorted(unknown)}; the default entry's fields are {sorted(priors[name])}."
                )
            if merged.get("dist") != priors[name]["dist"]:
                raise ValueError(f"priors[{name!r}]: the distribution family ({priors[name]['dist']!r}) is structure, not an overridable field.")
            priors[name] = merged
        return priors

    def bound_values(self, name: str, params: Mapping[str, float]) -> tuple[float | None, float | None]:
        """``(lower, upper)`` of ``name`` at a parameter point: a dependent
        bound (issue #22) evaluated as the template's ``fmax``/``fmin``."""
        from specs.schema.equations import evaluate, parse_expression

        def value(b, side):
            if b is None or not isinstance(b, tuple):
                return b
            vals = [evaluate(parse_expression(t), params) if isinstance(t, str) else float(t) for t in b]
            return max(vals) if side == "lower" else min(vals)

        lower, upper = self.bounds.get(name, (None, None))
        return value(lower, "lower"), value(upper, "upper")

    @staticmethod
    def _static_part(b, side: str) -> float | None:
        if not isinstance(b, tuple):
            return b
        nums = [float(t) for t in b if not isinstance(t, str)]
        if not nums:
            return None
        return max(nums) if side == "lower" else min(nums)

    def _draw_one(self, name: str, entry: Mapping[str, Any], rng: np.random.Generator) -> float:
        lower, upper = self.bounds.get(name, (None, None))
        lower, upper = self._static_part(lower, "lower"), self._static_part(upper, "upper")
        dist = entry["dist"]
        if dist == "normal":
            for _ in range(10_000):
                v = rng.normal(entry["mu"], entry["sd"])
                if (lower is None or v > lower) and (upper is None or v < upper):
                    return float(v)
            raise RuntimeError(
                f"sample_prior_params: failed to draw {name!r} inside ({lower}, {upper}) within 10,000 attempts -- "
                f"the resolved prior (mu={entry['mu']}, sd={entry['sd']}) puts essentially no mass on the support."
            )
        if dist == "half_normal":
            return float(abs(rng.normal(0.0, entry["sd"])))
        if dist == "beta":
            return float(rng.beta(entry["a"], entry["b"]))
        if dist == "inv_gamma":  # issue #22: 1 / Gamma(shape alpha, rate beta)
            return float(1.0 / rng.gamma(entry["alpha"], 1.0 / entry["beta"]))
        raise ValueError(f"Unknown prior dist {dist!r} for {name!r}.")  # pragma: no cover -- the schema's Prior union

    def sample_prior_params(self, priors: Mapping[str, Mapping[str, Any]], rng: np.random.Generator, anchors: Mapping[str, float] | None = None) -> dict[str, float]:
        """ONE parameter point from the resolved prior, with the template's
        own semantics (truncation by rejection on the parameter's support;
        half_normal = |N(0, sd^2)|; beta; inverse gamma). SV shocks add
        ``sigma_h_<s>`` (derived from ``v_h_<s>`` under an inverse-gamma
        prior, issue #22) and the realized ``h0_<s>`` ~ N(mu_h0_<s>,
        h0_sd^2) at the supplied anchors (exactly ``mu_h0_<s>`` when h_0 is
        fixed). Dependent bounds (issue #22): the parameters they tie are
        redrawn together until the joint region holds -- the product of the
        priors restricted to that region, as the template's support is."""
        out: dict[str, float] = {}
        for name in self.param_names:
            out[name] = self._draw_one(name, priors[name], rng)
        deps = self.options.bound_dependencies()
        if deps:
            group = [n for n in self.param_names if n in deps or any(n in refs for refs in deps.values())]

            def inside() -> bool:
                for name in deps:
                    lo, up = self.bound_values(name, out)
                    if (lo is not None and not out[name] > lo) or (up is not None and not out[name] < up):
                        return False
                return True

            for _ in range(100_000):
                if inside():
                    break
                for name in group:
                    out[name] = self._draw_one(name, priors[name], rng)
            else:
                raise RuntimeError(f"sample_prior_params: no draw of {group} met the dependent bounds within 100,000 attempts.")
        for shock in self.sv_shocks:
            if self.options.shocks[shock].sv.var_h is not None:
                out[f"sigma_h_{shock}"] = self.sigma_h_value(shock, out)
            key = f"mu_h0_{shock}"
            if anchors is None or key not in anchors:
                raise ValueError(f"sample_prior_params: SV shock {shock!r} needs the data anchor {key!r} (CompiledModel.anchors).")
            if self.sv_h0_fixed(shock):
                out[f"h0_{shock}"] = float(anchors[key])
            else:
                out[f"h0_{shock}"] = float(rng.normal(anchors[key], priors[key]["sd"]))
        return out

    # --- stationarity (the identity gate's prior-point filter) ---------
    def is_stationary(self, params: Mapping[str, float], tol: float = 1e-9, xi_ref: np.ndarray | None = None) -> bool:
        """Spectral radius of ``F`` <= 1 AND of the endogenous feedback's
        companion matrix <= 1: unit roots are the norm (random-walk trends;
        lw_sv's accelerationist Phillips curve, whose inflation-lag
        coefficients sum to one) and pass; EXPLOSIVE roots fail (an
        explosive draw measures float64 cancellation over the sample, not
        an identity -- the S6 lesson behind the stationary-prior-points
        gate). With data-dependent loadings (S9 E4) the feedback
        coefficients include the coefficient states at ``xi_ref`` (the
        initial-state mean, the gate's reference; zeros by default)."""
        F = self.build_F(params)
        if F.size and np.max(np.abs(np.linalg.eigvals(F))) > 1.0 + tol:
            return False
        A = self.build_A(params)
        if self.has_data_loadings:
            ref = np.zeros(self.meta.n_state) if xi_ref is None else np.asarray(xi_ref, dtype=np.float64)
            A = A.copy()
            for j, Zx in self.build_Zx(params).items():
                A[j, :] += Zx @ ref
        m = self.meta.n_obs
        depth = max((self.meta.obs_lag_depth(o) for o in self.meta.obs_names), default=0)
        if depth == 0:
            return True
        Phi = np.zeros((depth, m, m))  # Phi[k-1][i, j]: coefficient of obs j at lag k in row i
        for col, term in enumerate(self.meta.feedback_map):
            if isinstance(term, ObsLag):
                Phi[term.lag - 1, :, self.meta.obs_index(term.name)] += A[col, :]
            elif isinstance(term, ObsLagMean):
                for k in term.lags:
                    Phi[k - 1, :, self.meta.obs_index(term.name)] += A[col, :] / len(term.lags)
        comp = np.zeros((m * depth, m * depth))
        comp[:m, :] = np.concatenate([Phi[k] for k in range(depth)], axis=1)
        if depth > 1:
            comp[m:, : m * (depth - 1)] = np.eye(m * (depth - 1))
        return bool(np.max(np.abs(np.linalg.eigvals(comp))) <= 1.0 + tol)

    # --- symbolic inspection helpers (used by the Stan emitter) --------
    def numeric_matrices(self) -> dict[str, bool]:
        return {k: self.structure.matrix_is_numeric(k) for k in ("F", "A", "Z", "M")}


def _period_freq(dates) -> str:
    """The period frequency (``Q``, ``M``, ``Y``, ``W``, ``D``) of evenly
    spaced estimation dates, period-start or period-end stamped alike."""
    import pandas as pd

    inferred = pd.infer_freq(dates) if len(dates) >= 3 else None
    if inferred is None:
        raise ValueError(
            "authored restrictions place their windows by period: the estimation dates must be evenly spaced "
            "(pandas could not infer their frequency)."
        )
    head = inferred.split("-")[0].upper().rstrip("S").lstrip("B")
    for code, out in (("Q", "Q"), ("M", "M"), ("A", "Y"), ("Y", "Y"), ("W", "W"), ("D", "D")):
        if head.startswith(code):
            return out
    raise ValueError(f"authored restrictions: unsupported data frequency {inferred!r}.")


def canonical_model_id(options: AuthoredOptions) -> str:
    """SHA-256 of the canonical options serialization (sorted keys) -- the
    compile cache key; NOT the run identity (that is ``run.compute_run_id``
    over the whole estimation spec + data + rendered source)."""
    payload = json.dumps(options.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_CACHE: dict[str, CompiledModel] = {}


def compile_model(options: AuthoredOptions | Mapping[str, Any]) -> CompiledModel:
    """Compile (cached by canonical definition) an authored model."""
    if not isinstance(options, AuthoredOptions):
        options = AuthoredOptions.model_validate(dict(options))
    key = canonical_model_id(options)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    structure = options.structure
    meta = build_meta(structure)
    compiled = CompiledModel(
        options=options,
        structure=structure,
        meta=meta,
        prior_table=options.prior_table(),
        bounds=options.bounds(),
        q_terms=_q_terms(meta),
        canonical_id=key,
        r_terms=_r_terms(structure),
    )
    if options.filter == "sequential":  # issue #25: refuse early, not at render
        compiled.check_sequential_filter()
    _CACHE[key] = compiled
    return compiled


def compiled_for_spec(spec) -> CompiledModel:
    """The compiled bundle for a ``RunSpec`` whose family is ``authored``."""
    if spec.model.family != "authored":
        raise ValueError(f"compiled_for_spec: model.family is {spec.model.family!r}, not 'authored'.")
    return compile_model(spec.model.options)
