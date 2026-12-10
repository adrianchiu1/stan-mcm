"""Options + outputs fragment for the ``authored`` family (S7): a model
written as EQUATIONS in the spec itself. The options model IS the model
definition -- observables, exogenous series, measurement and transition
equations (strings in the DSL of ``specs/schema/equations.py``), the prior
table, the shock declarations (constant scale or SV), explicit initial
conditions, and optional per-exogenous-series forecast rules -- so an
authored model is a declarative spec exactly like a hand-written family's
(VISION.md's spine) and every one of these fields enters the run-identity
hash through ``RunSpec.to_estimation_yaml``.

Validation happens HERE, at spec-parse time: every equation is parsed,
linearized and canonicalized (the canonical string replaces the user's
text, so formatting never changes the hash), and the full structural
compile (``specs/schema/authored_structure.py``) runs so any construct
outside the DSL's scope fails loudly with a message naming the limitation
before anything is rendered or sampled.

Scope fence (plans/S7-plan.md, widened by plans/S8-plan.md WP1):
linear-Gaussian state-space models only -- measurement equations linear
in states, lagged AND contemporaneous observables (substituted
recursively, S8 E5), exogenous series at any lag including 0 (E2), an
intercept (E1) and at most one iid Gaussian measurement shock of the
row's own (a shock-free row is allowed when a stochastic state explains
it, E3); transition equations linear in states and state shocks with an
optional drift (E1); no transition equation at all (a pure regression /
VAR, E0); non-centered random-walk log-variance SV on any shock; explicit
initial conditions; priors from the menu the existing templates stamp
(normal with optional truncation bounds, half_normal, beta).
A STATE multiplied by a lagged observable, a ``mean()`` of one
observable or an exogenous series (S9 E4: a time-varying coefficient,
compiled to a data-dependent loading ``Z_t``) is allowed in a measurement
equation. Missing observations (E7, issue #15): an observable listed in
``missing`` may have empty cells in the data file; the filter skips those
rows period by period. Such a series may not enter the model as DATA (a
lag, a ``mean()``, the data factor of a product, a ``first_obs`` initial
mean or a ``log_var_diff`` anchor) -- the rejection names the use.
Pre-sample gaps (issue #24): ``presample_missing`` names observables or
exogenous series whose cells may be EMPTY in the pre-sample rows (the
``lag_depth`` rows before the first estimation row) only; the loader lets
them through as NaN and the compile step (``CompiledModel.series_arrays``)
rejects an empty estimation-row cell, and an empty pre-sample cell that a
lag, ``mean()``, ``presample`` or ``mean_diff`` reference reads.
Filter (issue #25): ``filter: sequential`` processes the observed rows of
each period one at a time (the univariate Kalman filter) instead of the
shared joint core; it needs a diagonal measurement covariance (each
measurement shock loads on one observable) and loadings that do not depend
on the data. The likelihood is the same; the default ``joint`` is not
serialized, so existing specs and programs are unchanged.
Restrictions (issue #17): ``restrictions`` declares linear restrictions
on the states carried as pseudo-observations -- ``window_mean``: the mean
over a date window of a linear combination of state slots, observed as
``value`` with a fixed sd (a soft restriction; a small sd makes it nearly
exact). Each is carried by an accumulator state (macrotoolkit.accumulators)
that resets at the window start, so the transition becomes time-varying
(E6) and the pseudo-observation column is missing outside its observation
period (E7). Outputs read the structural states only. ``period_mean``
(issue #18): the mean over each listed calendar year of a linear
combination of state slots, observed at the year's last period -- a
temporal-aggregate tie -- with a target that is a constant or, per year,
the year's mean of an observable minus an external estimate held in an
``auxiliary`` data series (e.g. HLW-SV-V3a's tie of y* to mean(y) minus
the official output gap). One accumulator carries every year, reset at
each year's first period.
Nonlinearities beyond that one bilinear shape, regime switching, mixed
frequency, time-varying transitions and exact-diffuse initialization are
rejected with a message.
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_serializer, model_validator

from specs.schema.authored_structure import ModelStructure, ModelStructureError, compile_structure
from specs.schema.equations import (
    EquationSyntaxError,
    LinearityError,
    LagRef,
    MeanRef,
    canonical_equation,
    parameters_in,
    parse_expression,
)


# ---------------------------------------------------------------------------
# Priors (the menu the existing templates already stamp)
# ---------------------------------------------------------------------------


#: A truncation bound (issue #22): a number, a linear expression in OTHER
#: declared parameters (``"1 - rho2"``), or a list of those -- the
#: tightest applies (a lower bound is their max, an upper bound their min;
#: Stan ``fmax``/``fmin``).
Bound = Union[float, str, list[Union[float, str]]]


class NormalPrior(BaseModel):
    """``normal(mu, sd)``; ``lower``/``upper`` truncate through the Stan
    parameter constraint (lw_sv's ``a_r <upper=0>`` / ``b_y <lower=0>``
    pattern). The truncation restricts the support; its normalizing
    constant is not added (with fixed bounds it is a constant; with
    dependent bounds (issue #22) the prior is the product of the normals
    restricted to the joint region, whose normalizer is again one constant).
    The Python sampler draws by rejection on the joint region."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dist: Literal["normal"]
    mu: float
    sd: float = Field(gt=0)
    lower: Bound | None = None
    upper: Bound | None = None

    @model_validator(mode="after")
    def _bounds(self) -> "NormalPrior":
        for side in ("lower", "upper"):
            b = getattr(self, side)
            if isinstance(b, list) and not b:
                raise ValueError(f"normal prior {side} bound list is empty.")
            for term in (b if isinstance(b, list) else [b]):
                if isinstance(term, str):
                    try:
                        parse_expression(term)
                    except EquationSyntaxError as exc:
                        raise ValueError(f"normal prior {side} bound: {exc}") from None
        lo, up = _static_bound(self.lower, "lower"), _static_bound(self.upper, "upper")
        if lo is not None and up is not None and not lo < up:
            raise ValueError(f"normal prior bounds need lower < upper; got lower={self.lower}, upper={self.upper}.")
        return self


def _static_bound(b: "Bound | None", side: str) -> float | None:
    """The numeric part of a bound (``None`` when it has none)."""
    if b is None:
        return None
    nums = [float(t) for t in (b if isinstance(b, list) else [b]) if not isinstance(t, str)]
    if not nums:
        return None
    return max(nums) if side == "lower" else min(nums)


class InvGammaPrior(BaseModel):
    """Issue #22: ``inv_gamma(alpha, beta)`` (shape, scale) on a positive
    parameter -- a VARIANCE (a shock declared ``var:``), declared
    ``<lower=0>``. Sampled as 1 / Gamma(alpha, rate = beta)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dist: Literal["inv_gamma"]
    alpha: float = Field(gt=0)
    beta: float = Field(gt=0)


class HalfNormalPrior(BaseModel):
    """``half_normal(sd)`` = |N(0, sd^2)|, declared ``<lower=0>``."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["half_normal"]
    sd: float = Field(gt=0)


class BetaPrior(BaseModel):
    """``beta(a, b)`` on (0, 1)."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["beta"]
    a: float = Field(gt=0)
    b: float = Field(gt=0)


Prior = Annotated[Union[NormalPrior, HalfNormalPrior, BetaPrior, InvGammaPrior], Field(discriminator="dist")]


# ---------------------------------------------------------------------------
# Shocks, initial state, forecast rules
# ---------------------------------------------------------------------------


class LogVarDiffAnchor(BaseModel):
    """``mu_h0 = ln(fraction * Var(Delta series))`` -- the one data rule the
    hand families' anchors reduce to for an authored model (UCSV's equal
    split: fraction 1/4 for the transitory shock, 1/2 for the trend shock).
    Deterministic given the trimmed data; run identity covers the raw
    file, not the derived number (the established convention)."""

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["log_var_diff"]
    series: str
    fraction: float = Field(default=1.0, gt=0)


class LogVarAnchor(BaseModel):
    """Issue #22: ``mu_h0 = ln(Var(series))`` over the FIRST ``first``
    estimation rows, the sample variance (ddof = 1) of the levels --
    HLW-SV-V3a's start of the Phillips-curve log variance (ln var(p) over
    the first 40 quarters)."""

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["log_var"]
    series: str
    first: int = Field(gt=1)


class SvSpec(BaseModel):
    """Non-centered random-walk log-variance SV on one shock (the
    established block): ``h_t = h_{t-1} + sigma_h * nu_t``, ``h_0 ~
    N(mu_h0, h0_sd^2)``; h is log-VARIANCE (sd = exp(h/2)). Adds the
    prior-table entries ``sigma_h_<shock>`` (half_normal) and
    ``mu_h0_<shock>`` (normal with the given sd; mean = ``mu_h0``).

    Issue #22 (HLW-SV-V3a's form), both optional and omitted from the
    serialization when unused: ``h0: fixed`` makes ``h_0 = mu_h0`` exactly
    (no h_0 parameter, no ``mu_h0_<shock>`` prior entry); ``var_h`` (an
    inverse-gamma prior) puts the prior on the VARIANCE of the walk,
    parameter ``v_h_<shock>`` with ``sigma_h = sqrt(v_h)``, in place of
    the half-normal ``sigma_h``."""

    model_config = ConfigDict(extra="forbid")

    sigma_h: HalfNormalPrior = Field(default_factory=lambda: HalfNormalPrior(dist="half_normal", sd=0.2))
    h0_sd: float = Field(default=1.0, gt=0)
    mu_h0: float | LogVarDiffAnchor | LogVarAnchor = 0.0
    h0: Literal["random", "fixed"] = "random"
    var_h: InvGammaPrior | None = None

    @model_validator(mode="after")
    def _forms(self) -> "SvSpec":
        if self.var_h is not None and "sigma_h" in self.model_fields_set:
            raise ValueError("an SV block declares its walk's prior once: `sigma_h` (half-normal scale) or `var_h` (inverse-gamma variance).")
        if self.h0 == "fixed" and "h0_sd" in self.model_fields_set:
            raise ValueError("an SV block with `h0: fixed` has no h_0 prior; drop `h0_sd`.")
        return self

    @model_serializer(mode="wrap")
    def _omit_defaults(self, handler):
        """The #22 fields are not serialized at their defaults, so an SV
        block written before them keeps its identity (pinned)."""
        out = handler(self)
        if isinstance(out, dict):
            if out.get("h0") == "random":
                out.pop("h0", None)
            else:
                out.pop("h0_sd", None)  # unused with a fixed h_0 (and refused on re-load)
            if out.get("var_h") is None:
                out.pop("var_h", None)
            else:
                out.pop("sigma_h", None)  # unused with var_h (and refused on re-load)
        return out

    @property
    def scale_param_prefix(self) -> str:
        """``sigma_h`` (a half-normal scale) or ``v_h`` (an inverse-gamma variance)."""
        return "v_h" if self.var_h is not None else "sigma_h"


class ShockSpec(BaseModel):
    """Exactly one of ``sd`` (the name of a declared half_normal parameter
    carrying the constant scale), ``var`` (issue #22: the name of a declared
    positive parameter -- inverse-gamma or half-normal -- carrying the
    constant VARIANCE) or ``sv``."""

    model_config = ConfigDict(extra="forbid")

    sd: str | None = None
    var: str | None = None
    sv: SvSpec | None = None

    @model_validator(mode="after")
    def _one_of(self) -> "ShockSpec":
        if sum(x is not None for x in (self.sd, self.var, self.sv)) != 1:
            raise ValueError(
                "a shock declares exactly one of 'sd' (a half_normal parameter name), 'var' (a positive parameter "
                "carrying the variance) or 'sv' (an SV block)."
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_var(self, handler):
        out = handler(self)
        if isinstance(out, dict) and out.get("var") is None:
            out.pop("var", None)
        return out


class FirstObs(BaseModel):
    """Initial-state mean anchored at the first ESTIMATION-sample value
    of an observable (lw_sv's ``y*_0 ~ N(y_first, .)`` / UCSV's ``tau_0 ~
    N(pi_1, .)``)."""

    model_config = ConfigDict(extra="forbid")

    first_obs: str


class PresampleObs(BaseModel):
    """Issue #22: the value of an observable ``lag`` rows before the first
    estimation row (``lag`` = 1 is the last pre-sample row) --
    HLW-SV-V3a's y* slots start at y_{-1}, y_{-2}, y_{-3}."""

    model_config = ConfigDict(extra="forbid")

    presample: str
    lag: int = Field(ge=1)


class MeanDiffAnchor(BaseModel):
    """Issue #22: ``scale * mean(Delta series)`` over the FIRST ``first``
    estimation rows (the first difference reaches the last pre-sample row)
    -- HLW-SV-V3a's g start, 4 x the mean quarterly growth of y over the
    first 40 quarters."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mean_diff: str
    first: int = Field(gt=0)
    scale: float = 1.0


SlotMean = Union[float, FirstObs, PresampleObs, MeanDiffAnchor]


class SlotInit(BaseModel):
    """Issue #22: one slot's ``N(mean, sd^2)``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mean: SlotMean
    sd: float = Field(gt=0)


class InitialStateSpec(BaseModel):
    """``s_0 ~ N(mean, sd^2)``, applied to every slot of the state (the
    lag slots get the same marginal, a priori independent -- lw_sv's
    documented simplification, ``smoother.default_initial_state``).

    Issue #22: or ``slots`` -- one ``{mean, sd}`` per slot in slot order
    (the state, then its lags), still a priori independent; each mean a
    number, ``first_obs``, ``presample`` or ``mean_diff``."""

    model_config = ConfigDict(extra="forbid")

    mean: float | FirstObs | None = None
    sd: float | None = Field(default=None, gt=0)
    slots: list[SlotInit] | None = None

    @model_validator(mode="after")
    def _one_form(self) -> "InitialStateSpec":
        whole = self.mean is not None and self.sd is not None
        if self.slots is not None:
            if self.mean is not None or self.sd is not None:
                raise ValueError("an initial state gives either `mean`/`sd` (every slot) or `slots` (one per slot), not both.")
            if not self.slots:
                raise ValueError("initial state `slots` is empty.")
        elif not whole:
            raise ValueError("an initial state needs `mean` and `sd` (or, issue #22, `slots`).")
        return self

    @model_serializer(mode="wrap")
    def _omit_unused(self, handler):
        out = handler(self)
        if isinstance(out, dict):
            for key in ("mean", "sd", "slots"):
                if out.get(key) is None:
                    out.pop(key, None)
        return out

    def slot_inits(self, n_slots: int) -> list[SlotInit]:
        """One :class:`SlotInit` per slot."""
        if self.slots is not None:
            return list(self.slots)
        return [SlotInit(mean=self.mean, sd=self.sd) for _ in range(n_slots)]


class ForecastRule(BaseModel):
    """How an exogenous series continues out of sample (fan charts):
    ``last_value`` (hold), ``constant`` (``value``), or ``state_linear``
    (a linear combination of state slots, keys like ``"g[-1]"``) -- the
    engine's three rule classes."""

    model_config = ConfigDict(extra="forbid")

    rule: Literal["last_value", "constant", "state_linear"]
    value: float | None = None
    terms: dict[str, float] | None = None

    @model_validator(mode="after")
    def _fields(self) -> "ForecastRule":
        if self.rule == "constant" and self.value is None:
            raise ValueError("forecast rule 'constant' needs 'value'.")
        if self.rule == "state_linear" and not self.terms:
            raise ValueError("forecast rule 'state_linear' needs non-empty 'terms' ({'g[-1]': 1.0, ...}).")
        if self.rule == "last_value" and (self.value is not None or self.terms is not None):
            raise ValueError("forecast rule 'last_value' takes no 'value'/'terms'.")
        return self


_SLOT_KEY_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)(?:\[-(\d+)\])?$")


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_slot_key(key: str) -> tuple[str, int]:
    """``"g[-1]"`` -> ``("g", -1)``; ``"tau"`` -> ``("tau", 0)``."""
    m = _SLOT_KEY_RE.match(key.strip())
    if not m:
        raise ValueError(f"{key!r} is not a state-slot key; write 'name' or 'name[-k]'.")
    return m.group(1), -int(m.group(2) or 0)


class Equations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measurement: list[str] = Field(min_length=1)
    transition: list[str] = Field(default_factory=list)  # may be empty (S8 E0: a pure regression / VAR has no state)


# ---------------------------------------------------------------------------
# The options model = the model definition
# ---------------------------------------------------------------------------


class WindowMeanRestriction(BaseModel):
    """Issue #17: ``mean over [start, end] of sum_k of[k] * slot_k`` is
    observed as ``value`` with measurement sd ``sd`` (fixed, not
    estimated). ``start``/``end`` are dates (any string pandas parses,
    e.g. ``1985Q1`` or ``1985-01-01``) matched to the estimation rows,
    both inclusive; the window must lie inside the estimation sample.
    ``of`` maps state-slot keys (``z``, ``g[-1]``) to coefficients; a lag
    slot is read as carried, so the mean of ``g[-1]`` over 1992Q1..Q4 is
    the mean of ``g`` over 1991Q4..1992Q3. The restriction conditions the
    likelihood and the state draws; the prior predictive is unconditional.
    Bounds are matched to the estimation rows by period at the data's
    frequency (a year-quarter end bound covers the whole quarter)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["window_mean"]
    of: dict[str, float] = Field(min_length=1)
    start: str
    end: str
    value: float
    sd: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> "WindowMeanRestriction":
        if all(v == 0.0 for v in self.of.values()):
            raise ValueError("a window_mean restriction's `of` coefficients are all zero (it would observe a constant).")
        bounds = []
        for field, text in (("start", self.start), ("end", self.end)):
            try:
                import pandas as pd

                bounds.append(pd.Period(text, freq="D") if not re.match(r"^\d{4}Q[1-4]$", text.strip())
                              else pd.Period(text.strip(), freq="Q").asfreq("D", how="end" if field == "end" else "start"))
            except Exception:
                raise ValueError(f"window_mean {field} {text!r} is not a date (use \"1985Q1\" or \"1985-01-01\").") from None
        if bounds[0] > bounds[1]:
            raise ValueError(f"window_mean start {self.start!r} is after end {self.end!r}.")
        return self


class PeriodMeanTarget(BaseModel):
    """Issue #18: the per-year target ``mean over the year of mean_of``
    minus the year's value of the ``minus`` auxiliary series (omitted:
    nothing subtracted)."""

    model_config = ConfigDict(extra="forbid")

    mean_of: str
    minus: str | None = None


class PeriodMeanRestriction(BaseModel):
    """Issue #18: for each calendar year in ``years``, the mean over the
    year's periods of ``sum_k of[k] * slot_k`` is observed at the year's
    last period with sd ``sd`` -- as ``value`` (a constant) or as the
    ``target`` built from the data. Every listed year must lie wholly
    inside the estimation sample (all of its periods present)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["period_mean"]
    of: dict[str, float] = Field(min_length=1)
    period: Literal["year"] = "year"
    years: list[int] = Field(min_length=1)
    value: float | None = None
    target: PeriodMeanTarget | None = None
    sd: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> "PeriodMeanRestriction":
        if all(v == 0.0 for v in self.of.values()):
            raise ValueError("a period_mean restriction's `of` coefficients are all zero (it would observe a constant).")
        if (self.value is None) == (self.target is None):
            raise ValueError("a period_mean restriction needs exactly one of `value` (a constant) or `target` (from the data).")
        if len(set(self.years)) != len(self.years):
            raise ValueError(f"period_mean years has duplicates: {self.years!r}.")
        return self


Restriction = Annotated[Union[WindowMeanRestriction, PeriodMeanRestriction], Field(discriminator="kind")]


class AuthoredOptions(BaseModel):
    """``model.options`` for ``model.family: authored`` -- see the module
    docstring. After validation ``equations`` hold the CANONICAL strings
    and :attr:`structure` (excluded from serialization) the compiled
    layout."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["authored"] = "authored"
    name: str
    observables: list[str] = Field(min_length=1)
    exogenous: list[str] = Field(default_factory=list)
    equations: Equations
    parameters: dict[str, Prior] = Field(default_factory=dict)
    shocks: dict[str, ShockSpec]
    initial_state: dict[str, InitialStateSpec]
    forecast_rules: dict[str, ForecastRule] = Field(default_factory=dict)
    #: E7: observables whose data may have missing (empty) cells.
    missing: list[str] = Field(default_factory=list)
    #: Issue #17: linear restrictions on the states, as pseudo-observations.
    restrictions: dict[str, Restriction] = Field(default_factory=dict)
    #: Issue #18: data series used only by restrictions' targets (not in
    #: the model's equations); they may have empty cells.
    auxiliary: list[str] = Field(default_factory=list)
    #: Issue #24: observables/exogenous series whose cells may be EMPTY in the
    #: pre-sample rows (the rows before the first estimation row) only; the
    #: compile step rejects an empty cell the model actually reads.
    presample_missing: list[str] = Field(default_factory=list)
    #: Issue #25: the Kalman filter the program uses. ``joint`` (default):
    #: the shared core (one Cholesky-based update per period). ``sequential``:
    #: the observed rows one at a time (univariate filter); needs a diagonal
    #: R and loadings Z that do not vary with the data. Same likelihood.
    filter: Literal["joint", "sequential"] = "joint"

    _structure: ModelStructure | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _omit_empty_restrictions(self, handler):
        """An empty ``restrictions`` is not serialized, so a model without
        restrictions keeps the identity it had before they existed
        (pinned by tests/test_authored_hashes_pinned.py)."""
        out = handler(self)
        if isinstance(out, dict):
            for key in ("restrictions", "auxiliary", "presample_missing"):
                if not out.get(key):
                    out.pop(key, None)
            if out.get("filter") == "joint":  # issue #25: the default is not serialized
                out.pop("filter", None)
        return out

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model.options.name must be a non-empty label.")
        if any(ch in v for ch in "/\\"):
            raise ValueError(f"model.options.name {v!r} must not contain path separators.")
        return v

    @model_validator(mode="after")
    def _compile(self) -> "AuthoredOptions":
        try:
            structure = compile_structure(
                name=self.name,
                observables=list(self.observables),
                exogenous=list(self.exogenous),
                measurement=list(self.equations.measurement),
                transition=list(self.equations.transition),
                parameters=list(self.parameters),
                shocks={k: ({"sv": True} if v.sv is not None else {"sd": v.sd if v.sd is not None else v.var})
                        for k, v in self.shocks.items()},
            )
        except (EquationSyntaxError, LinearityError, ModelStructureError) as exc:
            raise ValueError(f"model.options (authored model {self.name!r}): {exc}") from None
        # Canonicalize the equations in place (formatting never reaches the hash).
        self.equations.measurement = [canonical_equation(e) for e in self.equations.measurement]
        self.equations.transition = [canonical_equation(e) for e in self.equations.transition]
        # Shock scales must be declared half_normal parameters.
        for sh, decl in self.shocks.items():
            if decl.sd is not None:
                prior = self.parameters.get(decl.sd)
                if prior is None:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sd = {decl.sd!r} is not a declared parameter; declare it under "
                        f"parameters as {{dist: half_normal, sd: <scale>}}."
                    )
                if not isinstance(prior, HalfNormalPrior):
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sd = {decl.sd!r} must be a half_normal parameter (a positive "
                        f"scale); got dist={prior.dist!r}."
                    )
            elif decl.var is not None:
                prior = self.parameters.get(decl.var)
                if prior is None:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].var = {decl.var!r} is not a declared parameter; declare it under "
                        f"parameters as {{dist: inv_gamma, alpha: <shape>, beta: <scale>}}."
                    )
                if not isinstance(prior, (InvGammaPrior, HalfNormalPrior)):
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].var = {decl.var!r} must be a positive parameter (inv_gamma or "
                        f"half_normal) carrying the variance; got dist={prior.dist!r}."
                    )
            else:
                anchor = decl.sv.mu_h0
                if isinstance(anchor, (LogVarDiffAnchor, LogVarAnchor)) and anchor.series not in self.observables:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sv.mu_h0.series = {anchor.series!r} is not an observable "
                        f"(the {anchor.anchor} anchor is computed from an observed series)."
                    )
        # Issue #22: dependent bounds reference other declared parameters, acyclically.
        deps = self.bound_dependencies()
        for name, refs in deps.items():
            bad = sorted(r for r in refs if r not in self.parameters or r == name)
            if bad:
                raise ValueError(
                    f"model.options.parameters[{name!r}]: a bound references {bad}, which must be other declared parameters."
                )
        self.parameter_order()  # raises on a cycle
        # Initial state: every state, nothing else.
        states = set(structure.state_names)
        missing = [s for s in structure.state_names if s not in self.initial_state]
        extra = [s for s in self.initial_state if s not in states]
        if missing or extra:
            raise ValueError(
                f"model.options.initial_state must give mean/sd for every state and nothing else: missing {missing}, "
                f"unknown {extra} (states: {list(structure.state_names)}). The KF takes an explicit (xi00, P00); there is no diffuse hack."
            )
        for s, init in self.initial_state.items():
            n_slots = sum(1 for name, _ in structure.state_labels if name == s)
            if init.slots is not None and len(init.slots) != n_slots:
                raise ValueError(
                    f"model.options.initial_state[{s!r}].slots gives {len(init.slots)} slot(s); state {s!r} has {n_slots} "
                    f"({[f'{n}[{o}]' if o else n for n, o in structure.state_labels if n == s]})."
                )
            for slot in init.slot_inits(n_slots):
                series = _slot_mean_series(slot.mean)
                if series is not None and series not in self.observables:
                    raise ValueError(f"model.options.initial_state[{s!r}]: {series!r} (in a slot mean) is not an observable.")
        # Forecast rules: exogenous series only; state_linear terms must be real slots.
        for name, rule in self.forecast_rules.items():
            if name not in self.exogenous:
                raise ValueError(f"model.options.forecast_rules[{name!r}]: not an exogenous series ({list(self.exogenous)}).")
            if rule.rule == "state_linear":
                for key in rule.terms or {}:
                    try:
                        label = parse_slot_key(key)
                    except ValueError as exc:
                        raise ValueError(f"model.options.forecast_rules[{name!r}].terms: {exc}") from None
                    if label not in structure.state_labels:
                        raise ValueError(
                            f"model.options.forecast_rules[{name!r}].terms key {key!r} is not a state slot; "
                            f"slots: {[f'{n}[{o}]' if o else n for n, o in structure.state_labels]}."
                        )
        # E7: observables that may be missing are measured, never used as data.
        if len(set(self.missing)) != len(self.missing):
            raise ValueError(f"model.options.missing has duplicate entries: {self.missing!r}.")
        for name in self.missing:
            if name not in self.observables:
                raise ValueError(f"model.options.missing: {name!r} is not an observable ({list(self.observables)}).")
            uses = [
                (f"{fb[1]}[-{fb[2]}]" if fb[0] == "obs_lag" else "mean(" + ", ".join(f"{fb[1]}[-{k}]" for k in fb[2]) + ")")
                for fb in structure.feedback_map
                if fb[0] in ("obs_lag", "obs_lag_mean") and fb[1] == name
            ]
            uses += [f"initial_state[{s!r}] (a slot mean)" for s, init in self.initial_state.items()
                     if any(_slot_mean_series(m) == name for m in ([init.mean] if init.slots is None else [x.mean for x in init.slots]))]
            uses += [f"shocks[{sh!r}].sv.mu_h0 ({decl.sv.mu_h0.anchor})" for sh, decl in self.shocks.items()
                     if decl.sv is not None and isinstance(decl.sv.mu_h0, (LogVarDiffAnchor, LogVarAnchor))
                     and decl.sv.mu_h0.series == name]
            if uses:
                raise ValueError(
                    f"model.options.missing: observable {name!r} may have missing cells, so it cannot enter the model as "
                    f"data; it is used as {uses}. A missing cell is skipped by the filter's row selection (E7), but a "
                    f"regressor, an initial-state anchor or an SV anchor would need its value."
                )
        # Issue #24: pre-sample gaps are declared on mapped model series only.
        if len(set(self.presample_missing)) != len(self.presample_missing):
            raise ValueError(f"model.options.presample_missing has duplicate entries: {self.presample_missing!r}.")
        for name in self.presample_missing:
            if name not in self.observables and name not in self.exogenous:
                raise ValueError(
                    f"model.options.presample_missing: {name!r} is neither an observable {list(self.observables)} "
                    f"nor an exogenous series {list(self.exogenous)}."
                )
        # Issue #18: auxiliary series are data-only and must be used.
        clash = set(self.auxiliary) & (set(self.observables) | set(self.exogenous))
        if clash or len(set(self.auxiliary)) != len(self.auxiliary):
            raise ValueError(f"model.options.auxiliary {self.auxiliary!r}: duplicates, or names that are observables/exogenous ({sorted(clash)}).")
        used = {res.target.minus for res in self.restrictions.values()
                if isinstance(res, PeriodMeanRestriction) and res.target is not None and res.target.minus is not None}
        for rname, res in self.restrictions.items():
            if isinstance(res, PeriodMeanRestriction) and res.target is not None:
                if res.target.mean_of not in self.observables:
                    raise ValueError(f"model.options.restrictions[{rname!r}].target.mean_of {res.target.mean_of!r} is not an observable.")
                if res.target.minus is not None and res.target.minus not in self.auxiliary:
                    raise ValueError(
                        f"model.options.restrictions[{rname!r}].target.minus {res.target.minus!r} is not declared under "
                        f"`auxiliary` (the data series holding the external estimate)."
                    )
        unused = [a for a in self.auxiliary if a not in used]
        if unused:
            raise ValueError(f"model.options.auxiliary {unused!r} is not used by any restriction target.")
        # Issue #17: restrictions load state slots that exist.
        for rname, res in self.restrictions.items():
            if not _IDENT_RE.match(rname):
                raise ValueError(f"model.options.restrictions: name {rname!r} must be an identifier (letters, digits, _).")
            for key in res.of:
                try:
                    label = parse_slot_key(key)
                except ValueError as exc:
                    raise ValueError(f"model.options.restrictions[{rname!r}].of: {exc}") from None
                if label not in structure.state_labels:
                    raise ValueError(
                        f"model.options.restrictions[{rname!r}].of key {key!r} is not a state slot; "
                        f"slots: {[f'{n}[{o}]' if o else n for n, o in structure.state_labels]}."
                    )
        self._structure = structure
        return self

    @property
    def structure(self) -> ModelStructure:
        """The compiled structural layout (not serialized)."""
        assert self._structure is not None
        return self._structure

    # --- the prior table -----------------------------------------------
    def prior_table(self) -> dict[str, dict[str, Any]]:
        """The family-style DEFAULT prior table: ``{name: {dist, ...}}``
        for every declared parameter plus, per SV shock, ``sigma_h_<s>``
        and ``mu_h0_<s>`` (mean = the anchor, so only ``sd`` is a stamped
        field -- lw_sv/ucsv's convention). Truncation bounds are structure
        (see :meth:`bounds`), not prior fields."""
        table: dict[str, dict[str, Any]] = {}
        for name, prior in self.parameters.items():
            entry = prior.model_dump()
            entry.pop("lower", None)
            entry.pop("upper", None)
            table[name] = entry
        for sh, decl in self.shocks.items():
            if decl.sv is not None:
                if decl.sv.var_h is not None:  # issue #22: inverse-gamma on the walk's variance
                    table[f"v_h_{sh}"] = decl.sv.var_h.model_dump()
                else:
                    table[f"sigma_h_{sh}"] = decl.sv.sigma_h.model_dump()
                if decl.sv.h0 == "random":
                    table[f"mu_h0_{sh}"] = {"dist": "normal", "sd": decl.sv.h0_sd}
        return table

    def bounds(self) -> dict[str, tuple[Any, Any]]:
        """Per parameter ``(lower, upper)`` constraint (None = unbounded);
        half_normal and inv_gamma are ``(0, None)``, beta ``(0, 1)``. A
        bound that references other parameters (issue #22) is a TUPLE of
        its terms (numbers and expression strings; the tightest applies);
        a purely numeric one is a float as before."""
        out: dict[str, tuple[Any, Any]] = {}
        for name, prior in self.parameters.items():
            if isinstance(prior, NormalPrior):
                out[name] = (_bound_value(prior.lower, "lower"), _bound_value(prior.upper, "upper"))
            elif isinstance(prior, (HalfNormalPrior, InvGammaPrior)):
                out[name] = (0.0, None)
            else:
                out[name] = (0.0, 1.0)
        for sh, decl in self.shocks.items():
            if decl.sv is not None:
                out[f"{decl.sv.scale_param_prefix}_{sh}"] = (0.0, None)
        return out

    def bound_dependencies(self) -> dict[str, set[str]]:
        """Issue #22: per parameter, the parameters its bounds reference."""
        out: dict[str, set[str]] = {}
        for name, prior in self.parameters.items():
            if not isinstance(prior, NormalPrior):
                continue
            refs: set[str] = set()
            for b in (prior.lower, prior.upper):
                for term in (b if isinstance(b, list) else [b]):
                    if isinstance(term, str):
                        expr = parse_expression(term)
                        if _has_series_ref(expr):
                            raise ValueError(f"model.options.parameters[{name!r}]: bound {term!r} may not reference lagged series.")
                        refs |= parameters_in(expr)
            if refs:
                out[name] = refs
        return out

    def parameter_order(self) -> list[str]:
        """The declared parameters in declaration order, moved only as far
        as a dependent bound needs (a parameter after those its bounds
        reference; Stan declares them in this order). Without dependent
        bounds it is the declaration order itself."""
        deps = self.bound_dependencies()
        names = list(self.parameters)
        placed: list[str] = []
        pending = list(names)
        while pending:
            for name in pending:
                if deps.get(name, set()) <= set(placed):
                    placed.append(name)
                    pending.remove(name)
                    break
            else:
                raise ValueError(f"model.options.parameters: the dependent bounds of {pending} form a cycle.")
        return placed


def _bound_value(b: "Bound | None", side: str):
    """A bound as :meth:`AuthoredOptions.bounds` reports it: ``None``, a
    float (purely numeric; a list collapses to its tightest number), or a
    tuple of terms when an expression is present."""
    if b is None:
        return None
    terms = b if isinstance(b, list) else [b]
    if any(isinstance(t, str) for t in terms):
        return tuple(t if isinstance(t, str) else float(t) for t in terms)
    return _static_bound(b, side)


def _has_series_ref(expr) -> bool:
    from specs.schema.equations import Add, Div, Mul, Neg, Sub

    if isinstance(expr, (LagRef, MeanRef)):
        return True
    if isinstance(expr, Neg):
        return _has_series_ref(expr.operand)
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return _has_series_ref(expr.left) or _has_series_ref(expr.right)
    return False


def _slot_mean_series(mean) -> str | None:
    """The observable a slot mean reads, if any (issue #22)."""
    if isinstance(mean, FirstObs):
        return mean.first_obs
    if isinstance(mean, PresampleObs):
        return mean.presample
    if isinstance(mean, MeanDiffAnchor):
        return mean.mean_diff
    return None


class ThinSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thin: int = Field(gt=0, description="Use every k-th posterior draw; must be >= 1.")


class AuthoredOutputs(BaseModel):
    """``outputs:`` for authored models -- the ucsv field set (no
    family-specific forecast option: exogenous forecast rules are part of
    the model definition)."""

    model_config = ConfigDict(extra="forbid")

    horizon: int = Field(default=12, ge=1)
    irf_horizon: int = Field(default=20, ge=1)
    irf_vol_reference: Literal["end_of_sample", "sample_mean"] = "end_of_sample"
    #: S9 E4: for a model with data-dependent loadings the IRFs are
    #: conditional on the coefficient state at a reference date; these ISO
    #: dates (estimation rows) select them -- empty = the last estimation
    #: row. Ignored for a model without products.
    irf_dates: list[str] = Field(default_factory=list)
    smoother_draws: Literal["all"] | ThinSpec = "all"
    prior_predictive_draws: int = Field(default=200, ge=1)


def required_mapping(options: AuthoredOptions) -> tuple[str, ...]:
    """The ``data.mapping`` keys an authored model needs: its observables
    exogenous and auxiliary series (the registry's
    ``dynamic_required_mapping``)."""
    return tuple(options.observables) + tuple(options.exogenous) + tuple(options.auxiliary)


def missing_allowed(options: AuthoredOptions) -> tuple[str, ...]:
    """The ``data.mapping`` keys whose data may have empty cells (E7): the
    model's declared ``missing`` observables (the registry's
    ``missing_allowed``), and the auxiliary series (issue #18: an external
    estimate is present only in the periods it covers), and the
    ``presample_missing`` series (issue #24: empty cells in pre-sample rows
    only; ``CompiledModel.series_arrays`` enforces that)."""
    return tuple(options.missing) + tuple(options.auxiliary) + tuple(options.presample_missing)
