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
(normal with optional truncation bounds, half_normal, beta; and, since
E7/IG, inv_gamma(df, mode) on a shock's VARIANCE; since E8, a normal
truncated at 0 on a shock's sd). Since E8 a block of STATE shocks may
share a full covariance matrix (``shock_blocks``) under a joint
inverse-Wishart (df, mode) prior; shocks are otherwise orthogonal.
A STATE multiplied by a lagged observable, a ``mean()`` of one
observable or an exogenous series (S9 E4: a time-varying coefficient,
compiled to a data-dependent loading ``Z_t``) is allowed in a measurement
equation. MISSING observations (E7) are allowed in the observables listed
under ``missing_observables`` (row-selection Kalman filter), provided they
are not fed back as regressors. Nonlinearities beyond that one bilinear
shape, regime switching, mixed frequency, time-varying transitions and
exact-diffuse initialization are rejected with a message.
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_serializer, model_validator

from specs.schema.authored_structure import ModelStructure, ModelStructureError, compile_structure
from specs.schema.equations import EquationSyntaxError, LinearityError, canonical_equation


# ---------------------------------------------------------------------------
# Priors (the menu the existing templates already stamp)
# ---------------------------------------------------------------------------


class NormalPrior(BaseModel):
    """``normal(mu, sd)``; ``lower``/``upper`` truncate through the Stan
    parameter constraint (lw_sv's ``a_r <upper=0>`` / ``b_y <lower=0>``
    pattern -- the density is renormalized by Stan, sampled by rejection
    on the Python side)."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["normal"]
    mu: float
    sd: float = Field(gt=0)
    lower: float | None = None
    upper: float | None = None

    @model_validator(mode="after")
    def _bounds(self) -> "NormalPrior":
        if self.lower is not None and self.upper is not None and not self.lower < self.upper:
            raise ValueError(f"normal prior bounds need lower < upper; got lower={self.lower}, upper={self.upper}.")
        return self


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


class InvGammaPrior(BaseModel):
    """``inv_gamma(df, mode)`` -- an inverse-gamma prior on the VARIANCE
    ``sigma^2`` of a shock whose declared parameter is its standard
    deviation ``sigma`` (DECISIONS.md 2026-12-05, E7/IG). Parameterised as
    the Del Negro, Giannone, Giannoni & Tambalotti world-real-rate package
    states its trend-innovation prior -- degrees of freedom and a MODE of
    the variance (e.g. ``df: 100, mode: 0.01``) -- and it is exactly the
    scalar case of that package's inverse-Wishart: IW_p(df, S) with scale
    ``S = mode * (df + p + 1)`` (``CovarianceDraw.m``: "From mode to
    scale") at ``p = 1`` is ``IG(alpha = df/2, beta = S/2)``, i.e.

        alpha = df / 2,    beta = mode * (df + 2) / 2,

    whose mode ``beta / (alpha + 1)`` is ``mode`` exactly. The prior is
    centred AWAY from zero (density -> 0 as sigma^2 -> 0), unlike
    half_normal. Stan: ``target += inv_gamma_lpdf(square(sigma) | alpha,
    beta) + log(2 * sigma)`` (the Jacobian of sigma -> sigma^2), the
    parameter declared ``<lower=0>``. Allowed only as a shock's ``sd``
    parameter (its square is the shock variance)."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["inv_gamma"]
    df: float = Field(gt=0)
    mode: float = Field(gt=0)

    @property
    def alpha(self) -> float:
        return inv_gamma_alpha_beta(self.df, self.mode)[0]

    @property
    def beta(self) -> float:
        return inv_gamma_alpha_beta(self.df, self.mode)[1]


def inv_gamma_alpha_beta(df: float, mode: float) -> tuple[float, float]:
    """``(alpha, beta)`` of Stan's ``inv_gamma(alpha, beta)`` for a variance
    prior given as (degrees of freedom, mode): the p = 1 inverse-Wishart
    ``IW(df, mode * (df + 2))`` -- ``alpha = df/2``, ``beta = mode*(df+2)/2``
    (see :class:`InvGammaPrior`)."""
    df = float(df)
    mode = float(mode)
    return df / 2.0, mode * (df + 2.0) / 2.0


Prior = Annotated[Union[NormalPrior, HalfNormalPrior, BetaPrior, InvGammaPrior], Field(discriminator="dist")]

#: Priors a constant-scale shock's ``sd`` parameter may carry: half_normal
#: (the S7 default), inv_gamma on its variance (E7/IG), or (E8) a normal
#: truncated at 0 -- ``{dist: normal, mu, sd, lower: 0}``, checked by
#: :func:`is_truncated_normal_scale`.
SCALE_PRIORS = (HalfNormalPrior, InvGammaPrior, NormalPrior)


def is_truncated_normal_scale(prior) -> bool:
    """E8: a normal prior usable on a shock's ``sd`` -- truncated at exactly
    0 from below and nowhere above (lw_sv's centred trend-scale prior,
    commit 9532a6f: ``real<lower=0> s; s ~ normal(mu, sd);``)."""
    return isinstance(prior, NormalPrior) and prior.lower == 0.0 and prior.upper is None


# ---------------------------------------------------------------------------
# E8: the inverse-Wishart (df, mode) prior on a block's covariance matrix
# ---------------------------------------------------------------------------


def _cholesky(mat: list[list[float]]) -> list[list[float]] | None:
    """Plain-Python Cholesky factor (lower), or ``None`` when ``mat`` is not
    positive definite (the schema layer stays numpy-free)."""
    p = len(mat)
    L = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i + 1):
            s = mat[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if not s > 0.0:
                    return None
                L[i][j] = s**0.5
            else:
                L[i][j] = s / L[j][j]
    return L


def inv_wishart_mode_matrix(mode) -> list[list[float]]:
    """The mode as a p x p matrix (a vector is the diagonal)."""
    if mode and not isinstance(mode[0], (list, tuple)):
        p = len(mode)
        return [[float(mode[i]) if i == j else 0.0 for j in range(p)] for i in range(p)]
    return [[float(v) for v in row] for row in mode]


def inv_wishart_scale(df: float, mode) -> list[list[float]]:
    """The scale ``S`` of Stan's ``inv_wishart(df, S)`` for a covariance
    prior given as (degrees of freedom, MODE matrix): ``S = mode * (df + p +
    1)`` -- the Del Negro et al. package's "from mode to scale"
    (``CovarianceDraw.m``), whose IW_p(df, S) density has its mode at
    ``S / (df + p + 1) = mode``. Entry by entry ``m * (df + p + 1)`` in
    float64; the Python sampler and the Stan stamp both use these numbers.
    At p = 1 this is ``2 * beta`` of :func:`inv_gamma_alpha_beta`."""
    M = inv_wishart_mode_matrix(mode)
    c = float(df) + float(len(M)) + 1.0
    return [[v * c for v in row] for row in M]


def inv_wishart_scale_of(entry) -> list[list[float]]:
    """``S`` of Stan's ``inv_wishart(df, S)`` from a prior entry in either
    form: ``{df, mode}`` (S = mode * (df + p + 1), :func:`inv_wishart_scale`)
    or Primiceri's ``{df, scale}`` (S given directly; its mode is
    ``S / (df + p + 1)``)."""
    if entry.get("scale") is not None:
        return inv_wishart_mode_matrix(entry["scale"])
    return inv_wishart_scale(entry["df"], entry["mode"])


class InvWishartPrior(BaseModel):
    """``inv_wishart`` on the covariance matrix of a shock block (E8,
    DECISIONS.md 2026-12-05), in exactly one of two forms:

    - ``{df, mode}`` (the Del Negro et al. package's): IW_p(df, S) with ``S
      = mode * (df + p + 1)`` (:func:`inv_wishart_scale`), so ``mode`` is
      exactly the density's mode;
    - ``{df, scale}`` (Primiceri 2005's ``IW(S, df)``, e.g. ``S = k_Q^2 *
      tau * V(B_OLS)``, ``df = tau``): ``S`` given directly; the implied
      mode is ``S / (df + p + 1)``.

    ``mode``/``scale`` is a length-p vector of positive numbers (a diagonal)
    or a symmetric positive-definite p x p matrix; ``df > p - 1``. The p = 1
    mode form is the ``inv_gamma(df, mode)`` prior on that variance. The
    form not used is omitted from the serialization."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["inv_wishart"]
    df: float = Field(gt=0)
    mode: Union[list[float], list[list[float]], None] = None
    scale: Union[list[float], list[list[float]], None] = None

    @model_serializer(mode="wrap")
    def _omit_unused_form(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for k in ("mode", "scale"):
                if data.get(k) is None:
                    data.pop(k, None)
        return data

    @model_validator(mode="after")
    def _shape(self) -> "InvWishartPrior":
        if (self.mode is None) == (self.scale is None):
            raise ValueError("an inv_wishart prior gives exactly one of 'mode' (the Del Negro form) or 'scale' (Primiceri's IW(S, df) form).")
        validate_inv_wishart(self.df, self.matrix, what=self.form)
        return self

    @property
    def form(self) -> str:
        return "mode" if self.mode is not None else "scale"

    @property
    def matrix(self):
        return self.mode if self.mode is not None else self.scale

    @property
    def p(self) -> int:
        return len(self.matrix)


def validate_inv_wishart(df, mode, p: int | None = None, where: str = "inv_wishart prior", what: str = "mode") -> None:
    """Shape / support rules for (df, mode) -- or (df, scale) with ``what =
    "scale"``; ``p`` (when given) is the block size the matrix must match."""
    import math

    if not isinstance(mode, (list, tuple)) or not mode:
        raise ValueError(f"{where}: {what} must be a non-empty list (a diagonal) or a list of rows (a matrix); got {mode!r}.")
    is_matrix = isinstance(mode[0], (list, tuple))
    if is_matrix:
        q = len(mode)
        if any(not isinstance(r, (list, tuple)) or len(r) != q for r in mode):
            raise ValueError(f"{where}: a matrix {what} must be square (a list of {q} rows of {q} numbers); got {mode!r}.")
        M = [[float(v) for v in r] for r in mode]
        if any(not math.isfinite(v) for r in M for v in r):
            raise ValueError(f"{where}: {what} entries must be finite; got {mode!r}.")
        if any(M[i][j] != M[j][i] for i in range(q) for j in range(i)):
            raise ValueError(f"{where}: a matrix {what} must be exactly symmetric; got {mode!r}.")
        if _cholesky(M) is None:
            raise ValueError(f"{where}: the {what} matrix must be positive definite; got {mode!r}.")
    else:
        q = len(mode)
        if any(isinstance(v, (list, tuple)) for v in mode):
            raise ValueError(f"{where}: {what} mixes numbers and rows; got {mode!r}.")
        if any(not (math.isfinite(float(v)) and float(v) > 0.0) for v in mode):
            raise ValueError(f"{where}: a diagonal {what} needs finite variances > 0; got {mode!r}.")
    if p is not None and q != p:
        raise ValueError(f"{where}: the {what} is {q} x {q} but the block has {p} shocks.")
    if not float(df) > q - 1:
        raise ValueError(f"{where}: df must exceed p - 1 = {q - 1} (the inverse-Wishart's support); got df={df}.")


class ShockBlock(BaseModel):
    """E8: a block of STATE shocks with a full covariance matrix under a
    joint inverse-Wishart prior. ``shocks`` fixes the matrix order; each
    member is declared in ``model.options.shocks`` as ``{block: <name>}``."""

    model_config = ConfigDict(extra="forbid")

    shocks: list[str] = Field(min_length=1)
    prior: InvWishartPrior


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


class SvSpec(BaseModel):
    """Non-centered random-walk log-variance SV on one shock (the
    established block): ``h_t = h_{t-1} + sigma_h * nu_t``, ``h_0 ~
    N(mu_h0, h0_sd^2)``; h is log-VARIANCE (sd = exp(h/2)). Adds the
    prior-table entries ``sigma_h_<shock>`` (half_normal) and
    ``mu_h0_<shock>`` (normal with the given sd; mean = ``mu_h0``)."""

    model_config = ConfigDict(extra="forbid")

    sigma_h: HalfNormalPrior = Field(default_factory=lambda: HalfNormalPrior(dist="half_normal", sd=0.2))
    h0_sd: float = Field(default=1.0, gt=0)
    mu_h0: float | LogVarDiffAnchor = 0.0


class ShockSpec(BaseModel):
    """Exactly one of ``sd`` (the name of a declared half_normal, inv_gamma
    or truncated-normal parameter carrying the constant scale), ``sv``, or
    (E8) ``block`` (the name of a ``shock_blocks`` entry: the shock is a
    member of a correlated block with a joint inverse-Wishart prior)."""

    model_config = ConfigDict(extra="forbid")

    sd: str | None = None
    sv: SvSpec | None = None
    #: E8. ``None`` is OMITTED from the serialization (see
    #: :meth:`_omit_no_block`), so every pre-E8 shock keeps its canonical form.
    block: str | None = None

    @model_serializer(mode="wrap")
    def _omit_no_block(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get("block") is None:
            data.pop("block", None)
        return data

    @model_validator(mode="after")
    def _one_of(self) -> "ShockSpec":
        if sum(v is not None for v in (self.sd, self.sv, self.block)) != 1:
            raise ValueError(
                "a shock declares exactly one of 'sd' (a half_normal parameter name), 'sv' (an SV block) or "
                "'block' (the name of a shock_blocks entry)."
            )
        return self


class FirstObs(BaseModel):
    """Initial-state mean anchored at the first ESTIMATION-sample value
    of an observable (lw_sv's ``y*_0 ~ N(y_first, .)`` / UCSV's ``tau_0 ~
    N(pi_1, .)``)."""

    model_config = ConfigDict(extra="forbid")

    first_obs: str


class InitialStateSpec(BaseModel):
    """``s_0 ~ N(mean, sd^2)``, applied to every slot of the state (the
    lag slots get the same marginal, a priori independent -- lw_sv's
    documented simplification, ``smoother.default_initial_state``)."""

    model_config = ConfigDict(extra="forbid")

    mean: float | FirstObs
    sd: float = Field(gt=0)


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
    #: E7: observables that may have MISSING values in the data (the
    #: row-selection Kalman filter, ``kalman_loglik_tv_missing.stan``).
    #: Empty (the default) = complete data required, exactly as before; an
    #: empty list is OMITTED from the serialization (see
    #: :meth:`_omit_empty_missing`), so every pre-E7 spec keeps its
    #: canonical form, rendered program and run id byte-identically. An
    #: observable listed here must not feed the regressor matrix (a lag or
    #: a ``mean()`` of it) -- the regressor at a missing period would not
    #: exist -- and must not anchor an SV ``log_var_diff``.
    missing_observables: list[str] = Field(default_factory=list)
    #: E8: blocks of STATE shocks with a full covariance matrix under a joint
    #: inverse-Wishart (df, mode) prior (:class:`ShockBlock`). Empty (the
    #: default) = every shock orthogonal, exactly as before; an empty mapping
    #: is OMITTED from the serialization, so every pre-E8 spec keeps its
    #: canonical form, rendered program and run id.
    shock_blocks: dict[str, ShockBlock] = Field(default_factory=dict)

    _structure: ModelStructure | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _omit_empty_missing(self, handler):
        data = handler(self)
        if isinstance(data, dict) and not data.get("missing_observables"):
            data.pop("missing_observables", None)
        if isinstance(data, dict) and not data.get("shock_blocks"):
            data.pop("shock_blocks", None)
        return data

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
                shocks={k: ({"sv": True} if v.sv is not None else {"block": v.block} if v.block is not None else {"sd": v.sd})
                        for k, v in self.shocks.items()},
                shock_blocks={b: list(blk.shocks) for b, blk in self.shock_blocks.items()},
            )
        except (EquationSyntaxError, LinearityError, ModelStructureError) as exc:
            raise ValueError(f"model.options (authored model {self.name!r}): {exc}") from None
        # Canonicalize the equations in place (formatting never reaches the hash).
        self.equations.measurement = [canonical_equation(e) for e in self.equations.measurement]
        self.equations.transition = [canonical_equation(e) for e in self.equations.transition]
        # Shock scales must be declared half_normal (or, E7/IG, inv_gamma-on-the-variance) parameters.
        scale_params: set[str] = set()
        for sh, decl in self.shocks.items():
            if decl.sd is not None:
                scale_params.add(decl.sd)
                prior = self.parameters.get(decl.sd)
                if prior is None:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sd = {decl.sd!r} is not a declared parameter; declare it under "
                        f"parameters as {{dist: half_normal, sd: <scale>}} or {{dist: inv_gamma, df: <df>, mode: <variance mode>}}."
                    )
                if not isinstance(prior, SCALE_PRIORS) or (isinstance(prior, NormalPrior) and not is_truncated_normal_scale(prior)):
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sd = {decl.sd!r} must be a half_normal parameter (a positive "
                        f"scale), an inv_gamma prior on its variance, or a normal truncated at 0 "
                        f"({{dist: normal, mu, sd, lower: 0}}, no upper); got "
                        f"{prior.model_dump(exclude_none=True)!r}."
                    )
            elif decl.block is not None:
                continue  # E8: the block's joint prior (checked below)
            else:
                anchor = decl.sv.mu_h0
                if isinstance(anchor, LogVarDiffAnchor) and anchor.series not in self.observables:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sv.mu_h0.series = {anchor.series!r} is not an observable "
                        f"(the log_var_diff anchor is computed from an observed series)."
                    )
        for name, prior in self.parameters.items():
            if isinstance(prior, InvGammaPrior) and name not in scale_params:
                raise ValueError(
                    f"model.options.parameters[{name!r}]: an inv_gamma prior is a prior on a shock VARIANCE and may only "
                    f"be declared on a parameter used as some shock's 'sd' (its square is the variance); {name!r} is not."
                )
        # E8: each block's inverse-Wishart mode matches the block size.
        for b, blk in self.shock_blocks.items():
            validate_inv_wishart(blk.prior.df, blk.prior.matrix, p=len(blk.shocks), where=f"model.options.shock_blocks[{b!r}].prior",
                                 what=blk.prior.form)
        # E7: missing observables -- observables only, not fed back as regressors, not SV anchors.
        if len(set(self.missing_observables)) != len(self.missing_observables):
            raise ValueError(f"model.options.missing_observables lists a name twice: {self.missing_observables}.")
        for o in self.missing_observables:
            if o not in self.observables:
                raise ValueError(
                    f"model.options.missing_observables: {o!r} is not an observable ({list(self.observables)}); only "
                    f"observables may have missing values (exogenous series must be complete)."
                )
        if self.missing_observables:
            fed_back = sorted({t[1] for t in structure.feedback_map if t[0] in ("obs_lag", "obs_lag_mean")} & set(self.missing_observables))
            if fed_back:
                raise ValueError(
                    f"model.options.missing_observables: {fed_back} also enter the regressor matrix as lags/means of "
                    f"themselves -- at a missing period that regressor would not exist. Missing observations are supported "
                    f"for observables that are not fed back (carry the dynamics in a state instead)."
                )
            for sh, decl in self.shocks.items():
                anchor = decl.sv.mu_h0 if decl.sv is not None else None
                if isinstance(anchor, LogVarDiffAnchor) and anchor.series in self.missing_observables:
                    raise ValueError(
                        f"model.options.shocks[{sh!r}].sv.mu_h0: the log_var_diff anchor series {anchor.series!r} is "
                        f"listed in missing_observables; give mu_h0 as a number."
                    )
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
            if isinstance(init.mean, FirstObs) and init.mean.first_obs not in self.observables:
                raise ValueError(f"model.options.initial_state[{s!r}].mean.first_obs = {init.mean.first_obs!r} is not an observable.")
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
                table[f"sigma_h_{sh}"] = decl.sv.sigma_h.model_dump()
                table[f"mu_h0_{sh}"] = {"dist": "normal", "sd": decl.sv.h0_sd}
        # E8: one entry per shock block, {dist: inv_wishart, df, mode}; df and
        # mode are overridable fields (re-validated by CompiledModel.resolve_priors).
        for b, blk in self.shock_blocks.items():
            table[b] = blk.prior.model_dump()
        return table

    def bounds(self) -> dict[str, tuple[float | None, float | None]]:
        """Per parameter ``(lower, upper)`` constraint (None = unbounded);
        half_normal and inv_gamma are ``(0, None)``, beta ``(0, 1)``."""
        out: dict[str, tuple[float | None, float | None]] = {}
        for name, prior in self.parameters.items():
            if isinstance(prior, NormalPrior):
                out[name] = (prior.lower, prior.upper)
            elif isinstance(prior, (HalfNormalPrior, InvGammaPrior)):
                out[name] = (0.0, None)
            else:
                out[name] = (0.0, 1.0)
        for sh, decl in self.shocks.items():
            if decl.sv is not None:
                out[f"sigma_h_{sh}"] = (0.0, None)
        return out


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
    and exogenous series (the registry's ``dynamic_required_mapping``)."""
    return tuple(options.observables) + tuple(options.exogenous)


def missing_allowed(options: AuthoredOptions) -> tuple[str, ...]:
    """The ``data.mapping`` keys that may hold missing values (E7): the
    model's ``missing_observables`` (the registry's
    ``dynamic_missing_allowed``)."""
    return tuple(options.missing_observables)
