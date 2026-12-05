"""Notebook helpers for authoring (S7): tiny constructors that build the
SAME plain dicts the YAML form carries (``specs/schema/authored.py``), so
a model authored in Python and one loaded from YAML validate to the same
``AuthoredOptions`` and therefore the same run identity. Nothing here is a
second spec: :class:`Model` is a convenience over the options dict, and
``mtk.spec("authored", options=model, data=...)`` accepts it directly.

    from macrotoolkit import authoring as au
    model = au.Model(
        "uc_gap",
        observables=["y", "pi"],
        measurement=["y = ystar + c + e_y", "pi = b_pi*pi[-1] + (1 - b_pi)*mean(pi[-2], pi[-3], pi[-4]) + b_y*c[-1] + e_pi"],
        transition=["ystar = ystar[-1] + 0.25*g[-1] + eta_ystar", "g[-1] = g[-2] + eta_g", "c = a1*c[-1] + a2*c[-2] + eta_c"],
        parameters={"a1": au.normal(1.2, 0.3), "b_y": au.normal(0.15, 0.1, lower=0), "sigma_c": au.half_normal(0.5), ...},
        shocks={"eta_c": au.shock("sigma_c"), "e_y": au.sv(sigma_h=0.2, mu_h0=au.log_var_diff("y", 0.25))},
        initial_state={"ystar": au.init(au.first_obs("y"), 2.0), "g": au.init(3.0, 1.0), "c": au.init(0.0, 2.0)},
    )
"""
from __future__ import annotations

from typing import Any, Mapping

from specs.schema.authored import AuthoredOptions


def normal(mu: float, sd: float, *, lower: float | None = None, upper: float | None = None) -> dict:
    out: dict[str, Any] = {"dist": "normal", "mu": float(mu), "sd": float(sd)}
    if lower is not None:
        out["lower"] = float(lower)
    if upper is not None:
        out["upper"] = float(upper)
    return out


def half_normal(sd: float) -> dict:
    return {"dist": "half_normal", "sd": float(sd)}


def inv_gamma(df: float, mode: float) -> dict:
    """E7/IG: an inverse-gamma prior on a shock's VARIANCE, given as degrees
    of freedom and the MODE of the variance (the Del Negro et al. world
    real rate package's convention; Stan ``inv_gamma(df/2, mode*(df+2)/2)``
    -- ``specs/schema/authored.py::InvGammaPrior``). Declare it on the
    parameter a shock's ``sd`` names: ``"sigma_tau": au.inv_gamma(100,
    0.01)``."""
    return {"dist": "inv_gamma", "df": float(df), "mode": float(mode)}


def _matrix_or_diag(m):
    if m and isinstance(m[0], (list, tuple)):
        return [[float(v) for v in row] for row in m]
    return [float(v) for v in m]


def inv_wishart(df: float, mode=None, *, scale=None) -> dict:
    """E8: an inverse-Wishart prior on a shock block's covariance matrix,
    given as degrees of freedom and the MODE matrix -- a list of variances
    (a diagonal mode) or a list of rows (a full symmetric positive-definite
    mode). Stan ``inv_wishart(df, mode * (df + p + 1))``, the Del Negro et
    al. package's convention (``specs/schema/authored.py::InvWishartPrior``).
    Or ``scale=S`` instead of ``mode`` (Primiceri's ``IW(S, df)`` form:
    Stan ``inv_wishart(df, S)`` with S as given, mode ``S / (df + p + 1)``)."""
    if (mode is None) == (scale is None):
        raise ValueError("inv_wishart takes exactly one of mode or scale=.")
    if scale is not None:
        return {"dist": "inv_wishart", "df": float(df), "scale": _matrix_or_diag(scale)}
    return {"dist": "inv_wishart", "df": float(df), "mode": _matrix_or_diag(mode)}


def shock_block(shocks: list[str], prior: dict) -> dict:
    """E8: a block of STATE shocks with a full covariance under ``prior``
    (:func:`inv_wishart`); the list order is the matrix order. Each member
    is declared in ``shocks=`` as :func:`block`."""
    return {"shocks": list(shocks), "prior": dict(prior)}


def block(name: str) -> dict:
    """E8: a shock that is a member of the shock block ``name``."""
    return {"block": name}


def beta(a: float, b: float) -> dict:
    return {"dist": "beta", "a": float(a), "b": float(b)}


def shock(sd: str) -> dict:
    """A constant-scale shock: ``sd`` names a declared half_normal parameter."""
    return {"sd": sd}


def log_var_diff(series: str, fraction: float = 1.0) -> dict:
    """``mu_h0 = ln(fraction * Var(Delta series))`` (UCSV's equal-split anchor)."""
    return {"anchor": "log_var_diff", "series": series, "fraction": float(fraction)}


def sv(*, sigma_h: float = 0.2, h0_sd: float = 1.0, mu_h0: float | dict = 0.0) -> dict:
    """SV on a shock: ``sigma_h`` is the half_normal scale of the
    log-variance random walk, ``h0_sd`` the sd of ``h_0 ~ N(mu_h0, .)``,
    ``mu_h0`` a number or :func:`log_var_diff`."""
    return {"sv": {"sigma_h": half_normal(sigma_h), "h0_sd": float(h0_sd), "mu_h0": mu_h0}}


def first_obs(observable: str) -> dict:
    return {"first_obs": observable}


def init(mean: float | dict, sd: float) -> dict:
    return {"mean": mean, "sd": float(sd)}


def forecast(rule: str, *, value: float | None = None, terms: Mapping[str, float] | None = None) -> dict:
    out: dict[str, Any] = {"rule": rule}
    if value is not None:
        out["value"] = float(value)
    if terms is not None:
        out["terms"] = dict(terms)
    return out


class Model:
    """An authored model definition; ``.options`` is the validated
    :class:`AuthoredOptions` (pass it, or the ``Model`` itself, to
    ``mtk.spec("authored", options=...)``); ``.to_dict()`` the plain
    canonical dict (what the YAML would say)."""

    def __init__(
        self,
        name: str,
        *,
        observables: list[str],
        measurement: list[str],
        transition: list[str] | None = None,
        parameters: Mapping[str, dict],
        shocks: Mapping[str, dict],
        initial_state: Mapping[str, dict] | None = None,
        exogenous: list[str] | None = None,
        forecast_rules: Mapping[str, dict] | None = None,
        missing_observables: list[str] | None = None,
        shock_blocks: Mapping[str, dict] | None = None,
    ) -> None:
        raw = {
            "name": name,
            "observables": list(observables),
            "exogenous": list(exogenous or []),
            "equations": {"measurement": list(measurement), "transition": list(transition or [])},
            "parameters": {k: dict(v) for k, v in parameters.items()},
            "shocks": {k: dict(v) for k, v in shocks.items()},
            "initial_state": {k: dict(v) for k, v in (initial_state or {}).items()},
            "forecast_rules": {k: dict(v) for k, v in (forecast_rules or {}).items()},
        }
        if missing_observables:
            raw["missing_observables"] = list(missing_observables)  # E7
        if shock_blocks:
            raw["shock_blocks"] = {k: dict(v) for k, v in shock_blocks.items()}  # E8
        self.options = AuthoredOptions.model_validate(raw)

    def to_dict(self) -> dict:
        return self.options.model_dump(mode="json")

    @property
    def structure(self):
        return self.options.structure

    def compiled(self):
        from macrotoolkit.authoring.compile import compile_model

        return compile_model(self.options)

    def describe(self) -> str:
        """A readable summary of the compiled layout (states/slots,
        shocks, regressors) for the notebook."""
        st = self.options.structure
        lines = [f"authored model {st.name!r}"]
        lines.append(f"  observables: {list(st.obs_names)}   exogenous: {list(st.exog_names)}")
        lines.append("  state vector: " + ", ".join(f"{n}[{o}]" if o else n for n, o in st.state_labels))
        lines.append(f"  state shocks: {list(st.state_shocks)}   measurement shocks: {list(st.measurement_shocks)}")
        lines.append(f"  SV shocks: {list(st.sv_shocks)}")
        if st.blocks:
            lines.append("  correlated shock blocks: " + ", ".join(f"{b}({', '.join(m)})" for b, m in st.blocks.items()))
        fb = []
        for t in st.feedback_map:
            if t[0] == "const":
                fb.append("1")
            elif t[0] == "obs_lag_mean":
                fb.append("mean(" + ", ".join(f"{t[1]}[-{k}]" for k in t[2]) + ")")
            else:
                fb.append(f"{t[1]}[-{t[2]}]" if t[2] else t[1])
        lines.append(f"  regressor columns (feedback map): {fb}   pre-sample lag rows: {st.lag_depth}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.describe()
