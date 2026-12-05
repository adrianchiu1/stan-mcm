"""The render context of the ONE generic authored-model template
(``stan/templates/authored.stan.j2``, S7 M2): everything family-specific
is stamped from the compiled structure at render time -- no runtime
branching in Stan (ENGINEERING.md "The spec is the spine").

What the template receives, and how it mirrors
:class:`macrotoolkit.authoring.compile.CompiledModel`:

- ``F``/``A``/``Z``: sparse entry lists ``(i, j, expr_text)`` (1-based)
  whose ``expr_text`` is the SAME coefficient tree the Python builder
  evaluates, printed by :meth:`Expr.emit` -- identical floating-point
  operations in identical order. A matrix with no parameter in any entry
  is built once in ``transformed data``.
- ``Q``: per entry the ordered ``coef * var_s`` term list
  (``CompiledModel.q_terms``); a variance is ``square(sigma)`` for a
  constant-scale shock or ``exp(h_<s>[t])`` for an SV shock (h is
  log-VARIANCE). Constant when no state shock has SV, else an
  ``array[T] matrix`` path ``Qt`` (the S6 Q_t machinery); with no state
  shock at all (S8 E0) ``Q = 0`` lands in ``transformed data``. ``R``
  likewise (``Rt`` for measurement SV), its entries being
  ``sum_s (M[i,s]*M[k,s]) * var_s`` term lists (``CompiledModel.r_terms``,
  S8 E5) -- the coefficient tree printed by the same printer the Python
  builder evaluates; a shock-free row (S8 E3) has no entry.
- ``n == 0`` (a pure regression / VAR, S8 E0): the zero-size state
  objects are built in ``transformed data`` (``vector[0]``,
  ``matrix[0, 0]``), never read from data.
- ``Zt`` (S9 E4, a state multiplied by data): ``array[T] matrix[m, n]``
  with entry ``Zt[t][i, k] = z0 + (c_1) * x[t, j_1] + (c_2) * x[t, j_2]``
  -- the constant part first, then the products in ascending column
  order, a unit coefficient printed as the bare column -- built in
  ``transformed data`` when every coefficient is numeric, else in
  ``transformed parameters``; ``CompiledModel.build_Z_path`` performs the
  same operations in the same order.
- ``params``: one declaration + prior statement per prior-table entry
  (normal with truncation carried by the parameter constraint;
  half_normal via ``<lower=0>``; beta), then the SV block per SV shock
  (``sigma_h_<s>``, non-centered ``h0_<s>_raw``, ``nu_<s>``, and
  ``h_<s> = sv_rw_noncentered(mu_h0_<s> + h0_sd * h0_<s>_raw, sigma_h_<s>,
  nu_<s>)`` -- exactly the hand templates' line).
- ``kf_loglik`` as a transformed parameter (S6 WP3's mechanism), the
  quantity the fit-time mirror check and the M2 equivalence gate read.
- ``missing`` (E7): a model with ``missing_observables`` additionally
  includes ``functions/kalman_loglik_tv_missing.stan``, declares
  ``array[T, m] int obs_mask`` and calls ``kalman_loglik_missing``; every
  other render is byte-identical to the pre-E7 text.
- An ``inv_gamma`` scale prior (E7/IG) stamps ``target +=
  inv_gamma_lpdf(square(s) | alpha, beta) + log(2 * s)``.
- ``blocks`` (E8): per correlated state-shock block a ``cov_matrix[p]``
  parameter under ``<block> ~ inv_wishart(df, S)`` (``S = mode * (df + p +
  1)``), its entries in ``Q`` as ``coef * <block>[a, b]`` terms
  (``CompiledModel.q_terms``), and generated quantities ``sd_<shock>`` /
  ``corr_<a>_<b>``. A model without blocks renders exactly as before.
"""
from __future__ import annotations

from typing import Any

from macrotoolkit.authoring.compile import CompiledModel
from specs.schema.equations import _fmt_num

TEMPLATE_NAME = "authored.stan.j2"


def _entries(sparse: dict[tuple[int, int], Any]) -> list[tuple[int, int, str]]:
    return [(i + 1, j + 1, expr.emit()) for (i, j), expr in sorted(sparse.items())]


def _var_text(compiled: CompiledModel, shock: str) -> str:
    return compiled.shock_variance_expr(shock)


def _q_entry_text(compiled: CompiledModel, terms) -> str:
    from macrotoolkit.authoring.compile import _QBlockTerm

    parts = []
    for term in terms:
        if isinstance(term, _QBlockTerm):  # E8: coef * Sigma[a, b] (1-based)
            var = f"{term.block}[{term.a + 1}, {term.b + 1}]"
        else:
            var = _var_text(compiled, term.shock)
        parts.append(var if term.coef == 1.0 else f"{_fmt_num(term.coef)} * {var}")
    return " + ".join(parts)


def _r_entry_text(compiled: CompiledModel, terms) -> str:
    """``(coef) * var`` per term, the unit coefficient dropped exactly as
    ``CompiledModel.build_R`` drops the multiplication."""
    from specs.schema.equations import Num

    parts = []
    for term in terms:
        var = _var_text(compiled, term.shock)
        if isinstance(term.coef, Num) and term.coef.value == 1.0:
            parts.append(var)
        else:
            parts.append(f"({term.coef.emit()}) * {var}")
    return " + ".join(parts)


def _zt_entries(compiled: CompiledModel) -> list[tuple[int, int, str]]:
    """S9 E4: every ``Z_t`` entry with a constant part or a product, as
    ``(row, slot, text)`` (1-based)."""
    from specs.schema.equations import Num

    st = compiled.structure
    out = []
    for (i, k) in sorted(set(st.Z) | set(st.Zx)):
        parts = []
        if (i, k) in st.Z:
            z0 = st.Z[(i, k)]
            text = z0.emit()
            parts.append(text if z0.precedence >= 2 else f"({text})")
        for j, coef in st.Zx.get((i, k), ()):
            if isinstance(coef, Num) and coef.value == 1.0:
                parts.append(f"x[t, {j + 1}]")
            else:
                parts.append(f"({coef.emit()}) * x[t, {j + 1}]")
        out.append((i + 1, k + 1, " + ".join(parts)))
    return out


def _param_decl(name: str, entry: dict, bounds: tuple[float | None, float | None]) -> str:
    lower, upper = bounds
    constraint = []
    if lower is not None:
        constraint.append(f"lower={_fmt_num(lower)}")
    if upper is not None:
        constraint.append(f"upper={_fmt_num(upper)}")
    c = f"<{', '.join(constraint)}>" if constraint else ""
    return f"real{c} {name};"


def _prior_stmt(name: str, entry: dict) -> str:
    dist = entry["dist"]
    if dist == "normal":
        return f"{name} ~ normal({_fmt_num(entry['mu'])}, {_fmt_num(entry['sd'])});"
    if dist == "half_normal":
        return f"{name} ~ normal(0, {_fmt_num(entry['sd'])});  // Half-N via <lower=0>"
    if dist == "beta":
        return f"{name} ~ beta({_fmt_num(entry['a'])}, {_fmt_num(entry['b'])});"
    if dist == "inv_gamma":
        # E7/IG: IG on the VARIANCE name^2, parameterised by (df, mode);
        # log(2 * name) is the Jacobian of name -> name^2 (name declared
        # <lower=0>). alpha/beta: specs/schema/authored.py::inv_gamma_alpha_beta.
        from specs.schema.authored import inv_gamma_alpha_beta

        a, b = inv_gamma_alpha_beta(entry["df"], entry["mode"])
        return (
            f"target += inv_gamma_lpdf(square({name}) | {_fmt_num(a)}, {_fmt_num(b)}) + log(2 * {name});"
            f"  // IG(df={_fmt_num(entry['df'])}, mode={_fmt_num(entry['mode'])}) on the variance {name}^2"
        )
    if dist == "inv_wishart":
        # E8: IW_p(df, S) on the block's covariance matrix, S = mode * (df +
        # p + 1) (specs/schema/authored.py::inv_wishart_scale) -- the density's
        # mode is `mode`. The prior is on the declared cov_matrix: no Jacobian.
        from specs.schema.authored import inv_wishart_scale_of

        S = inv_wishart_scale_of(entry)
        lit = "[" + ", ".join("[" + ", ".join(_fmt_num(v) for v in row) + "]" for row in S) + "]"
        if entry.get("scale") is not None:  # Primiceri's (df, scale) form: S as given
            return f"{name} ~ inv_wishart({_fmt_num(entry['df'])}, {lit});  // IW(df={_fmt_num(entry['df'])}, scale S as given)"
        mode = entry["mode"]
        mode_txt = (
            "[" + ", ".join("[" + ", ".join(_fmt_num(v) for v in row) + "]" for row in mode) + "]"
            if mode and isinstance(mode[0], (list, tuple))
            else "diag[" + ", ".join(_fmt_num(v) for v in mode) + "]"
        )
        return (
            f"{name} ~ inv_wishart({_fmt_num(entry['df'])}, {lit});"
            f"  // IW(df={_fmt_num(entry['df'])}, mode={mode_txt}); scale = mode * (df + p + 1)"
        )
    raise ValueError(f"Unknown prior dist {dist!r} for {name!r}.")  # pragma: no cover


def render_context(compiled: CompiledModel, priors: dict[str, dict]) -> dict[str, Any]:
    """The Jinja context for ``authored.stan.j2`` at the RESOLVED priors
    (defaults + the spec's overrides)."""
    st = compiled.structure
    meta = compiled.meta
    n, m, k = meta.n_state, meta.n_obs, st.n_exog_cols
    numeric = compiled.numeric_matrices()
    sv_state = any(s in compiled.sv_shocks for s in meta.state_shocks)
    sv_meas = any(s in compiled.sv_shocks for s in meta.measurement_shocks)

    params = []
    for name in st.params:
        params.append({"name": name, "decl": _param_decl(name, priors[name], compiled.bounds[name]), "prior": _prior_stmt(name, priors[name])})
    sv_blocks = []
    for s in compiled.sv_shocks:
        sv_blocks.append(
            {
                "shock": s,
                "sigma_h_prior": _prior_stmt(f"sigma_h_{s}", priors[f"sigma_h_{s}"]),
                "h0_sd": _fmt_num(priors[f"mu_h0_{s}"]["sd"]),
                "kind": "state" if s in meta.state_shocks else "measurement",
            }
        )
    q_entries = [(i + 1, j + 1, _q_entry_text(compiled, terms)) for (i, j), terms in sorted(compiled.q_terms.items())]
    # E8: correlated state-shock blocks (empty list = the pre-E8 render, byte for byte).
    blocks = []
    for b, members in compiled.blocks.items():
        p = len(members)
        gq = [(f"sd_{members[a]}", f"sqrt({b}[{a + 1}, {a + 1}])") for a in range(p)]
        gq += [
            (f"corr_{members[a]}_{members[c]}", f"{b}[{a + 1}, {c + 1}] / sqrt({b}[{a + 1}, {a + 1}] * {b}[{c + 1}, {c + 1}])")
            for a in range(p) for c in range(a + 1, p)
        ]
        blocks.append({"name": b, "p": p, "members": list(members), "prior": _prior_stmt(b, priors[b]), "gq": gq})
    r_entries = [(i + 1, k + 1, _r_entry_text(compiled, terms)) for (i, k), terms in sorted(compiled.r_terms.items())]

    return {
        "name": compiled.name,
        "n": n,
        "m": m,
        "k": k,
        "state_labels": [f"{nm}[{o}]" if o else nm for nm, o in meta.state_labels],
        "obs_names": list(meta.obs_names),
        "exog_cols": [_fb_text(t) for t in st.feedback_map],
        "equations_measurement": list(st.canonical_measurement),
        "equations_transition": list(st.canonical_transition),
        "F": {"numeric": numeric["F"], "entries": _entries(st.F)},
        "A": {"numeric": numeric["A"], "entries": _entries(st.A)},
        "Z": {"numeric": numeric["Z"], "entries": _entries(st.Z), "tv": st.has_data_loadings, "tv_entries": _zt_entries(compiled) if st.has_data_loadings else []},
        "Q_entries": q_entries,
        "R_entries": r_entries,
        "sv": bool(compiled.sv_shocks),
        "sv_shocks": list(compiled.sv_shocks),
        "sv_state": sv_state,
        "sv_meas": sv_meas,
        "params": params,
        "sv_blocks": sv_blocks,
        "no_state_shocks": not meta.state_shocks,
        # E7: the row-selection filter + obs_mask data (absent = the pre-E7 render, byte for byte).
        "missing": compiled.missing_on,
        "blocks": blocks,
    }


def _fb_text(term) -> str:
    if term[0] == "const":
        return "1"
    if term[0] == "obs_lag_mean":
        return "mean(" + ", ".join(f"{term[1]}[-{k}]" for k in term[2]) + ")"
    return f"{term[1]}[-{term[2]}]" if term[2] else term[1]
