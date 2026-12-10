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
- ``restrictions`` (issue #17): when declared, the accumulator data
  (``ypseudo``, ``acc_load``, ``acc_u``, ``acc_c``, ``acc_sd``) and the
  augmented call -- ``accumulator_F/Q/Z/R`` from
  ``stan/functions/accumulators.stan`` around the structural matrices,
  ``yobs`` with the pseudo-observation columns appended; without
  restrictions nothing of it is rendered.
- ``kf_loglik`` as a transformed parameter (S6 WP3's mechanism), the
  quantity the fit-time mirror check and the M2 equivalence gate read.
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
    parts = []
    for term in terms:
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


def _bound_text(b, side: str) -> str:
    """A bound as Stan text: a number, or (issue #22) a dependent bound's
    terms -- one term as itself, several nested in ``fmax`` (lower) or
    ``fmin`` (upper)."""
    if not isinstance(b, tuple):
        return _fmt_num(b)
    from specs.schema.equations import parse_expression

    texts = [parse_expression(t).emit() if isinstance(t, str) else _fmt_num(t) for t in b]
    fn = "fmax" if side == "lower" else "fmin"
    out = texts[0]
    for t in texts[1:]:
        out = f"{fn}({out}, {t})"
    return out


def _param_decl(name: str, entry: dict, bounds: tuple) -> str:
    lower, upper = bounds
    constraint = []
    if lower is not None:
        constraint.append(f"lower={_bound_text(lower, 'lower')}")
    if upper is not None:
        constraint.append(f"upper={_bound_text(upper, 'upper')}")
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
    if dist == "inv_gamma":  # issue #22: shape, scale
        return f"{name} ~ inv_gamma({_fmt_num(entry['alpha'])}, {_fmt_num(entry['beta'])});"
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
    # Issue #22: a parameter is declared after those its bounds reference
    # (declaration order otherwise, so existing programs are unchanged).
    for name in compiled.options.parameter_order():
        params.append({"name": name, "decl": _param_decl(name, priors[name], compiled.bounds[name]), "prior": _prior_stmt(name, priors[name])})
    sv_blocks = []
    for s in compiled.sv_shocks:
        scale = compiled.sv_scale_param(s)
        fixed = compiled.sv_h0_fixed(s)
        var_h = scale.startswith("v_h_")
        sv_blocks.append(
            {
                "shock": s,
                "sigma_h_prior": _prior_stmt(scale, priors[scale]),
                "h0_fixed": fixed,
                "var_h": var_h,
                "h0_expr": f"mu_h0_{s}" if fixed else f"mu_h0_{s} + {_fmt_num(priors[f'mu_h0_{s}']['sd'])} * h0_{s}_raw",
                "scale_expr": f"sqrt({scale})" if var_h else scale,
                "kind": "state" if s in meta.state_shocks else "measurement",
            }
        )
    q_entries = [(i + 1, j + 1, _q_entry_text(compiled, terms)) for (i, j), terms in sorted(compiled.q_terms.items())]
    r_entries = [(i + 1, k + 1, _r_entry_text(compiled, terms)) for (i, k), terms in sorted(compiled.r_terms.items())]
    seq = compiled.options.filter == "sequential"  # issue #25
    if seq:
        compiled.check_sequential_filter()
    B = meta.loading_matrix()
    bq_entries = [(i + 1, k + 1, _fmt_num(float(B[i, k]))) for i in range(n) for k in range(B.shape[1]) if B[i, k] != 0.0]
    vq_entries = [(k + 1, _var_text(compiled, sh)) for k, sh in enumerate(meta.state_shocks)]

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
        "restrictions": list(compiled.restriction_names),
        "seq": seq,
        "s": len(meta.state_shocks),
        "Bq_entries": bq_entries if seq else [],
        "vq_entries": vq_entries if seq else [],
    }


def _fb_text(term) -> str:
    if term[0] == "const":
        return "1"
    if term[0] == "obs_lag_mean":
        return "mean(" + ", ".join(f"{term[1]}[-{k}]" for k in term[2]) + ")"
    return f"{term[1]}[-{term[2]}]" if term[2] else term[1]
