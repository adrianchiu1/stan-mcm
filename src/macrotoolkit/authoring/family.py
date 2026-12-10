"""The ``authored`` family's registry capabilities (S7 M2/M3): generic
functions over the compiled model of the spec they receive -- the
"FamilyEntry constructed at load" of plans/S7-plan.md conflict item 3 is
the cached :class:`CompiledModel` these resolve for each spec.

- :func:`build_stan_data` ``(df, spec)`` and :func:`build_render_context`
  ``(spec)`` -- the two builders every family provides (``run.py``
  dispatches through the registry; ``build_stan_data`` receives the spec
  because the data layout depends on the model definition).
- :func:`mirror_points` -- the fit-time mirror declaration: prior draws
  as Stan inits (every parameter of the rendered program, SV shocks
  non-centered) plus the Python KF mirror at the same point through the
  SAME composition the template stamps.
- :func:`prior_scalar_sds`, :func:`headline_series` -- the sweep
  capabilities.
"""
from __future__ import annotations

import numpy as np

from macrotoolkit.authoring.compile import CompiledModel, compiled_for_spec


def build_stan_data(df, spec=None) -> dict:
    if spec is None:
        raise ValueError("authored.build_stan_data needs the spec (the data layout is the model definition's).")
    return compiled_for_spec(spec).stan_data(df)


def resolved_priors(spec) -> dict[str, dict]:
    return compiled_for_spec(spec).resolve_priors(spec.priors)


def build_render_context(spec) -> dict:
    from macrotoolkit.authoring.stan import render_context

    compiled = compiled_for_spec(spec)
    return render_context(compiled, compiled.resolve_priors(spec.priors))


# ---------------------------------------------------------------------------
# Prior points -> Stan inits + the Python mirror
# ---------------------------------------------------------------------------


def stan_inits_and_h(compiled: CompiledModel, params: dict, priors: dict, anchors: dict, rng: np.random.Generator, T: int):
    """Turn one prior draw into the rendered program's inits (declared
    parameters, ``sigma_h_<s>``, non-centered ``h0_<s>_raw`` = (h0 -
    mu_h0)/sd, fresh ``nu_<s>``) and the log-variance paths the Python
    side rebuilds EXACTLY as the template does (``mu_h0 + sd * raw`` then
    ``sv_rw_noncentered``)."""
    from macrotoolkit.smoother import sv_rw_noncentered

    inits = {name: float(params[name]) for name in compiled.param_names}
    h: dict[str, np.ndarray] = {}
    for s in compiled.sv_shocks:
        mu = float(anchors[f"mu_h0_{s}"])
        scale = compiled.sigma_h_value(s, params)  # issue #22: sqrt(v_h) under an inverse-gamma prior
        if compiled.sv_h0_fixed(s):  # issue #22: h_0 = mu_h0, no h_0 parameter
            nu = rng.standard_normal(T)
            inits[f"nu_{s}"] = nu
            h[s] = sv_rw_noncentered(mu, scale, nu)
            continue
        sd = float(priors[f"mu_h0_{s}"]["sd"])
        raw = (float(params[f"h0_{s}"]) - mu) / sd
        nu = rng.standard_normal(T)
        inits[f"h0_{s}_raw"] = raw
        inits[f"nu_{s}"] = nu
        h[s] = sv_rw_noncentered(mu + sd * raw, scale, nu)
    return inits, h


def python_kf_loglik(compiled: CompiledModel, params: dict, stan_data: dict, h: dict[str, np.ndarray] | None) -> float:
    from macrotoolkit.smoother import kalman_loglik

    T = int(stan_data["T"])
    x = stan_data["x"] if "x" in stan_data else np.zeros((T, 0))
    n = compiled.meta.n_state
    xi00 = stan_data["xi00"] if "xi00" in stan_data else np.zeros(n)
    P00 = stan_data["P00"] if "P00" in stan_data else np.zeros((n, n))
    if compiled.options.filter == "sequential":  # issue #25
        return python_kf_loglik_seq(compiled, params, stan_data, h, x, xi00, P00)
    F, Q, A, Z, R = compiled.build_matrices(params, h=h or None, T=T, x=x)
    acc = accumulators_from_stan_data(stan_data)
    if acc is not None:  # issue #17: the restrictions' accumulator augmentation, as the template stamps it
        from macrotoolkit.accumulators import augment_system

        return kalman_loglik(*augment_system(stan_data["yobs"], x, F, Q, A, Z, R, xi00, P00, acc))
    return kalman_loglik(stan_data["yobs"], x, F, Q, A, Z, R, xi00, P00)


def python_kf_loglik_seq(compiled: CompiledModel, params: dict, stan_data: dict, h, x, xi00, P00) -> float:
    """Issue #25: the sequential filter's inputs exactly as the template
    stamps them -- shock loadings ``Bq`` (augmented ``[Bq; W_t Bq]`` with
    restrictions), per-shock variances ``vq``, the diagonal ``rd`` of R
    (``acc_sd**2`` appended), ``ax = x A`` -- and
    :func:`~macrotoolkit.smoother.kalman_loglik_seq`."""
    from macrotoolkit.smoother import kalman_loglik_seq

    T = int(stan_data["T"])
    F, _Q, A, Z, R = compiled.build_matrices(params, h=h or None, T=T, x=x)
    meta = compiled.meta
    Bq = meta.loading_matrix()
    vq = [compiled._shock_variance(s, params, h) for s in meta.state_shocks]
    if any(np.ndim(v) for v in vq):
        vq = np.column_stack([np.broadcast_to(v, (T,)) for v in vq])
    else:
        vq = np.asarray(vq, dtype=np.float64).reshape(len(vq))
    R = np.asarray(R, dtype=np.float64)
    rd = np.stack([np.diagonal(r) for r in R]) if R.ndim == 3 else np.tile(np.diagonal(R), (T, 1))
    ax = np.asarray(x, dtype=np.float64) @ np.asarray(A, dtype=np.float64)
    yobs = np.asarray(stan_data["yobs"], dtype=np.float64)
    acc = accumulators_from_stan_data(stan_data)
    if acc is not None:
        from macrotoolkit.accumulators import accumulator_F, accumulator_Z

        r = acc.r
        n = xi00.shape[0]
        G = np.stack([np.vstack([Bq, (acc.u[t][:, None] * acc.Lw) @ Bq]) for t in range(T)])
        F = accumulator_F(np.asarray(F, dtype=np.float64), acc.Lw, acc.u, acc.c)
        Z = accumulator_Z(np.asarray(Z, dtype=np.float64), r)
        rd = np.hstack([rd, np.tile(acc.sd ** 2, (T, 1))])
        ax = np.hstack([ax, np.zeros((T, r))])
        yobs = np.hstack([yobs, acc.ypseudo])
        P = np.zeros((n + r, n + r))
        P[:n, :n] = P00
        return kalman_loglik_seq(yobs, ax, F, G, vq, Z, rd, np.concatenate([xi00, np.zeros(r)]), P)
    return kalman_loglik_seq(yobs, ax, F, Bq, vq, Z, rd, xi00, P00)


def accumulators_from_stan_data(stan_data: dict):
    """The :class:`~macrotoolkit.accumulators.Accumulators` a Stan data dict
    carries (issue #17), or ``None``."""
    if "acc_load" not in stan_data:
        return None
    from macrotoolkit.accumulators import Accumulators

    return Accumulators(
        Lw=np.asarray(stan_data["acc_load"], dtype=np.float64), u=np.asarray(stan_data["acc_u"], dtype=np.float64),
        c=np.asarray(stan_data["acc_c"], dtype=np.float64), sd=np.asarray(stan_data["acc_sd"], dtype=np.float64),
        ypseudo=np.asarray(stan_data["ypseudo"], dtype=np.float64),
    )


def mirror_points(spec, stan_data: dict, n: int, rng: np.random.Generator):
    from macrotoolkit.qc import MirrorPoint

    compiled = compiled_for_spec(spec)
    priors = compiled.resolve_priors(spec.priors)
    T = int(stan_data["T"])
    anchors = {k: v for k, v in stan_data.items() if k.startswith("mu_h0_")}
    points = []
    for _ in range(n):
        params = compiled.sample_prior_params(priors, rng, anchors)
        inits, h = stan_inits_and_h(compiled, params, priors, anchors, rng, T)
        points.append(MirrorPoint(inits=inits, loglik_python=python_kf_loglik(compiled, params, stan_data, h)))
    return points


def _mirror_decl():
    from macrotoolkit.qc import MirrorDecl

    return MirrorDecl(draw_points=mirror_points)


MIRROR = _mirror_decl()


# ---------------------------------------------------------------------------
# Sweep capabilities
# ---------------------------------------------------------------------------


def prior_scalar_sds(spec, df, n_draws: int = 10_000, seed: int = 20260902) -> dict[str, float]:
    """Monte-Carlo prior sds of the scalar parameters under the spec's
    resolved priors (the sweep report's contraction readout)."""
    compiled = compiled_for_spec(spec)
    priors = compiled.resolve_priors(spec.priors)
    anchors = compiled.anchors(compiled.series_arrays(df))
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_draws):
        p = compiled.sample_prior_params(priors, rng, anchors)
        for k, v in p.items():
            draws.setdefault(k, []).append(v)
    return {k: float(np.std(np.asarray(v))) for k, v in draws.items()}


def headline_series(run_dir, thin: int = 5, seed: int | None = None) -> dict[str, tuple]:
    """Posterior-median path of every state's head slot (the sweep
    report's cross-run overlay)."""
    import dataclasses

    from macrotoolkit.authoring.results import compute_state_draws, load_authored_run
    from specs.schema.authored import ThinSpec

    run = load_authored_run(run_dir)
    if thin > 1:
        run = dataclasses.replace(
            run,
            spec=run.spec.model_copy(update={"outputs": run.spec.outputs.model_copy(update={"smoother_draws": ThinSpec(thin=thin)})}),
        )
    sd = compute_state_draws(run, seed=seed)
    return {name: (sd.dates, np.median(sd.states[name], axis=0)) for name in sd.states}
