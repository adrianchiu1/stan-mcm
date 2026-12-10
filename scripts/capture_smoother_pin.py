#!/usr/bin/env python3
"""Capture a smoother regression pin: the RTS smoother (xi_smooth,
P_smooth), a seeded Durbin-Koopman draw and its recovered shocks on the G1
synthetic data at five G1 points, complete and masked (E7), from the
CURRENT tree.

Run against the tree BEFORE an edit to the smoother (the playbook's fixture
pin, extended past the loglik); the test that follows the edit asserts
exact equality. E6 (time-varying F_t, issue #16) captured
``tests/fixtures/g1/pre_ft_smoother.npz`` from the pre-E6 commit (435edb6)
with it, after its numerics review asked for a pin beyond the loglik.

    python scripts/capture_smoother_pin.py <repo-root> tests/fixtures/g1/pre_ft_smoother.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

N_POINTS = 5
DK_SEED = 20261219


def main(root: str, dest: str) -> None:
    root_p = Path(root).resolve()
    for sub in ("tests", "src", "."):
        sys.path.insert(0, str(root_p / sub))
    import numpy as np

    import g1_harness as G
    from macrotoolkit.families.lw_sv import LW_STATE_META
    from macrotoolkit.smoother import (
        build_lw_matrices,
        build_lw_regressors,
        default_initial_state,
        kalman_smoother,
        simulate_smoother_draw,
    )

    d = G.SYNTHETIC_DATA
    yobs, x = build_lw_regressors(d.y, d.pi, d.r)
    xi00, P00 = default_initial_state(float(d.y[4]))
    miss = G.generate_mask(yobs.shape[0])
    points = G.generate_parameter_points(G.N_PARAM_POINTS, seed=G.PARAM_SEED)[:N_POINTS]
    out: dict[str, np.ndarray] = {}
    for tag, y in (("complete", yobs), ("masked", G.apply_mask(yobs, miss))):
        for i, p in enumerate(points):
            F, Q, A, Z, R = build_lw_matrices(p, c=p.get("c", G.C_FIXED))
            sm = kalman_smoother(y, x, F, Q, A, Z, R, xi00, P00)
            dk = simulate_smoother_draw(y, x, F, Q, A, Z, R, xi00, P00, np.random.default_rng(DK_SEED + i),
                                        meta=LW_STATE_META)
            key = f"{tag}_{i}"
            out[f"{key}_xi_smooth"] = sm["xi_smooth"]
            out[f"{key}_P_smooth"] = sm["P_smooth"]
            out[f"{key}_xi_draw"] = dk.xi_draw
            for name, s in {**dk.state_shocks, **{f"meas_{k}": v for k, v in dk.meas_shocks.items()}}.items():
                out[f"{key}_shock_{name}"] = s
    np.savez(dest, **out)
    print(f"wrote {dest}: {len(out)} arrays")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
