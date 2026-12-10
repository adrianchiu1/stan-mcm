#!/usr/bin/env python3
"""Capture a G1 regression pin: the Stan AND Python KF log-likelihoods on
every G1 path at the 50 G1 points, from the CURRENT tree.

Run BEFORE an edit to ``stan/functions/kalman_loglik_tv.stan`` or
``smoother._kf_core`` (the playbook's fixture pin); the test that follows
the edit asserts the edited filter reproduces the file with difference
exactly 0.0. E7 (missing observations, issue #15) captured
``tests/fixtures/g1/pre_mask_loglik.csv`` with it (the seven complete-data
paths); from E6 (time-varying F_t, issue #16) on, it also writes the two
masked E7 paths, so ``tests/fixtures/g1/pre_ft_loglik.csv`` pins nine.

    python scripts/capture_g1_pin.py tests/fixtures/g1/pre_ft_loglik.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import g1_harness as G  # noqa: E402

PATHS = ("loglik", "loglik_tv", "loglik_sv", "loglik_tvq", "loglik_svq", "loglik_tvz", "loglik_tvzqr",
         "loglik_mask", "loglik_masktvzqr")


def python_values(points, d):
    T = d.T - 4
    h = G.generate_h_paths(points, T)
    sv = G.generate_sv_inputs(points, T)
    q = G.generate_q_paths(points, T)
    qsv = G.generate_q_sv_inputs(points, T)
    zs = G.generate_z_scales(points, T)
    miss = G.generate_mask(T)
    out = []
    for i, p in enumerate(points):
        out.append((
            G.python_kf_loglik(p, d),
            G.python_kf_loglik_tv(p, h[i], d),
            G.python_kf_loglik_sv(p, sv, i, d),
            G.python_kf_loglik_tvq(p, q[i], d),
            G.python_kf_loglik_svq(p, qsv, i, d),
            G.python_kf_loglik_tvz(p, zs[i], d),
            G.python_kf_loglik_tvzqr(p, zs[i], q[i], h[i], d),
            G.python_kf_loglik_mask(p, miss, d),
            G.python_kf_loglik_masktvzqr(p, miss, zs[i], q[i], h[i], d),
        ))
    return out


def main(dest: str) -> None:
    points = G.generate_parameter_points(G.N_PARAM_POINTS, seed=G.PARAM_SEED)
    T = G.SYNTHETIC_DATA.T - 4
    stan = G.stan_kf_loglik_batch(points, G.SYNTHETIC_DATA, miss=G.generate_mask(T), with_mask=True)
    py = python_values(points, G.SYNTHETIC_DATA)
    with open(dest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["point", *PATHS, *[f"py_{k}" for k in PATHS]])
        for i in range(len(points)):
            w.writerow([i, *[repr(float(a[i])) for a in stan], *[repr(float(v)) for v in py[i]]])
    print(f"wrote {dest}: {len(points)} points x {len(PATHS)} paths (Stan and Python)")


if __name__ == "__main__":
    main(sys.argv[1])
