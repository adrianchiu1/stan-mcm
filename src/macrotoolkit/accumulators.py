"""Pseudo-observation accumulator states (issue #17: a window-mean linear
restriction; issue #18 reuses them for temporal-aggregate ties) -- the
Python mirror of ``stan/functions/accumulators.stan``, same operations in
the same order.

A restriction ``i`` observes a linear functional of the state accumulated
over a set of periods, through an accumulator state

    acc_{i,t} = c[t, i] * acc_{i,t-1} + u[t, i] * (Lw[i] @ xi_t)

(``c = 0`` resets, ``u`` is the period's weight, ``Lw[i]`` the loading of
the functional), observed with a fixed measurement sd in the periods the
restriction names; its other pseudo-observation cells are missing (E7).
With ``W_t = diag(u[t]) Lw`` and ``G_t = [I_n; W_t]``:

    F_aug[t] = [[F_t, 0], [W_t F_t, diag(c_t)]],   Q_aug[t] = G_t Q_t G_t',
    Z_aug = [[Z, 0], [0, I_r]],  A_aug = [A, 0],  R_aug = blkdiag(R, diag(sd^2)),
    xi00_aug = [xi00, 0],  P00_aug = blkdiag(P00, 0).

The accumulators start at 0 with no variance; a restriction resets its
accumulator (``c = 0``) at the first period it covers, so the start value
never matters. The structural states are the first ``n`` slots of the
augmented state -- outputs read only those.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Accumulators:
    """The data of ``r`` accumulator restrictions over ``T`` periods:
    ``Lw`` (r, n) loadings, ``u`` and ``c`` (T, r) weight and carry paths,
    ``sd`` (r,) fixed pseudo-observation sds, ``ypseudo`` (T, r) the
    pseudo-observations (NaN where a restriction is not observed)."""

    Lw: np.ndarray
    u: np.ndarray
    c: np.ndarray
    sd: np.ndarray
    ypseudo: np.ndarray

    @property
    def r(self) -> int:
        return int(self.Lw.shape[0])


def accumulator_F(F: np.ndarray, Lw: np.ndarray, u: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``F_aug`` path (T, n + r, n + r) from a constant (n, n) F or a
    (T, n, n) path."""
    T, r = u.shape
    n = Lw.shape[1]
    Fp = np.broadcast_to(F, (T, n, n)) if F.ndim == 2 else F
    Fa = np.zeros((T, n + r, n + r))
    for t in range(T):
        W = u[t][:, None] * Lw
        Fa[t, :n, :n] = Fp[t]
        Fa[t, n:, :n] = W @ Fp[t]
        for i in range(r):
            Fa[t, n + i, n + i] = c[t, i]
    return Fa


def accumulator_Q(Q: np.ndarray, Lw: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``Q_aug`` path (T, n + r, n + r) = ``G_t Q_t G_t'``, blockwise, from a
    constant (n, n) Q or a (T, n, n) path; re-symmetrized."""
    T, r = u.shape
    n = Lw.shape[1]
    Qp = np.broadcast_to(Q, (T, n, n)) if Q.ndim == 2 else Q
    Qa = np.zeros((T, n + r, n + r))
    for t in range(T):
        W = u[t][:, None] * Lw
        QW = Qp[t] @ W.T
        Qa[t, :n, :n] = Qp[t]
        Qa[t, :n, n:] = QW
        Qa[t, n:, :n] = QW.T
        Qa[t, n:, n:] = W @ QW
        Qa[t] = 0.5 * (Qa[t] + Qa[t].T)
    return Qa


def accumulator_Z(Z: np.ndarray, r: int) -> np.ndarray:
    """``[[Z, 0], [0, I_r]]`` for a constant (m, n) Z or per period of a
    (T, m, n) path."""
    if Z.ndim == 3:
        return np.stack([accumulator_Z(Zt, r) for Zt in Z])
    m, n = Z.shape
    Za = np.zeros((m + r, n + r))
    Za[:m, :n] = Z
    for i in range(r):
        Za[m + i, n + i] = 1.0
    return Za


def accumulator_R(R: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """``blkdiag(R, diag(sd^2))`` for a constant (m, m) R or per period of a
    (T, m, m) path."""
    if R.ndim == 3:
        return np.stack([accumulator_R(Rt, sd) for Rt in R])
    m = R.shape[0]
    r = sd.shape[0]
    Ra = np.zeros((m + r, m + r))
    Ra[:m, :m] = R
    for i in range(r):
        Ra[m + i, m + i] = sd[i] * sd[i]
    return Ra


def augment_system(yobs, x, F, Q, A, Z, R, xi00, P00, acc: Accumulators):
    """The augmented ``(yobs, x, F, Q, A, Z, R, xi00, P00)`` the shared
    filter and smoothers take: the pseudo-observations appended to
    ``yobs`` as extra columns, everything else per the module docstring."""
    r = acc.r
    n = xi00.shape[0]
    k = A.shape[0]
    Fa = accumulator_F(np.asarray(F, dtype=np.float64), acc.Lw, acc.u, acc.c)
    Qa = accumulator_Q(np.asarray(Q, dtype=np.float64), acc.Lw, acc.u)
    Aa = np.hstack([A, np.zeros((k, r))])
    Za = accumulator_Z(np.asarray(Z, dtype=np.float64), r)
    Ra = accumulator_R(np.asarray(R, dtype=np.float64), acc.sd)
    xa = np.concatenate([xi00, np.zeros(r)])
    Pa = np.zeros((n + r, n + r))
    Pa[:n, :n] = P00
    ya = np.hstack([yobs, acc.ypseudo])
    return ya, x, Fa, Qa, Aa, Za, Ra, xa, Pa
