// kalman_loglik_seq.stan -- the sequential (univariate) Kalman filter
// (issue #25). Included by a rendered program only when the model asks for
// `filter: sequential`, so no other program's text changes.
//
// Same model and same likelihood as kalman_loglik (kalman_loglik_tv.stan):
//
//   xi_t = F_t xi_{t-1} + G_t w_t,  w_t ~ N(0, diag(vq_t))
//   yobs_t = ax_t + Z xi_t + e_t,   e_t ~ N(0, diag(rd_t))
//
// with a DIAGONAL measurement covariance, which lets the observed rows of
// period t be processed one at a time (Durbin and Koopman 2012, sec. 6.4):
// the joint update with S_t = Z P Z' + R is replaced by m_t scalar updates,
// each with f = z P z' + r (a 1 x 1 Cholesky: log f is the log-determinant
// term, v / f the solve). The product of the scalar predictive densities is
// the joint predictive density exactly; the arithmetic differs from the joint
// core's only by rounding (G1: tests/test_e25_sequential_filter.py).
//
// Why it is cheaper under autodiff: no m x m Cholesky or triangular solves;
// the state covariance Q_t = G_t diag(vq_t) G_t' is never formed (the shock
// loadings G_t are DATA, so each shock adds v_s g g' at the nonzero entries
// of g only); no T-long arrays of augmented Q_t, Z_t, R_t matrices are built;
// the downdate P - K Ph' is computed on the upper triangle (one fma per
// entry) and mirrored, so P stays exactly symmetric after every update and
// the prediction re-symmetrizes through quad_form_sym. Missing cells (NaN in
// yobs) are skipped row by row, as E7 does in the joint core.
//
// The Python mirror is macrotoolkit.smoother.kalman_loglik_seq (same
// operations, same order).

/**
 * Sequential-update Kalman filter log-likelihood: the core. Delegating
 * overloads below take a constant F, constant G or constant vq.
 *
 * @param yobs T x m observations (NaN = missing)
 * @param ax   T x m known measurement means (A' x_t, row t)
 * @param F    array of T n x n transitions (F[t] maps xi_{t-1} to xi_t)
 * @param G    array of T n x s shock loadings (data)
 * @param vq   T x s shock variances
 * @param Z    m x n state loadings
 * @param rd   T x m measurement variances (the diagonal of R_t)
 * @param xi00 initial state mean xi_{0|0}
 * @param P00  initial state covariance P_{0|0} (symmetric)
 * @return     sum_t log p(yobs_t | yobs_{1:t-1})
 */
real kalman_loglik_seq(matrix yobs, matrix ax, array[] matrix F, data array[] matrix G, matrix vq,
                       matrix Z, matrix rd, vector xi00, matrix P00) {
  int T = rows(yobs);
  int m = cols(yobs);
  int n = rows(xi00);
  int s = cols(vq);
  real L2PI = log(2 * pi());
  vector[n] xi = xi00;
  matrix[n, n] P = P00;
  real ll = 0;
  if (size(F) != T || size(G) != T || rows(vq) != T || rows(rd) != T || rows(ax) != T) {
    reject("kalman_loglik_seq: F, G, vq, rd and ax must each have T = ", T, " periods.");
  }
  for (t in 1:T) {
    // Prediction: xi = F xi; P = F P F' (symmetrized) + sum_s vq[t, s] g_s g_s'.
    xi = F[t] * xi;
    P = quad_form_sym(P, F[t]');
    for (k in 1:s) {
      for (a in 1:n) {
        if (G[t][a, k] != 0) {
          real ga = G[t][a, k] * vq[t, k];
          for (b in a:n) {
            if (G[t][b, k] != 0) {
              real e = ga * G[t][b, k];
              P[a, b] += e;
              if (b != a) P[b, a] += e;
            }
          }
        }
      }
    }
    // Updates, one observed row at a time.
    for (j in 1:m) {
      if (is_nan(yobs[t, j])) continue;
      vector[n] Ph = P * Z[j]';
      real f = Z[j] * Ph + rd[t, j];
      real v = yobs[t, j] - ax[t, j] - Z[j] * xi;
      if (!(f > 0)) reject("kalman_loglik_seq: prediction variance f = ", f, " at t = ", t, ", row ", j, ".");
      vector[n] K = Ph / f;
      ll += -0.5 * (L2PI + log(f) + square(v) / f);
      xi += K * v;
      {
        matrix[n, n] Pn;
        for (b in 1:n) {
          for (a in 1:b) {
            Pn[a, b] = fma(-K[a], Ph[b], P[a, b]);
            Pn[b, a] = Pn[a, b];
          }
        }
        P = Pn;
      }
    }
  }
  return ll;
}

/** Constant shock variances: vq is an s-vector, repeated over the T periods. */
real kalman_loglik_seq(matrix yobs, matrix ax, array[] matrix F, data array[] matrix G, vector vq,
                       matrix Z, matrix rd, vector xi00, matrix P00) {
  return kalman_loglik_seq(yobs, ax, F, G, rep_matrix(vq', rows(yobs)), Z, rd, xi00, P00);
}

/** Constant F (T copies), either form of vq. */
real kalman_loglik_seq(matrix yobs, matrix ax, matrix F, data array[] matrix G, matrix vq,
                       matrix Z, matrix rd, vector xi00, matrix P00) {
  return kalman_loglik_seq(yobs, ax, rep_array(F, rows(yobs)), G, vq, Z, rd, xi00, P00);
}

real kalman_loglik_seq(matrix yobs, matrix ax, matrix F, data array[] matrix G, vector vq,
                       matrix Z, matrix rd, vector xi00, matrix P00) {
  return kalman_loglik_seq(yobs, ax, rep_array(F, rows(yobs)), G, rep_matrix(vq', rows(yobs)), Z, rd, xi00, P00);
}

/**
 * The augmented shock-loading path for restrictions (issue #17's
 * accumulators): G_aug[t] = [B; W_t B] with W_t = diag(u[t]) Lw, so that
 * G_aug[t] diag(v) G_aug[t]' is accumulator_Q's G_t Q G_t'.
 */
array[] matrix accumulator_G(matrix B, matrix Lw, matrix u) {
  int T = rows(u);
  array[T] matrix[rows(B) + rows(Lw), cols(B)] Ga;
  for (t in 1:T) {
    Ga[t] = append_row(B, diag_pre_multiply(u[t]', Lw) * B);
  }
  return Ga;
}
