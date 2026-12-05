// kalman_loglik_tv_missing.stan -- the shared Kalman-filter log-likelihood
// with MISSING OBSERVATIONS (E7, DECISIONS.md 2026-12-05). Included into a
// rendered program via a Jinja include directive inside a functions block,
// ONLY when the model declares missing observations; contains function
// definitions only, no block wrapper. It is a SEPARATE file from
// kalman_loglik_tv.stan on purpose: every complete-data program renders
// byte-identically to its pre-E7 text (and keeps its run id), because
// that file is untouched and this one is not included.
//
// Row selection (Durbin & Koopman 2012, section 4.10): at each t only the
// OBSERVED rows of yobs_t, A' x_t, Z_t and the observed block of R_t enter
// the update; a period with no observed row is a pure prediction step
// (xi_{t|t} = xi_{t|t-1}, P_{t|t} = P_{t|t-1}, no likelihood term).
//
// How missingness is passed: an integer observed mask obs[t, i] (1 =
// observed, 0 = missing) of the same T x m shape as yobs. The value of
// yobs at a masked entry is NEVER read -- the Python side writes 0.0 there
// (macrotoolkit.smoother.zero_masked), so no NaN ever crosses the
// CmdStan JSON boundary.
//
// Everything else is kalman_loglik_tv.stan's core, operation for
// operation, restricted to the selected rows: with a mask of all ones the
// arithmetic is the complete filter's (pinned EXACTLY by
// tests/test_e7_missing.py against kalman_loglik). Mirrored by
// macrotoolkit.smoother._kf_core_missing (gate G1, the masked paths).

/**
 * Kalman-filter log-likelihood with an observed mask: time-varying Q_t,
 * Z_t and R_t (the core).
 *
 * @param yobs T x m observations (masked entries ignored)
 * @param obs  T x m observed mask, 1 = observed, 0 = missing
 * @param x    T x k exogenous regressors entering the measurement equation
 * @param F    n x n state transition
 * @param Q    array of T n x n state innovation covariances
 * @param A    k x m exogenous loading (measurement mean adds A' x_t)
 * @param Z    array of T m x n state loadings
 * @param R    array of T m x m measurement covariances
 * @param xi00 n-vector initial state mean xi_{0|0}
 * @param P00  n x n initial state covariance P_{0|0}
 * @return sum_t log p(observed entries of yobs_t | observed entries before t)
 */
real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, array[] matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                           vector xi00, matrix P00) {
  int T = rows(yobs);
  int m = cols(yobs);
  int n = rows(F);
  vector[n] xi_tt = xi00;
  matrix[n, n] P_tt = P00;
  real ll = 0;

  if (size(R) != T) {
    reject("kalman_loglik_missing: size(R) = ", size(R), " must equal T = ", T);
  }
  if (size(Q) != T) {
    reject("kalman_loglik_missing: size(Q) = ", size(Q), " must equal T = ", T);
  }
  if (size(Z) != T) {
    reject("kalman_loglik_missing: size(Z) = ", size(Z), " must equal T = ", T);
  }
  if (size(obs) != T) {
    reject("kalman_loglik_missing: size(obs) = ", size(obs), " must equal T = ", T);
  }

  for (t in 1:T) {
    vector[n] xi_tp = F * xi_tt;
    matrix[n, n] P_tp = F * P_tt * F' + Q[t];
    P_tp = 0.5 * (P_tp + P_tp');

    int mt = sum(obs[t]);
    if (mt == 0) {
      // Fully missing period: a pure prediction step.
      xi_tt = xi_tp;
      P_tt = P_tp;
    } else {
      array[mt] int idx;
      int j = 1;
      for (i in 1:m) {
        if (obs[t, i] != 0) {
          idx[j] = i;
          j += 1;
        }
      }
      matrix[mt, n] Zt = Z[t][idx];
      vector[m] ax = A' * x[t]';
      vector[mt] err = yobs[t, idx]' - ax[idx] - Zt * xi_tp;
      matrix[mt, mt] S = Zt * P_tp * Zt' + R[t][idx, idx];
      S = 0.5 * (S + S');
      matrix[mt, mt] L = cholesky_decompose(S);

      vector[mt] u = mdivide_left_tri_low(L, err);
      ll += -0.5 * (mt * log(2 * pi()) + 2 * sum(log(diagonal(L))) + dot_self(u));

      matrix[mt, n] ZP = Zt * P_tp;
      // K = P Z' S^-1 = (L^-1 ZP)' L^-1, using only triangular solves.
      matrix[n, mt] K = mdivide_right_tri_low(mdivide_left_tri_low(L, ZP)', L);
      xi_tt = xi_tp + K * err;
      P_tt = P_tp - K * ZP;
      P_tt = 0.5 * (P_tt + P_tt');
    }
  }
  return ll;
}

// ---------------------------------------------------------------------------
// Constant-case overloads: delegate to the core with rep_array copies, the
// kalman_loglik_tv.stan pattern exactly (wrappers, not second filters).
// Every (Q, Z, R) constant/array combination is covered.
// ---------------------------------------------------------------------------

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, matrix Q, matrix A, matrix Z, matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, rep_array(Q, rows(yobs)), A,
                               rep_array(Z, rows(yobs)), rep_array(R, rows(yobs)),
                               xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, array[] matrix Q, matrix A, matrix Z, matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, Q, A, rep_array(Z, rows(yobs)),
                               rep_array(R, rows(yobs)), xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, matrix Q, matrix A, array[] matrix Z, matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, rep_array(Q, rows(yobs)), A, Z,
                               rep_array(R, rows(yobs)), xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, matrix Q, matrix A, matrix Z, array[] matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, rep_array(Q, rows(yobs)), A,
                               rep_array(Z, rows(yobs)), R, xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, array[] matrix Q, matrix A, array[] matrix Z, matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, Q, A, Z, rep_array(R, rows(yobs)),
                               xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, array[] matrix Q, matrix A, matrix Z, array[] matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, Q, A, rep_array(Z, rows(yobs)), R,
                               xi00, P00);
}

real kalman_loglik_missing(matrix yobs, array[,] int obs, matrix x,
                           matrix F, matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                           vector xi00, matrix P00) {
  return kalman_loglik_missing(yobs, obs, x, F, rep_array(Q, rows(yobs)), A, Z, R,
                               xi00, P00);
}
