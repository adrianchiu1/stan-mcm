// kalman_loglik_tv.stan -- shared Kalman-filter log-likelihood
// (lw-sv-spec.md §2.2). Included into rendered programs via a Jinja
// include directive inside a functions block; contains function
// definitions only, no block wrapper.
//
// SCOPE (S3 generalization of R_t, decisions 2026-08-31; S6 generalization
// of Q_t, plans/S6-plan.md, DECISIONS.md 2026-09-04; S9 generalization of
// Z_t, plans/S9-plan.md): the filter core takes a T-array of state-
// innovation covariances Q_t, a T-array of measurement loadings Z_t AND a
// T-array of measurement covariances R_t -- the full time-varying form
// spec §2.2 contracts. lw_sv routes its SV through R_t (in the
// marginalized LW form the SV shocks are MEASUREMENT errors; Q is
// constant); UCSV's trend-shock SV enters the STATE innovation, which is
// what Q_t is for; an authored model with a DATA-DEPENDENT loading (a
// state multiplied by a lagged observable or an exogenous series -- the
// TVP regression / TVP-AR / TVP-VAR, S9 E4) routes the data through Z_t.
// Thin overloads below delegate the constant cases with rep_array so call
// sites read naturally -- they are wrappers, not second filter
// implementations. The array form is deliberately family-agnostic:
// callers build Q_t / Z_t / R_t however their family defines them.
//
// Model (Hamilton/HLW notation, mirrored exactly by
// macrotoolkit.smoother._kf_core -- gate G1 holds the two to <1e-8):
//
//   xi_t   = F_t xi_{t-1} + w_t,        w_t ~ N(0, Q_t)     (state, dim n)
//   yobs_t = A' x_t + Z_t xi_t + e_t,   e_t ~ N(0, R_t)     (obs m, exog k)
//
// Initial state: explicit (xi00 = xi_{0|0}, P00 = P_{0|0}) -- spec §2.2
// forbids ad-hoc diffuse hacks; the caller supplies the prior mean/cov.
//
// Numerics (spec §2.2): Cholesky factorization of the innovation covariance
// for both the log-determinant and every solve (no inverse, no det); each
// covariance explicitly re-symmetrized after construction/update. Operation
// order matches the Python mirror step for step. The constant-Q overload's
// arithmetic (F P F' + Q[t] with every Q[t] the same matrix) is identical
// to the pre-S6 constant-Q filter's, and the constant-Z overloads'
// arithmetic (Z[t] P Z[t]' with every Z[t] the same matrix) is identical
// to the pre-S9 constant-Z filter's, so constant-case likelihoods are
// unchanged to output resolution (pinned by tests/test_g1_mirror.py:
// tests/fixtures/g1/pre_qt_stan_loglik.csv, pre_zt_stan_loglik.csv).
//
// Missing observations (E7, issue #15): a NaN in yobs[t, j] marks row j as
// missing at t. Each period's update keeps only the observed rows of yobs,
// A'x_t, Z[t] and R[t] (multi-indexing; a period with nothing observed
// keeps the prediction). No signature changed: complete data select every
// row, and the arithmetic is the pre-E7 filter's operation for operation
// (pinned exactly by tests/fixtures/g1/pre_mask_loglik.csv, all seven G1
// paths).

/**
 * Kalman-filter log-likelihood, time-varying state-innovation covariance,
 * measurement loadings AND measurement covariance (the core).
 *
 * @param yobs T x m observations (row t = observation vector at t); a NaN
 *             entry marks a MISSING observation (E7): that row is left out
 *             of period t's update
 * @param x    T x k exogenous regressors entering the measurement equation
 * @param F    array of T n x n state transitions (F[t] maps xi_{t-1} to
 *             xi_t; E6)
 * @param Q    array of T n x n state innovation covariances (Q[t] used at t)
 * @param A    k x m exogenous loading (measurement mean adds A' x_t)
 * @param Z    array of T m x n state loadings (Z[t] used at t)
 * @param R    array of T m x m measurement covariances (R[t] used at t)
 * @param xi00 n-vector initial state mean xi_{0|0}
 * @param P00  n x n initial state covariance P_{0|0}
 * @return total log-likelihood sum_t log p(yobs_t | yobs_{1:t-1})
 */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, array[] matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  int T = rows(yobs);
  int m = cols(yobs);
  int n = rows(xi00);
  vector[n] xi_tt = xi00;
  matrix[n, n] P_tt = P00;
  real ll = 0;

  if (size(R) != T) {
    reject("kalman_loglik: size(R) = ", size(R), " must equal T = ", T);
  }
  if (size(Q) != T) {
    reject("kalman_loglik: size(Q) = ", size(Q), " must equal T = ", T);
  }
  if (size(Z) != T) {
    reject("kalman_loglik: size(Z) = ", size(Z), " must equal T = ", T);
  }
  if (size(F) != T) {
    reject("kalman_loglik: size(F) = ", size(F), " must equal T = ", T);
  }

  for (t in 1:T) {
    vector[n] xi_tp = F[t] * xi_tt;
    matrix[n, n] P_tp = F[t] * P_tt * F[t]' + Q[t];
    P_tp = 0.5 * (P_tp + P_tp');

    // E7 (missing observations): the rows observed at t are those whose
    // yobs entry is not NaN; the update uses only those rows of yobs, A'x,
    // Z[t] and R[t]. With every row observed the selection is the identity
    // and the arithmetic is the pre-E7 filter's, operation for operation.
    int m_t = 0;
    array[m] int obs_all;
    for (j in 1:m) {
      if (!is_nan(yobs[t, j])) {
        m_t += 1;
        obs_all[m_t] = j;
      }
    }
    if (m_t == 0) {
      // nothing observed: the filtered state is the prediction
      xi_tt = xi_tp;
      P_tt = P_tp;
    } else {
      array[m_t] int o = obs_all[1:m_t];
      vector[m] ax = A' * x[t]';
      matrix[m_t, n] Zo = Z[t][o];
      vector[m_t] err = yobs[t, o]' - ax[o] - Zo * xi_tp;
      matrix[m_t, m_t] S = Zo * P_tp * Zo' + R[t][o, o];
      S = 0.5 * (S + S');
      matrix[m_t, m_t] L = cholesky_decompose(S);

      vector[m_t] u = mdivide_left_tri_low(L, err);
      ll += -0.5 * (m_t * log(2 * pi()) + 2 * sum(log(diagonal(L))) + dot_self(u));

      matrix[m_t, n] ZP = Zo * P_tp;
      // K = P Z' S^-1 = (L^-1 ZP)' L^-1, using only triangular solves.
      matrix[n, m_t] K = mdivide_right_tri_low(mdivide_left_tri_low(L, ZP)', L);
      xi_tt = xi_tp + K * err;
      P_tt = P_tp - K * ZP;
      P_tt = 0.5 * (P_tt + P_tt');
    }
  }
  return ll;
}

// ---------------------------------------------------------------------------
// Constant-F overload (E6): every pre-E6 call site reaches the core through
// this signature (directly or through the overloads below), with T copies
// of F. A wrapper, not a second implementation.
// ---------------------------------------------------------------------------

/**
 * Constant F with time-varying Q, Z and R (the pre-E6 core's signature).
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, array[] matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, rep_array(F, rows(yobs)), Q, A, Z, R, xi00, P00);
}

// ---------------------------------------------------------------------------
// Constant-Z overloads (every pre-S9 call site): delegate to the core with
// T copies of Z. Wrappers, not second implementations.
// ---------------------------------------------------------------------------

/**
 * Time-varying Q and R, constant Z (the S6 core's signature).
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, array[] matrix Q, matrix A, matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, Q, A, rep_array(Z, rows(yobs)), R,
                       xi00, P00);
}

/**
 * Constant-Q, time-varying-R overload (lw_sv's SV variant): delegates to
 * the full filter with T copies of Q and of Z.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, matrix Q, matrix A, matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, rep_array(Q, rows(yobs)), A,
                       rep_array(Z, rows(yobs)), R, xi00, P00);
}

/**
 * Time-varying-Q, constant-R overload: delegates with T copies of R and of Z.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, array[] matrix Q, matrix A, matrix Z, matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, Q, A, rep_array(Z, rows(yobs)),
                       rep_array(R, rows(yobs)), xi00, P00);
}

/**
 * Constant-covariance overload (lw_sv's no-SV variant): delegates to the
 * full filter with T copies of Q, of Z and of R. Exists so constant call
 * sites keep reading naturally; NOT a separate filter implementation.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, matrix Q, matrix A, matrix Z, matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, rep_array(Q, rows(yobs)), A,
                       rep_array(Z, rows(yobs)), rep_array(R, rows(yobs)),
                       xi00, P00);
}

// ---------------------------------------------------------------------------
// Time-varying-Z overloads (S9 E4 call sites with constant Q and/or R).
// ---------------------------------------------------------------------------

/**
 * Time-varying Z, constant Q and R (the TVP regression / TVP-VAR with
 * constant shock scales): delegates with T copies of Q and of R.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, matrix Q, matrix A, array[] matrix Z, matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, rep_array(Q, rows(yobs)), A, Z,
                       rep_array(R, rows(yobs)), xi00, P00);
}

/**
 * Time-varying Z and R, constant Q (the TVP-AR with measurement SV):
 * delegates with T copies of Q.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, rep_array(Q, rows(yobs)), A, Z, R,
                       xi00, P00);
}

/**
 * Time-varying Z and Q, constant R (a coefficient state with SV):
 * delegates with T copies of R.
 */
real kalman_loglik(matrix yobs, matrix x,
                   matrix F, array[] matrix Q, matrix A, array[] matrix Z, matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, Q, A, Z, rep_array(R, rows(yobs)),
                       xi00, P00);
}


// ---------------------------------------------------------------------------
// Time-varying-F overloads (E6, issue #16: the accumulator states of the
// window-mean and yearly-tie pseudo-observations reset and load by period)
// with constant Q, Z and/or R: delegate with T copies. Wrappers, not second
// implementations.
// ---------------------------------------------------------------------------

/** Time-varying F; constant Q, Z, R. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, matrix Q, matrix A, matrix Z, matrix R,
                   vector xi00, matrix P00) {
  int T = rows(yobs);
  return kalman_loglik(yobs, x, F, rep_array(Q, T), A, rep_array(Z, T), rep_array(R, T), xi00, P00);
}

/** Time-varying F and R; constant Q, Z. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, matrix Q, matrix A, matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  int T = rows(yobs);
  return kalman_loglik(yobs, x, F, rep_array(Q, T), A, rep_array(Z, T), R, xi00, P00);
}

/** Time-varying F and Q; constant Z, R. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, array[] matrix Q, matrix A, matrix Z, matrix R,
                   vector xi00, matrix P00) {
  int T = rows(yobs);
  return kalman_loglik(yobs, x, F, Q, A, rep_array(Z, T), rep_array(R, T), xi00, P00);
}

/** Time-varying F, Q and R; constant Z. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, array[] matrix Q, matrix A, matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, Q, A, rep_array(Z, rows(yobs)), R, xi00, P00);
}

/** Time-varying F and Z; constant Q, R. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, matrix Q, matrix A, array[] matrix Z, matrix R,
                   vector xi00, matrix P00) {
  int T = rows(yobs);
  return kalman_loglik(yobs, x, F, rep_array(Q, T), A, Z, rep_array(R, T), xi00, P00);
}

/** Time-varying F, Z and R; constant Q. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, matrix Q, matrix A, array[] matrix Z, array[] matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, rep_array(Q, rows(yobs)), A, Z, R, xi00, P00);
}

/** Time-varying F, Q and Z; constant R. */
real kalman_loglik(matrix yobs, matrix x,
                   array[] matrix F, array[] matrix Q, matrix A, array[] matrix Z, matrix R,
                   vector xi00, matrix P00) {
  return kalman_loglik(yobs, x, F, Q, A, Z, rep_array(R, rows(yobs)), xi00, P00);
}
