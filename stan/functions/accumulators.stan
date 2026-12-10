// accumulators.stan -- pseudo-observation accumulator states (issue #17:
// a window-mean linear restriction; issue #18 reuses it for temporal-
// aggregate ties). Included by a rendered program only when the model
// declares a restriction, so no other program's text changes.
//
// A restriction i observes a linear functional of the state averaged (or
// summed) over a set of periods. It is carried by an accumulator state
//
//   acc_{i,t} = c[t, i] * acc_{i,t-1} + u[t, i] * (Lw[i] * xi_t)
//
// (c = 0 resets the accumulator, u is the period's weight, Lw[i] the
// state loading of the functional) and observed, with a fixed measurement
// sd, in the periods the restriction names (the other cells of its
// pseudo-observation column are missing -- E7). Substituting
// xi_t = F_t xi_{t-1} + w_t, with W_t = diag(u[t]) Lw:
//
//   F_aug[t] = [ F_t       0         ]     Q_aug[t] = G_t Q_t G_t',
//              [ W_t F_t   diag(c_t) ]     G_t = [ I_n ; W_t ],
//
// so the accumulators need the time-varying transition of E6. The
// measurement side appends an identity block for the accumulators to Z,
// a zero block to A and diag(sd^2) to R. The Python mirror is
// macrotoolkit.accumulators (same operations, same order).

/**
 * The augmented transition path: F_aug[t] = [F[t], 0; W_t F[t], diag(c[t])].
 *
 * @param F   array of T n x n transitions
 * @param Lw  r x n state loadings of the r functionals
 * @param u   T x r per-period weights
 * @param c   T x r per-period carry factors (0 = reset, 1 = carry)
 * @return    array of T (n + r) x (n + r) transitions
 */
array[] matrix accumulator_F(array[] matrix F, matrix Lw, matrix u, matrix c) {
  int T = size(F);
  int n = cols(Lw);
  int r = rows(Lw);
  array[T] matrix[n + r, n + r] Fa;
  for (t in 1:T) {
    matrix[r, n] W = diag_pre_multiply(u[t]', Lw);
    Fa[t] = rep_matrix(0, n + r, n + r);
    Fa[t][1:n, 1:n] = F[t];
    Fa[t][(n + 1):(n + r), 1:n] = W * F[t];
    for (i in 1:r) {
      Fa[t][n + i, n + i] = c[t, i];
    }
  }
  return Fa;
}

/** Constant F: T copies, then the path version. */
array[] matrix accumulator_F(matrix F, matrix Lw, matrix u, matrix c) {
  return accumulator_F(rep_array(F, rows(u)), Lw, u, c);
}

/**
 * The augmented state-innovation covariance path: Q_aug[t] = G_t Q[t] G_t'
 * with G_t = [I_n; W_t], built blockwise and re-symmetrized.
 */
array[] matrix accumulator_Q(array[] matrix Q, matrix Lw, matrix u) {
  int T = size(Q);
  int n = cols(Lw);
  int r = rows(Lw);
  array[T] matrix[n + r, n + r] Qa;
  for (t in 1:T) {
    matrix[r, n] W = diag_pre_multiply(u[t]', Lw);
    matrix[n, r] QW = Q[t] * W';
    Qa[t][1:n, 1:n] = Q[t];
    Qa[t][1:n, (n + 1):(n + r)] = QW;
    Qa[t][(n + 1):(n + r), 1:n] = QW';
    Qa[t][(n + 1):(n + r), (n + 1):(n + r)] = W * QW;
    Qa[t] = 0.5 * (Qa[t] + Qa[t]');
  }
  return Qa;
}

/** Constant Q: T copies, then the path version. */
array[] matrix accumulator_Q(matrix Q, matrix Lw, matrix u) {
  return accumulator_Q(rep_array(Q, rows(u)), Lw, u);
}

/** Z_aug = [Z, 0; 0, I_r] (the accumulators are observed directly). */
matrix accumulator_Z(matrix Z, int r) {
  int m = rows(Z);
  int n = cols(Z);
  matrix[m + r, n + r] Za = rep_matrix(0, m + r, n + r);
  Za[1:m, 1:n] = Z;
  for (i in 1:r) {
    Za[m + i, n + i] = 1;
  }
  return Za;
}

/** Z_t path version. */
array[] matrix accumulator_Z(array[] matrix Z, int r) {
  int T = size(Z);
  array[T] matrix[rows(Z[1]) + r, cols(Z[1]) + r] Za;
  for (t in 1:T) {
    Za[t] = accumulator_Z(Z[t], r);
  }
  return Za;
}

/** R_aug = [R, 0; 0, diag(sd^2)] (fixed pseudo-observation noise). */
matrix accumulator_R(matrix R, vector sd) {
  int m = rows(R);
  int r = rows(sd);
  matrix[m + r, m + r] Ra = rep_matrix(0, m + r, m + r);
  Ra[1:m, 1:m] = R;
  for (i in 1:r) {
    Ra[m + i, m + i] = square(sd[i]);
  }
  return Ra;
}

/** R_t path version. */
array[] matrix accumulator_R(array[] matrix R, vector sd) {
  int T = size(R);
  array[T] matrix[rows(R[1]) + rows(sd), rows(R[1]) + rows(sd)] Ra;
  for (t in 1:T) {
    Ra[t] = accumulator_R(R[t], sd);
  }
  return Ra;
}
