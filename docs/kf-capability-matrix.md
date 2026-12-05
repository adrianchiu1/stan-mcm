# KF/smoother capability matrix

The item-5 deliverable of the S5 docs pass (`plans/S5-decisions.md`):
what the shared Kalman machinery (`stan/functions/kalman_loglik_tv.stan` +
its ~1e-12 Python mirror `macrotoolkit/smoother.py`, gates G1/G5a) can and
cannot do today, scoped against **UCSV as family #2** and the further
roadmap families (DFM, VAR-SV). Doctrine (S5-decisions item 5): **nothing
here is built speculatively** — a capability is added when the family that
needs it arrives, behind the same G1-mirror gate.

UCSV = Stock–Watson unobserved-components trend inflation with SV on both
the trend and transitory shocks: `pi_t = tau_t + eps_t`,
`tau_t = tau_{t-1} + eta_t`, `eps_t ~ N(0, exp(h_eps,t))`,
`eta_t ~ N(0, exp(h_eta,t))` — univariate, complete data, no exogenous
regressors, both SV flags exercised.

| Capability | Status today | UCSV needs it? | First family that does | Notes |
|---|---|---|---|---|
| Time-varying measurement covariance `R_t` | **Built + validated** (S3 generalization; G1 at ~5.5e-12 on constant, time-varying, and production SV composition paths) | **Yes** (transitory-shock SV) | lw_sv (done) | Array-of-matrices interface; constant case delegates via `rep_array`/`_as_R_path`. |
| Time-varying state innovation covariance `Q_t` | **Built + validated (S6)**: `array[] matrix Q` core with three delegating constant overloads, Python mirror `_as_Q_path`; G1 at ≤7.3e-12 over five paths (constant, tv-R, R-SV composition, tv-Q, Q-SV composition); the constant-Q Stan values reproduce the pre-S6 program EXACTLY (fixture pin) | **Yes** (trend-shock SV enters the STATE innovation) | **UCSV** (done) | Done by the `R_t` playbook; the run-hash consequence (every lw_sv spec re-identified once) taken deliberately per the 2026-08-31 precedent — DECISIONS.md 2026-09-04. |
| Explicit informative initial state `(xi00, P00)` | **Built + validated** (spec §2.2: mean/cov passed explicitly; G5a used HLW's exact values) | Yes (a diffuse-ish explicit prior on tau_0, same pattern as y*_0) | lw_sv (done) | |
| Exact diffuse initialization (Koopman exact-diffuse recursions) | **Not built** (explicit large-variance priors stand in) | No — an explicit `tau_0 ~ N(pi_1, big)` prior is the established pattern here | DFM, possibly (large cross-sections make init precision matter more) | Build only with a mirror gate; exact-diffuse changes the first-step algebra, not just inputs. |
| Missing observations | **Built and validated (E7, 2026-12-05)**: row-selection step in a SEPARATE Stan file `stan/functions/kalman_loglik_tv_missing.stan` (`kalman_loglik_missing`: `Q_t`/`Z_t`/`R_t` core + seven constant overloads; included only by programs that declare missing observations, so every complete-data render and run id is unchanged), Python mirror `smoother._kf_core_missing` + `mask=` on `kalman_loglik`/`kalman_smoother`/`simulate_smoother_draw`/`recover_shocks`; missingness passed as an integer observed mask `obs_mask` (T x m, masked `yobs` written as 0.0, never read); G1 over 50 systems x 7 mask patterns (gate 1e-8; Stan side max 9.1e-13), the all-observed mask EXACT vs the complete filter, a dense joint-Gaussian oracle for loglik and RTS moments, the DK seam/MC moments; recovery (20 datasets, 22% missing: coverage 0.933, true-state band coverage 0.886 / 0.890 at missing periods) and SBC (100 replications, chi^2 p >= 0.081) PASS (DECISIONS.md 2026-12-05) | No | **Authored** (`model.options.missing_observables`; observables not fed back as regressors) -- for the r* suite's GE2 unbalanced panel; DFM / mixed frequency next | Data layer: registry `dynamic_missing_allowed`, the loader accepts empty/NaN cells only in declared columns. Not offered for lw_sv (every observable is fed back) or UCSV (possible, not needed yet). Measurement shocks at missing entries are NaN; the HD identity is checked at observed entries. DECISIONS.md 2026-12-05. |
| Scale priors for shock variances | half_normal on the sd (S7 default); **inverse-gamma (df, mode) on the VARIANCE (E7/IG, 2026-12-05)**: `{dist: inv_gamma, df, mode}` on a shock's `sd` parameter, Stan `inv_gamma(df/2, mode*(df+2)/2)` on `sd^2` + Jacobian -- the p = 1 case of the Del Negro et al. world-real-rate package's IW(df, mode*(df+p+1)); **truncated normal on the sd (E8, 2026-12-05)**: `{dist: normal, mu, sd, lower: 0}` on a shock's `sd` (lw_sv commit 9532a6f's centred trend-scale prior: `real<lower=0> s; s ~ normal(mu, sd);`, rejection sampler); prior-predictive checked on the Python sampler and the stamped Stan statement | No | Authored (GE2's trend-volatility prior) | `specs/schema/authored.py::InvGammaPrior`, `is_truncated_normal_scale`; `tests/test_iw_prior.py`, `tests/test_e8_iw_prior.py`. |
| Correlated state shocks (full `Q` block) + joint inverse-Wishart prior | **Built and validated (E8, 2026-12-05)**: `model.options.shock_blocks` `{name: {shocks: [..], prior: {dist: inv_wishart, df, mode}}}`, members declared `{block: name}`; Stan `cov_matrix[p]` under `inv_wishart(df, mode*(df+p+1))` (mode = a vector diagonal or a full SPD matrix; p = 1 reduces to the IG mapping; or Primiceri's `{df, scale}` form, S as given), block terms `coef * Sig[a, b]` in `Q`/`Q_t` (no change to `kalman_loglik_tv.stan`: renders without blocks byte-identical, no run re-identified), `sd_<shock>` / `corr_<a>_<b>` generated quantities. Python mirror: the dense filter/RTS/DK already took a full `Q`; `CompiledModel.build_Q` adds the block terms, Bartlett IW prior sampler, correlated forward-simulation noise. G1 through the production template with 2x2 and 3x3 blocks, complete and masked (100 points, max 2.3e-13); IW prior checks on both sides; recovery and SBC on a 2x2 block (DECISIONS.md 2026-12-05, E8) | No | **Authored** (GE2: correlated trend innovations, the Del Negro package's IW) | State shocks only (no correlated `R`), no SV on a member. IRFs of a member are one-sd impulses in that shock alone (not orthogonalised); conditional forecasts and sign-restriction rotations refuse correlated shocks. LKJ alternative recorded, not built. |
| Time-varying `Z_t` (measurement loadings) | **Built + validated (S9)**: `array[] matrix Z` core with seven delegating constant overloads, Python mirror `_as_Z_path` (filter, RTS inputs, DK plus path, shock recovery); G1 at ≤7.3e-12 over seven paths (the five S8 paths + `loglik_tvz` + the full `Z_t`/`Q_t`/`R_t` core); the constant-Z Stan values reproduce the pre-S9 program EXACTLY on all five S8 paths (fixture pin) | No | **Authored E4** (done): a state multiplied by a lagged observable / exogenous series -- the TVP regression, TVP-AR(1)-SV, TVP-VAR | Done by the `R_t`/`Q_t` playbook; the run-hash consequence taken once more (DECISIONS.md 2026-09-05). `A_t` (a time-varying exogenous map) is still not built: a product of a state and a regressor IS the `Z_t` route, so no family has needed it. |
| Time-varying transition `F_t` / drift paths (Primiceri) | **Not built** (a product in a transition equation is rejected as E6) | No | TVP-VAR in the transition (Primiceri 2005) -- S10 E6 | Same playbook: `array[] matrix F` core + overloads + mirror + G1 path; the engine's `propagate_state_shock` becomes time-varying. |
| Rank-deficient / singular `R` | **Not needed in the filter** (R diagonal, positive); simulation side handles rank-deficient covariances via `_psd_sqrt` (eigendecomposition, S4) | No | VAR-SV with identities in the measurement block, if ever | Filter would need Cholesky→eigen fallback or measurement collapsing. |
| Large-n scaling (univariate/sequential filtering, steady-state KF) | **Not built** (dense `n=7` filter is trivial at T≈260) | No (UCSV is n=1: strictly cheaper than lw_sv) | Large DFMs (explicitly near the VISION non-goal boundary at >100 series) | |
| Exogenous regressor block `A'x_t` + endogenous-lag feedback map | **Built, generic** (S4.5 items 1–2: declared metadata + one engine) | Trivially (UCSV has NO x — empty feedback map, the degenerate case the engine already supports) | lw_sv (done) | |
| RTS smoother / DK simulation smoother / generic simulate-IRF-HD engine | **Built + validated** (G5a ~1e-12; G6 1e-6; S4.5 engine) | Yes — all reusable as-is once matrices exist (dimension-agnostic) | lw_sv (done) | UCSV's results module is a thin metadata + reporting-mapping declaration. |

## What adding UCSV actually required (S6 outcome)

1. **`Q_t` generalization** of `kalman_loglik_tv.stan` + the Python mirror
   — done exactly as scoped (G1 over five paths; constant-Q fixture pin
   exact; G5a/G6 unchanged).
2. Family declarations everywhere else — true, with four places the
   generic layer had lw_sv residue that had to be generalized first
   (recorded in DECISIONS.md 2026-09-04 WP2b): the smoother's
   structural-shock recovery, the engine's state noise, the report/
   figure plumbing, and the loader/HD/IRF pieces that only existed inside
   `results_lw.py` (now `results_core.py`). UCSV's own results module is
   a ~330-line declaration; the family's validation ladder is
   instantiated from `macrotoolkit/validation/` (SBC engine, recovery
   arithmetic, mirror/identity gates).
3. No missing-data, diffuse-init, TV-loading, or scaling work was done —
   per the item-5 doctrine those wait for the family that needs them
   (DFM next).
