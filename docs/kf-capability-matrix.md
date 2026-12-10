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
| Missing observations | **Built + validated (E7, issue #15)**: a NaN in `yobs` marks a missing cell; the core selects the observed rows of `yobs`, `A'x_t`, `Z_t`, `R_t` per period (nothing observed: no update) in `kalman_loglik_tv.stan` and `_kf_core`; no signature changed. Complete-data pin EXACT (0.0) on all seven G1 paths, Stan and Python (`tests/fixtures/g1/pre_mask_loglik.csv`); masked G1 paths at <= 9.1e-12; the masked filter equals the joint Gaussian of the observed cells to 6.3e-15 relative; the DK plus path carries the mask (zero-noise seam exact, MC convergence to the masked RTS smoother); authored `model.options.missing` (loader accepts empty cells only there; a missing series cannot be used as data; HD omitted with the reason) | No | **V3a** (anchor and tie rows observed once / once a year) -- DFM mixed frequency next | Playbook as `R_t`/`Q_t`/`Z_t`; the run-hash consequence taken once more (DECISIONS.md 2026-12-10). Measurement shocks are NaN where missing. |
| Time-varying `Z_t` (measurement loadings) | **Built + validated (S9)**: `array[] matrix Z` core with seven delegating constant overloads, Python mirror `_as_Z_path` (filter, RTS inputs, DK plus path, shock recovery); G1 at ≤7.3e-12 over seven paths (the five S8 paths + `loglik_tvz` + the full `Z_t`/`Q_t`/`R_t` core); the constant-Z Stan values reproduce the pre-S9 program EXACTLY on all five S8 paths (fixture pin) | No | **Authored E4** (done): a state multiplied by a lagged observable / exogenous series -- the TVP regression, TVP-AR(1)-SV, TVP-VAR | Done by the `R_t`/`Q_t` playbook; the run-hash consequence taken once more (DECISIONS.md 2026-09-05). `A_t` (a time-varying exogenous map) is still not built: a product of a state and a regressor IS the `Z_t` route, so no family has needed it. |
| Time-varying transition `F_t` / drift paths (Primiceri) | **Built + validated (E6, issue #16)** in the shared filter: `array[] matrix F` core with eight delegating overloads (the constant-F one carries every pre-E6 call site), Python mirror `_as_F_path` (filter, RTS gain with `F[t + 1]`, DK plus path, shock recovery, `propagate_state_shock`); G1 at ≤2.2e-11 on three F_t paths (F_t alone, the full F_t/Z_t/Q_t/R_t core, the same masked); a joint-Gaussian oracle pins the filter and the RTS moments; the constant-F values reproduce the pre-E6 program EXACTLY on all nine G1 paths (fixture pin). **Not authored**: a product in a transition equation is still rejected; IRFs refuse an F_t path | No | The HLW-SV-V3a pseudo-observation accumulators (issues #17, #18) -- reset and load by period; TVP-VAR in the transition (Primiceri 2005) later | The run-hash consequence taken once more (DECISIONS.md 2026-12-10). Primiceri still needs the authored F_t route, SV on the coefficient shocks' full covariance and the `A_t` drift. |
| Linear restrictions on states as pseudo-observations (window mean) | **Built + validated (issue #17)**: authored `restrictions` (`window_mean`: the mean over a date window of a linear combination of state slots, observed with a fixed sd); each is an accumulator state (`stan/functions/accumulators.stan` + `macrotoolkit.accumulators`, G1 at 1.5e-11) that resets at the window start, so F becomes an F_t path (E6) and the pseudo-observation is missing outside its observation period (E7); state draws condition on it through the Durbin-Koopman backward smoother (`kalman_smoother(method="dk")`, which never factors the singular P_{t+1\|t}); joint-Gaussian oracle, authored mirror 1.1e-13, pre-registered recovery PASS (pooled 0.867) | No | **HLW-SV-V3a** (the z anchor: mean z over 1985Q1-2005Q4 observed as 0, sd 0.001) | Outputs (HD, IRF, fan, prior predictive) read the structural states only. Temporal-aggregate ties to external estimates reuse the accumulators (issue #18). |
| Temporal-aggregate ties to external estimates (calendar-year means) | **Built + validated (issue #18)**: authored `period_mean` restrictions -- for each listed year, the year's mean of a linear combination of state slots observed at the year's last period with a fixed sd, as a constant or as the year's mean of an observable minus an `auxiliary` data series (a yearly external estimate; empty cells allowed); one #17 accumulator per restriction, reset at each tied year's first period; quarterly, monthly or annual data, each tied year wholly inside the estimation rows; joint-Gaussian oracle (several observations per accumulator, with and without the window anchor, masked data and F_t) loglik <= 2.3e-13, authored mirror 5.7e-13, pre-registered recovery PASS (pooled 0.883) | No | **HLW-SV-V3a** (the yearly y* tie: mean_year(y) - official gap, 1985-2005, sd 1.0) | No Stan change (the #17 functions). |
| Phillips curve with a constant and free lag weights (data-minus-state gap) | **Expressible, checked (issue #19)**: no code change -- the authored grammar compiles `p = k + rho1*p[-1] + rho2*mean(p[-2], p[-3], p[-4]) + b*(y[-1] - ystar[-1]) + e_pi` into a `Const`, an `ObsLag` and an `ObsLagMean` regressor column, each with its own parameter, and a loading of -b on y*'s lag slot; the compiled row equals V3a's PC innovation from the equation at random points (1e-12), authored mirror 1.5e-11, a fit runs | No | **HLW-SV-V3a** | The joint bound rho1 + rho2 < 1 is #22's dependent bounds. |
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
