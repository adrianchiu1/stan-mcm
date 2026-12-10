# HLW-SV-V3a in stan-mcm: a note for rstar-mcm's owner (issue #23)

stan-mcm now expresses HLW-SV-V3a (rstar-mcm,
`notebooks/models/le1/truth/hlw_sv_v3a_stan`) in its own grammar
(`examples/v3a/spec.yaml`). It was built from the equations: none of rstar's
Stan program or Python model code was copied. Nothing in rstar-mcm was
edited. The checkout was only read: its data code was imported, its Stan
program was compiled from a copy in a temporary directory, and its stored
outputs were loaded.

## What was checked

- **Inputs.** `examples/v3a/make_data.py` builds stan-mcm's CSV from rstar's
  `frame("US")` and `v3a.make("US")`. Every regressor rstar's Stan data
  carry is rebuilt from the CSV by the authored model's own lags and
  compared with rstar's:
  - `y`, `p`, `yl1`, `yl2`, `rbar`, `PL`, `D`;
  - the y* part of x0, g0 and hP0;
  - the year-tie targets `tB`.
  
  All agree exactly (0.0).
- **Log density.** At 20 points, rstar's `hlw_sv_v3a.stan` and stan-mcm's
  rendered program give the same `log_prob` (`jacobian=False`) within
  9.0e-10, against a 1e-8 gate. The points are the Gibbs start and 19
  stored posterior draws with fresh volatility paths, chosen as in
  `tests/test_density.py`. The comparison adds back the constants dropped
  by stan-mcm's `~` statements, computed from the prior table.
- **Full fit.** 4 chains x 1500 + 1500, rstar's settings and seed, compared
  with `out/v3a/US.params.npz` and `US.csv`. See the section below.

## Changes rstar-mcm would need

None. The density agrees within 9.0e-10 with rstar as it stands, and the
inputs are reproduced exactly.

## Observations (for information; no change requested)

1. **Where the z anchor is observed.** rstar processes the z anchor at
   t = T. stan-mcm observes the same accumulator at the window's last
   quarter, 2005Q4. S has no shock after the window (w = 0), so the joint
   density is the same; the 20-point agreement confirms this.
2. **The truncation constant.** Both programs restrict the support with
   declared bounds and leave out the normalizing constant of the jointly
   truncated normals. It depends only on hyperparameters. If V3a's
   marginal likelihood is ever compared across prior settings, that
   constant would have to be added on both sides.
3. **The g block of P0.** stan-mcm declares an initial state by its sd, so
   P0's g block is sqrt(0.5)^2 = 0.5000000000000001 instead of 0.5. The
   effect on the density is far below the gate.

## Full fit against the stored posterior

(Filled in from `examples/v3a/comparison/summary.json`.)
