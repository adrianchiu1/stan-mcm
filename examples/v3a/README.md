# HLW-SV-V3a in the authored grammar (issue #23)

HLW-SV-V3a is rstar-mcm's production LE1/GE1 model
(`notebooks/models/le1/truth/hlw_sv_v3a_stan`). This folder states it in
stan-mcm's own grammar: equations in `spec.yaml`, compiled by the shared
templates. None of rstar's Stan program is used. It is HLW's IS curve and
Phillips curve with:

- c = 1;
- 2020Q2-Q4 pulse dummies;
- SV on both measurement shocks, with a fixed start and an inverse-gamma
  walk variance;
- inverse-gamma priors on the three state variances;
- jointly truncated normal coefficients;
- a z anchor (the mean of z over 1985Q1-2005Q4 is 0, sd 0.001);
- a tie of the annual-mean gap to the official average gap in each year
  1985-2005 (sd 1.0).

`build_spec.py` writes `spec.yaml` and lists the correspondence item by
item.

| file | what it is |
|---|---|
| `build_spec.py` | the model in the DSL; writes `spec.yaml` |
| `spec.yaml` | the run spec (rstar's sampler settings and seed) |
| `data/us_v3a.csv` | rstar's US inputs, 1950Q2-2025Q4 (four pre-sample quarters, then 1951Q2-2025Q4) |
| `make_data.py` | builds the CSV from an rstar checkout (read-only) and checks every rebuilt regressor against rstar's |
| `make_reference.py` | rstar's own log density at 20 points -> `tests/fixtures/v3a/us_rstar_points.json` |
| `compare_fit.py` | the full fit against rstar's stored posterior -> `comparison/` |

To run:

```bash
RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/make_data.py
```

```bash
RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/make_reference.py
```

```bash
pytest tests/test_e23_v3a_e2e.py
```

```bash
RSTAR_MCM_ROOT=/path/to/rstar-mcm python examples/v3a/compare_fit.py
```

The rstar checkout must hold the V3a folder.

## Density gate

stan-mcm's program, rendered from `spec.yaml` and fed the CSV, gives
rstar's own log density (CmdStan `log_prob`, `jacobian=False`) at 20 points
to within 9.0e-10. The points are the Gibbs start and 19 stored posterior
draws with fresh volatility paths, chosen as rstar's `tests/test_density.py`
chooses them. The constant that stan-mcm's `~` statements drop is restored
analytically from the prior table: -593.0020827906. It is not fitted.

## Full fit against rstar's stored posterior

See `comparison/summary.json` and the section below (filled in from the
run).
