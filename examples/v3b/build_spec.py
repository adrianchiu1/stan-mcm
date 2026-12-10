"""Write ``spec.yaml``: HLW-SV-V3b, which is V3a (examples/v3a) with the
Phillips-curve constant k fixed at 0.

The owner, 10 December 2026, after the V3a Phillips-curve decomposition
showed k offsetting the level of the output gap (rstar register M-111):
"We need to do a Mk3b with k restricted to 0. Not prior = N(0,1). K=0".
HLW's Phillips curve has no constant. Everything else is V3a's: the
data (rstar's US inputs, examples/v3a/data/us_v3a.csv), the IS curve,
the free lag weights rho1 and rho2, the priors, SV, initial states, the
z anchor, the 1985-2005 gap ties and the sampler settings and seed.

V3b exists only in stan-mcm. rstar-mcm is read-only from here, and its
V3a stays locked (rstar register M-132); adopting k = 0 there would be a
new rstar version, for its owner (docs/v3a-note-for-rstar-owner.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3a"))
from build_spec import v3a_model, v3a_spec  # noqa: E402


def v3b_spec(**sampler):
    return v3a_spec(model=v3a_model(pc_constant=False, name="hlw_sv_v3b"), data_file="../v3a/data/us_v3a.csv",
                    **sampler)


def main() -> None:
    out = HERE / "spec.yaml"
    out.write_text(yaml.safe_dump(v3b_spec().model_dump(mode="json"), sort_keys=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
