"""Write ``specs/<variant>/<market>.yaml``: HLW-SV-V3b and its sensitivity variants, every market.

V3b is V3a (examples/v3a) with the Phillips-curve constant k fixed at 0. The owner,
10 December 2026, after the V3a Phillips-curve decomposition showed k offsetting the
level of the output gap (rstar register M-111): "We need to do a Mk3b with k restricted
to 0. Not prior = N(0,1). K=0". HLW's Phillips curve has no constant. Then: "I need
everything to be rerun. k=0 is a basic specification for HLW and I need to ensure all
our conclusions still stand", with all of the reruns proposed, full length, on the six
markets and the G6.

Everything not named below is V3a's: rstar's inputs per market (examples/v3a/data/),
the IS curve (no intercept; only the 2020 pulse dummies), the free lag weights, priors,
SV, initial states, the z anchor (mean z = 0 over 1985-2005, sd 0.001), the gap ties
(each year's mean gap = the official gap, sd 1.0; 1985-2005, EA and G6 1991-2005) and
the sampler settings and seed.

Variants (each with k = 0):
  v3b        the model
  zconst     z constant (no z shock), level free (diffuse start), no z anchor: the model
             of HLW's stage 2 and of Buncic's corrected test, as rstar's
             is_only/stage2_lambda_z.py sets it (s_z ~ 0, level free); the break tests run
             on its gap, g and IS residual (examples/v3b/stage2.py)
  sz_hn      s_z ~ half-normal with 95% in [0, 0.15] (sd 0.15/1.96), rstar's first choice
  sz_ig01    s_z^2 ~ inverse gamma with s_z's 95% interval [0.01, 0.15]
  sz_ig03    the same with [0.03, 0.15]
  sz_ig05    the same with [0.05, 0.15]   (the model's own is [0.02, 0.15])
  noties     without the official-gap ties (rstar's V2a with k = 0)
  noanchor   without the z anchor (rstar's "no anchor" IS version, M-106)
  pc_wide    b, rho1, rho2 prior sds doubled (1.0, 0.6, 0.6)
  pc_narrow  b, rho1, rho2 prior sds halved (0.25, 0.15, 0.15)

V3b exists only in stan-mcm. rstar-mcm is read-only from here, and its V3a stays locked
(rstar register M-132); adopting k = 0 there would be a new rstar version, for its owner.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3a"))
from build_spec import MARKET_RULES, v3a_parts, v3a_spec  # noqa: E402

from macrotoolkit import authoring as au  # noqa: E402

MARKETS = tuple(MARKET_RULES)
#: s_z^2 ~ IG(alpha, beta) whose s_z has 2.5% below the lower bound and 97.5% below 0.15, solved by
#: examples/v3b/stage2.py:ig_for_interval (tests/test_e23_v3b.py re-solves them; the same solver gives
#: the model's own [0.02, 0.15] prior, rstar's (1.3562433435960242, 0.0017609268462307017)).
IG_SZ = {"sz_ig01": (0.8917110408463708, 0.00034568317864547266),
         "sz_ig03": (1.9177696288907187, 0.004885461806731503),
         "sz_ig05": (3.645396308919697, 0.02057395645730797)}
#: series with empty pre-sample cells the model never reads (issue #24): y_{-3}, y_{-4} in CA, EA and JP,
#: r_{-3}, r_{-4} in AU (rstar's frames start there). The compile checks that no reference reads them.
PRESAMPLE_GAPS = {"CA": ["y"], "EA": ["y"], "JP": ["y"], "AU": ["r"]}
VARIANTS = ("v3b", "zconst", "sz_hn", "sz_ig01", "sz_ig03", "sz_ig05", "noties", "noanchor", "pc_wide", "pc_narrow")


def variant_parts(variant: str, market: str) -> dict:
    parts = copy.deepcopy(v3a_parts(pc_constant=False, market=market))
    prm, shk, rst = parts["parameters"], parts["shocks"], parts["restrictions"]
    if market in PRESAMPLE_GAPS:
        parts["presample_missing"] = list(PRESAMPLE_GAPS[market])
    if variant == "v3b":
        pass
    elif variant == "zconst":
        parts["transition"] = [t if not t.startswith("z =") else "z = z[-1]" for t in parts["transition"]]
        del prm["v_z"], shk["e_z"], rst["z_anchor"]
    elif variant == "sz_hn":
        del prm["v_z"]
        prm["s_z"] = au.half_normal(0.15 / 1.96)
        shk["e_z"] = au.shock("s_z")
    elif variant in IG_SZ:
        prm["v_z"] = au.inv_gamma(*IG_SZ[variant])
    elif variant == "noties":
        del rst["gap_ties"]
        parts["auxiliary"] = []
    elif variant == "noanchor":
        del rst["z_anchor"]
    elif variant in ("pc_wide", "pc_narrow"):
        f = 2.0 if variant == "pc_wide" else 0.5
        prm["b"] = au.normal(0.1, 0.5 * f, lower=0.0)
        prm["rho2"] = au.normal(0.3, 0.3 * f, lower=-1.0, upper=1.0)
        prm["rho1"] = au.normal(0.5, 0.3 * f, lower=-1.0, upper=[1.0, "1 - rho2"])
    else:
        raise ValueError(variant)
    return parts


def variant_spec(variant: str, market: str):
    name = "hlw_sv_v3b" if variant == "v3b" else f"hlw_sv_v3b_{variant}"
    parts = variant_parts(variant, market)
    spec = v3a_spec(model=au.Model(name, **parts), data_file=f"../../../v3a/data/{market.lower()}_v3a.csv")
    if not parts.get("auxiliary"):
        spec.data.mapping.pop("gap_off", None)
    return spec


def spec_path(variant: str, market: str) -> Path:
    return HERE / "specs" / variant / f"{market.lower()}.yaml"


def main() -> None:
    for v in VARIANTS:
        for m in MARKETS:
            out = spec_path(v, m)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(variant_spec(v, m).model_dump(mode="json"), sort_keys=False))
    print(f"wrote {len(VARIANTS) * len(MARKETS)} specs under {HERE / 'specs'}")


if __name__ == "__main__":
    main()
