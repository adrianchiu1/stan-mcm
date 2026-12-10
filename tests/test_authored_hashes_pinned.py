"""Issue #17 guard: adding restrictions (accumulator pseudo-observations)
to the authored family must not change any EXISTING authored spec's
rendered program or estimation identity. Every authored example spec's
rendered-source SHA-256 and canonical estimation YAML are pinned to a
fixture captured on the E6 tree, before any #17 edit to the authored
schema or template (the S7 guard's pattern, for the authored family)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from macrotoolkit.render import render_stan_source, stan_source_hash
from macrotoolkit.run import build_render_context
from specs.schema import get_family
from specs.schema.base import load_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "render" / "pre_restrictions_authored_hashes.json"
SPECS = sorted(
    str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "examples" / "handbook").glob("*/spec.yaml")
)


def current_hashes() -> dict[str, dict[str, str]]:
    out = {}
    for rel in SPECS:
        spec = load_spec(str(REPO_ROOT / rel))
        source = render_stan_source(get_family(spec.model.family).template, build_render_context(spec))
        out[rel] = {
            "stan_source_sha256": stan_source_hash(source),
            "estimation_yaml_sha256": hashlib.sha256(spec.to_estimation_yaml().encode("utf-8")).hexdigest(),
        }
    return out


@pytest.mark.parametrize("rel", SPECS)
def test_authored_render_and_estimation_identity_unchanged(rel: str) -> None:
    pinned = json.loads(FIXTURE.read_text())
    assert rel in pinned, f"{rel} has no pinned identity (a new example? add it with a recorded decision)."
    assert current_hashes()[rel] == pinned[rel], (
        f"{rel}: the rendered Stan source or the canonical estimation spec changed -- an existing authored spec's "
        f"run identity would move. Restrictions (#17) add behind a conditional; they never edit existing output."
    )


if __name__ == "__main__":  # capture the fixture (run ONCE on the tree before the change)
    FIXTURE.write_text(json.dumps(current_hashes(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE}")
