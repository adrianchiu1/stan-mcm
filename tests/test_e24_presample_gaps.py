"""Capability #24, presample gaps: ``model.options.presample_missing`` names
observables/exogenous series whose cells may be EMPTY in the pre-sample rows
(the ``lag_depth`` rows before the first estimation row) only.

* the loader lets those columns through as NaN (a non-numeric entry is still
  an error);
* ``CompiledModel.series_arrays`` (hence ``stan_data``) refuses an empty
  estimation-row cell, and an empty pre-sample cell the model READS through a
  lag, a ``mean()``, ``presample(...)`` or ``mean_diff(...)``;
* an unread empty cell changes nothing: ``stan_data`` is bitwise identical to
  the one from the same file with the cell filled with any number.

No numerical convention (g annualized / h log-variance / inflation) is
touched: this is pure data validation, no Stan change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from macrotoolkit import api as mtk
from macrotoolkit import authoring as au
from macrotoolkit.authoring.compile import compiled_for_spec
from macrotoolkit.data import load_data
from specs.schema.base import load_spec

pytestmark = pytest.mark.authored

REPO = Path(__file__).resolve().parents[1]
L = 4  # p[-4] sets the lag depth
T = 40


def small_model(*, ylag: bool = True, declare=("y", "r")) -> au.Model:
    """y is read at lag 1 (when ``ylag``) and by ``presample(y, 2)``; the
    first difference of y at the first estimation row (``mean_diff``) reads
    pre-sample lag 1; r is read at lag 2 (pre-sample lags 1 and 2); p is read
    at lag 4. So y lags 3, 4 and r lags 3, 4 are never read (L = 4)."""
    y_eq = "y = ystar + a*(y[-1] - ystar[-1]) + c*r[-2] + e_y" if ylag else "y = ystar + c*r[-2] + e_y"
    ystar_init = (au.init_slots((au.presample("y", 2), 2.0), (au.presample("y", 2), 2.0)) if ylag
                  else au.init_slots((au.presample("y", 2), 2.0)))
    return au.Model(
        "e24_small", observables=["y", "p"], exogenous=["r"],
        measurement=[y_eq, "p = k + rho*p[-4] + e_p"],
        transition=["ystar = ystar[-1] + g[-1]/4 + eta", "g = g[-1] + e_g"],
        parameters={**({"a": au.normal(0.5, 0.3)} if ylag else {}), "c": au.normal(0.0, 0.5), "k": au.normal(0.0, 0.5), "rho": au.normal(0.2, 0.2),
                    "s_y": au.half_normal(1.0), "s_p": au.half_normal(1.0), "s_eta": au.half_normal(0.5), "s_g": au.half_normal(0.1)},
        shocks={"e_y": au.shock("s_y"), "e_p": au.shock("s_p"), "eta": au.shock("s_eta"), "e_g": au.shock("s_g")},
        initial_state={"ystar": ystar_init, "g": au.init_slots((au.mean_diff("y", 10, 4.0), 0.7))},
        presample_missing=list(declare),
    )


def small_data(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = L + T
    return pd.DataFrame({
        "date": pd.date_range("1990-01-01", periods=n, freq="QS"),
        "y": 100 + np.cumsum(rng.normal(0.5, 0.4, n)),
        "p": rng.normal(2.0, 1.0, n),
        "r": rng.normal(3.0, 1.0, n),
    })


def blank(df: pd.DataFrame, cells: dict[str, list[int]]) -> pd.DataFrame:
    out = df.copy()
    for col, rows in cells.items():
        out.loc[rows, col] = np.nan
    return out


def fill(df: pd.DataFrame, cells: dict[str, list[int]], value: float) -> pd.DataFrame:
    out = df.copy()
    for col, rows in cells.items():
        out.loc[rows, col] = value
    return out


def assert_same(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)
        assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k


UNREAD = {"y": [0, 1], "r": [0, 1]}  # lags 4 and 3 of y and r


@pytest.mark.parametrize("ylag", [True, False])
def test_unread_empty_presample_cells_do_not_change_stan_data(ylag) -> None:
    c = small_model(ylag=ylag).compiled()
    assert c.lag_depth == L
    df = small_data()
    gappy = c.stan_data(blank(df, UNREAD))
    for value in (0.0, -123.456):
        assert_same(gappy, c.stan_data(fill(df, UNREAD, value)))
    # the original values are not special either
    assert_same(gappy, c.stan_data(df))


def test_presample_reads_are_exactly_the_referenced_rows() -> None:
    reads = small_model().compiled().presample_reads()
    assert sorted(reads["y"]) == [1, 2]            # y[-1] reaches lag 1; presample(y, 2); mean_diff lag 1
    assert sorted(reads["r"]) == [1, 2]            # r[-2] reaches rows L-2 and L-1
    assert sorted(reads["p"]) == [1, 2, 3, 4]      # p[-4]
    noylag = small_model(ylag=False).compiled().presample_reads()
    assert sorted(noylag["y"]) == [1, 2] and "mean_diff" in noylag["y"][1] and "presample" in noylag["y"][2]


@pytest.mark.parametrize("col,row,ref", [
    ("y", 3, r"y\[-1\]"),        # last pre-sample row, read by the lag
    ("y", 2, r"presample\(y, 2\)|y\[-1\]"),
    ("r", 2, r"r\[-2\]"),
    ("r", 3, r"r\[-2\]"),        # r[-2] reaches lag 1 too (row L-1 feeds estimation row 1)
])
def test_empty_cell_read_by_a_lag_raises(col, row, ref) -> None:
    c = small_model().compiled()
    with pytest.raises(ValueError, match=rf"{col!r} is empty at data row {row} \(.*\).*{ref}"):
        c.stan_data(blank(small_data(), {col: [row]}))


def test_empty_cell_read_by_initial_state_helpers_raises() -> None:
    c = small_model(ylag=False).compiled()  # no y lag: only presample(y, 2) and mean_diff read y
    with pytest.raises(ValueError, match=r"'y' is empty at data row 2 .*pre-sample lag 2.*presample\(y, 2\)"):
        c.stan_data(blank(small_data(), {"y": [2]}))
    with pytest.raises(ValueError, match=r"'y' is empty at data row 3 .*pre-sample lag 1.*mean_diff\(y, 10\)"):
        c.stan_data(blank(small_data(), {"y": [3]}))
    # the unread cells of the same model still pass
    c.stan_data(blank(small_data(), {"y": [0, 1]}))


def test_empty_cell_in_an_estimation_row_raises() -> None:
    c = small_model().compiled()
    for col in ("y", "r"):
        with pytest.raises(ValueError, match=rf"{col!r} \(declared under presample_missing\) is empty in an ESTIMATION row \(data row {L + 5}"):
            c.stan_data(blank(small_data(), {col: [L + 5]}))


def test_option_validation_and_default_serialization() -> None:
    with pytest.raises(ValueError, match="presample_missing: 'zz' is neither an observable"):
        small_model(declare=("zz",))
    with pytest.raises(ValueError, match="duplicate"):
        small_model(declare=("y", "y"))
    assert "presample_missing" not in small_model(declare=()).to_dict()
    assert small_model().to_dict()["presample_missing"] == ["y", "r"]


def test_without_the_option_the_loader_error_is_unchanged(tmp_path: Path) -> None:
    df = blank(small_data(), UNREAD)
    df.to_csv(tmp_path / "d.csv", index=False)
    data = {"file": "d.csv", "date_column": "date", "mapping": {"y": "y", "p": "p", "r": "r"}}
    plain = mtk.spec("authored", options=small_model(declare=()), data=data)
    with pytest.raises(ValueError, match=r"data.mapping\['y'\] = 'y' in .* has 2 value\(s\) that are missing or not numeric"):
        load_data(plain, base_dir=tmp_path)
    declared = mtk.spec("authored", options=small_model(), data=data)
    out, _, _ = load_data(declared, base_dir=tmp_path)
    assert out["y"].isna().sum() == 2 and out["r"].isna().sum() == 2
    c = compiled_for_spec(declared)
    assert_same(c.stan_data(out), c.stan_data(fill(small_data(), UNREAD, 9.0).assign(date=out["date"])))
    # a non-numeric, non-empty entry is still an error
    bad = df.astype({"y": object})
    bad.loc[0, "y"] = "x1"
    bad.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        load_data(declared, base_dir=tmp_path)


# ---- the four real files --------------------------------------------------

REAL = {"ca": "y", "ea": "y", "jp": "y", "au": "r"}


def _real_spec(market: str, tmp_path: Path, *, declare: bool, data_file: Path | None = None) -> Path:
    src = REPO / "examples" / "v3b" / "specs" / "v3b" / f"{market}.yaml"
    d = yaml.safe_load(src.read_text())
    # the committed spec declares it (examples/v3b/build_specs.py); "plain" is the same spec without
    assert d["model"]["options"].get("presample_missing") == [REAL[market]]
    if not declare:
        del d["model"]["options"]["presample_missing"]
    d["data"]["file"] = str(data_file or (src.parent / d["data"]["file"]).resolve())
    out = tmp_path / f"{market}_{'decl' if declare else 'plain'}.yaml"
    out.write_text(yaml.safe_dump(d))
    return out


@pytest.mark.parametrize("market", sorted(REAL))
def test_real_spec_loads_with_the_option_and_ignores_the_empty_cells(market: str, tmp_path: Path) -> None:
    col = REAL[market]
    plain = _real_spec(market, tmp_path, declare=False)
    with pytest.raises(ValueError, match=rf"data.mapping\[{col!r}\].*missing or not numeric"):
        load_data(load_spec(str(plain)), plain)

    path = _real_spec(market, tmp_path, declare=True)
    spec = load_spec(str(path))
    df, _, _ = load_data(spec, path)
    c = compiled_for_spec(spec)
    gaps = np.flatnonzero(df[col].isna().to_numpy())
    assert list(gaps) == [0, 1]
    assert max(gaps) < c.lag_depth
    base = c.stan_data(df)
    for value in (0.0, 7.5e3):
        filled = df.copy()
        filled.loc[gaps, col] = value
        assert_same(base, c.stan_data(filled))
