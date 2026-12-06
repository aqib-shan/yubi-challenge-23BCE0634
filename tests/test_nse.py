"""Real-data adapter (NSE public files): parsing, no look-ahead, curve pooling, degenerate ratings."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yubival import nse
from yubival.curve import fit_nss
from yubival.engine import _tilt_score
from yubival.pricing import CashflowMatrix

RAW = Path(__file__).resolve().parents[1] / "data" / "nse" / "raw"
pytestmark = pytest.mark.skipif(not RAW.is_dir(), reason="NSE raw files not present")


@pytest.fixture(scope="module")
def data() -> dict:
    return nse.load_raw(RAW)


def test_goi_descriptor_parsing():
    m = nse.GOI_RE.search("GOVERNMENT OF INDIA 31280 GOI 17JN32 6.54 FV RS 100")
    dd, mon, yy, cpn = m.groups()
    # 6.54% GS 2032 matures 17-Jan-2032; 7.72% GS 2049 matures 15-Jun-2049
    assert dt.date(2000 + int(yy), nse.GOI_MONTH[mon], int(dd)) == dt.date(2032, 1, 17) and cpn == "6.54"
    assert nse.GOI_MONTH["JU"] == 6 and nse.GOI_MONTH["JL"] == 7
    assert nse.GOI_RE.search("GOVERNMENT OF INDIA 32066 GS19MAR2053 C STRIPS FV RS 100") is None  # STRIPS skipped


def test_master_parsing(data):
    bonds = data["bonds"]
    assert len(bonds) > 500
    assert all(b.rating == nse.PLACEHOLDER_RATING for b in bonds)
    assert all(b.maturity > b.issue_date for b in bonds)
    assert len({b.isin for b in bonds}) == len(bonds)
    assert "perpetual" in set(data["skipped"].values())  # perpetuals are rejected, not mispriced


def test_snapshot_has_no_look_ahead(data):
    days = sorted({d for d, *_ in data["prints"]} & set(data["gsec"]))
    t = days[-3]
    md, today = nse.snapshot(data, t)
    assert md.valuation_date == t
    assert len(md.trades) and md.trades.day.max() < t.toordinal()  # nothing from day t or later
    assert max(md.gsec) == t
    assert today and all(0 <= b < len(md.bonds) for b, _ in today)
    traded_before = set(md.trades.bond.tolist())
    assert any(b not in traded_before for b, _ in today)  # first-time traders are scored too


def _zero5(gsec):
    out, prev = [], None
    for d in sorted(gsec):
        gb, gp = gsec[d]
        cf = CashflowMatrix.build(gb, d)
        s = cf.subset(cf.alive)
        prev = fit_nss([s.times[i][s.amounts[i] != 0] for i in range(s.times.shape[0])],
                       [s.amounts[i][s.amounts[i] != 0] for i in range(s.times.shape[0])],
                       gp[cf.alive] + s.accrued, warm_start=prev)
        out.append(float(prev.zero(5.0)) * 1e4)
    return np.array(out)


def test_pooled_curve_is_less_jittery(data):
    pooled = np.median(np.abs(np.diff(_zero5(data["gsec"]))))
    single = np.median(np.abs(np.diff(_zero5(nse.load_gsec(RAW, window=1)))))
    assert pooled < 0.5 * single
    assert all(len(b) >= nse.MIN_GSEC_PER_DAY for b, _ in data["gsec"].values())


def test_single_rating_universe_disables_tilt():
    z = np.full(6, -0.556)
    assert np.all(_tilt_score(SimpleNamespace(z=z)) == 0.0)
    z2 = np.array([-1.0, 0.0, 1.0])
    assert np.array_equal(_tilt_score(SimpleNamespace(z=z2)), z2)


def test_one_real_day_end_to_end(data):
    days = sorted({d for d, *_ in data["prints"]} & set(data["gsec"]))
    res = nse._day_job((str(RAW), days[-1], 0.10))
    recs = res["records"]
    assert len(recs) > 50
    for r in recs:
        assert r["lo"] <= r["hi"] and np.isfinite(r["real"]) and np.isfinite(r["model"])
    cov = np.mean([r["lo"] <= r["real"] <= r["hi"] for r in recs])
    assert 0.75 <= cov <= 1.0
