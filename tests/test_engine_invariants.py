"""System invariants of a full valuation (35% of the grade: correctness under edge and stress)."""

import dataclasses
import datetime as dt

import numpy as np
import pytest

from yubival.bond import Bond
from yubival.conventions import DayCount
from yubival.data import DataError, MarketData
from yubival.engine import EngineConfig, quote, value
from yubival.simulator import simulate

from .conftest import SMALL


def _ok(rows):
    return [r for r in rows if r["status"] == "OK"]


def test_intervals_ordered_finite_and_monotone(small_valuation):
    rows = _ok(small_valuation.rows)
    assert len(rows) > 300
    for r in rows:
        assert r["spread_lo_bp"] <= r["spread_bp"] <= r["spread_hi_bp"]
        assert r["price_lo"] <= r["clean_price"] <= r["price_hi"]
        assert r["print_spread_lo_bp"] <= r["spread_bp"] <= r["print_spread_hi_bp"]
        assert r["dirty_price"] == pytest.approx(r["clean_price"] + r["accrued"])
        assert all(np.isfinite(r[k]) for k in ("spread_bp", "clean_price", "price_lo", "price_hi", "spread_sd_bp"))
        assert r["spread_sd_bp"] > 0 and r["spread_duration"] > 0


def test_more_information_never_widens_on_average(small_valuation):
    w = {}
    for r in _ok(small_valuation.rows):
        w.setdefault(r["info_class"], []).append(r["spread_hi_bp"] - r["spread_lo_bp"])
    assert np.mean(w["OWN"]) < np.mean(w["ISSUER"]) < np.mean(w["NONE"])


def test_matured_bonds_flagged_not_priced(small_market):
    vd = small_market.valuation_date
    dead = Bond(isin="DEAD", coupon=0.08, issue_date=dt.date(2019, 1, 1), maturity=vd - dt.timedelta(days=1),
                frequency=1, day_count=DayCount.ACT_365F, issuer_id="ISS0000", sector="PSU", rating="AA",
                issue_size_cr=100)
    md = dataclasses.replace(small_market, bonds=small_market.bonds + [dead])
    rows = value(md, EngineConfig(seed=3)).rows
    assert rows[-1]["status"] == "MATURED" and "clean_price" not in rows[-1]


def test_deterministic(small_market, small_valuation):
    again = value(small_market, EngineConfig(seed=3))
    assert again.rows == small_valuation.rows


def test_trade_order_invariance(small_market, small_valuation):
    perm = np.random.default_rng(0).permutation(len(small_market.trades))
    md = dataclasses.replace(small_market, trades=small_market.trades.select(perm))
    rows = value(md, EngineConfig(seed=3)).rows
    for a, b in zip(_ok(rows), _ok(small_valuation.rows)):
        assert a["spread_bp"] == pytest.approx(b["spread_bp"], abs=1e-6)
        assert a["spread_hi_bp"] == pytest.approx(b["spread_hi_bp"], abs=1e-6)


def test_rates_move_does_not_leak_into_spreads():
    """A +100bp parallel G-sec move must not change credit spreads (spread space is rate-neutral)."""
    base = value(simulate(SMALL, 5), EngineConfig(seed=5))
    shocked = value(simulate(dataclasses.replace(SMALL, rate_shock_bp=100.0), 5), EngineConfig(seed=5))
    a = np.array([r["spread_bp"] for r in _ok(base.rows)])
    b = np.array([r["spread_bp"] for r in _ok(shocked.rows)])
    assert np.max(np.abs(a - b)) < 0.5
    pa = np.array([r["clean_price"] for r in _ok(base.rows)])
    pb = np.array([r["clean_price"] for r in _ok(shocked.rows)])
    assert np.mean(pb) < np.mean(pa)  # ... while prices do fall


def test_fat_finger_prints_are_screened():
    v = value(simulate(dataclasses.replace(SMALL, fat_finger_prob=0.03), 4), EngineConfig(seed=4))
    assert v.diagnostics["n_prints_screened"] >= 5


def test_unseen_rating_sector_and_issuer_get_finite_wider_quotes(small_valuation):
    vd = small_valuation.prep.md.valuation_date
    known = next(b for b in small_valuation.prep.md.bonds if b.rating == "A" and b.maturity > vd)
    mk = lambda **kw: dataclasses.replace(known, isin="NEW" + str(len(kw)), **kw)  # noqa: E731
    q = quote(small_valuation, [
        mk(),                                                   # known issuer
        mk(issuer_id="BRAND_NEW"),                              # unseen issuer
        mk(issuer_id="BRAND_NEW2", rating="BB", sector="SPACE"),  # unseen rating + sector + issuer
    ])
    width = [x["spread_hi_bp"] - x["spread_lo_bp"] for x in q]
    assert all(np.isfinite(width)) and width[0] < width[1] < width[2]
    assert q[1]["info_class"] == "NONE"
    assert q[2]["spread_bp"] > q[1]["spread_bp"]  # BB prices wider than A


def test_too_few_prints_is_a_clear_error(small_market):
    md = dataclasses.replace(small_market, trades=small_market.trades.select(np.arange(10)))
    with pytest.raises(DataError):
        value(md)


def test_sparse_market_still_valid():
    v = value(simulate(dataclasses.replace(SMALL, trade_intensity=0.25), 9), EngineConfig(seed=9))
    rows = _ok(v.rows)
    assert len(rows) > 300 and all(r["price_lo"] <= r["clean_price"] <= r["price_hi"] for r in rows)


def test_no_lookahead_trades_after_valuation_date_ignored(small_market, tmp_path):
    from yubival.data import load_market, save_market

    save_market(small_market, tmp_path)
    with (tmp_path / "trades.csv").open("a", encoding="utf-8") as fh:
        fh.write(f"{(small_market.valuation_date + dt.timedelta(days=3)).isoformat()},"
                 f"{small_market.bonds[0].isin},1.0,5\n")
    md = load_market(tmp_path)
    assert len(md.trades) == len(small_market.trades)
    assert isinstance(md, MarketData)
