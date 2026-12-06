"""Rolling-origin validation: truncation, factor selection, next-print calibration, fallbacks."""

from __future__ import annotations

import numpy as np

from yubival.conformal import MIN_CLASS_SCORES, MondrianCalibrator
from yubival.engine import AGE_LABELS, FACTOR_SETS, age_bucket, prepare, truncate
from yubival.statespace import fit_factors, loading


def test_truncate_is_the_snapshot_as_of_that_day(small_market):
    prep = prepare(small_market)
    o = prep.D - 4
    tp = truncate(prep, o)
    assert tp.md.valuation_date == prep.calendar[o] and tp.D == o + 1
    assert tp.t_day.size and tp.t_day.max() < o  # no print from day o or later
    assert set(tp.curves) == set(prep.calendar[:o + 1])
    assert np.array_equal(tp.t_spread, prep.t_spread[prep.t_day < o])


def test_switched_off_factor_equals_fitting_without_it():
    rng = np.random.default_rng(5)
    D, nb, k = 40, 120, 900
    F = np.cumsum(rng.normal(0, 1.2, D))
    F -= F[-1]
    lvl = rng.uniform(40, 400, nb)
    b, d = rng.integers(0, nb, k), rng.integers(0, D, k)
    y = lvl[b] + F[d] + rng.normal(0, 5, k)
    f = loading(lvl[b], np.zeros(k), 100.0) * np.array([1.0, 0.0, 0.0])
    fp = fit_factors(b, d, y, np.full(k, 25.0), f, D, 100.0)
    one = fit_factors(b, d, y, np.full(k, 25.0), f[:, :1], D, 100.0)
    assert fp.q[1] == fp.q[2] == 0.0 and np.all(fp.F[1:] == 0.0)
    assert np.allclose(fp.F[0], one.F[0]) and np.isclose(fp.q[0], one.q[0])
    assert np.allclose(fp.C_common[0, 0], one.C_common[0, 0])


def test_print_band_is_rolling_origin_calibrated(small_valuation):
    v = small_valuation
    assert v.print_calibrator is not None and v.print_calibrator.counts().get("NEXT", 0) >= MIN_CLASS_SCORES
    sel = v.diagnostics["factor_selection_next_day_mae_bp"]
    assert sel["selected"] in FACTOR_SETS and all(np.isfinite(sel[k]) for k in FACTOR_SETS)
    own = [r for r in v.rows if r.get("status") == "OK" and r["info_class"] == "OWN"]
    assert own and all(r["print_calib_source"].startswith("NEXT") for r in own)
    for r in own:  # ordered, and contains the estimate
        assert r["print_spread_lo_bp"] <= r["spread_bp"] <= r["print_spread_hi_bp"]


def test_age_buckets_and_parent_fallback():
    assert [age_bucket(a) for a in (0, 1, 2, 3, 9, 10, 400)] == ["1-2d", "1-2d", "1-2d", "3-9d", "3-9d", "10+d", "10+d"]
    cal = MondrianCalibrator()
    cal.add("OWN", np.linspace(0.1, 3, 200))
    cal.add("OWN|10+d", np.linspace(0.1, 3, 5))  # too thin: must fall back to the parent class
    cal.add("ISSUER", np.linspace(0.1, 3, 50))
    assert cal.source("OWN|10+d") == "OWN" and cal.source("OWN|1-2d") == "OWN"
    assert cal.source("ISSUER") == "ISSUER" and cal.source("NONE") == "POOLED"
    assert cal.pooled().size == 250  # strata are subsets of their parent: never double-counted
    assert set(AGE_LABELS) == {"1-2d", "3-9d", "10+d"}
