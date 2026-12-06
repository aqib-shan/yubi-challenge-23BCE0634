import numpy as np

from yubival.curve import NSSCurve, fit_nss
from yubival.pricing import CashflowMatrix, dirty_from_spread
from yubival.simulator import _gsec_universe

from .conftest import VD


def _quotes(curve):
    gb = _gsec_universe(VD)
    cf = CashflowMatrix.build(gb, VD)
    P = dirty_from_spread(cf, curve, np.zeros(len(gb)))
    times = [cf.times[i][cf.amounts[i] != 0] for i in range(len(gb))]
    amts = [cf.amounts[i][cf.amounts[i] != 0] for i in range(len(gb))]
    return times, amts, P


def test_nss_fit_recovers_curve():
    true = NSSCurve(0.071, -0.009, -0.012, 0.006, 1.4, 8.0)
    fitted = fit_nss(*_quotes(true))
    t = np.linspace(0.5, 30, 60)
    assert np.max(np.abs(fitted.zero(t) - true.zero(t))) * 1e4 < 0.5  # < 0.5bp everywhere


def test_nss_fit_deterministic_and_warm_start_consistent():
    true = NSSCurve(0.065, 0.01, 0.02, -0.01, 0.9, 6.0)
    q = _quotes(true)
    a, b = fit_nss(*q), fit_nss(*q)
    assert np.array_equal(a.params, b.params)
    w = fit_nss(*q, warm_start=NSSCurve(0.07, -0.01, -0.01, 0.0, 1.5, 8.0))
    t = np.linspace(0.5, 30, 60)
    assert np.max(np.abs(w.zero(t) - true.zero(t))) * 1e4 < 0.5
