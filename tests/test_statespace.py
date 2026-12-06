import numpy as np
import pytest

from yubival.statespace import bond_filter, fit_factors, loading


def _panel(seed, D=60, nb=200, k=1500, q=(2.0, 0.5, 1.0)):
    rng = np.random.default_rng(seed)
    F = np.cumsum(rng.normal(0, 1, (3, D)) * np.sqrt(np.array(q))[:, None], axis=1)
    F -= F[:, -1:]
    lvl = rng.uniform(40, 400, nb)
    score = rng.uniform(-1, 1, nb)
    b = rng.integers(0, nb, k)
    d = rng.integers(0, D, k)
    f = loading(lvl[b], score[b], 100.0)
    y = lvl[b] + (f * F[:, d].T).sum(1) + rng.normal(0, 6, k)
    return b, d, y, f, F, D


def test_factor_paths_recovered_and_anchored():
    b, d, y, f, F, D = _panel(0)
    fp = fit_factors(b, d, y, np.full(b.size, 36.0), f, D, 100.0)
    assert np.all(fp.F[:, -1] == 0.0)
    shift_err = fp.shift(f, d) - (-(f * F[:, d].T).sum(1))
    assert np.sqrt(np.mean(shift_err**2)) < 3.0


def test_factor_posterior_variance_is_calibrated():
    """The roll-forward variance must be honest: 90% intervals cover ~90% across replications."""
    hits, n = 0, 0
    for s in range(40):
        b, d, y, f, F, D = _panel(100 + s, k=900)
        fp = fit_factors(b, d, y, np.full(b.size, 36.0), f, D, 100.0)
        day = np.array([D // 3])
        ff = loading(np.array([200.0]), np.array([0.3]), 100.0)
        err = fp.shift(ff, day)[0] - (-(ff[0] @ F[:, day[0]]))
        sd = np.sqrt(fp.day_var(ff, day)[0] + fp.common_var(ff)[0])
        hits += abs(err) <= 1.645 * sd
        n += 1
    assert 0.75 <= hits / n <= 1.0


def test_bond_filter_matches_scalar_kalman(rng):
    n, D, q = 5, 30, 0.4
    b = rng.integers(0, n, 60)
    d = rng.integers(0, D, 60)
    y = rng.normal(100, 10, 60)
    r = rng.uniform(10, 50, 60)
    m, P = bond_filter(b, d, y, r, q, n, D)
    for i in range(n):
        mm, PP = 0.0, np.inf
        for k in range(D):
            if k:
                PP += q
            sel = (b == i) & (d == k)
            if sel.any():
                R = 1 / np.sum(1 / r[sel])
                yk = np.sum(y[sel] / r[sel]) * R
                if np.isinf(PP):
                    mm, PP = yk, R
                else:
                    K = PP / (PP + R)
                    mm, PP = mm + K * (yk - mm), (1 - K) * PP
        assert m[i] == pytest.approx(mm) and (P[i] == pytest.approx(PP) or np.isinf(PP) and np.isinf(P[i]))
