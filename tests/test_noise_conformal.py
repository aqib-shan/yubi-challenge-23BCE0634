import math

import numpy as np
import pytest

from yubival.conformal import MondrianCalibrator, conformal_quantile, deconvolved_scale
from yubival.noise import estimate_drift, estimate_noise, tail_dof


def _prints(rng, a=4.0, b=9.0, drift=0.25, nb=400, D=120, t=None):
    size = np.exp(rng.normal(np.log(300), 1.0, nb))
    level = np.cumsum(rng.normal(0, np.sqrt(drift), (D, nb)), axis=0)
    k = 6000
    bi = rng.integers(0, nb, k)
    di = rng.integers(0, D, k)
    sd = a + b / np.sqrt(size[bi] / 100)
    eps = rng.standard_normal(k) if t is None else rng.standard_t(t, k) / math.sqrt(t / (t - 2))
    return bi, di, level[di, bi] + sd * eps, size


def test_noise_model_recovers_scale(rng):
    b, d, s, size = _prints(rng)
    nm = estimate_noise(b, d, s, size, max_gap=3)
    for sz in (50.0, 300.0, 3000.0):
        true = 4.0 + 9.0 / np.sqrt(sz / 100)
        assert nm.sd(np.array([sz]))[0] == pytest.approx(true, rel=0.25)


def test_tail_dof_gaussian_vs_heavy(rng):
    assert tail_dof(rng.standard_normal(20000) * np.sqrt(2) / np.sqrt(2)) > 30
    u = (rng.standard_t(5, 20000) - rng.standard_t(5, 20000)) / math.sqrt(2) / math.sqrt(5 / 3)
    assert 4.5 <= tail_dof(u) <= 9


def test_drift_recovered_when_identified(rng):
    # with ~13bp print noise the slope SE is ~0.4 bp^2/day (weakly identified, see
    # SUBMISSION.md); with low noise the estimator must be close to unbiased
    ests = []
    for _ in range(5):
        b, d, s, size = _prints(rng, a=1.0, b=1.5, drift=0.5)
        nm = estimate_noise(b, d, s, size, max_gap=3)
        ests.append(estimate_drift(b, d, s, size, nm.sd(size[b]) ** 2))
    assert np.mean(ests) == pytest.approx(0.5, rel=0.25)


def test_conformal_quantile_finite_sample_rule():
    s = np.arange(1, 20, dtype=float)  # m = 19: ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(s, 0.1) == 18.0
    assert math.isinf(conformal_quantile(np.arange(5.0), 0.1))  # too few scores -> unbounded
    with pytest.raises(ValueError):
        conformal_quantile(s, 1.5)


def test_conformal_coverage_guarantee_exchangeable(rng):
    hits = []
    for _ in range(2000):
        x = np.abs(rng.standard_t(3, 51))
        hits.append(x[-1] <= conformal_quantile(x[:-1], 0.1))
    assert np.mean(hits) >= 0.88  # guarantee is >= 0.90 in expectation


def test_mondrian_pools_thin_classes():
    cal = MondrianCalibrator()
    cal.add("OWN", np.linspace(0, 1, 100))
    cal.add("NONE", np.array([5.0, 6.0]))
    assert cal.source("OWN") == "OWN" and cal.source("NONE") == "POOLED"
    assert np.isfinite(cal.q("NONE", 0.1))


def test_kappa_recovers_known_inflation_and_never_shrinks(rng):
    m = 3000
    sd_m, sd_n, sd_r = rng.uniform(3, 8, m), rng.uniform(5, 10, m), np.full(m, 1.0)
    parts = np.column_stack([sd_m, sd_n, sd_r])
    for true_k in (1.5, 2.5):
        err = true_k * sd_m * rng.standard_normal(m) + sd_n * rng.standard_normal(m) + sd_r * rng.standard_normal(m)
        scores = np.abs(err) / np.sqrt(sd_m**2 + sd_n**2 + sd_r**2)
        assert deconvolved_scale(scores, parts, float("inf")) == pytest.approx(true_k, rel=0.12)
    err = 0.3 * sd_m * rng.standard_normal(m) + sd_n * rng.standard_normal(m)
    scores = np.abs(err) / np.sqrt(sd_m**2 + sd_n**2 + sd_r**2)
    assert deconvolved_scale(scores, parts, float("inf")) >= 1.0  # one-sided: never narrower than posterior
