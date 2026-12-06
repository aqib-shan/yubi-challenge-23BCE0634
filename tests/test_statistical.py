"""Statistical validation against ground truth on fresh (out-of-sample) seeds."""

import dataclasses

import numpy as np
import pytest

from yubival.engine import EngineConfig, value
from yubival.evaluate import evaluate
from yubival.simulator import SCENARIOS, simulate

pytestmark = pytest.mark.statistical


def test_coverage_near_nominal_and_beats_baselines():
    sc = dataclasses.replace(SCENARIOS["base"], n_issuers=100)
    cov, n, mae, mae_mp = 0, 0, [], []
    for seed in (101, 102, 103):
        ev = evaluate(value(simulate(sc, seed), EngineConfig(seed=seed)))
        g = ev["by_class"]["ALL"]
        cov += g["coverage_90"] * g["n"]
        n += g["n"]
        mae.append(g["model"]["mae_bp"])
        mae_mp.append(g["matrix_pricing"]["mae_bp"])
        assert ev["invariant_interval_ordered"]
    assert 0.84 <= cov / n <= 0.97
    assert np.mean(mae) < 0.4 * np.mean(mae_mp)  # >2.5x more accurate than matrix pricing


def test_calibration_curve_monotone():
    ev = evaluate(value(simulate(dataclasses.replace(SCENARIOS["base"], n_issuers=100), 104), EngineConfig(seed=104)))
    c = ev["by_class"]["ALL"]["calibration"]
    covs = [c[k]["coverage"] for k in ("50", "80", "90", "95")]
    widths = [c[k]["width_bp"] for k in ("50", "80", "90", "95")]
    assert covs == sorted(covs) and widths == sorted(widths)
