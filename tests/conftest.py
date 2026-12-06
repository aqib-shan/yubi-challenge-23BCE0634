import datetime as dt

import numpy as np
import pytest

from yubival.engine import EngineConfig, value
from yubival.simulator import Scenario, simulate

SMALL = Scenario(name="small", n_issuers=60, n_days=80)


@pytest.fixture(scope="session")
def small_market():
    return simulate(SMALL, seed=3)


@pytest.fixture(scope="session")
def small_valuation(small_market):
    return value(small_market, EngineConfig(seed=3))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


VD = dt.date(2026, 12, 4)
