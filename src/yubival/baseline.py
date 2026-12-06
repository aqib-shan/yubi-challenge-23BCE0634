"""Industry baselines the model must beat.

matrix_pricing: spread = median latest-print spread of bonds in the same rating
                notch and tenor bucket (fallback: same notch, then all).
last_trade:     the bond's own latest print (stale), falling back to matrix pricing.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from .bond import Bond
from .conventions import RATING_NOTCH

TENOR_EDGES = (1, 3, 5, 7, 10)


def _latest(bond_idx: np.ndarray, day: np.ndarray, spread: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    o = np.lexsort((day, bond_idx))
    out[bond_idx[o]] = spread[o]  # later assignment wins -> latest print
    return out


def matrix_pricing(bonds: list[Bond], vd: dt.date, bond_idx, day, spread) -> np.ndarray:
    n = len(bonds)
    last = _latest(bond_idx, day, spread, n)
    notch = np.array([RATING_NOTCH[b.rating] for b in bonds])
    tb = np.digitize([(b.maturity - vd).days / 365.0 for b in bonds], TENOR_EDGES)
    out = np.full(n, np.nan)
    have = ~np.isnan(last)
    glob = np.nanmedian(last) if have.any() else 0.0
    for r in np.unique(notch):
        sel_r = notch == r
        pool_r = last[sel_r & have]
        fallback = np.median(pool_r) if pool_r.size else glob
        for k in np.unique(tb[sel_r]):
            sel = sel_r & (tb == k)
            pool = last[sel & have]
            out[sel] = np.median(pool) if pool.size else fallback
    return out


def last_trade(bonds: list[Bond], vd: dt.date, bond_idx, day, spread) -> np.ndarray:
    last = _latest(bond_idx, day, spread, len(bonds))
    mp = matrix_pricing(bonds, vd, bond_idx, day, spread)
    return np.where(np.isnan(last), mp, last)
