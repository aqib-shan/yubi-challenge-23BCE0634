"""Design matrix and prior (penalty) for the spread model.

Columns
  rating level  one-hot over the full 18-notch scale, with a second-difference
                smoothness prior (P-spline): unobserved notches are interpolated /
                linearly extrapolated instead of breaking the fit.
  tenor         log(1 + years) and log(1 + years) * notch/17: rating-dependent slope.
  liquidity     -log(issue_size / 300 cr), clipped.
  sector        one-hot over sectors in the universe, ridge prior (sd 40bp):
                a sector with no prints shrinks to the market average.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from .bond import Bond
from .conventions import RATING_NOTCH, RATING_SCALE

N_NOTCH = len(RATING_SCALE)
RATING_SMOOTH_SD = 12.0  # bp: prior sd of the 2nd difference of rating levels
SECTOR_SD = 40.0  # bp
TINY = 1e-6


@dataclass(frozen=True)
class FeatureSpace:
    sectors: tuple[str, ...]

    @classmethod
    def from_bonds(cls, bonds: list[Bond]) -> "FeatureSpace":
        return cls(tuple(sorted({b.sector for b in bonds})))

    @property
    def n_cols(self) -> int:
        return N_NOTCH + 3 + len(self.sectors)

    def design(self, bonds: list[Bond], vd: dt.date) -> np.ndarray:
        n = len(bonds)
        X = np.zeros((n, self.n_cols))
        sec_idx = {s: k for k, s in enumerate(self.sectors)}
        for i, b in enumerate(bonds):
            notch = RATING_NOTCH[b.rating]
            X[i, notch] = 1.0
            lt = np.log1p(max((b.maturity - vd).days, 0) / 365.0)
            X[i, N_NOTCH] = lt
            X[i, N_NOTCH + 1] = lt * notch / (N_NOTCH - 1)
            size = b.issue_size_cr if b.issue_size_cr > 0 else 300.0
            X[i, N_NOTCH + 2] = float(np.clip(-np.log(size / 300.0), -4, 4))
            k = sec_idx.get(b.sector)
            if k is not None:
                X[i, N_NOTCH + 3 + k] = 1.0
        return X

    def penalty(self) -> np.ndarray:
        p = self.n_cols
        P = np.eye(p) * TINY
        D2 = np.zeros((N_NOTCH - 2, N_NOTCH))
        for k in range(N_NOTCH - 2):
            D2[k, k:k + 3] = (1.0, -2.0, 1.0)
        P[:N_NOTCH, :N_NOTCH] += D2.T @ D2 / RATING_SMOOTH_SD**2
        s0 = N_NOTCH + 3
        P[s0:, s0:] += np.eye(len(self.sectors)) / SECTOR_SD**2
        return P
