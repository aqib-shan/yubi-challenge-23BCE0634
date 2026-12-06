"""Vectorised bond pricing over a padded cash-flow matrix.

Spreads are Z-spreads: a constant continuously-compounded spread added to the
risk-free zero curve such that sum(CF * exp(-(z(t) + s) t)) = dirty price.
Clean price = dirty - accrued. All prices per 100 face.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from .bond import Bond
from .curve import NSSCurve

S_LO, S_HI = -0.05, 2.0  # Z-spread solver bracket (decimal): -500bp .. +20000bp


@dataclass
class CashflowMatrix:
    """Cash flows of ``n`` bonds at a settlement date, padded to ``m`` columns."""

    settle: dt.date
    times: np.ndarray  # (n, m) ACT/365F years from settle; 0 where padded
    amounts: np.ndarray  # (n, m) cash flow per 100 face; 0 where padded
    accrued: np.ndarray  # (n,)
    alive: np.ndarray  # (n,) bool: has future cash flows

    @classmethod
    def build(cls, bonds: list[Bond], settle: dt.date) -> "CashflowMatrix":
        flows = [b.cashflows(settle) for b in bonds]
        m = max((len(f) for f in flows), default=1) or 1
        n = len(bonds)
        T = np.zeros((n, m))
        A = np.zeros((n, m))
        for i, f in enumerate(flows):
            for j, (d, a) in enumerate(f):
                T[i, j] = (d - settle).days / 365.0
                A[i, j] = a
        acc = np.array([b.accrued(settle) for b in bonds], dtype=float)
        alive = np.array([len(f) > 0 for f in flows], dtype=bool)
        return cls(settle, T, A, acc, alive)

    def subset(self, idx: np.ndarray) -> "CashflowMatrix":
        return CashflowMatrix(self.settle, self.times[idx], self.amounts[idx], self.accrued[idx], self.alive[idx])


def risk_free_df(cf: CashflowMatrix, curve: NSSCurve) -> np.ndarray:
    return np.where(cf.amounts != 0, curve.discount(cf.times), 0.0)


def dirty_from_spread(cf: CashflowMatrix, curve: NSSCurve, spread: np.ndarray, rf_df: np.ndarray | None = None) -> np.ndarray:
    """Dirty price for each bond given its Z-spread (decimal). Broadcasts spread (n,)."""
    rf = risk_free_df(cf, curve) if rf_df is None else rf_df
    s = np.asarray(spread, dtype=float).reshape(-1, 1)
    return (cf.amounts * rf * np.exp(-s * cf.times)).sum(axis=1)


def clean_from_spread(cf: CashflowMatrix, curve: NSSCurve, spread: np.ndarray, rf_df: np.ndarray | None = None) -> np.ndarray:
    return dirty_from_spread(cf, curve, spread, rf_df) - cf.accrued


def spread_duration(cf: CashflowMatrix, curve: NSSCurve, spread: np.ndarray, rf_df: np.ndarray | None = None) -> np.ndarray:
    """-(1/P) dP/ds: price sensitivity to the Z-spread, in years."""
    rf = risk_free_df(cf, curve) if rf_df is None else rf_df
    s = np.asarray(spread, dtype=float).reshape(-1, 1)
    pv = cf.amounts * rf * np.exp(-s * cf.times)
    P = pv.sum(axis=1)
    return (pv * cf.times).sum(axis=1) / np.where(P > 0, P, np.nan)


def spread_from_dirty(
    cf: CashflowMatrix,
    curve: NSSCurve,
    dirty: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 100,
    rf_df: np.ndarray | None = None,
) -> np.ndarray:
    """Solve for the Z-spread reproducing ``dirty`` (vectorised safeguarded Newton).

    Price is strictly decreasing in spread, so a bracket [lo, hi] is kept and
    any Newton step leaving it is replaced by bisection: convergence is
    guaranteed for every price inside the bracket's price range. Prices outside
    it (or non-finite / non-positive) return NaN rather than a wrong number.
    """
    rf = risk_free_df(cf, curve) if rf_df is None else rf_df
    P = np.asarray(dirty, dtype=float)
    n = P.shape[0]
    lo = np.full(n, S_LO)
    hi = np.full(n, S_HI)
    p_lo = dirty_from_spread(cf, curve, lo, rf)  # highest attainable price
    p_hi = dirty_from_spread(cf, curve, hi, rf)  # lowest attainable price
    ok = np.isfinite(P) & (P > 0) & (P <= p_lo) & (P >= p_hi) & cf.alive
    s = np.where(ok, 0.01, np.nan)
    T, A = cf.times, cf.amounts
    for _ in range(max_iter):
        pv = A * rf * np.exp(-s[:, None] * T)
        f = pv.sum(1) - P  # decreasing in s
        fp = -(pv * T).sum(1)
        # maintain bracket: f>0 -> root is above s
        lo = np.where(ok & (f > 0), s, lo)
        hi = np.where(ok & (f <= 0), s, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = s - f / fp
        bad = ~np.isfinite(step) | (step <= lo) | (step >= hi)
        s_new = np.where(bad, 0.5 * (lo + hi), step)
        done = np.abs(s_new - s) < tol
        s = np.where(ok, s_new, np.nan)
        if np.all(done | ~ok):
            break
    return s


def yield_cc(cf: CashflowMatrix, dirty: np.ndarray) -> np.ndarray:
    """Continuously-compounded yield to maturity (Z-spread over a zero curve)."""
    zero = NSSCurve(0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    return spread_from_dirty(cf, zero, dirty)
