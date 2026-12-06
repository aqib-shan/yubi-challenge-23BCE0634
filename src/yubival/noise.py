"""Microstructure-noise model: sigma_n(size) = a + b / sqrt(size / 100)   (bp).

Estimated from pairs of prints of the same bond a few days apart: their spread
difference is ~ noise_1 - noise_2 (+ negligible drift), so |diff| / sqrt(2) has
scale sigma_n. Robust (median-based) per size-bin scales, then a bounded,
count-weighted linear fit. Falls back to a constant when data are thin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

MAD_TO_SD = 1.4826


@dataclass(frozen=True)
class NoiseModel:
    a: float
    b: float
    # tail of the print noise as Student-t degrees of freedom (inf = Gaussian), fitted
    # by kurtosis matching; used to deconvolve print noise from calibration scores
    nu: float = float("inf")

    def sd(self, size_cr: np.ndarray) -> np.ndarray:
        z = 1.0 / np.sqrt(np.maximum(np.asarray(size_cr, float), 1.0) / 100.0)
        return self.a + self.b * z


DEFAULT_NOISE = NoiseModel(6.0, 6.0)


def tail_dof(u: np.ndarray, lo: float = 4.5, hi: float = 200.0) -> float:
    """Student-t dof of the print noise from standardised pair differences.

    Excess kurtosis of t_nu is 6/(nu-4); the difference of two iid prints has half
    the excess kurtosis of one print, so k_print = 2 * k_pair (method of moments).
    """
    u = np.clip(u, -8, 8)
    if u.size < 50:
        return float("inf")
    k_pair = float(np.mean(u**4) / np.mean(u**2) ** 2 - 3.0)
    k = 2.0 * k_pair
    if k <= 6.0 / (hi - 4.0):
        return float("inf")
    return float(np.clip(4.0 + 6.0 / k, lo, hi))


def noise_quantiles(nu: float, u: np.ndarray) -> np.ndarray:
    """Unit-variance noise quantiles at probabilities ``u`` (fitted Student-t shape)."""
    from scipy.stats import norm, t

    if not np.isfinite(nu):
        return norm.ppf(u)
    return t.ppf(u, nu) / np.sqrt(nu / (nu - 2.0))


def estimate_noise(bond: np.ndarray, day: np.ndarray, spread_bp: np.ndarray, size_cr: np.ndarray,
                   max_gap: int = 4, min_pairs: int = 40) -> NoiseModel:
    """``bond``/``day``/``spread_bp`` per trade; ``size_cr`` per bond index."""
    if bond.size < 2:
        return DEFAULT_NOISE
    o = np.lexsort((day, bond))
    b, d, s = bond[o], day[o], spread_bp[o]
    same = (b[1:] == b[:-1]) & (d[1:] - d[:-1] <= max_gap)
    diff = (s[1:] - s[:-1])[same]
    if diff.size < min_pairs:
        if diff.size >= 5:
            c = MAD_TO_SD * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)
            return NoiseModel(max(float(c), 0.5), 0.0)
        return DEFAULT_NOISE
    z = 1.0 / np.sqrt(np.maximum(size_cr[b[1:][same]], 1.0) / 100.0)
    nb = int(np.clip(diff.size // 60, 2, 8))
    edges = np.quantile(z, np.linspace(0, 1, nb + 1))
    zc, sc, wc = [], [], []
    for k in range(nb):
        sel = (z >= edges[k]) & (z <= edges[k + 1]) if k == nb - 1 else (z >= edges[k]) & (z < edges[k + 1])
        if sel.sum() >= 8:
            zc.append(z[sel].mean())
            sc.append(MAD_TO_SD * np.median(np.abs(diff[sel])) / np.sqrt(2))
            wc.append(np.sqrt(sel.sum()))
    if len(zc) < 2 or np.ptp(zc) < 1e-6:
        c = MAD_TO_SD * np.median(np.abs(diff)) / np.sqrt(2)
        return NoiseModel(max(float(c), 0.5), 0.0)
    w = np.array(wc)
    A = np.column_stack([np.ones(len(zc)), zc]) * w[:, None]
    res = lsq_linear(A, np.array(sc) * w, bounds=([0.5, 0.0], [np.inf, np.inf]))
    a, b_ = float(res.x[0]), float(res.x[1])
    # MAD gives the scale of the noise *core*; uncertainty needs its variance.
    # Heavy tails (prints are ~Student-t) make sd > MAD-scale: rescale by the
    # winsorised RMS of standardised pair differences.
    u = diff / (np.sqrt(2) * (a + b_ * z))
    tail = float(np.clip(np.sqrt(np.mean(np.clip(u, -6, 6) ** 2)), 0.8, 2.0))
    nu = tail_dof(u)
    return NoiseModel(a * tail, b_ * tail, nu)


def estimate_drift(bond: np.ndarray, day: np.ndarray, spread_bp: np.ndarray, size_cr: np.ndarray,
                   noise_var: np.ndarray, min_pairs: int = 40, default: float = 0.25,
                   max_gap: int = 60) -> float:
    """Idiosyncratic random-walk variance per business day (bp^2/day).

    For consecutive prints of one bond ``gap`` days apart (market-adjusted):
        E[diff^2] = noise_1 + noise_2 + gap * sigma_d^2.
    The noise part is NOT taken from the noise model (whose size extrapolation
    would leak into the slope): each issue-size quintile gets its own free
    intercept, so sigma_d^2 is identified purely from how diff^2 grows with the
    gap within a size class. Diffs are winsorised at 6 sd (fat-finger prints).
    ``size_cr`` is per bond index, ``noise_var`` per trade (only for weights).
    """
    if bond.size < 2:
        return default
    o = np.lexsort((day, bond))
    b, d, s, nv = bond[o], day[o], spread_bp[o], noise_var[o]
    same = b[1:] == b[:-1]
    gap = (d[1:] - d[:-1])[same].astype(float)
    diff = (s[1:] - s[:-1])[same]
    nsum = (nv[1:] + nv[:-1])[same]
    z = 1.0 / np.sqrt(np.maximum(size_cr[b[1:][same]], 1.0) / 100.0)
    keep = (gap >= 1) & (gap <= max_gap)
    gap, diff, nsum, z = gap[keep], diff[keep], nsum[keep], z[keep]
    if gap.size < min_pairs:
        return default
    v0 = nsum + gap * default
    y = np.clip(diff, -6 * np.sqrt(v0), 6 * np.sqrt(v0)) ** 2
    nb = int(np.clip(gap.size // 100, 1, 5))
    edges = np.quantile(z, np.linspace(0, 1, nb + 1)[1:-1])
    cls = np.searchsorted(edges, z)
    X = np.column_stack([np.eye(nb)[cls], gap])
    sw = 1.0 / v0  # sqrt of weights ~ 1/sd(diff^2)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return float(np.clip(coef[-1], 0.01, 25.0))
