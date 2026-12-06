"""Risk-free zero curve: Nelson-Siegel-Svensson, fitted to government bond prices.

Rates are continuously compounded decimals; times are ACT/365F years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

_EPS_T = 1e-6


def _loadings(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    t = np.maximum(np.asarray(t, dtype=float), _EPS_T)
    x1, x2 = t / tau1, t / tau2
    e1, e2 = np.exp(-x1), np.exp(-x2)
    f1 = (1 - e1) / x1
    f2 = (1 - e2) / x2
    return np.stack([np.ones_like(t), f1, f1 - e1, f2 - e2], axis=-1)


@dataclass(frozen=True)
class NSSCurve:
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    @property
    def params(self) -> np.ndarray:
        return np.array([self.beta0, self.beta1, self.beta2, self.beta3, self.tau1, self.tau2])

    def zero(self, t: np.ndarray | float) -> np.ndarray:
        L = _loadings(np.asarray(t, dtype=float), self.tau1, self.tau2)
        return L @ self.params[:4]

    def discount(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def shifted(self, bp: float) -> "NSSCurve":
        """Parallel shift of the zero curve by ``bp`` basis points."""
        return NSSCurve(self.beta0 + bp / 1e4, self.beta1, self.beta2, self.beta3, self.tau1, self.tau2)


class CurveFitError(RuntimeError):
    pass


def fit_nss(
    times: list[np.ndarray],
    amounts: list[np.ndarray],
    dirty_prices: np.ndarray,
    warm_start: NSSCurve | None = None,
) -> NSSCurve:
    """Fit NSS to bond dirty prices, minimising duration-weighted price errors
    (i.e. approximately yield errors). ``times``/``amounts`` are per-bond cash flows.

    Deterministic: a fixed (tau1, tau2) grid seeds a bounded trust-region solve.
    """
    n = len(times)
    if n < 6:
        raise CurveFitError(f"need >= 6 government bonds to fit NSS, got {n}")
    lens = [len(t) for t in times]
    m = max(lens)
    T = np.zeros((n, m))
    A = np.zeros((n, m))
    for i, (t, a) in enumerate(zip(times, amounts)):
        T[i, : len(t)] = t
        A[i, : len(a)] = a
    P = np.asarray(dirty_prices, dtype=float)

    def model_prices(p: np.ndarray) -> np.ndarray:
        L = _loadings(T, p[4], p[5])
        z = L @ p[:4]
        return (A * np.exp(-z * T)).sum(axis=1)

    # duration weights from a flat 7% curve: price error / (P * D) ~ yield error
    df = np.exp(-0.07 * T)
    dur = (A * T * df).sum(1) / np.maximum((A * df).sum(1), 1e-12)
    w = 1.0 / np.maximum(P * np.maximum(dur, 0.05), 1e-9)

    def resid(p: np.ndarray) -> np.ndarray:
        return (model_prices(p) - P) * w * 1e4  # in ~bp of yield

    def jac(p: np.ndarray) -> np.ndarray:
        """Analytic Jacobian of ``resid`` (6 columns)."""
        b0, b1, b2, b3, t1, t2 = p
        Tm = np.maximum(T, _EPS_T)
        x1, x2 = Tm / t1, Tm / t2
        e1, e2 = np.exp(-x1), np.exp(-x2)
        f1, f2 = (1 - e1) / x1, (1 - e2) / x2
        df1 = (e1 * (x1 + 1) - 1) / x1**2  # d f1 / d x1
        df2 = (e2 * (x2 + 1) - 1) / x2**2
        z = b0 + b1 * f1 + b2 * (f1 - e1) + b3 * (f2 - e2)
        pv_t = -A * np.exp(-z * T) * T  # d PV / d z, per cash flow
        dz = [np.ones_like(T), f1, f1 - e1, f2 - e2,
              (b1 * df1 + b2 * (df1 + e1)) * (-Tm / t1**2),
              (b3 * (df2 + e2)) * (-Tm / t2**2)]
        J = np.stack([(pv_t * g).sum(1) for g in dz], axis=1)
        return J * (w * 1e4)[:, None]

    lo = np.array([-0.05, -0.30, -0.50, -0.50, 0.05, 0.5])
    hi = np.array([0.30, 0.30, 0.50, 0.50, 5.0, 30.0])
    if warm_start is not None:
        # daily curves move a few bp: one warm-started solve, grid only if it fits badly
        r = least_squares(resid, np.clip(warm_start.params, lo + 1e-9, hi - 1e-9), bounds=(lo, hi),
                          jac=jac, method="trf", x_scale="jac", max_nfev=200)
        if np.sqrt(2 * r.cost / n) < 3.0:  # RMS fit error under 3bp of yield
            return NSSCurve(*map(float, r.x))
    # crude level from average yield to seed betas
    level = float(np.clip(np.median(-np.log(np.clip(P / np.maximum(A.sum(1), 1e-9), 1e-6, None))
                                    / np.maximum(dur, 0.05)), 0.0, 0.25))
    best = None
    for tau1 in (0.7, 2.0):
        for tau2 in (5.0, 12.0):
            x0 = np.array([level, 0.0, 0.0, 0.0, tau1, tau2])
            r = least_squares(resid, x0, bounds=(lo, hi), jac=jac, method="trf", x_scale="jac", max_nfev=400)
            if best is None or r.cost < best.cost - 1e-12:
                best = r
    assert best is not None
    return NSSCurve(*map(float, best.x))
