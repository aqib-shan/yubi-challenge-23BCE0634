"""State-space models for the time dimension of the credit market.

1. Market factor paths (``fit_factors``)

   For print j of bond b on business day d_j, with loading vector f_b:

       s_j = alpha_b + f_b' F(d_j) + eps_j,          eps_j ~ N(0, r_j)
       F_k(d) - F_k(d-1) ~ N(0, q_k * m(d))           independent random walks;
                                                      m(d) = exp(eta) in the last 10 days
                                                      (regime-aware: fitted, 1 = calm)
       F(T) = 0                                       anchored at the valuation date

   f_b = [1, spread_b / s_ref, z_b]: a parallel factor, a Duration-Times-Spread
   factor (Ben Dor et al. 2007: spread changes scale with the spread level, so a
   10% risk-off widening moves a 300bp bond 30bp and a 60bp bond 6bp) and a
   rating-tilt factor (z_b = rating score; quality rotations / flight to quality
   that are linear in the rating rather than in the spread). No hand-made buckets.

   alpha_b is profiled out exactly (within-bond transform), so the factors are
   identified only from *changes* of the same bond over time. This is the batch
   (smoothing) solution of the linear-Gaussian state-space model a Kalman/RTS
   smoother solves, with the bond effects estimated jointly; k*(D-1) <= ~600
   states, so dense algebra is cheap. q_k maximise the restricted likelihood:
       -2 l = log|prior cov| + log|H| - g' H^-1 g + const   over (q_1, q_2, eta).

2. Per-bond local level (``bond_filter``): Kalman filter, vectorised across bonds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

K_FACTORS = 3


@dataclass(frozen=True)
class FactorPath:
    F: np.ndarray  # (k, D) factor paths, F[:, -1] == 0
    C: np.ndarray  # (k(D-1), k(D-1)) posterior covariance of the free states
    C_common: np.ndarray  # (k, k) error covariance shared by all print days
    q: np.ndarray  # (k,) random-walk variance per business day
    s_ref: float  # spread scale of the DTS loading
    n_bonds: int  # bonds with prints on >= 2 days (carry time information)
    phi: float  # quasi-likelihood dispersion applied to C
    D: int
    recent_vol_mult: float = 1.0  # fitted variance multiplier of the last ``recent`` days
    neg2ll: float = float("nan")  # REML criterion at the optimum (for factor selection)
    n_obs: int = 0  # prints that carried time information

    def loading(self, spread_level: np.ndarray, score: np.ndarray) -> np.ndarray:
        return loading(spread_level, score, self.s_ref)

    def shift(self, f: np.ndarray, day: np.ndarray) -> np.ndarray:
        """Amount to add to a print (loading f, day) to roll it to the valuation date."""
        return -(f * self.F[:, day].T).sum(1)

    def day_var(self, f: np.ndarray, day: np.ndarray) -> np.ndarray:
        """Roll-error variance of a print minus the common component."""
        m = self.D - 1
        out = np.zeros(day.size)
        live = day < m
        if not live.any():
            return out
        idx = np.stack([k * m + day[live] for k in range(self.C_common.shape[0])], 1)  # (n, k)
        blk = self.C[idx[:, :, None], idx[:, None, :]]  # (n, k, k)
        fl = f[live]
        tot = np.einsum("nk,nkl,nl->n", fl, blk, fl)
        out[live] = np.maximum(tot - self.common_var(fl), 0.0)
        return out

    def common_var(self, f: np.ndarray) -> np.ndarray:
        return np.einsum("nk,kl,nl->n", f, self.C_common, f)


def loading(spread_level: np.ndarray, score: np.ndarray, s_ref: float) -> np.ndarray:
    """Factor loadings: parallel, DTS (spread / s_ref) and rating tilt (score)."""
    s = np.clip(np.asarray(spread_level, float), 1.0, 5000.0)
    z = np.broadcast_to(np.asarray(score, float), s.shape)
    return np.column_stack([np.ones_like(s), s / s_ref, z])


def _expand(p: FactorPath, active: np.ndarray) -> FactorPath:
    """Re-insert switched-off factors as identically zero (q = 0, no posterior mass)."""
    from dataclasses import replace

    K, m = active.size, max(p.D - 1, 0)
    F = np.zeros((K, p.D))
    F[active] = p.F[:active.sum()] if p.F.shape[0] >= active.sum() else 0.0
    idx = np.concatenate([np.arange(kk * m, (kk + 1) * m) for kk in np.nonzero(active)[0]]) if m else np.zeros(0, int)
    C = np.zeros((K * m, K * m))
    if p.C.shape[0] == idx.size:
        C[np.ix_(idx, idx)] = p.C
    Cc = np.zeros((K, K))
    if p.C_common.shape[0] == active.sum():
        Cc[np.ix_(active, active)] = p.C_common
    q = np.zeros(K)
    if p.q.size == active.sum():
        q[active] = p.q
    return replace(p, F=F, C=C, C_common=Cc, q=q)


def flat_path(D: int, s_ref: float = 100.0) -> FactorPath:
    m = max(D - 1, 0)
    return FactorPath(np.zeros((K_FACTORS, D)), np.zeros((K_FACTORS * m, K_FACTORS * m)),
                      np.zeros((K_FACTORS, K_FACTORS)), np.zeros(K_FACTORS), s_ref, 0, 1.0, D)


def _increments(m: int) -> np.ndarray:
    """Increment operator for free states L_0..L_{m-1} with L_m = 0: row j = L_{j+1} - L_j."""
    Delta = np.zeros((m, m))
    for j in range(m):
        Delta[j, j] = -1.0
        if j + 1 < m:
            Delta[j, j + 1] = 1.0
    return Delta


def fit_factors(bond: np.ndarray, day: np.ndarray, y: np.ndarray, r: np.ndarray, f: np.ndarray, D: int,
                s_ref: float, q_bounds: tuple[float, float] = (1e-3, 100.0),
                q0: np.ndarray | None = None, recent: int = 10) -> FactorPath:
    """``f`` is the per-print loading (n, k); ``r`` the per-print noise variance.
    ``q0`` warm-starts the variance search (e.g. from the full-sample fit)."""
    k = f.shape[1]
    m = D - 1
    if D < 3 or bond.size < 5:
        return flat_path(D, s_ref)
    active = np.any(f != 0, axis=0)
    if not active.all():  # switched-off factors carry no information: fit without them
        sub = fit_factors(bond, day, y, r, f[:, active], D, s_ref, q_bounds,
                          None if q0 is None else np.asarray(q0)[active], recent)
        return _expand(sub, active)
    ub, bi = np.unique(bond, return_inverse=True)
    days_per_bond = np.zeros((ub.size, D), bool)
    days_per_bond[bi, day] = True
    multi = days_per_bond.sum(1) >= 2
    keep = multi[bi]
    if multi.sum() < 3:
        return flat_path(D, s_ref)
    b, d, yy, rr, ff = bi[keep], day[keep], y[keep], r[keep], f[keep]
    _, b = np.unique(b, return_inverse=True)
    nb = b.max() + 1
    w = 1.0 / rr
    # design: print j loads f_j on state (factor kk, day d_j); anchor day m dropped
    Phi = np.zeros((b.size, k * m))
    live = d < m
    for kk in range(k):
        Phi[np.nonzero(live)[0], kk * m + d[live]] = ff[live, kk]
    Wb = np.bincount(b, w, nb)
    U = np.zeros((nb, k * m))
    np.add.at(U, b, Phi * w[:, None])
    uy = np.bincount(b, w * yy, nb)
    Hd = (Phi * w[:, None]).T @ Phi - (U / Wb[:, None]).T @ U
    g = (Phi * (w * yy)[:, None]).sum(0) - (U * (uy / Wb)[:, None]).sum(0)

    # regime-aware volatility: increments in the last ``recent`` days have variance
    # q_k * exp(eta) (one shared multiplier), so a late shock is not smoothed away
    # by a calm history. eta = 0 recovers the homogeneous random walk.
    n_recent = min(recent, m)
    is_recent = np.arange(m) >= m - n_recent  # increment index (k -> k+1)

    Delta = _increments(m)
    A_old = Delta.T @ (Delta * (~is_recent)[:, None])  # precision pieces of a random walk with
    A_new = Delta.T @ (Delta * is_recent[:, None])  # variance q (older) and q*exp(eta) (recent)

    def prior(theta: np.ndarray) -> np.ndarray:
        logq, eta = theta[:k], theta[k]
        P = np.zeros((k * m, k * m))
        for kk in range(k):
            P[kk * m:(kk + 1) * m, kk * m:(kk + 1) * m] = (A_old + A_new * np.exp(-eta)) * np.exp(-logq[kk])
        return P

    def neg2ll(theta: np.ndarray) -> float:
        theta = np.clip(theta, lo_b, hi_b)
        try:
            c = cho_factor(Hd + prior(theta), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e18
        logdet_prior = (m * theta[:k].sum() + k * n_recent * theta[k])
        return float(logdet_prior + 2.0 * np.log(np.diag(c[0])).sum() - g @ cho_solve(c, g, check_finite=False))

    lo_b = np.r_[np.full(k, np.log(q_bounds[0])), np.log(0.25)]
    hi_b = np.r_[np.full(k, np.log(q_bounds[1])), np.log(50.0)]
    x0 = np.r_[np.log(np.clip(q0, *q_bounds)) if q0 is not None else np.full(k, np.log(0.3)), 0.0]
    res = minimize(neg2ll, x0, method="Nelder-Mead",
                   options={"xatol": 2e-2, "fatol": 1e-2, "maxiter": 90 if q0 is not None else 300,
                            "initial_simplex": x0 + np.vstack([np.zeros(k + 1), 0.3 * np.eye(k + 1)])})
    theta = np.clip(res.x, lo_b, hi_b)
    crit = neg2ll(theta)
    logq = theta[:k]
    c = cho_factor(Hd + prior(theta), lower=True, check_finite=False)
    x = cho_solve(c, g, check_finite=False)
    C = cho_solve(c, np.eye(k * m), check_finite=False)

    # quasi-likelihood dispersion (>= 1): prints of one bond share slow drift, so the
    # independent-error posterior can be over-confident; rescale if residuals say so
    Fv = x.reshape(k, m)
    fit_f = np.zeros(b.size)
    fit_f[live] = (ff[live] * Fv[:, d[live]].T).sum(1)
    res0 = yy - fit_f
    alpha = np.bincount(b, w * res0, nb) / Wb
    e = res0 - alpha[b]
    edf = float(np.trace(Hd @ C))
    dof = b.size - nb - edf
    phi = float(max((w * e * e).sum() / dof, 1.0)) if dof > 10 else 1.0
    C = C * phi

    # common component: print-day-weighted average off-diagonal (day != day') block
    wd = np.bincount(d[live], minlength=m).astype(float)
    wd /= max(wd.sum(), 1.0)
    sw2 = float((wd * wd).sum())
    Cc = np.zeros((k, k))
    for a in range(k):
        for bb in range(k):
            blk = C[a * m:(a + 1) * m, bb * m:(bb + 1) * m]
            Cc[a, bb] = (wd @ blk @ wd - (wd * wd * np.diag(blk)).sum()) / max(1 - sw2, 1e-12)
    # keep it a valid covariance
    ev, V = np.linalg.eigh(0.5 * (Cc + Cc.T))
    Cc = (V * np.clip(ev, 0, None)) @ V.T
    F = np.zeros((k, D))
    F[:, :m] = Fv
    return FactorPath(F, C, Cc, np.exp(logq), s_ref, int(nb), phi, D, float(np.exp(theta[k])), crit, int(b.size))


def bond_filter(b: np.ndarray, d: np.ndarray, y: np.ndarray, r: np.ndarray, q: float,
                n: int, D: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-bond local-level Kalman filter, vectorised across bonds.

    Each bond's spread is a random walk (variance ``q`` per business day) seen
    through its prints (variance ``r``). Returns the filtered level at the
    valuation date and its variance (inf for bonds without prints). Unlike a
    precision-weighted average, a stale print's information decays correctly and
    many prints never shrink the variance below the drift since the last one.
    """
    prec_day = np.zeros((D, n))
    sum_day = np.zeros((D, n))
    np.add.at(prec_day, (d, b), 1.0 / r)
    np.add.at(sum_day, (d, b), y / r)
    m = np.zeros(n)
    P = np.full(n, np.inf)
    for k in range(D):
        if k:
            P = P + q
        pk = prec_day[k]
        hit = pk > 0
        if hit.any():
            yk = sum_day[k, hit] / pk[hit]
            Rk = 1.0 / pk[hit]
            Ph = P[hit]
            fin = np.isfinite(Ph)
            K = np.ones_like(Ph)
            K[fin] = Ph[fin] / (Ph[fin] + Rk[fin])
            m[hit] = m[hit] + K * (yk - m[hit])
            P[hit] = np.where(fin, (1 - K) * np.where(fin, Ph, 0.0), Rk)
    return m, P
