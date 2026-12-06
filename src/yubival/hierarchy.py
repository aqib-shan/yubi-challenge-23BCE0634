"""Gaussian hierarchical (linear mixed) model for credit spreads, fitted by REML.

    y_i = x_i' beta + u_{g(i)} + e_i + n_i
    u_g ~ N(0, tau_u(z_g))   issuer effect, variance log-linear in the issuer's
                             rating score z_g: tau_u(z) = exp(theta_u + gamma z)
                             (weak credits are more heterogeneous than AAA names)
    e_i ~ N(0, tau_e)        bond effect
    n_i ~ N(0, V_i)          known noise of the bond's filtered print level
    beta ~ N(0, Pen^-1)      penalised fixed effects (smoothness prior over ratings)

Sigma is block-diagonal by issuer with blocks diag(tau_e + V) + tau_u,g 11', so
every inverse / determinant is closed-form via Sherman-Morrison: O(n p^2) per
likelihood evaluation, no dense n x n matrices. Predictions are exact BLUPs with
the full Henderson mean-squared prediction error (including fixed-effect
uncertainty) for traded bonds, untraded bonds of traded issuers, and bonds of
unseen issuers alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

TAU_BOUNDS = ((np.log(1.0), np.log(250.0**2)), (np.log(0.25), np.log(150.0**2)), (-3.0, 3.0))


@dataclass(frozen=True)
class HierFit:
    beta: np.ndarray
    theta_u: float  # log issuer variance at z = 0
    tau_e: float  # bond variance (bp^2)
    gamma: float  # slope of log issuer variance in the rating score
    reml: float

    def tau_u(self, z: np.ndarray | float) -> np.ndarray:
        return np.exp(self.theta_u + self.gamma * np.asarray(z, float))


def _group_sums(gid: np.ndarray, G: int, v: np.ndarray) -> np.ndarray:
    out = np.zeros((G,) + v.shape[1:])
    np.add.at(out, gid, v)
    return out


def _group_z(gid: np.ndarray, G: int, z: np.ndarray) -> np.ndarray:
    zg = np.zeros(G)
    zg[gid] = z  # constant within an issuer
    return zg


def _parts(X, y, V, gid, G, tu_g, te, pen):
    d = te + V
    Di = 1.0 / d
    S = np.bincount(gid, Di, G)
    den = 1.0 + tu_g * S
    W = _group_sums(gid, G, X * Di[:, None])  # (G, p) sum Di x
    a = np.bincount(gid, Di * y, G)  # sum Di y
    k = tu_g / den
    XtSX = (X * Di[:, None]).T @ X - (W * k[:, None]).T @ W + pen
    XtSy = (X * Di[:, None]).T @ y - (W * k[:, None]).T @ a
    return Di, S, den, W, a, k, XtSX, XtSy


def reml_objective(theta, X, y, V, gid, G, zg, pen):
    tu_g = np.exp(theta[0] + theta[2] * zg)
    te = np.exp(theta[1])
    Di, S, den, W, a, k, A, c = _parts(X, y, V, gid, G, tu_g, te, pen)
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return 1e18
    beta = np.linalg.solve(A, c)
    r = y - X @ beta
    ar = np.bincount(gid, Di * r, G)
    quad = (Di * r * r).sum() - (k * ar * ar).sum() + beta @ pen @ beta
    logdet = np.log(te + V).sum() + np.log(den).sum() + 2 * np.log(np.diag(L)).sum()
    return 0.5 * (logdet + quad)


def fit(X: np.ndarray, y: np.ndarray, V: np.ndarray, groups: np.ndarray, z: np.ndarray, pen: np.ndarray,
        init: tuple[float, float, float] | None = None) -> HierFit:
    """REML fit. ``groups``: issuer labels of observed bonds; ``z``: their issuer rating score."""
    uniq, gid = np.unique(groups, return_inverse=True)
    G = uniq.size
    zg = _group_z(gid, G, z)
    lo = np.array([b[0] for b in TAU_BOUNDS])
    hi = np.array([b[1] for b in TAU_BOUNDS])
    x0 = np.array(init) if init is not None else np.array([np.log(900.0), np.log(100.0), 0.0])
    x0 = np.clip(x0, lo, hi)
    res = minimize(reml_objective, x0, args=(X, y, V, gid, G, zg, pen), method="L-BFGS-B",
                   bounds=list(zip(lo, hi)))
    th = res.x
    tu_g = np.exp(th[0] + th[2] * zg)
    _, _, _, _, _, _, A, c = _parts(X, y, V, gid, G, tu_g, np.exp(th[1]), pen)
    beta = np.linalg.solve(A, c)
    return HierFit(beta, float(th[0]), float(np.exp(th[1])), float(th[2]), float(res.fun))


class Predictor:
    """Precomputed sufficient statistics of a fit: O(p^2) per predicted bond."""

    def __init__(self, hf: HierFit, X_obs, y, V, obs_groups, z_obs, pen):
        self.hf = hf
        self.uniq, gid = np.unique(obs_groups, return_inverse=True)
        G = self.uniq.size
        self.tu_g = hf.tau_u(_group_z(gid, G, z_obs))
        Di, S, den, W, _, _, A, _ = _parts(X_obs, y, V, gid, G, self.tu_g, hf.tau_e, pen)
        self.Ainv = np.linalg.inv(A)
        r = y - X_obs @ hf.beta
        self.ar = np.bincount(gid, Di * r, G)
        self.Di, self.S, self.den, self.W, self.r, self.X_obs = Di, S, den, W, r, X_obs

    def predict(self, X_all, all_groups, obs_index, z_all) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and MSPE for every bond.

        obs_index: (n_all,) position of the bond in the observed arrays, or -1.
        z_all: issuer rating score of each bond (sets tau_u for unseen issuers).
        """
        hf, uniq = self.hf, self.uniq
        te = hf.tau_e
        G = uniq.size
        n = X_all.shape[0]
        all_groups = np.asarray(all_groups)
        obs_index = np.asarray(obs_index)
        tu = hf.tau_u(z_all)  # per bond; equals tu_g for observed issuers
        blup = np.zeros(n)
        cSc = np.zeros(n)
        XtSc = np.zeros_like(X_all)
        if G:
            pos = np.clip(np.searchsorted(uniq, all_groups), 0, G - 1)
            has_g = uniq[pos] == all_groups
            g = np.where(has_g, pos, 0)
            tu = np.where(has_g, self.tu_g[g], tu)
            obs = obs_index >= 0
            oi = np.where(obs, obs_index, 0)
            Sg, deng, ag, Wg = self.S[g], self.den[g], self.ar[g], self.W[g]
            # c = Cov(u_g + e_i, y_g) = tu * 1 + te * delta_i
            blup = np.where(has_g, tu * ag / deng, 0.0)
            cSc = np.where(has_g, tu * tu * Sg / deng, 0.0)
            XtSc = np.where(has_g[:, None], (tu / deng)[:, None] * Wg, 0.0)
            Dii = self.Di[oi]
            ri = self.r[oi]
            blup = blup + np.where(obs, te * (Dii * ri - tu / deng * Dii * ag), 0.0)
            cSc = cSc + np.where(obs, 2 * tu * te * Dii / deng + te * te * (Dii - tu / deng * Dii * Dii), 0.0)
            XtSc = XtSc + np.where(obs[:, None], te * (Dii[:, None] * self.X_obs[oi]
                                                       - (tu / deng * Dii)[:, None] * Wg), 0.0)
        mean = X_all @ hf.beta + blup
        h = X_all - XtSc
        var = (tu + te - cSc) + np.einsum("ij,jk,ik->i", h, self.Ainv, h)
        return mean, np.maximum(var, 1e-9)
