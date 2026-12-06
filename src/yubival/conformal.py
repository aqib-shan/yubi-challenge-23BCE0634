"""Mondrian split/cross conformal calibration of normalised residual scores.

score = |target - mu| / scale. For a new point of the same class, the interval
mu +/- q_hat * scale with q_hat = the ceil((m+1)(1-alpha))-th smallest score has
P(cover) >= 1 - alpha under exchangeability (Vovk et al. 2005; Lei et al. 2018).
Scores are kept per information class ("Mondrian") so a bond with its own prints
is never calibrated against bonds that have none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .noise import noise_quantiles

MIN_CLASS_SCORES = 30


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile; +inf if there are too few scores for 1-alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    s = np.sort(np.asarray(scores, dtype=float))
    m = s.size
    k = math.ceil((m + 1) * (1 - alpha))
    if m == 0 or k > m:
        return math.inf
    return float(s[k - 1])


@dataclass
class MondrianCalibrator:
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    # per score: (model sd of fair value, print-noise sd, day-specific roll sd)
    parts: dict[str, np.ndarray] = field(default_factory=dict)
    noise_nu: float = float("inf")
    _kcache: dict = field(default_factory=dict, repr=False)

    def add(self, cls: str, s: np.ndarray, parts: np.ndarray | None = None) -> None:
        s = np.asarray(s, dtype=float)
        ok = np.isfinite(s)
        self.scores[cls] = np.concatenate([self.scores.get(cls, np.zeros(0)), s[ok]])
        if parts is not None and len(parts):
            p = np.asarray(parts, float).reshape(-1, 3)[ok]
            self.parts[cls] = np.vstack([self.parts.get(cls, np.zeros((0, 3))), p])

    def pooled(self) -> np.ndarray:
        """All scores of the top-level classes (strata are subsets, so they are not counted twice)."""
        top = [v for k, v in self.scores.items() if "|" not in k]
        return np.concatenate(top) if top else np.zeros(0)

    def source(self, cls: str) -> str:
        """Which score set a class is calibrated from: its own; if thin, its parent class
        (``"OWN|1-2d"`` -> ``"OWN"``); if that is thin too, all scores pooled."""
        for key in (cls, cls.split("|")[0]):
            if self.scores.get(key, np.zeros(0)).size >= MIN_CLASS_SCORES:
                return key
        return "POOLED"

    def q(self, cls: str, alpha: float) -> float:
        src = self.source(cls)
        return conformal_quantile(self.scores[src] if src != "POOLED" else self.pooled(), alpha)

    def kappa(self, cls: str, alpha: float | None = None) -> float:
        """Deconvolved fair-value scale for a class (pooled if the class is thin).
        Fitted across coverage levels, so it does not depend on ``alpha``."""
        src = self.source(cls)
        if src != "POOLED":
            parts = self.parts.get(src, np.zeros((0, 3)))
        else:
            parts = np.vstack([v for k, v in self.parts.items() if "|" not in k]) if self.parts else np.zeros((0, 3))
        key = src
        if key not in self._kcache:
            sc = self.scores[src] if src != "POOLED" else self.pooled()
            ok = parts.shape[0] == sc.size and sc.size > 0
            self._kcache[key] = deconvolved_scale(sc, parts, self.noise_nu) if ok else float("inf")
        return self._kcache[key]

    def counts(self) -> dict[str, int]:
        return {k: int(v.size) for k, v in self.scores.items()}


MATCH_LEVELS = (0.8, 0.85, 0.9, 0.95)
KAPPA_FLOOR = 1.0


def deconvolved_scale(scores: np.ndarray, parts: np.ndarray, noise_nu: float,
                      levels: tuple[float, ...] = MATCH_LEVELS, n_quad: int = 200) -> float:
    """Fair-value variance-calibration factor kappa from held-out print scores.

    Calibration targets are noisy prints: target - mu = e + rho + n, with e the
    fair-value error ~ N(0, (kappa * sd_m)^2), rho roll + drift error ~ N(0, sd_r^2)
    and n print noise (sd_n * unit Student-t with the fitted dof). For a score
    threshold c, the model's coverage is a 1-D integral over the noise, computed by
    deterministic quantile quadrature (no Monte Carlo):
        P_i(c) = E_n[ Phi((c s_i - n)/g_i) - Phi((-c s_i - n)/g_i) ],
        g_i^2 = (kappa sd_m)^2 + sd_r^2,  s_i = sqrt(sd_m^2 + sd_r^2 + sd_n^2).
    kappa minimises the squared gap between model and empirical (conformal)
    coverage over several levels. When print noise dominates, a single quantile
    identifies kappa poorly; matching the score distribution's shape is far more
    stable (validated in tests). The fair-value interval is mu +/- z * kappa * sd_m.
    """
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm

    sd_m, sd_n, sd_r = parts[:, 0], parts[:, 1], parts[:, 2]
    s = np.sqrt(sd_m**2 + sd_n**2 + sd_r**2)[:, None, None]
    u = (np.arange(n_quad) + 0.5) / n_quad
    N = (sd_n[:, None] * noise_quantiles(noise_nu, u)[None, :])[:, None, :]  # (m, 1, n_quad)
    c = np.array([conformal_quantile(scores, 1 - lv) for lv in levels])
    ok = np.isfinite(c)
    c, lv = c[ok], np.array(levels)[ok]
    if c.size == 0:
        return float("inf")
    C = c[None, :, None]

    def model_cover(k: float) -> np.ndarray:
        g = np.sqrt((k * sd_m) ** 2 + sd_r**2)[:, None, None]
        p = norm.cdf((C * s - N) / g) - norm.cdf((-C * s - N) / g)
        return p.mean(axis=(0, 2))

    def loss(logk: float) -> float:
        return float(((model_cover(np.exp(logk)) - lv) ** 2).sum())

    # One-sided: recalibration may widen the posterior, never shrink it. When print
    # noise dominates the scores, a slightly over-estimated noise model would push
    # kappa toward 0 (the misses get "explained" by noise) and produce dangerously
    # narrow fair-value bands; kappa >= 1 means we never claim more certainty than
    # the Bayesian posterior itself.
    res = minimize_scalar(loss, bounds=(0.0, np.log(8.0)), method="bounded", options={"xatol": 1e-3})
    return float(max(np.exp(res.x), KAPPA_FLOOR))
