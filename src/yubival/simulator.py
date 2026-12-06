"""Synthetic Indian corporate-bond market with known ground truth.

Purpose: an evaluation harness. Fair values are known exactly, so interval
coverage can be measured against the *truth*, not against noisy trades.

The data-generating process is deliberately NOT the model's functional form
(convex rating curve, rating-scaled common factors, Student-t trade noise,
size-driven Poisson trading, fat-finger prints) so good scores cannot come from
the model simply matching its own assumptions.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import numpy as np

from .bond import Bond
from .conventions import RATING_SCALE, DayCount, add_months
from .curve import NSSCurve
from .data import MarketData, Trades
from .pricing import CashflowMatrix, clean_from_spread, spread_duration

SECTORS = ("PSU", "NBFC", "BANK", "INFRA", "POWER", "MFG", "HFC", "TELECOM")


@dataclass(frozen=True)
class Scenario:
    name: str = "base"
    n_issuers: int = 160
    n_days: int = 120  # business days of history, ending at valuation date
    trade_intensity: float = 1.0  # multiplier on trading frequency
    spread_shock_bp: float = 0.0  # widening over the last 5 days, scaled by rating
    rate_shock_bp: float = 0.0  # parallel G-sec move over the last 10 days
    fat_finger_prob: float = 0.0  # probability a print is off by 2-6 points
    dark_issuer_frac: float = 0.05  # issuers that never trade
    noise_scale: float = 1.0  # multiplier on microstructure noise
    valuation_date: dt.date = dt.date(2026, 12, 4)


SCENARIOS = {
    "base": Scenario(),
    "sparse": Scenario(name="sparse", trade_intensity=0.3),
    "spread_shock": Scenario(name="spread_shock", spread_shock_bp=60.0),
    "rate_shock": Scenario(name="rate_shock", rate_shock_bp=100.0),
    "fat_finger": Scenario(name="fat_finger", fat_finger_prob=0.02),
    "dark_issuers": Scenario(name="dark_issuers", dark_issuer_frac=0.25),
    "noisy": Scenario(name="noisy", noise_scale=2.0),
}


def business_days(end: dt.date, n: int) -> list[dt.date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= dt.timedelta(days=1)
    return out[::-1]


def _gsec_universe(vd: dt.date) -> list[Bond]:
    bonds = []
    for k, yrs in enumerate((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 20, 25, 30, 40)):
        mat = add_months(vd, int(yrs * 12) + (k * 7) % 11)
        bonds.append(Bond(isin=f"IN00G{k:05d}", coupon=round(0.065 + 0.0005 * (k % 9), 4),
                          issue_date=add_months(mat, -12 * max(yrs + 5, 10)), maturity=mat,
                          frequency=2, day_count=DayCount.THIRTY_360, rating="AAA"))
    return bonds


def simulate(sc: Scenario, seed: int) -> MarketData:
    rng = np.random.default_rng(seed)
    days = business_days(sc.valuation_date, sc.n_days)
    D = len(days)
    vd = days[-1]

    # ---- risk-free curve path ------------------------------------------------
    base = np.array([0.071, -0.009, -0.012, 0.006, 1.4, 8.0])
    steps = rng.normal(0, 1, (D, 3)) * np.array([1.5e-4, 1.5e-4, 2.5e-4])
    path = np.tile(base, (D, 1))
    path[:, :3] += np.cumsum(steps, axis=0)
    ramp = np.clip((np.arange(D) - (D - 10)) / 9.0, 0, 1)
    path[:, 0] += sc.rate_shock_bp / 1e4 * ramp
    curves = [NSSCurve(*p) for p in path]

    # ---- government bond quotes -------------------------------------------------
    gbonds = _gsec_universe(vd)
    gsec = {}
    for d, c in zip(days, curves):
        cf = CashflowMatrix.build(gbonds, d)
        noise_bp = rng.normal(0, 0.7, len(gbonds))
        dur = spread_duration(cf, c, np.zeros(len(gbonds)))
        clean = clean_from_spread(cf, c, np.zeros(len(gbonds)))
        clean = clean * (1 - dur * noise_bp / 1e4)
        gsec[d] = (gbonds, clean)

    # ---- corporate universe -----------------------------------------------------
    n_iss = sc.n_issuers
    notch_p = np.array([18, 12, 14, 12, 10, 10, 8, 6, 6, 4], float)
    iss_notch = rng.choice(10, n_iss, p=notch_p / notch_p.sum())
    iss_sector = rng.integers(0, len(SECTORS), n_iss)
    sector_eff = rng.normal(0, 15, len(SECTORS))
    iss_eff = rng.normal(0, 1, n_iss) * (18 + 4 * iss_notch)
    iss_dark = rng.random(n_iss) < sc.dark_issuer_frac
    n_per = rng.integers(1, 15, n_iss)
    bonds: list[Bond] = []
    spread0, size, notch_b, iss_b = [], [], [], []
    for g in range(n_iss):
        for j in range(n_per[g]):
            rem_m = int(rng.integers(4, 15 * 12))  # remaining months
            mat = add_months(vd, rem_m) + dt.timedelta(days=int(rng.integers(0, 28)))
            orig_y = int(rng.integers(max(1, rem_m // 12 + 1), 21))
            issue = add_months(mat, -12 * orig_y) - dt.timedelta(days=int(rng.integers(0, 40)))
            if issue >= vd:
                issue = vd - dt.timedelta(days=30)
            u = rng.random()
            freq = 1 if u < 0.6 else 2 if u < 0.85 else 4 if u < 0.95 else 0
            v = rng.random()
            dc = DayCount.ACT_365F if v < 0.7 else DayCount.THIRTY_360 if v < 0.85 else DayCount.ACT_ACT_ICMA
            if freq == 0:
                dc = DayCount.ACT_365F
            notch = int(iss_notch[g])
            ten = (mat - vd).days / 365.0
            sz = float(np.exp(rng.normal(np.log(300), 1.0)))
            s = (45 + 12 * notch + 3.2 * notch**2 + sector_eff[iss_sector[g]] + iss_eff[g]
                 + (6 + 2 * notch) * np.log1p(ten) + 10 * -np.log(sz / 300) + rng.normal(0, 6))
            s = max(s, 5.0)
            cpn = 0.0 if freq == 0 else round((0.07 + s / 1e4 + rng.normal(0, 0.004)) * 2000) / 2000
            bonds.append(Bond(isin=f"INE{g:04d}{j:02d}C", coupon=max(cpn, 0.0), issue_date=issue, maturity=mat,
                              frequency=freq, day_count=dc, issuer_id=f"ISS{g:04d}",
                              sector=SECTORS[iss_sector[g]], rating=RATING_SCALE[notch],
                              issue_size_cr=round(sz, 2)))
            spread0.append(s)
            size.append(sz)
            notch_b.append(notch)
            iss_b.append(g)
    n = len(bonds)
    spread0 = np.array(spread0)
    size = np.array(size)
    notch_b = np.array(notch_b)
    iss_b = np.array(iss_b)

    # ---- spread dynamics (bp): common + rating-scaled factor + bond drift -------
    common = np.cumsum(rng.normal(0, 1.0, D))
    credit = np.cumsum(rng.normal(0, 2.2, D))
    shock_ramp = np.clip((np.arange(D) - (D - 5)) / 4.0, 0, 1)
    w = (notch_b + 1) / 10.0
    drift = np.cumsum(rng.normal(0, 0.5, (D, n)), axis=0)
    mkt = common[:, None] + credit[:, None] * w[None, :] + sc.spread_shock_bp * shock_ramp[:, None] * w[None, :]
    spread_path = spread0[None, :] + (mkt - mkt[-1]) + (drift - drift[-1])  # path ends at spread0 at vd
    spread_path = np.maximum(spread_path, 1.0)

    # ---- trading activity ------------------------------------------------------
    lam = sc.trade_intensity * 0.025 * (size / 300) ** 0.8
    lam[iss_dark[iss_b]] = 0.0
    counts = rng.poisson(np.tile(lam, (D, 1)))
    t_day, t_bond, t_px, t_face = [], [], [], []
    for di in range(D):
        idx = np.nonzero(counts[di])[0]
        if idx.size == 0:
            continue
        idx = np.repeat(idx, counts[di][idx])
        sub = [bonds[i] for i in idx]
        alive = np.array([b.maturity > days[di] and b.issue_date < days[di] for b in sub])
        idx = idx[alive]
        if idx.size == 0:
            continue
        sub = [bonds[i] for i in idx]
        cf = CashflowMatrix.build(sub, days[di])
        noise_sd = sc.noise_scale * (3 + 9 / np.sqrt(size[idx] / 100))
        obs_s = spread_path[di, idx] + noise_sd * rng.standard_t(5, idx.size)
        px = clean_from_spread(cf, curves[di], obs_s / 1e4)
        ff = rng.random(idx.size) < sc.fat_finger_prob
        px = px + ff * rng.choice([-1, 1], idx.size) * rng.uniform(2, 6, idx.size)
        t_day += [days[di].toordinal()] * idx.size
        t_bond += idx.tolist()
        t_px += px.tolist()
        t_face += np.round(rng.uniform(1, 25, idx.size), 0).tolist()
    trades = Trades(np.array(t_day, dtype=np.int64), np.array(t_bond, dtype=np.int64),
                    np.array(t_px), np.array(t_face))

    cf0 = CashflowMatrix.build(bonds, vd)
    true_clean = clean_from_spread(cf0, curves[-1], spread0 / 1e4)
    truth = {b.isin: (float(spread0[i]), float(true_clean[i])) for i, b in enumerate(bonds)}
    meta = {"days": days, "curves": curves, "mkt": mkt - mkt[-1], "drift": drift - drift[-1]}
    return MarketData(vd, bonds, trades, gsec, truth, meta)


def with_scale(sc: Scenario, factor: float) -> Scenario:
    return replace(sc, name=f"{sc.name}_x{factor:g}", n_issuers=int(sc.n_issuers * factor))
