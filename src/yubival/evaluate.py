"""Scoring a valuation against simulator ground truth.

Metrics (all on bonds alive at the valuation date, split by information class):
  coverage         fraction of true clean prices inside [price_lo, price_hi]
  calibration      coverage at nominal 50/80/90/95% (fair-value intervals)
  width            mean interval width (price points, and bp)
  interval score   Winkler / Gneiting-Raftery interval score (proper scoring rule:
                   width + (2/alpha) * distance outside); lower is better
  accuracy         MAE / RMSE of spread (bp) and clean price vs. truth, for the
                   model and two industry baselines (matrix pricing, last print)
"""

from __future__ import annotations

import numpy as np

from .baseline import last_trade, matrix_pricing
from .engine import CLASSES, Valuation, calib_class, info_class, intervals
from .pricing import clean_from_spread

LEVELS = (0.5, 0.8, 0.9, 0.95)


def _interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def evaluate(val: Valuation, alpha: float = 0.10) -> dict:
    prep, core, cal = val.prep, val.core, val.calibrator
    md = prep.md
    if not md.truth:
        raise ValueError("market has no ground truth (truth.csv) to evaluate against")
    curve = prep.curves[md.valuation_date]
    cf = prep.cf0
    ok = np.array([r["status"] == "OK" for r in val.rows])
    t_spread = np.array([md.truth[b.isin][0] for b in md.bonds])
    t_price = np.array([md.truth[b.isin][1] for b in md.bonds])
    cls = info_class(prep, core.used)
    ckey = calib_class(prep, core.used)
    mu = core.mean
    sd = np.sqrt(core.var)
    nsd = core.noise.sd(prep.size)
    price = clean_from_spread(cf, curve, mu / 1e4)

    used = core.used
    mp = matrix_pricing(md.bonds, md.valuation_date, prep.t_bond[used], prep.t_day[used], prep.t_spread[used])
    lt = last_trade(md.bonds, md.valuation_date, prep.t_bond[used], prep.t_day[used], prep.t_spread[used])
    base_px = {"matrix_pricing": clean_from_spread(cf, curve, mp / 1e4),
               "last_print": clean_from_spread(cf, curve, lt / 1e4)}
    base_sp = {"matrix_pricing": mp, "last_print": lt}

    out: dict = {"n_bonds_valued": int(ok.sum()), "by_class": {}}
    groups = {c: ok & (cls == c) for c in CLASSES}
    groups["ALL"] = ok.copy()
    for g, m in groups.items():
        if not m.any():
            continue
        e_sp = mu[m] - t_spread[m]
        e_px = price[m] - t_price[m]
        res = {
            "n": int(m.sum()),
            "model": {"mae_bp": float(np.mean(np.abs(e_sp))), "rmse_bp": float(np.sqrt(np.mean(e_sp**2))),
                      "bias_bp": float(np.mean(e_sp)), "mae_price": float(np.mean(np.abs(e_px)))},
        }
        for name in base_sp:
            eb = base_sp[name][m] - t_spread[m]
            res[name] = {"mae_bp": float(np.mean(np.abs(eb))), "rmse_bp": float(np.sqrt(np.mean(eb**2))),
                         "mae_price": float(np.mean(np.abs(base_px[name][m] - t_price[m])))}
        calib = {}
        for lv in LEVELS:
            a = 1 - lv
            q = np.array([cal.q(c, a) for c in ckey[m]])
            kap = np.array([cal.kappa(c) for c in ckey[m]])
            (lo, hi), _ = intervals(mu[m], sd[m], nsd[m], core.common_var[m], q, kap, a)
            p_hi = clean_from_spread(cf.subset(np.nonzero(m)[0]), curve, lo / 1e4)
            p_lo = clean_from_spread(cf.subset(np.nonzero(m)[0]), curve, hi / 1e4)
            inside = (t_price[m] >= p_lo) & (t_price[m] <= p_hi)
            entry = {"coverage": float(inside.mean()), "width_price": float(np.mean(p_hi - p_lo)),
                     "width_bp": float(np.mean(hi - lo)),
                     "interval_score_bp": float(np.mean(_interval_score(lo, hi, t_spread[m], a)))}
            calib[f"{int(lv * 100)}"] = entry
        res["calibration"] = calib
        res["coverage_90"] = calib["90"]["coverage"]
        # binomial 95% band for the observed coverage (exchangeable approximation)
        n = res["n"]
        res["coverage_90_band"] = [0.9 - 1.96 * np.sqrt(0.09 / n), 0.9 + 1.96 * np.sqrt(0.09 / n)]
        out["by_class"][g] = res
    # price-space invariant: every interval contains its point estimate and is ordered
    lo_ok = all(r["price_lo"] <= r["clean_price"] <= r["price_hi"] for r in val.rows if r["status"] == "OK")
    out["invariant_interval_ordered"] = bool(lo_ok)
    return out
