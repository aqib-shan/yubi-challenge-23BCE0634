"""Valuation engine: market snapshot -> fair value + calibrated interval per bond.

Pipeline
  1. Fit an NSS risk-free curve on every market day (warm-started chain).
  2. Convert each corporate print to a Z-spread over that day's curve (rates
     moves are removed exactly; only credit/liquidity information remains).
  3. Core fit (iterated):
       a. 2-factor (parallel + DTS) random-walk market model, bond effects
          profiled out -> roll each stale print forward to today
       b. noise model + idiosyncratic drift from repeated prints
       c. robust screen of prints (|z| > outlier_z dropped)
       d. hierarchical REML spread model -> BLUP mean + MSPE for every bond
  4. Cross-fitted Mondrian conformal calibration: hide information exactly as it
     is missing for real illiquid bonds (last print / whole bond / whole issuer),
     refit, and score the hidden prints.
  5. Interval in spread space; mapped to price space through the monotone
     price(spread) map, so price bounds are exact images of spread bounds.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .bond import Bond
from .conformal import MondrianCalibrator
from .curve import NSSCurve, fit_nss
from .conventions import RATING_NOTCH
from .data import DataError, MarketData
from .features import FeatureSpace
from .hierarchy import HierFit, Predictor, fit as fit_hier
from .statespace import FactorPath, bond_filter, fit_factors, loading
from .noise import NoiseModel, estimate_drift, estimate_noise
from .pricing import CashflowMatrix, clean_from_spread, spread_duration, spread_from_dirty, yield_cc

CLASSES = ("OWN", "ISSUER", "NONE")
# Own-print bonds are calibrated per information age: business days between the bond's
# latest print and the valuation date. In calibration the same quantity is the gap between
# the hidden print and the bond's previous print, so scores and predictions are matched.
AGE_EDGES = (3, 10)
AGE_LABELS = ("1-2d", "3-9d", "10+d")
MIN_PRINTS = 30


@dataclass(frozen=True)
class EngineConfig:
    alpha: float = 0.10
    calib_window: int = 10  # business days: prints this recent are calibration targets
    n_folds: int = 5
    n_passes: int = 2
    outlier_z: float = 5.0
    seed: int = 0
    next_origins: int = 5  # rolling origins (last market days) for factor selection + print band


@dataclass
class Prepared:
    """Everything derived once from the raw snapshot."""

    md: MarketData
    calendar: list[dt.date]
    curves: dict[dt.date, NSSCurve]
    t_day: np.ndarray  # business-day index per valid print
    t_bond: np.ndarray
    t_spread: np.ndarray  # bp
    n_invalid: int
    X: np.ndarray
    pen: np.ndarray
    issuer: np.ndarray  # int label per bond
    z: np.ndarray  # issuer rating score per bond (median notch of the issuer, scaled)
    size: np.ndarray
    alive: np.ndarray
    cf0: CashflowMatrix

    @property
    def D(self) -> int:
        return len(self.calendar)


@dataclass
class CoreFit:
    mean: np.ndarray  # bp, every bond
    var: np.ndarray  # bp^2 posterior MSPE
    used: np.ndarray  # bool per print (in mask and not screened out)
    s_adj: np.ndarray  # print spreads rolled to valuation date
    adj_var: np.ndarray  # variance added by rolling
    noise: NoiseModel
    drift: float
    hier: HierFit
    predictor: Predictor
    path: FactorPath
    obs_index: np.ndarray
    common_var: np.ndarray  # per bond: roll-forward error variance shared by all print days
    factors: np.ndarray = field(default_factory=lambda: np.ones(3))  # active-factor mask


@dataclass
class Valuation:
    rows: list[dict]
    calibrator: MondrianCalibrator
    core: CoreFit
    prep: Prepared
    timings: dict[str, float] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    print_calibrator: MondrianCalibrator | None = None  # rolling-origin next-print scores


def issuer_score(notch: np.ndarray | float) -> np.ndarray:
    """Rating score for the issuer-variance model: 0 at A+/A, +1 near BBB-."""
    return (np.asarray(notch, float) - 4.5) / 4.5


def prepare(md: MarketData) -> Prepared:
    calendar = sorted(d for d in md.gsec if d <= md.valuation_date)
    curves: dict[dt.date, NSSCurve] = {}
    prev = None
    for d in calendar:
        gb, gp = md.gsec[d]
        cf = CashflowMatrix.build(gb, d)
        keep = cf.alive
        sub = cf.subset(keep)
        times = [sub.times[i][sub.amounts[i] != 0] for i in range(sub.times.shape[0])]
        amts = [sub.amounts[i][sub.amounts[i] != 0] for i in range(sub.times.shape[0])]
        prev = fit_nss(times, amts, gp[keep] + sub.accrued, warm_start=prev)
        curves[d] = prev

    cal_ord = np.array([d.toordinal() for d in calendar])
    # canonical order (day, bond, price): results cannot depend on input row order
    tr = md.trades.select(np.lexsort((md.trades.clean_price, md.trades.bond, md.trades.day)))
    # map each print to the latest market day on/before it (holiday prints use prior curve)
    pos = np.searchsorted(cal_ord, tr.day, side="right") - 1
    valid = pos >= 0
    spreads = np.full(len(tr), np.nan)
    for od in np.unique(tr.day[valid]):  # group by actual settlement date
        idx = np.nonzero(valid & (tr.day == od))[0]
        curve = curves[calendar[pos[idx[0]]]]
        cf = CashflowMatrix.build([md.bonds[i] for i in tr.bond[idx]], dt.date.fromordinal(int(od)))
        spreads[idx] = spread_from_dirty(cf, curve, tr.clean_price[idx] + cf.accrued) * 1e4
    valid &= np.isfinite(spreads)

    bonds = md.bonds
    fs = FeatureSpace.from_bonds(bonds)
    vd = md.valuation_date
    issuers = {iss: k for k, iss in enumerate(sorted({b.issuer_id or b.isin for b in bonds}))}
    cf0 = CashflowMatrix.build(bonds, vd)
    issuer = np.array([issuers[b.issuer_id or b.isin] for b in bonds])
    notch = np.array([RATING_NOTCH[b.rating] for b in bonds], float)
    med = np.array([np.median(notch[issuer == g]) for g in range(len(issuers))])
    return Prepared(
        md=md, calendar=calendar, curves=curves,
        t_day=pos[valid].astype(np.int64), t_bond=tr.bond[valid].astype(np.int64), t_spread=spreads[valid],
        n_invalid=int((~valid).sum()),
        X=fs.design(bonds, vd), pen=fs.penalty(),
        issuer=issuer, z=issuer_score(med[issuer]),
        size=np.array([b.issue_size_cr if b.issue_size_cr > 0 else 300.0 for b in bonds]),
        alive=cf0.alive.copy(), cf0=cf0,
    )


S_REF = 100.0  # bp: the DTS factor is "move per 100bp of spread"


def _tilt_score(prep: Prepared) -> np.ndarray:
    """Rating-tilt loadings. With a single rating in the universe the tilt column would be a
    constant multiple of the parallel column (unidentified, and it inflates the common roll
    error), so it is switched off."""
    return prep.z if np.ptp(prep.z) > 1e-9 else np.zeros_like(prep.z)


def _bond_level(prep: Prepared, used: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Per-bond spread level for the DTS loading: median of its prints."""
    n = len(prep.md.bonds)
    b, s = prep.t_bond[used], prep.t_spread[used]
    lvl = np.full(n, np.nan)
    if b.size:
        o = np.argsort(b, kind="stable")
        ub, start = np.unique(b[o], return_index=True)
        for i, chunk in zip(ub, np.split(s[o], start[1:])):
            lvl[i] = np.median(chunk)
    if fallback is not None:
        lvl = np.where(np.isfinite(lvl), lvl, fallback)
    return lvl


def fit_core(prep: Prepared, mask: np.ndarray, cfg: EngineConfig, init: tuple[float, float, float] | None = None,
             q0: np.ndarray | None = None, factors: np.ndarray | None = None) -> CoreFit:
    """Fit on prints where ``mask`` is True. Pure function of (prep, mask, cfg).

    pass 0 uses every masked print; later passes drop prints whose robust z-score
    against the previous pass exceeds ``outlier_z`` (fat fingers, off-market prints).
    """
    n = len(prep.md.bonds)
    D = prep.D
    b, d, s = prep.t_bond, prep.t_day, prep.t_spread
    age = (D - 1 - d).astype(float)
    used = mask.copy()
    # noise from near-simultaneous prints of the same bond: market moves are negligible there
    noise = estimate_noise(b[used], d[used], s[used], prep.size, max_gap=3)
    drift = 0.25
    init = init or (float(np.log(900.0)), float(np.log(100.0)), 0.0)
    fm = np.ones(3) if factors is None else np.asarray(factors, float)
    for p in range(cfg.n_passes):
        nvar_t = noise.sd(prep.size[b]) ** 2
        lvl = _bond_level(prep, used, fallback=None)
        f = loading(np.where(np.isfinite(lvl[b]), lvl[b], S_REF), _tilt_score(prep)[b], S_REF) * fm
        path = fit_factors(b[used], d[used], s[used], (nvar_t + drift * D / 4.0)[used], f[used], D, S_REF, q0=q0)
        q0 = path.q
        shift = path.shift(f, d)
        svar = path.day_var(f, d)
        s_adj = s + shift
        noise = estimate_noise(b[used], d[used], s_adj[used], prep.size, max_gap=3)
        nvar_t = noise.sd(prep.size[b]) ** 2
        drift = estimate_drift(b[used], d[used], s_adj[used], prep.size, (nvar_t + svar)[used])
        ybar_all, V_all = bond_filter(b[used], d[used], s_adj[used], (nvar_t + svar)[used], drift, n, D)
        obs = np.isfinite(V_all)
        oidx = np.nonzero(obs)[0]
        obs_index = np.full(n, -1)
        obs_index[oidx] = np.arange(oidx.size)
        Xo, go, ybar, V = prep.X[oidx], prep.issuer[oidx], ybar_all[obs], V_all[obs]
        hier = fit_hier(Xo, ybar, V, go, prep.z[oidx], prep.pen, init=init)
        init = (hier.theta_u, float(np.log(hier.tau_e)), hier.gamma)
        predictor = Predictor(hier, Xo, ybar, V, go, prep.z[oidx], prep.pen)
        mean, var = predictor.predict(prep.X, prep.issuer, obs_index, prep.z)
        if p < cfg.n_passes - 1:
            z = np.abs(s_adj - mean[b]) / np.sqrt(nvar_t + svar + drift * age + var[b])
            used = mask & (z <= cfg.outlier_z)
    common = path.common_var(loading(np.where(np.isfinite(lvl), lvl, mean), _tilt_score(prep), S_REF) * fm)
    return CoreFit(mean, var, used, s_adj, svar, noise, drift, hier, predictor, path, obs_index, common, fm)


def intervals(mu: np.ndarray, sd: np.ndarray, noise_sd: np.ndarray, common_var: np.ndarray,
              q: np.ndarray, kappa: np.ndarray, alpha: float):
    """Two spread intervals per bond.

    fair value : mu +/- sqrt((z * kappa * sd)^2 + z^2 * common)   (deconvolved)
    next print : mu +/- sqrt((q * sqrt(sd^2 + noise^2))^2 + z^2 * common)
                 (the conformal statement proper: distribution-free for the
                 bond-specific part)

    The common part is the roll-forward error shared by every print and bond in
    the snapshot. It cancels inside calibration scores (prediction and target are
    rolled with the same factor paths), so conformal calibration cannot see it;
    it is carried parametrically from the factor posterior, whose variance is
    validated in tests/test_statespace.py.
    """
    z = float(norm.ppf(1 - alpha / 2))
    zc2 = z * z * common_var
    h_fair = np.sqrt((z * kappa * sd) ** 2 + zc2)
    h_print = np.sqrt((q * np.sqrt(sd**2 + noise_sd**2)) ** 2 + zc2)
    return (mu - h_fair, mu + h_fair), (mu - h_print, mu + h_print)


def age_bucket(age: int) -> str:
    return AGE_LABELS[int(np.searchsorted(AGE_EDGES, age, side="right"))]


def calib_class(prep: Prepared, used: np.ndarray) -> np.ndarray:
    """Calibration key per bond: the information class, with own-print bonds split by age."""
    cls = info_class(prep, used)
    last = np.full(len(prep.md.bonds), -1)
    np.maximum.at(last, prep.t_bond[used], prep.t_day[used])
    return np.array([f"OWN|{age_bucket(prep.D - 1 - last[i])}" if c == "OWN" else str(c)
                     for i, c in enumerate(cls)], dtype=object)


def info_class(prep: Prepared, used: np.ndarray) -> np.ndarray:
    n = len(prep.md.bonds)
    own = np.bincount(prep.t_bond[used], minlength=n) > 0
    iss_has = np.zeros(prep.issuer.max() + 1, bool)
    iss_has[prep.issuer[own]] = True
    return np.where(own, "OWN", np.where(iss_has[prep.issuer], "ISSUER", "NONE"))


FACTOR_SETS = {"parallel+dts+tilt": (1.0, 1.0, 1.0), "parallel": (1.0, 0.0, 0.0)}
SELECT_MARGIN = 0.02  # the parsimonious set must cut next-day error by >= 2% to be chosen


def truncate(prep: Prepared, o: int) -> Prepared:
    """The snapshot as it stood at the close of market day ``o``, before that day's corporate
    prints: curves up to o, prints strictly before o. Used for rolling-origin validation."""
    from dataclasses import replace

    vd = prep.calendar[o]
    keep = prep.t_day < o
    bonds = prep.md.bonds
    cf0 = CashflowMatrix.build(bonds, vd)
    return replace(prep, md=replace(prep.md, valuation_date=vd), calendar=prep.calendar[:o + 1],
                   curves={d: prep.curves[d] for d in prep.calendar[:o + 1]},
                   t_day=prep.t_day[keep], t_bond=prep.t_bond[keep], t_spread=prep.t_spread[keep],
                   X=FeatureSpace.from_bonds(bonds).design(bonds, vd), alive=cf0.alive.copy(), cf0=cf0)


def next_day_scores(prep: Prepared, cfg: EngineConfig, factors: np.ndarray) -> dict:
    """Rolling-origin validation: for each of the last ``cfg.next_origins`` market days o with
    prints, fit on the snapshot as of o (prints before o only) and predict the prints of day o
    for bonds that already had prints. Unlike the hold-out scores in ``calibrate``, these
    errors contain the real market move of day o, so they calibrate the next-print band end to
    end, and their size ranks candidate factor sets by out-of-sample accuracy."""
    days_with = np.unique(prep.t_day)
    origins = [int(o) for o in days_with[days_with >= max(prep.D - cfg.next_origins, 2)]]
    scores, parts, ages, abs_err = [], [], [], []
    init = q0 = None
    for o in origins:
        tp = truncate(prep, o)
        if tp.t_day.size < MIN_PRINTS:
            continue
        # consecutive origins differ by one day of data: warm-start from the previous fit
        fit = fit_core(tp, np.ones(tp.t_day.size, bool), cfg, init=init, q0=q0, factors=factors)
        init, q0 = (fit.hier.theta_u, float(np.log(fit.hier.tau_e)), fit.hier.gamma), fit.path.q
        last = np.full(len(prep.md.bonds), -1)
        np.maximum.at(last, tp.t_bond[fit.used], tp.t_day[fit.used])
        for j in np.nonzero(prep.t_day == o)[0]:
            i = prep.t_bond[j]
            if last[i] < 0 or not prep.alive[i]:
                continue
            nv = float(fit.noise.sd(prep.size[i]) ** 2)
            scale = math.sqrt(fit.var[i] + nv + fit.common_var[i])
            err = prep.t_spread[j] - fit.mean[i]
            scores.append(abs(err) / scale)
            parts.append((math.sqrt(fit.var[i]), math.sqrt(nv), math.sqrt(fit.common_var[i])))
            ages.append(o - last[i])
            abs_err.append(abs(err))
    return {"scores": np.array(scores), "parts": np.array(parts).reshape(-1, 3), "ages": np.array(ages, int),
            "mae_bp": float(np.mean(abs_err)) if abs_err else float("inf"), "n": len(scores), "origins": origins}


def select_factors(prep: Prepared, cfg: EngineConfig) -> tuple[np.ndarray, dict, dict]:
    """Choose the factor set with the lowest out-of-sample next-day error (time-series CV).

    In-sample REML cannot do this: on real NSE data it prefers the DTS factor by a huge
    likelihood margin because DTS soaks up level-dependent idiosyncratic drift, yet next-day
    predictions get worse and the band explodes. Prediction is the criterion that matters."""
    res = {name: next_day_scores(prep, cfg, np.array(f)) for name, f in FACTOR_SETS.items()}
    full, lean = res["parallel+dts+tilt"]["mae_bp"], res["parallel"]["mae_bp"]
    # default to the full model (validated on the stress scenarios); switch only on a clear win
    best = "parallel" if lean < (1 - SELECT_MARGIN) * full else "parallel+dts+tilt"
    return np.array(FACTOR_SETS[best]), res[best], {k: v["mae_bp"] for k, v in res.items()} | {"selected": best}


def calibrate(prep: Prepared, full: CoreFit, cfg: EngineConfig) -> tuple[MondrianCalibrator, dict]:
    rng = np.random.default_rng(cfg.seed)
    b, d = prep.t_bond, prep.t_day
    n = len(prep.md.bonds)
    used = full.used
    recent_day = d >= prep.D - cfg.calib_window
    last_day = np.full(n, -1)
    np.maximum.at(last_day, b[used], d[used])
    cnt = np.bincount(b[used], minlength=n)
    recent_b = np.unique(b[used & recent_day])
    cal = MondrianCalibrator(noise_nu=full.noise.nu)
    diag = {}
    init = (full.hier.theta_u, float(np.log(full.hier.tau_e)), full.hier.gamma)

    def score(fit: CoreFit, hidden: np.ndarray, bonds: np.ndarray) -> tuple[list[float], list[tuple], list[int]]:
        out, parts, ages = [], [], []
        for i in bonds:
            h = hidden & (b == i) & (d == last_day[i])
            if not h.any():
                continue
            seen = used & ~hidden & (b == i)
            ages.append(int(last_day[i] - d[seen].max()) if seen.any() else -1)
            nv = fit.noise.sd(prep.size[i]) ** 2 / h.sum()
            # roll error (excluding the common part, which cancels here) + bond drift
            # between the target's day and the valuation date
            rv = float(fit.adj_var[h].mean()) + fit.drift * (prep.D - 1 - last_day[i])
            target = fit.s_adj[h].mean()
            scale = math.sqrt(fit.var[i] + nv + rv)
            out.append(abs(target - fit.mean[i]) / scale)
            parts.append((math.sqrt(fit.var[i]), math.sqrt(nv), math.sqrt(rv)))
        return out, parts, ages

    def run(cls: str, units: np.ndarray, hide_fn, bonds_fn):
        if units.size == 0:
            return
        for fold in np.array_split(rng.permutation(units), min(cfg.n_folds, units.size)):
            hidden = hide_fn(fold)
            fit = fit_core(prep, used & ~hidden, cfg, init, q0=full.path.q, factors=full.factors)
            sc, parts, ages = score(fit, hidden & used, bonds_fn(fold))
            sc, parts, ages = np.array(sc), np.array(parts).reshape(-1, 3), np.array(ages)
            cal.add(cls, sc, parts)
            if cls == "OWN":  # also file each score under its information-age stratum
                for lab in AGE_LABELS:
                    m = np.array([age_bucket(a) == lab for a in ages], bool) if ages.size else np.zeros(0, bool)
                    if m.any():
                        cal.add(f"OWN|{lab}", sc[m], parts[m])
        diag[cls] = int(units.size)

    # OWN: hide only the latest print date of bonds that have older prints too
    own_units = np.array([i for i in recent_b if cnt[i] >= 2 and (used & (b == i) & (d < last_day[i])).any()])
    run("OWN", own_units, lambda f: np.isin(b, f) & (d == last_day[b]), lambda f: f)
    # ISSUER: hide every print of the bond; its issuer still has other traded bonds
    iss_traded = np.bincount(prep.issuer[np.unique(b[used])], minlength=prep.issuer.max() + 1)
    iss_units = np.array([i for i in recent_b if iss_traded[prep.issuer[i]] >= 2])
    run("ISSUER", iss_units, lambda f: np.isin(b, f), lambda f: f)
    # NONE: hide every print of the whole issuer
    none_units = np.unique(prep.issuer[recent_b])
    run("NONE", none_units, lambda f: np.isin(prep.issuer[b], f),
        lambda f: np.array([i for i in recent_b if prep.issuer[i] in set(f.tolist())]))
    return cal, diag


def assemble(prep: Prepared, core: CoreFit, cal: MondrianCalibrator, alpha: float,
             pcal: MondrianCalibrator | None = None) -> list[dict]:
    md = prep.md
    vd = md.valuation_date
    curve = prep.curves[vd]
    cls = info_class(prep, core.used)
    ckey = calib_class(prep, core.used)
    sd = np.sqrt(core.var)
    q_cls = {c: cal.q(c, alpha) for c in set(ckey)}
    k_cls = {c: cal.kappa(c, alpha) for c in set(ckey)}
    q = np.array([q_cls[c] for c in ckey])
    kap = np.array([k_cls[c] for c in ckey])
    mu = core.mean
    cf = prep.cf0
    finite = np.isfinite(q) & np.isfinite(kap)
    nsd = core.noise.sd(prep.size)
    (lo, hi), (plo_s, phi_s) = intervals(mu, sd, nsd, core.common_var, np.where(finite, q, 0.0),
                                         np.where(finite, kap, 0.0), alpha)
    # next-print band for own-print bonds: rolling-origin conformal (market move included)
    last_ = np.full(len(md.bonds), -1)
    np.maximum.at(last_, prep.t_bond[core.used], prep.t_day[core.used])
    pkey = np.array([f"NEXT|{age_bucket(prep.D - 1 - last_[i])}" for i in range(len(md.bonds))], dtype=object)
    psrc = np.array(["" for _ in range(len(md.bonds))], dtype=object)
    if pcal is not None and pcal.counts():
        own = (cls == "OWN") & finite
        qn = {k: pcal.q(k, alpha) for k in set(pkey[own])}
        for i in np.nonzero(own)[0]:
            qi = qn[pkey[i]]
            if np.isfinite(qi):
                h = qi * math.sqrt(core.var[i] + nsd[i] ** 2 + core.common_var[i])
                plo_s[i], phi_s[i], psrc[i] = mu[i] - h, mu[i] + h, pcal.source(pkey[i])
    sd = np.sqrt(core.var + core.common_var)
    clean = clean_from_spread(cf, curve, mu / 1e4)
    p_hi = clean_from_spread(cf, curve, lo / 1e4)  # lower spread -> higher price
    p_lo = clean_from_spread(cf, curve, hi / 1e4)
    dur = spread_duration(cf, curve, mu / 1e4)
    ycc = yield_cc(cf, clean + cf.accrued)
    n_tr = np.bincount(prep.t_bond[core.used], minlength=len(md.bonds))
    last = np.full(len(md.bonds), -1)
    np.maximum.at(last, prep.t_bond[core.used], prep.t_day[core.used])
    rows = []
    for i, bnd in enumerate(md.bonds):
        base = {"isin": bnd.isin, "issuer_id": bnd.issuer_id, "rating": bnd.rating, "sector": bnd.sector}
        if not prep.alive[i]:
            rows.append(base | {"status": "MATURED"})
            continue
        status = "OK" if finite[i] else "INSUFFICIENT_CALIBRATION"
        rows.append(base | {
            "status": status,
            "info_class": str(cls[i]),
            "calib_source": cal.source(str(ckey[i])),
            "print_calib_source": str(psrc[i]) or cal.source(str(ckey[i])),
            "n_prints": int(n_tr[i]),
            "last_print_age_bd": int(prep.D - 1 - last[i]) if last[i] >= 0 else None,
            "spread_bp": float(mu[i]),
            "spread_sd_bp": float(sd[i]),
            "spread_lo_bp": float(lo[i]) if finite[i] else None,
            "spread_hi_bp": float(hi[i]) if finite[i] else None,
            "print_spread_lo_bp": float(plo_s[i]) if finite[i] else None,
            "print_spread_hi_bp": float(phi_s[i]) if finite[i] else None,
            "clean_price": float(clean[i]),
            "price_lo": float(p_lo[i]) if finite[i] else None,
            "price_hi": float(p_hi[i]) if finite[i] else None,
            "accrued": float(cf.accrued[i]),
            "dirty_price": float(clean[i] + cf.accrued[i]),
            "yield_cc_pct": float(ycc[i] * 100),
            "spread_duration": float(dur[i]),
        })
    return rows


def value(md: MarketData, cfg: EngineConfig | None = None) -> Valuation:
    import time

    cfg = cfg or EngineConfig()
    t0 = time.perf_counter()
    prep = prepare(md)
    if prep.t_day.size < MIN_PRINTS:
        raise DataError(f"only {prep.t_day.size} usable corporate prints; need >= {MIN_PRINTS} to fit a market")
    t1 = time.perf_counter()
    factors, nxt, sel = select_factors(prep, cfg)
    core = fit_core(prep, np.ones(prep.t_day.size, bool), cfg, factors=factors)
    t2 = time.perf_counter()
    cal, diag = calibrate(prep, core, cfg)
    pcal = MondrianCalibrator(noise_nu=core.noise.nu)
    if nxt["n"]:
        pcal.add("NEXT", nxt["scores"], nxt["parts"])
        for lab in AGE_LABELS:
            m = np.array([age_bucket(a) == lab for a in nxt["ages"]], bool)
            if m.any():
                pcal.add(f"NEXT|{lab}", nxt["scores"][m], nxt["parts"][m])
    t3 = time.perf_counter()
    rows = assemble(prep, core, cal, cfg.alpha, pcal)
    t4 = time.perf_counter()
    diag |= {
        "n_bonds": len(md.bonds), "n_prints": int(len(md.trades)), "n_prints_invalid": prep.n_invalid,
        "n_prints_screened": int((~core.used).sum()), "tau_issuer_bp": {r: float(np.sqrt(core.hier.tau_u(issuer_score(RATING_NOTCH[r])))) for r in ("AAA", "A", "BBB-")},
        "tau_bond_bp": math.sqrt(core.hier.tau_e), "noise_a_bp": core.noise.a, "noise_b_bp": core.noise.b,
        "drift_bp2_per_day": core.drift, "noise_tail_dof": core.noise.nu, "calib_scores": cal.counts(),
        "factor_q_bp2_per_day": dict(zip(("parallel", "dts_per_100bp", "rating_tilt"), map(float, core.path.q))),
        "factor_selection_next_day_mae_bp": sel, "next_print_scores": pcal.counts(),
        "factor_dispersion_phi": core.path.phi, "recent_vol_multiplier": core.path.recent_vol_mult,
        "common_roll_sd_bp": {f"{lv}bp": float(np.sqrt(core.path.common_var(
            loading(np.array([lv]), np.array([issuer_score(n)]), S_REF) * core.factors)[0])) for lv, n in ((50, 0), (150, 4), (400, 8))},
    }
    timings = {"curves_and_spreads_s": t1 - t0, "core_fit_s": t2 - t1, "calibration_s": t3 - t2,
               "assemble_s": t4 - t3, "total_s": t4 - t0}
    return Valuation(rows, cal, core, prep, timings, diag, pcal)


def quote(val: Valuation, bonds: list[Bond]) -> list[dict]:
    """Price new / hypothetical bonds against a fitted snapshot (online path)."""
    prep = val.prep
    vd = prep.md.valuation_date
    fs = FeatureSpace.from_bonds(prep.md.bonds)
    X = fs.design(bonds, vd)
    known = {b.issuer_id: prep.issuer[i] for i, b in enumerate(prep.md.bonds)}
    groups = np.array([known.get(b.issuer_id, -1) for b in bonds])
    z_new = np.array([issuer_score(RATING_NOTCH[b.rating]) for b in bonds])
    mean, var = val.core.predictor.predict(X, groups, np.full(len(bonds), -1), z_new)
    cls = np.where(groups >= 0, "ISSUER", "NONE")
    # issuer present but has no prints -> NONE
    cls = np.where(np.isin(groups, prep.issuer[val.core.obs_index >= 0]), cls, "NONE")
    alpha = 0.10
    q = np.array([val.calibrator.q(c, alpha) for c in cls])
    kap = np.array([val.calibrator.kappa(c, alpha) for c in cls])
    common = val.core.path.common_var(loading(mean, z_new if np.ptp(prep.z) > 1e-9 else 0.0 * z_new, S_REF)
                                      * val.core.factors)
    nsd = val.core.noise.sd(np.array([b.issue_size_cr or 300.0 for b in bonds]))
    (lo, hi), _ = intervals(mean, np.sqrt(var), nsd, common, q, kap, alpha)
    curve = prep.curves[vd]
    cf = CashflowMatrix.build(bonds, vd)
    out = []
    clean = clean_from_spread(cf, curve, mean / 1e4)
    plo = clean_from_spread(cf, curve, hi / 1e4)
    phi = clean_from_spread(cf, curve, lo / 1e4)
    for i, b in enumerate(bonds):
        out.append({"isin": b.isin, "info_class": str(cls[i]), "spread_bp": float(mean[i]),
                    "spread_lo_bp": float(lo[i]), "spread_hi_bp": float(hi[i]), "clean_price": float(clean[i]),
                    "price_lo": float(plo[i]), "price_hi": float(phi[i])})
    return out
