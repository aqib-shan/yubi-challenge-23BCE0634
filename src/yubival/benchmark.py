"""Performance benchmarks: pricing kernels, solver, end-to-end fit, online quotes."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from .engine import EngineConfig, quote, value
from .pricing import clean_from_spread, spread_from_dirty
from .simulator import SCENARIOS, simulate


def _pct(x: list[float]) -> dict:
    a = np.array(x) * 1e3
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def _scalar_price(bond, curve, settle, s):
    """Reference scalar implementation (one bond at a time) for the speedup baseline."""
    tot = 0.0
    for d, a in bond.cashflows(settle):
        t = (d - settle).days / 365.0
        tot += a * float(curve.discount(t)) * np.exp(-s * t)
    return tot - bond.accrued(settle)


def run(seed: int = 11, repeats: int = 5) -> dict:
    md = simulate(SCENARIOS["base"], seed)
    vd = md.valuation_date
    out: dict = {}

    # ---- vectorised pricing kernel vs scalar loop ----------------------------------
    val = value(md, EngineConfig(seed=seed))
    curve = val.prep.curves[vd]
    cf = val.prep.cf0
    sp = val.core.mean / 1e4
    alive = cf.alive
    t0 = time.perf_counter()
    for _ in range(repeats):
        clean_from_spread(cf, curve, sp)
    vec = (time.perf_counter() - t0) / repeats
    bonds = [b for b, a in zip(md.bonds, alive) if a][:300]
    t0 = time.perf_counter()
    for b, s in zip(bonds, sp[alive][:300]):
        _scalar_price(b, curve, vd, s)
    scal = (time.perf_counter() - t0) / len(bonds) * alive.sum()
    out["pricing_kernel"] = {"bonds": int(alive.sum()), "vectorised_ms": vec * 1e3, "scalar_loop_ms": scal * 1e3,
                             "speedup_x": scal / vec, "bonds_per_sec": alive.sum() / vec}

    # ---- Z-spread solver ---------------------------------------------------------------
    dirty = clean_from_spread(cf, curve, sp) + cf.accrued
    t0 = time.perf_counter()
    for _ in range(repeats):
        s_back = spread_from_dirty(cf, curve, dirty)
    solv = (time.perf_counter() - t0) / repeats
    err = np.nanmax(np.abs(s_back[alive] - sp[alive])) * 1e4
    out["zspread_solver"] = {"bonds": int(alive.sum()), "ms": solv * 1e3, "solves_per_sec": alive.sum() / solv,
                             "max_roundtrip_err_bp": float(err)}

    # ---- end-to-end -----------------------------------------------------------------
    out["end_to_end_s"] = val.timings

    # ---- online quote latency (fitted snapshot, one bond per request) ----------------
    cf_rows = [b for b in md.bonds if b.maturity > vd][:200]
    lat = []
    for b in cf_rows:
        t0 = time.perf_counter()
        quote(val, [b])
        lat.append(time.perf_counter() - t0)
    out["quote_latency"] = _pct(lat)
    t0 = time.perf_counter()
    quote(val, cf_rows)
    out["quote_batch_200_ms"] = (time.perf_counter() - t0) * 1e3

    # ---- scale: 1x vs 3x universe (fit time growth) ----------------------------------
    scale = {}
    for f in (1, 3):
        sc = replace(SCENARIOS["base"], n_issuers=SCENARIOS["base"].n_issuers * f)
        m = simulate(sc, seed)
        t0 = time.perf_counter()
        v = value(m, EngineConfig(seed=seed))
        scale[f"x{f}"] = {"bonds": len(m.bonds), "prints": len(m.trades), "total_s": time.perf_counter() - t0,
                          "stages_s": v.timings}
    out["scaling"] = scale
    return out
