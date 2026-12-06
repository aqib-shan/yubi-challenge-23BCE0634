"""Real-data adapter and walk-forward backtest on public NSE debt-market files.

Raw files (downloaded by ``scripts/fetch_nse.py``, committed under ``data/nse/raw``):
  cbm_trdYYYYMMDD.csv                       corporate-bond bhavcopy: one row per ISIN per day
                                            (weighted-average clean price, total traded value)
  GSEC_SettlementOrderReport_DDMMYYYY.csv   government-security trades (GOI dated bonds -> curve)
  Corporate_bond_report_DD-Mon-YYYY.csv     CBM security master: coupon, frequency, dates, issuer

There is no ground truth on real data, so the test is predictive: for each test day t the model
sees every corporate print strictly before t (plus the day-t G-sec curve, which is public at the
close), and we score the prints that actually happen on day t against
  * the 90% next-print band (``print_spread_lo/hi_bp``): does the realised print land inside?
  * the fair-value point estimate vs. the two industry baselines (last print, matrix pricing).

Known limitations of the public data, stated rather than hidden:
  * The NSE security master carries no credit ratings. Every bond gets the same placeholder
    rating; credit differences are learned by the issuer and bond random effects instead.
  * Issue sizes are not published, so the liquidity feature is constant. The per-print size used
    by the noise model is the day's total traded value.
  * Only bonds present in the master can be priced (term sheet needed); perpetuals, floaters,
    commercial paper and bonds maturing within 6 months of the window end are skipped.
"""

from __future__ import annotations

import csv
import datetime as dt
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .baseline import last_trade, matrix_pricing
from .bond import Bond, TermSheetError
from .conventions import DayCount, add_months
from .data import MarketData, Trades
from .engine import CLASSES, EngineConfig, value
from .pricing import CashflowMatrix, dirty_from_spread, spread_from_dirty

PLACEHOLDER_RATING = "AA"  # NSE master has no ratings (see module docstring)
FREQ = {"Yearly": 1, "Half Yearly": 2, "Quarterly": 4, "Monthly": 12, "0": 0, "1": 1, "2": 2, "4": 4, "12": 12}
DAYCOUNT = {"ACTUALby365": DayCount.ACT_365F, "30by360": DayCount.THIRTY_360}
GOI_MONTH = {"JN": 1, "FB": 2, "MR": 3, "AP": 4, "MY": 5, "JU": 6, "JL": 7, "AG": 8, "SP": 9, "OT": 10,
             "NV": 11, "DC": 12}
GOI_RE = re.compile(r"GOVERNMENT OF INDIA \d+ GOI (\d{2})([A-Z]{2})(\d{2}) ([\d.]+) FV")
MIN_GSEC_PER_DAY = 8
AGE_BUCKETS = (("1-2 days", 1, 3), ("3-9 days", 3, 10), ("10+ days", 10, 10**6))  # business days since last print
GSEC_POOL_DAYS = 20  # chosen by minimising the common day-to-day jitter of corporate spreads
GSEC_TRIM_BP = 15.0


def _d(s: str, fmt: str) -> dt.date:
    return dt.datetime.strptime(s.strip(), fmt).date()


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------- parsing
def load_master(path: Path, horizon: dt.date) -> tuple[list[Bond], dict[str, str]]:
    """Corporate term sheets from the CBM security master. Returns (bonds, skip reasons)."""
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.reader(fh))
    head = next(i for i, r in enumerate(rows) if r and r[0] == "Sectype")
    cols = rows[head]
    bonds, skipped = [], {}
    seen = set()
    for r in rows[head + 1:]:
        if len(r) != len(cols):
            continue
        x = dict(zip(cols, (v.strip() for v in r)))
        isin = x["ISIN"]
        if not isin or isin in seen:
            continue
        try:
            if not x["Maturity Date"]:
                raise ValueError("perpetual")
            if x["Floating Benchmark"] or x["Step up Coupons"]:
                raise ValueError("floating/step-up")
            freq = FREQ.get(x["Coupon Frequency"])
            if freq is None:
                raise ValueError("no coupon frequency (CP/discount)")
            cpn = float(x["Issue Name"].rstrip("%")) / 100.0
            mat = _d(x["Maturity Date"], "%d-%b-%Y")
            if mat <= horizon:
                raise ValueError("matures inside the window")
            if freq == 0 and cpn != 0.0:
                raise ValueError("zero frequency with coupon")
            bonds.append(Bond(isin=isin, coupon=cpn, issue_date=_d(x["Issue Date"], "%d-%b-%Y"), maturity=mat,
                              frequency=freq, day_count=DAYCOUNT.get(x["Day Count Convention"], DayCount.ACT_365F),
                              issuer_id=x["Issuer"].upper(), sector=x["Sectype"], rating=PLACEHOLDER_RATING))
            seen.add(isin)
        except (ValueError, TermSheetError) as e:
            skipped[isin] = str(e).split(":")[-1].strip()
    return bonds, skipped


def _gsec_days(raw: Path) -> dict[dt.date, dict[str, tuple[Bond, float]]]:
    """GOI dated bonds traded each day: nominal-weighted average clean price per ISIN."""
    acc: dict[dt.date, dict[str, list]] = defaultdict(dict)
    for f in sorted(raw.glob("GSEC_SettlementOrderReport_*.csv")):
        for x in _rows(f):
            m = GOI_RE.search(x.get("Descriptor", ""))
            if not m:
                continue
            day = _d(x["Trade Date"], "%d-%b-%y")
            px, nom = float(x["Weighted Average Price (Rs.)"]), float(x["Nominal Value"])
            if not 50.0 < px < 200.0 or nom <= 0:
                continue
            dd, mon, yy, cpn = m.groups()
            mat = dt.date(2000 + int(yy), GOI_MONTH[mon], int(dd))
            e = acc[day].setdefault(x["ISIN"].strip(), [mat, float(cpn) / 100, 0.0, 0.0])
            e[2] += px * nom
            e[3] += nom
    out: dict[dt.date, dict[str, tuple[Bond, float]]] = {}
    for day, secs in acc.items():
        for isin, (mat, cpn, pn, n) in secs.items():
            if (mat - day).days < 180:
                continue
            issue = add_months(mat, -6 * (2 * (mat.year - day.year) + 4))  # a coupon date well before `day`
            out.setdefault(day, {})[isin] = (Bond(isin=isin, coupon=cpn, issue_date=issue, maturity=mat,
                                                  frequency=2, day_count=DayCount.THIRTY_360), pn / n)
    return out


def load_gsec(raw: Path, window: int = GSEC_POOL_DAYS, stat: str = "median") -> dict[dt.date, tuple[list[Bond], np.ndarray]]:
    """Daily G-sec quote sets for the risk-free curve, robust to NSE's thin, noisy G-sec slice.

    NSE's settlement report has ~8 GOI bonds a day, and single trades are often off-market: the
    same bond can print 80bp away from its yield the day before and the day after. A fresh NSS
    fit per day therefore jumps by 20-40bp, and every corporate spread jumps with it. Here each
    bond's quote on day t is the **median** of its yields over the last ``window`` trading days
    (``stat="latest"`` uses its most recent print instead), carried to t at constant yield; bonds
    far off the pooled fit are then trimmed. See ``reports/realdata.md`` for the jitter study.
    """
    from .curve import NSSCurve, fit_nss

    flat = NSSCurve(0.0, 0.0, 0.0, 0.0, 1.0, 5.0)  # zero curve = 0, so a Z-spread is a flat cc yield
    days = _gsec_days(raw)
    cal = sorted(days)
    ylds: dict[dt.date, dict[str, float]] = {}
    for d in cal:
        isins = sorted(days[d])
        bl = [days[d][i][0] for i in isins]
        cf = CashflowMatrix.build(bl, d)
        y = spread_from_dirty(cf, flat, np.array([days[d][i][1] for i in isins]) + cf.accrued)
        ylds[d] = {i: float(v) for i, v in zip(isins, y) if np.isfinite(v)}
    out = {}
    for k, t in enumerate(cal):
        obs: dict[str, list[float]] = defaultdict(list)
        bond_of: dict[str, Bond] = {}
        for d in cal[max(0, k - window + 1):k + 1]:  # chronological, so obs[-1] is the latest
            for isin, y in ylds[d].items():
                obs[isin].append(y)
                bond_of[isin] = days[d][isin][0]
        isins = [i for i in sorted(obs) if (bond_of[i].maturity - t).days >= 180]
        if len(isins) < MIN_GSEC_PER_DAY:
            continue
        bonds = [bond_of[i] for i in isins]
        y = np.array([float(np.median(obs[i])) if stat == "median" else obs[i][-1] for i in isins])
        cf = CashflowMatrix.build(bonds, t)
        prices = dirty_from_spread(cf, flat, y) - cf.accrued

        def _fit(keep: np.ndarray) -> NSSCurve:
            sub = cf.subset(keep)
            return fit_nss([sub.times[i][sub.amounts[i] != 0] for i in range(sub.times.shape[0])],
                           [sub.amounts[i][sub.amounts[i] != 0] for i in range(sub.times.shape[0])],
                           prices[keep] + sub.accrued)

        keep = np.ones(len(bonds), bool)
        res = spread_from_dirty(cf, _fit(keep), prices + cf.accrued) * 1e4  # yield residual, bp
        mad = np.median(np.abs(res - np.median(res)))
        keep = np.abs(res - np.median(res)) <= max(GSEC_TRIM_BP, 4 * 1.4826 * mad)
        if keep.sum() >= MIN_GSEC_PER_DAY:
            out[t] = ([b for b, k_ in zip(bonds, keep) if k_], prices[keep])
    return out


def load_prints(raw: Path) -> list[tuple[dt.date, str, float, float]]:
    """(trade_date, isin, weighted-average clean price, traded value in crore)."""
    out = []
    for f in sorted(raw.glob("cbm_trd*.csv")):
        for x in _rows(f):
            k = {" ".join(c.split()): v for c, v in x.items() if c}  # NSE headers have double spaces
            try:
                px = float(k["Weighted Average Price (Rs.)"])
                val_cr = float(k["Total Trade Value (Rs. in lacs)"]) / 100.0
                day = _d(k["Trade Date"], "%d-%b-%Y")
            except (KeyError, ValueError):
                continue
            if 50.0 < px < 200.0 and val_cr > 0:
                out.append((day, k["ISIN"].strip(), px, val_cr))
    return out


def load_raw(raw: Path) -> dict:
    raw = Path(raw)
    prints = load_prints(raw)
    gsec = load_gsec(raw)
    last = max(d for d, *_ in prints)
    master = max(raw.glob("Corporate_bond_report_*.csv"))
    bonds, skipped = load_master(master, last + dt.timedelta(days=182))
    return {"prints": prints, "gsec": gsec, "bonds": bonds, "skipped": skipped}


# ---------------------------------------------------------------------------- backtest
def snapshot(data: dict, t: dt.date) -> tuple[MarketData, list[tuple[int, float]]]:
    """Market as known at the close of day t without day-t corporate prints, plus day-t prints."""
    idx = {b.isin: i for i, b in enumerate(data["bonds"])}
    seen = {isin for d, isin, *_ in data["prints"] if d <= t and isin in idx}
    bonds = [b for b in data["bonds"] if b.isin in seen]
    bi = {b.isin: i for i, b in enumerate(bonds)}
    past = [(d, bi[s], p, v) for d, s, p, v in data["prints"] if d < t and s in bi]
    today = [(bi[s], p) for d, s, p, v in data["prints"] if d == t and s in bi]
    tr = Trades(np.array([d.toordinal() for d, *_ in past], np.int64), np.array([b for _, b, *_ in past], np.int64),
                np.array([p for *_, p, _ in past], float), np.array([v for *_, v in past], float))
    gsec = {d: g for d, g in data["gsec"].items() if d <= t}
    return MarketData(t, bonds, tr, gsec), today


def _day_job(args: tuple[str, dt.date, float]) -> dict:
    raw, t, alpha = args
    data = load_raw(Path(raw))
    md, today = snapshot(data, t)
    val = value(md, EngineConfig(alpha=alpha, seed=0))
    prep, core = val.prep, val.core
    rows = val.rows
    curve = prep.curves[t]
    b_idx = np.array([b for b, _ in today], np.int64)
    px = np.array([p for _, p in today])
    cf = CashflowMatrix.build([md.bonds[i] for i in b_idx], t)
    real = spread_from_dirty(cf, curve, px + cf.accrued) * 1e4
    used = core.used
    lt = last_trade(md.bonds, t, prep.t_bond[used], prep.t_day[used], prep.t_spread[used])
    mp = matrix_pricing(md.bonds, t, prep.t_bond[used], prep.t_day[used], prep.t_spread[used])
    recs = []
    for k, i in enumerate(b_idx):
        r = rows[i]
        if r["status"] != "OK" or not np.isfinite(real[k]) or r["print_spread_lo_bp"] is None:
            continue
        recs.append({"cls": r["info_class"], "real": float(real[k]), "model": r["spread_bp"],
                     "lo": r["print_spread_lo_bp"], "hi": r["print_spread_hi_bp"],
                     "last": float(lt[i]), "matrix": float(mp[i]), "age_bd": r["last_print_age_bd"]})
    return {"date": t.isoformat(), "n_bonds": len(md.bonds), "n_past_prints": len(md.trades),
            "n_curve_days": len(prep.calendar), "records": recs}


def _summ(recs: list[dict]) -> dict:
    if not recs:
        return {"n": 0}
    real = np.array([r["real"] for r in recs])
    lo, hi = np.array([r["lo"] for r in recs]), np.array([r["hi"] for r in recs])
    err = {k: np.abs(np.array([r[k] for r in recs]) - real) for k in ("model", "last", "matrix")}
    return {"n": len(recs), "coverage": float(np.mean((real >= lo) & (real <= hi))),
            "width_bp": float(np.median(hi - lo)),  # median: short bonds have huge spread-space bands
            "mae_bp": {k: float(np.mean(v)) for k, v in err.items()},
            "median_ae_bp": {k: float(np.median(v)) for k, v in err.items()}}


def backtest(raw: Path, n_test: int = 10, alpha: float = 0.10, jobs: int = 4) -> dict:
    data = load_raw(raw)
    days = sorted({d for d, *_ in data["prints"]} & set(data["gsec"]))
    test = days[-n_test:]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(_day_job, [(str(raw), t, alpha) for t in test]))
    allr = [r for d in res for r in d["records"]]
    return {"source": "NSE CBM bhavcopy + GSEC settlement reports + CBM security master",
            "window": [days[0].isoformat(), days[-1].isoformat()], "n_days": len(days),
            "n_master_bonds": len(data["bonds"]), "n_prints_total": len(data["prints"]),
            "n_prints_priceable": sum(1 for _, s, *_ in data["prints"] if s in {b.isin for b in data["bonds"]}),
            "alpha": alpha, "test_days": [t.isoformat() for t in test],
            "overall": _summ(allr), "by_class": {c: _summ([r for r in allr if r["cls"] == c]) for c in CLASSES},
            "by_age": {lab: _summ([r for r in allr if r["cls"] == "OWN" and lo <= r["age_bd"] < hi])
                       for lab, lo, hi in AGE_BUCKETS},
            "by_day": [{"date": d["date"], "n_bonds": d["n_bonds"], **_summ(d["records"])} for d in res],
            "records": [{"date": d["date"], **r} for d in res for r in d["records"]]}


def render(res: dict) -> str:
    o = res["overall"]
    lines = [f"# Real-data walk-forward backtest ({res['source']})", "",
             f"Window {res['window'][0]} to {res['window'][1]} ({res['n_days']} trading days). "
             f"{res['n_prints_priceable']} of {res['n_prints_total']} prints have a term sheet in the NSE master. "
             f"Each test day t: model sees prints before t, predicts day-t prints. Nominal 90%.", "",
             "| class | prints | next-print coverage | median band bp | MAE model | MAE last print | MAE matrix |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for c, g in [*res["by_class"].items(), ("ALL", o)]:
        if g.get("n"):
            m = g["mae_bp"]
            lines.append(f"| {c} | {g['n']} | {g['coverage'] * 100:.1f}% | {g['width_bp']:.0f} | "
                         f"{m['model']:.1f} | {m['last']:.1f} | {m['matrix']:.1f} |")
    lines += ["", "Own-print bonds by age of their last print (the band is calibrated per age stratum):", "",
              "| last print | prints | coverage | MAE model | MAE last print |", "|---|---:|---:|---:|---:|"]
    for lab, g in res["by_age"].items():
        if g.get("n"):
            lines.append(f"| {lab} | {g['n']} | {g['coverage'] * 100:.1f}% | {g['mae_bp']['model']:.1f} | "
                         f"{g['mae_bp']['last']:.1f} |")
    lines += ["", "| test day | bonds valued | prints scored | coverage | MAE model | MAE last print |",
              "|---|---:|---:|---:|---:|---:|"]
    for d in res["by_day"]:
        if d.get("n"):
            lines.append(f"| {d['date']} | {d['n_bonds']} | {d['n']} | {d['coverage'] * 100:.1f}% | "
                         f"{d['mae_bp']['model']:.1f} | {d['mae_bp']['last']:.1f} |")
    lines += ["", "Limitations: NSE publishes no ratings (one placeholder rating for all bonds) and no issue sizes; "
              "each test day's market move is one shared draw, so single-day coverage swings around the average."]
    return "\n".join(lines) + "\n"
