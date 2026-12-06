"""Market data containers and CSV I/O with strict schema validation.

CSV schemas (header row required, extra columns ignored):

bonds.csv        isin,issuer_id,sector,rating,coupon_pct,issue_date,maturity_date,frequency,day_count,issue_size_cr
trades.csv       trade_date,isin,clean_price[,face_value_cr]
gsec_quotes.csv  quote_date,isin,coupon_pct,issue_date,maturity_date,frequency,day_count,clean_price
truth.csv        isin,true_spread_bp,true_clean_price         (simulator only; used for scoring)
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bond import Bond, TermSheetError
from .conventions import DayCount


class DataError(ValueError):
    """Input data violates the schema or basic sanity rules."""


@dataclass
class Trades:
    day: np.ndarray  # (k,) int ordinal of trade date
    bond: np.ndarray  # (k,) int index into MarketData.bonds
    clean_price: np.ndarray  # (k,) float
    face_cr: np.ndarray  # (k,) float

    def __len__(self) -> int:
        return int(self.day.shape[0])

    def select(self, mask: np.ndarray) -> "Trades":
        return Trades(self.day[mask], self.bond[mask], self.clean_price[mask], self.face_cr[mask])


@dataclass
class MarketData:
    valuation_date: dt.date
    bonds: list[Bond]
    trades: Trades
    gsec: dict[dt.date, tuple[list[Bond], np.ndarray]]  # date -> (bonds, clean prices)
    truth: dict[str, tuple[float, float]] = field(default_factory=dict)  # isin -> (spread_bp, clean)
    meta: dict = field(default_factory=dict)  # simulator internals (never read by the engine)

    @property
    def isin_index(self) -> dict[str, int]:
        return {b.isin: i for i, b in enumerate(self.bonds)}


def _date(s: str, ctx: str) -> dt.date:
    try:
        return dt.date.fromisoformat(s.strip())
    except Exception as e:  # noqa: BLE001
        raise DataError(f"{ctx}: bad date {s!r}") from e


def _float(s: str, ctx: str) -> float:
    try:
        v = float(s)
    except Exception as e:  # noqa: BLE001
        raise DataError(f"{ctx}: bad number {s!r}") from e
    if not math.isfinite(v):
        raise DataError(f"{ctx}: non-finite number {s!r}")
    return v


def _rows(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.exists():
        raise DataError(f"missing file {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in required if c not in (rd.fieldnames or [])]
        if missing:
            raise DataError(f"{path.name}: missing columns {missing}")
        return list(rd)


def _bond_from_row(r: dict[str, str], ctx: str) -> Bond:
    try:
        return Bond(
            isin=r["isin"].strip(),
            issuer_id=r.get("issuer_id", "").strip(),
            sector=r.get("sector", "").strip(),
            rating=r.get("rating", "").strip(),
            coupon=_float(r["coupon_pct"], ctx) / 100.0,
            issue_date=_date(r["issue_date"], ctx),
            maturity=_date(r["maturity_date"], ctx),
            frequency=int(_float(r["frequency"], ctx)),
            day_count=DayCount(r["day_count"].strip()),
            issue_size_cr=_float(r.get("issue_size_cr", "0") or "0", ctx),
        )
    except TermSheetError as e:
        raise DataError(f"{ctx}: {e}") from e
    except ValueError as e:
        raise DataError(f"{ctx}: {e}") from e


BOND_COLS = ("isin", "issuer_id", "sector", "rating", "coupon_pct", "issue_date",
             "maturity_date", "frequency", "day_count", "issue_size_cr")
TRADE_COLS = ("trade_date", "isin", "clean_price")
GSEC_COLS = ("quote_date", "isin", "coupon_pct", "issue_date", "maturity_date", "frequency",
             "day_count", "clean_price")


def load_market(folder: Path, valuation_date: dt.date | None = None) -> MarketData:
    """Load and validate a market snapshot folder."""
    folder = Path(folder)
    bonds: list[Bond] = []
    seen: set[str] = set()
    for k, r in enumerate(_rows(folder / "bonds.csv", BOND_COLS)):
        b = _bond_from_row(r, f"bonds.csv row {k + 2}")
        if b.isin in seen:
            raise DataError(f"bonds.csv: duplicate isin {b.isin}")
        if not b.rating:
            raise DataError(f"bonds.csv row {k + 2}: rating required")
        seen.add(b.isin)
        bonds.append(b)
    if not bonds:
        raise DataError("bonds.csv is empty")
    idx = {b.isin: i for i, b in enumerate(bonds)}

    gsec: dict[dt.date, tuple[list[Bond], list[float]]] = {}
    for k, r in enumerate(_rows(folder / "gsec_quotes.csv", GSEC_COLS)):
        ctx = f"gsec_quotes.csv row {k + 2}"
        d = _date(r["quote_date"], ctx)
        p = _float(r["clean_price"], ctx)
        if p <= 0:
            raise DataError(f"{ctx}: non-positive price")
        gb, gp = gsec.setdefault(d, ([], []))
        gb.append(_bond_from_row(r, ctx))
        gp.append(p)
    if not gsec:
        raise DataError("gsec_quotes.csv is empty")
    vd = valuation_date or max(gsec)
    if vd not in gsec:
        raise DataError(f"no government quotes on valuation date {vd}")

    days, bidx, px, face = [], [], [], []
    for k, r in enumerate(_rows(folder / "trades.csv", TRADE_COLS)):
        ctx = f"trades.csv row {k + 2}"
        d = _date(r["trade_date"], ctx)
        isin = r["isin"].strip()
        if isin not in idx:
            raise DataError(f"{ctx}: unknown isin {isin}")
        if d > vd:
            continue  # look-ahead guard: never use trades after the valuation date
        p = _float(r["clean_price"], ctx)
        if p <= 0:
            raise DataError(f"{ctx}: non-positive price")
        days.append(d.toordinal())
        bidx.append(idx[isin])
        px.append(p)
        face.append(_float(r.get("face_value_cr", "1") or "1", ctx))
    trades = Trades(np.array(days, dtype=np.int64), np.array(bidx, dtype=np.int64),
                    np.array(px, dtype=float), np.array(face, dtype=float))

    truth: dict[str, tuple[float, float]] = {}
    tpath = folder / "truth.csv"
    if tpath.exists():
        for r in _rows(tpath, ("isin", "true_spread_bp", "true_clean_price")):
            truth[r["isin"]] = (_float(r["true_spread_bp"], "truth"), _float(r["true_clean_price"], "truth"))
    g = {d: (b, np.array(p)) for d, (b, p) in gsec.items() if d <= vd}
    return MarketData(vd, bonds, trades, g, truth)


def _bond_row(b: Bond) -> list[str]:
    return [b.isin, b.issuer_id, b.sector, b.rating, f"{b.coupon * 100:.4f}", b.issue_date.isoformat(),
            b.maturity.isoformat(), str(b.frequency), b.day_count.value, f"{b.issue_size_cr:.2f}"]


def save_market(m: MarketData, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "bonds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(BOND_COLS)
        for b in m.bonds:
            w.writerow(_bond_row(b))
    with (folder / "trades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("trade_date", "isin", "clean_price", "face_value_cr"))
        for d, i, p, f in zip(m.trades.day, m.trades.bond, m.trades.clean_price, m.trades.face_cr):
            w.writerow((dt.date.fromordinal(int(d)).isoformat(), m.bonds[int(i)].isin, f"{p:.6f}", f"{f:.2f}"))
    with (folder / "gsec_quotes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(GSEC_COLS)
        for d in sorted(m.gsec):
            gb, gp = m.gsec[d]
            for b, p in zip(gb, gp):
                r = _bond_row(b)
                w.writerow([d.isoformat(), r[0], r[4], r[5], r[6], r[7], r[8], f"{p:.6f}"])
    if m.truth:
        with (folder / "truth.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(("isin", "true_spread_bp", "true_clean_price"))
            for isin, (s, p) in m.truth.items():
                w.writerow((isin, f"{s:.6f}", f"{p:.6f}"))
