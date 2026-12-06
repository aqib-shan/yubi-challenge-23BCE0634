"""Download public NSE debt-market files used by the real-data backtest.

    python scripts/fetch_nse.py --start 2026-09-01 --end 2026-12-04 --out data/nse/raw

Files (NSE "All Reports -> Debt", public archives, no login):
  cbm_trdYYYYMMDD.csv                        corporate-bond bhavcopy (one row per ISIN per day)
  GSEC_SettlementOrderReport_DDMMYYYY.csv    government-securities trades (settlement date in name)
  Corporate_bond_report_DD-Mon-YYYY.csv      CBM security master (term sheets), latest day only

The raw files are committed so the backtest runs offline and is reproducible; this script is only
needed to refresh them. Holidays simply return 404 and are skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
import urllib.error
import urllib.request
from pathlib import Path

ARCH = "https://nsearchives.nseindia.com"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def _get(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://www.nseindia.com/"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
    except urllib.error.HTTPError:
        return False
    if not body or body.lstrip()[:1] == b"<":  # HTML error page, not a CSV
        return False
    dest.write_bytes(body)
    return True


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, type=dt.date.fromisoformat)
    p.add_argument("--end", required=True, type=dt.date.fromisoformat)
    p.add_argument("--out", default="data/nse/raw")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, n_ok = a.start, 0
    while d <= a.end + dt.timedelta(days=1):  # G-sec files are named by settlement date (T+1)
        if d.weekday() < 5:
            ok1 = d <= a.end and _get(f"{ARCH}/archives/debt/cbm/cbm_trd{d:%Y%m%d}.csv", out / f"cbm_trd{d:%Y%m%d}.csv")
            _get(f"{ARCH}/archives/debt/cbm/GSEC_SettlementOrderReport_{d:%d%m%Y}.csv",
                 out / f"GSEC_SettlementOrderReport_{d:%d%m%Y}.csv")
            n_ok += ok1
            time.sleep(0.3)  # be polite to the archive
        d += dt.timedelta(days=1)
    e = a.end
    for back in range(7):  # latest available security master
        m = e - dt.timedelta(days=back)
        name = f"Corporate_bond_report_{m:%d-%b-%Y}.csv"
        if _get(f"{ARCH}/content/debt/{name}", out / name):
            break
    print(f"{n_ok} bhavcopy days in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
