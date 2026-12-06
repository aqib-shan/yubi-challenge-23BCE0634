import csv

import pytest

from yubival.cli import main
from yubival.data import DataError, load_market, save_market


def test_csv_roundtrip(small_market, tmp_path):
    save_market(small_market, tmp_path)
    md = load_market(tmp_path)
    assert [b.isin for b in md.bonds] == [b.isin for b in small_market.bonds]
    assert md.bonds[5] == small_market.bonds[5]
    assert len(md.trades) == len(small_market.trades)
    assert md.valuation_date == small_market.valuation_date and md.truth.keys() == small_market.truth.keys()


def _corrupt(tmp_path, fname, fn):
    p = tmp_path / fname
    rows = list(csv.reader(p.open(encoding="utf-8")))
    rows = fn(rows)
    with p.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


@pytest.mark.parametrize("fname,fn,msg", [
    ("bonds.csv", lambda r: [r[0][1:]] + [x[1:] for x in r[1:]], "missing columns"),
    ("bonds.csv", lambda r: r + [r[1]], "duplicate isin"),
    ("bonds.csv", lambda r: [r[0], r[1][:5] + ["2026-13-45"] + r[1][6:]] + r[2:], "bad date"),
    ("bonds.csv", lambda r: [r[0], r[1][:3] + ["XYZ"] + r[1][4:]] + r[2:], "rating"),
    ("trades.csv", lambda r: [r[0], [r[1][0], "NOPE", r[1][2], r[1][3]]] + r[2:], "unknown isin"),
    ("trades.csv", lambda r: [r[0], r[1][:2] + ["-3"] + r[1][3:]] + r[2:], "non-positive"),
    ("trades.csv", lambda r: [r[0], r[1][:2] + ["nan"] + r[1][3:]] + r[2:], "non-finite"),
])
def test_schema_violations_rejected(small_market, tmp_path, fname, fn, msg):
    save_market(small_market, tmp_path)
    _corrupt(tmp_path, fname, fn)
    with pytest.raises(DataError, match=msg):
        load_market(tmp_path)


def test_cli_value_end_to_end(small_market, tmp_path, capsys):
    save_market(small_market, tmp_path / "snap")
    out = tmp_path / "vals.csv"
    assert main(["value", "--data", str(tmp_path / "snap"), "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == len(small_market.bonds) and "price_lo" in rows[0]


def test_cli_bad_input_exit_code(tmp_path):
    assert main(["value", "--data", str(tmp_path / "missing")]) == 1
