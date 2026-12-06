"""Command-line interface.

  python -m yubival demo     simulate stress scenarios -> CSV -> value -> score vs truth -> report
  python -m yubival value    value a real snapshot folder (bonds/trades/gsec_quotes CSVs)
  python -m yubival study    multi-seed coverage study (statistical validation)
  python -m yubival bench    performance benchmarks
  python -m yubival realdata walk-forward backtest on real NSE prints (data/nse/raw)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one BLAS thread per process: scenarios run in parallel processes instead
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from . import __version__  # noqa: E402
from .data import DataError, load_market, save_market  # noqa: E402
from .engine import CLASSES, EngineConfig, value  # noqa: E402
from .evaluate import evaluate  # noqa: E402
from .simulator import SCENARIOS, simulate  # noqa: E402
from . import html_report  # noqa: E402

ROW_FIELDS = ("isin", "issuer_id", "rating", "sector", "status", "info_class", "calib_source", "n_prints",
              "last_print_age_bd", "spread_bp", "spread_sd_bp", "spread_lo_bp", "spread_hi_bp",
              "print_spread_lo_bp", "print_spread_hi_bp", "clean_price", "price_lo", "price_hi", "accrued",
              "dirty_price", "yield_cc_pct", "spread_duration")


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def _scenario_job(args: tuple[str, int, str, float]) -> dict:
    name, seed, out, alpha = args
    t0 = time.perf_counter()
    md = simulate(SCENARIOS[name], seed)
    folder = Path(out) / "data" / name
    save_market(md, folder)
    md2 = load_market(folder)  # exercise the same CSV path a real user takes
    val = value(md2, EngineConfig(alpha=alpha, seed=seed))
    write_rows(val.rows, Path(out) / f"valuations_{name}.csv")
    ev = evaluate(val, alpha)
    return {"scenario": name, "seed": seed, "evaluation": ev, "diagnostics": val.diagnostics,
            "timings": val.timings, "wall_s": time.perf_counter() - t0}


def _fmt(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def render_report(results: list[dict], alpha: float) -> str:
    lines = [f"# Illiquid bond valuation: scenario report (yubival {__version__})", "",
             f"Nominal coverage {int((1 - alpha) * 100)}%. Truth = simulator fair value. "
             "MAE in bp of Z-spread; widths of the fair-value interval.", ""]
    lines += ["| scenario | class | n | coverage 90% | width bp | width price | MAE model | MAE matrix | "
              "MAE last print | interval score |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        for c in (*CLASSES, "ALL"):
            g = r["evaluation"]["by_class"].get(c)
            if not g:
                continue
            k = g["calibration"]["90"]
            lines.append(f"| {r['scenario']} | {c} | {g['n']} | {_fmt(g['coverage_90'] * 100)}% | {_fmt(k['width_bp'])} | "
                         f"{k['width_price']:.2f} | {_fmt(g['model']['mae_bp'])} | {_fmt(g['matrix_pricing']['mae_bp'])} | "
                         f"{_fmt(g['last_print']['mae_bp'])} | {_fmt(k['interval_score_bp'])} |")
    lines += ["", "## Calibration curve (ALL bonds): nominal vs. empirical coverage", "",
              "| scenario | 50% | 80% | 90% | 95% |", "|---|---:|---:|---:|---:|"]
    for r in results:
        cal = r["evaluation"]["by_class"]["ALL"]["calibration"]
        lines.append(f"| {r['scenario']} | " + " | ".join(f"{cal[k]['coverage'] * 100:.1f}%" for k in ("50", "80", "90", "95")) + " |")
    lines += ["", "## Fitted market state per scenario", "",
              "| scenario | prints | screened | noise a+b/sqrt(size/100) bp | tail dof | drift bp2/day | "
              "tau issuer AAA/A/BBB- bp | tau bond bp | wall s |", "|---|---:|---:|---|---:|---:|---|---:|---:|"]
    for r in results:
        d = r["diagnostics"]
        lines.append(f"| {r['scenario']} | {d['n_prints']} | {d['n_prints_screened']} | "
                     f"{d['noise_a_bp']:.1f} + {d['noise_b_bp']:.1f} | {d['noise_tail_dof']:.1f} | "
                     f"{d['drift_bp2_per_day']:.2f} | {'/'.join(f'{v:.0f}' for v in d['tau_issuer_bp'].values())} | "
                     f"{d['tau_bond_bp']:.1f} | {r['wall_s']:.1f} |")
    return "\n".join(lines) + "\n"


def cmd_demo(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.scenarios.split(",") if a.scenarios else list(SCENARIOS)
    jobs = [(n, a.seed, str(out), a.alpha) for n in names]
    t0 = time.perf_counter()
    if a.jobs > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            results = list(ex.map(_scenario_job, jobs))
    else:
        results = [_scenario_job(j) for j in jobs]
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    report = render_report(results, a.alpha)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    if a.real_data and Path(a.real_data).is_dir():
        _realdata(Path(a.real_data), out, a.alpha, a.jobs)
    print(f"html report -> {html_report.build(out, __version__)}")
    print(f"done in {time.perf_counter() - t0:.1f}s -> {out / 'report.md'}")
    bad = [r["scenario"] for r in results if not r["evaluation"]["invariant_interval_ordered"]]
    if bad:
        print(f"INVARIANT VIOLATION (interval ordering) in {bad}", file=sys.stderr)
        return 2
    return 0


def cmd_value(a: argparse.Namespace) -> int:
    try:
        md = load_market(Path(a.data))
    except DataError as e:
        print(f"input error: {e}", file=sys.stderr)
        return 1
    val = value(md, EngineConfig(alpha=a.alpha, seed=a.seed))
    write_rows(val.rows, Path(a.out))
    print(json.dumps({"valuation_date": md.valuation_date.isoformat(), "diagnostics": val.diagnostics,
                      "timings": val.timings}, indent=2, default=float))
    if md.truth:
        ev = evaluate(val, a.alpha)
        print(json.dumps({c: {"coverage_90": g["coverage_90"], "mae_bp": g["model"]["mae_bp"]}
                          for c, g in ev["by_class"].items()}, indent=2))
    print(f"wrote {a.out}")
    return 0


def _realdata(raw: Path, out: Path, alpha: float, jobs: int, n_test: int = 10) -> dict:
    from . import nse

    res = nse.backtest(raw, n_test=n_test, alpha=alpha, jobs=jobs)
    (out / "realdata.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    text = nse.render(res)
    (out / "realdata.md").write_text(text, encoding="utf-8")
    print(text)
    return res


def cmd_realdata(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _realdata(Path(a.raw), out, a.alpha, a.jobs, a.days)
    if (out / "results.json").exists():
        html_report.build(out, __version__)
    return 0


def _study_job(args: tuple[str, int, float]) -> dict:
    name, seed, alpha = args
    md = simulate(SCENARIOS[name], seed)
    val = value(md, EngineConfig(alpha=alpha, seed=seed))
    ev = evaluate(val, alpha)
    return {"scenario": name, "seed": seed,
            "by_class": {c: {"n": g["n"], "covered": round(g["coverage_90"] * g["n"]), "mae_bp": g["model"]["mae_bp"],
                             "mae_matrix_bp": g["matrix_pricing"]["mae_bp"], "width_bp": g["calibration"]["90"]["width_bp"],
                             "cal": {k: v["coverage"] for k, v in g["calibration"].items()}}
                         for c, g in ev["by_class"].items()}}


def cmd_study(a: argparse.Namespace) -> int:
    lo, hi = (int(x) for x in a.seeds.split("-"))
    names = a.scenarios.split(",") if a.scenarios else list(SCENARIOS)
    jobs = [(n, s, a.alpha) for n in names for s in range(lo, hi + 1)]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(_study_job, jobs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    lines = [f"# Multi-seed coverage study (seeds {a.seeds}, nominal 90%)", "",
             "Coverage is pooled over seeds; the snapshot-level spread shows how much one snapshot can deviate "
             "(errors within a snapshot share the market-level draw, so bonds are not independent).", "",
             "| scenario | class | bonds | pooled coverage | min..max per seed | MAE model bp | MAE matrix bp | "
             "width bp |", "|---|---|---:|---:|---|---:|---:|---:|"]
    for n in names:
        for c in (*CLASSES, "ALL"):
            rows = [r["by_class"][c] for r in res if r["scenario"] == n and c in r["by_class"]]
            if not rows:
                continue
            N = sum(r["n"] for r in rows)
            K = sum(r["covered"] for r in rows)
            per = [r["covered"] / r["n"] for r in rows]
            w = [r["n"] for r in rows]
            lines.append(f"| {n} | {c} | {N} | {K / N * 100:.1f}% | {min(per) * 100:.0f}..{max(per) * 100:.0f}% | "
                         f"{sum(r['mae_bp'] * x for r, x in zip(rows, w)) / N:.1f} | "
                         f"{sum(r['mae_matrix_bp'] * x for r, x in zip(rows, w)) / N:.1f} | "
                         f"{sum(r['width_bp'] * x for r, x in zip(rows, w)) / N:.1f} |")
    text = "\n".join(lines) + "\n"
    (out / "study.md").write_text(text, encoding="utf-8")
    print(text)
    if (out / "results.json").exists():
        html_report.build(out, __version__)
    return 0


def cmd_bench(a: argparse.Namespace) -> int:
    from .benchmark import run

    res = run(seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=2, default=float))
    if (out / "results.json").exists():
        html_report.build(out, __version__)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yubival", description="Illiquid bond valuation with calibrated uncertainty")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="simulate scenarios, value, score against truth, write report")
    d.add_argument("--out", default="reports")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--alpha", type=float, default=0.10)
    d.add_argument("--scenarios", default="")
    d.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    d.add_argument("--real-data", default="data/nse/raw", help="NSE raw folder for the real-data backtest ('' to skip)")
    d.set_defaults(fn=cmd_demo)
    v = sub.add_parser("value", help="value a snapshot folder of CSVs")
    v.add_argument("--data", required=True)
    v.add_argument("--out", default="valuations.csv")
    v.add_argument("--alpha", type=float, default=0.10)
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(fn=cmd_value)
    s = sub.add_parser("study", help="multi-seed coverage study")
    s.add_argument("--seeds", default="1-10")
    s.add_argument("--scenarios", default="")
    s.add_argument("--alpha", type=float, default=0.10)
    s.add_argument("--out", default="reports")
    s.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    s.set_defaults(fn=cmd_study)
    b = sub.add_parser("bench", help="performance benchmarks")
    b.add_argument("--seed", type=int, default=11)
    b.add_argument("--out", default="reports")
    b.set_defaults(fn=cmd_bench)
    r = sub.add_parser("realdata", help="walk-forward backtest on real NSE prints")
    r.add_argument("--raw", default="data/nse/raw")
    r.add_argument("--days", type=int, default=10)
    r.add_argument("--alpha", type=float, default=0.10)
    r.add_argument("--out", default="reports")
    r.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    r.set_defaults(fn=cmd_realdata)
    a = p.parse_args(argv)
    if hasattr(a, "alpha") and not 0.0 < a.alpha < 1.0:
        p.error("--alpha must be in (0, 1)")
    return a.fn(a)
