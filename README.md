# yubival: illiquid bond valuation with calibrated uncertainty

**Problem 2: Illiquid Asset Valuation & Uncertainty Calibration.**

For every bond, including bonds that have never traded, `yubival` outputs a fair clean price and a 90% band. The band is calibrated, so it contains the true value about 90% of the time. Coverage was tested on 10 seeds × 7 stress scenarios: overall coverage is **89–91%** in every scenario, and pricing error is **4–7× smaller than matrix pricing**. On **real NSE prints** (Sep–Dec 2026, walk-forward), 89.2% of next-day prints land inside the 90% band, and the error is 11% lower than last-print pricing and 4.5× lower than matrix pricing. See [SUBMISSION.md](SUBMISSION.md) for the write-up and [reports/](reports/) for the results.

## One-command run

```bash
make run                      # = docker build -t yubival:1.0.0 . && docker run --rm yubival:1.0.0
```

The run builds the pinned image, then works through 7 stress scenarios. For each one it simulates the market, writes CSVs, reads them back, values every bond, and scores the result against ground truth. It then replays the committed NSE files for a walk-forward backtest on real prints, and writes `reports/report.md`, `reports/realdata.md` and `reports/index.html`. The run takes about 60 s once the image is built.

If `make` is not available, run the two Docker commands shown in the comment. Without Docker, use `uv sync --frozen --extra test && uv run python -m yubival demo`.

| command | what it does |
|---|---|
| `make test` | run the 74 tests inside the image (unit, parity, property, invariant, statistical, real data) |
| `make study` | multi-seed coverage study (10 seeds × 7 scenarios), written to `reports/study.md` |
| `make bench` | pricing/solver throughput, end-to-end fit, quote latency p50/p99, 1×-vs-3× scaling |
| `docker run --rm yubival:1.0.0 realdata` | only the real-data walk-forward backtest, written to `reports/realdata.md` |
| `docker run --rm -v $PWD/data:/app/data yubival:1.0.0 value --data data/sample --out data/vals.csv` | value your own snapshot |

To keep the outputs, mount `reports/`: `docker run --rm -v $PWD/reports:/app/reports yubival:1.0.0`.

**Visual report:** open `reports/index.html` in any browser. It is a single self-contained file that works offline and has a light/dark theme. It shows coverage by scenario, error against matrix pricing, the calibration curve, and a searchable bond explorer. The explorer draws each bond's 90% band next to the simulated true value.

## Real market data (NSE)

`data/nse/raw/` holds public NSE debt-market files for 1 Sep – 4 Dec 2026, committed so the backtest runs offline and reproducibly. To refresh them, run `python scripts/fetch_nse.py --start … --end …`. The files are:
- the daily corporate-bond bhavcopy;
- the daily G-sec settlement reports;
- the latest CBM security master (term sheets).

`src/yubival/nse.py` converts them to the engine's inputs and runs a **walk-forward test**. On each of the last 10 trading days, the model sees only prints from earlier days, plus that day's public G-sec curve. The prints that actually happen that day are then scored. Two things are measured:
- coverage of the 90% next-print band;
- error against the last-print and matrix-pricing baselines.

| | prints | coverage | MAE model | MAE last print | MAE matrix |
|---|---:|---:|---:|---:|---:|
| all | 1,698 | 89.2% | 26.4bp | 29.7 | 120.0 |
| own print 1–2 days old | 1,180 | 89.5% | 18.8 | 19.6 | |
| own print 3–9 days old | 262 | 90.1% | 26.0 | 33.1 | |
| own print 10+ days old | 174 | 89.1% | 45.2 | 49.0 | |
| issuer only | 75 | 86.7% | 82.2 | 109.4 | 109.4 |

The median 90% band is 101 bp wide.

Findings and limitations:
- **Calibrated by rolling origin.** The next-print band is calibrated the way it is used. The model is refitted as of each of the last 5 days and predicts that day's actual prints, so the scores include real market moves, which the in-sample hold-out cannot see. The scores are split by the age of the bond's last print, and coverage is now about 90% at every age.
- **Factor selection by prediction, not likelihood.** The same rolling-origin errors choose the factor set. On NSE data, in-sample REML strongly preferred the Duration-Times-Spread factor, because the near-collinear parallel and DTS factors soaked up bond-specific drift. Next-day error was 6.5% worse with it, and bands were 3× wider. On the synthetic scenarios the full model is kept. A smaller factor set is chosen only for a ≥ 2% gain.
- **The curve needed robust pooling.** NSE's G-sec slice is thin (about 8 government bonds a day) and contains off-market prints: the same bond can print 80 bp away from its neighbouring days. Each bond's quote is therefore its median yield over 20 trading days, carried to the valuation date. This cut the common day-to-day jitter of corporate spreads from 31 bp (daily fit) to 5.5 bp.
- **No ratings or issue sizes.** NSE publishes neither, so every bond gets one placeholder rating, and the rating-tilt factor is switched off automatically in that case.
- **Single days still swing** (70–96%), because a day's market move is one draw shared by every print that day.

## Architecture and execution flow

```
 CSV snapshot ──► data.load_market  (schema validation, look-ahead guard, canonical order)
                      │
                      ▼
 1 curve.fit_nss            NSS risk-free curve per market day (warm-started, analytic Jacobian)
 2 pricing                  every print → Z-spread over that day's curve  (rates removed exactly)
                      │
                      ▼  engine.select_factors  (rolling origin: refit as of each of the last
                         5 days, predict that day's prints; keep the factor set that predicts
                         best; the same scores calibrate the next-print band)
                      │
                      ▼  engine.fit_core  (2 passes: robust re-screen of outlier prints)
 3 statespace.fit_factors   3 random-walk market factors: parallel + DTS + rating tilt;
                            bond effects profiled out; REML variances (+ recent-regime vol);
                            rolls each stale print forward to the valuation date
 4 noise                    print-noise σ(size), Student-t tail, idiosyncratic drift
 5 statespace.bond_filter   per-bond Kalman filter over its rolled prints
 6 hierarchy                REML mixed model: rating P-spline, tenor, liquidity, sector,
                            issuer effect (rating-dependent variance), bond effect;
                            exact BLUP + MSPE for traded / issuer-only / unseen issuers
                      │
                      ▼  engine.calibrate
 7 conformal                cross-fitted Mondrian conformal by information class
                            (hide the last print | the whole bond | the whole issuer),
                            print noise deconvolved by quadrature, κ ≥ 1
 8 engine.assemble          fair-value band (conformal ⊕ common roll error) and next-print band
                            (rolling-origin conformal, by print age) → price band via the
                            monotone price(spread) map → valuations CSV
```

| module | responsibility |
|---|---|
| `conventions.py`, `bond.py` | day counts (ACT/365F, ACT/360, 30/360 bond basis, ACT/ACT-ICMA), schedules, stubs, end-of-month rule, accrued interest |
| `curve.py`, `pricing.py` | NSS fit; vectorised pricing, duration and a bracketed Newton Z-spread solver |
| `statespace.py`, `noise.py` | factor model, per-bond Kalman filter, noise / tail / drift estimation |
| `features.py`, `hierarchy.py` | design matrix with priors; Sherman–Morrison REML / BLUP |
| `conformal.py` | finite-sample conformal quantile, Mondrian calibrator, deconvolution |
| `engine.py` | orchestration, `value()` and online `quote()` |
| `simulator.py`, `evaluate.py`, `baseline.py`, `benchmark.py`, `cli.py` | evaluation harness |
| `nse.py`, `html_report.py` | real-data adapter and walk-forward backtest; self-contained HTML report |

## Input data (CSV, header row required)

| file | columns |
|---|---|
| `bonds.csv` | isin, issuer_id, sector, rating, coupon_pct, issue_date, maturity_date, frequency (0/1/2/4/12), day_count, issue_size_cr |
| `trades.csv` | trade_date, isin, clean_price[, face_value_cr] |
| `gsec_quotes.csv` | quote_date, isin, coupon_pct, issue_date, maturity_date, frequency, day_count, clean_price |
| `truth.csv` (optional) | isin, true_spread_bp, true_clean_price (used only for scoring) |

`data/sample/` contains a full example snapshot. The output has one row per bond: `spread_bp`, a fair-value band `spread_lo/hi_bp`, a next-print band `print_spread_lo/hi_bp`, `clean_price`, `price_lo/hi`, `accrued`, `yield_cc_pct`, `spread_duration`, `info_class`, `n_prints`, `last_print_age_bd` and `status` (OK, MATURED or INSUFFICIENT_CALIBRATION).

## Reproducibility

- Python 3.12. The base image is pinned by digest, and every dependency is pinned by hash (`requirements.lock`, exported from `uv.lock`). Install is binary-only.
- All randomness is seeded. Valuation is deterministic and independent of input row order, and both properties are tested.
- Each process runs single-threaded BLAS; scenarios run in parallel processes.

## Tests (`tests/`)

| file | covers |
|---|---|
| `test_conventions.py`, `test_bond.py` | ISDA 30/360 cases, ICMA stubs, end-of-month rule, accrual boundaries, invalid term sheets |
| `test_pricing.py` | closed form; vectorised = scalar (1e-10); property tests for round trip and monotonicity; duration = numerical derivative; unattainable price → NaN |
| `test_curve.py` | NSS recovery < 0.5bp; determinism |
| `test_hierarchy.py` | fast REML / BLUP / MSPE = dense linear algebra (1e-9) |
| `test_statespace.py` | factor recovery; posterior-variance calibration; bond filter = scalar Kalman |
| `test_noise_conformal.py` | noise and tail recovery; conformal finite-sample rule and coverage; κ recovery and κ ≥ 1 |
| `test_engine_invariants.py` | band ordering; information ordering; determinism; order invariance; rate-shock neutrality; fat-finger screening; unseen inputs; matured bonds; sparse data; no look-ahead |
| `test_data_cli.py`, `test_statistical.py` | schema violations, CLI end to end, coverage on out-of-sample seeds, monotone calibration curve |
| `test_nse.py` | NSE parsing (term sheets, GOI descriptors), no look-ahead in real snapshots, curve pooling halves jitter, single-rating guard, one real day end to end |
| `test_rolling_origin.py` | as-of-day truncation has no look-ahead, switched-off factor = fitting without it, print band is rolling-origin calibrated, age strata fall back to parent class |
