# yubival — Illiquid Bond Valuation & Calibrated Uncertainty

**Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

`yubival` produces a fair clean price alongside a calibrated 90% confidence band for every bond—including instruments with zero trading history. Across 10 random seeds × 7 stress scenarios, overall coverage holds at **89–91%** per scenario with pricing errors **4–7× lower than matrix pricing**. In a walk-forward backtest on **real NSE prints** (Sep–Dec 2026), 89.2% of next-day prints fall within the 90% band, cutting error by 11% versus last-print pricing and 4.5× versus matrix pricing. Full methodology is in [SUBMISSION.md](SUBMISSION.md) and generated outputs are in [reports/](reports/).

## Quickstart

```bash
make run                      # = docker build -t yubival:1.0.0 . && docker run --rm yubival:1.0.0
```

This builds the pinned Docker image and executes all 7 stress scenarios—simulating the market, exporting and reloading CSV snapshots, valuing every bond, and scoring against ground truth. It then replays the committed NSE dataset for the real-world walk-forward backtest and outputs `reports/report.md`, `reports/realdata.md`, and `reports/index.html`. Runtime is ~60 seconds after the image is built.

If `make` isn't installed, execute the two Docker commands directly. To run locally without Docker, use `uv sync --frozen --extra test && uv run python -m yubival demo`.

| Command | Description |
|---|---|
| `make test` | Runs all 74 tests inside the container (unit, parity, property, invariant, statistical, real-data) |
| `make study` | Runs the 10-seed × 7-scenario coverage study and writes to `reports/study.md` |
| `make bench` | Benchmarks pricing/solver throughput, full fit time, p50/p99 quote latency, and 1× vs. 3× scaling |
| `docker run --rm yubival:1.0.0 realdata` | Runs only the NSE walk-forward backtest and writes `reports/realdata.md` |
| `docker run --rm -v $PWD/data:/app/data yubival:1.0.0 value --data data/sample --out data/vals.csv` | Runs valuation on a custom data snapshot |

To persist generated reports locally, mount the directory: `docker run --rm -v $PWD/reports:/app/reports yubival:1.0.0`.

**Interactive Report:** Open `reports/index.html` in any web browser. It is a standalone, offline-ready file with light/dark mode support, featuring scenario coverage charts, matrix-pricing error comparisons, calibration curves, and a searchable bond explorer plotting each bond's 90% band against simulated ground truth.

## Walk-Forward Backtest on NSE Data

Public NSE debt-market data (1 Sep – 4 Dec 2026) is committed under `data/nse/raw/` for offline reproducibility. You can pull fresh data via `python scripts/fetch_nse.py --start … --end …`. The dataset includes:
- Daily corporate-bond bhavcopy files
- Daily G-sec settlement reports
- The latest CBM security master (term sheets)

`src/yubival/nse.py` transforms these files into engine inputs and executes a **walk-forward evaluation**. For each of the final 10 trading days, the engine trains strictly on prior prints plus that day's public G-sec curve, then scores against actual prints occurring that day on two metrics:
- 90% next-print band coverage
- Pricing error compared to last-print and matrix-pricing baselines

| Slice | Prints | Coverage | MAE (Model) | MAE (Last Print) | MAE (Matrix) |
|---|---:|---:|---:|---:|---:|
| all | 1,698 | 89.2% | 26.4bp | 29.7 | 120.0 |
| own print 1–2 days old | 1,180 | 89.5% | 18.8 | 19.6 | |
| own print 3–9 days old | 262 | 90.1% | 26.0 | 33.1 | |
| own print 10+ days old | 174 | 89.1% | 45.2 | 49.0 | |
| issuer only | 75 | 86.7% | 82.2 | 109.4 | 109.4 |

Median 90% band width is 101 bp.

**Key Observations & Limitations:**
- **Rolling-origin calibration:** Next-print bands are calibrated under live-use conditions. Refitting as of each of the last 5 days to predict that day's prints captures true market moves invisible to in-sample hold-outs. Stratifying by last-print age keeps coverage near 90% across all buckets.
- **Prediction-driven factor selection:** Rolling-origin errors also govern factor selection. On NSE data, in-sample REML over-favored the Duration-Times-Spread (DTS) factor due to collinearity with the parallel factor absorbing bond-specific drift—worsening next-day error by 6.5% and tripling band widths. Synthetic scenarios retain the full model; reduced factor sets are selected only when yielding a ≥ 2% improvement.
- **Robust G-sec curve pooling:** Because NSE's daily G-sec slice is sparse (~8 bonds/day) and prone to off-market prints (up to 80 bp swings day-to-day), each bond's quote uses its 20-trading-day median yield carried to the valuation date. This drops common daily corporate-spread jitter from 31 bp to 5.5 bp.
- **Missing ratings & issue sizes:** NSE omits both fields, so bonds receive a uniform placeholder rating and the rating-tilt factor automatically disables itself.
- **Daily variance:** Single-day coverage still fluctuates (70–96%) since a day's macro move is a shared draw across all prints.

## System Architecture & Pipeline

```
 CSV snapshot ──► data.load_market  (schema validation, look-ahead guard, canonical order)
                      │
                      ▼
 1 curve.fit_nss            NSS risk-free curve per market day (warm-started, analytic Jacobian)
 2 pricing                  Convert prints → Z-spread over daily curve (exact rate removal)
                      │
                      ▼  engine.select_factors  (rolling origin: refit over last 5 days,
                         score next-day prints; pick best factor set & calibrate next-print band)
                      │
                      ▼  engine.fit_core  (2-pass fit with robust outlier re-screening)
 3 statespace.fit_factors   3 random-walk market factors (parallel + DTS + rating tilt);
                            bond effects profiled out; REML variances (+ recent-regime vol);
                            rolls stale prints forward to valuation date
 4 noise                    Print-noise σ(size), Student-t tail, idiosyncratic drift
 5 statespace.bond_filter   Per-bond Kalman filter across rolled prints
 6 hierarchy                REML mixed model: rating P-spline, tenor, liquidity, sector,
                            issuer effect (rating-dependent variance), bond effect;
                            exact BLUP + MSPE for traded / issuer-only / unseen issuers
                      │
                      ▼  engine.calibrate
 7 conformal                Cross-fitted Mondrian conformal by info class
                            (hide last print | whole bond | whole issuer),
                            quadrature print-noise deconvolution, κ ≥ 1
 8 engine.assemble          Fair-value band (conformal ⊕ common roll error) + next-print band
                            (rolling-origin conformal by print age) → price band via monotone
                            price(spread) map → valuations CSV
```

| Module(s) | Role |
|---|---|
| `conventions.py`, `bond.py` | Day-count conventions (ACT/365F, ACT/360, 30/360 bond basis, ACT/ACT-ICMA), coupon schedules, stubs, EOM rules, accrued interest |
| `curve.py`, `pricing.py` | NSS curve fitting; vectorized bond pricing, duration, and bracketed Newton Z-spread solver |
| `statespace.py`, `noise.py` | Factor state-space model, per-bond Kalman filter, noise/tail/drift estimation |
| `features.py`, `hierarchy.py` | Design matrix with priors; Sherman–Morrison REML and BLUP solver |
| `conformal.py` | Finite-sample conformal quantiles, Mondrian calibration, noise deconvolution |
| `engine.py` | Pipeline orchestration, batch `value()`, and online `quote()` |
| `simulator.py`, `evaluate.py`, `baseline.py`, `benchmark.py`, `cli.py` | Simulation, baselines, benchmarking, and CLI harness |
| `nse.py`, `html_report.py` | NSE data ingestion, walk-forward backtester, and self-contained HTML report builder |

## Input & Output Schema

All input files must be CSVs with a header row (see `data/sample/` for a complete example):

| File | Required Columns |
|---|---|
| `bonds.csv` | `isin`, `issuer_id`, `sector`, `rating`, `coupon_pct`, `issue_date`, `maturity_date`, `frequency` (0/1/2/4/12), `day_count`, `issue_size_cr` |
| `trades.csv` | `trade_date`, `isin`, `clean_price` (optional: `face_value_cr`) |
| `gsec_quotes.csv` | `quote_date`, `isin`, `coupon_pct`, `issue_date`, `maturity_date`, `frequency`, `day_count`, `clean_price` |
| `truth.csv` *(optional)* | `isin`, `true_spread_bp`, `true_clean_price` (scoring only) |

The valuation output contains one row per bond with: `spread_bp`, fair-value band (`spread_lo/hi_bp`), next-print band (`print_spread_lo/hi_bp`), `clean_price`, `price_lo/hi`, `accrued`, `yield_cc_pct`, `spread_duration`, `info_class`, `n_prints`, `last_print_age_bd`, and `status` (`OK`, `MATURED`, or `INSUFFICIENT_CALIBRATION`).

## Determinism & Environment

- **Pinned stack:** Python 3.12 with a digest-pinned base image and hash-pinned dependencies (`requirements.lock`, exported from `uv.lock`) using binary-only installs.
- **Reproducible runs:** All RNGs are seeded. Output is strictly deterministic and invariant to input row order (both covered by automated tests).
- **Concurrency:** Single-threaded BLAS per worker; scenarios execute across parallel processes.

## Test Suite (`tests/`)

| Test File | Coverage |
|---|---|
| `test_conventions.py`, `test_bond.py` | ISDA 30/360 edge cases, ICMA stubs, EOM rules, accrual boundaries, invalid term sheets |
| `test_pricing.py` | Closed-form checks; vectorized vs. scalar parity (`1e-10`); round-trip & monotonicity properties; numerical duration derivative; unattainable price → `NaN` |
| `test_curve.py` | NSS recovery (< 0.5 bp) and determinism |
| `test_hierarchy.py` | Fast REML / BLUP / MSPE parity against dense linear algebra (`1e-9`) |
| `test_statespace.py` | Factor recovery, posterior-variance calibration, scalar Kalman filter parity |
| `test_noise_conformal.py` | Noise/tail recovery, finite-sample conformal coverage, κ recovery and κ ≥ 1 |
| `test_engine_invariants.py` | Band & information ordering, determinism, row-order invariance, rate-shock neutrality, fat-finger screening, unseen/matured/sparse inputs, no look-ahead |
| `test_data_cli.py`, `test_statistical.py` | Schema validation, end-to-end CLI, out-of-sample seed coverage, monotone calibration curve |
| `test_nse.py` | NSE parsing (term sheets, GOI descriptors), look-ahead guards, curve pooling jitter reduction, single-rating guard, end-to-end single-day run |
| `test_rolling_origin.py` | As-of-day truncation without look-ahead, disabled-factor parity, rolling-origin print-band calibration, age-strata fallback |