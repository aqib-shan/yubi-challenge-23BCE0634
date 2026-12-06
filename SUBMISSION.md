**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Karthikeyan Kakkuchiraputhenpurayil Sushimon
**Institution & Roll Identifier:** VIT Vellore | 23BCE2159
**GitHub Repository Link:** https://github.com/KarthikeyanKS00747/yubi-challenge-23BCE2159
**Target Commit Hash:** ad9c2ec3f528af068cdd0293959ee87c76ae46e2

### 1. Problem Definition
Most Indian corporate bonds rarely or never trade, yet need a fair value today **and an honest range**: "90%" must contain the truth 90% of the time.

### 2. Solution Approach with Use Case
1. Load bonds, prints and G-sec quotes (validated CSV, no look-ahead).
2. Get clean price, 90% fair-value and next-print bands, and information class (own / issuer / no prints) per bond; `quote()` prices new bonds in <1 ms.

Trade-offs: **Z-spread space** removes rate moves exactly. Closed-form Gaussian models (not MCMC) are deterministic and fast; conformal calibration restores flexibility.

### 3. User Interface
CLI (`demo`, `value`, `study`, `bench`, `realdata`), CSVs, and `reports/index.html`: charts, real-data results, bond explorer.

### 4. System Architecture & Technical Approach
- **Curve:** daily Nelson-Siegel-Svensson, analytic Jacobian; exact day counts, stubs, end-of-month.
- **Market dynamics:** random-walk factors (parallel, Duration-Times-Spread, rating tilt), bond effects profiled out; REML variances, recent-regime multiplier.
- **Per bond:** Kalman filter; noise σ(size), t-tails.
- **Cross-section:** hierarchical REML (rating P-spline, tenor, liquidity, sector). Exact BLUP/MSPE via Sherman-Morrison, O(np²).
- **Fair-value band:** cross-fitted Mondrian conformal per information class, hiding data as it is missing in reality (last print / bond / issuer); print noise deconvolved (κ ≥ 1).
- **Next-print band:** rolling origin. Refit as of each of the last 5 days and predict that day's actual prints, so the scores include real market moves; strata by print age. The same validation selects the factor set.
- **Primitives:** NumPy cash-flow matrices (bonds × dates) for vectorised pricing; Cholesky solves. The workload is many small dense solves, so parallel processes beat threaded BLAS.

### 5. Invariants, Concurrency & Edge Conditions
74 automated tests:
- Parity: REML/BLUP vs dense algebra (1e-9), pricing vs scalar (1e-10); property tests (round trip, monotonicity).
- price_lo ≤ price ≤ price_hi; determinism; trade-order invariance.
- +100bp G-sec shock changes no spread (<0.5bp).
- No look-ahead (also on real data); matured bonds flagged.
- Unseen rating/sector/issuer: finite, wider bands.
- Fat-fingers screened; bad schemas rejected.

### 6. Empirical Benchmarks
Simulator truth (dynamics differ from the model's). 10 seeds × 7 scenarios (~12k bonds each), 90% target:

| scenario | coverage | MAE model | MAE matrix |
|---|---:|---:|---:|
| base | 91.3% | 5.4bp | 28.2bp |
| sparse (0.3× trading) | 89.4% | 7.5 | 29.3 |
| spread shock +60bp | 90.4% | 5.8 | 36.9 |
| rate shock +100bp | 91.3% | 5.4 | 28.2 |
| fat-finger 2% | 89.1% | 6.1 | 28.2 |
| 25% dark issuers | 89.1% | 10.4 | 28.8 |
| 2× noise | 90.3% | 6.7 | 28.5 |

**Real data** (public NSE files, Sep–Dec 2026): over 10 days the model sees only earlier prints and predicts 1,698 actual prints.
- Error: 26.4bp, vs 29.7 for last print and 120 for matrix pricing (issuer-only: 82 vs 109).
- Next-print coverage: 89.2%, median band 101bp. By print age: 89.5% (≤2 days), 90.1% (3–9), 89.1% (10+).

Environment: i9-14900HX, Docker 29.5.3, Python 3.12.8, one BLAS thread/process; synthetic market 1.2k bonds, 4.7k prints, 80 days.

Performance: pricing 890k bonds/s (109× scalar); 224k Z-spread solves/s; full fit with selection 5.0s; quote p99 0.73ms; 3× data, 2.9× time; full run 56s.

### 7. Trade-Off Analysis & Scalability Limits
- Rolling origin costs 10 extra fits but calibrates end to end. In-sample REML preferred DTS on real data, yet next-day error was 6.5% higher and bands 3× wider.
- Each day's market move is one shared draw, so single-day coverage swings (real 70–96%; per seed 73–97%).
- Memory vs speed: dense factor covariance, O((kD)²), is exact and fast at this scale.
- NSE has no ratings; its thin G-sec slice has off-market prints, so the curve uses 20-day median yields.

At 10× scale the factor covariance and refits dominate. Remedy: Kalman smoothing (O(D)), parallel folds, nightly refits with `quote()` served from cache.

### 8. AI Assistance Audit Log
Tool: Claude Opus 5.5 in Claude Code (design and code); no other AI tools. Claims were validated against simulator truth or real prints. AI flaws found and fixed:
1. **Double counting** of prints in issuer and bond posteriors (67–83% coverage). Fixed with exact block BLUP and a parity test.
2. **κ instability:** κ < 1 gave 42% coverage under dark-issuer stress. Fixed with quadrature and κ ≥ 1.
3. **Trade-order dependence**, caught by an invariance test. Fixed by canonical sorting.
4. **Wrong real-data diagnosis.** The AI blamed over-wide bands on print age, then the regime multiplier; both fixes failed when tested. Decomposing the band exposed collinear parallel/DTS factors. Fixed by rolling-origin selection.
