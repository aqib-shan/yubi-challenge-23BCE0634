# Real-data walk-forward backtest (NSE CBM bhavcopy + GSEC settlement reports + CBM security master)

Window 2026-09-01 to 2026-12-02 (62 trading days). 9780 of 42721 prints have a term sheet in the NSE master. Each test day t: model sees prints before t, predicts day-t prints. Nominal 90%.

| class | prints | next-print coverage | median band bp | MAE model | MAE last print | MAE matrix |
|---|---:|---:|---:|---:|---:|---:|
| OWN | 1616 | 89.5% | 100 | 22.8 | 25.0 | 119.8 |
| ISSUER | 75 | 86.7% | 155 | 82.2 | 109.4 | 109.4 |
| NONE | 7 | 42.9% | 510 | 263.4 | 267.5 | 267.5 |
| ALL | 1698 | 89.2% | 101 | 26.4 | 29.7 | 120.0 |

Own-print bonds by age of their last print (the band is calibrated per age stratum):

| last print | prints | coverage | MAE model | MAE last print |
|---|---:|---:|---:|---:|
| 1-2 days | 1180 | 89.5% | 18.8 | 19.6 |
| 3-9 days | 262 | 90.1% | 26.0 | 33.1 |
| 10+ days | 174 | 89.1% | 45.2 | 49.0 |

| test day | bonds valued | prints scored | coverage | MAE model | MAE last print |
|---|---:|---:|---:|---:|---:|
| 2026-11-18 | 885 | 193 | 89.1% | 23.1 | 25.0 |
| 2026-11-19 | 895 | 150 | 92.0% | 25.2 | 27.5 |
| 2026-11-20 | 900 | 167 | 92.8% | 24.2 | 30.5 |
| 2026-11-23 | 903 | 155 | 86.5% | 32.4 | 38.6 |
| 2026-11-25 | 914 | 194 | 95.9% | 33.6 | 40.8 |
| 2026-11-26 | 920 | 183 | 70.5% | 39.1 | 37.4 |
| 2026-11-27 | 924 | 147 | 94.6% | 19.7 | 25.4 |
| 2026-11-30 | 928 | 166 | 92.2% | 21.1 | 23.4 |
| 2026-12-01 | 941 | 165 | 87.9% | 24.0 | 24.7 |
| 2026-12-02 | 945 | 178 | 92.1% | 20.1 | 22.3 |

Limitations: NSE publishes no ratings (one placeholder rating for all bonds) and no issue sizes; each test day's market move is one shared draw, so single-day coverage swings around the average.
