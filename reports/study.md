# Multi-seed coverage study (seeds 1-10, nominal 90%)

Coverage is pooled over seeds; the snapshot-level spread shows how much one snapshot can deviate (errors within a snapshot share the market-level draw, so bonds are not independent).

| scenario | class | bonds | pooled coverage | min..max per seed | MAE model bp | MAE matrix bp | width bp |
|---|---|---:|---:|---|---:|---:|---:|
| base | OWN | 10054 | 91.4% | 86..95% | 4.1 | 27.4 | 18.4 |
| base | ISSUER | 1364 | 90.5% | 87..95% | 6.0 | 31.9 | 25.2 |
| base | NONE | 674 | 91.2% | 78..100% | 23.8 | 32.1 | 110.0 |
| base | ALL | 12092 | 91.3% | 87..94% | 5.4 | 28.2 | 24.3 |
| sparse | OWN | 6760 | 89.5% | 74..98% | 5.5 | 27.4 | 24.1 |
| sparse | ISSUER | 4552 | 89.5% | 69..98% | 7.1 | 31.4 | 31.4 |
| sparse | NONE | 780 | 87.2% | 71..100% | 26.0 | 33.9 | 110.8 |
| sparse | ALL | 12092 | 89.4% | 73..97% | 7.5 | 29.3 | 32.5 |
| spread_shock | OWN | 10054 | 89.9% | 78..95% | 4.6 | 35.6 | 19.8 |
| spread_shock | ISSUER | 1364 | 94.6% | 90..99% | 6.2 | 44.1 | 31.4 |
| spread_shock | NONE | 674 | 90.5% | 75..100% | 23.9 | 41.5 | 112.8 |
| spread_shock | ALL | 12092 | 90.4% | 80..93% | 5.8 | 36.9 | 26.3 |
| rate_shock | OWN | 10054 | 91.4% | 86..95% | 4.1 | 27.4 | 18.4 |
| rate_shock | ISSUER | 1364 | 90.5% | 87..95% | 6.0 | 31.9 | 25.2 |
| rate_shock | NONE | 674 | 91.2% | 78..100% | 23.8 | 32.1 | 110.0 |
| rate_shock | ALL | 12092 | 91.3% | 87..94% | 5.4 | 28.2 | 24.3 |
| fat_finger | OWN | 10040 | 89.0% | 78..95% | 4.9 | 27.4 | 20.3 |
| fat_finger | ISSUER | 1378 | 88.2% | 78..94% | 6.3 | 31.8 | 25.4 |
| fat_finger | NONE | 674 | 90.8% | 76..100% | 23.8 | 32.2 | 108.9 |
| fat_finger | ALL | 12092 | 89.1% | 78..94% | 6.1 | 28.2 | 25.9 |
| dark_issuers | OWN | 7740 | 88.5% | 82..95% | 4.2 | 26.7 | 17.3 |
| dark_issuers | ISSUER | 1095 | 88.5% | 81..93% | 5.9 | 32.5 | 23.9 |
| dark_issuers | NONE | 3257 | 90.9% | 83..97% | 26.9 | 32.5 | 112.9 |
| dark_issuers | ALL | 12092 | 89.1% | 84..93% | 10.4 | 28.8 | 43.6 |
| noisy | OWN | 10054 | 90.2% | 82..97% | 5.6 | 27.8 | 25.6 |
| noisy | ISSUER | 1364 | 90.7% | 84..96% | 6.9 | 32.3 | 29.8 |
| noisy | NONE | 674 | 89.9% | 73..100% | 23.8 | 32.5 | 108.0 |
| noisy | ALL | 12092 | 90.3% | 83..97% | 6.7 | 28.5 | 30.7 |
