# Smoke parcel diagnosis

Descriptive diagnostics use the original frozen model and 30,807 labeled 48-hour rows in the early 2025 tuning window. The cutoff was 2025-11-06T18:30:00+00:00. Residual is observed PM2.5 minus the original model without parcels. Positive correlation means the fire signal tended to coincide with underprediction. Absolute SHAP values are averaged over a seeded sample, in µg/m³.

| feature | gain_pct | splits | shap_mean_abs | active_pct | pearson | spearman | active_pearson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arrival_frp_48_72h | 0.7607 | 86 | 0.7247 | 16.6943 | 0.0362 | 0.1044 | 0.0493 |
| arrival_frp_0_12h | 0.0 | 0 | 0.0 | 0.0 | nan | nan | nan |
| arrival_frp_12_24h | 0.0 | 0 | 0.0 | 0.0 | nan | nan | nan |
| arrival_frp_24_36h | 0.0 | 0 | 0.0 | 0.0 | nan | nan | nan |
| arrival_frp_36_48h | 0.0 | 0 | 0.0 | 0.2435 | -0.0037 | -0.0242 | 0.2481 |

The original parcel bins account for 0.76% of total model split gain. The strongest absolute rank correlation among the five bins was 0.104 for `arrival_frp_48_72h`. These are marginal associations with residuals after station history, weather and the lagged fire baseline. They do not identify causal smoke contributions.

## Do parcels reach the stations?

The trajectory archive has 454,005 station matches, with 80,989 to 99,790 matches per season. Each parcel counts at most once per station. The standard scenario had a positive station feature at 16.9% of 48-hour tuning rows. A station match may occur outside the narrow target window or before the cluster becomes available to the model. At a 48-hour lead, the ?3-hour target window begins 45 hours after issue. Eligible parcels were released before issue because daily clusters become available after their UTC day ends. A parcel traveling less than 45 hours therefore cannot appear in that window. Most of the 36?48 hour bin is excluded for the same reason. This timing constraint explains the three entirely inactive bins.

| station_id | name | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | R K Puram, Delhi - DPCC | 1782 | 2222 | 2090 | 1816 | 2256 |
| 50 | Punjabi Bagh, Delhi - DPCC | 2167 | 2508 | 2348 | 1966 | 2459 |
| 301 | Vikas Sadan, Gurugram - HSPCB | 1527 | 2050 | 2017 | 1951 | 2141 |
| 5509 | Anand Vihar, Delhi - DPCC | 1871 | 2050 | 2050 | 1599 | 2189 |
| 5586 | Sirifort, Delhi - CPCB | 1772 | 2187 | 2055 | 1784 | 2211 |
| 5598 | Sector - 125, Noida, UP - UPPCB | 1831 | 2040 | 2070 | 1616 | 2127 |
| 5613 | ITO, New Delhi - CPCB | 1980 | 2214 | 2114 | 1748 | 2303 |
| 5622 | NSIT Dwarka, Delhi - CPCB | 1749 | 2328 | 2172 | 2085 | 2354 |
| 5626 | DTU, New Delhi - CPCB | 2268 | 2682 | 2365 | 2039 | 2536 |
| 5630 | Shadipur, Delhi - CPCB | 2043 | 2437 | 2252 | 1926 | 2430 |
| 5650 | IGI Airport (T3), Delhi - IMD | 1747 | 2270 | 2139 | 1910 | 2251 |
| 5665 | Vasundhara, Ghaziabad - UPPCB | 1825 | 2072 | 2026 | 1564 | 2148 |
| 6358 | Mandir Marg, New Delhi - DPCC | 2018 | 2317 | 2147 | 1819 | 2349 |
| 6359 | IHBAS, Dilshad Garden,New Delhi - CPCB | 1901 | 2087 | 2045 | 1596 | 2201 |
| 6924 | Indirapuram, Ghaziabad - UPPCB | 1832 | 2072 | 1998 | 1546 | 2140 |
| 6929 | Major Dhyan Chand National Stadium, Delhi - DPCC | 1928 | 2203 | 2091 | 1733 | 2263 |
| 6931 | Dwarka-Sector 8, Delhi - DPCC | 1703 | 2211 | 2151 | 1998 | 2281 |
| 6932 | Alipur, Delhi - DPCC | 2212 | 2496 | 2259 | 1857 | 2401 |
| 6934 | Dr. Karni Singh Shooting Range, Delhi - DPCC | 1733 | 2114 | 2086 | 1740 | 2203 |
| 6936 | Arya Nagar, Bahadurgarh - HSPCB | 1769 | 2364 | 2251 | 2299 | 2592 |
| 6938 | Vivek Vihar, Delhi - DPCC | 1873 | 2064 | 2032 | 1572 | 2185 |
| 6953 | Sector-2 IMT, Manesar - HSPCB | 1459 | 1961 | 2083 | 2011 | 1883 |
| 6957 | Jawaharlal Nehru Stadium, Delhi - DPCC | 1834 | 2201 | 2108 | 1720 | 2242 |
| 6960 | Patparganj, Delhi - DPCC | 1888 | 2067 | 2060 | 1645 | 2189 |
| 6988 | Sector-116, Noida - UPPCB | 1776 | 1978 | 2032 | 1543 | 2026 |
| 7005 | Loni, Ghaziabad - UPPCB | 2022 | 2135 | 2073 | 1709 | 2276 |
| 8235 | Jahangirpuri, Delhi - DPCC | 2149 | 2501 | 2349 | 1904 | 2440 |
| 8239 | Okhla Phase-2, Delhi - DPCC | 1790 | 2131 | 2100 | 1715 | 2098 |
| 8365 | Nehru Nagar, Delhi - DPCC | 1827 | 2160 | 2091 | 1687 | 2201 |
| 8472 | Bawana, Delhi - DPCC | 2254 | 2715 | 2451 | 2137 | 2682 |
| 8475 | Sonia Vihar, Delhi - DPCC | 2024 | 2204 | 2158 | 1692 | 2291 |
| 8915 | Wazirpur, Delhi - DPCC | 2161 | 2496 | 2327 | 1923 | 2437 |
| 8917 | Ashok Vihar, Delhi - DPCC | 2092 | 2400 | 2292 | 1872 | 2394 |
| 10484 | Sri Aurobindo Marg, Delhi - DPCC | 1737 | 2203 | 2104 | 1827 | 2185 |
| 10485 | Narela, Delhi - DPCC | 2262 | 2603 | 2291 | 1930 | 2476 |
| 10486 | Mundka, Delhi - DPCC | 2152 | 2581 | 2384 | 2047 | 2521 |
| 10488 | Najafgarh, Delhi - DPCC | 1559 | 2035 | 2078 | 2124 | 2217 |
| 10820 | Sector 30, Faridabad - HSPCB | 1756 | 2181 | 2370 | 2040 | 2522 |
| 10825 | Sector-51, Gurugram - HSPCB | 1579 | 2096 | 2049 | 2010 | 2169 |
| 10831 | Rohini, Delhi - DPCC | 2263 | 2658 | 2406 | 2007 | 2527 |
| 10900 | Teri Gram, Gurugram - HSPCB | 1645 | 2152 | 2417 | 2365 | 2641 |
| 10908 | Sector 11, Faridabad - HSPCB | 2102 | 2237 | 2698 | 2453 | 2680 |
| 10920 | New Industrial Town, Faridabad - HSPCB | 2074 | 2239 | 2689 | 2464 | 2673 |

## 2025 sensitivity

Only early-2025 clusters were used. Arrival counts include modeled matches beyond a row's forecast window. Residual correlations use only qualifying as-of 48-hour feature rows. The 10 m and 100 m endpoints are effective release/transport heights in the available horizontal wind fields. The model does not simulate vertical plume rise, so this does not test release aloft above 100 m.

| scenario | radius_km | weight_10m | arrivals | stations | distinct_parcels | issue_rows_with_arrival_pct | residual_spearman | regional_residual_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standard | 15 | 0.5 | 48236 | 43 | 3218 | 16.8663 | 0.102 | 0.117 |
| 8 km | 8 | 0.5 | 25660 | 43 | 2624 | 12.5816 | 0.083 | 0.1415 |
| 25 km | 25 | 0.5 | 81684 | 43 | 4108 | 21.2582 | 0.1212 | 0.0684 |
| 10 m wind | 15 | 1.0 | 49349 | 43 | 3202 | 18.366 | 0.0699 | 0.0466 |
| 100 m wind | 15 | 0.0 | 47070 | 43 | 3200 | 10.8936 | 0.0763 | 0.1493 |
| 75% at 10 m | 15 | 0.75 | 48447 | 43 | 3179 | 17.918 | 0.0848 | 0.1183 |
| 25% at 10 m | 15 | 0.25 | 46969 | 43 | 3159 | 14.3636 | 0.0951 | 0.0982 |

Radius changes how closely the horizontal paths must pass to register. Changing the wind-level weight changes the paths themselves. The parcel archive also repeats the same daily cluster FRP at each release hour and can count the same parcel across many nearby stations. These choices make a narrow single-station FRP pulse sensitive to trajectory timing and station geometry. City-wide de-duplication and trailing exposure windows address those two issues. Travel-time decay and a mixing-height interaction test whether dilution makes the exposure a better predictor.

## Validation results and frozen holdout

The 48-hour validation MAE selected `regional_exposure` with 15 leaves versus `without_parcels` with 31 leaves for the ablation. Selection used overall MAE in the early 2025 tuning segment. The high-fire validation MAE describes the season-relative top quartile using detections only and did not select the model. The transport radius and wind blend stayed at the original setting to isolate the exposure feature changes.

| family | leaves | mae | high_fire_mae |
| --- | --- | --- | --- |
| regional_exposure | 15 | 44.7489 | 63.3364 |
| regional_exposure | 31 | 44.8137 | 61.5659 |
| regional_and_station | 31 | 44.9245 | 61.8347 |
| station_bins | 31 | 44.9443 | 62.4747 |
| without_parcels | 31 | 44.9999 | 62.757 |
| without_parcels | 15 | 45.1829 | 63.9579 |
| regional_bins | 31 | 45.1983 | 63.2055 |

The table below reports the 2026 result after the settings were frozen. The absolute historical fire cutoff flagged no 2026 issue days. The supplementary high-fire comparison uses the top quartile of 2026 fire detections, shifted to the following UTC issue day.

| Subset | Model | Hours | MAE | RMSE | R² | Severe hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| All days | LightGBM with parcels | 51184 | 47.484 | 69.618 | 0.393 | 35.8% |
| All days | LightGBM without parcels | 51184 | 47.226 | 69.884 | 0.388 | 26.6% |
| All days | Persistence | 45227 | 54.345 | 86.247 | 0.074 | 43.5% |
| All days | 24-hour seasonal naive | 43567 | 59.919 | 92.657 | -0.047 | 36.8% |
| High-fire days (season-relative) | LightGBM with parcels | 12832 | 58.187 | 79.732 | 0.363 | 35.9% |
| High-fire days (season-relative) | LightGBM without parcels | 12832 | 58.952 | 81.668 | 0.331 | 27.5% |
| High-fire days (season-relative) | Persistence | 11606 | 75.262 | 109.78 | -0.253 | 41.9% |
| High-fire days (season-relative) | 24-hour seasonal naive | 11209 | 88.53 | 124.973 | -0.563 | 33.7% |

2025 conformal margins by lead group (µg/m³): 1-24 h: 16.82, 25-47 h: 20.11, 48 h: 22.00.

| subset | method | coverage | mean_width | below | above |
| --- | --- | --- | --- | --- | --- |
| all | raw | 73.4% | 139.08 | 16.8% | 9.7% |
| all | calibrated | 89.5% | 182.62 | 5.6% | 4.9% |
| high_fire | raw | 78.6% | 183.77 | 8.0% | 13.4% |
| high_fire | calibrated | 88.5% | 227.76 | 3.2% | 8.2% |

On the season-relative high-fire subset, regional parcel features reduced MAE by 0.77 µg/m³ and RMSE by 1.94 µg/m³. Across all days they increased MAE by 0.26 µg/m³ and reduced RMSE by 0.27 µg/m³. The high-fire subset is supplementary because the absolute cutoff produced no cases. Coverage reached 89.5% overall and 88.5% on high-fire days. The intervals exceeded the 80% target and were wider by about 44 µg/m³ on average.
