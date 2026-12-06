### 48-hour October–November 2026 holdout

All labeled hours are used for the paired LightGBM comparison. The naive baselines use the hours for which their lagged observations exist. The [common-hours table](reports/metrics_common_hours.csv) compares all four on the same rows.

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

The original high-fire cutoff was 10,121 MW summed across detections, the 75% quantile of complete 2022–2024 UTC days. It flagged 0 labeled 2026 issue days. The supplementary high-fire comparison instead uses the top quartile of complete fire days within the 2026 season (2,135 MW). An issue day qualifies if its preceding UTC day meets that cutoff. This evaluation-only label uses FIRMS detections, and the 2026 threshold was never used to select, fit or calibrate a model. There are 14 such issue days with labels.

#### Interval calibration

The first part of 2025 selected LightGBM settings and the parcel feature family. The final 24 days of the season were held aside for calibration (2025-11-06T18:30:00+00:00 UTC cutoff). Tuning labels end before the cutoff and calibration issues start at the cutoff. Day-block conformal calibration treats each target UTC day as one unit. Each day's score is the padding needed for 80% within-day coverage. The finite-sample 80th percentile of those daily scores sets the margin within each lead group. Row-pooled calibration was also checked and gave zero padding because its raw late-2025 coverage already exceeded 80%. The block method addresses dependence within a day and targets reliability across days. Coverage can shift across seasons and when live forecast weather replaces reanalysis.

| subset | method | coverage | mean_width | below | above |
| --- | --- | --- | --- | --- | --- |
| all | raw | 73.4% | 139.08 | 16.8% | 9.7% |
| all | calibrated | 89.5% | 182.62 | 5.6% | 4.9% |
| high_fire | raw | 78.6% | 183.77 | 8.0% | 13.4% |
| high_fire | calibrated | 88.5% | 227.76 | 3.2% | 8.2% |

[Original parcel diagnosis and sensitivity results](reports/diagnosis.md) · [2025 model comparison](reports/tuning_2025.csv) · [2026 interval metrics](reports/interval_metrics.csv)
