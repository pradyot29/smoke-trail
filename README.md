# Smoke Trail

**[Open the live Smoke Trail dashboard](https://smoke-trail-delhi.streamlit.app/)**

Smoke Trail forecasts hourly PM2.5 at Delhi monitoring stations up to 48 hours ahead using recent pollution, weather, and modeled smoke transport from fires detected in Punjab and Haryana. The public dashboard uses precomputed data and needs no API keys. See [DEPLOY.md](DEPLOY.md) for hosting and refresh instructions.

```text
NASA FIRMS -> daily fire clusters -> hourly parcel releases --+
                                                              v
Open-Meteo -> gridded wind -> parcel advection -> Delhi arrivals
     |                                               |
     +-> local weather                               |
                                                     v
OpenAQ -> station coverage -> PM2.5 history -----> features -> LightGBM
                                                                |
                              Backtest reports <- historical ---+--- live -> Streamlit
```

## Setup

Install Python 3.11 or 3.12 and Git. From the project directory, run `python run.py setup`. The command installs pinned dependencies in `.venv`. Copy `.env.example` to `.env` and fill in these values.

| Variable | Where to get it |
| --- | --- |
| FIRMS_MAP_KEY | [NASA FIRMS Map Key](https://firms.modaps.eosdis.nasa.gov/api/map_key/) |
| OPENAQ_API_KEY | [OpenAQ account and API key](https://docs.openaq.org/using-the-api/api-key) |

Git ignores the environment file, local dependencies, datasets and trained models. Tune the region, seasons, thresholds, lags and transport in `config.yaml`.

## Run

| Command | Output |
| --- | --- |
| `python run.py download` | Cached source responses, processed fire/station/PM2.5/weather Parquet, coverage CSV |
| `python run.py build` | Cluster, arrival and training Parquet |
| `python run.py train` | Models, holdout metrics and figures |
| `python run.py live` | Latest observations, fires, arrivals and 48-hour forecast |
| `python run.py app` | Dashboard at [127.0.0.1:8501](http://127.0.0.1:8501) |
| `python run.py test` | Transport, feature-timing and category tests |

From an activated virtual environment, you can run `python -m smoketrail.live` directly. Downloading for the first time can take tens of minutes under the OpenAQ rate limit. Repeated runs use existing cache entries. New live fetches use a 30-minute cache window and preserve the last successful forecast when a source fails.

## Forecast and backtest

OpenAQ hourly averages are indexed by the time the averaging window ends, rounded up to the UTC feature grid. A station must provide at least 70% of expected hours in each training season. The approved CPCB fallback fills 2022–2024 with original hourly CPCB CAAQM observations published by the [India Air Quality Database, XKDR Forum](https://airquality.xkdr.org/). CPCB archive timestamps identify the beginning of the averaging window, so the loader advances them an hour before rounding to the UTC grid. An overlap check at R K Puram confirmed the alignment with OpenAQ. Validation and holdout use OpenAQ observations. Station matches and distances are saved in `reports/cpcb_station_matches.csv`. The fallback uses the provider’s public demo access for small queries and also supports an optional `XKDR_API_KEY` in `.env`. Set `cpcb_fallback: false` for OpenAQ-only acquisition. Multiple PM2.5 sensors at the same station are averaged by hour. The severe-event hit rate is the share of observed severe hours correctly flagged. The separate crossing hit rate measures transitions from at or below 250 ?g/m? at issue time to above 250 ?g/m? at the forecast hour. Event counts and accuracy accompany both rates. At 48 hours the seasonal naive baseline uses the same clock hour from the day before issue. Missing observations stay missing, and each metric includes its sample size. The common-hours CSV scores all four methods on the same observations.

The model trains on 2022–2024, selects settings on early 2025, calibrates on late 2025, and scores the frozen model on 2026. Each training issue uses its 48-hour target plus a seeded sample of shorter leads. The 10th and 90th conditional quantile models provide forecast bounds. The ablation retains pollution, weather and the lagged alignment baseline. It trains and validates without any parcel-derived features. Regional exposures count each parcel once at its first monitored arrival. Candidate features include travel bins, cumulative load over 24, 48 and 72 hours, exponential decay with a 24-hour half-life, and decayed load divided by boundary-layer height. Live transport requests seven days of history for the trailing exposure windows and shows detections from the last 72 hours on the map.

**Historical weather assumption.** Training, validation, holdout scoring and Replay use observed future reanalysis weather as a proxy for the forecast weather that would have been available at issue time. The modeled paths use that same reanalysis proxy. Live mode uses forecast wind, which is noisier. Historical scores may therefore overstate live accuracy. Pollution inputs must predate or coincide with the issue time. Full-day UTC fire clusters only become eligible after that day ends, so later fire detections cannot change an earlier issue's feature values.

Run `python run.py train` to generate [the results table](reports/results.md), [station-level metrics](reports/metrics.csv), [forecast scatter](reports/predicted_vs_actual.html), [lead-time errors](reports/error_by_lead_time.html), and [SHAP contributions](reports/shap_summary.html).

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

Regional parcel features reduced high-fire MAE by 0.77 µg/m³ and RMSE by 1.94 µg/m³. Across all days they increased MAE by 0.26 µg/m³ while reducing RMSE by 0.27 µg/m³. This supports a high-fire benefit on this holdout, with mixed results overall.

#### Interval calibration

The first part of 2025 selected LightGBM settings and the parcel feature family. The final 24 days of the season were held aside for calibration (2025-11-06T18:30:00+00:00 UTC cutoff). Tuning labels end before the cutoff and calibration issues start at the cutoff. Day-block conformal calibration treats each target UTC day as one unit. Each day's score is the padding needed for 80% within-day coverage. The finite-sample 80th percentile of those daily scores sets the margin within each lead group. Row-pooled calibration was also checked and gave zero padding because its raw late-2025 coverage already exceeded 80%. The block method addresses dependence within a day and targets reliability across days. Coverage can shift across seasons and when live forecast weather replaces reanalysis.

| subset | method | coverage | mean_width | below | above |
| --- | --- | --- | --- | --- | --- |
| all | raw | 73.4% | 139.08 | 16.8% | 9.7% |
| all | calibrated | 89.5% | 182.62 | 5.6% | 4.9% |
| high_fire | raw | 78.6% | 183.77 | 8.0% | 13.4% |
| high_fire | calibrated | 88.5% | 227.76 | 3.2% | 8.2% |

[Original parcel diagnosis and sensitivity results](reports/diagnosis.md) · [2025 model comparison](reports/tuning_2025.csv) · [2026 interval metrics](reports/interval_metrics.csv)

## Limitations

- Delhi also has major local sources, and the rectangular fire search region includes thermal detections from sources other than crop burning. Wind paths suggest possible transport and cannot measure how much of Delhi PM2.5 came from individual fires.
- Satellite coverage varies with overpasses, cloud and product availability. The live model currently waits for the UTC detection day to finish before using that day's cluster arrivals.
- The two-height trajectory uses a coarse grid, omits vertical mixing and deposition, and reports interpolated crossings only to hourly precision.
- Sparse sensors and late reports limit scoring and live forecasts. Sensor clocks and provider reporting lag can vary.
- Hourly category labels apply CPCB PM2.5 concentration breakpoints for communication. The official AQI uses 24-hour PM2.5 and other pollutants. The model's severe event threshold is an hourly PM2.5 concentration above 250 µg/m³.
- Training and retrospective replay cover October and November. Forecasts outside those months extrapolate from seasonal training data.

## Next steps

Use archived forecast vintages to measure the live skill gap, test precipitation scavenging and boundary-layer mixing in the transport model, and measure uncertainty calibration by station and season. If OpenAQ coverage is inadequate, check whether CPCB can supply the missing station histories.

## Data sources

Data sources are [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/), [OpenAQ](https://openaq.org/), and [Open-Meteo](https://open-meteo.com/). AQI reference is [CPCB National Air Quality Index](https://cpcb.nic.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvQWJvdXRfQVFJLnBkZg%3D%3D).

## Explore Smoke Trail

Open the live dashboard for the next 48 hours of modeled air quality and smoke arrivals. Use Replay to compare forecasts with observations during October and November smoke events. These forecasts are experimental. Use CPCB for official air-quality readings. [Live dashboard](https://smoke-trail-delhi.streamlit.app/)
