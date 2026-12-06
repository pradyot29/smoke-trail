import argparse
import json
import os
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm

from smoketrail.calibration import apply_calibration, fit_calibration
from smoketrail.data.weather import Weather
from smoketrail.diagnose import attribution, feature_diagnostics, markdown, validation_parts
from smoketrail.exposure import SmokeExposure, parcel_column
from smoketrail.features import at_lead, prep, timeline
from smoketrail.model import EXCLUDED, chart_shap, fit, infer, load_models, matrix, naive, score
from smoketrail.settings import MODELS, REPORTS, ROOT, config, load, save, season_bounds

LABELS = {'pm25':'LightGBM with parcels','no_parcels':'LightGBM without parcels',
          'persistence':'Persistence','seasonal_naive':'24-hour seasonal naive'}
REVISION = 'regional-cqr-v1'

def complete_days(year, cfg):
    start, end = season_bounds(year, cfg)
    return pd.date_range(start.ceil('D'), end.floor('D'), inclusive='left', freq='D')

def high_fire_days(fires, cfg):
    raw = fires.groupby(fires.timestamp.dt.floor('D')).frp.sum()
    days = {year: raw.reindex(complete_days(year,cfg),fill_value=0) for year in cfg['seasons']}
    quantile = cfg['high_fire_quantile']
    historical = pd.concat([days[year] for year in cfg['train_seasons']]).quantile(quantile)
    return pd.concat(days.values()), float(historical), {year: float(series.quantile(quantile))
                                                         for year,series in days.items()}

def fire_mask(frame, daily, threshold):
    previous_day = frame.issue_time.dt.floor('D') - pd.Timedelta(days=1)
    return daily.reindex(previous_day, fill_value=0).to_numpy() >= threshold

def forecast_metrics(out, cfg):
    subsets = {'all': out, 'high_fire': out[out.high_fire]}
    scored = []
    intervals = []
    for name, group in subsets.items():
        if group.empty:
            continue
        scored.append(score(group, cfg).assign(subset=name))
        for station, rows in [('all', group), *group.groupby('station_id')]:
            for method, suffix in [('raw', '_raw'), ('calibrated', '')]:
                low, high = rows['p10'+suffix], rows['p90'+suffix]
                intervals.append(dict(subset=name, station_id=station, method=method, n=len(rows),
                                      coverage=rows.target.between(low, high).mean(),
                                      mean_width=(high-low).mean(),
                                      below=(rows.target<low).mean(), above=(rows.target>high).mean()))
    return pd.concat(scored, ignore_index=True), pd.DataFrame(intervals)

def choose(train, tune, general, station_bins, regional_bins, exposures, ids, cfg, daily, threshold, run_id):
    horizon = cfg['forecast_horizon_hours']
    valid = tune[tune.lead_hours.eq(horizon)]
    high = fire_mask(valid, daily, threshold)
    candidates = {
        'without_parcels': general,
        'station_bins': general + station_bins,
        'regional_bins': general + regional_bins,
        'regional_exposure': general + regional_bins + exposures,
        'regional_and_station': general + station_bins + regional_bins + exposures,
    }
    best = {}
    results = []
    for family, columns in candidates.items():
        for leaves in ([15,31] if family in ('without_parcels','regional_exposure') else [31]):
            tuned = dict(cfg, lightgbm={**cfg['lightgbm'],
                                       'parameters': {**cfg['lightgbm']['parameters'], 'num_leaves': leaves}})
            booster = fit(f'{run_id}_candidate_{family}_{leaves}', train, tune, columns, ids, tuned)
            predictions = np.maximum(0, booster.predict(matrix(valid, columns, ids), num_threads=4))
            mae = mean_absolute_error(valid.target, predictions)
            high_mae = mean_absolute_error(valid.target[high], predictions[high]) if high.any() else np.nan
            results.append(dict(family=family, leaves=leaves, mae=mae, high_fire_mae=high_mae))
            track = 'no_parcels' if family == 'without_parcels' else 'pm25'
            if track not in best or mae < best[track][0]:
                best[track] = (mae, family, leaves, columns, booster, tuned)
    return best, pd.DataFrame(results).sort_values('mae')

def write_notes(cfg, threshold, relative, cut, choices, calibration, metrics, intervals, test, candidates):
    all_rows = metrics[metrics.station_id.eq('all')]
    table = all_rows[['subset','model','n','mae','rmse','r_squared','severe_hit_rate']].copy()
    table['model'] = table.model.map(LABELS)
    table['subset'] = table.subset.map({'all':'All days','high_fire':'High-fire days (season-relative)'})
    table.columns = ['Subset', 'Model', 'Hours', 'MAE', 'RMSE', 'R²', 'Severe hit rate']
    table['Severe hit rate'] = table['Severe hit rate'].map('{:.1%}'.format)
    regional = intervals[intervals.station_id.eq('all')]
    interval_table = regional[['subset','method','coverage','mean_width','below','above']].copy()
    for name in ['coverage','below','above']:
        interval_table[name] = interval_table[name].map('{:.1%}'.format)
    notes = f"""### 48-hour October–November 2026 holdout

All labeled hours are used for the paired LightGBM comparison. The naive baselines use the hours for which their lagged observations exist. The [common-hours table](reports/metrics_common_hours.csv) compares all four on the same rows.

{markdown(table.round(3))}

The original high-fire cutoff was {threshold:,.0f} MW summed across detections, the {cfg['high_fire_quantile']:.0%} quantile of complete 2022–2024 UTC days. It flagged {test.loc[test.high_fire_absolute,'issue_time'].dt.floor('D').nunique()} labeled 2026 issue days. The supplementary high-fire comparison instead uses the top quartile of complete fire days within the 2026 season ({relative:,.0f} MW). An issue day qualifies if its preceding UTC day meets that cutoff. This evaluation-only label uses FIRMS detections, and the 2026 threshold was never used to select, fit or calibrate a model. There are {test.loc[test.high_fire,'issue_time'].dt.floor('D').nunique()} such issue days with labels.

#### Interval calibration

The first part of 2025 selected LightGBM settings and the parcel feature family. The final {cfg['calibration_days']} days of the season were held aside for calibration ({cut.isoformat()} UTC cutoff). Tuning labels end before the cutoff and calibration issues start at the cutoff. Day-block conformal calibration treats each target UTC day as one unit. Each day's score is the padding needed for 80% within-day coverage. The finite-sample 80th percentile of those daily scores sets the margin within each lead group. Row-pooled calibration was also checked and gave zero padding because its raw late-2025 coverage already exceeded 80%. The block method addresses dependence within a day and targets reliability across days. Coverage can shift across seasons and when live forecast weather replaces reanalysis.

{markdown(interval_table.round(2))}

[Original parcel diagnosis and sensitivity results](reports/diagnosis.md) · [2025 model comparison](reports/tuning_2025.csv) · [2026 interval metrics](reports/interval_metrics.csv)

"""
    readme = ROOT/'README.md'
    existing = readme.read_text(encoding='utf-8')
    start = existing.index('### 48-hour October')
    end = existing.index('## Limitations', start)
    readme.write_text(existing[:start]+notes+existing[end:], encoding='utf-8')
    (REPORTS/'results.md').write_text(notes, encoding='utf-8')
    diagnosis = REPORTS/'diagnosis.md'
    original = diagnosis.read_text(encoding='utf-8').split('\n## Validation results and frozen holdout')[0]
    pm = choices['pm25']
    no = choices['no_parcels']
    if 'high_fire_mae' in candidates and candidates.high_fire_mae.isna().all():
        candidates = candidates.drop(columns='high_fire_mae')
    diagnosis.write_text(original + f"""
## Validation results and frozen holdout

The 48-hour validation MAE selected `{pm[1]}` with {pm[2]} leaves versus `{no[1]}` with {no[2]} leaves for the ablation. Selection used the early 2025 tuning segment. The transport radius and wind blend stayed at the original setting to isolate the exposure feature changes.

{markdown(candidates.round(4))}

The table below reports the 2026 result after the settings were frozen. The absolute historical fire cutoff flagged no 2026 issue days. The supplementary high-fire comparison uses the top quartile of 2026 fire detections, shifted to the following UTC issue day.

{markdown(table.round(3))}

2025 conformal margins by lead group (µg/m³): {', '.join(f'{lead} h: {pad:.2f}' for lead,pad in calibration.items())}.

{markdown(interval_table.round(2))}
""", encoding='utf-8')

def train():
    cfg = config()
    if 'observed future reanalysis weather as a proxy' not in (ROOT/'README.md').read_text(encoding='utf-8'):
        raise RuntimeError('Document the historical weather assumption before training.')
    frame = load('training')
    arrivals, fires, aq = (load(name) for name in ('parcel_arrivals','fires','pm25'))
    exposure = SmokeExposure(arrivals, cfg)
    frame = pd.concat([frame, exposure.features(frame)], axis=1)
    train = frame[frame.season.isin(cfg['train_seasons'])].dropna(subset=['target'])
    tuning, calibration, cutoff = validation_parts(frame, cfg)
    columns = [name for name in frame if name not in EXCLUDED]
    general = [name for name in columns if not parcel_column(name)]
    station_bins = [name for name in columns if name.startswith('arrival_frp_')]
    regional_bins = [name for name in columns if name.startswith('regional_frp_')]
    exposures = [name for name in columns if name.startswith('smoke_')]
    ids = sorted(map(int, frame.station_id.unique()))
    daily, threshold, seasonal = high_fire_days(fires, cfg)
    run_id = f'{REVISION}-{uuid4().hex[:10]}'
    best, tuning_results = choose(train, tuning, general, station_bins, regional_bins, exposures,
                                  ids, cfg, daily, seasonal[cfg['validation_season']], run_id)
    tuning_results.to_csv(REPORTS/'tuning_2025.csv', index=False)
    models = {key: selected[4] for key, selected in best.items()}
    pm = best['pm25']
    schemas = {key: selected[3] for key, selected in best.items()}
    for label, quantile in (('p10',.10),('p90',.90)):
        schemas[label] = pm[3]
        models[label] = fit(f'{run_id}_{label}', train, tuning, pm[3], ids, pm[5], quantile)
    paths = {key: f'{run_id}_{key}.txt' for key in models}
    for key in ('pm25','no_parcels'):
        models[key].save_model(str(MODELS/paths[key]))
    metadata = {'revision': run_id, 'columns': schemas, 'stations': ids, 'files': paths,
                'parcel_family': pm[1], 'parcel_leaves': pm[2], 'ablation_leaves': best['no_parcels'][2],
                'calibration_method': 'target_day_blocks', 'calibration_cutoff': cutoff.isoformat(),
                'high_fire_threshold': threshold}
    validation_pred = infer(calibration, models, metadata)
    corrections = fit_calibration(validation_pred, calibration.target, cfg['calibration_coverage'])
    metadata['conformal_padding'] = corrections
    tuning48 = tuning[tuning.lead_hours.eq(cfg['forecast_horizon_hours'])]
    chart_shap(models['pm25'], matrix(tuning48, pm[3], ids), cfg)
    importance = attribution(models['pm25'], tuning48, pm[3], ids, cfg['random_seed'])
    importance.to_csv(REPORTS/'parcel_importance_selected.csv', index=False)
    tune_base = models['no_parcels'].predict(matrix(tuning48, schemas['no_parcels'], ids), num_threads=4)
    feature_diagnostics(tuning48, tuning48.target-tune_base, [name for name in pm[3] if parcel_column(name)]).to_csv(
        REPORTS/'parcel_residual_correlations_selected.csv', index=False)
    frozen = MODELS/f'{run_id}_manifest.json'
    frozen.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Frozen settings and calibration saved. Scoring 2026.', flush=True)

    horizon = cfg['forecast_horizon_hours']
    test = frame[frame.season.eq(cfg['test_season']) & frame.lead_hours.eq(horizon)].dropna(subset=['target'])
    predictions = naive(test, infer(test, models, metadata), aq)
    label_fire_subsets(predictions, cfg, daily, threshold, seasonal)
    metrics, intervals, levels = write_metrics(predictions, cfg)
    stations = load('stations')
    wind = Weather(load('weather'))
    _, end = season_bounds(cfg['test_season'],cfg)
    times = pd.DatetimeIndex(test.issue_time.unique()).sort_values()
    grid = prep(timeline(stations,times), aq, fires[fires.timestamp.dt.year.eq(cfg['test_season'])], wind,cfg)
    errors = []
    for lead in tqdm(sorted(set([1,6,12,24,36,horizon])), desc='Holdout lead times'):
        if lead == horizon:
            rows = predictions
        else:
            example = at_lead(grid,aq,wind,arrivals,lead,cfg,exposure)
            example = example[example.valid_time.lt(end)].dropna(subset=['target'])
            rows = infer(example,models,metadata).assign(target=example.target)
        for name in ('pm25','no_parcels'):
            errors.append(dict(lead_hours=lead, model=LABELS[name],
                               mae=mean_absolute_error(rows.target,rows[name]),
                               rmse=mean_squared_error(rows.target,rows[name])**.5,n=len(rows)))
    errors = pd.DataFrame(errors)
    errors.to_csv(REPORTS/'lead_errors.csv', index=False)
    px.line(errors,x='lead_hours',y='mae',color='model',markers=True).write_html(
        REPORTS/'error_by_lead_time.html',include_plotlyjs=True)
    write_notes(cfg,threshold,seasonal[cfg['test_season']],cutoff,best,corrections,metrics,intervals,predictions,tuning_results)
    publish(metadata,metrics,levels)

def label_fire_subsets(predictions,cfg,daily,threshold,seasonal):
    predictions['high_fire_absolute'] = fire_mask(predictions,daily,threshold)
    predictions['high_fire'] = fire_mask(predictions,daily,seasonal[cfg['test_season']])

def write_metrics(predictions,cfg):
    save(predictions,'backtest')
    metrics, intervals = forecast_metrics(predictions, cfg)
    metrics.to_csv(REPORTS/'metrics.csv', index=False)
    intervals.to_csv(REPORTS/'interval_metrics.csv', index=False)
    common, _ = forecast_metrics(predictions.dropna(subset=['persistence','seasonal_naive']), cfg)
    common.to_csv(REPORTS/'metrics_common_hours.csv', index=False)
    levels = intervals[intervals.station_id.eq('all')].copy()
    levels['subset'] = levels.subset.map({'all':'All days','high_fire':'High-fire days'})
    coverage = px.bar(levels, x='method', y='coverage', color='subset', barmode='group',
                      title='48-hour holdout interval coverage')
    coverage.add_hline(y=cfg['calibration_coverage'], line_dash='dash', annotation_text='80% target')
    coverage.update_yaxes(tickformat='.0%', range=[0,1])
    coverage.write_html(REPORTS/'interval_coverage.html', include_plotlyjs=True)
    chart = px.scatter(predictions.sample(n=min(9000,len(predictions)), random_state=cfg['random_seed']),
                       x='target', y='pm25', color='high_fire',
                       labels={'target':'Observed PM2.5','pm25':'Predicted PM2.5','high_fire':'High-fire day'})
    chart.write_html(REPORTS/'predicted_vs_actual.html', include_plotlyjs=True)
    return metrics, intervals, levels

def publish(metadata,metrics,levels):
    swap = MODELS/'manifest.tmp'
    swap.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    os.replace(swap,MODELS/'manifest.json')
    print(metrics.loc[metrics.station_id.eq('all')].to_string(index=False), flush=True)
    print(levels.to_string(index=False), flush=True)

def calibrate_frozen():
    cfg = config()
    models, metadata = load_models()
    manifest = MODELS/'manifest.json'
    original = MODELS/f'{REVISION}_row_pooled_manifest.json'
    if not original.exists():
        original.write_bytes(manifest.read_bytes())
    frame = load('training')
    _,cal,cutoff = validation_parts(frame,cfg)
    exposure = SmokeExposure(load('parcel_arrivals'),cfg)
    cal = pd.concat([cal,exposure.features(cal)],axis=1)
    fresh = infer(cal,models,metadata)
    correction = fit_calibration(fresh,cal.target,cfg['calibration_coverage'])
    metadata['conformal_padding'] = correction
    metadata['calibration_method'] = 'target_day_blocks'
    metadata['revision'] = REVISION+'-day-blocks'
    (MODELS/f'{metadata["revision"]}_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('2025-only day-block conformal padding:', correction, flush=True)
    predictions = apply_calibration(load('backtest'), correction)
    daily,threshold,seasonal = high_fire_days(load('fires'),cfg)
    label_fire_subsets(predictions,cfg,daily,threshold,seasonal)
    metrics,intervals,levels = write_metrics(predictions,cfg)
    results = pd.read_csv(REPORTS/'tuning_2025.csv')
    # These names and settings belong to the already frozen candidate models.
    leaves = int(results[results.family.eq('without_parcels')].iloc[0].leaves)
    family = metadata['parcel_family']
    parcel_leaves = int(results[results.family.eq(family)].iloc[0].leaves)
    choices = {'pm25':(None,family,parcel_leaves),'no_parcels':(None,'without_parcels',leaves)}
    write_notes(cfg,threshold,seasonal[cfg['test_season']],cutoff,choices,correction,metrics,intervals,predictions,results)
    publish(metadata,metrics,levels)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibrate-frozen', action='store_true')
    if parser.parse_args().calibrate_frozen:
        calibrate_frozen()
    else:
        train()

if __name__ == '__main__':
    main()
