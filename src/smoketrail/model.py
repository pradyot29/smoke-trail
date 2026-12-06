import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

from smoketrail.calibration import apply_calibration
from smoketrail.features import at_lead, prep, timeline
from smoketrail.settings import MODELS, REPORTS, season_bounds

EXCLUDED = {'name', 'issue_time', 'valid_time', 'target', 'season', 'lat', 'lon'}

def matrix(frame, columns, station_ids):
    out = frame[columns].copy()
    out['station_id'] = pd.Categorical(out.station_id, categories=station_ids)
    return out

def fit(name, train, valid, columns, station_ids, cfg, quantile=None):
    seed = cfg['random_seed']
    options = dict(cfg['lightgbm']['parameters'], random_state=seed, deterministic=True,
                   force_col_wise=True, verbosity=-1, n_jobs=min(8, os.cpu_count() or 1))
    options['objective'] = 'regression_l1' if quantile is None else 'quantile'
    if quantile is not None:
        options['alpha'] = quantile
    model = lgb.LGBMRegressor(**options)
    model.fit(matrix(train, columns, station_ids), train.target,
              eval_set=[(matrix(valid, columns, station_ids), valid.target)],
              callbacks=[lgb.early_stopping(cfg['lightgbm']['early_stopping_rounds'], verbose=False)])
    print(f'{name}: selected {model.best_iteration_} boosting iterations on validation.', flush=True)
    destination = MODELS / f'{name}.txt'
    temporary = destination.with_suffix('.tmp')
    model.booster_.save_model(str(temporary))
    temporary.replace(destination)
    return model.booster_

def load_models(manifest='manifest.json'):
    metadata = json.loads((MODELS / manifest).read_text(encoding='utf-8'))
    return {name: lgb.Booster(model_file=str(MODELS / metadata.get('files', {}).get(name, f'{name}.txt')))
            for name in metadata['columns']}, metadata

def infer(frame, models, metadata):
    out = frame[['station_id', 'name', 'issue_time', 'valid_time', 'lead_hours']].copy()
    for name, model in models.items():
        features = matrix(frame, metadata['columns'][name], metadata['stations'])
        out[name] = np.maximum(0, model.predict(features, num_threads=4))
    limits = out[['p10', 'p90']].to_numpy()
    out['p10_raw'] = np.minimum(limits.min(axis=1), out.pm25)
    out['p90_raw'] = np.maximum(limits.max(axis=1), out.pm25)
    return apply_calibration(out, metadata.get('conformal_padding', {}))

def score(out, cfg):
    threshold = cfg['severe_pm25_threshold']
    rows = []
    for name in ['pm25', 'no_parcels', 'persistence', 'seasonal_naive']:
        for station, group in [('all', out), *out.groupby('station_id')]:
            group = group.dropna(subset=['target', name])
            if group.empty:
                continue
            actual, forecast = group.target, group[name]
            severe = actual > threshold
            observed_start = group.persistence.notna()
            crossed = severe & group.persistence.le(threshold)
            predicted_cross = (forecast > threshold) & group.persistence.le(threshold)
            rows.append(dict(station_id=station, model=name, n=len(group),
                             mae=mean_absolute_error(actual, forecast),
                             rmse=mean_squared_error(actual, forecast)**.5,
                             r_squared=r2_score(actual, forecast) if len(group) > 1 else np.nan,
                             severe_hit_rate=(forecast[severe] > threshold).mean() if severe.any() else np.nan,
                             severe_events=int(severe.sum()),
                             severe_crossing_hit_rate=predicted_cross[crossed].mean() if crossed.any() else np.nan,
                             severe_crossing_events=int(crossed.sum()),
                             severe_crossing_accuracy=(predicted_cross[observed_start] ==
                                                       crossed[observed_start]).mean(),
                             severe_accuracy=((forecast > threshold) == severe).mean(),
                             interval_coverage=((actual >= group.p10) & (actual <= group.p90)).mean()
                             if name == 'pm25' else np.nan))
    return pd.DataFrame(rows)

def make_training_table(cfg, stations, aq, fires, weather, arrivals):
    rng = np.random.default_rng(cfg['random_seed'])
    horizon = cfg['forecast_horizon_hours']
    pieces = []
    for year in tqdm(cfg['seasons'], desc='Feature seasons'):
        start, stop = season_bounds(year, cfg)
        issue = pd.date_range(start.ceil('h'), stop, freq='h', inclusive='left')
        grid = prep(timeline(stations, issue), aq, fires[fires.timestamp.dt.year.eq(year)], weather, cfg)
        for lead in (horizon, rng.integers(1, horizon, size=len(grid))):
            if not np.isscalar(lead) and year == cfg['test_season']:
                continue
            piece = at_lead(grid, aq, weather, arrivals, lead, cfg).assign(season=year)
            pieces.append(piece[piece.valid_time.lt(stop)])
    return pd.concat(pieces, ignore_index=True)

def naive(frame, out, aq):
    # Use the previous day's observed profile, repeated through the horizon.
    anchor = frame.valid_time - pd.to_timedelta((np.ceil(frame.lead_hours / 24)+1)*24, unit='h')
    idx = pd.MultiIndex.from_arrays([frame.station_id, anchor])
    return out.assign(target=frame.target, persistence=frame.pm25_now,
                      seasonal_naive=aq.set_index(['station_id', 'timestamp']).pm25.reindex(idx).to_numpy())

def chart_shap(model, data, cfg):
    import shap

    sample = data.sample(n=min(500, len(data)), random_state=cfg['random_seed'])
    shap_values = shap.TreeExplainer(model).shap_values(sample, check_additivity=False)
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)[-15:]
    points = pd.DataFrame({
        'feature': np.repeat(sample.columns[order], len(sample)),
        'SHAP value': shap_values[:, order].T.ravel(),
    })
    fig = px.strip(points, x='SHAP value', y='feature', title='SHAP contributions on 2025 validation data')
    fig.write_html(REPORTS / 'shap_summary.html', include_plotlyjs=True)

def train():
    from smoketrail.revision import train as train_revision

    train_revision()

if __name__ == '__main__':
    train()
