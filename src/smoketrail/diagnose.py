import numpy as np
import pandas as pd
from tqdm import tqdm

from smoketrail.data.weather import Weather
from smoketrail.exposure import SmokeExposure, parcel_column
from smoketrail.features import arrival_features
from smoketrail.model import load_models, matrix
from smoketrail.settings import REPORTS, config, load, season_bounds
from smoketrail.transport import parcel_arrivals

def markdown(frame):
    header = '| ' + ' | '.join(map(str, frame.columns)) + ' |'
    separator = '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'
    rows = ['| ' + ' | '.join(map(str, row)) + ' |'
            for row in frame.itertuples(index=False, name=None)]
    return '\n'.join([header, separator, *rows])

def validation_parts(frame, cfg):
    _, stop = season_bounds(cfg['validation_season'], cfg)
    cut = stop - pd.Timedelta(days=cfg['calibration_days'])
    valid = frame[frame.season.eq(cfg['validation_season'])].dropna(subset=['target'])
    tuning = valid[valid.valid_time.lt(cut)]
    calibration = valid[valid.issue_time.ge(cut)]
    return tuning, calibration, cut

def feature_diagnostics(frame, residuals, columns):
    rows = []
    for name in columns:
        values = frame[name]
        sample = pd.DataFrame({'signal': values, 'residual': residuals})
        active = sample[sample.signal.gt(0)]
        variable = sample.signal.nunique() > 1
        rows.append(dict(feature=name, active_pct=100*len(active)/len(frame),
                         pearson=sample.signal.corr(sample.residual) if variable else np.nan,
                         spearman=sample.signal.corr(sample.residual, method='spearman') if variable else np.nan,
                         active_pearson=active.signal.corr(active.residual)
                         if len(active)>2 and active.signal.nunique()>1 else np.nan))
    return pd.DataFrame(rows)

def attribution(model, frame, cols, ids, seed):
    data = matrix(frame.sample(n=min(3000, len(frame)), random_state=seed), cols, ids)
    shap = model.predict(data, pred_contrib=True, num_threads=4)[:, :-1]
    gains = model.feature_importance(importance_type='gain')
    splits = model.feature_importance(importance_type='split')
    result = pd.DataFrame(dict(feature=cols, gain_pct=100*gains/max(gains.sum(), 1),
                               splits=splits, shap_mean_abs=np.abs(shap).mean(axis=0)))
    return result.sort_values('shap_mean_abs', ascending=False)

def run():
    cfg = config()
    stations, clusters, arrivals, training = (load(n) for n in ('stations','clusters','parcel_arrivals','training'))
    tune, _, cut = validation_parts(training, cfg)
    tune = tune[tune.lead_hours.eq(cfg['forecast_horizon_hours'])].reset_index(drop=True)
    models, metadata = load_models('original_manifest.json')
    if metadata.get('revision'):
        raise RuntimeError('Run the original-model diagnosis before replacing the saved manifest.')
    cols = metadata['columns']['pm25']
    importance = attribution(models['pm25'], tune, cols, metadata['stations'], cfg['random_seed'])
    importance.to_csv(REPORTS/'parcel_importance_original.csv', index=False)
    baseline = models['no_parcels'].predict(matrix(tune, metadata['columns']['no_parcels'], metadata['stations']),
                                           num_threads=4)
    residual = tune.target - baseline
    parcel_cols = [name for name in cols if parcel_column(name)]
    correlations = feature_diagnostics(tune, residual, parcel_cols)
    correlations.to_csv(REPORTS/'parcel_residual_correlations.csv', index=False)
    counts = arrivals.assign(season=arrivals.day.dt.year).groupby(['station_id','season']).size().unstack(fill_value=0)
    counts = stations[['station_id','name']].merge(counts, on='station_id', how='left').fillna(0)
    counts.to_csv(REPORTS/'parcel_arrival_counts.csv', index=False)
    print(counts.to_string(index=False), flush=True)
    season = cfg['validation_season']
    start, stop = season_bounds(season, cfg)
    subset = clusters[clusters.day.between(start.floor('D'), cut, inclusive='left')]
    met = load('weather')
    met = Weather(met[met.timestamp.between(start.floor('D'), cut + pd.Timedelta(days=4))])
    scenarios = [('standard',15,.5),('8 km',8,.5),('25 km',25,.5),
                 ('10 m wind',15,1.),('100 m wind',15,0.),('75% at 10 m',15,.75),('25% at 10 m',15,.25)]
    experiments = []
    for name, radius, weight in tqdm(scenarios, desc='2025 sensitivity'):
        variant = dict(cfg, station_match_radius_km=radius, wind_10m_weight=weight)
        paths = parcel_arrivals(subset, stations, met, variant)
        features = arrival_features(tune, paths, variant)
        total = features.sum(axis=1)
        region = SmokeExposure(paths, cfg).features(tune)
        regional = region.filter(like='regional_frp_').sum(axis=1)
        experiments.append(dict(scenario=name, radius_km=radius, weight_10m=weight,
                                arrivals=len(paths), stations=paths.station_id.nunique(),
                                distinct_parcels=len(paths.drop_duplicates(['cluster_id','release'])),
                                issue_rows_with_arrival_pct=100*total.gt(0).mean(),
                                residual_spearman=total.corr(residual, method='spearman'),
                                regional_residual_spearman=regional.corr(residual, method='spearman')))
    sensitivity = pd.DataFrame(experiments)
    sensitivity.to_csv(REPORTS/'parcel_sensitivity.csv', index=False)
    original = importance[importance.feature.isin(parcel_cols)].merge(correlations, on='feature')
    standard = sensitivity.iloc[0]
    strongest = correlations.loc[correlations.spearman.abs().idxmax()]
    days = arrivals.groupby(arrivals.day.dt.year).size()
    with (REPORTS/'diagnosis.md').open('w',encoding='utf-8') as report:
        report.write(f"""# Smoke parcel diagnosis

Descriptive diagnostics use the original frozen model and {len(tune):,} labeled 48-hour rows in the early 2025 tuning window. The cutoff was {cut.isoformat()}. Residual is observed PM2.5 minus the original model without parcels. Positive correlation means the fire signal tended to coincide with underprediction. Absolute SHAP values are averaged over a seeded sample, in µg/m³.

{markdown(original.round(4))}

The original parcel bins account for {original.gain_pct.sum():.2f}% of total model split gain. The strongest absolute rank correlation among the five bins was {strongest.spearman:.3f} for `{strongest.feature}`. These are marginal associations with residuals after station history, weather and the lagged fire baseline. They do not identify causal smoke contributions.

## Do parcels reach the stations?

The trajectory archive has {len(arrivals):,} station matches, with {days.min():,} to {days.max():,} matches per season. Each parcel counts at most once per station. The standard scenario had a positive station feature at {standard.issue_rows_with_arrival_pct:.1f}% of 48-hour tuning rows. A station match may occur outside the narrow target window or before the cluster becomes available to the model. At a 48-hour lead, the ?3-hour target window begins 45 hours after issue. Eligible parcels were released before issue because daily clusters become available after their UTC day ends. A parcel traveling less than 45 hours therefore cannot appear in that window. Most of the 36?48 hour bin is excluded for the same reason. This timing constraint explains the three entirely inactive bins.

{markdown(counts)}

## 2025 sensitivity

Only early-2025 clusters were used. Arrival counts include modeled matches beyond a row's forecast window. Residual correlations use only qualifying as-of 48-hour feature rows. The 10 m and 100 m endpoints are effective release/transport heights in the available horizontal wind fields. The model does not simulate vertical plume rise, so this does not test release aloft above 100 m.

{markdown(sensitivity.round(4))}

Radius changes how closely the horizontal paths must pass to register. Changing the wind-level weight changes the paths themselves. The parcel archive also repeats the same daily cluster FRP at each release hour and can count the same parcel across many nearby stations. These choices make a narrow single-station FRP pulse sensitive to trajectory timing and station geometry. City-wide de-duplication and trailing exposure windows address those two issues. Travel-time decay and a mixing-height interaction test whether dilution makes the exposure a better predictor.
""")
    print(sensitivity.round(4).to_string(index=False), flush=True)

if __name__ == '__main__':
    run()
