import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from smoketrail.dashboard import format_headline, join_station_names
from smoketrail.data import air, fires, weather
from smoketrail.data.http import SourceError
from smoketrail.exposure import SmokeExposure
from smoketrail.features import at_lead, prep, timeline
from smoketrail.model import infer, load_models
from smoketrail.settings import IST, PROCESSED, PUBLIC, config, load, save
from smoketrail.transport import HOUR, cluster_fires, parcel_arrivals

CATEGORIES = ('Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe')
COLORS = {
    'Good': [60, 198, 140], 'Satisfactory': [133, 196, 86], 'Moderate': [244, 209, 84],
    'Poor': [246, 154, 81], 'Very Poor': [238, 94, 101], 'Severe': [204, 104, 214],
    'Unavailable': [150, 151, 162],
}

def aqi_category(pm25):
    if pm25 is None or not math.isfinite(pm25) or pm25 < 0:
        return 'Unavailable'
    return CATEGORIES[np.searchsorted([30, 60, 90, 120, 250], pm25, side='left')]

def headline(row):
    return format_headline(row)

def live_inputs(cfg, now, sensors):
    failures = {}
    def openaq():
        result = air.measurements(sensors, [(now - 72*HOUR, now.floor('h') + HOUR)], now.floor('30min'))
        if result.empty:
            raise SourceError('No recent hourly observations')
        return result[result.timestamp.le(now)]
    tasks = {'firms': lambda: fires.download(cfg, now), 'weather': lambda: weather.download(cfg, now.floor('30min')),
             'openaq': openaq}
    inputs, warnings = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(task) for name, task in tasks.items()}
        for name, job in jobs.items():
            try:
                inputs[name] = job.result()
                save(inputs[name], f'live_{name}')
            except (SourceError, ValueError, OSError, KeyError, RuntimeError) as exc:
                provider = {'openaq':'OpenAQ','firms':'NASA FIRMS','weather':'Open-Meteo'}[name]
                failures[name] = f'{provider} refresh failed. Retaining its previous snapshot.'
                warnings.append(failures[name])
                try:
                    inputs[name] = load(f'live_{name}')
                except FileNotFoundError:
                    inputs[name] = None
    return inputs, warnings, failures

def prior(warnings):
    try:
        forecast = load('latest_forecast').assign(stale=True)
    except FileNotFoundError:
        forecast = pd.DataFrame()
    return forecast, warnings

def run(now=None):
    cfg = config()
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.to_datetime(now, utc=True)
    issue = now.floor('h')
    try:
        catalog = PUBLIC/'stations.parquet'
        if catalog.is_file():
            stations = pd.read_parquet(catalog)
            sensors = stations[['station_id','sensor_ids']].explode('sensor_ids').rename(columns={'sensor_ids':'sensor_id'})
            sensors = sensors.dropna(subset=['sensor_id']).astype({'sensor_id':int})
            stations = stations.drop(columns='sensor_ids')
        else:
            stations, sensors = load('stations'), load('sensors')
        models, metadata = load_models()
    except FileNotFoundError:
        return prior(['Complete data download and training before running a live forecast.'])
    inputs, warnings, failures = live_inputs(cfg, now, sensors)
    PROCESSED.mkdir(parents=True,exist_ok=True)
    (PROCESSED / 'live_status.json').write_text(json.dumps({'failures':failures}),encoding='utf-8')
    if warnings:
        return prior(warnings)
    detections, meteorology, aq = (inputs[name] for name in ('firms', 'weather', 'openaq'))
    forecast_end = issue + cfg['forecast_horizon_hours']*HOUR
    if meteorology.timestamp.max() < forecast_end:
        warning = 'Open-Meteo did not return weather through the forecast horizon. Retaining its previous snapshot.'
        (PROCESSED / 'live_status.json').write_text(json.dumps({'failures':{'weather':warning}}),encoding='utf-8')
        return prior([warning])
    recent_fires = detections[detections.timestamp.ge(now-72*HOUR)]
    if recent_fires.empty:
        warnings.append('No fires were detected in the fire region in the last 72 hours.')
    if aq.timestamp.max() < issue - 3*HOUR:
        warnings.append('The latest OpenAQ observations are more than three hours old.')
    wind = weather.Weather(meteorology)
    clusters = cluster_fires(detections, cfg)
    if not clusters.empty:
        clusters = clusters[clusters.available_at.le(issue)]
    arrivals = parcel_arrivals(clusters, stations, wind, cfg)
    grid = prep(timeline(stations, [issue]), aq, detections, wind, cfg)
    exposure = SmokeExposure(arrivals, cfg)
    features = pd.concat([at_lead(grid, None, wind, arrivals, lead, cfg, exposure)
                          for lead in range(1, cfg['forecast_horizon_hours'] + 1)], ignore_index=True)
    frame = join_station_names(infer(features, models, metadata), stations)
    frame = frame.merge(stations[['station_id', 'lat', 'lon']], on='station_id', validate='many_to_one')
    frame['generated_at'] = now
    frame['model_revision'] = metadata.get('revision', 'original')
    frame['category'] = frame.pm25.map(aqi_category)
    frame['stale'] = False
    frame['travel_hours'] = np.nan
    for station, group in arrivals.groupby('station_id'):
        for idx, valid in frame.loc[frame.station_id.eq(station), 'valid_time'].items():
            window = group[group.arrival.between(valid - cfg['arrival_window_hours']*HOUR,
                                                valid + cfg['arrival_window_hours']*HOUR)]
            if not window.empty and window.frp.sum() > 0:
                frame.loc[idx, 'travel_hours'] = np.average(window.travel_hours, weights=window.frp)
    save(aq, 'latest_observations')
    save(recent_fires, 'latest_fires')
    save(arrivals, 'latest_arrivals')
    save(frame, 'latest_forecast')
    return frame, warnings

def main():
    forecast, warnings = run()
    for warning in warnings:
        print(warning)
    if forecast.empty:
        print('No saved forecast is available.')
    else:
        if forecast.stale.any():
            print('Showing the last saved forecast.')
        for row in forecast.loc[forecast.lead_hours.eq(config()['forecast_horizon_hours'])].itertuples(index=False):
            print(headline(row._asdict()))

if __name__ == '__main__':
    main()
