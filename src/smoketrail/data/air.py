import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from tqdm import tqdm
from smoketrail.settings import REPORTS, save
from smoketrail.settings import bbox, season_bounds, secrets
from .http import fetch

BASE = 'https://api.openaq.org/v3'
HOUR = pd.Timedelta(hours=1)

def pages(endpoint, params, stamp=None, limit=500):
    headers = {'X-API-Key': secrets()['OPENAQ_API_KEY']}
    for page in range(1, 10001):
        query = dict(params, limit=limit, page=page)
        rows = fetch('openaq', f'{BASE}/{endpoint}', (endpoint, query, stamp),
                     lambda raw: json.loads(raw)['results'], params=query, headers=headers)
        yield from rows
        if len(rows) < query['limit']:
            return
    raise RuntimeError('OpenAQ pagination exceeded 10000 pages')

def stations(cfg):
    rows = []
    for location in pages('locations', {'bbox': bbox(cfg['delhi_bbox']), 'parameters_id': 2,
                                        'iso': 'IN', 'order_by': 'id', 'sort_order': 'asc'}):
        coords = location.get('coordinates') or {}
        if coords.get('latitude') is None or coords.get('longitude') is None:
            continue
        for sensor in location.get('sensors', []):
            parameter = sensor['parameter']
            if parameter['id'] == 2:
                rows.append(dict(station_id=location['id'], name=location['name'], sensor_id=sensor['id'],
                                 lat=coords['latitude'], lon=coords['longitude'],
                                 first=(location.get('datetimeFirst') or {}).get('utc'),
                                 last=(location.get('datetimeLast') or {}).get('utc')))
    return pd.DataFrame(rows, columns=['station_id', 'name', 'sensor_id', 'lat', 'lon', 'first', 'last']).drop_duplicates()

def measurements(sensors, windows, now=None):
    jobs = [(r.station_id, r.sensor_id, start, stop) for r in sensors.itertuples() for start, stop in windows
            if now is not None or ((not getattr(r, 'first', None) or pd.Timestamp(r.first) < stop)
                                  and (not getattr(r, 'last', None) or pd.Timestamp(r.last) + HOUR >= start))]
    def read(job):
        station, sensor, start, stop = job
        rows = []
        for begin in pd.date_range(start, stop, freq='40D', inclusive='left'):
            end = min(stop, begin + pd.Timedelta(days=40))
            params = {'datetime_from': (begin - HOUR).isoformat(), 'datetime_to': end.isoformat()}
            for item in pages(f'sensors/{sensor}/hours', params, now, limit=1000):
                value = item.get('value')
                timestamp = pd.Timestamp(item['period']['datetimeTo']['utc']).ceil('h')
                if value is not None and value >= 0 and begin <= timestamp < end:
                    rows.append((station, timestamp, value))
        return rows
    with ThreadPoolExecutor(max_workers=6) as pool:
        batches = pool.map(read, jobs)
        rows = [row for batch in tqdm(batches, total=len(jobs), desc='OpenAQ sensor seasons',
                                       disable=now is not None) for row in batch]
    data = pd.DataFrame(rows, columns=['station_id', 'timestamp', 'pm25'])
    data['timestamp'] = pd.to_datetime(data.timestamp, utc=True)
    return data.groupby(['station_id', 'timestamp'], as_index=False).pm25.mean()


def station_coverage(sensors, aq, cfg):
    coverage = pd.DataFrame(index=pd.Index(sensors.station_id.unique(), name='station_id'))
    for year in cfg['seasons']:
        start, stop = season_bounds(year, cfg)
        expected = len(pd.date_range(start.ceil('h'), stop, freq='h', inclusive='left'))
        coverage[year] = aq[aq.timestamp.between(start, stop, inclusive='left')].groupby('station_id').size() / expected
    return coverage.fillna(0)

def download(cfg):
    sensors = stations(cfg)
    if sensors.empty:
        raise RuntimeError('OpenAQ found no PM2.5 stations')
    if cfg.get('cpcb_fallback'):
        from . import cpcb

        history, mapping = cpcb.download(cfg, sensors)
        save(history, 'cpcb_pm25')
        mapping.to_csv(REPORTS / 'cpcb_station_matches.csv', index=False)
        baseline = station_coverage(sensors, history, cfg)
        qualified = baseline.index[baseline[cfg['train_seasons']].ge(cfg['min_training_coverage']).all(axis=1)]
        candidates = sensors[sensors.station_id.isin(qualified)]
        later = [year for year in cfg['seasons'] if year not in cfg['train_seasons']]
        recent = measurements(candidates, [season_bounds(year, cfg) for year in later])
        for year, subset in zip(later, [season_bounds(year, cfg) for year in later]):
            start, stop = subset
            available = recent.loc[recent.timestamp.between(start, stop, inclusive='left'), 'station_id'].unique()
            print(f'OpenAQ stations with measurements in {year}: {len(available)}/{len(qualified)}', flush=True)
        aq = pd.concat([history, recent], ignore_index=True)
    else:
        aq = measurements(sensors, [season_bounds(year, cfg) for year in cfg['seasons']])
    aq = aq.loc[aq.pm25.between(0, cfg.get('max_pm25', 1500))]
    coverage = station_coverage(sensors, aq, cfg)
    print((coverage * 100).round(1).to_string(), flush=True)
    keep = coverage.index[coverage[cfg['train_seasons']].ge(cfg['min_training_coverage']).all(axis=1)]
    return sensors[sensors.station_id.isin(keep)].drop(columns=['first', 'last']), aq[aq.station_id.isin(keep)], coverage
