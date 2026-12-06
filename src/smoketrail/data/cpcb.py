"""Archived CPCB CAAQM measurements served by the XKDR India Air Quality API."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from tqdm import tqdm

from smoketrail.data.http import SourceError, fetch
from smoketrail.settings import IST, season_bounds, secrets
from smoketrail.transport import EARTH_KM

BASE = 'https://airquality.xkdr.org'

def public_demo(html):
    match = re.search(r'aqi_demo_[A-Za-z0-9_-]+', html)
    if not match:
        raise ValueError('Public demo token absent')
    return match.group()

def normalize(name):
    plain = unicodedata.normalize('NFKD', str(name)).lower()
    plain = re.sub(r'\b(delhi|new delhi|cpcb|dpcc|imd|iitr|hspcb|upcb|uppcb)\b', '', plain)
    return re.sub(r'[^a-z0-9]', '', plain)

def match_stations(official, sensors, cfg):
    # Prefer matching names. Require close coordinates and one match per monitor.
    stations = sensors.drop_duplicates('station_id')
    rows = []
    for site in official.itertuples():
        if site.latitude is None or site.longitude is None or 'PM2.5' not in site.parameters:
            continue
        dy = np.radians(stations.lat - site.latitude) * EARTH_KM
        dx = np.radians(stations.lon - site.longitude) * EARTH_KM * np.cos(np.radians(site.latitude))
        nearby = stations.assign(distance=np.hypot(dx, dy))
        nearby = nearby.loc[nearby.distance.le(cfg['cpcb_station_match_km'])].copy()
        nearby['same_name'] = nearby.name.map(normalize).eq(normalize(site.station_name))
        for station in nearby.itertuples():
            if station.same_name or station.distance <= cfg['cpcb_coordinate_only_km']:
                rows.append((site.station_id, station.station_id, site.station_name, station.name,
                             station.distance, station.same_name))
    columns = ['cpcb_id', 'station_id', 'cpcb_name', 'openaq_name', 'distance_km', 'same_name']
    matches = pd.DataFrame(rows, columns=columns).sort_values(
        ['same_name', 'distance_km', 'station_id'], ascending=[False, True, True])
    return matches.drop_duplicates('cpcb_id').drop_duplicates('station_id').reset_index(drop=True)

def rows(body):
    payload = json.loads(body)
    if payload['meta'].get('truncated'):
        raise ValueError('CPCB response unexpectedly truncated')
    return payload['data']

def download(cfg, sensors):
    token = secrets().get('XKDR_API_KEY') or fetch('cpcb', BASE, ('public page',),
                                                   public_demo)
    headers = {'Authorization': 'Bearer ' + token}
    params = {'source': 'cpcb_caaqm'}
    official = pd.DataFrame(fetch('cpcb', BASE + '/v1/stations', ('stations', params), rows,
                                  headers=headers, params=params))
    mapping = match_stations(official, sensors, cfg)
    if mapping.empty:
        raise SourceError('CPCB archive: no uniquely matched OpenAQ stations')
    site_ids = mapping.cpcb_id.tolist()
    jobs = [(year, site_ids[i:i + 6]) for year in cfg['train_seasons'] for i in range(0, len(site_ids), 6)]

    def read(job):
        year, ids = job
        start, stop = (stamp.tz_convert(IST) for stamp in season_bounds(year, cfg))
        end = stop - pd.Timedelta(days=1)
        query = {'station': ids, 'parameter': 'PM2.5', 'start': str(start.date()),
                 'end': str(end.date()), 'agg': 'raw'}
        return fetch('cpcb', BASE + '/v1/measurements', ('measurements', query), rows,
                     headers=headers, params=query)

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = pool.map(read, jobs)
        records = [row for group in tqdm(batches, total=len(jobs), desc='CPCB training seasons') for row in group]
    table = pd.DataFrame(records)
    if table.empty:
        raise SourceError('CPCB archive returned no PM2.5 measurements')
    # The archived timestamp labels the start of the hourly averaging window.
    local_start = pd.to_datetime(table.collected_at).dt.tz_localize(IST)
    end = local_start.dt.tz_convert('UTC') + pd.Timedelta(hours=1)
    table['timestamp'] = end.dt.ceil('h')
    in_training = np.zeros(len(table), dtype=bool)
    for year in cfg['train_seasons']:
        begin, stop = season_bounds(year, cfg)
        in_training |= table.timestamp.between(begin, stop, inclusive='left').to_numpy()
    table = table[in_training]
    table = table.rename(columns={'station_id': 'cpcb_id', 'value': 'pm25'})
    table = table.loc[table.pm25.between(0, cfg['max_pm25'])]
    merged = table.merge(mapping[['cpcb_id', 'station_id']], on='cpcb_id')
    return merged.groupby(['station_id', 'timestamp'], as_index=False).pm25.mean(), mapping
