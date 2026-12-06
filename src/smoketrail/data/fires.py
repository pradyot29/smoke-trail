from io import StringIO
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from tqdm import tqdm
from smoketrail.settings import bbox, season_bounds, secrets
from .http import fetch, SourceError

BASE = 'https://firms.modaps.eosdis.nasa.gov/api'
FIELDS = ['latitude', 'longitude', 'acq_date', 'acq_time', 'frp', 'confidence', 'daynight']
SATELLITES = ('VIIRS_SNPP', 'VIIRS_NOAA20')

def read_csv(body, columns):
    table = pd.read_csv(StringIO(body), dtype={'acq_time': 'string'})
    if not set(columns).issubset(table):
        raise ValueError('Missing columns')
    return table[columns]

def clean(parts, start, end):
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)
    frame['timestamp'] = pd.to_datetime(
        frame.acq_date.astype('string') + ' ' + frame.acq_time.astype('string').str.zfill(4),
        format='%Y-%m-%d %H%M', errors='coerce', utc=True,
    )
    keep = frame.confidence.astype('string').str.lower().isin(['n', 'h', 'nominal', 'high'])
    return frame.loc[keep & frame.timestamp.ge(start) & frame.timestamp.lt(end)].drop_duplicates().reset_index(drop=True)

def download(cfg, now=None):
    key = secrets()['FIRMS_MAP_KEY']
    as_of = pd.Timestamp.now(tz='UTC').date() if now is None else now.date()
    cols = ['data_id', 'min_date', 'max_date']
    available = fetch('firms', f'{BASE}/data_availability/csv/{key}/ALL', ('availability', as_of),
                      lambda body: read_csv(body, cols)).set_index('data_id')
    area = bbox(cfg['fire_bbox'])
    windows = [season_bounds(year, cfg) for year in cfg['seasons']] if now is None else [(now - pd.Timedelta(hours=cfg['live_transport_lookback_hours']), now)]
    parts = []
    for begin, end in windows:
        days = pd.date_range(begin.floor('D'), (end - pd.Timedelta(seconds=1)).floor('D'), freq='D')
        jobs = []
        for satellite in SATELLITES:
            products = [satellite + '_NRT'] if now is not None else [satellite + '_SP', satellite + '_NRT']
            remaining = days
            for product in products:
                if product not in available.index:
                    continue
                bounds = available.loc[product]
                valid = remaining[(remaining >= pd.Timestamp(bounds.min_date, tz='UTC')) &
                                  (remaining <= pd.Timestamp(bounds.max_date, tz='UTC'))]
                remaining = remaining.difference(valid)
                size = cfg['fire_chunk_days']
                for offset in range(0, len(valid), size):
                    chunk = valid[offset:offset + size]
                    jobs.append((product, chunk[0].date(), len(chunk)))
            if len(remaining):
                tqdm.write(f'FIRMS {satellite} unavailable on {len(remaining)} UTC dates in {begin.year}.')
        def read(job):
            product, start, size = job
            stamp = now.floor('30min') if now is not None else None
            return fetch('firms', f'{BASE}/area/csv/{key}/{product}/{area}/{size}/{start}',
                         (product, area, start, size, stamp), lambda body: read_csv(body, FIELDS))
        with ThreadPoolExecutor(max_workers=6) as pool:
            season = list(tqdm(pool.map(read, jobs), total=len(jobs), desc=f'FIRMS {begin.year}',
                               disable=now is not None))
        if not jobs:
            raise SourceError('FIRMS: no product covers the requested dates')
        parts.append(clean(season, begin, end))
    return pd.concat(parts, ignore_index=True)
