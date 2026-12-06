import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm
from .http import fetch
from smoketrail.settings import season_bounds

FIELDS = ['wind_speed_10m', 'wind_direction_10m', 'wind_speed_100m', 'wind_direction_100m',
          'boundary_layer_height', 'temperature_2m', 'relative_humidity_2m', 'precipitation']

def grid(cfg):
    boxes = [cfg['fire_bbox'], cfg['delhi_bbox']]
    step = cfg['weather_grid_spacing_degrees']
    lat = np.arange(min(b['south'] for b in boxes) - step, max(b['north'] for b in boxes) + 1.5 * step, step)
    lon = np.arange(min(b['west'] for b in boxes) - step, max(b['east'] for b in boxes) + 1.5 * step, step)
    return [(round(y, 4), round(x, 4)) for y in lat for x in lon]

def decode(body):
    out = json.loads(body)
    blocks = out if isinstance(out, list) else [out]
    for block in blocks:
        if not set(FIELDS).issubset(block['hourly']):
            raise ValueError('Missing hourly variables')
    return blocks

def download(cfg, now=None):
    points = grid(cfg)
    if now is None:
        url = 'https://archive-api.open-meteo.com/v1/archive'
        windows = [{'start_date': str((start - pd.Timedelta(days=3)).date()),
                    'end_date': str((stop + pd.Timedelta(days=3)).date()), 'models': 'era5'}
                   for start, stop in (season_bounds(year, cfg) for year in cfg['seasons'])]
    else:
        url = 'https://api.open-meteo.com/v1/forecast'
        windows = [{'past_hours': cfg['live_transport_lookback_hours'] + 1, 'forecast_hours': 74}]
    size = cfg['weather_batch_size']
    batches = [points[i:i + size] for i in range(0, len(points), size)]
    jobs = [(window, batch) for window in windows for batch in batches]
    def read(job):
        window, batch = job
        frames = []
        params = dict(window, latitude=','.join(str(p[0]) for p in batch),
                      longitude=','.join(str(p[1]) for p in batch),
                      hourly=','.join(FIELDS), wind_speed_unit='kmh', timezone='GMT')
        blocks = fetch('open-meteo', url, (params, now), decode, params=params)
        for (lat, lon), block in zip(batch, blocks, strict=True):
            frame = pd.DataFrame(block['hourly']).rename(columns={'time': 'timestamp'})
            frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True)
            frames.append(frame.assign(lat=lat, lon=lon))
        return frames
    with ThreadPoolExecutor(max_workers=3) as pool:
        chunks = pool.map(read, jobs)
        frames = [frame for group in tqdm(chunks, total=len(jobs), desc='Open-Meteo grid batches',
                                          disable=now is not None) for frame in group]
    return pd.concat(frames, ignore_index=True)

class Weather:
    def __init__(self, weather):
        self.points = weather[['lat', 'lon']].drop_duplicates().sort_values(['lat', 'lon']).to_numpy()
        self.scale = np.array([1, np.cos(np.radians(self.points[:, 0].mean()))])
        self.tree = cKDTree(self.points * self.scale)
        table = weather.set_index(['timestamp', 'lat', 'lon']).sort_index()
        self.times = table.index.levels[0]
        index = pd.MultiIndex.from_arrays([
            self.times.repeat(len(self.points)),
            np.tile(self.points[:, 0], len(self.times)),
            np.tile(self.points[:, 1], len(self.times)),
        ], names=['timestamp', 'lat', 'lon'])
        self.values = table.reindex(index)[FIELDS].to_numpy(float).reshape(len(self.times), len(self.points), -1)

    def at(self, lat, lon, hour):
        coords = np.column_stack([lat, lon])
        valid = np.isfinite(coords).all(axis=1)
        time_idx = self.times.get_indexer(pd.DatetimeIndex(np.broadcast_to(hour, len(coords))).floor('h'))
        valid &= time_idx >= 0
        result = np.full((len(coords), len(FIELDS)), np.nan)
        if valid.any():
            nearest = self.tree.query(coords[valid] * self.scale)[1]
            result[valid] = self.values[time_idx[valid], nearest]
        return result

    def wind(self, lat, lon, hour, weight=0.5):
        values = self.at(lat, lon, hour)
        a, b = np.deg2rad(values[:, [1, 3]]).T
        u = -weight * values[:, 0] * np.sin(a) - (1 - weight) * values[:, 2] * np.sin(b)
        v = -weight * values[:, 0] * np.cos(a) - (1 - weight) * values[:, 2] * np.cos(b)
        return u, v
