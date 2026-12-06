import numpy as np
import pandas as pd
from smoketrail.data.weather import FIELDS, Weather
from smoketrail.settings import IST, config, load, save
from smoketrail.transport import EARTH_KM, HOUR, cluster_fires, parcel_arrivals

def timeline(stations, times):
    return stations.merge(pd.DataFrame({'issue_time': times}), how='cross')

def prep(grid, pm25, fires, weather, cfg):
    grid = grid.copy()
    lookup = pm25.set_index(['station_id', 'timestamp']).pm25
    issue = pd.DatetimeIndex(grid.issue_time)
    def observed(times):
        index = pd.MultiIndex.from_arrays([grid.station_id, times])
        return lookup.reindex(index).to_numpy()

    grid['pm25_now'] = observed(issue)
    grid[[f'{field}_at_issue' for field in FIELDS]] = weather.at(grid.lat, grid.lon, issue)
    for lag in cfg['pm25_lag_hours']:
        grid[f'pm25_lag_{lag}h'] = observed(issue - lag*HOUR)
    for width in cfg['pm25_rolling_hours']:
        values = np.column_stack([observed(issue - offset*HOUR) for offset in range(width)])
        count = np.isfinite(values).sum(axis=1)
        grid[f'pm25_mean_{width}h'] = np.divide(np.nansum(values, axis=1), count,
                                                out=np.full(len(grid), np.nan), where=count > 0)
    weighted = fire_baseline(fires, grid[['station_id', 'lat', 'lon']].drop_duplicates(), weather, cfg)
    for lag in cfg['baseline_lag_hours']:
        index = pd.MultiIndex.from_arrays([grid.station_id, issue - lag*HOUR])
        grid[f'fire_alignment_{lag}h'] = weighted.reindex(index, fill_value=0).to_numpy()
    return grid

def fire_baseline(fires, stations, weather, cfg):
    cols = ['station_id', 'timestamp', 'alignment']
    if fires.empty:
        return pd.DataFrame(columns=cols).set_index(cols[:2]).alignment
    fires = fires.assign(hour=fires.timestamp.dt.ceil('h'))
    lat = fires.latitude.to_numpy(float)
    lon = fires.longitude.to_numpy(float)
    u, v = weather.wind(lat, lon, pd.DatetimeIndex(fires.hour), cfg['wind_10m_weight'])
    result = []
    for station in stations.itertuples():
        dx = np.radians(station.lon - lon) * np.cos(np.radians((lat+station.lat)/2)) * EARTH_KM
        dy = np.radians(station.lat - lat) * EARTH_KM
        distance = np.hypot(dx, dy).clip(1)
        speed = np.hypot(u, v).clip(0.01)
        alignment = np.maximum(0, (u*dx + v*dy) / (distance*speed)) / distance
        result.append(pd.DataFrame({'station_id': station.station_id, 'timestamp': fires.hour,
                                    'alignment': alignment}))
    return pd.concat(result).groupby(cols[:2]).alignment.sum(min_count=1)

def arrival_features(grid, arrivals, cfg):
    features = {}
    edges = cfg['travel_time_bin_edges_hours']
    width = cfg['arrival_window_hours']
    target = pd.DatetimeIndex(grid.valid_time)
    issue = pd.DatetimeIndex(grid.issue_time)
    by_station = {}
    for station, indices in grid.groupby('station_id').indices.items():
        positions = indices[np.argsort(target[indices])]
        by_station[station] = (positions, target[positions])
    if not arrivals.empty and len(grid):
        arrivals = arrivals[arrivals.arrival.between(target.min()-width*HOUR, target.max()+width*HOUR)]
    for j, (low, high) in enumerate(zip(edges, edges[1:])):
        values = np.zeros(len(grid))
        if not arrivals.empty:
            upper = arrivals.travel_hours.le(high) if j == len(edges)-2 else arrivals.travel_hours.lt(high)
            eligible = arrivals[arrivals.travel_hours.ge(low) & upper]
            for (station, available), group in eligible.groupby(['station_id', 'available_at']):
                start = group.arrival.min() - width*HOUR
                end = group.arrival.max() + width*HOUR
                if station not in by_station:
                    continue
                indices, ordered = by_station[station]
                left = ordered.searchsorted(start)
                right = ordered.searchsorted(end, side='right')
                mask = indices[left:right]
                mask = mask[issue[mask] >= available]
                if len(mask):
                    frp = group.groupby('arrival').frp.sum()
                    for delta in range(-width, width+1):
                        values[mask] += frp.reindex(target[mask] + delta*HOUR, fill_value=0).to_numpy()
        features[f'arrival_frp_{low}_{high}h'] = values
    return pd.DataFrame(features, index=grid.index)

def at_lead(prepared, pm25, weather, arrivals, lead, cfg, exposure=None, *, include_station=True):
    grid = prepared.copy()
    grid['lead_hours'] = lead
    grid['valid_time'] = grid.issue_time + pd.to_timedelta(grid.lead_hours, unit='h')
    local = grid.valid_time.dt.tz_convert(IST)
    grid['hour'] = local.dt.hour
    grid['day_of_week'] = local.dt.dayofweek
    first = pd.to_datetime(dict(year=local.dt.year, month=min(cfg['season_months']), day=1))
    grid['day_of_season'] = (local.dt.tz_localize(None).dt.normalize() - first).dt.days
    conditions = weather.at(grid.lat, grid.lon, pd.DatetimeIndex(grid.valid_time))
    grid[FIELDS] = conditions
    if include_station:
        grid = pd.concat([grid, arrival_features(grid, arrivals, cfg)], axis=1)
    if exposure is not None:
        grid = pd.concat([grid, exposure.features(grid)], axis=1)
    if pm25 is not None:
        index = pd.MultiIndex.from_frame(grid[['station_id', 'valid_time']])
        grid['target'] = pm25.set_index(['station_id', 'timestamp']).pm25.reindex(index).to_numpy()
    return grid

def build():
    cfg = config()
    fires, stations = load('fires'), load('stations')
    if stations.empty:
        raise RuntimeError('No stations meet OpenAQ training coverage. CPCB fallback requires approval.')
    clusters = cluster_fires(fires, cfg)
    save(clusters, 'clusters')
    weather = Weather(load('weather'))
    arrivals = parcel_arrivals(clusters, stations, weather, cfg)
    save(arrivals, 'parcel_arrivals')
    from smoketrail.model import make_training_table

    save(make_training_table(cfg, stations, load('pm25'), fires, weather, arrivals), 'training')
    print(f'Built {len(clusters):,} fire clusters and {len(arrivals):,} station arrivals.', flush=True)

if __name__ == '__main__':
    build()
