import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from tqdm import tqdm
from smoketrail.settings import config, load
from smoketrail.data.weather import Weather

EARTH_KM = 6371.0088
HOUR = pd.Timedelta(hours=1)
CLUSTER_FIELDS = ['cluster_id', 'day', 'available_at', 'lat', 'lon', 'frp', 'fire_count']
ARRIVAL_FIELDS = CLUSTER_FIELDS + ['station_id', 'release', 'arrival', 'travel_hours']

def cluster_fires(fires, cfg):
    rows = []
    for day, group in fires.groupby(fires.timestamp.dt.floor('D')):
        coords = group[['latitude', 'longitude']].to_numpy()
        labels = DBSCAN(eps=cfg['fire_cluster_radius_km'] / EARTH_KM, min_samples=1,
                        metric='haversine', algorithm='ball_tree').fit_predict(np.radians(coords))
        for label, cluster in group.groupby(labels):
            rows.append((f'{day:%Y%m%d}-{label}', day, day + pd.Timedelta(days=1),
                         cluster.latitude.mean(), cluster.longitude.mean(), cluster.frp.sum(), len(cluster)))
    return pd.DataFrame(rows, columns=CLUSTER_FIELDS)

def move(lat, lon, east, north):
    distance = np.hypot(east, north) / EARTH_KM
    bearing = np.arctan2(east, north)
    y, x = np.radians(lat), np.radians(lon)
    new_y = np.arcsin(np.sin(y)*np.cos(distance) + np.cos(y)*np.sin(distance)*np.cos(bearing))
    new_x = x + np.arctan2(np.sin(bearing)*np.sin(distance)*np.cos(y),
                          np.cos(distance) - np.sin(y)*np.sin(new_y))
    return np.degrees(new_y), (np.degrees(new_x) + 180) % 360 - 180

def segment_distance(lat, lon, last_lat, last_lon, stations):
    # Local tangent plane for matching a short hourly segment near Delhi.
    station_lat = stations.lat.to_numpy()
    station_lon = stations.lon.to_numpy()
    lon_factor = EARTH_KM * np.pi / 180 * np.cos(np.radians(station_lat))
    lat_factor = EARTH_KM * np.pi / 180
    x = (last_lon[:, None] - station_lon) * lon_factor
    y = (last_lat[:, None] - station_lat) * lat_factor
    dx = (lon - last_lon)[:, None] * lon_factor
    dy = (lat - last_lat)[:, None] * lat_factor
    length2 = dx**2 + dy**2
    fraction = np.divide(-(x*dx + y*dy), length2, out=np.zeros_like(x), where=length2 > 0).clip(0, 1)
    return np.hypot(x + fraction*dx, y + fraction*dy)

def trace(parcels, stations, wind, cfg):
    if parcels.empty or stations.empty:
        return pd.DataFrame(columns=ARRIVAL_FIELDS)
    lat, lon = parcels[['lat', 'lon']].to_numpy(float).T
    release = pd.DatetimeIndex(parcels.release)
    seen = np.zeros((len(parcels), len(stations)), dtype=bool)
    found = []
    for age in range(cfg['max_advection_hours'] + 1):
        last_lat, last_lon = lat, lon
        if age:
            east, north = wind.wind(lat, lon, release + (age - 1)*HOUR, cfg['wind_10m_weight'])
            lat, lon = move(lat, lon, east, north)
        hits = segment_distance(lat, lon, last_lat, last_lon, stations) <= cfg['station_match_radius_km']
        parcel_idx, station_idx = np.nonzero(hits & ~seen)
        if len(parcel_idx):
            found.append(parcels.iloc[parcel_idx].assign(
                station_id=stations.station_id.to_numpy()[station_idx],
                arrival=release[parcel_idx] + age*HOUR, travel_hours=age))
        seen |= hits
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=ARRIVAL_FIELDS)

def parcel_arrivals(clusters, stations, wind, cfg):
    output = []
    batches = clusters.groupby(clusters.day.dt.strftime('%Y-%m') if len(clusters) else 'day')
    for _, batch in tqdm(batches, desc='Advecting parcel months', disable=len(clusters) < 100):
        parcels = batch.loc[batch.index.repeat(24)].copy()
        parcels['release'] = parcels.day + pd.to_timedelta(np.tile(np.arange(24), len(batch)), unit='h')
        matches = trace(parcels, stations, wind, cfg)
        if not matches.empty:
            output.append(matches)
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=ARRIVAL_FIELDS)

def estimate_travel_time(cluster_lat, cluster_lon, station_id, start_time, *, wind=None, stations=None, cfg=None):
    cfg = config() if cfg is None else cfg
    stations = load('stations') if stations is None else stations
    wind = Weather(load('weather')) if wind is None else wind
    release = pd.to_datetime(start_time, utc=True).floor('h')
    parcel = pd.DataFrame([{'lat': cluster_lat, 'lon': cluster_lon, 'release': release}])
    result = trace(parcel, stations.loc[stations.station_id.eq(station_id)], wind, cfg)
    return None if result.empty else float(result.travel_hours.median())
