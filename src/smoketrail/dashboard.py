"""Time filtering and station labels for the live dashboard."""
import numpy as np
import pandas as pd

from smoketrail.settings import IST

def join_station_names(rows, stations):
    canonical = stations[['station_id', 'name']].copy()
    if canonical.station_id.duplicated().any():
        raise ValueError('Duplicate station ID in station metadata.')
    out = rows.drop(columns='name', errors='ignore').merge(canonical, how='left', on='station_id',
                                                            validate='many_to_one')
    valid = out.name.map(lambda value: isinstance(value, str) and any(c.isalpha() for c in value))
    if not valid.all():
        ids = out.loc[~valid, 'station_id'].drop_duplicates().tolist()
        raise ValueError(f'Missing or numeric station name for station IDs {ids}.')
    return out

def latest_future(rows, stations, now):
    if rows.empty:
        return rows.copy()
    now = pd.to_datetime(now, utc=True)
    rows = rows.copy()
    rows['generated_at'] = pd.to_datetime(rows.generated_at, utc=True)
    rows['valid_time'] = pd.to_datetime(rows.valid_time, utc=True)
    latest = rows[rows.generated_at.eq(rows.generated_at.max())].copy()
    latest['pm25'] = pd.to_numeric(latest.pm25, errors='coerce')
    valid = latest.valid_time.gt(now) & latest.valid_time.le(now + pd.Timedelta(hours=48))
    valid &= np.isfinite(latest.pm25)
    return join_station_names(latest[valid], stations).sort_values('valid_time')

def format_headline(row):
    # A pandas Series uses .name for its index label, even with a named field.
    name = row['name']
    if not isinstance(name, str) or not any(c.isalpha() for c in name):
        raise ValueError('A station name is required for the forecast headline.')
    local = pd.to_datetime(row['valid_time'], utc=True).tz_convert(IST)
    hour = local.strftime('%I:%M %p').lstrip('0')
    category = str(row['category']).lower()
    return (f"Worst air expected: {name.split(',')[0].strip()}, {local:%A} {hour} IST, "
            f"PM2.5 about {row['pm25']:.0f} ({category}), "
            f"likely range {row['p10']:.0f} to {row['p90']:.0f}.")

def headline_station(future):
    if future.empty:
        return None
    return future.sort_values(['pm25', 'valid_time', 'station_id'],
                              ascending=[False, True, True]).iloc[0]

def nearest_forecast(future, when):
    if future.empty:
        return future.copy()
    desired = pd.to_datetime(when, utc=True)
    times = pd.DatetimeIndex(future.valid_time.unique()).sort_values()
    chosen = times[np.argmin(abs(times - desired))]
    if abs(chosen - desired) > pd.Timedelta(minutes=90):
        return future.iloc[:0]
    return future[future.valid_time.eq(chosen)].copy()

def latest_observed(rows, now):
    if rows.empty:
        return rows.copy()
    now = pd.to_datetime(now, utc=True)
    data = rows.copy()
    data['timestamp'] = pd.to_datetime(data.timestamp, utc=True)
    return data.loc[data.timestamp.between(now-pd.Timedelta(hours=48), now)].sort_values('timestamp')
