"""Build the live and replay stories from observations and parcel matches."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from smoketrail.dashboard import headline_station, latest_future, nearest_forecast
from smoketrail.settings import IST, load
from .aqi import band, display_values, number

FIRE_THRESHOLD = 20
THRESHOLDS = (100,150,200,250,300,350,400)
HOUR = pd.Timedelta(hours=1)

def ist_time(timestamp):
    value = pd.to_datetime(timestamp,utc=True).tz_convert(IST)
    time = value.strftime('%I:%M %p').lstrip('0').replace(':00','')
    return f'{value:%A} {time}'

def station_label(value):
    if not isinstance(value,str) or not any(letter.isalpha() for letter in value):
        raise ValueError('A valid station name is required.')
    short = value.split(',')[0].strip()
    if not any(letter.isalpha() for letter in short):
        raise ValueError('A valid station name is required.')
    return short

def recent_fires(fires, as_of):
    if fires.empty:
        return fires.copy()
    return fires[pd.to_datetime(fires.timestamp,utc=True).between(as_of-72*HOUR,as_of)].copy()

def incoming(arrivals, as_of):
    if arrivals.empty:
        return arrivals.copy()
    return arrivals[arrivals.arrival.gt(as_of) & arrivals.arrival.le(as_of+48*HOUR) &
                    arrivals.release.ge(as_of-72*HOUR) & arrivals.release.le(as_of) &
                    arrivals.available_at.le(as_of) & arrivals.frp.gt(0)].copy()

def source_for(arrivals, station_id, target):
    if arrivals.empty:
        return None
    rows = arrivals[arrivals.station_id.eq(station_id) &
                    arrivals.arrival.between(target-24*HOUR,target+3*HOUR)].copy()
    if rows.empty:
        return None
    rows['contribution'] = rows.frp * np.exp2(-rows.travel_hours/24) * np.exp2(
        -((target-rows.arrival).abs()/HOUR)/6)
    rows = rows[rows.contribution.gt(0)].sort_values('contribution',ascending=False)
    if rows.empty:
        return None
    strongest = np.searchsorted(rows.contribution.cumsum().to_numpy(),rows.contribution.sum()/2)+1
    leading = rows.iloc[:strongest]
    cluster = leading.groupby('cluster_id').contribution.sum().idxmax()
    origin = leading[leading.cluster_id.eq(cluster)].iloc[0]
    return {'hours':int(np.floor(leading.travel_hours.median()+.5)),
            'lat':float(origin.lat),'lon':float(origin.lon),'cluster_id':cluster}

def forecast_sentence(row, matches, fire_count):
    name = station_label(row['name'])
    aqi = row['aqi']
    when = ist_time(row.valid_time)
    source = source_for(matches,row.station_id,row.valid_time)
    if fire_count >= FIRE_THRESHOLD and source is not None:
        floor = max((threshold for threshold in THRESHOLDS if aqi > threshold),default=None)
        level = f'above {floor}' if floor is not None else f'around {number(aqi)}'
        return (f'Expect AQI {level} in {name} by {when}, because smoke from fires about '
                f'{source["hours"]} hours upwind is on its way.')
    if fire_count < FIRE_THRESHOLD:
        return (f'Expect AQI around {number(aqi)} in {name} by {when}, likely driven mostly by local '
                'sources and weather, since few fires are burning upwind.')
    return (f'Expect AQI around {number(aqi)} in {name} by {when}, likely driven mostly by local '
            'sources and weather. The model shows no matching incoming smoke for this station and time.')

@dataclass
class Story:
    forecast: pd.DataFrame
    observations: pd.DataFrame
    fires: pd.DataFrame
    arrivals: pd.DataFrame
    as_of: pd.Timestamp
    scale: str

    @property
    def worst(self):
        return headline_station(self.forecast)

    @property
    def first_arrival(self):
        return self.arrivals.arrival.min() if len(self.arrivals) else None

    @property
    def hourly(self):
        if self.forecast.empty:
            return pd.DataFrame()
        return self.forecast.groupby('valid_time',as_index=False).agg(
            aqi=('aqi','median'),aqi_low=('aqi_low','median'),aqi_high=('aqi_high','median'))

    @property
    def best_time(self):
        hourly = self.hourly
        return hourly.loc[hourly.aqi.idxmin(),'valid_time'] if len(hourly) else None

    @property
    def peak_arrival(self):
        if self.arrivals.empty:
            return None
        unique = self.arrivals.sort_values('arrival').drop_duplicates(['cluster_id','release'])
        return unique.groupby('arrival').frp.sum().idxmax()

    @property
    def right_now(self):
        row = self.worst
        if not self.observations.empty:
            matched = self.observations[self.observations.station_id.eq(row.station_id)] if row is not None else self.observations.iloc[:0]
            if matched.empty:
                matched = self.observations.nlargest(1,'aqi')
            if len(matched):
                obs = matched.iloc[-1]
                age = (self.as_of-obs.timestamp)/HOUR
                prefix = 'Right now AQI is' if age<3 else 'Latest reported AQI was'
                category = band(obs.aqi,self.scale)[0].lower()
                return (f'{prefix} {number(obs.aqi)} at {station_label(obs["name"])} ({category}), '
                        f'with {len(self.fires):,} fire detections in the upwind region over the last 72 hours.')
        return f'Current AQI is unavailable. Satellites detected {len(self.fires):,} fires upwind in the last 72 hours.'

    def at(self, hours):
        return nearest_forecast(self.forecast,self.as_of+hours*HOUR)

def build_story(forecast, stations, observations, detections, arrivals, as_of, scale='CPCB'):
    from smoketrail.dashboard import join_station_names, latest_observed

    as_of = pd.to_datetime(as_of,utc=True)
    future = display_values(latest_future(forecast,stations,as_of),scale)
    if len(future):
        future.name.map(station_label)
    observed = latest_observed(observations,as_of)
    if len(observed):
        observed = observed.dropna(subset=['pm25']).drop_duplicates('station_id',keep='last')
        observed = display_values(join_station_names(observed,stations),scale)
        observed = observed.dropna(subset=['aqi'])
        observed.name.map(station_label)
    return Story(future,observed,recent_fires(detections,as_of),incoming(arrivals,as_of),as_of,scale)

def latest_story(as_of, scale='CPCB'):
    def optional(name):
        try:
            return load(name)
        except FileNotFoundError:
            return pd.DataFrame()
    return build_story(optional('latest_forecast'),optional('stations'),optional('latest_observations'),
                       optional('latest_fires'),optional('latest_arrivals'),as_of,scale)
