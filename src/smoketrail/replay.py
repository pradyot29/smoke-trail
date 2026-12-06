import pandas as pd
from smoketrail.data.weather import Weather
from smoketrail.exposure import SmokeExposure
from smoketrail.features import at_lead, prep, timeline
from smoketrail.model import infer, load_models
from smoketrail.settings import IST, config, load
from smoketrail.transport import HOUR

def replay(day, station_id):
    cfg = config()
    issue = pd.Timestamp(day, tz=IST).tz_convert('UTC').ceil('h')
    stations = load('stations')
    if station_id is not None:
        stations = stations[stations.station_id.eq(station_id)]
    aq = load('pm25')
    if station_id is not None:
        aq = aq[aq.station_id.eq(station_id)]
    fires = load('fires')
    fires = fires[fires.timestamp.between(issue - 73*HOUR, issue, inclusive='left')]
    arrivals = load('parcel_arrivals')
    arrivals = arrivals[arrivals.arrival.between(issue-73*HOUR, issue+52*HOUR) &
                        arrivals.available_at.le(issue)]
    exposure = SmokeExposure(arrivals, cfg)
    if station_id is not None:
        arrivals = arrivals[arrivals.station_id.eq(station_id)]
    wind_data = load('weather')
    wind = Weather(wind_data[wind_data.timestamp.between(issue - 73*HOUR, issue + 49*HOUR)])
    grid = prep(timeline(stations, [issue]), aq, fires, wind, cfg)
    frame = pd.concat([at_lead(grid, aq, wind, arrivals, lead, cfg, exposure)
                       for lead in range(1, cfg['forecast_horizon_hours'] + 1)], ignore_index=True)
    models, metadata = load_models()
    return infer(frame, models, metadata).assign(actual=frame.target)
