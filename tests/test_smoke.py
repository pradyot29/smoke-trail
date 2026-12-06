import numpy as np
import pandas as pd
import pytest

from smoketrail.data.weather import FIELDS, Weather
from smoketrail.features import arrival_features, at_lead, prep, timeline
from smoketrail.live import aqi_category
from smoketrail.settings import config, season_bounds
from smoketrail.transport import HOUR, cluster_fires, estimate_travel_time, move, trace

START = pd.Timestamp('2025-10-10T00:00:00Z')

class EastWind:
    def wind(self, lat, lon, times, weight):
        return np.full(len(lat), 30.), np.zeros(len(lat))

def station(lat=0., lon=0.):
    return pd.DataFrame([dict(station_id=7, name='Test station', lat=lat, lon=lon)])

def test_cluster_by_distance_and_day():
    fires = pd.DataFrame(dict(latitude=[28., 28.01, 30., 28.], longitude=[76.]*4,
                              frp=[1., 2., 4., 8.], timestamp=[START]*3 + [START+24*HOUR]))
    result = cluster_fires(fires, config())
    assert sorted(result.frp) == [3., 4., 8.]
    assert sorted(result.fire_count) == [1, 1, 2]
    assert (result.available_at > result.day).all()

def test_advection_constant_wind():
    lat, lon = move(np.array([0.]), np.array([0.]), np.array([300.]), np.array([0.]))
    cfg = dict(config(), station_match_radius_km=0.1)
    got = estimate_travel_time(0, 0, 7, START, stations=station(lat[0], lon[0]), wind=EastWind(), cfg=cfg)
    assert got == 10

def test_arrival_matches_crossing_once():
    parcels = pd.DataFrame([dict(lat=0., lon=0., release=START)])
    _, lon = move(np.array([0.]), np.array([0.]), np.array([15.]), np.array([0.]))
    result = trace(parcels, station(0, lon[0]), EastWind(), dict(config(), station_match_radius_km=0.1))
    assert result.travel_hours.tolist() == [1]
    assert result.arrival.tolist() == [START + HOUR]
    assert trace(parcels, station(2, lon[0]), EastWind(), config()).empty

def test_future_pollution_and_fires_do_not_enter_features():
    cfg = config()
    wind = Weather(pd.DataFrame([dict(timestamp=START+48*HOUR, lat=0., lon=0.,
                                      **dict.fromkeys(FIELDS, 1.))]))
    grid = timeline(station(), [START])
    pm25 = pd.DataFrame(dict(station_id=[7, 7, 7],
                            timestamp=[START-HOUR, START, START+48*HOUR], pm25=[7., 10., 99.]))
    fires = pd.DataFrame(columns=['timestamp'])
    arrivals = pd.DataFrame(dict(station_id=[7, 7], available_at=[START, START+HOUR],
                                 arrival=[START+48*HOUR]*2, travel_hours=[36, 36], frp=[14., 1000.]))
    result = at_lead(prep(grid, pm25, fires, wind, cfg), pm25, wind, arrivals, 48, cfg)
    assert result.pm25_now.iloc[0] == 10
    assert result.pm25_lag_1h.iloc[0] == 7
    assert result.pm25_mean_3h.iloc[0] == 8.5
    assert result.target.iloc[0] == 99
    assert result.arrival_frp_36_48h.iloc[0] == 14
    assert result.wind_speed_10m.iloc[0] == 1
    future = pm25.assign(pm25=[7., 10., 10000.])
    alternative = at_lead(prep(grid, future, fires, wind, cfg), future, wind, arrivals, 48, cfg)
    pd.testing.assert_frame_equal(result.drop(columns='target'), alternative.drop(columns='target'))

def test_arrival_window_and_last_bin():
    cfg = config()
    grid = timeline(station(), [START]).assign(valid_time=START+48*HOUR)
    arrivals = pd.DataFrame(dict(station_id=[7]*3, available_at=[START]*3,
                                 arrival=[START+45*HOUR, START+51*HOUR, START+52*HOUR],
                                 travel_hours=[48, 72, 48], frp=[2, 3, 400]))
    result = arrival_features(grid, arrivals, cfg)
    assert result.iloc[0].sum() == 5

@pytest.mark.parametrize(('value', 'category'), [(0, 'Good'), (30, 'Good'), (31, 'Satisfactory'),
    (60, 'Satisfactory'), (90, 'Moderate'), (120, 'Poor'), (250, 'Very Poor'),
    (250.01, 'Severe'), (float('nan'), 'Unavailable')])
def test_aqi_category(value, category):
    assert aqi_category(value) == category

def test_season_uses_delhi_dates():
    start, end = season_bounds(2026, config())
    assert start == pd.Timestamp('2026-09-30T18:30:00Z')
    assert end == pd.Timestamp('2026-11-30T18:30:00Z')


def test_trajectory_stops_when_wind_is_missing():
    class MissingWind(EastWind):
        def wind(self, lat, lon, times, weight):
            return np.where(times == START, 30.0, np.nan), np.zeros(len(lat))
    parcels = pd.DataFrame([dict(lat=0.0, lon=0.0, release=START)])
    _, lon = move(np.array([0.0]), np.array([0.0]), np.array([60.0]), np.array([0.0]))
    result = trace(parcels, station(0.0, lon[0]), MissingWind(),
                   dict(config(), station_match_radius_km=0.1))
    assert result.empty
