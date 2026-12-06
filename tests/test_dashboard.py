import pandas as pd
import pytest

from smoketrail.dashboard import format_headline, headline_station, latest_future, nearest_forecast

NOW = pd.Timestamp('2026-12-06T06:00:00Z')
SITES = pd.DataFrame({'station_id':[1,2], 'name':['Anand Vihar, Delhi - DPCC','ITO, Delhi']})

def row(station_id, offset, pm25, issued=NOW, name=2025):
    return dict(station_id=station_id, name=name, valid_time=NOW+pd.Timedelta(hours=offset),
                generated_at=issued, pm25=pm25, p10=90, p90=210, category='Very Poor')

def test_headline_joins_station_and_ignores_series_index_and_old_rows():
    data = pd.DataFrame([row(1,-1,500), row(2,0,400), row(2,3,900,NOW-pd.Timedelta(hours=1)),
                         row(1,49,800), row(2,12,100), row(1,48,149)], index=[2025]*6)
    future = latest_future(data,SITES,NOW.tz_convert('Asia/Kolkata'))
    assert len(future) == 2
    winner = headline_station(future)
    assert winner['station_id'] == 1
    assert format_headline(winner) == (
        'Worst air expected: Anand Vihar, Tuesday 11:30 AM IST, '
        'PM2.5 about 149 (very poor), likely range 90 to 210.')
    assert nearest_forecast(future,NOW+pd.Timedelta(hours=48)).station_id.tolist() == [1]

@pytest.mark.parametrize('label',[2025,'2025',None,''])
def test_bad_canonical_name_fails(label):
    bad = pd.DataFrame({'station_id':[1],'name':[label]})
    with pytest.raises(ValueError, match='station name'):
        latest_future(pd.DataFrame([row(1,1,100)]),bad,NOW)

def test_missing_station_join_fails():
    with pytest.raises(ValueError, match='station name'):
        latest_future(pd.DataFrame([row(5,1,100)]),SITES,NOW)
