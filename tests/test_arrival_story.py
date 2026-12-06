import pandas as pd
import pytest

from app.ui.aqi import band, to_aqi
from app.ui.narrative import build_story, forecast_sentence, source_for, station_label

ISSUE = pd.Timestamp('2026-12-06T00:30:00Z')
VALID = ISSUE + pd.Timedelta(hours=48)
STATIONS = pd.DataFrame({'station_id':[1],'name':['Anand Vihar, Delhi']})

def forecast():
    return pd.DataFrame([dict(station_id=1,name=2025,pm25=190,p10=100,p90=240,
                              valid_time=VALID,generated_at=ISSUE)])

def detections(count):
    return pd.DataFrame({'timestamp':[ISSUE]*count})

def arrivals():
    return pd.DataFrame([dict(station_id=1, cluster_id='source', lat=30., lon=75.,
                              release=ISSUE, available_at=ISSUE,
                              arrival=VALID, frp=1000, travel_hours=34),
                         dict(station_id=1, cluster_id='weaker', lat=29., lon=74.,
                              release=ISSUE, available_at=ISSUE,
                              arrival=VALID, frp=5, travel_hours=10)])

def test_cpcb_and_us_breakpoints():
    assert to_aqi([30,31,60,61,90,91,120,121,250,251,380,500]).tolist()==[
        50,51,100,101,200,201,300,301,400,401,500,500]
    assert to_aqi([9,9.1,35.4,35.5,225.4,225.5,325.4],'US').tolist()==[
        50,51,100,101,300,301,500]
    assert band(212)[0]=='Poor'

@pytest.mark.parametrize('bad',[2025,'2025','2025, Delhi',None,''])
def test_invalid_station_never_enters_headline(bad):
    with pytest.raises(ValueError,match='station name'):
        station_label(bad)
    with pytest.raises(ValueError,match='station name'):
        build_story(forecast(),STATIONS.assign(name=bad),pd.DataFrame(),detections(20),arrivals(),ISSUE)

def test_strong_parcel_provenance_and_fire_gate():
    story = build_story(forecast(),STATIONS,pd.DataFrame(),detections(25),arrivals(),ISSUE)
    assert source_for(story.arrivals,1,VALID)['hours']==34
    assert forecast_sentence(story.worst,story.arrivals,len(story.fires)) == (
        'Expect AQI above 350 in Anand Vihar by Tuesday 6 AM, because smoke from fires about 34 hours upwind is on its way.')
    assert 'few fires' in forecast_sentence(story.worst,story.arrivals,19)
    assert 'no matching' in forecast_sentence(story.worst,pd.DataFrame(),25)

def test_future_detections_and_unavailable_clusters_are_excluded():
    story = build_story(forecast(),STATIONS,pd.DataFrame(),detections(25).assign(timestamp=VALID),
                        arrivals().assign(available_at=ISSUE+pd.Timedelta(hours=1)),ISSUE)
    assert story.fires.empty and story.arrivals.empty
    assert story.worst['name']=='Anand Vihar, Delhi'

def test_narrative_requires_twenty_recent_detections_and_positive_parcel_frp():
    older = ISSUE - pd.Timedelta(hours=73)
    future = ISSUE + pd.Timedelta(hours=1)
    mixed = pd.concat([detections(19),pd.DataFrame({'timestamp':[older,future]})],ignore_index=True)
    quiet = build_story(forecast(),STATIONS,pd.DataFrame(),mixed,arrivals(),ISSUE)
    assert len(quiet.fires)==19
    quiet_sentence = forecast_sentence(quiet.worst,quiet.arrivals,len(quiet.fires))
    assert 'local sources and weather' in quiet_sentence
    assert 'because smoke from fires' not in quiet_sentence
    active = build_story(forecast(),STATIONS,pd.DataFrame(),detections(20),arrivals(),ISSUE)
    assert 'because smoke from fires' in forecast_sentence(active.worst,active.arrivals,len(active.fires))
    no_contribution = build_story(forecast(),STATIONS,pd.DataFrame(),detections(40),
                                  arrivals().assign(frp=[0.,-5.]),ISSUE)
    assert no_contribution.arrivals.empty
    text = forecast_sentence(no_contribution.worst,no_contribution.arrivals,len(no_contribution.fires))
    assert 'local sources and weather' in text
    assert 'because smoke from fires' not in text
