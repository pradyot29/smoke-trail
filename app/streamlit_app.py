from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from app.ui import components as ui
from app.ui.narrative import build_story
from app.ui.styles import install
from smoketrail.dashboard import latest_observed
from smoketrail.settings import IST, PUBLIC

st.set_page_config(page_title='Smoke Trail | Delhi Smoke & AQI',page_icon='🌬️',layout='wide',initial_sidebar_state='collapsed')
install()

@st.cache_data(ttl=300)
def public_data():
    forecast,observations,fires,arrivals,stations = (pd.read_parquet(PUBLIC/f'{name}.parquet') for name in (
        'latest_forecast','recent_observations','recent_fires','parcel_arrivals_recent','stations'))
    weather = json.loads((PUBLIC/'weather_now.json').read_text(encoding='utf-8'))
    weather = pd.DataFrame(weather['data'],columns=weather['columns'])
    weather['timestamp'] = pd.to_datetime(weather.timestamp,utc=True)
    status = json.loads((PUBLIC/'status.json').read_text(encoding='utf-8'))
    return forecast,observations,fires,arrivals,stations,weather,status

@st.cache_data(ttl=1800,max_entries=8)
def replay_event(day):
    issue = pd.Timestamp(day,tz=IST).tz_convert('UTC').ceil('h')
    h = pd.Timedelta(hours=1)
    path = PUBLIC/'replay.parquet'
    def window(kind,fields,time,lo,hi):
        return pd.read_parquet(path,columns=fields,
                              filters=[('kind','==',kind),(time,'>=',lo),(time,'<=',hi)])
    forecast = pd.read_parquet(path,columns=['station_id','issue_time','valid_time','generated_at','pm25',
                               'p10','p90','actual'],filters=[('kind','==','forecast'),('issue_time','==',issue)])
    fires = window('fires',['timestamp','latitude','longitude','frp'],'timestamp',issue-72*h,issue)
    arrivals = window('arrivals',['station_id','cluster_id','lat','lon','frp','release','available_at',
                                 'arrival','travel_hours'],'arrival',issue,issue+48*h)
    weather = window('weather',['timestamp','lat','lon','temperature_2m','relative_humidity_2m','wind_speed_10m',
                               'wind_direction_10m','boundary_layer_height'],'timestamp',issue-3*h,issue+49*h)
    observations = window('observations',['station_id','timestamp','pm25'],'timestamp',issue-48*h,issue)
    return issue,forecast,fires,arrivals,weather,observations

def station_outlook(story,observations,stations):
    station = ui.pick_station(stations,'forecast-station')
    if station is None or story.forecast.empty:
        return
    forecast = story.forecast[story.forecast.station_id.eq(station)]
    observed = latest_observed(observations,story.as_of)
    observed = observed[observed.station_id.eq(station)] if len(observed) else observed
    if observed.empty:
        st.caption('OpenAQ has no observations for this station in the past 48 hours.')
    if len(forecast):
        ui.station_chart(forecast,observed)

def travel_outlook(story,stations):
    station = ui.pick_station(stations,'travel-station')
    matches = story.arrivals[story.arrivals.station_id.eq(station)] if len(story.arrivals) else story.arrivals
    if matches.empty:
        st.info('No incoming smoke parcels are available for this station in the forecast window.')
        return
    groups = matches.groupby('cluster_id').agg(first_arrival=('arrival','min'),travel_hours=('travel_hours','median'),
        matched_parcels=('arrival','size'),cluster_frp=('frp','first')).sort_values('first_arrival')
    groups['first_arrival_ist'] = ui.local(groups.pop('first_arrival')).dt.strftime('%a %I:%M %p')
    st.dataframe(groups.reset_index(drop=True),use_container_width=True)
    by_hour = matches.assign(arrival_ist=ui.local(matches.arrival)).groupby('arrival_ist').frp.sum()
    st.bar_chart(by_hour,x_label='Arrival time (IST)',y_label='Matched parcel FRP (MW)')

def history_outlook(stations,scale):
    day = st.date_input('Replay event date',value=date(2025,11,1),
                        min_value=date(2025,10,1),max_value=date(2026,11,30))
    st.caption('October and November events use archived weather as the forecast proxy. '
               '2025 is the validation season and 2026 is the holdout season.')
    station = ui.pick_station(stations,'replay-station')
    if day.month not in (10,11):
        st.info('Select an October or November date.')
        return
    if st.button('Run replay',disabled=station is None):
        st.session_state['active_replay'] = day
    if st.session_state.get('active_replay')!=day or station is None:
        return
    issue,forecast,fires,arrivals,met,obs = replay_event(day)
    story = build_story(forecast,stations,obs,fires,arrivals,issue,scale)
    if len(story.forecast):
        ui.hero(story,met,issue,'replay',replay=True)
        ui.journey(story,met)
        ui.map_panel(story,stations,met,'replay')
    record = forecast[forecast.station_id.eq(station)]
    if len(record):
        st.subheader('Forecast and observed PM2.5')
        if not record.actual.notna().any():
            st.info('OpenAQ has no recorded observations for this station and replay window.')
        ui.station_chart(record)

scale = 'US' if st.sidebar.toggle('Use US AQI') else 'CPCB'
st.sidebar.header('About')
st.sidebar.caption('Forecasts are experimental. Do not use them for health decisions. Official AQI comes from CPCB. '
                   'Smoke Trail displays an hourly PM2.5 estimate on the selected AQI scale.')

try:
    raw,observations,fires,arrivals,stations,met,status = public_data()
except (FileNotFoundError,ValueError):
    st.error('The public forecast bundle is unavailable.')
    st.stop()

now = pd.Timestamp.now(tz='UTC')
issued = pd.to_datetime(status['updated_at'],utc=True)
ui.branded_header(now,issued)
st.caption('Data refreshes every 3 hours.')
for notice in status.get('failures',{}).values():
    st.caption(notice)
story = build_story(raw,stations,observations,fires,arrivals,now,scale)
home,station,travel,proof,history = st.tabs(['Now & next 48h','Station forecast','Travel Time','Model Proof','Replay'])
with home:
    if len(story.fires)<20:
        st.caption('Off-season outlook · Open the Replay tab for October and November smoke events.')
    if story.forecast.empty:
        st.info('The latest snapshot contains no future forecasts. Check Replay while awaiting an update.')
        ui.journey(story,met)
    else:
        ui.hero(story,met,issued,'live')
        ui.journey(story,met)
        st.subheader('Smoke on the map')
        ui.map_panel(story,stations,met,'live')
        st.subheader('Next 48 hours')
        ui.hourly_strip(story)
        ui.details(story,met)
        st.subheader('Delhi-wide AQI outlook')
        ui.aqi_chart(story)
with station:
    station_outlook(story,observations,stations)
with travel:
    travel_outlook(story,stations)
with proof:
    ui.proof(status.get('model_proof',{}))
with history:
    history_outlook(stations,scale)

st.divider()
st.caption('Data sources · [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) · [OpenAQ](https://openaq.org/) · '
           '[CPCB](https://cpcb.gov.in/) · [Open-Meteo](https://open-meteo.com/) · '
           '[GitHub repository placeholder](https://github.com/YOUR-USERNAME/smoke-trail)')
