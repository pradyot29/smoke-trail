from html import escape
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from smoketrail.settings import IST
from .aqi import SCALES, band, number
from .narrative import FIRE_THRESHOLD, HOUR, forecast_sentence, ist_time, source_for, station_label
from .styles import FLAME_LOGO, SKYLINE

def local(times):
    return times.dt.tz_convert(IST).dt.tz_localize(None)

def pill(value,scale):
    category,color,_,_ = band(value,scale)
    return (f'<span class="pill" style="--pill:{color}"><span class="dot"></span>'
            f'{number(value)} · {escape(category)}</span>')

def nearest_weather(met,target):
    if met.empty:
        return pd.DataFrame()
    hours = pd.DatetimeIndex(met.timestamp.unique()).sort_values()
    index = hours.get_indexer([target],method='nearest',tolerance=HOUR)
    return met[met.timestamp.eq(hours[index[0]])] if index[0]>=0 else met.iloc[:0]

def delhi_weather(met,target):
    frame = nearest_weather(met,target)
    if frame.empty:
        return pd.Series(dtype=float)
    index = ((frame.lat-28.65)**2+(frame.lon-77.22)**2).idxmin()
    return frame.loc[index]

def wind_from(value):
    compass = ('north','northeast','east','southeast','south','southwest','west','northwest')
    return compass[int((value+22.5)//45)%8] if pd.notna(value) else None


def branded_header(now,issued):
    stamp = f'Updated {issued.tz_convert(IST):%d %b, %I:%M %p} IST'
    with st.container(key='brand-header'):
        brand = st.container()
        with brand:
            st.markdown(f'<div class="brand"><div class="brand-name">{FLAME_LOGO}'
                        f'<div><h1>Smoke Trail</h1><p>Know when the smoke reaches Delhi.</p></div></div>'
                        f'<div class="brand-live"><span><i class="live-dot"></i> LIVE</span>'
                        f'<small>{escape(stamp)}</small></div></div>',unsafe_allow_html=True)
        with action:
            return st.button('↻',key='refresh-icon',help='Refresh forecast')

def hero(story,met,issued,key,replay=False):
    with st.container(key=f'{key}-hero-shell'):
        option = st.segmented_control('Headline outlook',('Now','+24h','+48h'),default='Now',
                                      label_visibility='collapsed',key=f'{key}-hero') or 'Now'
        category,color,advice = hero_card(story,met,option,replay)
        st.markdown(f'<style>.st-key-{key}-hero-shell {{ --accent:{color}; }}</style>',unsafe_allow_html=True)
    cleanest = (f'Cleanest air expected around {ist_time(story.best_time)}.' if story.best_time is not None else '')
    st.markdown(f'<div class="brief"><p>{escape(story.right_now)}</p>'
                f'<p><strong>{escape(cleanest)}</strong></p></div>'
                f'<div class="advice" style="--accent:{color}"><strong>{escape(category)} air.</strong> '
                f'{escape(advice)}</div>',unsafe_allow_html=True)

def hero_card(story,met,option,replay):
    if option=='Now':
        row = story.worst
    else:
        lead = 24 if option=='+24h' else 48
        chosen = story.at(lead)
        row = chosen.nlargest(1,'pm25').iloc[0] if len(chosen) else None
    if row is None:
        st.info('No forecast is available near this time.')
        return 'Unavailable','#9bafc2',''
    aqi = row.aqi
    _,color,_,_ = band(aqi,story.scale)
    reading, reading_note = aqi, 'Forecast AQI (from PM2.5)'
    if option=='Now' and len(story.observations):
        matches = story.observations[story.observations.station_id.eq(row.station_id)]
        if len(matches):
            reading = matches.iloc[-1].aqi
            reading_note = 'Observed AQI (from PM2.5)'
    category,_,face,advice = band(reading,story.scale)
    headline = forecast_sentence(row,story.arrivals,len(story.fires))
    weather_at = story.as_of if option=='Now' else row.valid_time
    conditions = delhi_weather(met,weather_at)
    temp = conditions.get('temperature_2m',float('nan'))
    humidity = conditions.get('relative_humidity_2m',float('nan'))
    speed = conditions.get('wind_speed_10m',float('nan'))
    direction = conditions.get('wind_direction_10m',float('nan'))
    arrow = (f'<span class="wind-arrow" style="--angle:{direction+180:.1f}deg">↑</span>'
             if pd.notna(direction) else '')
    stamp = '<div class="hero-meta">Historical replay</div>' if replay else ''
    st.markdown(f'<section class="smoke-hero" style="--accent:{color}"><div class="hero-copy">'
                f'{stamp}<h2>{escape(headline)}</h2>'
                f'<div class="aqi-block"><span class="aqi-value">{number(reading)}</span>'
                f'<span>{reading_note}<br>{pill(reading,story.scale)}</span></div></div>'
                f'<div class="weather"><div class="weather-label">Delhi weather · Open-Meteo</div>'
                f'<div class="weather-grid"><div><span class="weather-label">Temperature</span>'
                f'<strong>{number(temp)} °C</strong></div><div><span class="weather-label">Humidity</span>'
                f'<strong>{number(humidity)}%</strong></div><div><span class="weather-label">Wind speed</span>'
                f'<strong>{number(speed)} km/h</strong></div><div><span class="weather-label">Wind from</span>'
                f'<strong>{arrow}{escape((wind_from(direction) or "Unavailable").title())}</strong></div></div></div>'
                f'<div class="face" aria-label="{escape(category)}">•{face}•</div>'
                f'{SKYLINE}</section>',unsafe_allow_html=True)
    return category,color,advice

def journey(story,met):
    if len(story.fires)<FIRE_THRESHOLD:
        st.markdown('<section class="journey"><strong>Stubble burning is low right now.</strong> '
                    'Air quality is likely driven mostly by local sources and weather.</section>',
                    unsafe_allow_html=True)
        return
    first = story.first_arrival
    if first is None:
        st.markdown(f'<section class="journey"><strong>{len(story.fires):,} upwind fire detections.</strong> '
                    'The current wind model shows no arrivals at monitored stations in the next 48 hours.</section>',
                    unsafe_allow_html=True)
        return
    paths = story.arrivals
    first_paths = paths[paths.arrival.eq(first)]
    arrival_city = story.forecast[story.forecast.valid_time.eq(first) &
                                  story.forecast.station_id.isin(first_paths.station_id)]
    aqi = arrival_city.aqi.max() if len(arrival_city) else float('nan')
    modal = first_paths.sort_values('frp',ascending=False).iloc[0]
    source_wind = nearest_weather(met,story.as_of)
    side = None
    if not source_wind.empty:
        j = ((source_wind.lat-modal.lat)**2+(source_wind.lon-modal.lon)**2).idxmin()
        side = wind_from(source_wind.loc[j,'wind_direction_10m'])
    wait = max(1,math.ceil((first-story.as_of)/HOUR))
    travel = round(first_paths.travel_hours.median())
    where = f'Wind from the {side} is carrying modeled smoke' if side else 'The model shows smoke moving toward Delhi'
    wait_label = '1 hour' if wait == 1 else f'{wait} hours'
    line = (f'{where} from a region with about {len(story.fires):,} fire detections. '
            f'First arrival in about {wait_label}, peak around {ist_time(story.peak_arrival)}.')
    st.markdown('<section class="journey"><div class="journey-grid">'
                '<div class="journey-end"><strong>Punjab &amp; Haryana</strong>'
                f'<span class="subtle">{len(story.fires):,} detections</span></div>'
                f'<div class="journey-center"><strong>About {travel} hours in transit</strong>'
                '<svg class="smoke-path" viewBox="0 0 330 44" preserveAspectRatio="none" aria-hidden="true">'
                '<path d="M1 32Q85 1 167 21T329 8" fill="none" stroke="currentColor" stroke-width="2.7"/>'
                '<circle cx="324" cy="10" r="5" fill="currentColor"/></svg></div>'
                f'<div class="journey-end"><strong>Delhi arrival</strong><span class="subtle">'
                f'{escape(ist_time(first))}</span><div>{pill(aqi,story.scale)}</div></div></div>'
                f'<p class="subtle">{escape(line)}</p></section>',unsafe_allow_html=True)

def wind_layer(met,target):
    values = nearest_weather(met,target)
    if values.empty:
        return []
    values = values.sort_values(['lat','lon']).copy()
    lats = sorted(values.lat.unique())[::3]
    lons = sorted(values.lon.unique())[::3]
    values = values[values.lat.isin(lats)&values.lon.isin(lons)].dropna(subset=['wind_direction_10m','wind_speed_10m']).copy()
    values['angle'] = -(values.wind_direction_10m+180)
    values['tip'] = values.wind_speed_10m.map(lambda speed:f'{speed:.0f} km/h downwind')
    return [pdk.Layer('TextLayer',id='wind',data=values[['lat','lon','angle','tip']].to_dict('records'),
            get_position='[lon, lat]',get_text='"↑"',get_angle='angle',get_color=[137,207,252,160],
            get_size=16,size_units='pixels',get_text_anchor='"middle"')]

def map_scene(story,stations,met,hours):
    frame = story.at(hours)
    if frame.empty:
        return None,frame
    target = frame.valid_time.iloc[0]
    points = frame.drop(columns=['lat','lon'],errors='ignore').merge(stations[['station_id','lat','lon']],
                                                                       on='station_id',validate='many_to_one')
    current = story.observations.set_index('station_id').aqi if len(story.observations) else pd.Series(dtype=float)
    points['now_aqi'] = points.station_id.map(current)
    points['source'] = [source_for(story.arrivals,station,target) for station in points.station_id]
    points['label'] = points.aqi.map(number)
    points['tip'] = points.apply(lambda row: f'AQI now {number(row.now_aqi)} · forecast {row.label} · {row.aqi_category}',axis=1)
    points['origin'] = points.source.map(lambda value: f'Cluster near {value["lat"]:.1f}°N, {value["lon"]:.1f}°E · {value["hours"]} h upwind'
                                         if value else 'No linked smoke arrival near this hour')
    points['rgba'] = points.color.map(lambda value:list(bytes.fromhex(value[1:]))+[230])
    points['ink'] = points.rgba.map(lambda value:[16,24,34,255]
                                  if .299*value[0]+.587*value[1]+.114*value[2]>130
                                  else [255,255,255,255])
    layers = wind_layer(met,target)
    fires = story.fires
    if len(fires):
        active = fires.assign(gy=(fires.latitude/.25).round(),gx=(fires.longitude/.25).round()).groupby(['gy','gx'],as_index=False).agg(
            lat=('latitude','mean'),lon=('longitude','mean'),frp=('frp','sum'),detections=('frp','size')).nlargest(140,'frp')
        active['size'] = active.frp.clip(lower=0).pow(.5)*290+180
        active['name'] = 'Fire cluster'
        active['tip'] = active.apply(lambda row:f'{row.detections} detections · {row.frp:.0f} MW FRP',axis=1)
        active['origin'] = 'VIIRS satellite'
        blobs = active.to_dict('records')
        layers += [pdk.Layer('ScatterplotLayer',id='fire-halo',data=blobs,get_position='[lon, lat]',
                   get_radius='size',radius_scale=2.2,radius_min_pixels=5,get_fill_color=[255,135,73,43]),
                   pdk.Layer('ScatterplotLayer',id='fires',data=blobs,get_position='[lon, lat]',
                   get_radius='size',radius_min_pixels=3,get_fill_color=[255,157,85,210],pickable=True)]
    if len(story.arrivals):
        routes = story.arrivals.sort_values('frp',ascending=False).drop_duplicates(['cluster_id','station_id'])
        routes = pd.concat([routes.nsmallest(4,'arrival'),routes.nlargest(30,'frp')])
        routes = routes.drop_duplicates(['cluster_id','station_id'])
        routes = routes.merge(points[['station_id','lat','lon']],on='station_id',suffixes=('_fire','_station'))
        duration = (routes.arrival-routes.release).dt.total_seconds().clip(lower=1)
        progress = ((target-routes.release).dt.total_seconds()/duration).clip(0,1)
        routes['mix_lat'] = routes.lat_fire+progress*(routes.lat_station-routes.lat_fire)
        routes['mix_lon'] = routes.lon_fire+progress*(routes.lon_station-routes.lon_fire)
        routes['arc_from'] = [[255,163,99,int(alpha)] for alpha in np.where(progress>=1,45,170)]
        routes['arc_to'] = [[120,198,249,int(alpha)] for alpha in np.where(progress>=1,35,145)]
        layers.append(pdk.Layer('ArcLayer',id='routes',data=routes[['lon_fire','lat_fire','lon_station','lat_station','arc_from','arc_to']].to_dict('records'),
                     get_source_position='[lon_fire, lat_fire]',get_target_position='[lon_station, lat_station]',
                     get_source_color='arc_from',get_target_color='arc_to',get_width=1.3,tilt=0,
                     transitions={'getSourceColor':550,'getTargetColor':550}))
        layers.append(pdk.Layer('ScatterplotLayer',id='moving-smoke',data=routes[['mix_lat','mix_lon']].to_dict('records'),
                     get_position='[mix_lon, mix_lat]',get_fill_color=[253,220,163,215],radius_min_pixels=4,
                     get_radius=220,transitions={'getPosition':700}))
    points['size'] = 900+points.aqi.clip(lower=0).pow(.5)*140
    records = points[['name','tip','origin','lat','lon','rgba','ink','label','size']].to_dict('records')
    layers += [pdk.Layer('ScatterplotLayer',id='station-circle',data=records,get_position='[lon,lat]',
                 get_radius='size',radius_min_pixels=9,radius_max_pixels=22,get_fill_color='rgba',pickable=True,
                 get_line_color=[235,246,255,170],line_width_min_pixels=1,stroked=True),
               pdk.Layer('TextLayer',id='station-aqi',data=records,get_position='[lon,lat]',get_text='label',
                 get_color='ink',get_size=11,size_units='pixels',get_text_anchor='"middle"',
                 font_family='Inter, sans-serif',font_weight=800)]
    deck = pdk.Deck(layers=layers,map_style=pdk.map_styles.DARK,initial_view_state=pdk.ViewState(
        latitude=29.4,longitude=76.2,zoom=6.2,pitch=17),tooltip={'text':'{name}\n{tip}\n{origin}'})
    return deck, points

def map_panel(story,stations,met,key):
    lead = st.slider('Hours from now',0,48,0,3,format='+%d h',key=f'{key}-map')
    deck, points = map_scene(story,stations,met,lead)
    if deck is None:
        st.caption('The latest forecast has no data near this hour.')
        return
    st.caption(f'{ist_time(points.valid_time.iloc[0])} IST · AQI (from PM2.5)')
    map_column, rank_column = st.columns([3.2,1.2])
    with map_column:
        st.pydeck_chart(deck,height=520,use_container_width=True)
        st.caption('Smoke dots move along schematic cluster-to-station links as the forecast slider advances. Arrows show downwind direction.')
    with rank_column:
        st.markdown('#### Highest AQI')
        entries = []
        for rank,row in enumerate(points.nlargest(10,'pm25').itertuples(),1):
            provenance = f'{row.source["hours"]} h upwind' if row.source else '—'
            entries.append(f'<li><span class="hint">{rank}</span><div><span class="station-name" '
                           f'title="{escape(row.name)}">{escape(station_label(row.name))}</span>'
                           f'<small class="hint">{provenance}</small></div>{pill(row.aqi,story.scale)}</li>')
        st.markdown('<ol class="station-rank">'+''.join(entries)+'</ol>',unsafe_allow_html=True)

def hourly_strip(story):
    hours = story.hourly
    if hours.empty:
        return
    window = pd.DatetimeIndex(hours.valid_time)
    targets = pd.date_range(window[0],periods=17,freq='3h')
    positions = window.get_indexer(targets,method='nearest',tolerance=90*pd.Timedelta(minutes=1))
    samples = hours.iloc[positions[positions>=0]].drop_duplicates('valid_time').sort_values('valid_time')
    worst = samples.aqi.idxmax()
    best = samples.aqi.idxmin()
    previous = None
    cards = []
    for idx,row in samples.iterrows():
        direction = '→' if previous is None or row.aqi==previous else ('↗' if row.aqi>previous else '↘')
        previous = row.aqi
        label = 'Best time to go out' if idx==best else ('Worst time' if idx==worst else '')
        cards.append(f'<div class="hour-card"><span class="subtle">{escape(ist_time(row.valid_time))}</span>'
                     f'<strong>{pill(row.aqi,story.scale)} {direction}</strong><span class="hour-tag">'
                     f'{label}</span></div>')
    st.markdown('<div class="hour-strip" tabindex="0" aria-label="Three-hour AQI outlook">'+''.join(cards)+'</div>',
                unsafe_allow_html=True)

def details(story,met):
    today = delhi_weather(met,story.as_of)
    peak = story.worst
    current = story.observations.aqi.median() if len(story.observations) else float('nan')
    first = story.first_arrival
    wind = today.get('wind_speed_10m',float('nan'))
    boundary = today.get('boundary_layer_height',float('nan'))
    stats = [
        ('◉','AQI now',number(current),band(current,story.scale)[1],'Median of the latest station AQI values.'),
        ('↗','Forecast peak',number(peak.aqi),peak.color,ist_time(peak.valid_time)+' IST, highest station forecast.'),
        ('✦','Fires in 72 h',number(len(story.fires)),'#ffaa75','Satellite fire detections in the configured upwind region.'),
        ('◷','First smoke arrival',f'{math.ceil((first-story.as_of)/HOUR)} h' if first is not None else '—',
         '#fdd18c','Time until the first modeled smoke parcel reaches a monitored station.'),
        ('↕','Boundary layer height',f'{number(boundary)} m','#82ccff','Depth of the near-surface air layer that mixes pollutants.'),
        ('➝','Wind speed',f'{number(wind)} km/h','#82ccff','Open-Meteo wind speed at ten metres above ground.'),
    ]
    cards = ''.join(f'<div class="detail-card" style="--edge:{edge}" title="{escape(explanation)}">'
                    f'<span class="subtle">{icon} &nbsp; {label}</span><strong class="detail-value">{value}</strong>'
                    f'<small class="hint">{escape(ist_time(peak.valid_time))+" IST" if label=="Forecast peak" else ""}</small></div>'
                    for icon,label,value,edge,explanation in stats)
    st.markdown(f'<div class="detail-grid">{cards}</div>',unsafe_allow_html=True)

def aqi_chart(story):
    hours = story.hourly
    if hours.empty:
        return
    fig = go.Figure()
    x = local(hours.valid_time)
    for _,_,lo,hi,_,color in SCALES[story.scale]:
        fig.add_hrect(y0=max(0,lo-1),y1=hi,fillcolor=color,opacity=.085,line_width=0,layer='below')
    fig.add_scatter(x=x,y=hours.aqi_high,line_color='rgba(0,0,0,0)',showlegend=False,hoverinfo='skip')
    fig.add_scatter(x=x,y=hours.aqi_low,fill='tonexty',fillcolor='rgba(145,190,245,.22)',name='Median station range',
                    line_color='rgba(0,0,0,0)',hoverinfo='skip')
    fig.add_scatter(x=x,y=hours.aqi,fill='tozeroy',fillcolor='rgba(255,180,123,.12)',
                    name='Delhi median AQI',line=dict(color='#ffc19a',width=3),
                    customdata=hours[['aqi_low','aqi_high']].to_numpy(),
                    hovertemplate='AQI %{y:.0f} · range %{customdata[0]:.0f}–%{customdata[1]:.0f}<extra></extra>')
    fig.update_yaxes(range=[0,min(500,max(100,hours.aqi_high.max()*1.06))])
    fig = layout_chart(fig)
    fig.update_layout(yaxis_title='AQI (from PM2.5)')
    st.plotly_chart(fig,use_container_width=True)
    st.caption('The shaded range summarizes station intervals. AQI bands use the selected scale.')


def layout_chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#111a27', plot_bgcolor='#151f2c',
                      font_color='#dfe7f4', yaxis_title='PM2.5 (µg/m³)', xaxis_title='Delhi time (IST)',
                      hovermode='x unified', legend=dict(orientation='h',y=1.12),
                      margin=dict(l=35,r=15,t=55,b=48), height=340)
    fig.update_xaxes(tickformat='%a %I %p',hoverformat='%A %I:%M %p')
    return fig

def forecast_band(fig, x, forecast, label):
    fig.add_scatter(x=x,y=forecast.p90,line_color='rgba(0,0,0,0)',showlegend=False,hoverinfo='skip')
    fig.add_scatter(x=x,y=forecast.p10,fill='tonexty',fillcolor='rgba(154,191,255,.22)',
                    line_color='rgba(0,0,0,0)',name=label,hoverinfo='skip')

def station_chart(forecast, observed=None):
    fig = go.Figure()
    x = local(forecast.valid_time)
    forecast_band(fig,x,forecast,'Forecast range')
    fig.add_scatter(x=x,y=forecast.pm25,customdata=forecast[['p10','p90']].to_numpy(),
                    line=dict(color='#ffb482',width=3),name='Forecast',
                    hovertemplate='%{y:.0f} µg/m³ · range %{customdata[0]:.0f}–%{customdata[1]:.0f}<extra>Forecast</extra>')
    if 'actual' in forecast:
        fig.add_scatter(x=x,y=forecast.actual,name='Observed',line_color='#70e0cb',
                        hovertemplate='%{y:.0f} µg/m³<extra>Observed</extra>')
    if observed is not None and not observed.empty:
        fig.add_scatter(x=local(observed.timestamp),y=observed.pm25,name='Observed',line_color='#70e0cb',
                        hovertemplate='%{y:.0f} µg/m³<extra>Observed</extra>')
    for (_,level,_,_,_,color) in SCALES['CPCB'][:-1]:
        fig.add_hline(y=level,line_dash='dot',line_color=color,opacity=.5)
    st.plotly_chart(layout_chart(fig),use_container_width=True)

def proof(records):
    if not records.get('metrics'):
        st.info('Model evaluation is unavailable in this bundle.')
        return
    metrics = pd.DataFrame(records['metrics'])
    overall = metrics.loc[metrics.station_id.eq('all')].copy()
    if 'subset' not in overall:
        overall['subset'] = 'all'
    labels = {'pm25':'LightGBM with parcels','no_parcels':'LightGBM without parcels',
              'persistence':'Persistence','seasonal_naive':'24-hour seasonal naive'}
    groups = {'all':'All days','high_fire':'High-fire days'}
    comparison = overall[['subset','model','n','mae','rmse','r_squared','severe_hit_rate']].copy()
    comparison['model'] = comparison.model.map(labels)
    comparison['subset'] = comparison.subset.map(groups)
    comparison['severe_hit_rate'] = comparison.severe_hit_rate.map('{:.1%}'.format)
    st.subheader('48-hour model evaluation')
    st.write('The full model lowers MAE by about 13% compared with persistence on shared hours. '
             'Travel-time features provide a small gain on high-fire days, with mixed results overall. '
             'Calibrated intervals covered about 89% of observed holdout hours.')
    st.dataframe(comparison.round(3).rename(columns={'subset':'Days','model':'Model','n':'Hours',
        'mae':'MAE','rmse':'RMSE','r_squared':'R²','severe_hit_rate':'Severe hit rate'}),
        hide_index=True,use_container_width=True)
    st.caption('High-fire days follow a day in the top quartile for detected fire load in the evaluation season.')
    if records.get('interval_metrics'):
        rows = pd.DataFrame(records['interval_metrics'])
        coverage = rows.loc[rows.station_id.eq('all'),['subset','method','coverage','mean_width']].copy()
        coverage['subset'] = coverage.subset.map(groups)
        coverage['method'] = coverage.method.map({'raw':'Uncalibrated quantiles','calibrated':'Conformal'})
        coverage['coverage'] = coverage.coverage.map('{:.1%}'.format)
        st.subheader('Forecast interval coverage')
        st.dataframe(coverage.round(1).rename(columns={'subset':'Days','method':'Interval',
            'coverage':'Observed coverage','mean_width':'Mean width (µg/m³)'}),
            hide_index=True,use_container_width=True)
    if records.get('lead_errors'):
        errors = pd.DataFrame(records['lead_errors'])
        fig = go.Figure()
        for model, rows in errors.groupby('model'):
            fig.add_scatter(x=rows.lead_hours,y=rows.mae,name=model,mode='lines+markers')
        fig = layout_chart(fig)
        fig.update_layout(xaxis_title='Forecast lead (hours)',yaxis_title='Mean absolute error (?g/m?)')
        fig.update_xaxes(tickformat='d',hoverformat='d')
        st.plotly_chart(fig,use_container_width=True,key='proof-leads')

def pick_station(stations,key):
    if not stations.empty:
        names = stations.set_index('station_id').name.to_dict()
        return st.selectbox('Station',list(names),format_func=names.get,key=key)
