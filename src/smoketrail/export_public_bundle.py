"""Build the small, credential-free files consumed by the public app."""
import argparse
import json

import numpy as np
import pandas as pd

from smoketrail.settings import IST, PROCESSED, PUBLIC, REPORTS, config, load

H = pd.Timedelta(hours=1)
FORECAST = ['station_id','issue_time','valid_time','generated_at','lead_hours','pm25','p10','p90','actual']
OBS = ['station_id','timestamp','pm25']
FIRES = ['timestamp','latitude','longitude','frp']
ARRIVALS = ['station_id','cluster_id','lat','lon','frp','release','available_at','arrival','travel_hours']
WEATHER = ['timestamp','lat','lon','temperature_2m','relative_humidity_2m','wind_speed_10m',
           'wind_direction_10m','boundary_layer_height']
LIMIT = 50_000_000

def json_write(path,data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
    temp.replace(path)

def parquet(path, frame):
    frame = frame.copy()
    for name in frame.select_dtypes(include=['float']).columns:
        frame[name] = frame[name].astype('float32')
    for name in ('station_id','lead_hours','travel_hours','event'):
        if name in frame:
            frame[name] = frame[name].astype('Int32' if name in ('station_id','event') else 'Int8')
    temp = path.with_suffix('.tmp')
    frame.to_parquet(temp,index=False,compression='zstd')
    temp.replace(path)

def optional(name):
    try:
        return load(name)
    except FileNotFoundError:
        return None

def replay_bundle(stations,aq,fires,arrivals,met):
    from smoketrail.data.weather import Weather
    from smoketrail.exposure import SmokeExposure
    from smoketrail.features import at_lead, prep, timeline
    from smoketrail.model import infer, load_models

    cfg = config()
    models,meta = load_models()
    models.pop('no_parcels',None)
    use_station = any(f.startswith('arrival_frp_') for c in meta['columns'].values() for f in c)
    weather = Weather(met)
    years = [cfg['validation_season'],cfg['test_season']]
    history = sorted(ts for year in years for ts in pd.date_range(
        f'{year}-10-01',f'{year}-11-30',freq='D',tz=IST).tz_convert('UTC').ceil('h'))
    exposure = SmokeExposure(arrivals[arrivals.arrival.dt.year.isin(years)],cfg)
    grid = prep(timeline(stations,history),aq,fires[fires.timestamp.dt.year.isin(years)],weather,cfg)
    dates = pd.Series(history,index=range(len(history)))
    event_index = {value:i for i,value in dates.items()}
    pieces = []
    for lead in range(1,49):
        print(f'Exporting replay lead {lead}/48',flush=True)
        frame = at_lead(grid,aq,weather,arrivals,lead,cfg,exposure,include_station=use_station)
        out = infer(frame,models,meta).assign(actual=frame.target,generated_at=frame.issue_time)
        pieces.append(out[FORECAST].assign(event=out.issue_time.map(event_index),kind='forecast'))
    print('Packing replay observations, detections, parcel links and weather',flush=True)
    for kind, frame, time, cols in [
        ('observations',aq,'timestamp',OBS),('fires',fires,'timestamp',FIRES),
        ('arrivals',arrivals,'arrival',ARRIVALS),('weather',met,'timestamp',WEATHER)]:
        keep = frame[time].dt.year.isin(years) & frame[time].dt.month.isin([9,10,11,12])
        if kind=='weather':
            keep &= frame.timestamp.dt.hour.mod(3).eq(1)
        rows = frame.loc[keep,cols]
        pieces.append(rows.assign(kind=kind))
    return pd.concat(pieces,ignore_index=True)

def export(rebuild_replay=False):
    PUBLIC.mkdir(parents=True,exist_ok=True)
    report = PROCESSED/'live_status.json'
    state = json.loads(report.read_text(encoding='utf-8')) if report.is_file() else {}
    failures = state.get('failures',{}) if isinstance(state,dict) else {}
    stations = optional('stations')
    sensors = optional('sensors')
    if stations is not None and sensors is not None:
        mapping = sensors.groupby('station_id').sensor_id.agg(list)
        parquet(PUBLIC/'stations.parquet',stations[['station_id','name','lat','lon']].assign(
            sensor_ids=stations.station_id.map(mapping)))
    if not (PUBLIC/'stations.parquet').is_file():
        raise RuntimeError('A station catalog is required.')
    forecast = optional('latest_forecast')
    if forecast is not None and not forecast.empty:
        parquet(PUBLIC/'latest_forecast.parquet',forecast[[c for c in FORECAST if c in forecast]])
    for destination,sources,columns,dependency in [
        ('recent_observations',('live_openaq','latest_observations'),OBS,'openaq'),
        ('recent_fires',('live_firms','latest_fires'),FIRES,'firms'),
        ('parcel_arrivals_recent',('latest_arrivals',),ARRIVALS,None)]:
        target = PUBLIC/f'{destination}.parquet'
        if dependency in failures and target.exists():
            continue
        records = next((data for source in sources if (data:=optional(source)) is not None),None)
        if records is not None:
            if destination=='recent_fires':
                records = records[records.timestamp.ge(pd.Timestamp.now(tz='UTC')-72*H)]
            if destination=='recent_observations' and len(records):
                records = records[records.timestamp.ge(pd.Timestamp.now(tz='UTC')-72*H)]
            parquet(target,records[columns])
    weather = optional('live_weather')
    target = PUBLIC/'weather_now.json'
    if weather is not None and ('weather' not in failures or not target.exists()):
        times = weather.timestamp
        anchor = pd.Timestamp.now(tz='UTC').floor('h')
        mask = times.between(anchor-H,anchor+49*H) & ((times-anchor).dt.total_seconds().mod(10800).eq(0))
        sample = weather.loc[mask,WEATHER].copy()
        sample['timestamp'] = sample.timestamp.map(lambda t:t.isoformat())
        json_write(target,json.loads(sample.round(2).to_json(orient='split',index=False)))
    target = PUBLIC/'replay.parquet'
    if rebuild_replay or not target.exists():
        stations = pd.read_parquet(PUBLIC/'stations.parquet').drop(columns='sensor_ids')
        parquet(target,replay_bundle(stations,*(load(name) for name in ('pm25','fires','parcel_arrivals','weather'))))
    if not (PUBLIC/'latest_forecast.parquet').exists():
        raise RuntimeError('No forecast is available for the public bundle.')
    issued = pd.read_parquet(PUBLIC/'latest_forecast.parquet',columns=['generated_at']).generated_at.max()
    proof = {}
    for name in ('metrics','interval_metrics','lead_errors'):
        table = pd.read_csv(REPORTS/f'{name}.csv')
        if 'station_id' in table:
            table = table[table.station_id.eq('all')]
        proof[name] = json.loads(table.to_json(orient='records'))
    json_write(PUBLIC/'status.json',{'updated_at':issued.isoformat(),'failures':failures,
                                    'refresh_hours':3,'model_proof':proof})
    files = list(PUBLIC.glob('*'))
    size = sum(p.stat().st_size for p in files if p.is_file())
    if size >= LIMIT:
        raise RuntimeError(f'Public bundle exceeds {LIMIT:,} bytes: {size:,}')
    print(f'Public bundle: {size:,} bytes')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild-replay',action='store_true')
    export(parser.parse_args().rebuild_replay)
