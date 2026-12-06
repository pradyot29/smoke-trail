from pathlib import Path
import pandas as pd
import os

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
PUBLIC = ROOT / 'data' / 'public'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
IST = 'Asia/Kolkata'

def config():
    import yaml

    return yaml.safe_load((ROOT / 'config.yaml').read_text())

def secrets():
    from dotenv import dotenv_values

    keys = dict(dotenv_values(ROOT / '.env', interpolate=False))
    names = ('FIRMS_MAP_KEY','OPENAQ_API_KEY','XKDR_API_KEY')
    try:
        import streamlit as st
        if (ROOT/'.streamlit'/'secrets.toml').is_file():
            keys.update({name:st.secrets.get(name) for name in names if st.secrets.get(name)})
    except (ImportError,FileNotFoundError):
        pass
    keys.update({name:os.environ[name] for name in names if os.environ.get(name)})
    return keys

def season_bounds(year, cfg):
    months = cfg['season_months']
    start = pd.Timestamp(year=year, month=min(months), day=1, tz=IST)
    end = pd.Timestamp(year=year, month=max(months), day=1, tz=IST) + pd.offsets.MonthBegin()
    return start.tz_convert('UTC'), end.tz_convert('UTC')

def save(frame, name):
    PROCESSED.mkdir(parents=True,exist_ok=True)
    path = PROCESSED / (name + '.parquet')
    temp = path.with_suffix('.tmp')
    frame.to_parquet(temp, index=False)
    temp.replace(path)

def load(name):
    return pd.read_parquet(PROCESSED / (name + '.parquet'))

def bbox(box):
    return ','.join(str(box[k]) for k in ('west', 'south', 'east', 'north'))
