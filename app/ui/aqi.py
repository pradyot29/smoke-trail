"""Hourly PM2.5 displayed on standard AQI breakpoint scales."""
import numpy as np
import pandas as pd

SCALES = {
    'CPCB': (
        (0,30,0,50,'Good','#00b050'), (31,60,51,100,'Satisfactory','#92d050'),
        (61,90,101,200,'Moderate','#ffff00'), (91,120,201,300,'Poor','#ff9900'),
        (121,250,301,400,'Very Poor','#ff4040'), (251,380,401,500,'Severe','#b92e54'),
    ),
    'US': (
        (0,9.0,0,50,'Good','#00b050'), (9.1,35.4,51,100,'Moderate','#ffff00'),
        (35.5,55.4,101,150,'Unhealthy for Sensitive Groups','#ff9900'),
        (55.5,125.4,151,200,'Unhealthy','#ff4040'),
        (125.5,225.4,201,300,'Very Unhealthy','#ad68d3'),
        (225.5,325.4,301,500,'Hazardous','#b92e54'),
    ),
}
FACES = ('◡', '◡', '–', '︵', '︵', '︵')
ADVICE = (
    'Enjoy the outdoors and check local conditions before strenuous activity.',
    'Most people can be active outdoors. If you are especially sensitive, ease up if symptoms develop.',
    'If you are sensitive to particle pollution, keep intense outdoor activity shorter.',
    'Take outdoor activity easier. If you are sensitive to particle pollution, move strenuous exercise indoors.',
    'Skip strenuous outdoor exercise. Keep windows closed if it is safe to do so, and consider a well-fitting N95 if you must go out.',
    'Move outdoor exercise indoors. If you must go out, keep it brief and consider a well-fitting N95.',
)

def to_aqi(pm25, scale='CPCB'):
    raw = np.asarray(pm25, dtype=float)
    valid = np.isfinite(raw) & (raw >= 0)
    values = np.floor(raw+0.5) if scale == 'CPCB' else np.floor(raw*10+1e-9)/10
    bands = SCALES[scale]
    concentrations = [limit for band in bands for limit in band[:2]]
    indexes = [limit for band in bands for limit in band[2:4]]
    aqi = np.where(valid, np.floor(np.interp(values,concentrations,indexes)+0.5), np.nan)
    return float(aqi) if aqi.ndim == 0 else aqi

def band(value, scale='CPCB'):
    if not np.isfinite(value):
        return 'Unavailable','#9bafc2','–',''
    for i, candidate in enumerate(SCALES[scale]):
        if value <= candidate[3]:
            return candidate[4],candidate[5],FACES[i],ADVICE[i]
    return 'Unavailable','#9bafc2','–',''

def display_values(rows, scale):
    out = rows.copy()
    for field, label in [('pm25','aqi'),('p10','aqi_low'),('p90','aqi_high')]:
        if field in out:
            out[label] = to_aqi(out[field],scale)
    if 'aqi' in out:
        out['aqi_category'] = out.aqi.map(lambda value:band(value,scale)[0])
        out['color'] = out.aqi.map(lambda value:band(value,scale)[1])
    return out

def number(value):
    return f'{value:,.0f}' if pd.notna(value) else '—'
