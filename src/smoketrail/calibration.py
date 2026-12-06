import math
import numpy as np
import pandas as pd

def lead_group(lead):
    lead = np.asarray(lead)
    return np.select([lead <= 24, lead < 48], ['1-24', '25-47'], default='48')

def conformal_quantile(scores, coverage):
    finite = np.asarray(scores, dtype=float)
    finite = finite[np.isfinite(finite)]
    rank = math.ceil((len(finite) + 1) * coverage)
    if not 1 <= rank <= len(finite):
        raise ValueError('Too few calibration rows for the requested coverage')
    return max(0.0, float(np.partition(finite, rank-1)[rank-1]))

def fit_calibration(forecasts, target, coverage):
    scores = np.maximum(forecasts.p10_raw - target, target - forecasts.p90_raw)
    days = pd.DataFrame({'score': scores, 'lead_group': lead_group(forecasts.lead_hours),
                         'day': forecasts.valid_time.dt.floor('D')})
    # Reduce spatial and hourly dependence by making each target day one conformal unit.
    # Each day's score is the padding required to cover its central target fraction.
    daily = days.groupby(['lead_group','day']).score.quantile(coverage, interpolation='higher')
    return {name: conformal_quantile(group.to_numpy(), coverage)
            for name, group in daily.groupby(level='lead_group')}

def apply_calibration(out, adjustments):
    groups = lead_group(out.lead_hours)
    padding = np.array([adjustments.get(group, 0.0) for group in groups])
    return out.assign(p10=np.maximum(0, out.p10_raw-padding), p90=out.p90_raw+padding)
