import numpy as np
import pandas as pd
import pytest

from smoketrail.calibration import apply_calibration, conformal_quantile, fit_calibration
from smoketrail.diagnose import validation_parts
from smoketrail.exposure import SmokeExposure
from smoketrail.settings import config, season_bounds
from smoketrail.transport import HOUR

NOW = pd.Timestamp('2025-10-15T12:00:00Z')

def test_regional_load_counts_first_station_once_and_respects_issue_time():
    data = pd.DataFrame([
        ('known', NOW - 48*HOUR, NOW, NOW-24*HOUR, 24, 14., 1),
        ('known', NOW - 48*HOUR, NOW+HOUR, NOW-24*HOUR, 25, 14., 2),
        ('unavailable', NOW - 24*HOUR, NOW+2*HOUR, NOW+HOUR, 26, 999., 1),
    ], columns=['cluster_id','release','arrival','available_at','travel_hours','frp','station_id'])
    grid = pd.DataFrame({'issue_time':[NOW, NOW+HOUR], 'valid_time':[NOW+2*HOUR]*2,
                         'boundary_layer_height':[500.,1000.]})
    features = SmokeExposure(data, config()).features(grid)
    assert features.regional_frp_24_36h.tolist() == [14., 1013.]
    assert features.smoke_cumulative_24h.tolist() == [14., 1013.]
    assert features.smoke_decayed_frp.iloc[0] == pytest.approx(7.)
    assert features.smoke_decayed_per_pbl_km.iloc[0] == pytest.approx(14.)

def test_regional_cumulative_windows_have_explicit_hour_bounds():
    data = pd.DataFrame([
        ('a', NOW-48*HOUR, NOW-24*HOUR, NOW-48*HOUR, 24, 2.),
        ('b', NOW-60*HOUR, NOW-48*HOUR, NOW-60*HOUR, 12, 3.),
        ('c', NOW-100*HOUR, NOW-72*HOUR, NOW-100*HOUR, 28, 4.),
    ], columns=['cluster_id','release','arrival','available_at','travel_hours','frp'])
    grid = pd.DataFrame({'issue_time':[NOW], 'valid_time':[NOW], 'boundary_layer_height':[1000.]})
    result = SmokeExposure(data, config()).features(grid).iloc[0]
    assert result.smoke_cumulative_24h == 0
    assert result.smoke_cumulative_48h == 2
    assert result.smoke_cumulative_72h == 5

def test_conformal_rank_and_lead_margins():
    assert conformal_quantile(np.arange(9), .8) == 7
    frame = pd.DataFrame({'lead_hours':[1]*10+[48]*10, 'p10_raw':[2.]*20, 'p90_raw':[10.]*20,
                          'valid_time':pd.date_range(NOW,periods=20,freq='D')})
    target = pd.Series([12.]*10+[17.]*10)
    fitted = fit_calibration(frame, target, .8)
    assert fitted == {'1-24':2., '48':7.}
    out = apply_calibration(frame, fitted)
    assert out.p10.eq(0).all()
    assert out.p90.tolist() == target.tolist()
    assert out.p90_raw.eq(10).all()

def test_calibration_target_times_are_separated_from_tuning():
    cfg = config()
    _, stop = season_bounds(cfg['validation_season'], cfg)
    cut = stop - pd.Timedelta(days=cfg['calibration_days'])
    frame = pd.DataFrame({'season':[2025]*3+[2026], 'target':[100]*4,
                          'issue_time':[cut-49*HOUR,cut-6*HOUR,cut,cut],
                          'valid_time':[cut-HOUR,cut+42*HOUR,cut+48*HOUR,cut+48*HOUR]})
    tune, calibration, actual_cut = validation_parts(frame,cfg)
    assert actual_cut == cut
    assert tune.index.tolist() == [0]
    assert calibration.index.tolist() == [2]
