import numpy as np
import pandas as pd

from smoketrail.transport import HOUR

class SmokeExposure:
    """Regional arrival sums over distinct parcels known at an issue time."""

    def __init__(self, arrivals, cfg):
        self.edges = cfg['travel_time_bin_edges_hours']
        self.width = cfg['arrival_window_hours']
        self.windows = cfg['exposure_windows_hours']
        self.batches = []
        if arrivals.empty:
            return
        first = arrivals.sort_values('arrival').drop_duplicates(['cluster_id', 'release']).copy()
        first['decayed'] = first.frp * np.exp2(-first.travel_hours / cfg['smoke_half_life_hours'])
        for available, parcels in first.groupby('available_at'):
            full = self.series(parcels, 'frp')
            decayed = self.series(parcels, 'decayed')
            bins = []
            for i, (low, high) in enumerate(zip(self.edges, self.edges[1:])):
                upper = parcels.travel_hours.le(high) if i == len(self.edges)-2 else parcels.travel_hours.lt(high)
                bins.append(self.series(parcels[parcels.travel_hours.ge(low) & upper], 'frp'))
            self.batches.append((available.value, full, decayed, bins))

    @staticmethod
    def series(parcels, column):
        hourly = parcels.groupby('arrival')[column].sum()
        return hourly.index.as_unit('ns').asi8, np.r_[0.0, hourly.to_numpy(dtype=float).cumsum()]

    @staticmethod
    def sums(series, target, before, after):
        times, prefix = series
        low = np.searchsorted(times, target - before * HOUR.value, side='left')
        high = np.searchsorted(times, target + after * HOUR.value, side='right')
        return prefix[high] - prefix[low]

    def features(self, frame):
        target = pd.DatetimeIndex(frame.valid_time).as_unit('ns').asi8
        issue = pd.DatetimeIndex(frame.issue_time).as_unit('ns').asi8
        names = [f'regional_frp_{low}_{high}h' for low, high in zip(self.edges, self.edges[1:])]
        raw = [np.zeros(len(frame)) for _ in names]
        cumulative = [np.zeros(len(frame)) for _ in self.windows]
        decayed_load = np.zeros(len(frame))
        decayed_window = max(self.windows)
        for available, full, decayed, bins in self.batches:
            times = full[0]
            good = np.flatnonzero((issue >= available) &
                                  (target >= times[0] - self.width * HOUR.value) &
                                  (target <= times[-1] + decayed_window * HOUR.value))
            if not len(good):
                continue
            hours = target[good]
            for values, series in zip(raw, bins):
                values[good] += self.sums(series, hours, self.width, self.width)
            for values, width in zip(cumulative, self.windows):
                values[good] += self.sums(full, hours, width - 1, 0)
            decayed_load[good] += self.sums(decayed, hours, decayed_window - 1, 0)
        features = dict(zip(names, raw))
        features.update({f'smoke_cumulative_{width}h': values for width, values in zip(self.windows, cumulative)})
        features['smoke_decayed_frp'] = decayed_load
        features['smoke_decayed_per_pbl_km'] = decayed_load / (frame.boundary_layer_height.clip(lower=100) / 1000)
        return pd.DataFrame(features, index=frame.index)

def parcel_column(name):
    return name.startswith(('arrival_frp_', 'regional_frp_', 'smoke_'))
