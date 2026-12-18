"""RADKLIM RW native-grid protocol matching Section 5.1 of the PARSR paper.

After decoding an hourly RW member using its header and a trusted decoder
(e.g., wradlib), supply physical rates in mm/h and a validity mask.
Orient rows northward, columns eastward, on the classic 900x900 1-km grid.
Paired LR and HR windows are 64x64 (3-km) and 192x192 (1-km), covering
July-November 2005-2022 with calendar months randomly assigned (NumPy seed 42)
into 72 training, 9 validation, and 9 test months.
"""
from datetime import datetime
import numpy as np

HR_WINDOW_SIZE = 192
LR_WINDOW_SIZE = 64
SCALE_FACTOR = 3
RADKLIM_YEARS = range(2005, 2023)   # 2005-2022 inclusive (18 years)
RADKLIM_MONTHS = range(7, 12)       # July-November (5 months/year -> 90 months)
SPLIT_MONTH_COUNTS = (72, 9, 9)     # train, val, test
SPLIT_SEED = 42


def build_month_splits(years=RADKLIM_YEARS, months=RADKLIM_MONTHS,
                       counts=SPLIT_MONTH_COUNTS, seed=SPLIT_SEED):
    """Assign calendar (year, month) pairs to train/val/test using NumPy seed."""
    calendar_months = [(y, m) for y in years for m in months]
    n_train, n_val, n_test = counts
    if len(calendar_months) != n_train + n_val + n_test:
        raise ValueError('counts must sum to total number of calendar months')
    order = np.random.RandomState(seed).permutation(len(calendar_months))
    splits = {}
    for idx in order[:n_train]:
        splits[calendar_months[idx]] = 'train'
    for idx in order[n_train:n_train + n_val]:
        splits[calendar_months[idx]] = 'val'
    for idx in order[n_train + n_val:]:
        splits[calendar_months[idx]] = 'test'
    return splits


MONTH_SPLITS = build_month_splits()


def aggregate_x3(hr, valid):
    """Area-weighted 3x3 aggregation from fixed grid origin (0, 0).

    Incomplete border blocks are discarded. An LR cell is masked if any
    constituent HR cell is invalid.
    """
    hr = np.asarray(hr, float)
    valid = np.asarray(valid, bool)
    if hr.ndim != 2 or hr.shape != valid.shape:
        raise ValueError('require common 2-D shape')
    h = (hr.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
    w = (hr.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
    if h == 0 or w == 0:
        raise ValueError('field smaller than one 3x3 aggregation block')
    hr = hr[:h, :w]
    valid = valid[:h, :w] & np.isfinite(hr) & (hr >= 0)
    v = valid.reshape(h // SCALE_FACTOR, SCALE_FACTOR, w // SCALE_FACTOR, SCALE_FACTOR).all(axis=(1, 3))
    lr = np.where(valid, hr, 0).reshape(
        h // SCALE_FACTOR, SCALE_FACTOR, w // SCALE_FACTOR, SCALE_FACTOR
    ).mean(axis=(1, 3))
    lr = np.where(v, lr, np.nan)
    return lr, v, np.repeat(np.repeat(v, SCALE_FACTOR, 0), SCALE_FACTOR, 1)


def temporal_group(dt):
    """Return 'train', 'val', 'test', or None for a datetime under seed-42 month split."""
    return MONTH_SPLITS.get((dt.year, dt.month))


def classify_window(dt, window, context_window=None, grid_shape=(900, 900)):
    """Validate a half-open (row0, row1, col0, col1) 192x192 window on the 1-km grid.

    Returns (split, 'radklim') or None if outside the 2005-2022 Jul-Nov period,
    not 192x192, misaligned with the 3-km origin, or out of grid bounds.
    """
    g = temporal_group(dt)
    if g is None:
        return None
    w = tuple(window)
    c = tuple(context_window) if context_window is not None else w

    def inside(a, b):
        return b[0] <= a[0] < a[1] <= b[1] and b[2] <= a[2] < a[3] <= b[3]

    bounds = (0, grid_shape[0], 0, grid_shape[1])
    if not inside(c, bounds) or not inside(w, c):
        return None
    if (w[1] - w[0]) != HR_WINDOW_SIZE or (w[3] - w[2]) != HR_WINDOW_SIZE:
        return None
    if any(x % SCALE_FACTOR for x in w):
        return None
    return g, 'radklim'


if __name__ == '__main__':
    a = np.arange(9, dtype=float).reshape(3, 3)
    lr, v, _ = aggregate_x3(a, np.ones_like(a, bool))
    assert lr[0, 0] == 4 and v[0, 0]
    counts = {s: sum(1 for v_ in MONTH_SPLITS.values() if v_ == s) for s in ('train', 'val', 'test')}
    assert counts == {'train': 72, 'val': 9, 'test': 9}
    assert classify_window(datetime(2022, 8, 1), (0, 192, 0, 192)) is not None
    assert classify_window(datetime(2022, 8, 1), (0, 240, 0, 240)) is None
    print('Protocol checks passed (no dataset ingested).')
