"""Paired, pre-aligned precipitation and elevation windows in NPZ format."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .terrain import terrain_channels, terrain_gradient_magnitude


def _extract_terrain_kwargs(data, suffix, default_spacing_km):
    lat_key, lon_key = f'lat_{suffix}', f'lon_{suffix}'
    if lat_key in data and lon_key in data:
        return {'lat': data[lat_key], 'lon': data[lon_key]}
    y_key, x_key = f'y_km_{suffix}', f'x_km_{suffix}'
    if y_key in data and x_key in data:
        return {'y_km': data[y_key], 'x_km': data[x_key]}
    dy_key, dx_key = f'dy_km_{suffix}', f'dx_km_{suffix}'
    if dy_key in data and dx_key in data:
        return {'dy_km': float(np.asarray(data[dy_key]).item()),
                'dx_km': float(np.asarray(data[dx_key]).item())}
    if default_spacing_km is not None:
        return {'dy_km': float(default_spacing_km[0]), 'dx_km': float(default_spacing_km[1])}
    return {}


class PrecipDataset(Dataset):
    def __init__(self, manifest, split, terrain='both', hr_spacing_km=None, lr_spacing_km=None):
        manifest = Path(manifest)
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'sample_id', 'path', 'split'} <= set(reader.fieldnames or ()):
                raise ValueError('manifest needs sample_id,path,split')
            rows = [r for r in reader if r['split'] == split]
        if not rows:
            raise ValueError(f'No samples for split {split}')
        if len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate sample_id in {split}')
        if terrain not in {'both', 'none', 'elevation', 'slope'}:
            raise ValueError('invalid terrain ablation')
        self.rows = [(r['sample_id'], (manifest.parent / r['path']).resolve()) for r in rows]
        self.terrain = terrain
        self.hr_spacing_km = tuple(hr_spacing_km) if hr_spacing_km is not None else None
        self.lr_spacing_km = tuple(lr_spacing_km) if lr_spacing_km is not None else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sample_id, path = self.rows[i]
        with np.load(path, allow_pickle=False) as data:
            hr = np.asarray(data['hr'], dtype=np.float32)
            lr = np.asarray(data['lr'], dtype=np.float32)
            ehr = np.asarray(data['elevation_hr'], dtype=np.float32)
            elr = np.asarray(data['elevation_lr'], dtype=np.float32)
            valid = np.asarray(data['valid'], dtype=bool) if 'valid' in data else np.ones(hr.shape, bool)
            hr_terrain_kw = _extract_terrain_kwargs(data, 'hr', self.hr_spacing_km)
            lr_terrain_kw = _extract_terrain_kwargs(data, 'lr', self.lr_spacing_km)
        if hr.ndim != 2 or lr.ndim != 2 or hr.shape != ehr.shape or lr.shape != elr.shape or hr.shape != valid.shape:
            raise ValueError(f'{path}: inconsistent array shapes')
        if hr.shape != tuple(3*x for x in lr.shape):
            raise ValueError(f'{path}: expected x3 aligned fields')
        if not np.isfinite(lr).all() or not np.isfinite(hr[valid]).all():
            raise ValueError(f'{path}: valid precipitation cells must be finite')
        if np.any(lr < 0) or np.any(hr[valid] < 0):
            raise ValueError(f'{path}: valid precipitation cannot be negative')
        thr = terrain_channels(ehr, **hr_terrain_kw)
        tlr = terrain_channels(elr, **lr_terrain_kw)
        if self.terrain in ('none', 'slope'):
            thr[0] = 0; tlr[0] = 0
        if self.terrain in ('none', 'elevation'):
            thr[1] = 0; tlr[1] = 0
        hr = np.where(valid, hr, 0)

        def tensor(a):
            return torch.from_numpy(np.asarray(a, dtype=np.float32))

        return {'id': sample_id, 'hr_raw': tensor(hr[None]),
                'hr': tensor(np.clip(hr, 0, 140)[None] / 140),
                'lr': tensor(np.clip(lr, 0, 140)[None] / 140), 'terrain_hr': tensor(thr),
                'terrain_lr': tensor(tlr), 'valid': tensor(valid[None])}
