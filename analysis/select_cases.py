"""Select new cases from reference fields only, before inspecting predictions.

CSV fields: sample_id,timestamp,row,col,path. NPZ fields: hr,elevation_hr,
optional valid. UTC timestamps and original grid indices are required.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threshold', type=float, default=.1)
    args = p.parse_args()
    with args.manifest.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'sample_id','timestamp','row','col','path'} <= set(reader.fieldnames or ()):
            raise ValueError('Required fields: sample_id,timestamp,row,col,path')
        source = list(reader)
    records = []
    for row in source:
        dt = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
        if dt.utcoffset() is None or dt.utcoffset().total_seconds() != 0:
            raise ValueError('timestamps must explicitly be UTC')
        with np.load(args.manifest.parent/row['path'], allow_pickle=False) as d:
            hr, elev = np.asarray(d['hr'], float), np.asarray(d['elevation_hr'], float)
            valid = np.asarray(d['valid'], bool) if 'valid' in d else np.ones(hr.shape, bool)
        if hr.shape != elev.shape or hr.shape != valid.shape or hr.ndim != 2:
            raise ValueError('Input arrays must have matching 2-D shapes')
        valid &= np.isfinite(hr) & np.isfinite(elev)
        if not valid.any(): continue
        wet = valid & (hr >= args.threshold)
        values = hr[wet]
        if not values.size: continue
        mean, std = values.mean(), values.std()
        cv = std/mean if mean > 0 else np.nan
        corr = np.nan
        if values.size >= 100 and np.std(elev[wet]) > 0 and std > 0:
            corr = np.corrcoef(values, elev[wet])[0,1]
        records.append({'sample_id': row['sample_id'], 'timestamp': row['timestamp'],
                        'row': int(row['row']), 'col': int(row['col']), 'time': dt,
                        'wet_fraction': values.size/valid.sum(), 'wet_count': values.size,
                        'wet_cv': cv, 'peak': values.max(), 'elevation_correlation': corr})
    if not records: raise ValueError('No eligible wet windows')
    cvs = np.array([r['wet_cv'] for r in records if np.isfinite(r['wet_cv'])])
    if not cvs.size: raise ValueError('No finite wet CV')
    low = np.quantile(cvs, .25)
    conv_eligible = [r for r in records if .05 <= r['wet_fraction'] <= .5 and np.isfinite(r['wet_cv'])]
    if not conv_eligible:
        raise ValueError('No eligible convective-like reference windows')
    high = np.quantile([r['wet_cv'] for r in conv_eligible], .75)
    conv = [r for r in conv_eligible if r['wet_cv'] >= high]
    broad = [r for r in records if r['wet_cv'] <= low]
    terrain = [r for r in records if np.isfinite(r['elevation_correlation'])]
    if not conv or not broad or not terrain:
        raise ValueError('A candidate set is empty; review the reference-only thresholds')
    tie = lambda r: (r['time'], r['row'], r['col'])
    choices = [('convective-like', min(conv, key=lambda r: (-r['peak'], *tie(r)))),
               ('widespread', min(broad, key=lambda r: (-r['wet_fraction'], *tie(r)))),
               ('terrain-correlated', min(terrain, key=lambda r: (-abs(r['elevation_correlation']), *tie(r))))]
    fields = ['category','sample_id','timestamp','row','col','wet_fraction','wet_count','wet_cv','peak','elevation_correlation']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader()
        for category, row in choices: writer.writerow({'category': category, **row})


if __name__ == '__main__':
    main()
