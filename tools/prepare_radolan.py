"""Window pre-decoded RADKLIM RW fields following Section 5.1 of the PARSR paper.

Input CSV: timestamp,path. NPZ fields: hr, valid, elevation (all 900 x 900 on 1-km grid).
Rows increase northward and columns eastward; rates are mm/h. Paired samples are
192 x 192 HR (1-km) and 64 x 64 LR (3-km) windows across July-November 2005-2022
with calendar months assigned via NumPy seed 42 (72 train / 9 val / 9 test months).
"""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
from analysis.radolan_protocol import (
    HR_WINDOW_SIZE,
    LR_WINDOW_SIZE,
    SCALE_FACTOR,
    aggregate_x3,
    classify_window,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stride', type=int, default=96)
    args = p.parse_args()
    if args.stride <= 0 or args.stride % SCALE_FACTOR:
        p.error('stride must be a positive multiple of 3')
    with args.manifest.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'timestamp', 'path'} <= set(reader.fieldnames or ()):
            raise ValueError('Input requires timestamp,path')
        rows = list(reader)
    times = [r['timestamp'] for r in rows]
    if len(set(times)) != len(times):
        raise ValueError('duplicate timestamps')
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / 'manifest.csv'
    max_origin = 900 - HR_WINDOW_SIZE
    candidates = {
        (r, r + HR_WINDOW_SIZE, c, c + HR_WINDOW_SIZE)
        for r in range(0, max_origin + 1, args.stride)
        for c in range(0, max_origin + 1, args.stride)
    }
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id', 'path', 'split', 'spatial_group'])
        writer.writeheader()
        for row in rows:
            dt = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
            if dt.utcoffset() is None or dt.utcoffset().total_seconds() != 0:
                raise ValueError('timestamp must explicitly be UTC')
            source = args.manifest.parent / row['path']
            with np.load(source, allow_pickle=False) as d:
                hr, valid, elev = (np.asarray(d[k]) for k in ('hr', 'valid', 'elevation'))
            if any(a.shape != (900, 900) for a in (hr, valid, elev)):
                raise ValueError(f'{source}: expected 900x900 fields')
            for window in sorted(candidates):
                group = classify_window(dt, window)
                if group is None:
                    continue
                r0, r1, c0, c1 = window
                h, v, e = hr[r0:r1, c0:c1], valid[r0:r1, c0:c1], elev[r0:r1, c0:c1]
                lr, lr_valid, _ = aggregate_x3(h, v)
                if not lr_valid.all() or not np.isfinite(e).all():
                    continue  # Current training path requires fully valid windows.
                elevation_lr = e.reshape(
                    LR_WINDOW_SIZE, SCALE_FACTOR, LR_WINDOW_SIZE, SCALE_FACTOR
                ).mean((1, 3))
                sample = f'{row["timestamp"]}_{r0}_{c0}'
                name = hashlib.sha256(sample.encode()).hexdigest()[:20] + '.npz'
                np.savez_compressed(
                    args.output / name,
                    hr=h,
                    lr=lr,
                    valid=np.ones((HR_WINDOW_SIZE, HR_WINDOW_SIZE), bool),
                    elevation_hr=e,
                    elevation_lr=elevation_lr,
                    dy_km_hr=np.float32(1.0),
                    dx_km_hr=np.float32(1.0),
                    dy_km_lr=np.float32(3.0),
                    dx_km_lr=np.float32(3.0),
                )
                writer.writerow({'sample_id': sample, 'path': name, 'split': group[0], 'spatial_group': group[1]})
            print(row['timestamp'], flush=True)


if __name__ == '__main__':
    main()
