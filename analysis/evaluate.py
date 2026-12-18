"""Evaluate aligned physical precipitation fields from a CSV manifest.

Columns: sample_id, method, path. Each NPZ has 2-D hr, pred, optional valid.
All methods on the same sample use the intersection of their validity masks.
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
try:
    from .evaluation_helpers import evaluate_hourly, event_scores, intensity_errors, macro_average
except ImportError:
    from evaluation_helpers import evaluate_hourly, event_scores, intensity_errors, macro_average


def read_manifest(path):
    path = Path(path)
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not {'sample_id', 'method', 'path'} <= set(reader.fieldnames or ()):
            raise ValueError('Manifest requires sample_id, method and path columns')
        rows = list(reader)
    if not rows:
        raise ValueError('Manifest is empty')
    groups = defaultdict(dict)
    for row in rows:
        sample, method, filename = (row[k].strip() for k in ('sample_id', 'method', 'path'))
        if not sample or not method or not filename or method in groups[sample]:
            raise ValueError(f'Empty or duplicate sample/method: {row}')
        source = Path(filename)
        if not source.is_absolute():
            source = path.parent / source
        with np.load(source, allow_pickle=False) as data:
            hr = np.asarray(data['hr'], dtype=np.float64)
            pred = np.asarray(data['pred'], dtype=np.float64)
            valid = np.asarray(data['valid'], dtype=bool) if 'valid' in data else np.ones(hr.shape, dtype=bool)
        if hr.ndim != 2 or pred.shape != hr.shape or valid.shape != hr.shape:
            raise ValueError(f'{source}: hr, pred and valid must be matching 2-D arrays')
        groups[sample][method] = (hr, pred, valid)
    methods = set(next(iter(groups.values())))
    for sample, entries in groups.items():
        if set(entries) != methods:
            raise ValueError(f'{sample}: all samples must contain the same methods')
    return groups


def evaluate(groups, cap=140.0, include_ssim=True):
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError('cap must be positive and finite')
    rows = []
    for sample, entries in sorted(groups.items()):
        reference = next(iter(entries.values()))[0]
        support = np.ones(reference.shape, dtype=bool)
        for method, (hr, pred, valid) in entries.items():
            if hr.shape != reference.shape or not np.array_equal(hr, reference, equal_nan=True):
                raise ValueError(f'{sample}/{method}: reference fields differ')
            support &= valid & np.isfinite(hr) & np.isfinite(pred)
        if not support.any():
            raise ValueError(f'{sample}: no common valid pixels')
        for method, (hr, pred, _) in sorted(entries.items()):
            scores = evaluate_hourly(hr, pred, support, cap=cap, include_ssim=include_ssim)
            for threshold in (10, 30):
                events = event_scores(hr, pred, support, threshold=threshold, cap=cap)
                scores.update({f'{key}_{threshold}': value for key, value in events.items()})
            scores.update(intensity_errors(hr, pred, support, cap=cap))
            scores.update(sample_id=sample, method=method, valid_pixels=int(support.sum()),
                          reference_above_cap=int(((hr > cap) & support).sum()),
                          prediction_above_cap=int(((pred > cap) & support).sum()))
            rows.append(scores)
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows to write')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ('' if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value)
                             for key, value in row.items()})


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method']].append(row)
    excluded = {'sample_id', 'method', 'valid_pixels', 'reference_above_cap', 'prediction_above_cap',
                'tp', 'fp', 'fn', 'tn'}
    keys = [k for k in rows[0] if k not in excluded and not k.endswith('_n')
            and not k.startswith(('tp_', 'fp_', 'fn_', 'tn_'))]
    result = []
    for method, records in sorted(grouped.items()):
        summary = {'method': method, 'n_maps': len(records)}
        summary.update(macro_average(records, keys))
        for key in ('valid_pixels', 'reference_above_cap', 'prediction_above_cap'):
            summary[key] = sum(row[key] for row in records)
        result.append(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cap', type=float, default=140.0)
    parser.add_argument('--no-ssim', action='store_true')
    args = parser.parse_args()
    rows = evaluate(read_manifest(args.manifest), args.cap, not args.no_ssim)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / 'per_map.csv', rows)
    write_csv(args.out_dir / 'summary.csv', summarize(rows))
    print(f'Evaluated {len(rows)} maps; output: {args.out_dir}')


if __name__ == '__main__':
    main()
