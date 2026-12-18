"""Combine measured evaluation and benchmark CSVs for the paper budget plot."""
import argparse
import csv
from pathlib import Path


def read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('--benchmark', action='append', default=[], metavar='STEPS=CSV')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', default='')
    args = p.parse_args()
    benchmarks = {}
    for item in args.benchmark:
        step, sep, path = item.partition('=')
        if not sep: p.error('--benchmark expects STEPS=CSV')
        step = int(step)
        if step in benchmarks: raise ValueError('duplicate benchmark step')
        rows = read(path)
        if len(rows) != 1: raise ValueError('each benchmark CSV must have exactly one row')
        benchmarks[step] = rows[0]
    result = []
    for item in read(args.summary):
        method = item.get('method', '')
        if not method.startswith('PARSR-'): continue
        try: step = int(method.removeprefix('PARSR-'))
        except ValueError: continue
        bench = benchmarks.get(step, {})
        result.append({'method':'PARSR', 'steps':step, 'nfe':bench.get('nfe',''),
                       'latency_ms':bench.get('p50_ms',''), 'rmse':item.get('rmse',''),
                       'fss13':item.get('fss13',''), 'storm_mae':item.get('storm_mae',''),
                       'peak_gb':bench.get('peak_allocated_gb',''), 'seed':args.seed,
                       'notes':'measured' if bench else 'latency and NFE not measured'})
    if not result: raise ValueError('No PARSR-<steps> rows in summary')
    result.sort(key=lambda r:r['steps'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0])); w.writeheader(); w.writerows(result)


if __name__ == '__main__':
    main()
