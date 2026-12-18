"""Combine prediction manifests while retaining absolute file references."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifests', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    rows, seen = [], set()
    for source in args.manifests:
        with source.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'sample_id', 'method', 'path'} <= set(reader.fieldnames or ()):
                raise ValueError(f'{source}: expected sample_id,method,path')
            for row in reader:
                key = (row['sample_id'], row['method'])
                if key in seen: raise ValueError(f'duplicate {key}')
                seen.add(key)
                rows.append({'sample_id': key[0], 'method': key[1],
                             'path': str((source.parent/row['path']).resolve())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id','method','path'])
        writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
