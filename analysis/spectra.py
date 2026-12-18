"""Calculate per-field average radial power spectra from a paired manifest.

The common specified rectangle must be fully valid for every sample and method.
Grid spacing is given in km and must be appropriate for the dataset.
"""
import argparse
from pathlib import Path
import numpy as np
try:
    from .evaluate import read_manifest, write_csv
    from .evaluation_helpers import radial_power
except ImportError:
    from evaluate import read_manifest, write_csv
    from evaluation_helpers import radial_power


def calculate(groups, rectangle, dx, dy, bins):
    if dx <= 0 or dy <= 0 or bins < 1:
        raise ValueError('Grid spacing and number of bins must be positive')
    r0, r1, c0, c1 = rectangle
    if min(r0, c0) < 0 or r1 <= r0 or c1 <= c0:
        raise ValueError('Invalid rectangle')
    edges = np.linspace(0, min(.5/dx, .5/dy), bins + 1)
    spectra = {}
    for sample, entries in sorted(groups.items()):
        reference = next(iter(entries.values()))[0]
        if r1 > reference.shape[0] or c1 > reference.shape[1]:
            raise ValueError(f'{sample}: rectangle outside field')
        fields = {'HR': reference[r0:r1, c0:c1]}
        for method, (hr, pred, valid) in entries.items():
            if method == 'HR':
                raise ValueError('HR is a reserved method name')
            if hr.shape != reference.shape or not np.array_equal(hr, reference, equal_nan=True):
                raise ValueError(f'{sample}/{method}: reference fields differ')
            region = np.s_[r0:r1, c0:c1]
            if not (valid[region] & np.isfinite(hr[region]) & np.isfinite(pred[region])).all():
                raise ValueError(f'{sample}/{method}: rectangle is not fully valid')
            fields[method] = pred[region]
        for label, field in fields.items():
            wavelength, power = radial_power(np.clip(field, 0, 140), dx, dy, edges)
            spectra.setdefault(label, []).append(power)
    rows = []
    for i, wave in enumerate(wavelength):
        row = {'wavelength_km': wave}
        for label, powers in spectra.items():
            vals = np.asarray(powers)[:, i]
            vals = vals[np.isfinite(vals)]
            row[label] = float(vals.mean()) if vals.size else np.nan
            row['n_' + label] = vals.size
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--rectangle', type=int, nargs=4, required=True, metavar=('R0', 'R1', 'C0', 'C1'))
    parser.add_argument('--dx-km', type=float, required=True)
    parser.add_argument('--dy-km', type=float, required=True)
    parser.add_argument('--bins', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, calculate(read_manifest(args.manifest), args.rectangle, args.dx_km, args.dy_km, args.bins))


if __name__ == '__main__':
    main()
