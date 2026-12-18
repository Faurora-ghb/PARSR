"""Build paper-format paired refinement inputs from the prediction manifest."""
import argparse
from pathlib import Path
import numpy as np
from .evaluate import read_manifest, evaluate, summarize, write_csv
from .evaluation_helpers import radial_power


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--sample', required=True)
    p.add_argument('--pre-method', default='PARSR-0')
    p.add_argument('--refined-method', default='PARSR-10')
    p.add_argument('--rectangle', nargs=4, type=int, required=True, metavar=('R0', 'R1', 'C0', 'C1'))
    p.add_argument('--dx-km', type=float, required=True)
    p.add_argument('--dy-km', type=float, required=True)
    p.add_argument('--bins', type=int, default=30)
    args = p.parse_args()
    if args.dx_km <= 0 or args.dy_km <= 0 or args.bins < 1:
        p.error('spacing and bins must be positive')
    groups = read_manifest(args.manifest)
    if args.sample not in groups:
        p.error('sample absent from manifest')
    selected = {}
    for sample, methods in groups.items():
        if args.pre_method not in methods or args.refined_method not in methods:
            raise ValueError(f'{sample}: paired methods missing')
        selected[sample] = {'AR-only': methods[args.pre_method], 'Full PARSR': methods[args.refined_method]}
    result = summarize(evaluate(selected))
    columns = ['mae_x1000','rmse','fss3','fss13','fss27','heavy_mae','heavy_rmse','storm_mae','storm_rmse']
    table = [{'variant': row['method'], **{col: row.get(col, np.nan) for col in columns}} for row in result]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir/'refinement_metrics.csv', table)
    hr, pre, valid0 = selected[args.sample]['AR-only']
    _, refined, valid1 = selected[args.sample]['Full PARSR']
    valid = valid0 & valid1 & np.isfinite(hr) & np.isfinite(pre) & np.isfinite(refined)
    np.savez_compressed(args.out_dir/'case_fields.npz', hr=hr, pre=pre, refined=refined, valid=valid)
    r0, r1, c0, c1 = args.rectangle
    if min(r0,c0) < 0 or r1 <= r0 or c1 <= c0:
        raise ValueError('invalid rectangle')
    edges = np.linspace(0, min(.5/args.dx_km, .5/args.dy_km), args.bins+1)
    spectra = {key: [] for key in ('hr','pre','refined','reference_residual','generated_residual')}
    for sample, entries in selected.items():
        hr, pre, v0 = entries['AR-only']; hr2, refined, v1 = entries['Full PARSR']
        if not np.array_equal(hr, hr2, equal_nan=True):
            raise ValueError(f'{sample}: HR fields differ')
        if r1 > hr.shape[0] or c1 > hr.shape[1]:
            raise ValueError(f'{sample}: rectangle outside field')
        region = np.s_[r0:r1,c0:c1]
        if not (v0[region] & v1[region] & np.isfinite(hr[region]) & np.isfinite(pre[region]) & np.isfinite(refined[region])).all():
            raise ValueError(f'{sample}: rectangle must be fully valid')
        h, a, b = (np.clip(x[region], 0, 140) for x in (hr, pre, refined))
        for label, field in {'hr': h, 'pre': a, 'refined': b,
                             'reference_residual': h-a, 'generated_residual': b-a}.items():
            wavelength, power = radial_power(field, args.dx_km, args.dy_km, edges)
            spectra[label].append(power)
    rows = []
    for i, wave in enumerate(wavelength):
        row = {'wavelength_km': wave}
        for key, values in spectra.items():
            vals = np.asarray(values)[:,i]; vals = vals[np.isfinite(vals)]
            row[key] = float(vals.mean()) if vals.size else np.nan
        rows.append(row)
    write_csv(args.out_dir/'spectra.csv', rows)


if __name__ == '__main__':
    main()
