"""Plot a reference and all aligned method outputs for one manifest sample."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from .evaluate import read_manifest
except ImportError:
    from evaluate import read_manifest


def plot_case(entries, output, cap=140):
    methods = sorted(entries)
    hr = entries[methods[0]][0]
    support = np.ones(hr.shape, dtype=bool)
    for method in methods:
        ref, pred, valid = entries[method]
        if ref.shape != hr.shape or not np.array_equal(ref, hr, equal_nan=True):
            raise ValueError('Reference fields differ between methods')
        support &= valid & np.isfinite(ref) & np.isfinite(pred)
    if not support.any():
        raise ValueError('No common valid cells')
    values = [np.where(support, np.clip(hr, 0, cap), np.nan)]
    for method in methods:
        values.append(np.where(support, np.clip(entries[method][1], 0, cap), np.nan))
    vmax = max(float(np.nanmax(v)) for v in values) or 1
    errors = [v - values[0] for v in values[1:]]
    error_max = max(float(np.nanmax(np.abs(v))) for v in errors) or 1
    fig, axes = plt.subplots(2, len(values), figsize=(3 * len(values), 6), squeeze=False,
                             layout='constrained')
    for i, (label, value) in enumerate(zip(['HR reference'] + methods, values)):
        im = axes[0, i].imshow(value, cmap='YlGnBu', vmin=0, vmax=vmax)
        axes[0, i].set_title(label)
        axes[0, i].axis('off')
    axes[1, 0].axis('off')
    for i, (method, error) in enumerate(zip(methods, errors), 1):
        err = axes[1, i].imshow(error, cmap='RdBu_r', vmin=-error_max, vmax=error_max)
        axes[1, i].set_title(f'{method} − reference')
        axes[1, i].axis('off')
    fig.colorbar(im, ax=list(axes[0]), shrink=.65, label='Precipitation (mm/h)')
    if errors:
        fig.colorbar(err, ax=list(axes[1, 1:]), shrink=.65, label='Error (mm/h)')
    fig.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cap', type=float, default=140)
    args = parser.parse_args()
    groups = read_manifest(args.manifest)
    if args.sample not in groups:
        parser.error('Sample not present in manifest')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_case(groups[args.sample], args.output, args.cap)


if __name__ == '__main__':
    main()
