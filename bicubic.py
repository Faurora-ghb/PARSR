"""Create bicubic baseline predictions in the common evaluation format."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from parsr.data import PrecipDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    ds = PrecipDataset(args.manifest, args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id', 'method', 'path']); writer.writeheader()
        for batch in DataLoader(ds, batch_size=1):
            sample = batch['id'][0]
            pred = F.interpolate(batch['lr'].to(args.device), size=batch['hr'].shape[-2:],
                                 mode='bicubic', align_corners=False)
            name = hashlib.sha256(sample.encode()).hexdigest()[:16] + '.npz'
            np.savez_compressed(args.out_dir/name, hr=batch['hr_raw'][0,0].numpy(),
                                pred=pred[0,0].cpu().numpy()*140,
                                valid=batch['valid'][0,0].numpy().astype(bool))
            writer.writerow({'sample_id': sample, 'method': 'Bicubic', 'path': name})


if __name__ == '__main__':
    main()
