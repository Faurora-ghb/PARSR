"""Predict paired AR-only and refined maps for one or more sampling budgets."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from parsr.data import PrecipDataset
from parsr.engine import make_tokenizer, make_stage2, move_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--steps', type=int, nargs='+', default=[0, 10])
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if ckpt.get('stage') != 2:
        raise ValueError('Expected stage 2 checkpoint')
    c = ckpt['config']
    tokenizer = make_tokenizer(c).to(args.device).eval()
    tokenizer.load_state_dict(ckpt['tokenizer'])
    ar, diff = make_stage2(c)
    ar.to(args.device).eval(); diff.to(args.device).eval()
    ar.load_state_dict(ckpt['ar']); diff.load_state_dict(ckpt['diffusion'])
    data = PrecipDataset(args.manifest, args.split, c.get('terrain', 'both'),
                         hr_spacing_km=c.get('hr_spacing_km'), lr_spacing_km=c.get('lr_spacing_km'))
    loader = DataLoader(data, batch_size=1, shuffle=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=['sample_id', 'method', 'path'])
        writer.writeheader()
        for batch in loader:
            sample = batch['id'][0]
            batch = move_batch(batch, args.device)
            seed = (int.from_bytes(hashlib.sha256(sample.encode()).digest()[:8], 'little') + c['seed']) % (2**32)
            torch.manual_seed(seed)
            condition = torch.cat((batch['lr'], batch['terrain_lr']), 1)
            indices = ar.sample(condition, tokenizer, args.temperature)
            pre = tokenizer.decode(tokenizer.quantizer.decode_indices(indices))
            slug = hashlib.sha256(sample.encode()).hexdigest()[:16]
            for steps in dict.fromkeys(args.steps):
                torch.manual_seed(seed + 1)
                pred = diff.sample(pre, condition, steps)
                name = f'{slug}_steps{steps}.npz'
                def array(x): return x[0, 0].detach().cpu().numpy()
                np.savez_compressed(args.out_dir / name, hr=array(batch['hr_raw']),
                                    pred=array(pred)*140, pre=array(pre)*140,
                                    valid=array(batch['valid']).astype(bool))
                writer.writerow({'sample_id': sample, 'method': f'PARSR-{steps}', 'path': name})
            print(sample, flush=True)


if __name__ == '__main__':
    main()
