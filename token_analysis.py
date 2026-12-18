"""Count wet and dry token assignments from a stage-1 checkpoint."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from parsr.data import PrecipDataset
from parsr.engine import make_tokenizer, move_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--variant', required=True, help='e.g. Full PARSR, w/o Dry Token, Vanilla VQ Loss')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = state['config']
    model = make_tokenizer(config).to(args.device).eval()
    model.load_state_dict(state['tokenizer'])
    ds = PrecipDataset(args.manifest, args.split, config.get('terrain', 'both'),
                       hr_spacing_km=config.get('hr_spacing_km'), lr_spacing_km=config.get('lr_spacing_km'))
    vocab = config.get('vocab', 256)
    counts = np.zeros((len(config['scales']), 2, vocab), dtype=np.int64)
    wet_abs = wet_sq = wet_count = 0
    with torch.inference_mode():
        for batch in DataLoader(ds, batch_size=1):
            batch = move_batch(batch, args.device)
            if not batch['valid'].all():
                raise ValueError('Token counting requires fully valid windows')
            quant, tokens, _ = model.encode(batch['hr'], batch['terrain_hr'])
            reconstruction = model.decode(quant)
            wet = batch['hr'] >= .05/140
            diff = ((reconstruction-batch['hr'])*140)[wet]
            wet_abs += diff.abs().sum().item(); wet_sq += diff.square().sum().item(); wet_count += diff.numel()
            for i, (size, token) in enumerate(zip(config['scales'], tokens)):
                mask = F.adaptive_max_pool2d(wet.float(), (size, size)).reshape(-1).bool()
                flat = token.reshape(-1)
                for j, select in enumerate((mask, ~mask)):
                    counts[i, j] += torch.bincount(flat[select], minlength=vocab).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['variant', 'scale', 'codeword', 'wet_count', 'dry_count'])
        for i, scale in enumerate(config['scales']):
            for code in range(vocab):
                writer.writerow([args.variant, scale, code, counts[i, 0, code], counts[i, 1, code]])
    if wet_count:
        print(f'Wet tokenizer MAE={wet_abs/wet_count:.6g}, RMSE={np.sqrt(wet_sq/wet_count):.6g} mm/h; n={wet_count}')
    else:
        print('No wet reference pixels; reconstruction errors undefined')


if __name__ == '__main__':
    main()
