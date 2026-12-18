"""Train stage 1 or stage 2 from aligned NPZ windows."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from parsr.data import PrecipDataset
from parsr.engine import make_tokenizer, make_stage2, move_batch, stage1_step, stage2_step


def load_config(path, stage):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    required = ('gamma', 'alpha') if stage == 1 else ('lambda_phys',)
    if any(config.get(k) is None for k in required):
        raise ValueError(f'Set manuscript-unspecified values in config: {required}')
    if config.get('lambda_diff', 2) < 0 or config.get('lambda_phys', 0) is not None and config.get('lambda_phys', 0) < 0:
        raise ValueError('loss coefficients must be nonnegative')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=int, choices=(1, 2), required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, help='Stage 1 checkpoint, required for stage 2')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    c = load_config(args.config, args.stage)
    if args.stage == 2 and args.tokenizer is None:
        p.error('stage 2 requires --tokenizer')
    seed = c['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    train_ds = PrecipDataset(args.manifest, 'train', c.get('terrain', 'both'),
                             hr_spacing_km=c.get('hr_spacing_km'), lr_spacing_km=c.get('lr_spacing_km'))
    val_ds = PrecipDataset(args.manifest, 'val', c.get('terrain', 'both'),
                           hr_spacing_km=c.get('hr_spacing_km'), lr_spacing_km=c.get('lr_spacing_km'))
    if {x[0] for x in train_ds.rows} & {x[0] for x in val_ds.rows}:
        raise ValueError('Train/validation IDs overlap')
    train_loader = DataLoader(train_ds, batch_size=c['batch_size'], shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=c['batch_size'], shuffle=False, num_workers=args.workers)
    tokenizer = make_tokenizer(c).to(device)
    if args.stage == 2:
        checkpoint = torch.load(args.tokenizer, map_location=device, weights_only=False)
        if checkpoint.get('stage') != 1:
            raise ValueError('Expected a stage 1 checkpoint')
        for k in ('scales', 'vocab', 'latent_channels', 'tokenizer_width', 'dry_token', 'masked_vq', 'terrain'):
            if checkpoint['config'].get(k) != c.get(k):
                raise ValueError(f'Incompatible tokenizer setting {k}')
        tokenizer.load_state_dict(checkpoint['tokenizer'])
        tokenizer.requires_grad_(False).eval()
        ar, diffusion = make_stage2(c)
        ar.to(device); diffusion.to(device)
        modules = [ar, diffusion]
    else:
        modules = [tokenizer]
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    epochs = c[f'stage{args.stage}_epochs']
    optimizer = torch.optim.AdamW(params, lr=c[f'stage{args.stage}_lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if args.stage == 1 else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / 'history.csv'
    best = float('inf')
    started = time.monotonic()
    with log_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss', 'lr'])
        writer.writeheader()
        for epoch in range(epochs):
            scores = []
            for training, loader in ((True, train_loader), (False, val_loader)):
                for model in modules: model.train(training)
                total, count = 0., 0
                with torch.set_grad_enabled(training):
                    for batch in loader:
                        batch = move_batch(batch, device)
                        if training: optimizer.zero_grad(set_to_none=True)
                        if args.stage == 1:
                            loss, _ = stage1_step(tokenizer, batch, c)
                        else:
                            loss, _ = stage2_step(tokenizer, ar, diffusion, batch, c)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'non-finite loss at epoch {epoch + 1}')
                        if training:
                            loss.backward(); optimizer.step()
                        n = batch['hr'].shape[0]
                        total += loss.detach().item() * n; count += n
                scores.append(total / count)
            row = {'epoch': epoch+1, 'train_loss': scores[0], 'val_loss': scores[1],
                   'lr': optimizer.param_groups[0]['lr']}
            writer.writerow(row); f.flush(); print(row, flush=True)
            if scheduler: scheduler.step()
            state = {'stage': args.stage, 'config': c, 'epoch': epoch+1,
                     'tokenizer': tokenizer.state_dict(), 'optimizer': optimizer.state_dict()}
            if args.stage == 2:
                state.update(ar=ar.state_dict(), diffusion=diffusion.state_dict())
            torch.save(state, args.out_dir / 'last.pt')
            if scores[1] < best:
                best = scores[1]; torch.save(state, args.out_dir / 'best.pt')
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    duration = time.monotonic() - started
    (args.out_dir / 'duration.json').write_text(json.dumps({
        'stage': args.stage, 'elapsed_seconds': duration,
        'single_gpu_hours': duration / 3600 if device.type == 'cuda' else None
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
