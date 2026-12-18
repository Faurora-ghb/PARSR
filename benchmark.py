"""Full-path CUDA latency, memory and denoiser-call benchmark."""
import argparse
import csv
from pathlib import Path
import torch
from parsr.engine import make_tokenizer, make_stage2
from analysis.benchmark_runtime import benchmark, count_denoiser_calls, unique_parameter_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--window', type=int, default=624)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--gpu-hours', type=float, default=None, help='sum of all required training stages, if measured')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if args.window % 3:
        raise ValueError('HR window must be divisible by 3')
    ckpt = torch.load(args.checkpoint, map_location='cuda', weights_only=False)
    if ckpt.get('stage') != 2: raise ValueError('Expected stage 2 checkpoint')
    c = ckpt['config']
    if args.window != 16*c['scales'][-1]:
        raise ValueError('window incompatible with checkpoint scales')
    tok = make_tokenizer(c).cuda().eval(); tok.load_state_dict(ckpt['tokenizer'])
    ar, diff = make_stage2(c); ar.cuda().eval(); diff.cuda().eval()
    ar.load_state_dict(ckpt['ar']); diff.load_state_dict(ckpt['diffusion'])
    total = unique_parameter_count(tok, ar, diff)
    active_modules = [tok.quantizer, tok.decoder, tok.post_quant, ar]
    if args.steps: active_modules.append(diff)
    active = unique_parameter_count(*active_modules)
    def run(condition):
        idx = ar.sample(condition, tok)
        pre = tok.decode(tok.quantizer.decode_indices(idx))
        return diff.sample(pre, condition, args.steps)
    def batch(n):
        return torch.zeros(n, 3, args.window//3, args.window//3, device='cuda')
    with torch.inference_mode():
        with count_denoiser_calls(diff.denoiser) as calls:
            run(batch(1)); torch.cuda.synchronize()
        a = benchmark(run, batch(1), batch_size=1, warmup=args.warmup, iterations=args.iterations, repeats=args.repeats)
        b = benchmark(run, batch(2), batch_size=2, warmup=args.warmup, iterations=args.iterations, repeats=args.repeats)
    row = {'method': 'AR-only' if args.steps == 0 else 'PARSR', 'total_params_m': total/1e6,
           'inference_params_m': active/1e6, 'gflops': '', 'nfe': calls['calls'],
           'p50_ms': a['p50_ms'], 'p95_ms': a['p95_ms'], 'maps_s_b2': b['maps_s'],
           'peak_allocated_gb': a['peak_allocated_gb'], 'gpu_hours': args.gpu_hours if args.gpu_hours is not None else '',
           'mean_ms': a['mean_ms'], 'std_ms': a['std_ms'],
           'status': 'measured; FLOPs not measured', 'gpu': a['gpu'], 'torch': a['torch'],
           'cuda': a['cuda'], 'warmup': args.warmup, 'iterations': args.iterations, 'repeats': args.repeats}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=row.keys()); w.writeheader(); w.writerow(row)
    print(row)


if __name__ == '__main__':
    main()
