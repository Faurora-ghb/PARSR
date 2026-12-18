# eval_infer_varsr.py
import os
import json
import math
import argparse
import pickle
from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.rainnet_varsr_precip import RainNetVARSRDataset
from models import build_var


def denorm_mm_per_h(x_norm: torch.Tensor, log_mean: float = None, log_std: float = None) -> torch.Tensor:
    # min-max inverse: r = x_norm * 140
    return torch.clamp(x_norm * 140.0, min=0.0)


def _gaussian_window(window_size: int, sigma: float, device: torch.device):
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    window_1d = g.view(1, 1, -1)
    window_2d = window_1d.transpose(2, 1) @ window_1d
    window_2d = window_2d / window_2d.sum()
    return window_2d.view(1, 1, window_size, window_size)



def ssim_torch(img1: torch.Tensor, img2: torch.Tensor, L: float = 1.0,
               window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """
    img1, img2: (B,1,H,W), value range [0,L]
    returns: mean SSIM over batch
    """
    device = img1.device
    window = _gaussian_window(window_size, sigma, device)
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=1)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=1)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=1) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=1) - mu12

    k1, k2 = 0.01, 0.03
    c1 = (k1 * L) ** 2
    c2 = (k2 * L) ** 2

    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def _load_stats(stats_path: str) -> Dict:
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)
    return stats


def _strip_module_prefix(state_dict: Dict) -> Dict:
    if any(k.startswith('module.') for k in state_dict.keys()):
        return {k.replace('module.', '', 1): v for k, v in state_dict.items()}
    return state_dict


def _load_vae_state(ckpt_path: str) -> Dict:
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = (
        ckpt.get('trainer', {}).get('vae_local')
        or ckpt.get('model_state_dict')
        or ckpt.get('state_dict')
        or ckpt
    )
    if isinstance(state, dict):
        state = _strip_module_prefix(state)
    return state


def _load_var_state(ckpt_path: str) -> Dict:
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'trainer' in ckpt:
        t = ckpt['trainer']
        for key in ['var_wo_ddp', 'var', 'model', 'var_ddp']:
            if key in t:
                state = t[key]
                break
        else:
            state = t
    else:
        state = ckpt
    if isinstance(state, dict):
        state = _strip_module_prefix(state)
    return state


def build_model(device, depth, patch_nums, vae_ckpt, var_ckpt):
    vae_local, var_model = build_var(
        V=256, Cvae=32, ch=128, share_quant_resi=4, controlnet_depth=depth,
        device=device, patch_nums=patch_nums, control_patch_nums=patch_nums,
        num_classes=2, depth=depth, shared_aln=False, attn_l2_norm=True,
        flash_if_available=False, fused_if_available=False,
        init_adaln=0.5, init_adaln_gamma=1e-5, init_head=0.02, init_std=-1,
    )
    vae_state = _load_vae_state(vae_ckpt)
    vae_local.load_state_dict(vae_state, strict=True)

    var_state = _load_var_state(var_ckpt)
    var_model.load_state_dict(var_state, strict=False)

    vae_local.eval()
    var_model.eval()
    vae_local.to(device)
    var_model.to(device)
    return vae_local, var_model


def update_confusion(tp, fp, fn, tn, pred_mm, gt_mm, thr):
    pred_pos = pred_mm >= thr
    gt_pos = gt_mm >= thr
    tp += (pred_pos & gt_pos).sum().item()
    fp += (pred_pos & ~gt_pos).sum().item()
    fn += (~pred_pos & gt_pos).sum().item()
    tn += (~pred_pos & ~gt_pos).sum().item()
    return tp, fp, fn, tn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--dem_file', type=str, default=None)
    parser.add_argument('--stats_file', type=str, default=None)
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--vae_ckpt', type=str, required=True)
    parser.add_argument('--var_ckpt', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--depth', type=int, default=16)
    parser.add_argument('--patch_nums', type=str, default='1_2_3_5_8_12_17_24_32_39')
    parser.add_argument('--cfg', type=float, default=1.5)
    parser.add_argument('--top_k', type=int, default=0)
    parser.add_argument('--top_p', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--max_batches', type=int, default=-1)
    parser.add_argument('--thr_mm', type=float, default=0.1)
    parser.add_argument('--ssim_L_mm', type=float, default=None)
    parser.add_argument('--out_json', type=str, default='eval_results.json')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    patch_nums = tuple(map(int, args.patch_nums.split('_')))

    stats_path = args.stats_file or os.path.join(args.data_root, 'dataset_statistics.pkl')
    stats = _load_stats(stats_path)
    log_mean = float(stats['log_mean'])
    log_std = float(stats['log_std'])
    if args.ssim_L_mm is None:
        L_mm = float(stats.get('hr_max', 100.0))
    else:
        L_mm = float(args.ssim_L_mm)

    pkl_name = f'processed_frames_{args.split}.pkl'
    ds = RainNetVARSRDataset(
        pkl_file=os.path.join(args.data_root, pkl_name),
        stats_file=stats_path,
        dem_file=args.dem_file,
        target_size=624
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=False)

    vae_local, var_model = build_model(device, args.depth, patch_nums, args.vae_ckpt, args.var_ckpt)

    mae_norm_sum, mse_norm_sum = 0.0, 0.0
    mae_mm_sum, mse_mm_sum = 0.0, 0.0
    ssim_norm_sum, ssim_mm_sum = 0.0, 0.0
    n_pix = 0
    n_img = 0

    tp = fp = fn = tn = 0

    with torch.no_grad():
        for b, batch in enumerate(dl):
            if args.max_batches > 0 and b >= args.max_batches:
                break
            inp = batch['pixel_values'].to(device, non_blocking=True)
            lr_inp = batch['conditioning_pixel_values'].to(device, non_blocking=True)
            label_B = batch['label_B'].to(device, non_blocking=True)

            B = inp.size(0)

            pred = var_model.autoregressive_infer_cfg(
                B=B,
                text_hidden=None,
                lr_inp=lr_inp,
                negative_text=None,
                label_B=label_B,
                g_seed=args.seed,
                cfg=args.cfg,
                top_k=args.top_k,
                top_p=args.top_p,
                more_smooth=False,
                lr_inp_scale=None,
                tile_flag=False
            )

            if pred.dim() == 3:
                pred = pred.unsqueeze(1)
            if pred.size(1) > 1:
                pred_rain = pred[:, 0:1]
            else:
                pred_rain = pred

            gt_rain = inp[:, 0:1]

            pred_rain = torch.clamp(pred_rain, 0.0, 1.0)
            gt_rain = torch.clamp(gt_rain, 0.0, 1.0)

            diff_norm = pred_rain - gt_rain
            mae_norm_sum += diff_norm.abs().sum().item()
            mse_norm_sum += (diff_norm ** 2).sum().item()

            pred_mm = denorm_mm_per_h(pred_rain, log_mean, log_std)
            gt_mm = denorm_mm_per_h(gt_rain, log_mean, log_std)
            diff_mm = pred_mm - gt_mm
            mae_mm_sum += diff_mm.abs().sum().item()
            mse_mm_sum += (diff_mm ** 2).sum().item()

            ssim_norm_sum += ssim_torch(pred_rain, gt_rain, L=1.0).item() * B
            ssim_mm_sum += ssim_torch(pred_mm, gt_mm, L=L_mm).item() * B

            tp, fp, fn, tn = update_confusion(tp, fp, fn, tn, pred_mm, gt_mm, args.thr_mm)

            n_pix += pred_rain.numel()
            n_img += B

    eps = 1e-8
    mae_norm = mae_norm_sum / max(n_pix, 1)
    rmse_norm = math.sqrt(mse_norm_sum / max(n_pix, 1))
    psnr_norm = 10.0 * math.log10(1.0 / max(rmse_norm, eps))
    ssim_norm = ssim_norm_sum / max(n_img, 1)

    mae_mm = mae_mm_sum / max(n_pix, 1)
    rmse_mm = math.sqrt(mse_mm_sum / max(n_pix, 1))
    psnr_mm = 10.0 * math.log10(1.0 / max(rmse_mm, eps))
    ssim_mm = ssim_mm_sum / max(n_img, 1)

    far = fp / max(tp + fp, 1e-8)
    hss = (tp * tn - fn * fp) / max((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn), 1e-8)

    pod = tp / max(tp + fn, 1e-8)
    csi = tp / max(tp + fn + fp, 1e-8)
    precision = tp / max(tp + fp, 1e-8)
    recall = pod
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    result = {
        'norm': {
            'MAE': mae_norm,
            'RMSE': rmse_norm,
            'PSNR': psnr_norm,
            'SSIM': ssim_norm
        },
        'mmh': {
            'MAE': mae_mm,
            'RMSE': rmse_mm,
            'PSNR': psnr_mm,
            'SSIM': ssim_mm
        },
        'meteorology': {
            'threshold_mm': args.thr_mm,
            'FAR': far,
            'HSS': hss,
            'POD': pod,
            'CSI': csi,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'TP': tp,
            'FP': fp,
            'FN': fn,
            'TN': tn
        }
    }

    with open(args.out_json, 'w', encoding='ascii') as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()


'''
CUDA_VISIBLE_DEVICES=2 python eval_infer_varsr.py \
  --data_root /mnt/data2/fjx/VARSR-master/data \
  --dem_file /mnt/data2/fjx/VARSR-master/data/dem.tif \
  --vae_ckpt /mnt/data2/fjx/VARSR-master/VQVAE_mask_results5/checkpoints/checkpoint_best.pth \
  --var_ckpt /mnt/data2/fjx/VARSR-master/results/parsr_stage2/ar-ckpt-best.pth \
  --split val \
  --batch_size 1 \
  --cfg 1.5 \
  --thr_mm 0.1 \
  --out_json eval_val.json
'''