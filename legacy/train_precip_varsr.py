# train_precip_varsr.py
import os
import sys
import time
import shutil
import json
import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

import dist
from utils import arg_util, misc
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from utils.misc import auto_resume
from utils.lr_control import lr_wd_annealing
from utils.amp_sc import AmpOptimizer
from utils.lr_control import filter_params

from datasets.rainnet_varsr_precip import RainNetVARSRDataset
from trainer_precip import PrecipVARTrainer

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG_FH = None

def log(msg: str):
    print(msg, flush=True)
    if LOG_FH is not None:
        LOG_FH.write(msg + "\n")
        LOG_FH.flush()

def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'a', encoding='ascii') as f:
        f.write(json.dumps(obj) + '\n')

def save_metrics_plot(history, out_dir, title='training_curves'):
    if not history:
        return
    os.makedirs(out_dir, exist_ok=True)
    ep = [h['epoch'] for h in history]
    def get(k): return [h.get(k, None) for h in history]
    plt.figure(figsize=(12,8))
    try:
        ax1 = plt.subplot(2,2,1); ax1.plot(ep, get('Lm_tr'), label='Lm_tr'); ax1.plot(ep, get('Lm_val'), label='Lm_val'); ax1.legend(); ax1.set_title('Lm')
        ax2 = plt.subplot(2,2,2); ax2.plot(ep, get('Lt_tr'), label='Lt_tr'); ax2.plot(ep, get('Lt_val'), label='Lt_val'); ax2.legend(); ax2.set_title('Lt')
        ax3 = plt.subplot(2,2,3); ax3.plot(ep, get('Accm_tr'), label='Accm_tr'); ax3.plot(ep, get('Accm_val'), label='Accm_val'); ax3.legend(); ax3.set_title('Acc main')
        ax4 = plt.subplot(2,2,4); ax4.plot(ep, get('Acct_tr'), label='Acct_tr'); ax4.plot(ep, get('Acct_val'), label='Acct_val'); ax4.legend(); ax4.set_title('Acc tail')
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'loss_curves.png'), dpi=150)
    finally:
        plt.close()

def from_pretrained_orig(var, state_dict):
    for k, v in var.state_dict().items():
        if '.cross_attn.' in k:
            if 'mat_q' in k:
                key = k.replace(".cross_attn", ".attn").replace("mat_q", "mat_qkv")
                state_dict[k] = state_dict[key][0:state_dict[key].shape[0]//3,:]
            elif 'mat_kv' in k:
                key = k.replace(".cross_attn", ".attn").replace("mat_kv", "mat_qkv")
                state_dict[k] = state_dict[key][state_dict[key].shape[0]//3:,:v.shape[1]]
            else:
                key = k.replace(".cross_attn", ".attn")
                state_dict[k] = state_dict[key]
        elif 'class_emb' in k and k in state_dict:
            value = state_dict[k]
            if value.shape[0] > v.shape[0]:
                state_dict[k] = state_dict[k][:v.shape[0],:]
            elif value.shape[0] < v.shape[0]:
                state_dict[k] = torch.cat((state_dict[k], state_dict[k][:v.shape[0]-value.shape[0],:]), dim=0)
    for key, value in var.state_dict().items():
        if key in state_dict and state_dict[key].shape != value.shape:
            log(f'[shape mismatch drop] {key}')
            state_dict.pop(key)
    ret = var.load_state_dict(state_dict, strict=False)
    missing, unexpected = ret
    log(f'[load_state_dict] missing:  {missing}')
    log(f'[load_state_dict] unexpected:  {unexpected}')
    del state_dict
    return var

def _resolve_sharded_pkl(root_dir: str, base_name: str):
    # 优先使用分片 pkl：<base>.rank{rk}.of{ws}.pkl；找不到则回退 <base>.pkl
    ws = dist.get_world_size() if dist.initialized() else 1
    rk = dist.get_rank() if dist.initialized() else 0
    shard = os.path.join(root_dir, f'{base_name}.rank{rk}.of{ws}.pkl')
    full  = os.path.join(root_dir, f'{base_name}.pkl')
    if os.path.exists(shard):
        log(f'[dataset] use shard: {os.path.basename(shard)}')
        return shard
    log(f'[dataset] use full: {os.path.basename(full)}')
    return full

def build_datasets(args):
    tr_pkl = _resolve_sharded_pkl(args.data_root, 'processed_frames_train')
    va_pkl = _resolve_sharded_pkl(args.data_root, 'processed_frames_val')
    ds_tr = RainNetVARSRDataset(
        pkl_file=tr_pkl,
        stats_file=os.path.join(args.data_root, 'dataset_statistics.pkl'),
        dem_file=args.dem_file,
        target_size=args.data_load_reso
    )
    ds_va = RainNetVARSRDataset(
        pkl_file=va_pkl,
        stats_file=os.path.join(args.data_root, 'dataset_statistics.pkl'),
        dem_file=args.dem_file,
        target_size=args.data_load_reso
    )
    return ds_tr, ds_va

def build_everything(args: arg_util.Args):
    auto_resume_info, start_ep, start_it, trainer_state, args_state = (None, 0, 0, None, None)
    # auto_resume_info, start_ep, start_it, trainer_state, args_state = auto_resume(args, 'ar-ckpt*.pth')
    dist.barrier()

    ds_tr, ds_va = build_datasets(args)
    stats_path = os.path.join(args.data_root, 'dataset_statistics.pkl')
    stats = torch.load(stats_path, map_location='cpu') if stats_path.endswith('.pt') else None
    if stats is None:
        import pickle
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
    log_mean = float(stats['log_mean'])
    log_std  = float(stats['log_std'])

    # eval batch_size 固定为 1；pin_memory False；workers 0
    ld_val = DataLoader(
        ds_va, num_workers=0, pin_memory=False,
        batch_size=1,
        sampler=EvalDistributedSampler(ds_va, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
        shuffle=False, drop_last=False,
        persistent_workers=False
    )
    # 训练 DataLoader：pin_memory False，persistent_workers False；workers 由命令行控制（建议 0）
    ld_train = DataLoader(
        dataset=ds_tr, num_workers=args.workers, pin_memory=False,
        generator=args.get_different_generator_for_each_rank(),
        batch_sampler=DistInfiniteBatchSampler(
            dataset_len=len(ds_tr), glb_batch_size=args.glb_batch_size, same_seed_for_all_ranks=args.same_seed_for_all_ranks,
            shuffle=True, fill_last=True, rank=dist.get_rank(), world_size=dist.get_world_size(), start_ep=start_ep, start_it=start_it,
        ),
        persistent_workers=False
    )
    iters_train = len(ld_train)
    ld_train = iter(ld_train)

    args.patch_nums =  (1, 2, 3, 5, 8, 12, 17, 24, 32, 39)

    from models import VQVAE, build_var
    vae_ckpt = args.vae_model_path
    if not os.path.exists(vae_ckpt):
        raise FileNotFoundError(f'VAE checkpoint not found: {vae_ckpt}')

    vae_local, var_wo_ddp = build_var(
        V=256, Cvae=32, ch=128, share_quant_resi=4, controlnet_depth=args.depth,
        device=dist.get_device(), patch_nums=args.patch_nums, control_patch_nums=args.patch_nums,
        num_classes=1+1, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini,
    )
    dist.barrier()
    # vae_state = torch.load(vae_ckpt, map_location='cpu')['trainer']['vae_local']
    # vae_local.load_state_dict(vae_state, strict=True)
    ckpt = torch.load(vae_ckpt, map_location='cpu')
    vae_state = (
        ckpt.get('trainer', {}).get('vae_local')
        or ckpt.get('model_state_dict')
        or ckpt.get('state_dict')
        or ckpt
    )

    # 处理可能的 module. 前缀
    if isinstance(vae_state, dict) and any(k.startswith('module.') for k in vae_state.keys()):
        vae_state = {k.replace('module.', '', 1): v for k, v in vae_state.items()}

    vae_local.load_state_dict(vae_state, strict=True)
    del vae_state

    # 关闭 compile，降低峰值显存
    try:
        vae_local = args.compile_model(vae_local, False)
        var_wo_ddp = args.compile_model(var_wo_ddp, False)
    except Exception:
        pass

    var = (DDP if dist.initialized() else NullDDP)(
        var_wo_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=False, broadcast_buffers=False
    )

    log(f'[INIT] VAR model = {var_wo_ddp}\n')
    count_p = lambda m: f'{sum(p.numel() for p in m.parameters())/1e6:.2f}'
    log(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAE', vae_local), ('VAE.enc', vae_local.encoder), ('VAE.dec', vae_local.decoder), ('VAE.quant', vae_local.quantize))]))
    log(f'[INIT][#para] VAR={count_p(var_wo_ddp)}\n')

    names, paras, para_groups = filter_params(var_wo_ddp, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta',
        'ada_gss', 'moe_bias',
        'scale_mul', "diffloss"
    })
    opt_clz = {
        'adam':  torch.optim.AdamW,
        'adamw': torch.optim.AdamW,
    }[args.opt.lower().strip()]
    opt_kwargs = dict(params=para_groups, lr=args.tlr, weight_decay=0, betas=(0.9, 0.95))
    try:
        optimizer = opt_clz(**opt_kwargs, fused=bool(args.afuse))
    except TypeError:
        optimizer = opt_clz(**opt_kwargs)

    var_optim = AmpOptimizer(
        mixed_precision=args.fp16,
        optimizer=optimizer,
        names=names, paras=paras,
        grad_clip=args.tclip, n_gradient_accumulation=args.ac
    )

    del names, paras, para_groups

    trainer = PrecipVARTrainer(
        device=dist.get_device(), patch_nums=args.patch_nums, resos=args.resos,
        vae_local=vae_local, var_wo_ddp=var_wo_ddp, var_ddp=var,
        var_opt=var_optim, label_smooth=args.ls, wandb_flag=False, exp_name=args.exp_name,
        log_mean=log_mean, log_std=log_std,
        lambda_phys=args.lambda_phys, phys_warmup_iters=args.phys_warmup_iters,
        use_extreme=args.use_extreme, extreme_q=args.extreme_q, lambda_extreme=args.lambda_extreme,
        block_size=args.phys_block,
    )

    if auto_resume_info and auto_resume_info[0]:
        trainer_state = trainer_state or {}
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True)
        log('[resume] loaded trainer state')

    if start_it > 0:
        start_ep = 0
        while start_it >= iters_train:
            start_it -= iters_train
            start_ep += 1
    dist.barrier()
    return trainer, start_ep, start_it, iters_train, ld_train, ld_val

def main_training():
    global LOG_FH
    args: arg_util.Args = arg_util.init_dist_and_get_args()

    # 只关闭 wandb，不覆盖 --fp16；compile 已在 build 中禁用
    args.wandb_flag = False

    os.makedirs(args.local_out_dir_path, exist_ok=True)
    log_path = os.path.join(args.local_out_dir_path, f'{args.exp_name}.log')
    LOG_FH = open(log_path, 'a', encoding='ascii')

    if args.local_debug:
        torch.autograd.set_detect_anomaly(True)

    (trainer, start_ep, start_it, iters_train, ld_train, ld_val) = build_everything(args)

    metrics_hist = []
    start_time = time.time()
    best_tail, best_tail_acc = 999., -1.
    for ep in range(start_ep, args.ep):
        if hasattr(ld_train, 'sampler') and hasattr(ld_train.sampler, 'set_epoch'):
            ld_train.sampler.set_epoch(ep)

        me = misc.MetricLogger(delimiter='  ')
        me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
        me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})')) for x in ['Lm', 'Lt']]
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})')) for x in ['Accm', 'Acct']]
        header = f'[Ep]: [{ep:4d}/{args.ep}]'

        g_it, max_it = ep * iters_train, args.ep * iters_train

        for it, batch in me.log_every(start_it if ep==start_ep else 0, iters_train, ld_train, 300 if iters_train>8000 else 5, header):
            g_it = ep*iters_train + it
            inp = batch["pixel_values"].to(args.device, non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(args.device, non_blocking=True)
            label_B = batch["label_B"].to(args.device, non_blocking=True)

            wp_it = args.wp * iters_train
            min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(args.sche, trainer.var_opt.optimizer, args.tlr, args.twd, args.twde, g_it, wp_it, max_it, wp0=args.wp0, wpe=args.wpe)
            stepping = (g_it + 1) % args.ac == 0

            grad_norm, scale_log2, loss_dict = trainer.train_step(
                it=it, g_it=g_it, stepping=stepping, metric_lg=me,
                inp_B3HW=inp, lr_inp=lr_inp, label_B=label_B,
                text=None, prog_si=-1, prog_wp_it=args.pgwp * iters_train,
                lr=max_tlr, wd=max_twd
            )
            me.update(tlr=max_tlr)

            if (g_it!=0 and g_it%1000==0) or ((it+1)%iters_train==0 and iters_train>1000):
                val_Lm, val_Lt, val_acc_m, val_acc_t, val_phys, tot, cost = trainer.eval_ep(ld_val)
                best_updated = best_tail > val_Lt
                best_tail, best_tail_acc = min(best_tail, val_Lt), max(best_tail_acc, val_acc_t)
                log(f' [*] [ep{ep}]  (val {tot})  Lm: {val_Lm:.4f}, Lt: {val_Lt:.4f}, Acc m&t: {val_acc_m:.2f} {val_acc_t:.2f}, PhysRel: {val_phys:.4f},  cost: {cost:.2f}s')
                if dist.is_local_master():
                    local_out_ckpt = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
                    local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')
                    torch.save({
                        'epoch': ep+1, 'iter': g_it,
                        'trainer': trainer.state_dict(),
                        'args': args.state_dict(),
                    }, local_out_ckpt)
                    if best_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best)
                dist.barrier()

        me.synchronize_between_processes()
        stats = {k: meter.global_avg for k, meter in me.meters.items()}
        log(f'     [ep{ep}] Lm={stats["Lm"]:.3f}, Lt={stats["Lt"]:.3f}, Acc m&t: {stats["Accm"]:.2f}/{stats["Acct"]:.2f}')

        # epoch end val（eval bs=1）
        val_Lm, val_Lt, val_acc_m, val_acc_t, val_phys, tot, cost = trainer.eval_ep(ld_val)
        best_updated = best_tail > val_Lt
        best_tail, best_tail_acc = min(best_tail, val_Lt), max(best_tail_acc, val_acc_t)
        log(f' [*] [ep{ep}]  (val {tot})  Lm: {val_Lm:.4f}, Lt: {val_Lt:.4f}, Acc m&t: {val_acc_m:.2f} {val_acc_t:.2f}, PhysRel: {val_phys:.4f},  cost: {cost:.2f}s')

        if dist.is_local_master():
            rec = {
                'epoch': ep,
                'Lm_tr': float(stats.get('Lm', float('nan'))),
                'Lt_tr': float(stats.get('Lt', float('nan'))),
                'Accm_tr': float(stats.get('Accm', float('nan'))),
                'Acct_tr': float(stats.get('Acct', float('nan'))),
                'Lm_val': float(val_Lm),
                'Lt_val': float(val_Lt),
                'Accm_val': float(val_acc_m),
                'Acct_val': float(val_acc_t),
                'PhysRel_val': float(val_phys)
            }
            metrics_hist.append(rec)
            try:
                append_jsonl(os.path.join(args.local_out_dir_path, 'metrics.jsonl'), rec)
                save_metrics_plot(metrics_hist, args.local_out_dir_path, title=args.exp_name)
            except Exception as e:
                log(f'[plot/save metrics failed] {e}')

            local_out_ckpt = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
            local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')
            torch.save({
                'epoch': ep+1, 'iter': (ep+1)*iters_train,
                'trainer': trainer.state_dict(),
                'args': args.state_dict(),
            }, local_out_ckpt)
            if best_updated:
                shutil.copy(local_out_ckpt, local_out_ckpt_best)
        dist.barrier()

    total_time = f'{(time.time() - start_time) / 3600:.1f}h'
    log(f'  [*] [finish]  Total cost: {total_time}')

    dist.barrier()
    if LOG_FH is not None:
        LOG_FH.close()

class NullDDP(torch.nn.Module):
    def __init__(self, module, *args, **kwargs):
        super(NullDDP, self).__init__()
        self.module = module
        self.require_backward_grad_sync = False
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

if __name__ == '__main__':
    try:
        main_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()






'''
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29502 train_precip_varsr.py \
  --wandb_flag 0 \
  --fp16 0 \
  --phys_block 13 \
  --data_root /mnt/data2/fjx/VARSR-master/data \
  --dem_file /mnt/data2/fjx/VARSR-master/data/dem.tif \
  --vae_model_path /mnt/data2/fjx/VARSR-master/VQVAE_mask_results5/checkpoints/checkpoint_best.pth \
  --exp_name parsr_stage2 \
  --batch_size 1 \
  --glb_batch_size  1 \
  --workers 0 \
  --ep 50 \
  --tlr 2e-4 \
  --twd 0.0 

'''