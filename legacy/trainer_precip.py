# trainer_precip.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import dist
from typing import Tuple, Union, Optional
from torch.utils.data import DataLoader
from utils.misc import MetricLogger
from utils.amp_sc import AmpOptimizer

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

Ten = torch.Tensor
FTen = torch.Tensor
ITen = torch.LongTensor

def denorm_mm_per_h(x_norm: torch.Tensor, log_mean: float = None, log_std: float = None) -> torch.Tensor:
    # x_norm in [0,1] => mm/h via min-max inverse: r = x_norm * 140
    return torch.clamp(x_norm * 140.0, min=0.0)

def sum_pool2d(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    Block-sum pooling with kernel/stride = k.
    If H/W are not divisible by k, crop to largest divisible region.
    """
    B, C, H, W = x.shape
    Hc = (H // k) * k
    Wc = (W // k) * k
    if Hc != H or Wc != W:
        x = x[:, :, :Hc, :Wc]
    return F.avg_pool2d(x, kernel_size=k, stride=k) * (k * k)

class PrecipVARTrainer(object):
    def __init__(
        self, device, patch_nums: Tuple[int, ...], resos: Tuple[int, ...],
        vae_local, var_wo_ddp, var_ddp,
        var_opt: AmpOptimizer, label_smooth: float, wandb_flag: bool,
        exp_name: str,
        # physics args
        log_mean: float, log_std: float,
        lambda_phys: float = 1e-3,
        phys_warmup_iters: int = 5000,
        use_extreme: bool = False,
        extreme_q: float = 0.995,
        lambda_extreme: float = 1e-3,
        block_size: int = 78,
    ):
        super().__init__()
        self.device = device
        self.var = var_ddp
        self.var_wo_ddp = var_wo_ddp
        self.vae_local = vae_local
        self.quantize_local = vae_local.quantize

        self.var_opt = var_opt
        self.wandb_flag = wandb_flag

        if SummaryWriter is not None:
            self.tb_writer = SummaryWriter(
                log_dir=f'/mnt/data2/fjx/VARSR-master/tensorboard_logs/{exp_name}'
            )
        else:
            self.tb_writer = None

        self.exp_name = exp_name

        self.label_smooth = label_smooth
        self.train_loss = nn.CrossEntropyLoss(label_smoothing=label_smooth, reduction='none')
        self.val_loss = nn.CrossEntropyLoss(label_smoothing=0.0, reduction='mean')

        self.patch_nums, self.resos = patch_nums, resos
        self.L = sum(pn * pn for pn in patch_nums)
        self.start_token = self.L - patch_nums[-1] * patch_nums[-1]
        self.begin_ends = []
        cur = 0
        for pn in patch_nums:
            self.begin_ends.append((cur, cur + pn * pn))
            cur += pn * pn

        # physics
        self.log_mean = float(log_mean)
        self.log_std  = float(log_std)
        self.lambda_phys = float(lambda_phys)
        self.phys_warmup_iters = int(phys_warmup_iters)

        # extreme loss disabled by request
        self.use_extreme = False
        self.extreme_q = float(extreme_q)
        self.lambda_extreme = float(lambda_extreme)

        # block conservation
        self.block_size = int(block_size)

        self.global_iter = 0
        # rng
        if hasattr(self.var_wo_ddp, 'rng'):
            del self.var_wo_ddp.rng
        self.var_wo_ddp.rng = torch.Generator(device=device)

    @torch.no_grad()
    def eval_ep(self, ld_val: DataLoader):
        tot = 0
        L_mean, L_tail, acc_mean, acc_tail = 0, 0, 0, 0
        phys_rel_err = 0.0
        stt = time.time()
        training = self.var_wo_ddp.training
        self.var_wo_ddp.eval()
        for batch in ld_val:
            inp = batch["pixel_values"].to(self.device, non_blocking=True)          # Bx3xHxW (GT输入)
            lr_inp = batch["conditioning_pixel_values"].to(self.device, non_blocking=True)  # Bx3xHxW
            label_B = batch["label_B"].to(self.device, non_blocking=True)
            B, V = inp.size(0), self.vae_local.vocab_size
            pn = self.patch_nums[-1]
            Cvae = self.vae_local.Cvae

            # 编码 GT token
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp)
            gt_BL = torch.cat(gt_idx_Bl[0:len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l = self.quantize_local.idxBl_to_var_input(idx_N_list)

            # VAR 前向
            logits_BLV, last_layer_cond, last_stage_discrete_embed, mask_wo_prev = self.var_wo_ddp(
                x_BLCv_wo_first_l, label_B, lr_inp, text_hidden=None,
                last_layer_gt=gt_idx_Bl[-1], last_layer_gt_discrete=gt_idx_Bl[-2], lr_inp_scale=None
            )

            # CE 统计
            gt_BL = torch.cat((gt_BL[:, :-self.var_wo_ddp.last_level_pns],
                               gt_BL[:, -self.var_wo_ddp.last_level_pns:][mask_wo_prev].view(B, -1)), dim=1)
            L_mean += self.val_loss(logits_BLV.contiguous().data.view(-1, V), gt_BL.view(-1)) * B
            L_tail += self.val_loss(logits_BLV.contiguous().data[:, self.start_token:].reshape(-1, V),
                                    gt_BL[:, self.start_token:].reshape(-1)) * B
            acc_mean += (logits_BLV.contiguous().data.argmax(dim=-1) == gt_BL).sum() * (100/gt_BL.shape[1])
            acc_tail += (logits_BLV.contiguous().data[:, self.start_token:].argmax(dim=-1) == gt_BL[:, self.start_token:]).sum() * (100/(gt_BL.shape[1]-self.start_token))

            # 端到端重建
            last_layer_gt_cont_masked = gt_idx_Bl[-1][mask_wo_prev].view(B, -1, Cvae)
            z_cond = last_layer_cond

            bs, m, Cv = last_layer_gt_cont_masked.shape
            Cm = z_cond.size(-1)
            target = last_layer_gt_cont_masked.reshape(bs * m, Cv)
            z = z_cond.reshape(bs * m, Cm)
            diff_mul = getattr(self.var_wo_ddp, "diffusion_batch_mul", 1)
            if diff_mul > 1:
                target_rep = target.repeat(diff_mul, 1)
                z_rep = z.repeat(diff_mul, 1)
            else:
                target_rep, z_rep = target, z

            diff_loss_eval, pred_residual_rep, timesteps, t_weight = self.var_wo_ddp.diffloss(
                target=target_rep, z=z_rep, mask=None
            )
            if diff_mul > 1:
                pred_residual = pred_residual_rep.view(diff_mul, bs * m, Cv).mean(dim=0)
            else:
                pred_residual = pred_residual_rep
            pred_residual = pred_residual.view(bs, m, Cv)

            fused_masked = last_stage_discrete_embed + pred_residual
            full_last_discrete = self.quantize_local.embedding(gt_idx_Bl[-2])  # (B, L_last, Cvae)
            full_last_discrete[mask_wo_prev] = fused_masked.reshape(-1, Cv)
            f_hat_full = full_last_discrete.transpose(1, 2).reshape(B, Cv, pn, pn)
            pred_rgb = self.vae_local.fhat_to_img(f_hat_full).add_(1).mul_(0.5)

            # 分块守恒相对误差监控
            pred_rain = torch.clamp(pred_rgb[:, 0:1], 0.0, 1.0)
            gt_rain   = torch.clamp(inp[:, 0:1], 0.0, 1.0)
            pred_mm = denorm_mm_per_h(pred_rain, self.log_mean, self.log_std)
            gt_mm   = denorm_mm_per_h(gt_rain, self.log_mean, self.log_std)

            pred_blk = sum_pool2d(pred_mm, self.block_size)
            gt_blk   = sum_pool2d(gt_mm, self.block_size)
            rel = torch.abs(pred_blk - gt_blk) / (gt_blk + 1e-6)
            phys_rel_err += rel.mean(dim=(1,2,3)).sum().item()

            tot += B
        self.var_wo_ddp.train(training)

        stats = torch.tensor([L_mean.item(), L_tail.item(), acc_mean.item(), acc_tail.item(), phys_rel_err, tot],
                             device=self.device)
        if dist.initialized():
            dist.allreduce(stats)
        tot = round(stats[-1].item())
        stats = stats / max(tot,1)
        L_mean, L_tail, acc_mean, acc_tail, phys_rel_err, _ = stats.tolist()
        return L_mean, L_tail, acc_mean, acc_tail, phys_rel_err, tot, time.time()-stt

    def train_step(
        self, it: int, g_it: int, stepping: bool, metric_lg: MetricLogger,
        inp_B3HW: FTen, lr_inp: Union[ITen, FTen], label_B,
        text, prog_si: int, prog_wp_it: float, lr, wd,
        loss_dict: Optional[dict] = None,
    ):
        # 记录到TensorBoard
        if self.tb_writer is not None and loss_dict:
            for k, v in loss_dict.items():
                self.tb_writer.add_scalar(f'train/{k}', v, global_step=g_it)
        self.global_iter = g_it
        self.var.require_backward_grad_sync = stepping

        # 进度/分段训练参数（保持官方逻辑）
        self.var_wo_ddp.prog_si = self.vae_local.quantize.prog_si = prog_si

        B, V = inp_B3HW.shape[0], self.vae_local.vocab_size
        pn = self.patch_nums[-1]
        Cvae = self.vae_local.Cvae

        with torch.no_grad():
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp_B3HW)
            gt_BL = torch.cat(gt_idx_Bl[0:len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l: Ten = self.quantize_local.idxBl_to_var_input(idx_N_list)

        with self.var_opt.amp_ctx:
            logits_BLV, last_layer_cond, last_stage_discrete_embed, mask_wo_prev = self.var_wo_ddp(
                x_BLCv_wo_first_l, label_B, lr_inp, text_hidden=None,
                last_layer_gt=gt_idx_Bl[-1], last_layer_gt_discrete=gt_idx_Bl[-2], lr_inp_scale=None
            )

            # CE 目标对齐（保留原逻辑）
            gt_BL = torch.cat((gt_BL[:, :-self.var_wo_ddp.last_level_pns],
                               gt_BL[:, -self.var_wo_ddp.last_level_pns:][mask_wo_prev].view(B, -1)), dim=1)
            logits_loss = self.train_loss(logits_BLV.contiguous().view(-1, V), gt_BL.view(-1)).view(B, -1)
            logits_loss = logits_loss.mean()

            # Diffusion 残差预测
            last_layer_gt_cont_masked = gt_idx_Bl[-1][mask_wo_prev].view(B, -1, Cvae)
            z_cond = last_layer_cond
            bs, m, Cv = last_layer_gt_cont_masked.shape
            Cm = z_cond.size(-1)
            target = last_layer_gt_cont_masked.reshape(bs * m, Cv)
            z = z_cond.reshape(bs * m, Cm)
            diff_mul = getattr(self.var_wo_ddp, "diffusion_batch_mul", 1)
            if diff_mul > 1:
                target_rep = target.repeat(diff_mul, 1)
                z_rep = z.repeat(diff_mul, 1)
            else:
                target_rep, z_rep = target, z

            diff_loss, pred_residual_rep, timesteps, t_weight = self.var_wo_ddp.diffloss(
                target=target_rep, z=z_rep, mask=None
            )
            if diff_mul > 1:
                pred_residual = pred_residual_rep.view(diff_mul, bs * m, Cv).mean(dim=0)
                t_weight_mean = t_weight.view(diff_mul, bs * m, -1).mean(dim=0)
            else:
                pred_residual = pred_residual_rep
                t_weight_mean = t_weight

            pred_residual = pred_residual.view(bs, m, Cv)

            # 融合并重建完整 latent
            fused_masked = last_stage_discrete_embed + pred_residual
            full_last_discrete = self.quantize_local.embedding(gt_idx_Bl[-2])  # (B, L_last, Cvae)
            full_last_discrete[mask_wo_prev] = fused_masked.reshape(-1, Cv)
            f_hat_full = full_last_discrete.transpose(1, 2).reshape(B, Cv, pn, pn)

            # 解码为图像 [0,1]
            pred_rgb = self.vae_local.fhat_to_img(f_hat_full).add_(1).mul_(0.5)

            # 分块守恒物理损失
            pred_rain = torch.clamp(pred_rgb[:, 0:1], 0.0, 1.0)
            gt_rain   = torch.clamp(inp_B3HW[:, 0:1], 0.0, 1.0)
            pred_mm = denorm_mm_per_h(pred_rain, self.log_mean, self.log_std)
            gt_mm   = denorm_mm_per_h(gt_rain, self.log_mean, self.log_std)

            pred_blk = sum_pool2d(pred_mm, self.block_size)
            gt_blk   = sum_pool2d(gt_mm, self.block_size)
            L_phys_b = torch.abs(pred_blk - gt_blk) / (gt_blk + 1e-6)

            phys_w = self.lambda_phys * min(1.0, float(max(self.global_iter, 0)) / max(self.phys_warmup_iters,1))
            L_phys = L_phys_b.mean() * phys_w

            # 不做极端损失
            L_extreme = torch.tensor(0.0, device=inp_B3HW.device)

            # 按 t 加权
            w_t = t_weight_mean.mean()
            L_phys = w_t * L_phys

            loss = logits_loss + 2.0 * diff_loss + L_phys

        grad_norm, scale_log2 = self.var_opt.backward_clip_step(loss=loss, stepping=stepping)

        # stats
        pred_BL = logits_BLV.data.argmax(dim=-1)
        Lmean = self.val_loss(logits_BLV.contiguous().view(-1, V), gt_BL.view(-1)).item()
        acc_mean = (pred_BL == gt_BL).float().mean().item() * 100
        Ltail = self.val_loss(logits_BLV.contiguous().data[:, self.start_token:].reshape(-1, V),
                              gt_BL[:, self.start_token:].reshape(-1)).item()
        acc_tail = (pred_BL[:, self.start_token:] == gt_BL[:, self.start_token:]).float().mean().item() * 100

        phys_rel = L_phys_b.mean().item()

        metric_lg.update(Lm=Lmean, Lt=Ltail, Accm=acc_mean, Acct=acc_tail, tnm=grad_norm.item())

        self.var_wo_ddp.prog_si = self.vae_local.quantize.prog_si = -1
        return grad_norm, scale_log2, {
            "L_total": float(loss.item()),
            "L_logits": float(logits_loss.item()),
            "L_diff": float(diff_loss.item()),
            "L_phys": float(L_phys.item()),
            "L_extreme": 0.0,
            "phys_rel": float(phys_rel),
            "lr": float(lr),
            "wd": float(wd),
        }

    def state_dict(self):
        state = {'config': {
            'patch_nums': self.patch_nums,
            'resos': self.resos,
        }}
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                state[k] = m.state_dict()
        return state

    # def load_state_dict(self, state, strict=True, skip_vae=False):
    #     for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
    #         if skip_vae and 'vae' in k:
    #             continue
    #         m = getattr(self, k)
    #         if m is not None:
    #             if hasattr(m, '_orig_mod'):
    #                 m = m._orig_mod
    #             ret = m.load_state_dict(state[k], strict=strict)
    #             if ret is not None:
    #                 missing, unexpected = ret
    #                 print(f'[PrecipVARTrainer.load_state_dict] {k} missing:  {missing}')
    #                 print(f'[PrecipVARTrainer.load_state_dict] {k} unexpected:  {unexpected}')
    def load_state_dict(self, state, strict=True, skip_vae=False):
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            if skip_vae and 'vae' in k:
                continue

            if k not in state:
                print(f"[PrecipVARTrainer.load_state_dict] skip missing key in ckpt: {k}")
                continue

            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                ret = m.load_state_dict(state[k], strict=strict)
                if ret is not None:
                    missing, unexpected = ret
                    print(f'[PrecipVARTrainer.load_state_dict] {k} missing:  {missing}')
                    print(f'[PrecipVARTrainer.load_state_dict] {k} unexpected:  {unexpected}')

