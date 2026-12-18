from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import distributed as tdist, nn as nn
from torch.nn import functional as F
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
# import dist


# this file only provides the VectorQuantizer2 used in VQVAE
__all__ = ['VectorQuantizer2',]


def _dist_is_initialized() -> bool:
    # 兼容 DataParallel：未初始化分布式时返回 False
    try:
        return tdist.is_available() and tdist.is_initialized()
    except Exception:
        return False

def _get_world_size_safe(default: int = 1) -> int:
    # 兼容 DataParallel：未初始化分布式时 world_size=1
    try:
        return tdist.get_world_size() if _dist_is_initialized() else default
    except Exception:
        return default

class VectorQuantizer2(nn.Module):
    # VQGAN originally use beta=1.0, never tried 0.25; SD seems using 0.25
    def __init__(
        self, vocab_size, Cvae, using_znorm, beta: float = 0.25,
        default_qresi_counts=0, v_patch_nums=None, quant_resi=0.5, share_quant_resi=4,  # share_quant_resi: args.qsr
        # 新增配置（保持默认等价旧逻辑）
        bg_k: int = 1,                          # 背景token池大小；默认1保持旧逻辑  # 新增
        min_pn_for_bg_enforce: int = 0,         # 仅当 pn>=此值时才强制背景；默认0保持旧逻辑  # 新增
        fg_exclude_bg: bool = False,            # 是否禁止前景选择背景池；默认False保持旧逻辑  # 新增
        mask_downsample_mode: str = 'nearest',  # 掩膜下采样方式；默认nearest保持旧逻辑  # 新增
        mask_thr_uniform: float = 0.5,          # 统一阈值；默认0.5保持旧逻辑  # 新增
        mask_thr_schedule: Optional[dict] = None,  # {pn: thr}，优先级高于统一阈值；默认None  # 新增
        vq_fg_weight: float = 0.0               # 最后尺度VQ前景额外权重；0关闭（旧逻辑）  # 新增
    ):
        super().__init__()
        self.vocab_size: int = vocab_size
        self.Cvae: int = Cvae
        self.using_znorm: bool = using_znorm
        self.v_patch_nums: Tuple[int] = v_patch_nums
        
        self.quant_resi_ratio = quant_resi
        if share_quant_resi == 0:   # non-shared: \phi_{1 to K} for K scales
            self.quant_resi = PhiNonShared([(Phi(Cvae, quant_resi) if abs(quant_resi) > 1e-6 else nn.Identity()) for _ in range(default_qresi_counts or len(self.v_patch_nums))])
        elif share_quant_resi == 1: # fully shared: only a single \phi for K scales
            self.quant_resi = PhiShared(Phi(Cvae, quant_resi) if abs(quant_resi) > 1e-6 else nn.Identity())
        else:                       # partially shared: \phi_{1 to share_quant_resi} for K scales
            self.quant_resi = PhiPartiallyShared(nn.ModuleList([(Phi(Cvae, quant_resi) if abs(quant_resi) > 1e-6 else nn.Identity()) for _ in range(share_quant_resi)]))
        
        self.register_buffer('ema_vocab_hit_SV', torch.full((len(self.v_patch_nums), self.vocab_size), fill_value=0.0))
        self.record_hit = 0
        
        self.beta: float = beta
        self.embedding = nn.Embedding(self.vocab_size, self.Cvae)
        
        # only used for progressive training of VAR (not supported yet, will be tested and supported in the future)
        self.prog_si = -1   # progressive training: not supported yet, prog_si always -1

        # 新增：可选策略配置（默认等价旧逻辑）
        self.bg_k = int(bg_k)
        self.min_pn_for_bg_enforce = int(min_pn_for_bg_enforce)
        self.fg_exclude_bg = bool(fg_exclude_bg)
        self.mask_downsample_mode = str(mask_downsample_mode)
        self.mask_thr_uniform = float(mask_thr_uniform)
        self.mask_thr_schedule = dict(mask_thr_schedule) if mask_thr_schedule else {}
        self.vq_fg_weight = float(vq_fg_weight)

        # 新增：一次前向的调试统计（供trainer读取日志）
        self.debug_last_stats = {}

    def eini(self, eini):
        if eini > 0: nn.init.trunc_normal_(self.embedding.weight.data, std=eini)
        elif eini < 0: self.embedding.weight.data.uniform_(-abs(eini) / self.vocab_size, abs(eini) / self.vocab_size)
    
    def extra_repr(self) -> str:
        return f'{self.v_patch_nums}, znorm={self.using_znorm}, beta={self.beta}  |  S={len(self.v_patch_nums)}, quant_resi={self.quant_resi_ratio}'
    
    # ===================== `forward` is only used in VAE training =====================

    def forward(
        self,
        f_BChw: torch.Tensor,
        ret_usages: bool = False,
        mask: Optional[torch.Tensor] = None,
        bg_index: int = 0
    ) -> Tuple[torch.Tensor, List[float], torch.Tensor]:
        # 保持计算与原来一致，移除所有 inplace，并避免变量名冲突
        if f_BChw.dtype != torch.float32:
            f_BChw = f_BChw.float()
        B, C, H_, W_ = f_BChw.shape
        f_no_grad = f_BChw.detach()
        f_rest = f_no_grad.clone()
        f_hat = torch.zeros_like(f_rest)

        with torch.cuda.amp.autocast(enabled=False):
            mean_vq_loss = torch.tensor(0.0, device=f_BChw.device)
            vocab_hit_V = torch.zeros(self.vocab_size, dtype=torch.float, device=f_BChw.device)
            SN = len(self.v_patch_nums)

            # 新增：本次前向统计（最后一尺度记录）
            dbg = {'bg_enforced_ratio': 0.0, 'fg_to_bg_rate': 0.0, 'mask_cov': 0.0,
                   'mask_thr': None, 'pn': None, 'vq_commit_last': 0.0, 'vq_code_last': 0.0}

            for si, pn in enumerate(self.v_patch_nums):  # from small to large
                # 近邻搜索（权重用 detach，保持“不进图”与 .data 等价但安全）
                if self.using_znorm:
                    rest_NC = (F.interpolate(f_rest, size=(pn, pn), mode='area')
                            .permute(0, 2, 3, 1).reshape(-1, C)) if (si != SN - 1) else \
                            f_rest.permute(0, 2, 3, 1).reshape(-1, C)
                    rest_NC = F.normalize(rest_NC, dim=-1)
                    E = self.embedding.weight.detach()
                    sim_NV = rest_NC @ F.normalize(E.T, dim=0)  # 新增：保留相似度矩阵用于子集选择
                    idx_N = torch.argmax(sim_NV, dim=1)
                else:
                    rest_NC = (F.interpolate(f_rest, size=(pn, pn), mode='area')
                            .permute(0, 2, 3, 1).reshape(-1, C)) if (si != SN - 1) else \
                            f_rest.permute(0, 2, 3, 1).reshape(-1, C)
                    E = self.embedding.weight.detach()
                    d_NV = torch.sum(rest_NC.square(), dim=1, keepdim=True) + torch.sum(E.square(), dim=1, keepdim=False)
                    d_NV = d_NV.addmm(rest_NC, E.T, alpha=-2, beta=1)  # (N,V)
                    idx_N = torch.argmin(d_NV, dim=1)

                # 掩膜强制背景/前景限制（可选；默认：nearest+0.5；pn门控）  # 新增
                if mask is not None and pn >= self.min_pn_for_bg_enforce:
                    mask_pn = F.interpolate(mask.float(), size=(pn, pn), mode=self.mask_downsample_mode).clamp(0, 1)
                    thr = float(self.mask_thr_schedule.get(int(pn), self.mask_thr_uniform))
                    mask_flat = (mask_pn.view(-1) > thr)  # True=前景
                    idx_N = idx_N.clone()

                    bg_lo = int(bg_index)
                    bg_hi = min(bg_lo + max(self.bg_k, 1), self.vocab_size)
                    bg_ids = torch.arange(bg_lo, bg_hi, device=f_BChw.device)
                    nonbg_mask_V = torch.ones(self.vocab_size, dtype=torch.bool, device=f_BChw.device)
                    nonbg_mask_V[bg_lo:bg_hi] = False
                    nonbg_ids = nonbg_mask_V.nonzero(as_tuple=False).view(-1)

                    # 背景位置：只在背景池里选最近邻；bg_k==1 时等价 idx=bg_index
                    if (~mask_flat).any():
                        if self.bg_k > 1:
                            if self.using_znorm:
                                sel = sim_NV[~mask_flat][:, bg_ids]
                                idx_local = torch.argmax(sel, dim=1)
                            else:
                                sel = d_NV[~mask_flat][:, bg_ids]
                                idx_local = torch.argmin(sel, dim=1)
                            idx_N_bg = bg_ids[idx_local]
                            idx_N[~mask_flat] = idx_N_bg
                        else:
                            idx_N[~mask_flat] = int(bg_index)

                    # 前景位置：可选禁止选择背景池
                    fg_to_bg_rate = 0.0
                    if self.fg_exclude_bg and mask_flat.any():
                        if self.using_znorm:
                            sel = sim_NV[mask_flat][:, nonbg_ids]
                            idx_local = torch.argmax(sel, dim=1)
                        else:
                            sel = d_NV[mask_flat][:, nonbg_ids]
                            idx_local = torch.argmin(sel, dim=1)
                        idx_N_fg = nonbg_ids[idx_local]
                        idx_N[mask_flat] = idx_N_fg
                    else:
                        if mask_flat.any() and self.bg_k >= 1:
                            fg_idx = idx_N[mask_flat]
                            in_bg = (fg_idx >= bg_lo) & (fg_idx < bg_hi)
                            fg_to_bg_rate = in_bg.float().mean().item()

                    # 统计（仅在最后一尺度记录）
                    if si == SN - 1:
                        dbg['mask_cov'] = mask_pn.mean().item()
                        dbg['mask_thr'] = thr
                        dbg['pn'] = int(pn)
                        dbg['bg_enforced_ratio'] = (~mask_flat).float().mean().item()
                        dbg['fg_to_bg_rate'] = fg_to_bg_rate

                # 命中计数 + 可选分布式 all_reduce
                hit_V = idx_N.bincount(minlength=self.vocab_size).float()
                if self.training and _dist_is_initialized():
                    handler = tdist.all_reduce(hit_V, async_op=True)
                else:
                    handler = None

                # 量化嵌入 -> h，并更新 f_hat / f_rest（非 inplace）
                idx_Bhw = idx_N.view(B, pn, pn)
                if si != SN - 1:
                    h_BChw = F.interpolate(self.embedding(idx_Bhw).permute(0, 3, 1, 2),
                                        size=(H_, W_), mode='bicubic').contiguous()
                else:
                    h_BChw = self.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()

                # 残差卷积（与原一致，输入比例 si/(SN-1)）
                h_BChw = self.quant_resi[si / (SN - 1)](h_BChw)
                f_hat = f_hat + h_BChw
                f_rest = f_rest - h_BChw

                # EMA（仅 DDP 初始化时），非 inplace，避免广播视图被原地改
                if self.training and _dist_is_initialized() and handler is not None:
                    handler.wait()
                    with torch.no_grad():
                        if self.record_hit == 0:
                            self.ema_vocab_hit_SV[si] = hit_V.clone()
                        elif self.record_hit < 100:
                            self.ema_vocab_hit_SV[si] = self.ema_vocab_hit_SV[si] * 0.9 + hit_V * 0.1
                        else:
                            self.ema_vocab_hit_SV[si] = self.ema_vocab_hit_SV[si] * 0.99 + hit_V * 0.01
                        self.record_hit += 1

                vocab_hit_V = vocab_hit_V + hit_V

                # VQ 损失：仅最后一尺度按mask加权（可选），其余尺度保持原逻辑  # 新增
                if si == SN - 1 and (mask is not None) and (self.vq_fg_weight > 0):
                    w_hw = F.interpolate(mask.float(), size=(H_, W_), mode='area').clamp(0, 1)
                    w = 1.0 + self.vq_fg_weight * w_hw
                    e2_commit = (f_hat.detach() - f_BChw).pow(2).mean(dim=1, keepdim=True)
                    e2_code   = (f_hat - f_no_grad).pow(2).mean(dim=1, keepdim=True)
                    commit = (e2_commit * w).sum() / (w.sum() + 1e-8)
                    code   = (e2_code   * w).sum() / (w.sum() + 1e-8)
                    mean_vq_loss = mean_vq_loss + commit * self.beta + code
                    dbg['vq_commit_last'] = float(commit.item())
                    dbg['vq_code_last'] = float(code.item())
                else:
                    mean_vq_loss = mean_vq_loss + F.mse_loss(f_hat.detach(), f_BChw) * self.beta + F.mse_loss(f_hat, f_no_grad)

            mean_vq_loss = mean_vq_loss * (1.0 / SN)
            # 最终重建（非 inplace）
            f_hat = (f_hat.detach() - f_no_grad) + f_BChw

        # 分布式安全的 margin
        ws = _get_world_size_safe(1)
        margin = ws * (f_BChw.numel() / f_BChw.shape[1]) / self.vocab_size * 0.08
        usages = [(self.ema_vocab_hit_SV[si] >= margin).float().mean().item() * 100 for si, _ in enumerate(self.v_patch_nums)] if ret_usages else None

        # 新增：存储调试信息（trainer会读取）
        self.debug_last_stats = dbg

        return f_hat, usages, mean_vq_loss



    # ===================== 工具/推断接口，保持原逻辑 =====================
    def embed_to_fhat(self, ms_h_BChw: List[torch.Tensor], all_to_max_scale=True, last_one=False) -> Union[List[torch.Tensor], torch.Tensor]:
        ls_f_hat_BChw = []
        B = ms_h_BChw[0].shape[0]
        H = W = self.v_patch_nums[-1]
        SN = len(self.v_patch_nums)
        if all_to_max_scale:
            f_hat = ms_h_BChw[0].new_zeros(B, self.Cvae, H, W, dtype=torch.float32)
            for si, pn in enumerate(self.v_patch_nums):
                h_BChw = ms_h_BChw[si]
                if si < len(self.v_patch_nums) - 1:
                    h_BChw = F.interpolate(h_BChw, size=(H, W), mode='bicubic')
                h_BChw = self.quant_resi[si/(SN-1)](h_BChw)
                f_hat = f_hat + h_BChw
                if last_one:
                    ls_f_hat_BChw = f_hat
                else:
                    ls_f_hat_BChw.append(f_hat.clone())
        else:
            f_hat = ms_h_BChw[0].new_zeros(B, self.Cvae, self.v_patch_nums[0], self.v_patch_nums[0], dtype=torch.float32)
            for si, pn in enumerate(self.v_patch_nums):
                f_hat = F.interpolate(f_hat, size=(pn, pn), mode='bicubic')
                h_BChw = self.quant_resi[si/(SN-1)](ms_h_BChw[si])
                f_hat = f_hat + h_BChw
                if last_one:
                    ls_f_hat_BChw = f_hat
                else:
                    ls_f_hat_BChw.append(f_hat)
        return ls_f_hat_BChw
    
    def f_to_idxBl_or_fhat(self, f_BChw: torch.Tensor, to_fhat: bool, v_patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None) -> List[Union[torch.Tensor, torch.LongTensor]]:
        B, C, H, W = f_BChw.shape
        f_no_grad = f_BChw.detach()
        f_rest = f_no_grad.clone()
        f_hat = torch.zeros_like(f_rest)

        idx_N_list: List[torch.Tensor] = []
        f_hat_or_idx_Bl: List[torch.Tensor] = []

        patch_hws = [(pn, pn) if isinstance(pn, int) else (pn[0], pn[1]) for pn in (v_patch_nums or self.v_patch_nums)]
        assert patch_hws[-1][0] == H and patch_hws[-1][1] == W, f'{patch_hws[-1]=} != ({H=}, {W=})'

        SN = len(patch_hws)
        for si, (ph, pw) in enumerate(patch_hws):
            if 0 <= self.prog_si < si:
                break
            z_NC = (F.interpolate(f_rest, size=(ph, pw), mode='area').permute(0, 2, 3, 1).reshape(-1, C)) if (si != SN - 1) else f_rest.permute(0, 2, 3, 1).reshape(-1, C)
            if self.using_znorm:
                z_NC = F.normalize(z_NC, dim=-1)
                idx_N = torch.argmax(z_NC @ F.normalize(self.embedding.weight.T, dim=0), dim=1)
            else:
                d_no_grad = torch.sum(z_NC.square(), dim=1, keepdim=True) + torch.sum(self.embedding.weight.square(), dim=1, keepdim=False)
                d_no_grad = d_no_grad.addmm(z_NC, self.embedding.weight.T, alpha=-2, beta=1)
                idx_gt = torch.argmin(d_no_grad, dim=1)
                idx_N = idx_gt

            idx_Bhw = idx_N.view(B, ph, pw)
            h_BChw = F.interpolate(self.embedding(idx_Bhw).permute(0, 3, 1, 2), size=(H, W), mode='bicubic').contiguous() if (si != SN - 1) else self.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()
            if si != SN - 1:
                h_BChw = self.quant_resi[si / (SN - 1)](h_BChw)

            f_hat = f_hat + h_BChw
            if si == SN - 1:
                f_rest_wo_last_discrete = f_rest.clone()
            f_rest = f_rest - h_BChw

            idx_N_list.append(idx_N.reshape(B, ph * pw))
            f_hat_or_idx_Bl.append(f_hat.clone() if to_fhat else idx_N.reshape(B, ph * pw))

        f_hat_or_idx_Bl.append(
            f_rest_wo_last_discrete.clone()
            .permute(0, 2, 3, 1)
            .reshape(-1, ph * pw, self.Cvae)
        )
        return f_hat_or_idx_Bl, idx_N_list

    
    # ===================== idxBl_to_var_input: only used in VAR training, for getting teacher-forcing input =====================
    def idxBl_to_var_input(self, gt_ms_idx_Bl: List[torch.Tensor], v_patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None) -> torch.Tensor:
        next_scales = []
        B = gt_ms_idx_Bl[0].shape[0]
        C = self.Cvae
        if v_patch_nums is None:
            v_patch_nums = self.v_patch_nums
        H = W = v_patch_nums[-1]
        SN = len(v_patch_nums)

        f_hat = gt_ms_idx_Bl[0].new_zeros(B, C, H, W, dtype=torch.float32)
        pn_next: int = v_patch_nums[0]
        for si in range(SN - 1):
            if self.prog_si == 0 or (0 <= self.prog_si - 1 < si):
                break
            h_BChw = F.interpolate(self.embedding(gt_ms_idx_Bl[si]).transpose(1, 2).view(B, C, pn_next, pn_next), size=(H, W), mode='bicubic')
            f_hat = f_hat + self.quant_resi[si / (SN - 1)](h_BChw)
            pn_next = v_patch_nums[si + 1]
            next_scales.append(F.interpolate(f_hat, size=(pn_next, pn_next), mode='area').view(B, C, -1).transpose(1, 2))
        return torch.cat(next_scales, dim=1) if len(next_scales) else None  # cat BlCs to BLC, this should be float32

    def idxBl_to_input(self, gt_ms_idx_Bl: List[torch.Tensor], v_patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None) -> torch.Tensor:
        next_scales = []
        B = gt_ms_idx_Bl[0].shape[0]
        C = self.Cvae
        if v_patch_nums is None:
            v_patch_nums = self.v_patch_nums
        H = W = v_patch_nums[-1]
        SN = len(v_patch_nums)

        f_hat = gt_ms_idx_Bl[0].new_zeros(B, C, H, W, dtype=torch.float32)
        pn_next: int = v_patch_nums[0]
        for si in range(SN):
            pn_next = v_patch_nums[si]
            if self.prog_si == 0 or (0 <= self.prog_si - 1 < si):
                break
            h_BChw = F.interpolate(self.embedding(gt_ms_idx_Bl[si]).transpose(1, 2).view(B, C, pn_next, pn_next), size=(H, W), mode='bicubic')
            f_hat = f_hat + self.quant_resi[si / (SN - 1)](h_BChw)
            next_scales.append(F.interpolate(f_hat, size=(pn_next, pn_next), mode='area').view(B, C, -1).transpose(1, 2))
        return torch.cat(next_scales, dim=1) if len(next_scales) else None  # cat BlCs to BLC, this should be float32
    
    # ===================== get_next_autoregressive_input: only used in VAR inference, for getting next step's input =====================
    def get_next_autoregressive_input(self, si: int, SN: int, f_hat: torch.Tensor, h_BChw: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        HW = self.v_patch_nums[-1]
        if si != SN - 1:
            h = self.quant_resi[si / (SN - 1)](F.interpolate(h_BChw, size=(HW, HW), mode='bicubic'))
            f_hat = f_hat + h
            return f_hat, F.interpolate(f_hat, size=(self.v_patch_nums[si + 1], self.v_patch_nums[si + 1]), mode='area')
        else:
            h = h_BChw
            f_hat = f_hat + h
            return f_hat, f_hat



class Phi(nn.Conv2d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks//2)
        self.resi_ratio = abs(quant_resi)
    
    def forward(self, h_BChw):
        # return h_BChw.mul(1-self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)
        return h_BChw * (1 - self.resi_ratio) + super().forward(h_BChw) * self.resi_ratio


class PhiShared(nn.Module):
    def __init__(self, qresi: Phi):
        super().__init__()
        self.qresi: Phi = qresi
    
    def __getitem__(self, _) -> Phi:
        return self.qresi


class PhiPartiallyShared(nn.Module):
    def __init__(self, qresi_ls: nn.ModuleList):
        super().__init__()
        self.qresi_ls = qresi_ls
        K = len(qresi_ls)
        self.ticks = np.linspace(1/3/K, 1-1/3/K, K) if K == 4 else np.linspace(1/2/K, 1-1/2/K, K)
    
    def __getitem__(self, at_from_0_to_1: float) -> Phi:
        return self.qresi_ls[np.argmin(np.abs(self.ticks - at_from_0_to_1)).item()]
    
    def extra_repr(self) -> str:
        return f'ticks={self.ticks}'


class PhiNonShared(nn.ModuleList):
    def __init__(self, qresi: List):
        super().__init__(qresi)
        # self.qresi = qresi
        K = len(qresi)
        self.ticks = np.linspace(1/3/K, 1-1/3/K, K) if K == 4 else np.linspace(1/2/K, 1-1/2/K, K)
    
    def __getitem__(self, at_from_0_to_1: float) -> Phi:
        return super().__getitem__(np.argmin(np.abs(self.ticks - at_from_0_to_1)).item())
    
    def extra_repr(self) -> str:
        return f'ticks={self.ticks}'
