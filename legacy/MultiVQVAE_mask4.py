import os
import time
import argparse
import pickle
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from models.basic_vae import Encoder, Decoder
from models.quant2 import VectorQuantizer2

class PerceptualLoss(nn.Module):
    """自定义感知损失：梯度和频域特征（强制使用float32以避免AMP下的数值不稳定）"""
    def __init__(self):
        super().__init__()

    def gradient_loss(self, pred, target):
        pred = pred.float()
        target = target.float()
        pred_grad_x = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_grad_y = pred[:, :, 1:, :] - pred[:, :, :-1, :]

        target_grad_x = target[:, :, :, 1:] - target[:, :, :, :-1]
        target_grad_y = target[:, :, 1:, :] - target[:, :, :-1, :]

        loss_x = F.l1_loss(pred_grad_x, target_grad_x)
        loss_y = F.l1_loss(pred_grad_y, target_grad_y)
        return loss_x + loss_y

    def frequency_loss(self, pred, target):
        pred = pred.float()
        target = target.float()
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)
        pred_mag = torch.log(torch.abs(pred_fft) + 1.0)
        target_mag = torch.log(torch.abs(target_fft) + 1.0)
        return F.l1_loss(pred_mag, target_mag)

    def forward(self, pred, target):
        # 统一在float32中计算
        pred = pred.float()
        target = target.float()
        grad_loss = self.gradient_loss(pred, target)
        freq_loss = self.frequency_loss(pred, target)
        return grad_loss + 0.5 * freq_loss


class RainDatasetMultiScale(Dataset):
    """
    多尺度VQVAE训练高分辨率降水数据集
    """
    def __init__(self, pkl_file, dem_file=None, target_size=624,
                 stats_file=None, recompute_stats=False):
        with open(pkl_file, 'rb') as f:
            self.data = pickle.load(f)

        self.target_size = target_size
        self.dem_file = dem_file

        if stats_file is None:
            base_dir = os.path.dirname(pkl_file)
            stats_file = os.path.join(base_dir, 'dataset_statistics.pkl')

        if os.path.exists(stats_file) and not recompute_stats:
            print(f"Loading statistics from {stats_file}")
            self._load_statistics(stats_file)
        else:
            print(f"Computing statistics from {len(self.data)} samples using incremental method")
            self._compute_statistics_incremental()
            self._save_statistics(stats_file)
            print(f"Statistics saved to {stats_file}")

        self.terrain_data = None
        if dem_file and os.path.exists(dem_file):
            self._load_and_process_dem(dem_file)

    def _compute_statistics_incremental(self):
        print("Using Welford's online algorithm to compute statistics")
        n = 0
        mean = 0.0
        M2 = 0.0

        batch_size = 100
        for i in tqdm(range(0, len(self.data), batch_size), desc="Computing stats"):
            batch_end = min(i + batch_size, len(self.data))
            for j in range(i, batch_end):
                hr_data = self.data[j]['hr_data'].flatten()
                log_data = np.log1p(hr_data)
                for value in log_data:
                    n += 1
                    delta = value - mean
                    mean += delta / n
                    delta2 = value - mean
                    M2 += delta * delta2
        self.log_mean = mean
        self.log_std = np.sqrt(M2 / n) if n > 1 else 0.0

        print("Computing 99.9 percentile using sampling strategy")
        percentile_samples = []
        sample_interval = max(1, len(self.data) // 1000)
        for i in range(0, len(self.data), sample_interval):
            hr_data = self.data[i]['hr_data'].flatten()
            percentile_samples.append(hr_data)
        if percentile_samples:
            percentile_concat = np.concatenate(percentile_samples)
            self.hr_max = np.percentile(percentile_concat, 99.9)
        else:
            self.hr_max = 100.0
        print(f"Rain statistics: log_mean={self.log_mean:.4f}, log_std={self.log_std:.4f}, hr_max={self.hr_max:.2f}")

    def _save_statistics(self, stats_file):
        stats = {
            'log_mean': self.log_mean,
            'log_std': self.log_std,
            'hr_max': self.hr_max,
        }
        if hasattr(self, 'elevation_mean'):
            stats.update({
                'elevation_mean': self.elevation_mean,
                'elevation_std': self.elevation_std,
                'slope_mean': self.slope_mean,
                'slope_std': self.slope_std,
            })
        os.makedirs(os.path.dirname(stats_file) or '.', exist_ok=True)
        with open(stats_file, 'wb') as f:
            pickle.dump(stats, f)

    def _load_statistics(self, stats_file):
        with open(stats_file, 'rb') as f:
            stats = pickle.load(f)
        self.log_mean = stats['log_mean']
        self.log_std = stats['log_std']
        self.hr_max = stats['hr_max']
        if 'elevation_mean' in stats:
            self.elevation_mean = stats['elevation_mean']
            self.elevation_std = stats['elevation_std']
            self.slope_mean = stats['slope_mean']
            self.slope_std = stats['slope_std']
        print(f"Loaded statistics: log_mean={self.log_mean:.4f}, log_std={self.log_std:.4f}, hr_max={self.hr_max:.2f}")

    def _load_and_process_dem(self, dem_file):
        try:
            import rasterio
            from scipy import ndimage
            with rasterio.open(dem_file) as dataset:
                dem_data = dataset.read(1).astype(np.float32)
                no_data_value = dataset.nodata
            if no_data_value is not None:
                dem_data[dem_data == no_data_value] = np.nan
            valid_data = dem_data[~np.isnan(dem_data)]
            if len(valid_data) == 0:
                raise ValueError("DEM file contains no valid data")
            global_mean = np.mean(valid_data)
            dem_h, dem_w = dem_data.shape
            if dem_h >= self.target_size and dem_w >= self.target_size:
                cropped_dem = dem_data[:self.target_size, :self.target_size].copy()
            else:
                zoom_h = max(1.0, self.target_size / dem_h)
                zoom_w = max(1.0, self.target_size / dem_w)
                interpolated_dem = ndimage.zoom(dem_data, (zoom_h, zoom_w), order=1)
                cropped_dem = interpolated_dem[:self.target_size, :self.target_size].copy()
            if np.any(np.isnan(cropped_dem)):
                valid_mask = ~np.isnan(cropped_dem)
                if np.any(valid_mask):
                    mean_value = np.mean(cropped_dem[valid_mask])
                    cropped_dem[np.isnan(cropped_dem)] = mean_value
                else:
                    cropped_dem.fill(global_mean)
            terrain_features = self._compute_terrain_features(cropped_dem)
            elevation = terrain_features[0]
            slope = terrain_features[1]
            self.elevation_mean = np.mean(elevation)
            self.elevation_std = np.std(elevation)
            self.slope_mean = np.mean(slope)
            self.slope_std = np.std(slope)
            self.terrain_data = terrain_features
        except Exception as e:
            print(f"Error loading DEM: {e}")
            self.terrain_data = None

    def _compute_terrain_features(self, dem_data):
        elevation = dem_data
        if dem_data.shape[0] > 1 and dem_data.shape[1] > 1:
            gy, gx = np.gradient(dem_data)
            slope = np.sqrt(gx**2 + gy**2)
        else:
            slope = np.zeros_like(dem_data)
        terrain_features = np.stack([elevation, slope], axis=0)
        return terrain_features.astype(np.float32)

    def __len__(self):
        return len(self.data)

    def normalize_rain(self, data):
        # min-max: x' = min(x, 140) / 140
        return np.clip(np.maximum(data, 0.0) / 140.0, 0.0, 1.0)

    def normalize_terrain(self, data):
        # data: [2, H, W] -> elevation, slope
        normalized = np.zeros_like(data, dtype=np.float32)

        # elevation: z-score -> clip [-5,5] -> [0,1]
        elev_z = (data[0] - self.elevation_mean) / (self.elevation_std + 1e-8)
        elev_z = np.clip(elev_z, -5.0, 5.0)
        normalized[0] = (elev_z + 5.0) / 10.0

        # slope: z-score -> clip [-5,5] -> [0,1]
        slope_z = (data[1] - self.slope_mean) / (self.slope_std + 1e-8)
        slope_z = np.clip(slope_z, -5.0, 5.0)
        normalized[1] = (slope_z + 5.0) / 10.0

        np.clip(normalized, 0.0, 1.0, out=normalized)

        return normalized

    def __getitem__(self, idx):
        frame = self.data[idx]
        hr_rain = frame['hr_data']
        if hr_rain.shape != (self.target_size, self.target_size):
            hr_rain = F.interpolate(
                torch.from_numpy(hr_rain).unsqueeze(0).unsqueeze(0).float(),
                size=(self.target_size, self.target_size),
                mode='bilinear',
                align_corners=False
            ).squeeze().numpy()
        hr_rain_norm = self.normalize_rain(hr_rain)
        if self.terrain_data is not None:
            terrain_norm = self.normalize_terrain(self.terrain_data)
        else:
            terrain_norm = np.zeros((2, self.target_size, self.target_size), dtype=np.float32)
        input_3ch = np.zeros((3, self.target_size, self.target_size), dtype=np.float32)
        input_3ch[0] = hr_rain_norm
        input_3ch[1] = terrain_norm[0]
        input_3ch[2] = terrain_norm[1]
        output_1ch = hr_rain_norm[np.newaxis, :]
        return (
            torch.from_numpy(input_3ch).float(),
            torch.from_numpy(output_1ch).float()
        )


class NLayerDiscriminator(nn.Module):
    """PatchGAN 判别器，返回 logits 和中间特征用于 feature matching"""
    def __init__(self, in_channels=1, ndf=64, n_layers=3, use_spectral_norm=False):
        super().__init__()
        kw = 4
        padw = 1
        sequence = []

        def sn(layer):
            return nn.utils.spectral_norm(layer) if use_spectral_norm else layer

        sequence += [
            sn(nn.Conv2d(in_channels, ndf, kernel_size=kw, stride=2, padding=padw)),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        nf_mult = 1
        nf_prev = 1
        for n in range(1, n_layers):
            nf_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                sn(nn.Conv2d(ndf * nf_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw)),
                nn.InstanceNorm2d(ndf * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        nf_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            sn(nn.Conv2d(ndf * nf_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw)),
            nn.InstanceNorm2d(ndf * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        sequence += [sn(nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw))]
        self.model = nn.ModuleList(sequence)

    def forward(self, x, return_features=False):
        feats = []
        h = x
        for i, layer in enumerate(self.model):
            h = layer(h)
            if return_features and i < len(self.model) - 1:
                feats.append(h)
        if return_features:
            return h, feats
        return h


class MultiScaleVQVAE(nn.Module):
    """多尺度VQVAE模型"""
    def __init__(
        self,
        vocab_size=4096,
        z_channels=32,
        ch=128,
        dropout=0.0,
        beta=0.25,
        using_znorm=False,
        quant_conv_ks=3,
        quant_resi=0.5,
        share_quant_resi=4,
        v_patch_nums=(1, 2, 3, 4, 6, 9, 13),
        test_mode=False
    ):
        super().__init__()

        self.V, self.Cvae = vocab_size, z_channels
        self.v_patch_nums = v_patch_nums

        encoder_config = dict(
            dropout=dropout, ch=ch, z_channels=z_channels,
            in_channels=3, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2,
            using_sa=True, using_mid_sa=True,
        )
        decoder_config = dict(
            dropout=dropout, ch=ch, z_channels=z_channels,
            in_channels=1, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2,
            using_sa=True, using_mid_sa=True,
        )
        self.encoder = Encoder(double_z=False, **encoder_config)
        self.decoder = Decoder(**decoder_config)
        self.quantize = VectorQuantizer2(
            vocab_size=vocab_size,
            Cvae=self.Cvae,
            using_znorm=using_znorm,
            beta=beta,
            default_qresi_counts=len(v_patch_nums),
            v_patch_nums=v_patch_nums,
            quant_resi=quant_resi,
            share_quant_resi=share_quant_resi,
        )
        self.quant_conv = nn.Conv2d(self.Cvae, self.Cvae, quant_conv_ks, stride=1, padding=quant_conv_ks//2)
        self.post_quant_conv = nn.Conv2d(self.Cvae, self.Cvae, quant_conv_ks, stride=1, padding=quant_conv_ks//2)
        if test_mode:
            self.eval()
            [p.requires_grad_(False) for p in self.parameters()]

    def forward(self, inp, mask=None, bg_index=0):
        f = self.encoder(inp)
        f_quant = self.quant_conv(f)
        # 新增: 将“有雨掩膜(硬)”传入量化器；mask==1 保留正常码字，mask==0 强制背景码字
        f_hat, usages, vq_loss = self.quantize(f_quant, ret_usages=True, mask=mask, bg_index=bg_index)
        f_hat = self.post_quant_conv(f_hat)
        reconstructed = self.decoder(f_hat)
        reconstructed = torch.sigmoid(reconstructed)
        return reconstructed, vq_loss


class MultiScaleVQVAETrainer:
    """多尺度VQVAE训练器（DP版本，去除DDP）"""
    def __init__(self, args):
        self.args = args
        torch.backends.cudnn.benchmark = True

        self.device, self.device_ids = self._setup_device()
        self._setup_logging()

        # 安全缩短过长的背景码字冻结步数，避免早期收敛不稳（用户传很大值时截断）
        if self.args.bg_freeze_steps > 100:
            self.logger.info(f'bg_freeze_steps capped from {self.args.bg_freeze_steps} to 100 to avoid over-freezing')
            self.args.bg_freeze_steps = 100

        self.model = self.build_model()

        # 判别器
        self.discriminator = NLayerDiscriminator(
            in_channels=1, ndf=64, n_layers=3, use_spectral_norm=False
        ).to(self.device)
        # DP: 判别器也可使用 DataParallel
        if len(self.device_ids) > 1 and self.args.batch_size >= len(self.device_ids):
            self.discriminator = nn.DataParallel(self.discriminator, device_ids=self.device_ids)

        self.optimizer_G, self.optimizer_D = self.build_optimizers()

        # 仅为生成器使用 AMP（禁用AMP -> 正常float32）
        self.scaler_G = GradScaler(enabled=False)

        self.scheduler_G = self.build_scheduler(self.optimizer_G)
        self.train_loader, self.val_loader = self.build_dataloaders()

        # 基于数据集统计初始化“物理阈值→归一化阈值”的映射（若用户提供 --rain_thr_mm）
        self._init_rain_threshold()

        self.perceptual_loss = PerceptualLoss().to(self.device)

        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'samples'), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.codebook_usage_history = []
        self.lr_history = []
        self.start_epoch = 1
        self.best_val_loss = float('inf')
        self.global_step = 0

        if args.resume_checkpoint:
            self.load_checkpoint(args.resume_checkpoint)

    def _setup_device(self):
        if torch.cuda.is_available():
            # 如果未指定，则默认使用所有可见GPU
            device_ids = self.args.gpu_ids if self.args.gpu_ids else list(range(torch.cuda.device_count()))
            device = torch.device(f'cuda:{device_ids[0]}')
        else:
            device = torch.device('cpu')
            device_ids = []
        return device, device_ids

    def _setup_logging(self):
        log_file = os.path.join(self.args.output_dir, 'training.log')
        os.makedirs(self.args.output_dir, exist_ok=True)
        handlers = [logging.FileHandler(log_file), logging.StreamHandler()]
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=handlers
        )
        self.logger = logging.getLogger(__name__)
        if torch.cuda.is_available():
            self.logger.info(f"Using CUDA | device_ids={self.device_ids}")
        else:
            self.logger.info("Using CPU")

    def build_model(self):
        model = MultiScaleVQVAE(
            vocab_size=self.args.vocab_size,
            z_channels=self.args.z_channels,
            ch=self.args.ch,
            dropout=self.args.dropout,
            beta=self.args.beta,
            using_znorm=self.args.using_znorm,
            quant_conv_ks=self.args.quant_conv_ks,
            quant_resi=self.args.quant_resi,
            share_quant_resi=self.args.share_quant_resi,
            v_patch_nums=self.args.v_patch_nums,
            test_mode=False
        ).to(self.device)

        # 仅当 batch_size >= GPU数 时启用DataParallel，否则单卡以避免无效复制占显存
        if len(self.device_ids) > 1 and self.args.batch_size >= len(self.device_ids):
            model = nn.DataParallel(model, device_ids=self.device_ids)
            self.logger.info(f"Using DataParallel on GPUs: {self.device_ids}")
        else:
            if len(self.device_ids) > 1:
                self.logger.info(f"Batch size {self.args.batch_size} < num_gpus {len(self.device_ids)}; using single GPU {self.device_ids[0]} to save memory")
            else:
                self.logger.info("Using single GPU or CPU")

        # 新增：把量化器的可选策略配置下发（默认等价旧逻辑；DP下设置到 module.quantize）
        def _q():
            return model.module.quantize if hasattr(model, 'module') else model.quantize
        q = _q()
        q.bg_k = int(self.args.bg_k)                              # 新增：背景池大小
        q.min_pn_for_bg_enforce = int(self.args.min_pn_for_bg_enforce)  # 新增：pn门控
        q.fg_exclude_bg = bool(self.args.fg_exclude_bg)           # 新增：前景禁用背景池
        q.mask_downsample_mode = str(self.args.mask_downsample_mode)  # 新增：掩膜下采样方式
        q.mask_thr_uniform = float(self.args.mask_thr_uniform)    # 新增：统一阈值
        q.mask_thr_schedule = self._parse_thr_schedule(self.args.mask_thr_schedule)  # 新增：阈值表解析
        q.vq_fg_weight = float(self.args.vq_fg_weight)            # 新增：VQ最后尺度加权

        total_params = sum(p.numel() for p in (model.module.parameters() if hasattr(model, 'module') else model.parameters()))
        self.logger.info(f"Model created with {total_params:,} parameters")
        return model

    def _parse_thr_schedule(self, s: str):
        """解析形如 '17:0.05,24:0.08,32:0.12,39:0.15' 的阈值表字符串 -> dict[int,float]  # 新增：阈值表解析"""
        out = {}
        if not s:
            return out
        try:
            s = s.strip()
            if not s:
                return out
            for item in s.split(','):
                if ':' not in item:
                    continue
                k, v = item.split(':', 1)
                pn = int(k.strip())
                thr = float(v.strip())
                out[pn] = thr
        except Exception:
            return {}
        return out

    def _collect_param_groups(self):
        """为优化器分组（给码本embedding不同LR/不衰减）"""
        model = self.model.module if hasattr(self.model, 'module') else self.model
        decay, no_decay, embed = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if 'quantize.embedding' in n:
                embed.append(p)
            elif p.ndim == 1 or n.endswith('bias') or 'norm' in n or 'gn' in n or 'bn' in n:
                no_decay.append(p)
            else:
                decay.append(p)
        return decay, no_decay, embed

    def build_optimizers(self):
        decay, no_decay, embed = self._collect_param_groups()
        optG = optim.AdamW(
            [
                {'params': decay, 'weight_decay': self.args.weight_decay, 'lr': self.args.learning_rate},
                {'params': no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate},
                {'params': embed, 'weight_decay': 0.0, 'lr': max(self.args.learning_rate, self.args.learning_rate * 2.0)},
            ],
            betas=(0.9, 0.999)
        )
        optD = optim.AdamW(
            (self.discriminator.parameters()),
            lr=self.args.d_learning_rate, betas=(0.5, 0.999)
        )
        return optG, optD

    def build_scheduler(self, optimizer):
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.args.epochs,
            eta_min=max(self.args.learning_rate * 0.2, 1e-5)
        )
        return scheduler

    def build_dataloaders(self):
        """构建训练/验证数据加载器；同时保留训练集统计以便阈值换算"""
        stats_file = os.path.join(self.args.data_path, 'dataset_statistics.pkl')
        train_dataset = RainDatasetMultiScale(
            pkl_file=os.path.join(self.args.data_path, 'processed_frames_train.pkl'),
            dem_file=self.args.dem_file,
            target_size=self.args.image_size,
            stats_file=stats_file,
            recompute_stats=False
        )
        val_dataset = RainDatasetMultiScale(
            pkl_file=os.path.join(self.args.data_path, 'processed_frames_val.pkl'),
            dem_file=self.args.dem_file,
            target_size=self.args.image_size,
            stats_file=stats_file,
            recompute_stats=False
        )
        # 保存数据集统计供阈值换算
        self._train_dataset = train_dataset  # 仅供内部读取统计
        self.log_mean = float(train_dataset.log_mean)
        self.log_std = float(train_dataset.log_std)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            pin_memory=True,
            drop_last=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True
        )
        self.logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
        return train_loader, val_loader

    def _init_rain_threshold(self):
        """根据用户输入初始化内部使用的'归一化阈值'（支持物理阈值mm/h）"""
        if getattr(self.args, 'rain_thr_mm', None) is not None:
            mm = float(self.args.rain_thr_mm)
            # 物理阈值(mm/h) -> 归一化空间 [0,1]
            z = (np.log1p(mm) - self.log_mean) / (self.log_std + 1e-8)
            norm_thr = np.clip((z + 5.0) / 10.0, 0.0, 1.0)
            self.rain_thr_norm = float(norm_thr)
            self.logger.info(f"Using physical threshold: {mm} mm/h -> normalized thr = {self.rain_thr_norm:.4f}")
        else:
            self.rain_thr_norm = float(self.args.rain_thr)
            self.logger.info(f"Using normalized threshold directly: thr = {self.rain_thr_norm:.4f}")

    @staticmethod
    def _weighted_mse(pred, target, w):
        err2 = (pred - target) ** 2
        return (err2 * w).sum() / (w.sum() + 1e-8)

    def _center_crop(self, x: torch.Tensor, m: int) -> torch.Tensor:
        """中心裁剪工具：裁掉边缘 m 像素，用于损失/指标计算以减弱边界伪影"""
        if m <= 0:
            return x
        if x.size(-2) <= 2 * m or x.size(-1) <= 2 * m:
            return x
        return x[..., m:-m, m:-m]

    def _build_masks(self, targets):
        # 二值掩膜（注意：使用 self.rain_thr_norm，它可能来自 mm/h 转换）
        rain_mask = (targets.detach() > self.rain_thr_norm).float()
        # 平滑掩膜
        if self.args.mask_blur_ks and self.args.mask_blur_ks >= 3:
            k = self.args.mask_blur_ks
            pad = k // 2
            mask_blur = F.avg_pool2d(rain_mask, kernel_size=k, stride=1, padding=pad)
        else:
            mask_blur = rain_mask
        return rain_mask, mask_blur

    def _bg_freeze_embed_grad(self):
        """半冻结背景码字梯度（在训练早期短时启用，用于稳定背景）"""
        if self.args.bg_freeze_steps <= 0 or self.global_step >= self.args.bg_freeze_steps:
            return
        quant = self.model.module.quantize if hasattr(self.model, 'module') else self.model.quantize
        emb = quant.embedding
        if emb.weight.grad is not None:
            # 新增：冻结整个背景池梯度（默认 bg_k=1 等价旧逻辑）
            bg_lo = int(self.args.bg_index)
            bg_hi = min(bg_lo + max(self.args.bg_k, 1), emb.weight.shape[0])
            idxs = torch.arange(bg_lo, bg_hi, device=emb.weight.grad.device)
            emb.weight.grad.index_fill_(0, idxs, 0)

    # ============ 新增：质量指标（像素级与预报指标） ============
    def _ssim(self, x: torch.Tensor, y: torch.Tensor, window_size: int = 11, k1: float = 0.01, k2: float = 0.03, L: float = 1.0) -> torch.Tensor:
        """计算单通道SSIM（均值池化窗口版，数值稳定，默认L=1因为数据已归一化到[0,1]）  # 新增"""
        x = x.float()
        y = y.float()
        C1 = (k1 * L) ** 2
        C2 = (k2 * L) ** 2
        pad = window_size // 2
        mu_x = F.avg_pool2d(x, kernel_size=window_size, stride=1, padding=pad)
        mu_y = F.avg_pool2d(y, kernel_size=window_size, stride=1, padding=pad)
        sigma_x = F.avg_pool2d(x * x, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_x
        sigma_y = F.avg_pool2d(y * y, kernel_size=window_size, stride=1, padding=pad) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(x * y, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_y
        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x.pow(2) + mu_y.pow(2) + C1) * (sigma_x + sigma_y + C2) + 1e-8
        ssim_map = num / den
        return ssim_map.mean()

    def _compute_pixel_metrics(self, reconstructed: torch.Tensor, targets: torch.Tensor) -> dict:
        """像素级指标：MAE、RMSE、PSNR(10*log10(1/RMSE))、SSIM  # 新增"""
        crop_m = int(getattr(self.args, 'loss_crop', 8))
        r = self._center_crop(reconstructed.detach(), crop_m)
        t = self._center_crop(targets.detach(), crop_m)
        diff = (r - t).float()
        mae = diff.abs().mean()
        rmse = torch.sqrt(diff.pow(2).mean() + 1e-12)
        psnr = 10.0 * torch.log10(1.0 / (rmse + 1e-12))
        ssim = self._ssim(r, t)
        return {
            'mae': float(mae.item()),
            'rmse': float(rmse.item()),
            'psnr': float(psnr.item()),
            'ssim': float(ssim.item()),
        }

    def _compute_forecast_metrics(self, reconstructed: torch.Tensor, targets: torch.Tensor, thr: float = None) -> dict:
        """气象预报指标：FAR、HSS（像素级二分类，阈值用 rain_thr_norm）  # 新增"""
        if thr is None:
            thr = float(self.rain_thr_norm)
        crop_m = int(getattr(self.args, 'loss_crop', 8))
        r = self._center_crop(reconstructed.detach(), crop_m)
        t = self._center_crop(targets.detach(), crop_m)
        pred = (r > thr).float()
        gt = (t > thr).float()
        TP = (pred * gt).sum()
        TN = ((1 - pred) * (1 - gt)).sum()
        FP = (pred * (1 - gt)).sum()
        FN = ((1 - pred) * gt).sum()
        eps = 1e-8
        far = FP / (TP + FP + eps)
        denom = (TP + FN) * (FN + TN) + (TP + FP) * (FP + TN)
        hss = ((TP * TN) - (FN * FP)) / (denom + eps)
        return {'far': float(far.item()), 'hss': float(hss.item())}
    # ============ 新增：质量指标（像素级与预报指标） ============

    def _patch_perceptual(self, recon, target, mask_blur):
        """在雨区附近随机采样固定数量patch计算感知损失并平均（稳定尺度/避免被覆盖率影响）  # 新增功能"""
        B, C, H, W = recon.shape
        ps = int(self.args.perc_patch_size)
        n = int(self.args.perc_num_patches)
        if n <= 0 or ps <= 8 or ps > H or ps > W:
            # 退化为整图
            return self.perceptual_loss(recon, target)

        # ROI：对mask进行膨胀
        k = int(getattr(self.args, 'perc_roi_dilate_ks', 7))
        if k >= 3:
            pad = k // 2
            roi = (F.max_pool2d(mask_blur, kernel_size=k, stride=1, padding=pad) > 0).float()
        else:
            roi = (mask_blur > 0).float()

        losses = []
        for b in range(B):
            coords = (roi[b, 0] > 0).nonzero(as_tuple=False)
            if coords.numel() == 0:
                ys = torch.randint(0, H - ps + 1, (n,), device=recon.device)
                xs = torch.randint(0, W - ps + 1, (n,), device=recon.device)
            else:
                idx_sel = torch.randint(0, coords.shape[0], (n,), device=recon.device)
                ys = coords[idx_sel, 0].clamp(ps // 2, H - ps // 2 - 1) - ps // 2
                xs = coords[idx_sel, 1].clamp(ps // 2, W - ps // 2 - 1) - ps // 2

            for i in range(n):
                y, x = int(ys[i].item()), int(xs[i].item())
                r_patch = recon[b:b+1, :, y:y+ps, x:x+ps]
                t_patch = target[b:b+1, :, y:y+ps, x:x+ps]
                losses.append(self.perceptual_loss(r_patch, t_patch))

        if len(losses) == 0:
            return self.perceptual_loss(recon, target)
        return torch.stack(losses).mean()

    def compute_loss(self, inputs, targets, reconstructed, vq_loss, mask_blur):
        """组合重建损失（加权MSE+感知）与VQ损失；对边界进行中心裁剪以减弱伪影"""
        # vq_loss -> 标量
        if vq_loss.dim() > 0:
            vq_loss = vq_loss.mean()

        # 边界裁剪（简单止血版）
        crop_m = int(getattr(self.args, 'loss_crop', 8))
        reconstructed = self._center_crop(reconstructed, crop_m)
        targets = self._center_crop(targets, crop_m)
        mask_blur = self._center_crop(mask_blur, crop_m)

        # 加权 MSE（前景重点关注）
        w = 1.0 + self.args.fg_weight * mask_blur
        mse_loss = self._weighted_mse(reconstructed, targets, w)

        # 感知损失
        if self.args.perc_use_patches and self.args.perc_num_patches > 0:
            perc = self._patch_perceptual(reconstructed, targets, mask_blur)  # 新增：patch perceptual
            perceptual_loss = self.args.perceptual_weight * perc
        else:
            # 整图 * 软掩膜；按覆盖率归一（对极小覆盖设下限避免放大噪声）
            denom = mask_blur.mean().clamp_min(0.05)
            perc = self.perceptual_loss(reconstructed * mask_blur, targets * mask_blur) / denom
            perceptual_loss = self.args.perceptual_weight * perc

        total_loss = mse_loss + vq_loss + perceptual_loss
        return total_loss, mse_loss, vq_loss, perceptual_loss

    def gan_losses(self, real, fake):
        """hinge GAN 损失 + 可选 Feature Matching（在float32中计算）"""
        D = self.discriminator
        # 判别器
        pred_real = D(real.float())
        pred_fake = D(fake.detach().float())
        d_loss_real = F.relu(1.0 - pred_real).mean()
        d_loss_fake = F.relu(1.0 + pred_fake).mean()
        d_loss = d_loss_real + d_loss_fake
        # 生成器对抗
        pred_fake_for_G = D(fake.float())
        g_adv = -pred_fake_for_G.mean()
        # Feature Matching（可选）
        fm_loss = torch.tensor(0.0, device=real.device)
        if self.args.fm_weight > 0:
            _, feats_real = D(real.float(), return_features=True)
            _, feats_fake = D(fake.float(), return_features=True)
            fm = 0.0
            for fr, ff in zip(feats_real, feats_fake):
                fm += F.l1_loss(ff, fr.detach())
            fm_loss = fm / max(len(feats_real), 1)
        return d_loss, g_adv, fm_loss, {
            'D_real': pred_real.mean().item(),
            'D_fake': pred_fake.mean().item()
        }

    def _fg_bg_mse(self, reconstructed, targets, rain_mask):
        """分别统计前景与背景的MSE（用于日志监控），同样做边界裁剪以避免边界伪影影响指标"""
        crop_m = int(getattr(self.args, 'loss_crop', 8))
        reconstructed = self._center_crop(reconstructed, crop_m)
        targets = self._center_crop(targets, crop_m)
        rain_mask = self._center_crop(rain_mask, crop_m)

        fg = (rain_mask > 0.5).float()
        bg = 1.0 - fg
        fg_mse = ((reconstructed - targets) ** 2 * fg).sum() / (fg.sum() + 1e-8)
        bg_mse = ((reconstructed - targets) ** 2 * bg).sum() / (bg.sum() + 1e-8)
        return fg_mse.item(), bg_mse.item()

    def _quant(self):
        return self.model.module.quantize if hasattr(self.model, 'module') else self.model.quantize

    def compute_codebook_usage(self, data_loader):
        """计算每尺度码本使用率/困惑度（剔除背景码字）"""
        self.model.eval()
        total_batches = len(data_loader)
        self.logger.info(f"Computing codebook usage over {total_batches} validation batches")

        V = self.args.vocab_size
        S = len(self.args.v_patch_nums)
        counts_per_scale = [torch.zeros(V, dtype=torch.long, device=self.device) for _ in range(S)]

        with torch.no_grad():
            for _, (inputs, _) in enumerate(tqdm(data_loader, desc="Computing usage", leave=False)):
                inputs = inputs.to(self.device)
                # 只需要索引，不需要mask；统计不强制背景token（否则使用率会被动变小）
                if hasattr(self.model, 'module'):
                    f = self.model.module.encoder(inputs)
                    f_quant = self.model.module.quant_conv(f)
                    _, idx_N_list = self.model.module.quantize.f_to_idxBl_or_fhat(f_quant, to_fhat=False)
                else:
                    f = self.model.encoder(inputs)
                    f_quant = self.model.quant_conv(f)
                    _, idx_N_list = self.model.quantize.f_to_idxBl_or_fhat(f_quant, to_fhat=False)
                if idx_N_list:
                    for si, idx_Bl in enumerate(idx_N_list):
                        if isinstance(idx_Bl, torch.Tensor) and idx_Bl.dim() == 2:
                            indices_flat = idx_Bl.flatten()
                            valid_mask = (indices_flat >= 0) & (indices_flat < V)
                            valid_indices = indices_flat[valid_mask]
                            if valid_indices.numel() > 0:
                                counts_per_scale[si].index_add_(0, valid_indices, torch.ones_like(valid_indices, dtype=torch.long, device=self.device))

        # 计算每尺度使用率与困惑度（剔除背景池）
        usage_info = []
        bg_lo = int(self.args.bg_index)
        bg_hi = min(bg_lo + max(self.args.bg_k, 1), V)
        for si in range(S):
            cnt = counts_per_scale[si].clone()
            if cnt.sum() == 0:
                usage_info.append({'scale': self.args.v_patch_nums[si], 'used': 0, 'usage_rate': 0.0, 'perplexity': 0.0})
                continue
            cnt[bg_lo:bg_hi] = 0  # 新增：剔除整个背景池
            denom_v = max(V - (bg_hi - bg_lo), 1)
            used = (cnt > 0).sum().item()
            usage_rate = used / denom_v * 100.0
            p = (cnt.float() / (cnt.sum() + 1e-8))
            p = p[p > 0]
            perplexity = float(torch.exp(-(p * p.log()).sum()).item())
            usage_info.append({'scale': self.args.v_patch_nums[si], 'used': used, 'usage_rate': usage_rate, 'perplexity': perplexity})

        # 简要汇总到历史（用最后一尺度为代表）
        if usage_info:
            last = usage_info[-1]
            self.codebook_usage_history.append((last['scale'], last['usage_rate']))

        for u in usage_info:
            self.logger.info(f"Scale {u['scale']:>3}: Used={u['used']:>4}/{self.args.vocab_size-(bg_hi-bg_lo)} "
                             f"({u['usage_rate']:.1f}%), Perplexity={u['perplexity']:.1f}  [exclude bg pool {bg_lo}:{bg_hi})")
        return usage_info

    def train_epoch(self, epoch):
        self.model.train()

        total = {'total': 0.0, 'mse': 0.0, 'vq': 0.0, 'perc': 0.0, 'g_adv': 0.0, 'fm': 0.0, 'd': 0.0,
                 'fg_mse': 0.0, 'bg_mse': 0.0}
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch:3d} [Train]', ncols=120, ascii=True, leave=False)

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # 构造掩膜：二值有雨掩膜 rain_mask + 平滑掩膜 mask_blur
            rain_mask, mask_blur = self._build_masks(targets)

            # 形态学膨胀（max-pool）得到 keep_mask（硬掩膜，传递给量化器）
            k = int(getattr(self.args, 'keep_mask_dilate_ks', 3))
            if k >= 3:
                pad = k // 2
                keep_mask = (F.max_pool2d(rain_mask, kernel_size=k, stride=1, padding=pad) > 0.5).float()
            else:
                keep_mask = rain_mask

            if batch_idx == 0:
                self.logger.info(f"Mask coverage: rain={rain_mask.mean().item():.4f}, keep(dilated)={keep_mask.mean().item():.4f}")

            # ---------- 更新判别器D（float32更稳定，不用AMP） ----------
            d_loss_val = 0.0
            g_adv_val = 0.0
            fm_val = 0.0
            if self.args.gan_weight > 0:
                self.optimizer_D.zero_grad(set_to_none=True)
                # 先临时前向一次得到假样本（关闭AMP，使用float32）
                reconstructed_for_d, _ = self.model(inputs, mask=keep_mask, bg_index=self.args.bg_index)
                fake_detached = reconstructed_for_d.detach()
                real = targets
                d_loss, _, _, _ = self.gan_losses(real, fake_detached)
                d_loss.backward()
                self.optimizer_D.step()
                d_loss_val = d_loss.item()

            # ---------- 生成器前向 + 重建损失 ----------
            self.optimizer_G.zero_grad(set_to_none=True)
            reconstructed, vq_loss = self.model(inputs, mask=keep_mask, bg_index=self.args.bg_index)
            g_recon_loss, mse_loss, vq_loss_s, perceptual_loss = self.compute_loss(inputs, targets, reconstructed, vq_loss, mask_blur)

            # ---------- GAN损失（float32） ----------
            if self.args.gan_weight > 0:
                real = targets
                g_d_loss, g_adv, fm_loss, _ = self.gan_losses(real, reconstructed)
                g_adv_val = g_adv.item()
                fm_val = fm_loss.item() if self.args.fm_weight > 0 else 0.0
                g_total_loss = g_recon_loss + self.args.gan_weight * g_adv + self.args.fm_weight * fm_loss
            else:
                g_total_loss = g_recon_loss

            # ---------- 反传生成器 ----------
            self.scaler_G.scale(g_total_loss).backward()

            # 半冻结背景码字
            self._bg_freeze_embed_grad()

            if self.args.grad_clip > 0:
                # 梯度裁剪必须在 unscale 之后，step 之前
                self.scaler_G.unscale_(self.optimizer_G)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)

            self.scaler_G.step(self.optimizer_G)
            self.scaler_G.update()

            # 统计
            fg_mse, bg_mse = self._fg_bg_mse(reconstructed, targets, rain_mask)
            total['total'] += float(g_total_loss.item())
            total['mse'] += float(mse_loss.item())
            total['vq'] += float(vq_loss_s.item())
            total['perc'] += float(perceptual_loss.item())
            total['g_adv'] += float(g_adv_val)
            total['fm'] += float(fm_val)
            total['d'] += float(d_loss_val)
            total['fg_mse'] += fg_mse
            total['bg_mse'] += bg_mse

            # 新增：像素级 + 预报指标
            px = self._compute_pixel_metrics(reconstructed, targets)  # 新增：像素级指标
            fc = self._compute_forecast_metrics(reconstructed, targets, self.rain_thr_norm)  # 新增：预报指标
            for k, v in {**px, **fc}.items():
                total[k] = total.get(k, 0.0) + float(v)

            # 新增：从量化器读取统计信息（最后一尺度）
            q = self._quant()
            dbg = getattr(q, 'debug_last_stats', None)
            if isinstance(dbg, dict):
                total['bg_enf'] = total.get('bg_enf', 0.0) + float(dbg.get('bg_enforced_ratio', 0.0))
                total['fg2bg'] = total.get('fg2bg', 0.0) + float(dbg.get('fg_to_bg_rate', 0.0))
                total['mask_cov'] = total.get('mask_cov', 0.0) + float(dbg.get('mask_cov', 0.0))
                total['vqC'] = total.get('vqC', 0.0) + float(dbg.get('vq_commit_last', 0.0))
                total['vqE'] = total.get('vqE', 0.0) + float(dbg.get('vq_code_last', 0.0))

            n = batch_idx + 1
            # 进度条仅显示核心loss（按你的要求，不显示MAE/PSNR/SSIM）  # 新增：保留核心项
            pbar.set_postfix({
                'Tot': f"{total['total']/n:.4f}",
                'MSE': f"{total['mse']/n:.4f}",
                'VQ': f"{total['vq']/n:.4f}",
                'Perc': f"{total['perc']/n:.4f}",
                'Gadv': f"{total['g_adv']/max(n,1):.4f}",
                'D': f"{total['d']/max(n,1):.4f}"
            })
            self.global_step += 1

        num_batches = len(self.train_loader)
        avg_losses = {
            'total_loss': total['total']/num_batches,
            'mse_loss': total['mse']/num_batches,
            'vq_loss': total['vq']/num_batches,
            'perceptual_loss': total['perc']/num_batches,
            'g_adv_loss': total['g_adv']/num_batches,
            'd_loss': total['d']/num_batches,
            'fm_loss': total['fm']/num_batches,
            'fg_mse': total['fg_mse']/num_batches,
            'bg_mse': total['bg_mse']/num_batches,
        }
        # 新增：额外指标输出
        if num_batches > 0:
            avg_losses.update({
                'bg_enforced_ratio': total.get('bg_enf', 0.0)/num_batches,
                'fg_to_bg_rate': total.get('fg2bg', 0.0)/num_batches,
                'mask_cov': total.get('mask_cov', 0.0)/num_batches,
                'vq_commit_last': total.get('vqC', 0.0)/num_batches,
                'vq_code_last': total.get('vqE', 0.0)/num_batches,
                # 像素级/预报指标（新增）
                'mae': total.get('mae', 0.0)/num_batches,
                'rmse': total.get('rmse', 0.0)/num_batches,
                'psnr': total.get('psnr', 0.0)/num_batches,
                'ssim': total.get('ssim', 0.0)/num_batches,
                'far': total.get('far', 0.0)/num_batches,
                'hss': total.get('hss', 0.0)/num_batches,
            })
        return avg_losses

    def validate(self):
        self.model.eval()
        total = {'total': 0.0, 'mse': 0.0, 'vq': 0.0, 'perc': 0.0, 'g_adv': 0.0,
                 'fg_mse': 0.0, 'bg_mse': 0.0}
        pbar = tqdm(self.val_loader, desc='          [Val]  ', ncols=120, ascii=True, leave=False)
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                rain_mask, mask_blur = self._build_masks(targets)

                # 与训练一致：膨胀后的硬掩膜传给量化器
                k = int(getattr(self.args, 'keep_mask_dilate_ks', 3))
                if k >= 3:
                    pad = k // 2
                    keep_mask = (F.max_pool2d(rain_mask, kernel_size=k, stride=1, padding=pad) > 0.5).float()
                else:
                    keep_mask = rain_mask

                reconstructed, vq_loss = self.model(inputs, mask=keep_mask, bg_index=self.args.bg_index)
                total_loss, mse_loss, vq_loss_s, perceptual_loss = self.compute_loss(inputs, targets, reconstructed, vq_loss, mask_blur)
                # 对抗指标（仅监控）
                if self.args.gan_weight > 0:
                    D = self.discriminator
                    pred_real = D(targets.float()).mean().item()
                    pred_fake = D(reconstructed.float()).mean().item()
                    g_adv_val = -pred_fake
                else:
                    pred_real = pred_fake = g_adv_val = 0.0
                fg_mse, bg_mse = self._fg_bg_mse(reconstructed, targets, rain_mask)

                total['total'] += float(total_loss.item())
                total['mse'] += float(mse_loss.item())
                total['vq'] += float(vq_loss_s.item())
                total['perc'] += float(perceptual_loss.item())
                total['g_adv'] += float(g_adv_val)
                total['fg_mse'] += float(fg_mse)
                total['bg_mse'] += float(bg_mse)

                # 新增：像素级 + 预报指标
                px = self._compute_pixel_metrics(reconstructed, targets)  # 新增：像素级指标
                fc = self._compute_forecast_metrics(reconstructed, targets, self.rain_thr_norm)  # 新增：预报指标
                for k, v in {**px, **fc}.items():
                    total[k] = total.get(k, 0.0) + float(v)

                # 新增：读取量化器统计信息（最后一尺度）
                q = self._quant()
                dbg = getattr(q, 'debug_last_stats', None)
                if isinstance(dbg, dict):
                    total['bg_enf'] = total.get('bg_enf', 0.0) + float(dbg.get('bg_enforced_ratio', 0.0))
                    total['fg2bg'] = total.get('fg2bg', 0.0) + float(dbg.get('fg_to_bg_rate', 0.0))
                    total['mask_cov'] = total.get('mask_cov', 0.0) + float(dbg.get('mask_cov', 0.0))
                    total['vqC'] = total.get('vqC', 0.0) + float(dbg.get('vq_commit_last', 0.0))
                    total['vqE'] = total.get('vqE', 0.0) + float(dbg.get('vq_code_last', 0.0))

                n = batch_idx + 1
                pbar.set_postfix({
                    'Tot': f"{total['total']/n:.4f}",
                    'MSE': f"{total['mse']/n:.4f}",
                    'VQ': f"{total['vq']/n:.4f}",
                    'Perc': f"{total['perc']/n:.4f}"
                })

        num_batches = len(self.val_loader)
        avg_losses = {
            'total_loss': total['total']/num_batches,
            'mse_loss': total['mse']/num_batches,
            'vq_loss': total['vq']/num_batches,
            'perceptual_loss': total['perc']/num_batches,
            'g_adv_loss': total['g_adv']/num_batches,
            'fg_mse': total['fg_mse']/num_batches,
            'bg_mse': total['bg_mse']/num_batches,
        }
        # 新增：额外指标输出
        if num_batches > 0:
            avg_losses.update({
                'bg_enforced_ratio': total.get('bg_enf', 0.0)/num_batches,
                'fg_to_bg_rate': total.get('fg2bg', 0.0)/num_batches,
                'mask_cov': total.get('mask_cov', 0.0)/num_batches,
                'vq_commit_last': total.get('vqC', 0.0)/num_batches,
                'vq_code_last': total.get('vqE', 0.0)/num_batches,
                # 像素级/预报指标（新增）
                'mae': total.get('mae', 0.0)/num_batches,
                'rmse': total.get('rmse', 0.0)/num_batches,
                'psnr': total.get('psnr', 0.0)/num_batches,
                'ssim': total.get('ssim', 0.0)/num_batches,
                'far': total.get('far', 0.0)/num_batches,
                'hss': total.get('hss', 0.0)/num_batches,
            })
        return avg_losses

    def save_samples(self, epoch):
        """
        保存可视化样本（对齐你旧 VQVAE 的作图风格）
        - 降水三行使用对数增强以显示细节
        - 降水colormap采用YlGnBu，vmin=0.05，低于vmin显示为白色
        - 误差行使用Reds，vmin=0.01，低于vmin显示为白色
        - Elevation=terrain, Slope=copper
        - 布局：6行（Input Rain, Target Rain, Reconstructed, Error x5, Elevation, Slope）× n_samples列
        """
        self.model.eval()
        with torch.no_grad():
            inputs, targets = next(iter(self.val_loader))
            n_samples = min(8, inputs.size(0))
            inputs = inputs[:n_samples].to(self.device)
            targets = targets[:n_samples].to(self.device)

            # 生成重建结果（VQGAN 需要mask）；保持与训练一致的膨胀策略
            rain_mask, _ = self._build_masks(targets)
            k = int(getattr(self.args, 'keep_mask_dilate_ks', 3))
            if k >= 3:
                pad = k // 2
                keep_mask = (F.max_pool2d(rain_mask, kernel_size=k, stride=1, padding=pad) > 0.5).float()
            else:
                keep_mask = rain_mask
            reconstructed, _ = self.model(inputs, mask=keep_mask, bg_index=self.args.bg_index)

            # 提取通道
            hr_rain_input = inputs[:, 0:1, :, :]
            elevation_input = inputs[:, 1:2, :, :]
            slope_input = inputs[:, 2:3, :, :]

            # 对数增强函数（0~1区间内增强低值对比）
            def enhance_rain(rain_tensor: torch.Tensor) -> torch.Tensor:
                # 映射：x -> log(10x+1)/log(11)，保持在[0,1]
                enhanced = torch.log(rain_tensor * 10 + 1) / torch.log(torch.tensor(11.0, device=rain_tensor.device))
                return torch.clamp(enhanced, 0, 1)

            # 构造 6 行网格：前三行为降水（对数增强），第四行为误差×5，后两行为地形/坡度
            comparison = torch.cat([
                enhance_rain(hr_rain_input),                  # 1 Input Rain
                enhance_rain(targets),                        # 2 Target Rain
                enhance_rain(reconstructed),                  # 3 Reconstructed
                torch.abs(targets - reconstructed) * 5.0,     # 4 Error x5（线性放大）
                elevation_input,                              # 5 Elevation 
                slope_input,                                  # 6 Slope
            ], dim=0)
            comparison = torch.clamp(comparison, 0, 1)

            fig, axes = plt.subplots(6, n_samples, figsize=(3 * n_samples, 18))
            if n_samples == 1:
                axes = axes.reshape(6, 1)
            fig.suptitle(f'Epoch {epoch}', fontsize=16)

            # 标签与 colormap
            data_types = ['Input Rain', 'Target Rain', 'Reconstructed', 'Error x5', 'Elevation', 'Slope']
            rain_cmap = plt.cm.YlGnBu.copy()
            rain_cmap.set_under('white')  # 低于vmin显示为白色
            error_cmap = plt.cm.Reds.copy()
            error_cmap.set_under('white')

            for row_idx in range(6):
                for col_idx in range(n_samples):
                    idx = row_idx * n_samples + col_idx
                    img_data = comparison[idx, 0].detach().cpu().numpy()

                    if row_idx < 3:
                        # 降水相关：vmin=0.05，白色背景
                        im = axes[row_idx, col_idx].imshow(
                            img_data,
                            cmap=rain_cmap,
                            vmin=0.05, vmax=1.0
                        )
                        axes[row_idx, col_idx].set_facecolor('white')
                    elif row_idx == 3:
                        # 误差：vmin=0.01，白色背景
                        im = axes[row_idx, col_idx].imshow(
                            img_data,
                            cmap=error_cmap,
                            vmin=0.01, vmax=1.0
                        )
                        axes[row_idx, col_idx].set_facecolor('white')
                    elif row_idx == 4:
                        # Elevation
                        im = axes[row_idx, col_idx].imshow(
                            img_data,
                            cmap='terrain',
                            vmin=0, vmax=1
                        )
                    else:
                        # Slope
                        im = axes[row_idx, col_idx].imshow(
                            img_data,
                            cmap='copper',
                            vmin=0, vmax=1
                        )

                    axes[row_idx, col_idx].axis('off')
                    if col_idx == 0:
                        axes[row_idx, col_idx].set_ylabel(data_types[row_idx], fontsize=12)

            plt.tight_layout()
            save_path = os.path.join(self.args.output_dir, 'samples', f'epoch_{epoch:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'scheduler_G_state_dict': self.scheduler_G.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'codebook_usage_history': self.codebook_usage_history,
            'lr_history': self.lr_history,
            'best_val_loss': self.best_val_loss,
            'args': self.args,
            'global_step': self.global_step
        }
        save_path = os.path.join(self.args.output_dir, 'checkpoints', f'checkpoint_epoch_{epoch:03d}.pth')
        torch.save(checkpoint, save_path)
        if is_best:
            best_path = os.path.join(self.args.output_dir, 'checkpoints', 'checkpoint_best.pth')
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            self.logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.scheduler_G.load_state_dict(checkpoint['scheduler_G_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.codebook_usage_history = checkpoint.get('codebook_usage_history', [])
        self.lr_history = checkpoint.get('lr_history', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.global_step = checkpoint.get('global_step', 0)
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}, resuming from epoch {self.start_epoch}")

    def plot_losses(self):
        """
        保存 2x3 的 loss_curves.png，包含：
        - totalloss, MSEloss, vqloss, perpetualloss, FGMSE, learningrate
        """
        if len(self.train_losses) == 0:
            return
        epochs = range(1, len(self.train_losses) + 1)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1) Total Loss
        train_total = [loss['total_loss'] for loss in self.train_losses]
        val_total   = [loss['total_loss'] for loss in self.val_losses]
        axes[0, 0].plot(epochs, train_total, label='Train')
        axes[0, 0].plot(epochs, val_total,   label='Val')
        axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Total Loss')
        axes[0, 0].legend(); axes[0, 0].grid(True)

        # 2) MSE Loss
        train_mse = [loss['mse_loss'] for loss in self.train_losses]
        val_mse   = [loss['mse_loss'] for loss in self.val_losses]
        axes[0, 1].plot(epochs, train_mse, label='Train')
        axes[0, 1].plot(epochs, val_mse,   label='Val')
        axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('MSE Loss')
        axes[0, 1].legend(); axes[0, 1].grid(True)

        # 3) VQ Loss
        train_vq = [loss['vq_loss'] for loss in self.train_losses]
        val_vq   = [loss['vq_loss'] for loss in self.val_losses]
        axes[0, 2].plot(epochs, train_vq, label='Train')
        axes[0, 2].plot(epochs, val_vq,   label='Val')
        axes[0, 2].set_xlabel('Epoch'); axes[0, 2].set_ylabel('VQ Loss')
        axes[0, 2].legend(); axes[0, 2].grid(True)

        # 4) Perceptual Loss
        train_perc = [loss['perceptual_loss'] for loss in self.train_losses]
        val_perc   = [loss['perceptual_loss'] for loss in self.val_losses]
        axes[1, 0].plot(epochs, train_perc, label='Train')
        axes[1, 0].plot(epochs, val_perc,   label='Val')
        axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('Perceptual Loss')
        axes[1, 0].legend(); axes[1, 0].grid(True)

        # 5) FG MSE
        train_fg = [loss['fg_mse'] for loss in self.train_losses]
        val_fg   = [loss['fg_mse'] for loss in self.val_losses]
        axes[1, 1].plot(epochs, train_fg, label='Train FG')
        axes[1, 1].plot(epochs, val_fg,   label='Val FG')
        axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('FG MSE')
        axes[1, 1].legend(); axes[1, 1].grid(True)

        # 6) Learning Rate
        if self.lr_history:
            lr_epochs, lrs = zip(*self.lr_history)
            axes[1, 2].plot(lr_epochs, lrs, marker='o')
        axes[1, 2].set_xlabel('Epoch'); axes[1, 2].set_ylabel('Learning Rate')
        axes[1, 2].set_yscale('log'); axes[1, 2].grid(True)

        plt.tight_layout()
        save_path = os.path.join(self.args.output_dir, 'loss_curves.png')
        plt.savefig(save_path, dpi=150)
        plt.close()

    def train(self):
        self.logger.info("Starting Multi-scale VQVAE (mask) training [DP]")
        self.logger.info("=" * 70)
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            t0 = time.time()
            train_losses = self.train_epoch(epoch)
            t1 = time.time()
            val_losses = self.validate()
            t2 = time.time()

            self.train_losses.append(train_losses)
            self.val_losses.append(val_losses)
            self.lr_history.append((epoch, self.optimizer_G.param_groups[0]['lr']))
            self.scheduler_G.step()

            # 码本使用统计（每 log_usage_every 个 epoch）
            if (epoch % self.args.log_usage_every) == 0:
                _ = self.compute_codebook_usage(self.val_loader)

            is_best = val_losses['total_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['total_loss']

            self.logger.info(f"Epoch {epoch:3d}/{self.args.epochs} | "
                             f"Train: {train_losses['total_loss']:.4f} | "
                             f"Val: {val_losses['total_loss']:.4f} | "
                             f"LR: {self.optimizer_G.param_groups[0]['lr']:.2e} | "
                             f"Time: {t1 - t0:.1f}s+{t2 - t1:.1f}s "
                             f"{'NEW BEST' if is_best else ''}")
            # 新增：简要打印关键诊断指标（包括新增的像素级/预报指标）
            self.logger.info(
                f"Diag | FG_MSE T{train_losses['fg_mse']:.4f}/V{val_losses['fg_mse']:.4f} | "
                f"BG_MSE T{train_losses['bg_mse']:.4f}/V{val_losses['bg_mse']:.4f} | "
                f"MaskCov T{train_losses.get('mask_cov',0.0):.4f}/V{val_losses.get('mask_cov',0.0):.4f} | "
                f"VQ(last,w) C{train_losses.get('vq_commit_last',0.0):.4f}/C{val_losses.get('vq_commit_last',0.0):.4f} "
                f"E{train_losses.get('vq_code_last',0.0):.4f}/E{val_losses.get('vq_code_last',0.0):.4f} | "
                f"MAE T{train_losses.get('mae',0.0):.4f}/V{val_losses.get('mae',0.0):.4f} "
                f"RMSE T{train_losses.get('rmse',0.0):.4f}/V{val_losses.get('rmse',0.0):.4f} "
                f"PSNR T{train_losses.get('psnr',0.0):.2f}/V{val_losses.get('psnr',0.0):.2f} "
                f"SSIM T{train_losses.get('ssim',0.0):.4f}/V{val_losses.get('ssim',0.0):.4f} "
                f"FAR T{train_losses.get('far',0.0):.4f}/V{val_losses.get('far',0.0):.4f} "
                f"HSS T{train_losses.get('hss',0.0):.4f}/V{val_losses.get('hss',0.0):.4f}"
            )

            self.save_checkpoint(epoch, is_best=is_best)
            self.logger.info("Checkpoint saved")
            self.save_samples(epoch)
            self.logger.info("Samples saved")
            if epoch % 5 == 0:
                self.plot_losses()

        self.logger.info("=" * 70)
        self.logger.info(f"Training completed. Best validation loss: {self.best_val_loss:.4f}")




def parse_args():
    parser = argparse.ArgumentParser()
    # 数据与训练
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--dem_file', type=str, default=None)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--image_size', type=int, default=624)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--d_learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--grad_clip', type=float, default=0.0)
    parser.add_argument('--gpu_ids', type=int, nargs='*', default=None)  # 相对于CUDA_VISIBLE_DEVICES的索引
    parser.add_argument('--resume_checkpoint', type=str, default=None)

    # 模型
    parser.add_argument('--vocab_size', type=int, default=256)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--beta', type=float, default=0.25)
    parser.add_argument('--using_znorm', action='store_true', default=False)
    parser.add_argument('--quant_conv_ks', type=int, default=3)
    parser.add_argument('--quant_resi', type=float, default=0.52)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--v_patch_nums', type=int, nargs='+', default=[1,2,3,5,8,12,17,24,32,39])

    # 感知权重与对抗
    parser.add_argument('--perceptual_weight', type=float, default=0.05)
    parser.add_argument('--gan_weight', type=float, default=0.0, help='GAN loss 权重,为0则不启用GAN')
    parser.add_argument('--fm_weight', type=float, default=0.0, help='feature matching 权重')

    # 掩膜/加权/背景token（重建损失）
    parser.add_argument('--rain_thr', type=float, default=0.5, help='归一化空间的有雨阈值（与 --rain_thr_mm 二选一）')
    parser.add_argument('--rain_thr_mm', type=float, default=None, help='物理空间阈值(mm/h)，若设置则自动换算到归一化空间')
    parser.add_argument('--fg_weight', type=float, default=3, help='前景像素额外权重')
    parser.add_argument('--mask_blur_ks', type=int, default=3, help='掩膜平滑核大小(奇数), <3禁用平滑')
    parser.add_argument('--keep_mask_dilate_ks', type=int, default=3, help='对量化器掩膜的膨胀核大小(奇数), <3表示不膨胀')
    parser.add_argument('--bg_index', type=int, default=0, help='背景token索引')
    parser.add_argument('--bg_freeze_steps', type=int, default=0, help='前N步冻结背景token梯度(训练早期短时启用即可)')

    # 监控/边界裁剪
    parser.add_argument('--log_usage_every', type=int, default=5, help='每多少个epoch统计一次码本使用率与困惑度')
    parser.add_argument('--loss_crop', type=int, default=8, help='损失/指标计算中心裁剪像素, 0表示不裁剪')

    # 量化器内部的新策略（默认等价旧逻辑；可通过命令行开启）  # 新增：开关/阈值配置
    parser.add_argument('--bg_k', type=int, default=1, help='背景token池大小, 从bg_index起连续bg_k个')
    parser.add_argument('--min_pn_for_bg_enforce', type=int, default=24, help='仅在pn>=此值时才应用强制背景/前景限制')
    parser.add_argument('--fg_exclude_bg', action='store_true', default=False, help='前景是否禁止选择背景池')
    parser.add_argument('--mask_downsample_mode', type=str, default='area', choices=['nearest','area'], help='量化器内部掩膜下采样方式')
    parser.add_argument('--mask_thr_uniform', type=float, default=0.5, help='量化器内部掩膜统一阈值(默认0.5等价旧逻辑)')
    parser.add_argument('--mask_thr_schedule', type=str, default='', help='按pn设阈值的表')
    parser.add_argument('--vq_fg_weight', type=float, default=0.0, help='仅最后尺度VQ的前景额外权重; 0关闭')

    # Patch perceptual（默认关闭）  # 新增：patch感知损失
    parser.add_argument('--perc_use_patches', action='store_true', default=False, help='感知损失改为雨区邻域patch平均')
    parser.add_argument('--perc_num_patches', type=int, default=0, help='每幅图采样patch数量(0或未启用则退化为整图)')
    parser.add_argument('--perc_patch_size', type=int, default=64, help='patch尺寸')
    parser.add_argument('--perc_roi_dilate_ks', type=int, default=5, help='ROI膨胀核大小')

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    trainer = MultiScaleVQVAETrainer(args)
    trainer.train()



'''
CUDA_VISIBLE_DEVICES=4,5,6,7 python /mnt/data2/fjx/VARSR-master/MultiVQVAE_mask4.py \
--data_path /mnt/data2/fjx/VARSR-master/data \
--dem_file /mnt/data2/fjx/VARSR-master/data/dem.tif \
--output_dir /mnt/data2/fjx/VARSR-master/VQVAE_mask_results5 \
--vocab_size 256 \
--batch_size 8 \
--epochs 50 \
--learning_rate 5e-5 --d_learning_rate 5e-5 \
--rain_thr_mm 0.05 \
--fg_weight 3 --mask_blur_ks 5 \
--keep_mask_dilate_ks 3 \
--loss_crop 0 \
--bg_index 0 --bg_freeze_steps 0 \
--gan_weight 0 --fm_weight 0 \
--bg_k 8 \
--min_pn_for_bg_enforce 24 \
--fg_exclude_bg \
--mask_downsample_mode area \
--mask_thr_schedule "24:0.009,32:0.012,39:0.015" \
--vq_fg_weight 5 \
--resume_checkpoint 
'''