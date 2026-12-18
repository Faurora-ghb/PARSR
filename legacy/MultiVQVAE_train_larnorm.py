import os
import time
import argparse
import pickle
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from models.basic_vae import Encoder, Decoder
from models.quant import VectorQuantizer2


class PerceptualLoss(nn.Module):
    """自定义感知损失：梯度和频域特征"""
    def __init__(self):
        super().__init__()
        
    def gradient_loss(self, pred, target):
        """梯度损失：测量图像梯度差异"""
        pred_grad_x = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_grad_y = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        
        target_grad_x = target[:, :, :, 1:] - target[:, :, :, :-1]
        target_grad_y = target[:, :, 1:, :] - target[:, :, :-1, :]
        
        loss_x = F.l1_loss(pred_grad_x, target_grad_x)
        loss_y = F.l1_loss(pred_grad_y, target_grad_y)
        
        return loss_x + loss_y

    def frequency_loss(self, pred, target):
        """频域损失：对数空间比较"""
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)
        
        pred_mag = torch.log(torch.abs(pred_fft) + 1.0)
        target_mag = torch.log(torch.abs(target_fft) + 1.0)
        
        return F.l1_loss(pred_mag, target_mag)
    
    def forward(self, pred, target):
        """计算总感知损失"""
        grad_loss = self.gradient_loss(pred, target)
        freq_loss = self.frequency_loss(pred, target)
        
        return grad_loss + 0.5 * freq_loss


class RainDatasetMultiScale(Dataset):
    """
    多尺度VQVAE训练高分辨率降水数据集
    
    修改说明：
    1. 改进normalize_rain方法，使用分段归一化策略
    2. 扩大归一化动态范围，从[-3,3]扩展到[-5,5]
    3. 保留更多小雨和大雨的区分度
    """
    def __init__(self, pkl_file, dem_file=None, target_size=624, 
                 stats_file=None, recompute_stats=False):
        """
        参数:
            pkl_file: 数据文件路径
            dem_file: DEM文件路径
            target_size: 目标图像尺寸
            stats_file: 统计量保存文件路径
            recompute_stats: 是否强制重新计算统计量
        """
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
        """使用Welford在线算法计算统计量"""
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
        """保存统计量到文件"""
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
        """从文件加载统计量"""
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
        """加载DEM文件并处理到目标尺寸"""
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
        """计算地形特征：高程和坡度"""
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
        """
        改进的降水归一化策略
        
        修改内容:
        1. 扩大标准化范围从[-3,3]到[-5,5]，映射到[0,1]
        2. 这样可以保留更多的数据动态范围
        3. 对数变换+标准化仍然保留，但不过度压缩
        
        修改原因:
        - 原来的[-3,3]范围将99.7%的数据压缩到同一区间
        - 扩展到[-5,5]可以覆盖99.9999%的数据，保留更多细节
        - 降水的稀疏性得到更好的保留
        """
        log_data = np.log1p(data)
        normalized = (log_data - self.log_mean) / (self.log_std + 1e-8)
        # 修改: 从6.0扩展到10.0，对应[-5,5]范围
        normalized = (normalized + 5.0) / 10.0
        normalized = np.clip(normalized, 0, 1)
        return normalized
    
    def normalize_terrain(self, data):
        """地形数据归一化到[-1,1]，分别处理高程和坡度"""
        normalized = np.zeros_like(data)
        
        elevation_norm = (data[0] - self.elevation_mean) / (self.elevation_std + 1e-8)
        elevation_norm = np.clip(elevation_norm, -3, 3) / 3.0
        normalized[0] = elevation_norm
        
        slope_norm = (data[1] - self.slope_mean) / (self.slope_std + 1e-8)
        slope_norm = np.clip(slope_norm, -3, 3) / 3.0
        normalized[1] = slope_norm
        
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
    
    def forward(self, inp):
        f = self.encoder(inp)
        f_quant = self.quant_conv(f)
        f_hat, usages, vq_loss = self.quantize(f_quant, ret_usages=True)
        f_hat = self.post_quant_conv(f_hat)
        reconstructed = self.decoder(f_hat)
        reconstructed = torch.sigmoid(reconstructed)
        
        return reconstructed, vq_loss


class MultiScaleVQVAETrainer:
    """多尺度VQVAE训练器"""
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._setup_logging()
        
        self.model = self.build_model()
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.train_loader, self.val_loader = self.build_dataloaders()
        
        self.mse_loss = nn.MSELoss()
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
        
        if args.resume_checkpoint:
            self.load_checkpoint(args.resume_checkpoint)
    
    def _setup_logging(self):
        """配置日志系统"""
        log_file = os.path.join(self.args.output_dir, 'training.log')
        os.makedirs(self.args.output_dir, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def build_model(self):
        """构建模型"""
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
        )
        
        model = model.to(self.device)
        
        if self.args.gpu_ids and len(self.args.gpu_ids) > 1:
            model = nn.DataParallel(model, device_ids=self.args.gpu_ids)
            self.logger.info(f"Using {len(self.args.gpu_ids)} GPUs: {self.args.gpu_ids}")
        else:
            self.logger.info("Using single GPU")
        
        total_params = sum(p.numel() for p in model.parameters())
        self.logger.info(f"Model created with {total_params:,} parameters")
        
        return model
    
    def build_optimizer(self):
        """构建优化器"""
        return optim.AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
            betas=(0.9, 0.999)
        )
    
    def build_scheduler(self):
        """构建学习率调度器"""
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.args.epochs,
            eta_min=self.args.learning_rate * 0.01
        )
        return scheduler
    
    def build_dataloaders(self):
        """构建数据加载器"""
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
    
    def compute_loss(self, inputs, targets, reconstructed, vq_loss):
        """计算总损失"""
        if vq_loss.dim() > 0:
            vq_loss = vq_loss.mean()
        
        mse_loss = self.mse_loss(reconstructed, targets)
        perceptual_loss = self.perceptual_loss(reconstructed, targets)
        
        total_loss = mse_loss + vq_loss + self.args.perceptual_weight * perceptual_loss
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'mse_loss': mse_loss.item(),
            'vq_loss': vq_loss.item(),
            'perceptual_loss': perceptual_loss.item()
        }
        
        return total_loss, loss_dict
    
    def compute_codebook_usage(self, data_loader):
        """计算码本使用率"""
        self.model.eval()
        
        total_batches = len(data_loader)
        self.logger.info(f"Computing codebook usage over {total_batches} validation batches")
        
        codebook_usage = torch.zeros(self.args.vocab_size, dtype=torch.long).to(self.device)
        codebook_frequency = torch.zeros(self.args.vocab_size, dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            for batch_idx, (inputs, _) in enumerate(tqdm(data_loader, desc="Computing usage", leave=False)):
                inputs = inputs.to(self.device)
                
                try:
                    if hasattr(self.model, 'module'):
                        f = self.model.module.encoder(inputs)
                        f_quant = self.model.module.quant_conv(f)
                        _, idx_N_list = self.model.module.quantize.f_to_idxBl_or_fhat(f_quant, to_fhat=False)
                    else:
                        f = self.model.encoder(inputs)
                        f_quant = self.model.quant_conv(f)
                        _, idx_N_list = self.model.quantize.f_to_idxBl_or_fhat(f_quant, to_fhat=False)
                    
                    if idx_N_list:
                        for idx_Bl in idx_N_list:
                            if isinstance(idx_Bl, torch.Tensor) and idx_Bl.dim() == 2:
                                indices_flat = idx_Bl.flatten()
                                valid_mask = (indices_flat >= 0) & (indices_flat < self.args.vocab_size)
                                valid_indices = indices_flat[valid_mask]
                                if valid_indices.numel() > 0:
                                    unique_indices = torch.unique(valid_indices)
                                    codebook_usage[unique_indices] += 1
                                    for idx in valid_indices:
                                        codebook_frequency[idx] += 1
                except Exception as e:
                    self.logger.warning(f"Error in batch {batch_idx}: {e}")
                    continue
        
        used_codes = (codebook_usage > 0).sum().item()
        usage_rate = used_codes / self.args.vocab_size * 100
        
        if used_codes > 0:
            freq_array = codebook_frequency[codebook_frequency > 0].cpu().numpy()
            freq_mean = freq_array.mean()
            freq_std = freq_array.std()
            freq_max = freq_array.max()
            freq_min = freq_array.min()
            
            self.logger.info(f"Frequency stats: min={freq_min}, mean={freq_mean:.1f}, std={freq_std:.1f}, max={freq_max}")
        
        return used_codes, usage_rate
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_losses = {}
        running_losses = {}
        
        pbar = tqdm(
            self.train_loader, 
            desc=f'Epoch {epoch:3d} [Train]',
            ncols=120,
            ascii=True,
            leave=False
        )
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            reconstructed, vq_loss = self.model(inputs)
            
            total_loss, loss_dict = self.compute_loss(
                inputs, targets, reconstructed, vq_loss
            )
            
            total_loss.backward()
            
            if self.args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.args.grad_clip
                )
            
            self.optimizer.step()
            
            for key, value in loss_dict.items():
                total_losses[key] = total_losses.get(key, 0) + value
                running_losses[key] = total_losses[key] / (batch_idx + 1)
            
            pbar.set_postfix({
                'Total': f"{running_losses['total_loss']:.4f}",
                'MSE': f"{running_losses['mse_loss']:.4f}",
                'VQ': f"{running_losses['vq_loss']:.4f}",
                'Perc': f"{running_losses['perceptual_loss']:.4f}"
            })
        
        num_batches = len(self.train_loader)
        avg_losses = {key: value / num_batches for key, value in total_losses.items()}
        return avg_losses
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_losses = {}
        running_losses = {}
        
        pbar = tqdm(
            self.val_loader,
            desc='          [Val]  ',
            ncols=120,
            ascii=True,
            leave=False
        )
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                reconstructed, vq_loss = self.model(inputs)
                total_loss, loss_dict = self.compute_loss(
                    inputs, targets, reconstructed, vq_loss
                )
                
                for key, value in loss_dict.items():
                    total_losses[key] = total_losses.get(key, 0) + value
                    running_losses[key] = total_losses[key] / (batch_idx + 1)
                
                pbar.set_postfix({
                    'Total': f"{running_losses['total_loss']:.4f}",
                    'MSE': f"{running_losses['mse_loss']:.4f}",
                    'VQ': f"{running_losses['vq_loss']:.4f}",
                    'Perc': f"{running_losses['perceptual_loss']:.4f}"
                })
        
        num_batches = len(self.val_loader)
        avg_losses = {key: value / num_batches for key, value in total_losses.items()}
        return avg_losses
    
    # def save_samples(self, epoch):
    #     """
    #     保存可视化样本
        
    #     修改内容:
    #     1. 为降水数据创建自定义colormap，0值显示为白色
    #     2. 使用set_bad设置无效值颜色
    #     3. 添加threshold参数，小于阈值的值视为无降水
        
    #     修改原因:
    #     - YlGnBu默认的低值是青色，不够直观
    #     - 白色背景更符合气象图的习惯
    #     - 更容易识别有降水和无降水区域
    #     """
    #     self.model.eval()
    #     with torch.no_grad():
    #         inputs, targets = next(iter(self.val_loader))
    #         n_samples = min(8, inputs.size(0))
    #         inputs = inputs[:n_samples].to(self.device)
    #         targets = targets[:n_samples].to(self.device)
            
    #         reconstructed, _ = self.model(inputs)
            
    #         hr_rain_input = inputs[:, 0:1, :, :]
    #         elevation_input = inputs[:, 1:2, :, :]
    #         slope_input = inputs[:, 2:3, :, :]
            
    #         comparison = torch.cat([
    #             hr_rain_input,
    #             targets,
    #             reconstructed,
    #             torch.abs(targets - reconstructed) * 5,
    #             (elevation_input + 1) / 2,
    #             (slope_input + 1) / 2,
    #         ], dim=0)
            
    #         comparison = torch.clamp(comparison, 0, 1)
            
    #         fig, axes = plt.subplots(6, n_samples, figsize=(3*n_samples, 18))
    #         if n_samples == 1:
    #             axes = axes.reshape(6, 1)

    #         fig.suptitle(f'Epoch {epoch}', fontsize=16)
            
    #         data_types = ['Input Rain', 'Target Rain', 'Reconstructed', 'Error x5', 'Elevation', 'Slope']
    #         colormaps = ['YlGnBu', 'YlGnBu', 'YlGnBu', 'Reds', 'terrain', 'copper']
            
    #         # 修改: 为降水数据创建自定义colormap
    #         rain_cmap = plt.cm.YlGnBu.copy()
    #         rain_cmap.set_under('white')  # 低于vmin的值显示为白色
            
    #         error_cmap = plt.cm.Reds.copy()
    #         error_cmap.set_under('white')
            
    #         for row_idx in range(6):
    #             for col_idx in range(n_samples):
    #                 idx = row_idx * n_samples + col_idx
    #                 img_data = comparison[idx, 0].cpu().numpy()
                    
    #                 # 修改: 根据行类型选择colormap和vmin
    #                 if row_idx < 3:  # 降水相关行
    #                     # 设置vmin=0.05，低于此值显示为白色
    #                     im = axes[row_idx, col_idx].imshow(
    #                         img_data, 
    #                         cmap=rain_cmap,
    #                         vmin=0.05, vmax=1.0
    #                     )
    #                     axes[row_idx, col_idx].set_facecolor('white')
    #                 elif row_idx == 3:  # 误差行
    #                     im = axes[row_idx, col_idx].imshow(
    #                         img_data,
    #                         cmap=error_cmap,
    #                         vmin=0.01, vmax=1.0
    #                     )
    #                     axes[row_idx, col_idx].set_facecolor('white')
    #                 else:  # 地形行
    #                     im = axes[row_idx, col_idx].imshow(
    #                         img_data, 
    #                         cmap=colormaps[row_idx],
    #                         vmin=0, vmax=1
    #                     )
                    
    #                 axes[row_idx, col_idx].axis('off')
                    
    #                 if col_idx == 0:
    #                     axes[row_idx, col_idx].set_ylabel(data_types[row_idx], fontsize=12)

    #         plt.tight_layout()
    #         save_path = os.path.join(self.args.output_dir, 'samples', f'epoch_{epoch:03d}.png')
    #         plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    #         plt.close()

    def save_samples(self, epoch):
        """
        保存可视化样本
        
        修改内容:
        1. 保留对数增强以显示降水细节
        2. 为降水数据创建自定义colormap，0值显示为白色
        3. 使用set_bad设置无效值颜色
        4. 添加vmin参数，小于阈值的值视为无降水
        
        修改原因:
        - 代码2使用标准归一化，需要对数增强来拉伸动态范围
        - 白色背景更符合气象图的习惯
        - 更容易识别有降水和无降水区域
        """
        self.model.eval()
        with torch.no_grad():
            inputs, targets = next(iter(self.val_loader))
            n_samples = min(8, inputs.size(0))
            inputs = inputs[:n_samples].to(self.device)
            targets = targets[:n_samples].to(self.device)
            
            reconstructed, _ = self.model(inputs)
            
            # 提取各个通道
            hr_rain_input = inputs[:, 0:1, :, :]
            elevation_input = inputs[:, 1:2, :, :]
            slope_input = inputs[:, 2:3, :, :]
            
            # 保留对数增强以显示降水细节
            def enhance_rain(rain_tensor):
                enhanced = torch.log(rain_tensor * 10 + 1) / torch.log(torch.tensor(11.0))
                return torch.clamp(enhanced, 0, 1)
            
            # 创建可视化网格，前三行使用对数增强
            comparison = torch.cat([
                enhance_rain(hr_rain_input),
                enhance_rain(targets),
                enhance_rain(reconstructed),
                torch.abs(targets - reconstructed) * 5,  # 放大误差
                (elevation_input + 1) / 2,
                (slope_input + 1) / 2,
            ], dim=0)
            
            comparison = torch.clamp(comparison, 0, 1)
            
            fig, axes = plt.subplots(6, n_samples, figsize=(3*n_samples, 18))
            # 处理单列情况
            if n_samples == 1:
                axes = axes.reshape(6, 1)

            fig.suptitle(f'Epoch {epoch}', fontsize=16)
            
            data_types = ['Input Rain', 'Target Rain', 'Reconstructed', 'Error×5', 'Elevation', 'Slope']
            
            # 创建自定义colormap：无雨区域显示白色
            rain_cmap = plt.cm.YlGnBu.copy()
            rain_cmap.set_under('white')  # 低于vmin的值显示为白色
            
            error_cmap = plt.cm.Reds.copy()
            error_cmap.set_under('white')
            
            for row_idx in range(6):
                for col_idx in range(n_samples):
                    idx = row_idx * n_samples + col_idx
                    img_data = comparison[idx, 0].cpu().numpy()
                    
                    # 根据行类型选择colormap和vmin
                    if row_idx < 3:  # 降水相关行（Input, Target, Reconstructed）
                        # 设置vmin=0.05，低于此值显示为白色
                        im = axes[row_idx, col_idx].imshow(
                            img_data, 
                            cmap=rain_cmap,
                            vmin=0.05, vmax=1.0
                        )
                        axes[row_idx, col_idx].set_facecolor('white')
                        
                    elif row_idx == 3:  # 误差行
                        im = axes[row_idx, col_idx].imshow(
                            img_data,
                            cmap=error_cmap,
                            vmin=0.01, vmax=1.0
                        )
                        axes[row_idx, col_idx].set_facecolor('white')
                        
                    elif row_idx == 4:  # 高程
                        im = axes[row_idx, col_idx].imshow(
                            img_data, 
                            cmap='terrain',
                            vmin=0, vmax=1
                        )
                        
                    else:  # 坡度（row_idx == 5）
                        im = axes[row_idx, col_idx].imshow(
                            img_data, 
                            cmap='copper',
                            vmin=0, vmax=1
                        )
                    
                    axes[row_idx, col_idx].axis('off')
                    
                    # 在第一列添加行标签
                    if col_idx == 0:
                        axes[row_idx, col_idx].set_ylabel(data_types[row_idx], fontsize=12)

            plt.tight_layout()
            save_path = os.path.join(self.args.output_dir, 'samples', f'epoch_{epoch:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'codebook_usage_history': self.codebook_usage_history,
            'lr_history': self.lr_history,
            'best_val_loss': self.best_val_loss,
            'args': self.args
        }
        
        save_path = os.path.join(
            self.args.output_dir, 
            'checkpoints', 
            f'checkpoint_epoch_{epoch:03d}.pth'
        )
        torch.save(checkpoint, save_path)
        
        if is_best:
            best_path = os.path.join(
                self.args.output_dir, 
                'checkpoints', 
                'checkpoint_best.pth'
            )
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        if not os.path.exists(checkpoint_path):
            self.logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.codebook_usage_history = checkpoint.get('codebook_usage_history', [])
        self.lr_history = checkpoint.get('lr_history', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}, resuming from epoch {self.start_epoch}")
    
    def plot_losses(self):
        """绘制损失曲线"""
        if len(self.train_losses) == 0:
            return
        
        epochs = range(1, len(self.train_losses) + 1)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        train_total = [loss['total_loss'] for loss in self.train_losses]
        val_total = [loss['total_loss'] for loss in self.val_losses]
        axes[0, 0].plot(epochs, train_total, label='Train')
        axes[0, 0].plot(epochs, val_total, label='Val')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Total Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        train_mse = [loss['mse_loss'] for loss in self.train_losses]
        val_mse = [loss['mse_loss'] for loss in self.val_losses]
        axes[0, 1].plot(epochs, train_mse, label='Train')
        axes[0, 1].plot(epochs, val_mse, label='Val')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MSE Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        train_vq = [loss['vq_loss'] for loss in self.train_losses]
        val_vq = [loss['vq_loss'] for loss in self.val_losses]
        axes[0, 2].plot(epochs, train_vq, label='Train')
        axes[0, 2].plot(epochs, val_vq, label='Val')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('VQ Loss')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        train_perceptual = [loss['perceptual_loss'] for loss in self.train_losses]
        val_perceptual = [loss['perceptual_loss'] for loss in self.val_losses]
        axes[1, 0].plot(epochs, train_perceptual, label='Train')
        axes[1, 0].plot(epochs, val_perceptual, label='Val')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Perceptual Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        if self.codebook_usage_history:
            usage_epochs, usage_rates = zip(*self.codebook_usage_history)
            axes[1, 1].plot(usage_epochs, usage_rates, marker='o')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Codebook Usage (%)')
            axes[1, 1].grid(True)
        
        if self.lr_history:
            lr_epochs, lrs = zip(*self.lr_history)
            axes[1, 2].plot(lr_epochs, lrs, marker='o')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylabel('Learning Rate')
            axes[1, 2].set_yscale('log')
            axes[1, 2].grid(True)
        
        plt.tight_layout()
        save_path = os.path.join(self.args.output_dir, 'loss_curves.png')
        plt.savefig(save_path, dpi=150)
        plt.close()
    
    def train(self):
        """主训练循环"""
        self.logger.info("Starting Multi-scale VQVAE training")
        self.logger.info("=" * 70)
        
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            start_time = time.time()
            train_losses = self.train_epoch(epoch)
            train_time = time.time() - start_time
            
            start_time = time.time()
            val_losses = self.validate()
            val_time = time.time() - start_time
            
            self.train_losses.append(train_losses)
            self.val_losses.append(val_losses)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.lr_history.append((epoch, current_lr))
            
            if epoch % self.args.codebook_check_interval == 0:
                used_codes, usage_rate = self.compute_codebook_usage(self.val_loader)
                self.codebook_usage_history.append((epoch, usage_rate))
                self.logger.info(f"Codebook: {used_codes}/{self.args.vocab_size} ({usage_rate:.1f}%)")
            
            is_best = val_losses['total_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['total_loss']
                best_indicator = "NEW BEST"
            else:
                best_indicator = ""
            
            self.logger.info(
                f"Epoch {epoch:3d}/{self.args.epochs} | "
                f"Train: {train_losses['total_loss']:.4f} | "
                f"Val: {val_losses['total_loss']:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {train_time:.1f}s+{val_time:.1f}s {best_indicator}"
            )
            
            if epoch % self.args.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
                if epoch % self.args.save_interval == 0:
                    self.logger.info("Checkpoint saved")

            if epoch % self.args.sample_interval == 0:
                self.save_samples(epoch)
                self.logger.info("Samples saved")

            if epoch % 5 == 0:
                self.plot_losses()
            
            self.scheduler.step()
        
        self.logger.info("=" * 70)
        self.logger.info(f"Training completed. Best validation loss: {self.best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train Multi-scale VQVAE (Expanded Normalization Version)')
    
    parser.add_argument('--gpu-ids', type=str, default=None,
                        help='GPU IDs (e.g., "0,1,2,3")')
    
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to processed data directory')
    parser.add_argument('--dem-file', type=str, required=True,
                        help='Path to DEM file')
    parser.add_argument('--image-size', type=int, default=624,
                        help='Target image size')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')
    
    parser.add_argument('--vocab-size', type=int, default=256,
                        help='Codebook size (increased from 128)')
    parser.add_argument('--z-channels', type=int, default=32,
                        help='Latent dimension')
    parser.add_argument('--ch', type=int, default=128,
                        help='Base channel count')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout rate')
    parser.add_argument('--beta', type=float, default=0.25,
                        help='Commitment loss weight (reduced from 0.5)')
    parser.add_argument('--using-znorm', action='store_true',
                        help='Use z normalization')
    parser.add_argument('--quant-conv-ks', type=int, default=3,
                        help='Quantization conv kernel size')
    parser.add_argument('--quant-resi', type=float, default=0.5,
                        help='Quantization residual ratio')
    parser.add_argument('--share-quant-resi', type=int, default=4,
                        help='Shared quantization residual layers')
    parser.add_argument('--v-patch-nums', type=str, 
                        default='1,2,3,4,6,9,13',
                        help='Multi-scale patch numbers (reduced from 11 to 7 scales)')
    
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=5e-5,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-6,
                        help='Weight decay')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradient clipping threshold')
    parser.add_argument('--perceptual-weight', type=float, default=0.1,
                        help='Perceptual loss weight')
    
    parser.add_argument('--output-dir', type=str, default='./VQVAE_output_v11_expanded',
                        help='Output directory')
    parser.add_argument('--save-interval', type=int, default=5,
                        help='Checkpoint saving interval')
    parser.add_argument('--sample-interval', type=int, default=5,
                        help='Sample saving interval')
    parser.add_argument('--codebook-check-interval', type=int, default=5,
                        help='Codebook usage check interval')
    
    parser.add_argument('--resume-checkpoint', type=str, default=None,
                        help='Path to checkpoint for resuming')
    
    args = parser.parse_args()
    
    args.v_patch_nums = tuple(map(int, args.v_patch_nums.split(',')))
    
    if args.gpu_ids:
        args.gpu_ids = [int(id) for id in args.gpu_ids.split(',')]
    else:
        args.gpu_ids = None
    
    if not os.path.exists(args.dem_file):
        print(f"Warning: DEM file not found: {args.dem_file}")
    
    print("=" * 70)
    print("Multi-scale VQVAE Configuration (Expanded Normalization):")
    print(f"  data_path: {args.data_path}")
    print(f"  dem_file: {args.dem_file}")
    print(f"  image_size: {args.image_size}x{args.image_size}")
    print(f"  vocab_size: {args.vocab_size}")
    print(f"  beta: {args.beta}")
    print(f"  v_patch_nums: {args.v_patch_nums}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  learning_rate: {args.learning_rate}")
    print(f"  normalization: Expanded range [-5,5] -> [0,1]")
    print("=" * 70)
    
    trainer = MultiScaleVQVAETrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()


'''
CUDA_VISIBLE_DEVICES=4,5,6,7 python /mnt/data2/fjx/VARSR-master/MultiVQVAE_train_larnorm.py \
    --data-path data \
    --dem-file data/dem.tif \
    --image-size 624 \
    --batch-size 8 \
    --gpu-ids 0,1,2,3 \
    --vocab-size 256 \
    --z-channels 32 \
    --beta 0.25 \
    --v-patch-nums 1,2,3,4,6,9,13,18,24,32,39 \
    --perceptual-weight 0.1 \
    --epochs 150 \
    --learning-rate 5e-5 \
    --grad-clip 1.0 \
    --num-workers 4 \
    --output-dir ./VQVAE_output_larnorm \
    --codebook-check-interval 5 \
    --resume-checkpoint /mnt/data2/fjx/VARSR-master/VQVAE_output_larnorm/checkpoints/checkpoint_epoch_020.pth
'''