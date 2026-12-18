#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import h5py
import numpy as np
import pickle
import random
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from multiprocessing import Pool
import argparse
from tqdm import tqdm
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_prepare.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def trans_end2st(arr):
    """
    将数组形状从(H, W, C)转换为(C, H, W)
    参考论文的维度转换函数
    """
    return arr.transpose(2, 0, 1)

class RainNetDataProcessor:
    def __init__(self, data_dir, output_dir, dem_file=None, start_year=2002, end_year=2018, num_workers=None):
        """
        降水数据处理器，集成地形数据处理
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.dem_file = dem_file
        self.start_year = start_year
        self.end_year = end_year
        self.num_workers = num_workers if num_workers else min(40, 20)
        
        # 裁剪尺寸设置
        self.lr_crop_size = 208  # LR裁剪为208*208
        self.hr_crop_size = 624  # HR裁剪为624*624
        
        # 降水强度分类阈值
        self.rain_thresholds = [0.1, 2.5, 8.0]
        
        # 地形数据相关
        self.dem_data = None
        self.cropped_dem = None
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 加载地形数据
        if dem_file and os.path.exists(dem_file):
            self._load_dem()
        else:
            logger.warning(f"DEM file not found: {dem_file}, will generate dummy terrain")
    
    def _load_dem(self):
        """加载DEM数据"""
        logger.info(f"Loading DEM file: {self.dem_file}")
        
        try:
            with rasterio.open(self.dem_file) as dataset:
                self.dem_data = dataset.read(1).astype(np.float32)
                no_data_value = dataset.nodata
                
            if no_data_value is not None:
                self.dem_data[self.dem_data == no_data_value] = np.nan
            
            # 计算统计量（用于填充无效值）
            valid_data = self.dem_data[~np.isnan(self.dem_data)]
            if len(valid_data) == 0:
                raise ValueError("DEM file contains no valid data (all values are NoData)")
            
            self.global_min = np.min(valid_data)
            self.global_max = np.max(valid_data)
            self.global_mean = np.mean(valid_data)
            self.global_std = np.std(valid_data)
                
            logger.info(f"DEM statistics - Min: {self.global_min:.2f}, Max: {self.global_max:.2f}, Mean: {self.global_mean:.2f}, Std: {self.global_std:.2f}")
            
        except Exception as e:
            logger.error(f"Failed to load DEM: {e}")
            raise
    
    def crop_dem_to_lr_size(self):
        """将DEM裁剪到与LR数据相同的尺寸 (208*208)"""
        if self.dem_data is None:
            logger.warning("DEM data not loaded, creating dummy DEM")
            # 创建虚拟地形数据
            self.cropped_dem = np.zeros((self.lr_crop_size, self.lr_crop_size), dtype=np.float32)
            self.global_mean = 0.0
            return self.cropped_dem
        
        dem_h, dem_w = self.dem_data.shape
        
        # 靠左上角裁剪DEM数据
        if dem_h >= self.lr_crop_size and dem_w >= self.lr_crop_size:
            # 直接裁剪
            self.cropped_dem = self.dem_data[:self.lr_crop_size, :self.lr_crop_size].copy()
        else:
            # 如果DEM尺寸小于目标尺寸，先插值再裁剪
            zoom_h = max(1.0, self.lr_crop_size / dem_h)
            zoom_w = max(1.0, self.lr_crop_size / dem_w)
            
            interpolated_dem = ndimage.zoom(self.dem_data, (zoom_h, zoom_w), order=1)
            self.cropped_dem = interpolated_dem[:self.lr_crop_size, :self.lr_crop_size].copy()
        
        # 处理NaN值
        if np.any(np.isnan(self.cropped_dem)):
            valid_mask = ~np.isnan(self.cropped_dem)
            if np.any(valid_mask):
                mean_value = np.mean(self.cropped_dem[valid_mask])
                self.cropped_dem[np.isnan(self.cropped_dem)] = mean_value
            else:
                self.cropped_dem.fill(self.global_mean)
        
        logger.info(f"DEM cropped to size: {self.cropped_dem.shape}")
        return self.cropped_dem
    
    def _compute_terrain_features(self, dem_data):
        """
        计算地形特征（不进行归一化）
        """
        if np.any(np.isnan(dem_data)):
            valid_mask = ~np.isnan(dem_data)
            if np.any(valid_mask):
                mean_value = np.mean(dem_data[valid_mask])
                dem_data = dem_data.copy()
                dem_data[~valid_mask] = mean_value
            else:
                dem_data = np.full_like(dem_data, self.global_mean if hasattr(self, 'global_mean') else 0.0)
        
        # 特征1：原始高程（不归一化）
        elevation = dem_data
        
        # 特征2：地形坡度（不归一化）
        if dem_data.shape[0] > 1 and dem_data.shape[1] > 1:
            gy, gx = np.gradient(dem_data)
            slope = np.sqrt(gx**2 + gy**2)
        else:
            slope = np.zeros_like(dem_data)
        
        terrain_features = np.stack([elevation, slope], axis=0)
        return terrain_features.astype(np.float32)
    
    def get_all_data_files(self):
        """获取所有年份的HDF5文件"""
        all_files = []
        months = ['07', '08', '09', '10', '11']
        
        for year in range(self.start_year, self.end_year + 1):
            year_files = []
            for month in months:
                filename = f"{year}_{month}.hdf5"
                filepath = os.path.join(self.data_dir, filename)
                if os.path.exists(filepath):
                    year_files.append((filepath, year, int(month)))
                    logger.info(f"Found data file: {filename}")
                else:
                    logger.warning(f"Data file not found: {filename}")
            
            if year_files:
                all_files.extend(year_files)
                
        return all_files
    
    def load_month_data(self, filepath):
        """从HDF5文件加载单个月份的数据（不进行归一化）"""
        logger.info(f"Loading data file: {filepath}")
        
        with h5py.File(filepath, 'r') as f:
            dataset_names = list(f.keys())
            if not dataset_names:
                raise ValueError("No datasets found in HDF5 file")
            
            if 'highres' in dataset_names and 'lowres' in dataset_names:
                hr_data = f['highres'][:]
                lr_data = f['lowres'][:]
            elif len(dataset_names) >= 2:
                hr_data = f[dataset_names[0]][:]
                lr_data = f[dataset_names[1]][:]
            else:
                raise ValueError(f"Expected 2 datasets, but found {len(dataset_names)}")
        
        if len(hr_data.shape) != 3 or len(lr_data.shape) != 3:
            raise ValueError(f"Expected 3D data (H, W, T), got HR: {hr_data.shape}, LR: {lr_data.shape}")
        
        if hr_data.shape[2] != lr_data.shape[2]:
            raise ValueError(f"Time dimension mismatch: HR {hr_data.shape[2]} vs LR {lr_data.shape[2]}")
        
        # 确保数据类型正确，但不进行归一化
        hr_data = hr_data.astype(np.float32)
        lr_data = lr_data.astype(np.float32)
        
        logger.info(f"Original High resolution data shape: {hr_data.shape}")
        logger.info(f"Original Low resolution data shape: {lr_data.shape}")
        
        return hr_data, lr_data
    
    def get_rain_class(self, data):
        """根据数据的平均降水强度确定雨强类别"""
        mean_intensity = np.mean(data)
        
        if mean_intensity < self.rain_thresholds[0]:
            return 0
        elif mean_intensity < self.rain_thresholds[1]:
            return 1
        elif mean_intensity < self.rain_thresholds[2]:
            return 2
        else:
            return 3
    
    def crop_single_frame(self, frame_data):
        """对单个时间帧进行裁剪"""
        year, month, t, hr_frame, lr_frame = frame_data
        
        hr_h, hr_w = hr_frame.shape
        lr_h, lr_w = lr_frame.shape
        
        # 检查尺寸是否足够裁剪
        if hr_h < self.hr_crop_size or hr_w < self.hr_crop_size:
            logger.warning(f"HR frame size {hr_frame.shape} smaller than crop size {self.hr_crop_size}")
            return None
            
        if lr_h < self.lr_crop_size or lr_w < self.lr_crop_size:
            logger.warning(f"LR frame size {lr_frame.shape} smaller than crop size {self.lr_crop_size}")
            return None
        
        # 靠左上角裁剪
        hr_cropped = hr_frame[:self.hr_crop_size, :self.hr_crop_size].copy()
        lr_cropped = lr_frame[:self.lr_crop_size, :self.lr_crop_size].copy()
        
        # 获取地形特征（使用已裁剪的DEM）
        if self.cropped_dem is None:
            raise ValueError("DEM not cropped. Cannot extract terrain features.")
        
        terrain_features = self._compute_terrain_features(self.cropped_dem)
        
        # 计算雨强类别（基于HR数据）
        rain_class = self.get_rain_class(hr_cropped)
        
        frame_info = {
            'hr_data': hr_cropped.astype(np.float32),
            'lr_data': lr_cropped.astype(np.float32),
            'terrain_features': terrain_features,
            'rain_class': rain_class,
            'year': year,
            'month': month,
            'time_idx': t,
            'original_hr_shape': (hr_h, hr_w),
            'original_lr_shape': (lr_h, lr_w)
        }
        
        return frame_info
    
    def process_month_data(self, file_info):
        """处理单个月份的数据"""
        filepath, year, month = file_info
        logger.info(f"Processing year {year} month {month} data...")
        
        try:
            hr_data, lr_data = self.load_month_data(filepath)
            time_steps = hr_data.shape[2]
            
            frame_data_list = []
            for t in range(time_steps):
                frame_data_list.append((year, month, t, hr_data[:, :, t], lr_data[:, :, t]))
            
            all_frames = []
            with Pool(processes=self.num_workers) as pool:
                results = list(tqdm(
                    pool.imap(self.crop_single_frame, frame_data_list),
                    total=len(frame_data_list),
                    desc=f"Cropping frames for year {year} month {month}"
                ))
                
                # 过滤掉None结果
                for frame_info in results:
                    if frame_info is not None:
                        all_frames.append(frame_info)
            
            logger.info(f"Year {year} Month {month}: processed {len(all_frames)} frames")
            return all_frames
            
        except Exception as e:
            logger.error(f"Error processing year {year} month {month}: {e}")
            return []
    
    def process_all_data(self):
        """处理所有年份的数据"""
        logger.info(f"Processing data from year {self.start_year} to {self.end_year}...")
        
        # 裁剪地形数据
        self.crop_dem_to_lr_size()
        
        all_files = self.get_all_data_files()
        if not all_files:
            raise ValueError(f"No data files found")
        
        all_monthly_data = []
        
        for file_info in tqdm(all_files, desc="Processing files", unit="file"):
            filepath, year, month = file_info
            month_frames = self.process_month_data((filepath, year, month))
            
            if month_frames:
                monthly_data = {
                    'year': year,
                    'month': month,
                    'frames': month_frames,
                    'year_month': (year, month)
                }
                all_monthly_data.append(monthly_data)
        
        all_monthly_data.sort(key=lambda x: x['year_month'])
        total_frames = sum(len(month_data['frames']) for month_data in all_monthly_data)
        logger.info(f"Total processed {total_frames} frames from all months")
        
        return all_monthly_data
    
    def split_dataset_by_month(self, monthly_data_list, train_months=69, val_months=8, test_months=8):
        """按月份划分数据集"""
        total_months = len(monthly_data_list)
        
        if total_months != train_months + val_months + test_months:
            train_ratio = train_months / (train_months + val_months + test_months)
            val_ratio = val_months / (train_months + val_months + test_months)
            
            train_months = int(total_months * train_ratio)
            val_months = int(total_months * val_ratio)
            test_months = total_months - train_months - val_months
        
        np.random.seed(42)
        shuffled_indices = np.random.permutation(total_months)
        
        train_indices = shuffled_indices[:train_months]
        val_indices = shuffled_indices[train_months:train_months + val_months]
        test_indices = shuffled_indices[train_months + val_months:]
        
        train_frames = []
        val_frames = []
        test_frames = []
        
        for idx in train_indices:
            train_frames.extend(monthly_data_list[idx]['frames'])
        for idx in val_indices:
            val_frames.extend(monthly_data_list[idx]['frames'])
        for idx in test_indices:
            test_frames.extend(monthly_data_list[idx]['frames'])
        
        np.random.shuffle(train_frames)
        np.random.shuffle(val_frames)
        np.random.shuffle(test_frames)
        
        logger.info(f"Train set: {len(train_frames)} frames")
        logger.info(f"Val set: {len(val_frames)} frames")
        logger.info(f"Test set: {len(test_frames)} frames")
        
        return {
            'train': train_frames,
            'val': val_frames,
            'test': test_frames
        }
    
    def save_processed_data(self, dataset_splits):
        """保存处理后的数据"""
        logger.info("Saving processed data...")
        
        for split_name, frames in dataset_splits.items():
            output_file = os.path.join(self.output_dir, f"processed_frames_{split_name}.pkl")
            with open(output_file, 'wb') as f:
                pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info(f"{split_name} data saved to: {output_file}")
            
            # 保存数据统计信息
            if frames:
                sample_frame = frames[0]
                stats = {
                    'num_frames': len(frames),
                    'hr_shape': sample_frame['hr_data'].shape,
                    'lr_shape': sample_frame['lr_data'].shape,
                    'terrain_features_shape': sample_frame['terrain_features'].shape,
                    'rain_classes': [frame['rain_class'] for frame in frames[:100]]  # 前100个样本的雨强类别
                }
                
                stats_file = os.path.join(self.output_dir, f"stats_{split_name}.pkl")
                with open(stats_file, 'wb') as f:
                    pickle.dump(stats, f)
                logger.info(f"{split_name} stats saved to: {stats_file}")
    
    def run(self):
        """运行完整的数据处理流程"""
        logger.info("=" * 60)
        logger.info(f"RainNet Data Processing Started for Years {self.start_year}-{self.end_year}")
        logger.info(f"Crop sizes - LR: {self.lr_crop_size}x{self.lr_crop_size}, HR: {self.hr_crop_size}x{self.hr_crop_size}")
        logger.info("=" * 60)
        
        try:
            all_monthly_data = self.process_all_data()
            dataset_splits = self.split_dataset_by_month(all_monthly_data)
            self.save_processed_data(dataset_splits)
            
            logger.info("Data processing completed!")
            logger.info(f"Output directory: {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Error during data processing: {e}")
            raise

def main():
    parser = argparse.ArgumentParser(description='RainNet Data Preprocessing with Cropping')
    parser.add_argument('--data_dir', type=str, default='RainNet_dataset',
                        help='Directory containing HDF5 data files')
    parser.add_argument('--output_dir', type=str, default='processed_data',
                        help='Output directory for processed data')
    parser.add_argument('--dem_file', type=str, default=None,
                        help='Path to DEM file')
    parser.add_argument('--start_year', type=int, default=2002,
                        help='Start year to process')
    parser.add_argument('--end_year', type=int, default=2018,
                        help='End year to process')
    parser.add_argument('--num_workers', type=int, default=20,
                        help='Number of worker processes')
    
    args = parser.parse_args()
    
    processor = RainNetDataProcessor(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        dem_file=args.dem_file,
        start_year=args.start_year,
        end_year=args.end_year,
        num_workers=args.num_workers
    )
    
    processor.run()

if __name__ == "__main__":
    main()




'''
python /data/fjx/RainNet/RainNet_dataset/VARSR_data.py \
    --data_dir /data/fjx/RainNet/RainNet_dataset/RainNet_dataset \
    --output_dir /data/fjx/RainNet/RainNet_dataset/cropped_data \
    --dem_file /data/fjx/RainNet/RainNet_dataset/dem_data/dem.tif \
    --start_year 2002 \
    --end_year 2018 \
    --num_workers 20

{
    'hr_data': (624, 624),      # HR图像,已裁剪
    'lr_data': (208, 208),      # LR图像,已裁剪  
    'terrain_features': (2, 208, 208),  # 地形特征[高程, 坡度]
    'rain_class': int,          # 雨强类别 0-3
    'year': int,
    'month': int,
    'time_idx': int
}
'''