"""Cosine noise schedule and conditional precipitation-residual denoising."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(t, width):
    half = width // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    emb = t.float()[:, None] * frequencies[None]
    return F.pad(torch.cat((emb.cos(), emb.sin()), dim=1), (0, width - 2 * half))


class ResidualBlock(nn.Module):
    def __init__(self, channels, time_width):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.time = nn.Linear(time_width, channels)

    def forward(self, x, time):
        h = self.conv1(F.silu(self.norm1(x))) + self.time(time)[:, :, None, None]
        return x + self.conv2(F.silu(self.norm2(h)))


class ResidualDenoiser(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        if width % 8:
            raise ValueError('denoiser width must be divisible by 8')
        self.width = width
        self.time = nn.Sequential(nn.Linear(width, 4*width), nn.SiLU(), nn.Linear(4*width, 4*width))
        # noise, preliminary field, upsampled LR precipitation, elevation, slope
        self.input = nn.Conv2d(5, width, 3, padding=1)
        self.high = ResidualBlock(width, 4*width)
        self.down = nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.low = nn.ModuleList([ResidualBlock(width, 4*width) for _ in range(3)])
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, noisy, t, pre, condition):
        cond = F.interpolate(condition, size=pre.shape[-2:], mode='bilinear', align_corners=False)
        time = self.time(timestep_embedding(t, self.width))
        h = self.high(self.input(torch.cat((noisy, pre, cond), dim=1)), time)
        low = self.down(h)
        for block in self.low:
            low = block(low, time)
        h = h + F.interpolate(low, size=h.shape[-2:], mode='bilinear', align_corners=False)
        return self.out(h)


class ResidualDiffusion(nn.Module):
    def __init__(self, denoiser, steps=1000):
        super().__init__()
        if steps < 2:
            raise ValueError('need at least two diffusion steps')
        self.denoiser = denoiser
        u = torch.arange(steps + 1, dtype=torch.float64) / steps
        abar = torch.cos((u + .008) / 1.008 * math.pi / 2).square()
        betas = (1 - abar[1:] / abar[:-1]).clamp(0, .999)
        self.register_buffer('alphas_cumprod', torch.cumprod(1 - betas, 0).float())

    def training_loss(self, target, pre, condition, valid):
        residual = target - pre
        t = torch.randint(len(self.alphas_cumprod), (target.shape[0],), device=target.device)
        alpha = self.alphas_cumprod[t, None, None, None]
        noise = torch.randn_like(residual)
        noisy = alpha.sqrt() * residual + (1 - alpha).sqrt() * noise
        predicted_noise = self.denoiser(noisy, t, pre, condition)
        loss = ((predicted_noise - noise).square() * valid).sum() / valid.sum().clamp_min(1)
        clean_residual = (noisy - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()
        return loss, pre + clean_residual

    @torch.no_grad()
    def sample(self, pre, condition, steps=10):
        if steps == 0:
            return pre
        if not 1 <= steps <= len(self.alphas_cumprod):
            raise ValueError('sampling steps out of range')
        # Spaced DDPM reverse transition; the number of denoiser calls is `steps`.
        indices = (torch.tensor([len(self.alphas_cumprod)-1], device=pre.device) if steps == 1 else
                   torch.linspace(0, len(self.alphas_cumprod)-1, steps, device=pre.device).round().long().flip(0))
        residual = torch.randn_like(pre)
        for i, t in enumerate(indices):
            a = self.alphas_cumprod[t]
            previous = self.alphas_cumprod[indices[i+1]] if i+1 < len(indices) else a.new_tensor(1.)
            eps = self.denoiser(residual, t.expand(pre.shape[0]), pre, condition)
            clean = (residual - (1-a).sqrt() * eps) / a.sqrt()
            ratio = a / previous
            mean = previous.sqrt() * (1-ratio) / (1-a) * clean + ratio.sqrt() * (1-previous) / (1-a) * residual
            variance = ((1-previous) * (1-ratio) / (1-a)).clamp_min(0)
            residual = mean + (variance.sqrt() * torch.randn_like(residual) if i+1 < len(indices) else 0)
        return pre + residual


def local_loss(pred, target, valid, mode='local', block=13, delta=1e-6):
    pred, target = pred * 140, target * 140
    if mode == 'none':
        return pred.new_zeros(())
    if mode == 'global':
        p = (pred * valid).sum(dim=(1, 2, 3))
        y = (target * valid).sum(dim=(1, 2, 3))
        return ((p-y).abs() / (y+delta)).mean()
    if mode != 'local':
        raise ValueError(f'unknown loss mode: {mode}')
    if min(pred.shape[-2:]) < block:
        raise ValueError('window smaller than local block')
    p = F.avg_pool2d(pred, block, block) * block**2
    y = F.avg_pool2d(target, block, block) * block**2
    complete = F.avg_pool2d(valid.float(), block, block) == 1
    if not complete.any():
        raise ValueError('no complete valid blocks')
    return ((p-y).abs() / (y+delta))[complete].mean()
