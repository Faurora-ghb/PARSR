"""Precipitation tokenizer: residual multiscale VQ with a reserved dry token.

The encoder/decoder blocks come from the supplied VARSR model. This module
keeps the quantization and token extraction paths identical for both stages.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .basic_vae import Encoder, Decoder


class MultiScaleQuantizer(nn.Module):
    def __init__(self, scales, vocab=256, channels=32, beta=.25, dry_token=True, masked_vq=True):
        super().__init__()
        self.scales = tuple(scales)
        if not self.scales or tuple(sorted(set(self.scales))) != self.scales or self.scales[0] < 1:
            raise ValueError('scales must be unique increasing positive integers')
        if vocab < 2:
            raise ValueError('vocabulary needs at least two entries')
        self.embedding = nn.Embedding(vocab, channels)
        self.beta, self.dry_token, self.masked_vq = beta, dry_token, masked_vq
        self.transforms = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1) for _ in self.scales)

    def add_scale(self, cumulative, indices, level):
        pn = self.scales[level]
        batch = indices.shape[0]
        z = self.embedding(indices).reshape(batch, pn, pn, -1).permute(0, 3, 1, 2)
        z = F.interpolate(z, size=cumulative.shape[-2:], mode='bicubic', align_corners=False)
        # Match the VARSR residual mapping: 0.5 identity + 0.5 convolution.
        return cumulative + .5 * (z + self.transforms[level](z))

    def forward(self, feature, rain_mask):
        batch, channels, h, w = feature.shape
        if (h, w) != (self.scales[-1], self.scales[-1]):
            raise ValueError('finest scale must match latent shape')
        if rain_mask.ndim != 4 or rain_mask.shape[:2] != (batch, 1):
            raise ValueError('rain mask must have shape B,1,H,W')
        remaining = feature.detach()
        cumulative = torch.zeros_like(feature)
        # Latent foreground rain mask M^z applied across all K scales (Eq. 14).
        weight_mask = (F.adaptive_max_pool2d(rain_mask.float(), (h, w)) > 0).to(feature.dtype) if self.masked_vq else 1.0
        targets, losses = [], []
        for level, pn in enumerate(self.scales):
            z = F.interpolate(remaining, (pn, pn), mode='area').permute(0, 2, 3, 1).reshape(-1, channels)
            weight = self.embedding.weight
            distance = z.square().sum(1, keepdim=True) + weight.square().sum(1) - 2 * z @ weight.T
            wet = F.adaptive_max_pool2d(rain_mask.float(), (pn, pn)).reshape(-1) > 0
            if self.dry_token:
                # Wet supports cannot select index zero, even if it is nearest.
                idx = distance[:, 1:].argmin(dim=1) + 1
                idx = torch.where(wet, idx, torch.zeros_like(idx))
            else:
                idx = distance.argmin(dim=1)
            idx = idx.reshape(batch, pn * pn)
            cumulative = self.add_scale(cumulative, idx, level)
            remaining = feature.detach() - cumulative.detach()
            loss = (cumulative - feature.detach()).square() + self.beta * (feature - cumulative.detach()).square()
            # Sum channel dimensions, mask dry latent cells at every scale, and average (Eq. 14).
            losses.append((loss.sum(dim=1, keepdim=True) * weight_mask).mean())
            targets.append(idx)
        straight_through = feature + (cumulative - feature).detach()
        return straight_through, targets, torch.stack(losses).mean()

    def teacher_inputs(self, indices):
        batch = indices[0].shape[0]
        pn = self.scales[-1]
        result = []
        cumulative = self.embedding.weight.new_zeros(batch, self.embedding.embedding_dim, pn, pn)
        for level in range(len(self.scales) - 1):
            cumulative = self.add_scale(cumulative, indices[level], level)
            next_size = self.scales[level + 1]
            result.append(F.interpolate(cumulative, (next_size, next_size), mode='area').flatten(2).transpose(1, 2))
        return result

    def decode_indices(self, indices):
        pn = self.scales[-1]
        cumulative = self.embedding.weight.new_zeros(indices[0].shape[0], self.embedding.embedding_dim, pn, pn)
        for level, index in enumerate(indices):
            cumulative = self.add_scale(cumulative, index, level)
        return cumulative


class Tokenizer(nn.Module):
    def __init__(self, scales=(1, 2, 3, 5, 8, 12, 17, 24, 32, 39), vocab=256,
                 channels=32, width=128, dry_token=True, masked_vq=True):
        super().__init__()
        common = dict(ch=width, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2,
                      dropout=0., z_channels=channels, using_sa=True, using_mid_sa=True)
        self.encoder = Encoder(in_channels=3, double_z=False, **common)
        self.decoder = Decoder(in_channels=1, **common)
        self.pre_quant = nn.Conv2d(channels, channels, 3, padding=1)
        self.post_quant = nn.Conv2d(channels, channels, 3, padding=1)
        self.quantizer = MultiScaleQuantizer(scales, vocab, channels, dry_token=dry_token, masked_vq=masked_vq)

    def encode(self, hr, terrain):
        latent = self.pre_quant(self.encoder(torch.cat((hr, terrain), dim=1)))
        return self.quantizer(latent, hr >= .05 / 140.)

    def decode(self, quantized):
        return self.decoder(self.post_quant(quantized))

    def forward(self, hr, terrain):
        quantized, tokens, loss = self.encode(hr, terrain)
        return self.decode(quantized), tokens, loss


def tokenizer_loss(pred, target, valid, vq_loss, gamma, alpha, gradient=True, spectral=True):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0, 1]')
    if not bool(valid.all()):
        # Spectral loss has no well-defined meaning over an irregular support.
        raise ValueError('Stage I currently requires a fully valid training window')
    wet = (target >= .05 / 140.).to(target.dtype)
    rec = ((pred - target).square() * wet).mean()
    gradient_loss = pred.new_zeros(())
    if gradient:
        gradient_loss = ((pred[..., 1:, :] - pred[..., :-1, :] - target[..., 1:, :] + target[..., :-1, :]).abs().mean()
                         + (pred[..., :, 1:] - pred[..., :, :-1] - target[..., :, 1:] + target[..., :, :-1]).abs().mean())
    spectral_loss = pred.new_zeros(())
    if spectral:
        spectral_loss = (torch.fft.fft2(pred).abs() - torch.fft.fft2(target).abs()).abs().mean()
    total = rec + vq_loss + gamma * (alpha * gradient_loss + (1 - alpha) * spectral_loss)
    return total, {'rec': rec, 'vq': vq_loss, 'gradient': gradient_loss, 'spectral': spectral_loss}
