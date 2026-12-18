"""Two-stage training and inference functions."""
import torch
from torch.nn import functional as F
from .tokenizer import Tokenizer, tokenizer_loss
from .autoregressive import NextScaleTransformer
from .diffusion import ResidualDenoiser, ResidualDiffusion, local_loss


def make_tokenizer(config):
    return Tokenizer(scales=config['scales'], vocab=config.get('vocab', 256),
                     channels=config.get('latent_channels', 32), width=config.get('tokenizer_width', 128),
                     dry_token=config.get('dry_token', True), masked_vq=config.get('masked_vq', True))


def make_stage2(config):
    ar = NextScaleTransformer(config['scales'], vocab=config.get('vocab', 256), latent=config.get('latent_channels', 32),
                              width=config.get('ar_width', 512), depth=config.get('ar_depth', 8), heads=config.get('ar_heads', 8))
    diffusion = ResidualDiffusion(ResidualDenoiser(config.get('diffusion_width', 64)), steps=1000)
    return ar, diffusion


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def stage1_step(tokenizer, batch, config):
    prediction, _, vq = tokenizer(batch['hr'], batch['terrain_hr'])
    return tokenizer_loss(prediction, batch['hr'], batch['valid'], vq, config['gamma'], config['alpha'],
                          config.get('gradient_loss', True), config.get('spectral_loss', True))


def stage2_step(tokenizer, ar, diffusion, batch, config):
    condition = torch.cat((batch['lr'], batch['terrain_lr']), dim=1)
    with torch.no_grad():
        _, targets, _ = tokenizer.encode(batch['hr'], batch['terrain_hr'])
        inputs = tokenizer.quantizer.teacher_inputs(targets)
    logits = ar(inputs, condition)
    # Every scale contributes equally, as written in the paper's sum over k.
    ce = sum(F.cross_entropy(logit.reshape(-1, logit.shape[-1]), target.reshape(-1))
             for logit, target in zip(logits, targets))
    with torch.no_grad():
        prediction_indices = [logit.argmax(-1) for logit in logits]
        pre = tokenizer.decode(tokenizer.quantizer.decode_indices(prediction_indices))
    diffusion_loss, clean = diffusion.training_loss(batch['hr'], pre, condition, batch['valid'])
    physical = local_loss(clean, batch['hr'], batch['valid'], config.get('physical_loss', 'local'),
                          delta=config.get('delta', 1e-6))
    total = ce + config.get('lambda_diff', 2.) * diffusion_loss + config['lambda_phys'] * physical
    return total, {'ce': ce, 'diffusion': diffusion_loss, 'physical': physical}


@torch.no_grad()
def infer(tokenizer, ar, diffusion, batch, steps=10, temperature=1.):
    condition = torch.cat((batch['lr'], batch['terrain_lr']), dim=1)
    indices = ar.sample(condition, tokenizer, temperature)
    pre = tokenizer.decode(tokenizer.quantizer.decode_indices(indices))
    prediction = diffusion.sample(pre, condition, steps)
    return pre, prediction, indices
