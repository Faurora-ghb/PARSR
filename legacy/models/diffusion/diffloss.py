"""This file contains code for diffusion head and loss.

This file is adopted and modified from https://github.com/LTH14/mar/blob/main/models/diffloss.py
"""

import math

import torch
import torch.nn as nn

from models.diffusion import create_diffusion
import torch.utils.checkpoint as checkpoint


class DiffLoss(nn.Module):
    def __init__(
        self,
        target_channels,
        z_channels,
        depth,
        width,
        num_sampling_steps,
        sampler="iddpm",
    ):
        super().__init__()
        self.vae_scale = 0.6
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels * 2,  # 支持 LEARNED/LEARNED_RANGE 方差
            z_channels=z_channels,
            num_res_blocks=depth,
        )
        self.num_sampling_steps = num_sampling_steps
        self.sampler = sampler

        self.train_diffusion = create_diffusion(
            timestep_respacing="", noise_schedule="cosine"
        )
        self.gen_diffusion = create_diffusion(
            timestep_respacing=num_sampling_steps, noise_schedule="cosine"
        )

    def initialize_weights(self):
        self.net.initialize_weights()

    def forward(self, target, z, mask=None):
        """
        训练前向。
        输入:
          - target: 作为 diffusion 的 x_start（注意内部会除以 self.vae_scale）
          - z: 条件向量（来自 VAR 的隐藏态 xK）
          - mask: 可选的样本权重（按 batch 元素）
        返回:
          - loss_mean: diffusion 的标量损失
          - pred_residual: 预测的连续残差（已按 VAE latent 尺度反缩放），shape 同 target
          - timesteps: 本次使用的随机 t（形如 [B]）
          - t_weight: 基于 t 的权重 (1 - alpha_bar_t)，形如 [B,1]
        """
        # 采样随机 t
        t = torch.randint(
            0,
            self.train_diffusion.num_timesteps,
            (target.shape[0],),
            device=target.device,
        )
        model_kwargs = dict(c=z)

        # 调用 diffusion 的训练损失；x_start 传入标准化域（内部用 pred_xstart 反推）
        loss_dict = self.train_diffusion.training_losses(
            self.net, target / self.vae_scale, t, model_kwargs
        )

        loss = loss_dict["loss"]  # 一般为按样本的向量 [B]
        if mask is not None:
            loss = (loss * mask).sum() / (mask.sum() + 1e-12)
        loss_mean = loss.mean()

        # 取出 pred_xstart，并反缩放为与 VAE latent 一致的尺度
        if "pred_xstart" not in loss_dict:
            raise RuntimeError("DiffLoss.forward expects 'pred_xstart' in loss_dict from diffusion.training_losses().")
        pred_xstart = loss_dict["pred_xstart"]  # 与 x_start 同形状
        pred_residual = pred_xstart * self.vae_scale
        pred_residual = pred_residual.to(dtype=target.dtype, device=target.device)

        # 返回 timesteps 与基于 t 的权重（用于在 trainer 中按 t 调制 L_phys/L_ext）
        timesteps = loss_dict.get("timesteps", t)
        with torch.no_grad():
            # alpha_bar_t = alphas_cumprod[t]
            ab = torch.as_tensor(
                self.train_diffusion.alphas_cumprod,
                device=target.device,
                dtype=target.dtype,
            )[timesteps]  # [B]
            t_weight = (1.0 - ab).clamp_(0.0, 1.0).view(-1, 1)  # [B,1]

        return loss_mean, pred_residual, timesteps, t_weight

    def sample(self, z, temperature=1.0, cfg=1.5, sampler=None):
        # diffusion loss sampling
        if not cfg == 1.0:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).cuda()
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).cuda()
            model_kwargs = dict(c=z)
            sample_fn = self.net.forward

        # if sampler is None: sampler = self.sampler
        if sampler is None:
            sampler = self.sampler

        if sampler == "iddpm":
            sampled_token_latent = (
                self.gen_diffusion.p_sample_loop(
                    sample_fn,
                    noise.shape,
                    noise,
                    clip_denoised=True,
                    model_kwargs=model_kwargs,
                    progress=False,
                    temperature=temperature,
                )
                * self.vae_scale
            )
        else:
            raise NotImplementedError

        return sampled_token_latent


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """

    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(
            model_channels, elementwise_affine=False, eps=1e-6
        )
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SimpleMLPAdaLN(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        num_res_blocks,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks

        self.time_embed = TimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(z_channels, model_channels)

        self.input_proj = nn.Linear(in_channels, model_channels)

        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(model_channels))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        self.use_checkpoint = True

    def forward_part(self, x, t, c):
        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(c)

        y = t + c

        for block in self.res_blocks:
            x = block(x, y)
        o = self.final_layer(x, y)
        return o

    def forward(self, x, t, c):
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part, x, t, c)
        else:
            x = self.forward_part(x, t, c)
        return x

    def forward_with_cfg(self, x, t, c, cfg_scale):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c)
        eps, rest = model_out[:, : self.in_channels], model_out[:, self.in_channels :]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = cond_eps * (1 + cfg_scale) - cfg_scale * uncond_eps
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)

    def forward_with_dpmsolver(self, x, timestep, c):
        model_output = self.forward(x, timestep, c)
        return model_output.chunk(2, dim=1)[0]
