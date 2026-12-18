"""Next-scale Transformer with scale-wise cross attention to LR conditions."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalBlock(nn.Module):
    def __init__(self, width, heads, expansion=4):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * expansion), nn.GELU(), nn.Linear(width * expansion, width))

    def forward(self, x, conditions, lengths, mask):
        y = self.self_norm(x)
        x = x + self.self_attention(y, y, y, attn_mask=mask, need_weights=False)[0]
        chunks = self.cross_norm(x).split(lengths, dim=1)
        cross = [self.cross_attention(q, cond, cond, need_weights=False)[0]
                 for q, cond in zip(chunks, conditions)]
        x = x + torch.cat(cross, dim=1)
        return x + self.ff(self.ff_norm(x))


class NextScaleTransformer(nn.Module):
    def __init__(self, scales, vocab=256, latent=32, width=512, depth=8, heads=8):
        super().__init__()
        self.scales = tuple(scales)
        self.width = width
        self.level = nn.Embedding(len(scales), width)
        self.position = nn.ParameterList([nn.Parameter(torch.randn(1, n*n, width) * .02) for n in scales])
        self.start = nn.Parameter(torch.randn(1, self.scales[0] ** 2, width) * .02)
        self.word = nn.Linear(latent, width)
        self.condition = nn.Sequential(nn.Conv2d(3, width//4, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(width//4, width, 3, padding=1))
        self.blocks = nn.ModuleList(ConditionalBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab)

    def forward(self, previous, condition):
        """Previous holds cumulative coarser features for each next scale."""
        count = len(previous) + 1
        batch = condition.shape[0]
        inputs = [self.start.expand(batch, -1, -1)] + [self.word(z) for z in previous]
        tokens = []
        levels = []
        conditions = []
        cond_map = self.condition(condition)
        for i, inp in enumerate(inputs):
            expected = self.scales[i] ** 2
            if inp.shape[1] != expected:
                raise ValueError(f'Expected {expected} tokens for scale {i}')
            pn = self.scales[i]
            local = F.interpolate(cond_map, (pn, pn), mode='bilinear', align_corners=False)
            tokens.append(inp + self.position[i] + self.level.weight[i] + local.flatten(2).transpose(1, 2))
            side = min(13, pn)
            conditions.append(F.adaptive_avg_pool2d(local, (side, side)).flatten(2).transpose(1, 2))
            levels.append(torch.full((expected,), i, device=condition.device))
        x = torch.cat(tokens, dim=1)
        ids = torch.cat(levels)
        # A query at level k sees all tokens at level <= k, including its own level.
        mask = ids[None, :] > ids[:, None]
        # Each scale receives its aligned condition; the attention context is
        # pooled for memory, while local full-resolution condition is added above.
        lengths = [self.scales[i] ** 2 for i in range(count)]
        for block in self.blocks:
            x = block(x, conditions, lengths, mask)
        x = self.head(self.norm(x))
        return list(x.split([self.scales[i] ** 2 for i in range(count)], dim=1))

    @torch.no_grad()
    def sample(self, condition, tokenizer, temperature=1.0):
        if temperature < 0:
            raise ValueError('temperature must be nonnegative')
        quant = tokenizer.quantizer
        n = self.scales[-1]
        cumulative = condition.new_zeros(condition.shape[0], quant.embedding.embedding_dim, n, n)
        previous, output = [], []
        for i in range(len(self.scales)):
            logits = self(previous, condition)[-1]
            if temperature == 0:
                idx = logits.argmax(-1)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                idx = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(logits.shape[:2])
            output.append(idx)
            cumulative = quant.add_scale(cumulative, idx, i)
            if i + 1 < len(self.scales):
                s = self.scales[i + 1]
                previous.append(F.interpolate(cumulative, (s, s), mode='area').flatten(2).transpose(1, 2))
        return output
