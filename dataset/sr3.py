# MSML 612 - Step 3: SR3-style diffusion model for super-resolution
# Training: add random noise to the sharp image, teach a UNet to predict that noise,
# given the 256x256 bicubic image (condition), the noise step t, and the land-use class.
# The loss is min-SNR weighted (gamma = 5) so near-clean steps do not dominate.
# Sampling: DDIM from pure noise. samples averages that many draws.
# residual=True diffuses (target - condition) / 2 and adds that residual back at the end.
import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    # turns the step number t (0..steps-1) into a vector of sines and cosines
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], 1)


class Block(nn.Module):
    # basic building block: two 3x3 convolutions plus the step/class embedding
    # GroupNorm uses 8 groups so base 32 and base 64 both divide evenly.
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)  # maps the embedding to one value per channel
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        # 1x1 conv so the input can be added to the output when channel counts differ
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(t)[:, :, None, None]  # inject the noise-step (+ class) information
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    # pixel self-attention, used only at the 1/8-resolution bottleneck
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, channels, height * width)
        query, key, value = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = channels ** -0.5
        weights = torch.softmax(torch.matmul(query.transpose(-1, -2), key) * scale, dim=-1)
        pooled = torch.matmul(weights, value.transpose(-1, -2))
        pooled = pooled.transpose(-1, -2).reshape(batch, channels, height, width)
        return x + self.proj(pooled)


class UNet(nn.Module):
    # input: 6 channels = bicubic condition (3) + noisy target (3)
    # output: 3 channels = the noise the network thinks was added
    # four resolutions, two Blocks each; self-attention only after the third downsample
    def __init__(self, base=32, num_classes=21, use_class=True):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.use_class = use_class
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        # land-use label -> vector, added to the timestep embedding (skipped when use_class is False)
        self.cemb = nn.Embedding(num_classes, tdim)
        widths = (base, base * 2, base * 4, base * 8)
        self.inc = nn.Conv2d(6, widths[0], 3, padding=1)
        self.down_stages = nn.ModuleList()
        for index, width in enumerate(widths):
            cin = widths[0] if index == 0 else widths[index - 1]
            self.down_stages.append(nn.ModuleList([
                Block(cin, width, tdim),
                Block(width, width, tdim),
            ]))
        self.attn = SelfAttention(widths[-1])
        self.up_stages = nn.ModuleList()
        for index in range(len(widths) - 1):
            low = widths[-(index + 1)]
            high = widths[-(index + 2)]
            self.up_stages.append(nn.ModuleList([
                Block(low + high, high, tdim),
                Block(high, high, tdim),
            ]))
        self.out = nn.Conv2d(widths[0], 3, 3, padding=1)
        self.down = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x, t, label):
        e = self.temb(timestep_embedding(t, self.base))
        if self.use_class:
            e = e + self.cemb(label)
        h = self.inc(x)
        skips = []
        for index, (block1, block2) in enumerate(self.down_stages):
            h = block2(block1(h, e), e)
            if index < len(self.down_stages) - 1:
                skips.append(h)
                h = self.down(h)
        h = self.attn(h)  # 1/8 resolution, after the third downsample
        for (block1, block2), skip in zip(self.up_stages, reversed(skips)):
            h = block2(block1(torch.cat([self.up(h), skip], 1), e), e)
        return self.out(h)


class SR3(nn.Module):
    def __init__(self, steps=200, base=32, num_classes=21, use_class=True, residual=False):
        super().__init__()
        self.steps = steps
        self.residual = bool(residual)
        self.net = UNet(base, num_classes, use_class)
        # noise schedule: betas = how much noise is added at each step (small -> larger)
        # rescaled so fewer steps still end up fully noisy
        betas = torch.linspace(1e-4 * 1000 / steps, 0.02 * 1000 / steps, steps)
        self.register_buffer("betas", betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0))  # total signal kept after t steps

    def diffused_image(self, cond, target):
        # (target - condition) / 2 stays near [-1, 1], same range as the sharp image
        if self.residual:
            return (target - cond) / 2
        return target

    def loss(self, cond, target, label):
        # 1) pick a random noise step for each image in the batch
        image = self.diffused_image(cond, target)
        t = torch.randint(0, self.steps, (image.size(0),), device=image.device)
        # 2) forward noising: corrupt the sharp image (or its residual) to step t
        noise = torch.randn_like(image)
        abar = self.abar[t]
        noisy = abar.sqrt()[:, None, None, None] * image + (1 - abar).sqrt()[:, None, None, None] * noise
        # 3) the network sees bicubic condition + noisy image + t + class and must guess the noise
        pred = self.net(torch.cat([cond, noisy], 1), t, label)
        per_image = (pred - noise).pow(2).mean(dim=(1, 2, 3))
        # min-SNR-γ, γ = 5, for epsilon prediction: min(SNR, 5) / SNR.
        # SNR = abar / (1 - abar). Near-clean steps have a huge SNR; the weight clips them.
        # At SNR <= 5 the weight is 1, which also covers a fully noised step (SNR 0).
        snr = abar / (1 - abar)
        weight = torch.where(snr <= 5, torch.ones_like(snr), 5 / snr)
        return (weight * per_image).mean()

    @torch.no_grad()
    def sample(self, cond, label, ddim_steps=50, samples=1):
        # DDIM (eta = 0), even steps from pure noise.
        # samples averages whole photos. The residual add-back happens on each
        # chain first, so the factor of 2 is not applied to the average.
        samples = int(samples)
        if samples < 1:
            raise ValueError("samples must be at least 1")
        ts = torch.linspace(self.steps - 1, 0, ddim_steps).round().long().tolist()
        photos = []
        for _ in range(samples):
            x = torch.randn_like(cond)
            for k, i in enumerate(ts):
                t = torch.full((cond.size(0),), i, device=cond.device, dtype=torch.long)
                eps = self.net(torch.cat([cond, x], 1), t, label)
                a = self.abar[i]
                a_prev = self.abar[ts[k + 1]] if k + 1 < len(ts) else torch.ones_like(a)
                x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)  # current guess of the diffused image
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            x = x.clamp(-1, 1)
            if self.residual:
                # x is the denoised residual; the photo is condition + 2 * residual
                x = (cond + 2 * x).clamp(-1, 1)
            photos.append(x)
        if len(photos) == 1:
            return photos[0]
        return torch.stack(photos).mean(dim=0).clamp(-1, 1)
