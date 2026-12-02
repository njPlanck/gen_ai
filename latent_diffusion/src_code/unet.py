import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_ch: int, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.emb_proj = nn.Linear(emb_ch, out_ch)

        self.norm2 = nn.GroupNorm(32, out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).view(b, c, h * w).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens)
        return x + out.transpose(1, 2).view(b, c, h, w)


class SimpleUNet(nn.Module):
    """Compact, OpenAI-style UNet for (4, 36, 80) latents (2 downsamples: 36x80 -> 18x40 -> 9x20)."""
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_ch: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.base_ch = base_ch
        emb_ch = base_ch * 4

        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, emb_ch),
            nn.SiLU(),
            nn.Linear(emb_ch, emb_ch),
        )

        # Level 0: 36 x 80 (ch = 64)
        self.in_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)
        self.down0_a = ResBlock(base_ch, base_ch, emb_ch, dropout)
        self.down0_b = ResBlock(base_ch, base_ch, emb_ch, dropout)
        self.pool0 = nn.AvgPool2d(2, 2)  # -> 18 x 40

        # Level 1: 18 x 40 (ch = 128)
        self.down1_a = ResBlock(base_ch, base_ch * 2, emb_ch, dropout)
        self.down1_b = ResBlock(base_ch * 2, base_ch * 2, emb_ch, dropout)
        self.pool1 = nn.AvgPool2d(2, 2)  # -> 9 x 20

        # Bottleneck: 9 x 20 (ch = 256) with Self-Attention
        self.mid_a = ResBlock(base_ch * 2, base_ch * 4, emb_ch, dropout)
        self.mid_attn = AttentionBlock(base_ch * 4, num_heads=4)
        self.mid_b = ResBlock(base_ch * 4, base_ch * 4, emb_ch, dropout)

        # Decoder Level 1: 18 x 40 (ch = 128)
        self.up1_a = ResBlock(base_ch * 4 + base_ch * 2, base_ch * 2, emb_ch, dropout)
        self.up1_b = ResBlock(base_ch * 2 + base_ch * 2, base_ch * 2, emb_ch, dropout)

        # Decoder Level 0: 36 x 80 (ch = 64)
        self.up0_a = ResBlock(base_ch * 2 + base_ch, base_ch, emb_ch, dropout)
        self.up0_b = ResBlock(base_ch + base_ch, base_ch, emb_ch, dropout)

        self.out_norm = nn.GroupNorm(32, base_ch)
        self.out_conv = nn.Conv2d(base_ch, out_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.base_ch))

        # Encoder
        h0 = self.in_conv(x)
        s0_a = self.down0_a(h0, emb)
        s0_b = self.down0_b(s0_a, emb)
        p0 = self.pool0(s0_b)

        s1_a = self.down1_a(p0, emb)
        s1_b = self.down1_b(s1_a, emb)
        p1 = self.pool1(s1_b)

        # Bottleneck
        m = self.mid_a(p1, emb)
        m = self.mid_attn(m)
        m = self.mid_b(m, emb)

        # Decoder with multi-scale skip connections
        u1 = F.interpolate(m, size=s1_b.shape[-2:], mode="nearest")
        u1 = self.up1_a(torch.cat([u1, s1_b], dim=1), emb)
        u1 = self.up1_b(torch.cat([u1, s1_a], dim=1), emb)

        u0 = F.interpolate(u1, size=s0_b.shape[-2:], mode="nearest")
        u0 = self.up0_a(torch.cat([u0, s0_b], dim=1), emb)
        u0 = self.up0_b(torch.cat([u0, s0_a], dim=1), emb)

        return self.out_conv(F.silu(self.out_norm(u0)))
