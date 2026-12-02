import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int, max_groups: int = 32) -> int:
    """Pick the largest valid GroupNorm group count <= max_groups that divides channels."""
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


def timestep_embedding(
    timesteps: torch.Tensor,
    dim: int,
    max_period: int = 10000,
) -> torch.Tensor:
    """Create sinusoidal timestep embeddings of shape (B, dim)."""
    if timesteps.ndim != 1:
        timesteps = timesteps.view(-1)

    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    args = timesteps[:, None].to(torch.float32) * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResBlock(nn.Module):
    """Residual block with timestep conditioning and zero-initialized output branch."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_ch: int,
        dropout: float = 0.1,
        max_groups: int = 32,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch, max_groups), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_ch, out_ch),
        )

        self.norm2 = nn.GroupNorm(_num_groups(out_ch, max_groups), out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(emb)[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class UNet(nn.Module):
    """
    UNet for latent diffusion using skip connections at every scale
    (e.g., 4 x 36 x 80 -> 18 x 40 -> 9 x 20 bottleneck).
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 4, base_ch: int = 64, channel_mults: tuple[int, int] = (1, 2), bottleneck_mult: int = 4, dropout: float = 0.1,):
        super().__init__()
        if len(channel_mults) != 2:
            raise ValueError("This 2-stage SkipLatentUNet expects a 2-tuple for channel_mults.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_ch = base_ch
        emb_ch = base_ch * 4

        ch0 = base_ch * channel_mults[0]
        ch1 = base_ch * channel_mults[1]
        ch_mid = base_ch * bottleneck_mult

        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, emb_ch),
            nn.SiLU(),
            nn.Linear(emb_ch, emb_ch),
        )

        # Level 0 (e.g., 36 x 80)
        self.in_conv = nn.Conv2d(in_channels, ch0, kernel_size=3, padding=1)
        self.down0_a = ResBlock(ch0, ch0, emb_ch, dropout=dropout)
        self.down0_b = ResBlock(ch0, ch0, emb_ch, dropout=dropout)
        self.pool0 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Level 1 (e.g., 18 x 40)
        self.down1_a = ResBlock(ch0, ch1, emb_ch, dropout=dropout)
        self.down1_b = ResBlock(ch1, ch1, emb_ch, dropout=dropout)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Bottleneck without attention (e.g., 9 x 20)
        self.mid_a = ResBlock(ch1, ch_mid, emb_ch, dropout=dropout)
        self.mid_b = ResBlock(ch_mid, ch_mid, emb_ch, dropout=dropout)

        # Decoder Level 1 with skip connections from Level 1 encoder
        self.up1_a = ResBlock(ch_mid + ch1, ch1, emb_ch, dropout=dropout)
        self.up1_b = ResBlock(ch1 + ch1, ch1, emb_ch, dropout=dropout)

        # Decoder Level 0 with skip connections from Level 0 encoder
        self.up0_a = ResBlock(ch1 + ch0, ch0, emb_ch, dropout=dropout)
        self.up0_b = ResBlock(ch0 + ch0, ch0, emb_ch, dropout=dropout)

        self.out_norm = nn.GroupNorm(_num_groups(ch0), ch0)
        self.out_conv = nn.Conv2d(ch0, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = timestep_embedding(timesteps, self.base_ch)
        emb = self.time_mlp(t_emb)

        # Encoder
        h0 = self.in_conv(x)
        s0_a = self.down0_a(h0, emb)
        s0_b = self.down0_b(s0_a, emb)
        p0 = self.pool0(s0_b)

        s1_a = self.down1_a(p0, emb)
        s1_b = self.down1_b(s1_a, emb)
        p1 = self.pool1(s1_b)

        # Bottleneck (pure residual blocks)
        m = self.mid_a(p1, emb)
        m = self.mid_b(m, emb)

        # Decoder with multi-scale skip connections
        u1 = F.interpolate(m, size=s1_b.shape[-2:], mode="nearest")
        u1 = self.up1_a(torch.cat([u1, s1_b], dim=1), emb)
        u1 = self.up1_b(torch.cat([u1, s1_a], dim=1), emb)

        u0 = F.interpolate(u1, size=s0_b.shape[-2:], mode="nearest")
        u0 = self.up0_a(torch.cat([u0, s0_b], dim=1), emb)
        u0 = self.up0_b(torch.cat([u0, s0_a], dim=1), emb)

        return self.out_conv(F.silu(self.out_norm(u0)))