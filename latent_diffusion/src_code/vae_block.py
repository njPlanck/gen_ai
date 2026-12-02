import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


class VAE(nn.Module):
    def __init__(self, in_channels: int = 1, latent_channels: int = 8):
        super().__init__()
        self.latent_channels = latent_channels

        # 3 downsampling stages -> 8x spatial compression (H/8, W/8)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2),
        )

        # Bottleneck projections (128 channels from enc3)
        self.conv_mu = nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)
        self.conv_logvar = nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)

        self.decoder_input = nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1)

        # 3 upsampling stages -> matches H/4, H/2, H
        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1),
            nn.Tanh(),  # Use nn.Sigmoid() instead if your input images are in [0, 1]
        )

    def encode(self, x: torch.Tensor):
        h1 = self.enc1(x)   # H/2, W/2
        h2 = self.enc2(h1)  # H/4, W/4
        h3 = self.enc3(h2)  # H/8, W/8
        sizes = (h2.shape[-2:], h1.shape[-2:], x.shape[-2:])
        return self.conv_mu(h3), self.conv_logvar(h3), sizes

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor, sizes) -> torch.Tensor:
        s_h2, s_h1, s_x = sizes
        h = self.decoder_input(z)
        h = self.dec1(F.interpolate(h, size=s_h2, mode="bilinear", align_corners=False))
        h = self.dec2(F.interpolate(h, size=s_h1, mode="bilinear", align_corners=False))
        return self.dec3(F.interpolate(h, size=s_x, mode="bilinear", align_corners=False))

    def forward(self, x: torch.Tensor):
        mu, logvar, sizes = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, sizes)
        return recon_x, mu, logvar


def fft_loss_fn(recon_x: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Preserves high-frequency micro-textures via 2D FFT magnitude loss."""
    fft_recon = torch.fft.rfft2(recon_x, norm="ortho")
    fft_x = torch.fft.rfft2(x, norm="ortho")
    return F.l1_loss(torch.abs(fft_recon), torch.abs(fft_x))


def conv_vae_loss_function(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.01,
    alpha: float = 0.6,
    fft_weight: float = 0.1,
    data_range: float = 2.0,
):
    batch_size = x.size(0)
    num_pixels = x[0].numel()

    l1_loss = F.l1_loss(recon_x, x, reduction="mean")
    ssim_val = ssim(recon_x, x, data_range=data_range, size_average=True)
    ssim_loss = 1.0 - ssim_val
    freq_loss = fft_loss_fn(recon_x, x)

    recon_loss = ((1.0 - alpha) * l1_loss + alpha * ssim_loss + fft_weight * freq_loss) * num_pixels
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size

    total_loss = recon_loss + (beta * kl_loss)
    return total_loss, recon_loss, kl_loss
