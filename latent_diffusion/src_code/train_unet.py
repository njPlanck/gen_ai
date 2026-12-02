import math
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
from torchvision.utils import save_image

from vae_block import VAE
from unet import UNet
from train_vae import ImageDataset


class LinearSchedule:
    """Linear beta noise schedule with v-prediction helpers."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: torch.device | str = "cpu",
    ):
        self.timesteps = timesteps
        self.device = torch.device(device)

        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        self.sqrt_ac = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_ac = torch.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sa = self.sqrt_ac[t].view(-1, 1, 1, 1)
        sb = self.sqrt_one_minus_ac[t].view(-1, 1, 1, 1)
        return sa * x_start + sb * noise, noise

    def get_v(self, x_start: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sa = self.sqrt_ac[t].view(-1, 1, 1, 1)
        sb = self.sqrt_one_minus_ac[t].view(-1, 1, 1, 1)
        return sa * noise - sb * x_start

    def predict_start_and_noise_from_v(self, z_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor):
        sa = self.sqrt_ac[t].view(-1, 1, 1, 1)
        sb = self.sqrt_one_minus_ac[t].view(-1, 1, 1, 1)
        x_start = sa * z_t - sb * v
        noise = sb * z_t + sa * v
        return x_start, noise


@torch.no_grad()
def precompute_latent_dataset(vae, dataset, batch_size, device, augment_hflip=False):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mus, logvars = [], []
    default_target_size = None

    for imgs, _ in loader:
        imgs = imgs.to(device)
        encoded = vae.encode(imgs)
        if len(encoded) == 3:
            mu, logvar, batch_sizes = encoded
            if default_target_size is None and batch_sizes is not None:
                if isinstance(batch_sizes, (list, tuple)) and len(batch_sizes) > 0:
                    first = batch_sizes[0]
                    if isinstance(first, (list, tuple)) and len(first) == 2:
                        default_target_size = tuple(first)
                    elif len(batch_sizes) == 2 and all(isinstance(v, int) for v in batch_sizes):
                        default_target_size = tuple(batch_sizes)
        else:
            mu, logvar = encoded

        mus.append(mu.cpu())
        if logvar is not None:
            logvars.append(logvar.cpu())

        if augment_hflip:
            imgs_f = torch.flip(imgs, dims=(3,))
            encoded_f = vae.encode(imgs_f)
            mu_f, logvar_f = encoded_f[0], encoded_f[1]
            mus.append(mu_f.cpu())
            if logvar_f is not None:
                logvars.append(logvar_f.cpu())

    all_mu = torch.cat(mus, dim=0)
    all_logvar = torch.cat(logvars, dim=0) if logvars else torch.zeros_like(all_mu)
    return all_mu, all_logvar, (len(logvars) > 0), default_target_size


def sample_normalized_latents(mu, logvar, has_logvar, latent_mean, latent_std):
    if has_logvar:
        std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        z = mu + std * torch.randn_like(mu)
    else:
        z = mu
    return (z - latent_mean) / latent_std


def train_epoch(
    loader, unet, optimizer, scaler, schedule,
    latent_mean, latent_std, has_logvar, device
):
    unet.train()
    total_loss = 0.0
    use_amp = device.type == "cuda"

    for mu, logvar in loader:
        mu = mu.to(device, non_blocking=True)
        logvar = logvar.to(device, non_blocking=True)

        z_0 = sample_normalized_latents(mu, logvar, has_logvar, latent_mean, latent_std)
        bs = z_0.shape[0]
        t = torch.randint(0, schedule.timesteps, (bs,), device=device, dtype=torch.long)

        z_noisy, noise = schedule.q_sample(z_0, t)
        target_v = schedule.get_v(z_0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_v = unet(z_noisy, t)
            loss = F.mse_loss(pred_v, target_v)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * bs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate_epoch(loader, unet, schedule, latent_mean, latent_std, has_logvar, device):
    unet.eval()
    total_loss = 0.0
    use_amp = device.type == "cuda"

    for mu, logvar in loader:
        mu = mu.to(device, non_blocking=True)
        logvar = logvar.to(device, non_blocking=True)

        z_0 = sample_normalized_latents(mu, logvar, has_logvar, latent_mean, latent_std)
        bs = z_0.shape[0]
        t = torch.randint(0, schedule.timesteps, (bs,), device=device, dtype=torch.long)

        z_noisy, noise = schedule.q_sample(z_0, t)
        target_v = schedule.get_v(z_0, noise, t)

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_v = unet(z_noisy, t)
            loss = F.mse_loss(pred_v, target_v)

        total_loss += loss.item() * bs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def generate_and_save_samples(
    unet,
    vae,
    schedule,
    epoch,
    device,
    latent_mean,
    latent_std,
    latent_channels,
    latent_hw,
    target_size=None,
    num_samples=4,
    ddim_steps=100,
    clamp_range: float | None = 6.0,
):
    unet.eval()
    vae.eval()
    os.makedirs("diffusion_samples", exist_ok=True)

    step_indices = torch.linspace(0, schedule.timesteps - 1, ddim_steps, device=device).long()
    step_indices = torch.flip(step_indices, dims=(0,))

    z = torch.randn((num_samples, latent_channels, *latent_hw), device=device)

    for idx in range(len(step_indices)):
        t_cur = step_indices[idx]
        t = torch.full((num_samples,), t_cur, device=device, dtype=torch.long)
        pred_v = unet(z, t)

        pred_z0, pred_noise = schedule.predict_start_and_noise_from_v(z, t, pred_v)
        if clamp_range is not None:
            pred_z0 = torch.clamp(pred_z0, -clamp_range, clamp_range)

        alpha_prev = (
            schedule.alphas_cumprod[step_indices[idx + 1]]
            if idx + 1 < len(step_indices)
            else torch.tensor(1.0, device=device)
        )
        z = torch.sqrt(alpha_prev) * pred_z0 + torch.sqrt(1.0 - alpha_prev) * pred_noise

    z_unnorm = (z * latent_std) + latent_mean
    if target_size is not None:
        batch_target_sizes = [target_size for _ in range(num_samples)]
        synthetic_images = vae.decode(z_unnorm, batch_target_sizes)
    else:
        synthetic_images = vae.decode(z_unnorm)

    save_path = f"diffusion_samples/sample_epoch_{epoch + 1}.png"
    save_image(synthetic_images.cpu(), save_path, nrow=2, normalize=True, value_range=(-1, 1))
    print(f" -> Saved generated sample grid to {save_path}", flush=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    BATCH_SIZE = 32
    EPOCHS = 1200
    LR = 3e-4
    LATENT_CHANNELS = 4
    DDIM_STEPS = 100
    SAMPLE_EVERY = 25
    VAL_EVERY = 25

    os.makedirs("checkpoints", exist_ok=True)

    vae = VAE(in_channels=1, latent_channels=LATENT_CHANNELS).to(device)
    vae.load_state_dict(torch.load("checkpoints/best_vae.pth", map_location=device))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = ImageDataset(root_dir="../../pad_dataset/scut/spoofed", transform=transform)
    total_len = len(dataset)
    train_size = int(0.9 * total_len)

    perm = torch.randperm(total_len, generator=torch.Generator().manual_seed(42)).tolist()
    train_subset = Subset(dataset, perm[:train_size])
    val_subset = Subset(dataset, perm[train_size:])

    train_mu, train_logvar, has_logvar, target_size = precompute_latent_dataset(
        vae, train_subset, batch_size=32, device=device, augment_hflip=True
    )
    val_mu, val_logvar, _, _ = precompute_latent_dataset(
        vae, val_subset, batch_size=32, device=device, augment_hflip=False
    )

    init_z = sample_normalized_latents(train_mu, train_logvar, has_logvar, 0.0, 1.0)
    latent_mean = init_z.mean(dim=(0, 2, 3), keepdim=True).to(device)
    latent_std = (init_z.std(dim=(0, 2, 3), keepdim=True) + 1e-6).to(device)
    latent_hw = tuple(train_mu.shape[-2:])

    train_loader = DataLoader(TensorDataset(train_mu, train_logvar), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_mu, val_logvar), batch_size=BATCH_SIZE, shuffle=False)

    print(
        f"Cached {train_mu.shape[0]} train latents & {val_mu.shape[0]} val latents | "
        f"Shape: {latent_hw} | std range: [{latent_std.min().item():.4f}, {latent_std.max().item():.4f}]",
        flush=True,
    )

    unet = SkipLatentUNet(
        in_channels=LATENT_CHANNELS,
        out_channels=LATENT_CHANNELS,
        base_ch=64,
        dropout=0.1,
    ).to(device)
    schedule = LinearSchedule(timesteps=1000, beta_start=1e-4, beta_end=2e-2, device=device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss = train_epoch(
            train_loader, unet, optimizer, scaler, schedule,
            latent_mean, latent_std, has_logvar, device
        )
        scheduler.step()

        if (epoch + 1) % VAL_EVERY == 0 or epoch == 0:
            val_loss = validate_epoch(
                val_loader, unet, schedule,
                latent_mean, latent_std, has_logvar, device
            )
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}",
                flush=True,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "model_state_dict": unet.state_dict(),
                    "latent_mean": latent_mean.cpu(),
                    "latent_std": latent_std.cpu(),
                    "target_size": target_size,
                }, "checkpoints/best_diffusion_unet.pth")

        if (epoch + 1) % SAMPLE_EVERY == 0 or epoch == 0:
            generate_and_save_samples(
                unet,
                vae,
                schedule,
                epoch,
                device,
                latent_mean,
                latent_std,
                LATENT_CHANNELS,
                latent_hw,
                target_size=target_size,
                num_samples=4,
                ddim_steps=DDIM_STEPS,
                clamp_range=6.0,
            )