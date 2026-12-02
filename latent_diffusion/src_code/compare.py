import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.utils import save_image

from vae_block import VAE
from unet import UNet
from train_vae import ImageDataset
from train_unet import LinearSchedule  


@torch.no_grad()
def compare_vae_vs_unet(
    vae,
    unet,
    schedule,
    imgs,
    latent_mean,
    latent_std,
    target_size=None,
    t_start: int = 400,
    ddim_steps: int = 50,
    clamp_range: float | None = 6.0,
):
    vae.eval()
    unet.eval()
    device = imgs.device
    bs = imgs.shape[0]

    # 1. Encode original image -> deterministic mu
    encoded = vae.encode(imgs)
    mu = encoded[0]
    batch_target_size = encoded[2] if len(encoded) == 3 else target_size

    # 2. Pure VAE roundtrip reconstruction
    vae_recon = (
        vae.decode(mu, batch_target_size)
        if batch_target_size is not None
        else vae.decode(mu)
    )

    # 3. Normalize latent, noise up to t_start, and DDIM-denoise back to 0
    z_0 = (mu - latent_mean) / latent_std
    t_init = torch.full((bs,), t_start, device=device, dtype=torch.long)
    z, _ = schedule.q_sample(z_0, t_init)

    step_indices = torch.linspace(0, t_start, ddim_steps, device=device).long()
    step_indices = torch.flip(step_indices, dims=(0,))

    for idx in range(len(step_indices)):
        t_cur = step_indices[idx]
        t = torch.full((bs,), t_cur, device=device, dtype=torch.long)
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
    unet_recon = (
        vae.decode(z_unnorm, batch_target_size)
        if batch_target_size is not None
        else vae.decode(z_unnorm)
    )

    # Stack rows: [Original; VAE Recon; UNet Recon]
    grid = torch.cat([imgs, vae_recon, unet_recon], dim=0)
    save_image(grid.cpu(), f"vae_vs_unet_t{t_start}.png", nrow=bs, normalize=True, value_range=(-1, 1))
    print(f"Saved comparison grid to vae_vs_unet_t{t_start}.png")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = VAE(in_channels=1, latent_channels=4).to(device)
    vae.load_state_dict(torch.load("checkpoints/best_vae.pth", map_location=device))

    ckpt = torch.load("checkpoints/best_diffusion_unet.pth", map_location=device)
    unet = UNet(in_channels=4, out_channels=4, base_ch=64, dropout=0.1).to(device)
    unet.load_state_dict(ckpt["model_state_dict"])

    latent_mean = ckpt["latent_mean"].to(device)
    latent_std = ckpt["latent_std"].to(device)
    target_size = ckpt.get("target_size", None)

    schedule = LinearSchedule(timesteps=1000, device=device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = ImageDataset(root_dir="../../../pad_dataset/scut/spoofed", transform=transform)
    perm = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42)).tolist()
    val_subset = Subset(dataset, perm[int(0.9 * len(dataset)):])

    imgs, _ = next(iter(DataLoader(val_subset, batch_size=4, shuffle=False)))
    imgs = imgs.to(device)

    # Test at moderate noise (t=300) and heavy noise (t=600)
    compare_vae_vs_unet(vae, unet, schedule, imgs, latent_mean, latent_std, target_size, t_start=300)
    compare_vae_vs_unet(vae, unet, schedule, imgs, latent_mean, latent_std, target_size, t_start=600)
