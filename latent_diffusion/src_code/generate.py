import os
import torch
from torchvision.utils import save_image
from vae_block import VAE
from unet import UNet
from train_unet import CosineSchedule


@torch.no_grad()
def export_synthetic_dataset(
    total_images: int = 1000,
    batch_size: int = 32,
    ddim_steps: int = 100,
    eta: float = 0.15,
    clamp_range: float = None,
    out_dir: str = "../../../pad_dataset/scut/synthetic_spoofed",
):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = VAE(in_channels=1, latent_channels=4).to(device)
    vae.load_state_dict(torch.load("checkpoints/best_vae.pth", map_location=device))
    vae.eval()

    ckpt = torch.load("checkpoints/best_diffusion_unet.pth", map_location=device)
    unet = UNet(in_channels=4, out_channels=4, base_ch=48, channel_mults=(1, 2), bottleneck_mult=2, dropout=0.2).to(device)
    state_key = "ema_unet" if "ema_unet" in ckpt else "model_state_dict"
    unet.load_state_dict(ckpt[state_key])
    unet.eval()

    latent_mean = ckpt["latent_mean"].to(device)
    latent_std = ckpt["latent_std"].to(device)
    target_size = ckpt.get("target_size", None)

    schedule = CosineSchedule(timesteps=1000, device=device)
    step_indices = torch.flip(torch.linspace(0, 999, ddim_steps, device=device).long(), dims=(0,))

    saved = 0
    while saved < total_images:
        cur_bs = min(batch_size, total_images - saved)
        z = torch.randn((cur_bs, 4, 36, 80), device=device)

        for idx in range(len(step_indices)):
            t_cur = step_indices[idx]
            t = torch.full((cur_bs,), t_cur, device=device, dtype=torch.long)
            pred_v = unet(z, t)

            pred_z0, pred_noise = schedule.predict_start_and_noise_from_v(z, t, pred_v)
            pred_z0 = torch.clamp(pred_z0, -clamp_range, clamp_range)

            alpha_cur = schedule.alphas_cumprod[t_cur]
            alpha_prev = (
                schedule.alphas_cumprod[step_indices[idx + 1]]
                if idx + 1 < len(step_indices)
                else torch.tensor(1.0, device=device)
            )

            if idx + 1 < len(step_indices) and eta > 0.0:
                sigma = eta * torch.sqrt((1.0 - alpha_prev) / (1.0 - alpha_cur)) * torch.sqrt(1.0 - alpha_cur / alpha_prev)
                dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)) * pred_noise
                z = torch.sqrt(alpha_prev) * pred_z0 + dir_xt + sigma * torch.randn_like(z)
            else:
                z = torch.sqrt(alpha_prev) * pred_z0 + torch.sqrt(1.0 - alpha_prev) * pred_noise

        z_unnorm = (z * latent_std) + latent_mean
        imgs = vae.decode(z_unnorm, target_size) if target_size is not None else vae.decode(z_unnorm)

        for i in range(cur_bs):
            save_image(imgs[i].cpu(), os.path.join(out_dir, f"syn_spoof_{saved + i:05d}.png"), normalize=True, value_range=(-1, 1))

        saved += cur_bs
        print(f"Exported {saved}/{total_images} synthetic spoof images...", flush=True)


if __name__ == "__main__":
    export_synthetic_dataset(total_images=396)
