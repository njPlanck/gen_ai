import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.utils import save_image

from vae_block import VAE
from unet import UNet
from train_vae import ImageDataset
from train_unet import CosineSchedule


@torch.no_grad()
def generate_synthetic_batch(
    vae, unet, schedule, latent_mean, latent_std, target_size,
    num_images=395, batch_size=32, ddim_steps=100, eta=0.0, clamp_range=5.0, device="cuda"
):
    step_indices = torch.flip(torch.linspace(0, 999, ddim_steps, device=device).long(), dims=(0,))
    all_imgs, all_z = [], []

    for start in range(0, num_images, batch_size):
        cur_bs = min(batch_size, num_images - start)
        z = torch.randn((cur_bs, 4, 36, 80), device=device)

        for idx in range(len(step_indices)):
            t_cur = step_indices[idx]
            t = torch.full((cur_bs,), t_cur, device=device, dtype=torch.long)
            pred_v = unet(z, t)
            pred_z0, pred_noise = schedule.predict_start_and_noise_from_v(z, t, pred_v)
            if clamp_range is not None:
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

        all_z.append(z.cpu())
        z_unnorm = (z * latent_std) + latent_mean
        imgs = vae.decode(z_unnorm, target_size) if target_size is not None else vae.decode(z_unnorm)
        all_imgs.append(imgs.cpu())

    return torch.cat(all_imgs, dim=0), torch.cat(all_z, dim=0)


def compute_fid(real_feats: torch.Tensor, fake_feats: torch.Tensor) -> float:
    mu1, sigma1 = real_feats.numpy().mean(axis=0), np.cov(real_feats.numpy(), rowvar=False)
    mu2, sigma2 = fake_feats.numpy().mean(axis=0), np.cov(fake_feats.numpy(), rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))



def compute_kid(real_feats: torch.Tensor, fake_feats: torch.Tensor, subset_size: int = 100, n_subsets: int = 50):
    X = real_feats.numpy()
    Y = fake_feats.numpy()
    d = X.shape[1]
    rng = np.random.default_rng(42)
    scores = []

    for _ in range(n_subsets):
        x = X[rng.choice(len(X), subset_size, replace=False)]
        y = Y[rng.choice(len(Y), subset_size, replace=False)]
        k_xx = ((x @ x.T) / d + 1.0) ** 3
        k_yy = ((y @ y.T) / d + 1.0) ** 3
        k_xy = ((x @ y.T) / d + 1.0) ** 3
        m = subset_size
        mmd2 = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1)) + (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1)) - 2.0 * k_xy.mean()
        scores.append(mmd2)

    return float(np.mean(scores)), float(np.std(scores))


@torch.no_grad()
def compute_precision_recall(real_feats: torch.Tensor, fake_feats: torch.Tensor, k: int = 5):
    real_dist = torch.cdist(real_feats, real_feats)
    real_radii = torch.kthvalue(real_dist, k + 1, dim=1).values

    fake_dist = torch.cdist(fake_feats, fake_feats)
    fake_radii = torch.kthvalue(fake_dist, k + 1, dim=1).values

    cross_dist = torch.cdist(real_feats, fake_feats)
    precision = torch.le(cross_dist, real_radii[:, None]).any(dim=0).float().mean().item()
    recall = torch.le(cross_dist, fake_radii[None, :]).any(dim=1).float().mean().item()
    return precision, recall


@torch.no_grad()
def main():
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

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = ImageDataset(root_dir="../../../pad_dataset/scut/spoofed", transform=transform)
    perm = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42)).tolist()
    train_subset = Subset(dataset, perm[:int(0.9 * len(dataset))])

    real_imgs = torch.cat([batch for batch, _ in DataLoader(dataset, batch_size=32)], dim=0)
    train_imgs = torch.cat([batch for batch, _ in DataLoader(train_subset, batch_size=32)], dim=0)

    inc = inception_v3(weights=Inception_V3_Weights.DEFAULT).to(device)
    inc.fc = torch.nn.Identity()
    inc.eval()

    def extract_feats(imgs_tensor):
        feats = []
        for i in range(0, len(imgs_tensor), 32):
            b = ((imgs_tensor[i:i+32].clamp(-1.0, 1.0) + 1.0) * 0.5).repeat(1, 3, 1, 1).to(device)
            b = F.interpolate(b, size=(299, 299), mode="bilinear", align_corners=False)
            b = transforms.functional.normalize(b, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            feats.append(inc(b).cpu())
        return torch.cat(feats, dim=0)

    real_feats = extract_feats(real_imgs)

    train_mus = []
    for i in range(0, len(train_imgs), 32):
        enc = vae.encode(train_imgs[i:i+32].to(device))
        train_mus.append(enc[0].cpu())
    train_z_norm = (torch.cat(train_mus, dim=0) - latent_mean.cpu()) / latent_std.cpu()
    train_flat = F.normalize(train_z_norm.flatten(1), dim=1)

    num_eval = len(dataset)
    print(f"Running eta & clamp_range sweep ({num_eval} Real vs {num_eval} Synthetic)...\n", flush=True)

    for eta in [0.0, 0.15, 0.25, 0.35]:
        for clamp in [3.0, 5.0, None]:
            fake_imgs, fake_z = generate_synthetic_batch(
                vae, unet, schedule, latent_mean, latent_std, target_size,
                num_images=num_eval, batch_size=32, ddim_steps=100,
                eta=eta, clamp_range=clamp, device=device
            )
            fake_feats = extract_feats(fake_imgs)

            fid_score = compute_fid(real_feats, fake_feats)
            kid_mean, _ = compute_kid(real_feats, fake_feats, subset_size=100, n_subsets=50)
            prec, rec = compute_precision_recall(real_feats, fake_feats, k=5)

            gen_flat = F.normalize(fake_z.flatten(1), dim=1)
            nn_mean = (gen_flat @ train_flat.T).max(dim=1).values.mean().item()

            save_image(fake_imgs[:16], f"preview_eta{eta}_clamp{clamp}.png", nrow=4, normalize=True, value_range=(-1, 1))

            print(
                f"eta={eta:.2f} | clamp={str(clamp):<4} -> "
                f"FID: {fid_score:6.2f} | KID: {kid_mean:.5f} | "
                f"Prec: {prec:.4f} | Rec: {rec:.4f} | 1-NN: {nn_mean:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
