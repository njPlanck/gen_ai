# Vascular Image Generation

This project explores generative models for synthetic vascular and biometric
images. It currently includes a latent diffusion pipeline for generating
finger-vein samples and evaluating whether those samples are suitable for
biometric applications.

## Project layout

```text
gen_ai/
|-- latent_diffusion/
|   |-- README.md
|   `-- src_code/
|       |-- vae_block.py       # Convolutional VAE
|       |-- unet.py           # Latent diffusion UNet
|       |-- train_vae.py      # VAE training
|       |-- train_unet.py     # Latent diffusion training
|       |-- generate.py       # Export synthetic PNG images
|       `-- compare.py        # FID, KID, precision, recall, and 1-NN evaluation
|-- transformer/             # Reserved for future experiments
`-- requirements.txt
```

## Latent diffusion pipeline

The current pipeline has two stages:

1. **VAE training** encodes grayscale images into a latent representation and
   reconstructs them.
2. **Diffusion training** trains a conditional-free UNet to denoise those
   latent representations using a cosine noise schedule and v-prediction.

The UNet is then used with a DDIM sampler to generate synthetic latent samples,
which are decoded back into finger-vein images.

## Requirements

- Python 3
- PyTorch and TorchVision
- Pillow
- NumPy
- SciPy
- `pytorch-msssim`

Install the declared dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

The diffusion and evaluation scripts use CUDA automatically when available and
fall back to CPU otherwise.

## Dataset setup

The scripts currently expect the SCUT finger-vein dataset at:

```text
../../../pad_dataset/scut/spoofed
```

When run from `latent_diffusion/src_code`, this resolves to
`pad_dataset/scut/spoofed` outside the project directory.

Update `root_dir` in [train_vae.py](/home/stud/cnjoku/cn_projects/gen_ai/latent_diffusion/src_code/train_vae.py),
[train_unet.py](/home/stud/cnjoku/cn_projects/gen_ai/latent_diffusion/src_code/train_unet.py),
and [compare.py](/home/stud/cnjoku/cn_projects/gen_ai/latent_diffusion/src_code/compare.py)
if your dataset is stored elsewhere. Images in subdirectories are discovered
recursively; supported formats are JPG, JPEG, PNG, BMP, and WebP.

## Usage

Run the scripts from `latent_diffusion/src_code` because they use relative
paths for checkpoints and dataset locations.

### 1. Train the VAE

```bash
cd latent_diffusion/src_code
python train_vae.py
```

This script uses a 90/10 train-validation split, saves the best VAE to
`checkpoints/best_vae.pth`, and periodically writes reconstructions to
`reconstructions/`.

### 2. Train the latent diffusion UNet

```bash
python train_unet.py
```

The script requires `checkpoints/best_vae.pth`, caches normalized latent values,
and saves the best diffusion checkpoint to
`checkpoints/best_diffusion_unet.pth`. Generated sample grids are written to
`diffusion_samples/` every 25 epochs.

### 3. Export synthetic images

[generate.py](/home/stud/cnjoku/cn_projects/gen_ai/latent_diffusion/src_code/generate.py)
exports synthetic images as individual PNG files. Its default output directory
is:

```text
../../../pad_dataset/scut/synthetic_spoofed
```

Export the default 396-image dataset with:

```bash
python generate.py
```

### 4. Evaluate the generated samples

The evaluation sweep compares real and synthetic images across DDIM sampling
settings and reports:

- Fréchet Inception Distance (FID)
- Kernel Inception Distance (KID)
- Precision
- Recall
- 1-nearest-neighbor similarity

Run the distribution and diversity evaluation:

```bash
python compare.py
```

## Generated outputs

Training and sampling create large or derived artifacts that are ignored by Git:

```text
checkpoints/best_vae.pth
checkpoints/best_diffusion_unet.pth
reconstructions/
diffusion_samples/
*.png
```
