import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from vae_block import VAE, conv_vae_loss_function

class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        
        # Supported image extensions
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        
        # Recursively walk through all subfolders to find images
        for root, _, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    full_path = os.path.join(root, file)
                    self.image_paths.append(full_path)
                    
        print(f"Found {len(self.image_paths)} images across subfolders in {root_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("L")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Fallback to a blank image if one is corrupted
            image = Image.new("L", (256, 256))
            
        if self.transform:
            image = self.transform(image)
            
        return image, 0 # Returns image and a dummy label (0) to match dataloader expectations
    

def train_vae():
    #  Configurations
    BATCH_SIZE = 10
    EPOCHS = 150
    LEARNING_RATE = 1e-3
    PATIENCE = 10  
    IN_CHANNELS = 1
    LATENT_CHANNELS = 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create directory to save reconstruction checkpoints
    os.makedirs("reconstructions", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # Dataset & Dataloaders
    transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

    dataset = ImageDataset(root_dir="../../pad_dataset/scut/spoofed", transform=transform)
    
    # Split into train (90%) and validation (10%) for early stopping
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    
    # Model & Optimizer
    model = VAE(in_channels=IN_CHANNELS, latent_channels=LATENT_CHANNELS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=4
)
    
    # Grab a fixed batch from validation set for consistent reconstruction tracking over time
    fixed_val_batch, _ = next(iter(val_loader))
    fixed_val_batch = fixed_val_batch[:4].to(device) # Keep first 16 images

    # Training Loop Variables 
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print("Starting VAE Training...")
    for epoch in range(1, EPOCHS + 1):
        # Training Phase 
        model.train()
        train_total_accum = 0.0
        train_recon_accum = 0.0
        train_kl_accum = 0.0
        
        for batch_images, _ in train_loader:
            batch_images = batch_images.to(device)
            bs = batch_images.size(0)
            
            optimizer.zero_grad()
            recon_images, mu, logvar = model(batch_images)
            loss, recon_loss, kl_loss = conv_vae_loss_function(recon_images, batch_images, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            # Weight by batch size (bs) so partial final batches average accurately
            train_total_accum += loss.item() * bs
            train_recon_accum += recon_loss.item() * bs
            train_kl_accum += kl_loss.item() * bs
            
        n_train = len(train_loader.dataset)
        avg_train_loss = train_total_accum / n_train
        avg_train_recon = train_recon_accum / n_train
        avg_train_kl = train_kl_accum / n_train

        # Validation Phase 
        model.eval()
        val_total_accum = 0.0
        val_recon_accum = 0.0
        val_kl_accum = 0.0
        
        with torch.no_grad():
            for batch_images, _ in val_loader:
                batch_images = batch_images.to(device)
                bs = batch_images.size(0)
                
                recon_images, mu, logvar = model(batch_images)
                loss, recon_loss, kl_loss = conv_vae_loss_function(recon_images, batch_images, mu, logvar)
                
                val_total_accum += loss.item() * bs
                val_recon_accum += recon_loss.item() * bs
                val_kl_accum += kl_loss.item() * bs
                
        n_val = len(val_loader.dataset)
        avg_val_loss = val_total_accum / n_val
        scheduler.step(avg_val_loss)
        avg_val_recon = val_recon_accum / n_val
        avg_val_kl = val_kl_accum / n_val
        
        print(
            f"Epoch [{epoch}/{EPOCHS}] | "
            f"Train: {avg_train_loss:.2f} (Recon: {avg_train_recon:.2f}, KL: {avg_train_kl:.2f}) | "
            f"Val: {avg_val_loss:.2f} (Recon: {avg_val_recon:.2f}, KL: {avg_val_kl:.2f})"
        )


        # Reconstruct & Save every 5 epochs 
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.inference_mode():
                recon_fixed, _, _ = model(fixed_val_batch)
                # Top row: 3 originals | Bottom row: 3 reconstructions
                comparison = torch.cat([fixed_val_batch, recon_fixed], dim=0)
                save_image(
                    comparison.cpu(),
                    f"reconstructions/reconstruction_epoch_{epoch}.png",
                    nrow=4,
                    normalize=True,
                    value_range=(-1, 1),
                )
            print(f"Saved reconstruction image for epoch {epoch}")

        # Early Stopping & Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            # Save best model checkpoint
            torch.save(model.state_dict(), "checkpoints/best_vae.pth")
        else:
            epochs_no_improve += 1
            print(f"No validation improvement for {epochs_no_improve} epoch(s).")
            
            if epochs_no_improve >= PATIENCE:
                print(f"\nEarly stopping triggered! Training halted at epoch {epoch}.")
                print(f"Best Validation Loss achieved: {best_val_loss:.4f}")
                break

    print("Training complete! Best model saved to checkpoints/best_vae.pth")

if __name__ == "__main__":
    train_vae()