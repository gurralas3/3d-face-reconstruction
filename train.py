"""
Training script for the face reconstruction autoencoder.
Trains a convolutional encoder-decoder to learn compact face representations
used for 3D reconstruction and texture generation.
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path


# ── Dataset ────────────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    def __init__(self, root: str, img_size: int = 128):
        self.paths = list(Path(root).glob("**/*.jpg")) + list(Path(root).glob("**/*.png"))
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


# ── Model ──────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FaceAutoencoder(nn.Module):
    """Encoder-decoder for learning face representations."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 64, stride=2),    # 64x64
            ConvBlock(64, 128, stride=2),  # 32x32
            ConvBlock(128, 256, stride=2), # 16x16
            ConvBlock(256, 512, stride=2), # 8x8
            nn.Flatten(),
            nn.Linear(512 * 8 * 8, latent_dim),
        )
        self.decoder_fc = nn.Linear(latent_dim, 512 * 8 * 8)
        self.decoder = nn.Sequential(
            DeconvBlock(512, 256),  # 16x16
            DeconvBlock(256, 128),  # 32x32
            DeconvBlock(128, 64),   # 64x64
            DeconvBlock(64, 32),    # 128x128
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder_fc(z).view(-1, 512, 8, 8)
        return self.decoder(out), z


# ── Training ───────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    dataset = FaceDataset(args.data_dir, img_size=args.img_size)
    if len(dataset) == 0:
        raise FileNotFoundError(f"No images found in {args.data_dir}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True)

    model = FaceAutoencoder(latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.MSELoss()

    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch:3d}/{args.epochs}] | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"autoencoder_epoch{epoch:03d}.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    final_path = os.path.join(args.output_dir, "autoencoder_final.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Final model saved to {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train face reconstruction autoencoder")
    parser.add_argument("--data_dir", type=str, default="data/synthetic", help="Path to training images")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_every", type=int, default=10)
    args = parser.parse_args()
    train(args)
