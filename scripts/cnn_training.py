"""
CNN Training Prototype for Wildfire Prediction

This script implements local tiling and CNN training for wildfire prediction
using Sentinel-2 composites and fire masks.
"""

import os
from pathlib import Path
import numpy as np
try:
    import rasterio
    from rasterio.windows import Window
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    print("Rasterio not available, using dummy data for prototype")
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Configuration
TILE_SIZE = 128
STRIDE = 128
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-3

# Paths (adjust based on your data)
WORKDIR = Path("data")
COMPOSITE_PATH = WORKDIR / "composites" / "S2_RGB_NDVI_NBR.tif"  # 5-band composite: B04, B03, B02, NDVI, NBR
MASK_PATH = WORKDIR / "composites" / "MODIS_FIRE_MASK.tif"  # Fire mask

# Directories for tiles
IMG_DIR = WORKDIR / "tiles" / "images"
LBL_DIR = WORKDIR / "tiles" / "labels"
IMG_DIR.mkdir(parents=True, exist_ok=True)
LBL_DIR.mkdir(parents=True, exist_ok=True)

def create_tiles(composite_path, mask_path, tile_size=TILE_SIZE, stride=STRIDE):
    """
    Create tiles from composite and mask images.

    Args:
        composite_path (Path): Path to composite image
        mask_path (Path): Path to fire mask image
        tile_size (int): Size of tiles
        stride (int): Stride for tiling
    """
    if not RASTERIO_AVAILABLE:
        print("Using dummy data for prototype (rasterio not available)")
        # Create dummy tiles for prototype
        num_tiles = 100  # Create 100 dummy tiles
        for tid in range(num_tiles):
            # Create dummy 5-band image (RGB + NDVI + NBR)
            img = np.random.rand(5, tile_size, tile_size).astype(np.float32) * 3000
            # Random label (0 or 1)
            label = np.random.choice([0, 1])
            np.save(IMG_DIR / f"img_{tid}.npy", img)
            np.save(LBL_DIR / f"lbl_{tid}.npy", label)
        print(f"Created {num_tiles} dummy tiles")
        return

    if not composite_path.exists():
        print(f"Composite file not found: {composite_path}")
        return
    if not mask_path.exists():
        print(f"Mask file not found: {mask_path}. Creating dummy mask.")
        # For prototype, create a dummy mask with some fire pixels
        with rasterio.open(composite_path) as src:
            profile = src.profile.copy()
            profile.update(dtype=rasterio.uint8, count=1)
            dummy_mask = np.zeros((src.height, src.width), dtype=np.uint8)
            # Add some random fire pixels
            fire_indices = np.random.choice(src.height * src.width, size=int(0.01 * src.height * src.width), replace=False)
            dummy_mask.flat[fire_indices] = 1
            with rasterio.open(mask_path, 'w', **profile) as dst:
                dst.write(dummy_mask, 1)

    with rasterio.open(composite_path) as img_src, rasterio.open(mask_path) as mask_src:
        H, W = img_src.height, img_src.width
        tid = 0
        for i in range(0, H - tile_size + 1, stride):
            for j in range(0, W - tile_size + 1, stride):
                window = Window(j, i, tile_size, tile_size)
                img = img_src.read(window=window)
                mask = mask_src.read(1, window=window)
                label = 1 if (mask > 0).sum() / (tile_size * tile_size) > 0.01 else 0
                np.save(IMG_DIR / f"img_{tid}.npy", img)
                np.save(LBL_DIR / f"lbl_{tid}.npy", label)
                tid += 1

    print(f"Created {tid} tiles")

class FireDataset(Dataset):
    def __init__(self, img_dir, lbl_dir):
        self.imgs = sorted(list(img_dir.glob('*.npy')))
        self.lbls = sorted(list(lbl_dir.glob('*.npy')))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        x = np.load(self.imgs[idx]).astype('float32') / 3000.0  # Normalize
        y = int(np.load(self.lbls[idx]))
        return torch.tensor(x), torch.tensor(y)

class CNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.net(x)
        return self.fc(x.view(x.size(0), -1))

def train_model():
    """Train the CNN model."""
    ds = FireDataset(IMG_DIR, LBL_DIR)
    if len(ds) == 0:
        print("No tiles found. Run create_tiles first.")
        return

    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model = CNN(ds[0][0].shape[0])
    if torch.cuda.is_available():
        model = model.cuda()

    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        total_loss = 0
        for x, y in dl:
            if torch.cuda.is_available():
                x, y = x.cuda(), y.cuda()
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(".4f")

    # Save model
    torch.save(model.state_dict(), WORKDIR / "models" / "fire_cnn.pth")
    print("Model saved to data/models/fire_cnn.pth")

if __name__ == "__main__":
    print("Creating tiles...")
    create_tiles(COMPOSITE_PATH, MASK_PATH)

    print("Training CNN...")
    train_model()

    print("Prototype complete!")
