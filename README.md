# 3D Face Reconstruction & Synthetic Data Pipeline

An end-to-end pipeline for generating synthetic face data, extracting 3D facial landmarks, fitting UV textures, and evaluating image quality — designed to improve model generalization for face reconstruction tasks.

## Pipeline Overview

```
Raw Face Images
      │
      ▼
Synthetic Augmentation (rotation, lighting, noise, crop)
      │
      ▼
3D Landmark Extraction (MediaPipe — 468 landmarks)
      │
      ▼
UV Texture Fitting + Depth Map Generation
      │
      ▼
Autoencoder Training (encoder-decoder with latent space)
      │
      ▼
Quality Evaluation (SSIM, PSNR, Perceptual Similarity)
```

## Features

- **Synthetic data generation** — 6 augmentation types (rotation, flip, brightness/contrast, noise, crop, lighting simulation)
- **3D face mesh** — 468-point landmark extraction via MediaPipe
- **UV texture fitting** — crops and warps face region into a canonical texture map
- **Depth map generation** — sparse-to-dense depth estimation from landmarks
- **Autoencoder** — convolutional encoder-decoder for learning face representations
- **Metrics** — SSIM, PSNR, and VGG16-based perceptual similarity

## Project Structure

```
├── pipeline/
│   ├── augmentation.py     # Synthetic data generation
│   ├── reconstruction.py   # 3D landmarks, UV texture, depth map
│   └── metrics.py          # SSIM, PSNR, perceptual similarity
├── train.py                # Autoencoder training script
├── run_pipeline.py         # End-to-end pipeline runner
├── data/
│   ├── raw/                # Place source face images here
│   └── synthetic/          # Generated synthetic images
├── outputs/                # Saved model checkpoints
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**1. Run the full pipeline** (augmentation → reconstruction → metrics):
```bash
# Add your face images to data/raw/ first
python run_pipeline.py --raw_dir data/raw --n_augments 10
```

**2. Train the autoencoder:**
```bash
python train.py --data_dir data/synthetic --epochs 50 --batch_size 16
```

**3. Run individual steps:**
```bash
# Only augmentation
python run_pipeline.py --skip_reconstruction --skip_metrics

# Only metrics
python run_pipeline.py --skip_reconstruction
```

## Tech Stack

- **PyTorch** — autoencoder training with mixed-precision support
- **MediaPipe** — 468-point 3D facial landmark detection
- **OpenCV** — image processing and augmentation
- **scikit-image** — SSIM quality metric
- **torchvision VGG16** — perceptual similarity (LPIPS-style)
