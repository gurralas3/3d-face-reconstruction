"""
End-to-end pipeline script:
1. Generate synthetic augmented dataset from raw face images
2. Run 3D landmark extraction and depth map generation
3. Evaluate image quality metrics (SSIM, PSNR)
"""
import os
import argparse
import numpy as np

try:
    import cv2
except ImportError:
    raise RuntimeError("OpenCV required: pip install opencv-python")

from pipeline.augmentation import generate_synthetic_dataset, augment_image
from pipeline.metrics import compute_ssim, compute_psnr, evaluate_batch


def run_augmentation(raw_dir: str, synthetic_dir: str, n_augments: int):
    print("\n--- Step 1: Synthetic Data Generation ---")
    total = generate_synthetic_dataset(
        source_dir=raw_dir,
        output_dir=synthetic_dir,
        n_augments_per_image=n_augments,
        img_size=(128, 128),
    )
    print(f"Total synthetic samples: {total}")
    return total


def run_reconstruction(synthetic_dir: str):
    print("\n--- Step 2: 3D Reconstruction (Landmark Extraction) ---")
    try:
        from pipeline.reconstruction import FaceMesh, fit_uv_texture, generate_depth_map
        mesh = FaceMesh()
    except RuntimeError as e:
        print(f"  Skipping reconstruction: {e}")
        return

    from pathlib import Path
    images = list(Path(synthetic_dir).glob("*.jpg"))[:5]  # process first 5

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        landmarks = mesh.extract_landmarks(img)
        if landmarks is not None:
            texture = fit_uv_texture(img, landmarks)
            depth = generate_depth_map(landmarks)
            out_texture = str(img_path).replace(".jpg", "_texture.jpg")
            cv2.imwrite(out_texture, texture)
            print(f"  Processed: {img_path.name}")
        else:
            print(f"  No face detected: {img_path.name}")
    mesh.close()


def run_metrics(synthetic_dir: str):
    print("\n--- Step 3: Quality Metrics ---")
    from pathlib import Path
    images = list(Path(synthetic_dir).glob("*.jpg"))

    if len(images) < 2:
        print("  Not enough images for metric evaluation.")
        return

    originals, generated = [], []
    for p in images[:20]:
        img = cv2.imread(str(p))
        if img is not None:
            resized = cv2.resize(img, (128, 128))
            augmented = augment_image(resized, n_augments=1)[0]
            originals.append(resized)
            generated.append(augmented)

    if originals:
        results = evaluate_batch(originals, generated)
        print(f"  Samples evaluated : {results['n_samples']}")
        print(f"  Mean SSIM         : {results['mean_ssim']:.4f}  (higher is better)")
        print(f"  Mean PSNR         : {results['mean_psnr']:.2f} dB  (higher is better)")
        if "mean_perceptual" in results:
            print(f"  Mean Perceptual   : {results['mean_perceptual']:.6f}  (lower is better)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D Face Reconstruction Pipeline")
    parser.add_argument("--raw_dir", type=str, default="data/raw", help="Source face images")
    parser.add_argument("--synthetic_dir", type=str, default="data/synthetic", help="Output synthetic images")
    parser.add_argument("--n_augments", type=int, default=10, help="Augmentations per image")
    parser.add_argument("--skip_reconstruction", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    args = parser.parse_args()

    run_augmentation(args.raw_dir, args.synthetic_dir, args.n_augments)

    if not args.skip_reconstruction:
        run_reconstruction(args.synthetic_dir)

    if not args.skip_metrics:
        run_metrics(args.synthetic_dir)

    print("\nPipeline complete.")
