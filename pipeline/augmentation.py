"""
Synthetic face data augmentation pipeline.
Generates diverse augmented samples from source images to improve
model generalization for 3D face reconstruction tasks.
"""
import os
import random
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image, ImageEnhance, ImageFilter
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def random_rotate(img: np.ndarray, max_angle: float = 30.0) -> np.ndarray:
    """Rotate image by a random angle within [-max_angle, max_angle]."""
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_flip(img: np.ndarray) -> np.ndarray:
    """Randomly flip image horizontally."""
    if random.random() > 0.5:
        return cv2.flip(img, 1)
    return img


def random_brightness_contrast(img: np.ndarray) -> np.ndarray:
    """Randomly adjust brightness and contrast."""
    alpha = random.uniform(0.7, 1.3)   # contrast
    beta = random.randint(-30, 30)      # brightness
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def random_blur(img: np.ndarray, max_ksize: int = 3) -> np.ndarray:
    """Apply slight random Gaussian blur."""
    ksize = random.choice([1, 3, 5])[:max_ksize * 2 + 1]
    if ksize > 1:
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    return img


def add_gaussian_noise(img: np.ndarray, std: float = 10.0) -> np.ndarray:
    """Add Gaussian noise to simulate real-world variation."""
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def random_crop_resize(img: np.ndarray, crop_ratio: float = 0.85) -> np.ndarray:
    """Randomly crop and resize back to original dimensions."""
    h, w = img.shape[:2]
    crop_h = int(h * crop_ratio)
    crop_w = int(w * crop_ratio)
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    cropped = img[top:top + crop_h, left:left + crop_w]
    return cv2.resize(cropped, (w, h))


def simulate_lighting(img: np.ndarray) -> np.ndarray:
    """Simulate different lighting conditions using HSV adjustments."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] *= random.uniform(0.5, 1.5)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def augment_image(img: np.ndarray, n_augments: int = 5) -> List[np.ndarray]:
    """Apply a random pipeline of augmentations and return n_augments variants."""
    augmented = []
    transforms = [
        random_rotate,
        random_flip,
        random_brightness_contrast,
        add_gaussian_noise,
        random_crop_resize,
        simulate_lighting,
    ]
    for _ in range(n_augments):
        result = img.copy()
        selected = random.sample(transforms, k=random.randint(2, 4))
        for fn in selected:
            result = fn(result)
        augmented.append(result)
    return augmented


def generate_synthetic_dataset(
    source_dir: str,
    output_dir: str,
    n_augments_per_image: int = 10,
    img_size: Tuple[int, int] = (128, 128),
) -> int:
    """
    Generate synthetic dataset by augmenting all images in source_dir.

    Args:
        source_dir: Folder containing source face images.
        output_dir: Folder to save synthetic images.
        n_augments_per_image: Number of augmented samples per source image.
        img_size: Resize all output images to this size.

    Returns:
        Total number of synthetic images generated.
    """
    if not CV2_AVAILABLE:
        raise RuntimeError("OpenCV not installed. Run: pip install opencv-python")

    os.makedirs(output_dir, exist_ok=True)
    src_path = Path(source_dir)
    image_files = list(src_path.glob("*.jpg")) + list(src_path.glob("*.png"))

    if not image_files:
        raise FileNotFoundError(f"No images found in {source_dir}")

    total = 0
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.resize(img, img_size)
        augmented = augment_image(img, n_augments=n_augments_per_image)
        stem = img_path.stem
        for i, aug_img in enumerate(augmented):
            out_file = os.path.join(output_dir, f"{stem}_aug_{i:04d}.jpg")
            cv2.imwrite(out_file, aug_img)
            total += 1

    print(f"Generated {total} synthetic images in {output_dir}")
    return total
