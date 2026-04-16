"""
Image quality metrics for evaluating synthetic face generation:
SSIM (Structural Similarity Index) and LPIPS-style perceptual similarity.
"""
import numpy as np
from typing import Tuple

try:
    from skimage.metrics import structural_similarity as ssim
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms, models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Structural Similarity Index (SSIM) between two images.
    Higher is better (max = 1.0).
    """
    if not SKIMAGE_AVAILABLE:
        raise RuntimeError("scikit-image not installed. Run: pip install scikit-image")
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes must match: {img1.shape} vs {img2.shape}")
    channel_axis = 2 if img1.ndim == 3 else None
    return float(ssim(img1, img2, channel_axis=channel_axis, data_range=255))


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).
    Higher is better (typical range: 20–40 dB).
    """
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def _to_tensor(img: np.ndarray) -> "torch.Tensor":
    """Convert HxWxC numpy array to 1xCxHxW float tensor normalized to [-1, 1]."""
    t = transforms.ToTensor()(img)          # [0, 1]
    t = t * 2.0 - 1.0                       # [-1, 1]
    return t.unsqueeze(0)


class PerceptualSimilarity:
    """
    Lightweight perceptual similarity metric using VGG16 feature maps.
    Approximates LPIPS — lower score = more similar.
    """

    def __init__(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch and torchvision required.")
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        self.features = torch.nn.Sequential(*list(vgg.features.children())[:16]).eval()
        for p in self.features.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def score(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute perceptual distance. Lower = more similar."""
        t1 = _to_tensor(img1)
        t2 = _to_tensor(img2)
        f1 = self.features(t1)
        f2 = self.features(t2)
        return float(F.mse_loss(f1, f2).item())


def evaluate_batch(originals: list, generated: list) -> dict:
    """
    Compute average SSIM, PSNR, and perceptual similarity over a batch.

    Args:
        originals: List of numpy images (ground truth).
        generated: List of numpy images (model output).

    Returns:
        Dict with mean_ssim, mean_psnr, mean_perceptual.
    """
    ssim_scores, psnr_scores, perceptual_scores = [], [], []

    perceptual = PerceptualSimilarity() if TORCH_AVAILABLE else None

    for orig, gen in zip(originals, generated):
        ssim_scores.append(compute_ssim(orig, gen))
        psnr_scores.append(compute_psnr(orig, gen))
        if perceptual:
            perceptual_scores.append(perceptual.score(orig, gen))

    results = {
        "mean_ssim": float(np.mean(ssim_scores)),
        "mean_psnr": float(np.mean(psnr_scores)),
        "n_samples": len(originals),
    }
    if perceptual_scores:
        results["mean_perceptual"] = float(np.mean(perceptual_scores))
    return results
