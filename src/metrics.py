"""Quantitative image quality assessment metrics (MSE, PSNR, SSIM)."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_mse(original: np.ndarray, restored: np.ndarray) -> float:
    """Compute Mean Squared Error between two grayscale images."""
    diff = original.astype(np.float64) - restored.astype(np.float64)
    return float(np.mean(diff ** 2))


def compute_psnr(original: np.ndarray, restored: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB)."""
    mse = compute_mse(original, restored)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_ssim(original: np.ndarray, restored: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) for 8-bit grayscale images."""
    return float(ssim(original, restored, data_range=255))


def evaluate_restoration(original: np.ndarray, restored: np.ndarray) -> dict[str, float]:
    """Return MSE, PSNR (dB), and SSIM in a single dictionary."""
    return {
        "MSE": compute_mse(original, restored),
        "PSNR": compute_psnr(original, restored),
        "SSIM": compute_ssim(original, restored),
    }