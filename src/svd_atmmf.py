"""Hybrid SVD and Alpha-Trimmed Mean-Median Filter (SVD-ATMMF).

Reference:
    Mat Zain, M. S., Junoh, A. K., & Abdurrazzaq, A. (2024).
    Hybrid singular value decomposition based alpha trimmed mean-median filter
    in eliminating high density salt and pepper noise from grayscale image.
    Multimedia Tools and Applications, 83, 62895–62913.
    https://doi.org/10.1007/s11042-023-17902-5
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def add_salt_and_pepper_noise(
    image: np.ndarray,
    density: float,
    seed: int | None = 42,
) -> np.ndarray:
    """Corrupt a 2D grayscale uint8 image with salt-and-pepper noise.

    Args:
        image: 2D grayscale image array with values in [0, 255].
        density: Fraction of pixels to corrupt, in [0.0, 1.0].
        seed: Random seed for reproducibility.

    Returns:
        Noisy grayscale image as a uint8 NumPy array.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"Noise density must be in [0, 1], got {density}.")

    rng = np.random.default_rng(seed)
    noisy = image.astype(np.uint8, copy=True)
    rand_map = rng.random(image.shape)

    noisy[rand_map < density / 2.0] = 0       # Pepper
    noisy[rand_map > 1.0 - density / 2.0] = 255  # Salt
    return noisy


def svd_atmmf_denoise(
    image: np.ndarray,
    alpha: int = 6,
    gamma_1: float = 3.0,
    gamma_2: float = 8.0,
    detect_outside_range: bool = True,
    apply_median_pass: bool = False,
) -> np.ndarray:
    """Denoise a 2D grayscale image using the hybrid SVD-ATMMF method.

    Args:
        image: 2D grayscale image array (H, W) with intensity values in [0, 255].
        alpha: Number of extreme pixels trimmed from each 3x3 window
            (must be an even integer in {0, 2, 4, 6, 8}; default 6 keeps the 3
            middle intensity values).
        gamma_1: Lower singular value threshold for s22.
        gamma_2: Upper singular value threshold for s22.
        detect_outside_range: If True, flags a window as noisy when
            s22 < gamma_1 or s22 > gamma_2 (captures both saturated all-0/255
            patches and high-variance impulse patches). If False, flags windows
            satisfying gamma_1 < s22 < gamma_2.
        apply_median_pass: If True, applies a 3x3 median refinement pass after
            alpha-trimmed mean restoration.

    Returns:
        Restored 2D grayscale image as a uint8 NumPy array.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")
    if alpha not in (0, 2, 4, 6, 8):
        raise ValueError(f"alpha must be an even integer in {{0, 2, 4, 6, 8}}, got {alpha}.")

    img_float = image.astype(np.float64)
    h, w = img_float.shape

    # Edge-pad by 1 pixel so border pixels are restored without black artifacts
    padded = np.pad(img_float, pad_width=1, mode="edge")
    windows = sliding_window_view(padded, window_shape=(3, 3))  # Shape: (H, W, 3, 3)

    # Stage 1: Noise detection via batched SVD (second singular value s22)
    singular_values = np.linalg.svd(windows, compute_uv=False)  # Shape: (H, W, 3)
    s22 = singular_values[..., 1]

    if detect_outside_range:
        noise_mask = (s22 < gamma_1) | (s22 > gamma_2)
    else:
        noise_mask = (s22 > gamma_1) & (s22 < gamma_2)

    # Stage 2: Alpha-trimmed mean restoration on 3x3 neighborhoods
    sorted_windows = np.sort(windows.reshape(h, w, 9), axis=-1)
    trim = alpha // 2
    if trim > 0:
        trimmed = sorted_windows[..., trim:-trim]
    else:
        trimmed = sorted_windows
    atmf_values = np.mean(trimmed, axis=-1)

    restored = np.where(noise_mask, atmf_values, img_float)

    # Optional Stage 3: 3x3 median filter refinement pass
    if apply_median_pass:
        padded_restored = np.pad(restored, pad_width=1, mode="edge")
        med_windows = sliding_window_view(padded_restored, window_shape=(3, 3))
        restored = np.median(med_windows.reshape(h, w, 9), axis=-1)

    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)