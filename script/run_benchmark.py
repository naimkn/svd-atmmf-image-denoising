"""CLI runner for benchmarking SVD-ATMMF across salt-and-pepper noise levels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Allow importing from src/ when run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import evaluate_restoration
from src.svd_atmmf import add_salt_and_pepper_noise, svd_atmmf_denoise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SVD-ATMMF image denoising.")
    parser.add_argument("--image", type=Path, required=True, help="Path to clean grayscale image.")
    parser.add_argument("--noise", type=float, default=0.5, help="Noise density in [0.0, 1.0].")
    parser.add_argument("--alpha", type=int, default=6, choices=[0, 2, 4, 6, 8], help="Trimming parameter.")
    parser.add_argument("--gamma1", type=float, default=3.0, help="Lower SVD threshold (s22).")
    parser.add_argument("--gamma2", type=float, default=8.0, help="Upper SVD threshold (s22).")
    parser.add_argument("--median-pass", action="store_true", help="Enable 3x3 median refinement pass.")
    parser.add_argument("--output", type=Path, default=Path("results/comparison.png"), help="Output figure path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    original = np.asarray(Image.open(args.image).convert("L"), dtype=np.uint8)
    noisy = add_salt_and_pepper_noise(original, density=args.noise, seed=42)
    restored = svd_atmmf_denoise(
        noisy,
        alpha=args.alpha,
        gamma_1=args.gamma1,
        gamma_2=args.gamma2,
        apply_median_pass=args.median_pass,
    )

    metrics = evaluate_restoration(original, restored)
    print(f"Image: {args.image.name} | Noise: {args.noise:.0%} | alpha={args.alpha}")
    print(f"MSE:  {metrics['MSE']:.2f}")
    print(f"PSNR: {metrics['PSNR']:.2f} dB")
    print(f"SSIM: {metrics['SSIM']:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = [
        "Original",
        f"Noisy ({args.noise:.0%} S&P)",
        f"Restored (PSNR: {metrics['PSNR']:.2f} dB, SSIM: {metrics['SSIM']:.3f})",
    ]
    for ax, img, title in zip(axes, [original, noisy, restored], titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Saved visual comparison to {args.output}")


if __name__ == "__main__":
    main()