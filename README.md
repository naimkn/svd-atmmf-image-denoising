# SVD-ATMMF: Hybrid SVD and Alpha-Trimmed Mean-Median Filter

Python implementation of the **SVD-ATMMF** algorithm for eliminating high-density salt-and-pepper noise (10%–90%) from grayscale images.

## Associated Publication
Mohd Saifunnaim Mat Zain, Ahmad Kadri Junoh, and Achmad Abdurrazzaq (2024). *Hybrid singular value decomposition based alpha trimmed mean-median filter in eliminating high density salt and pepper noise from grayscale image*. Multimedia Tools and Applications, 83, 62895–62913.  
DOI: https://doi.org/10.1007/s11042-023-17902-5

## Method Overview
1. **Noise Detection:** Applies Singular Value Decomposition (SVD) to each 3×3 pixel window and evaluates the second singular value (`s22`) against threshold bounds (`3 < s22 < 8`) to isolate corrupted pixels without altering clean pixels.
2. **Pixel Restoration:** Replaces detected noisy pixels using an Alpha-Trimmed Mean Filter (`alpha = 6`) combined with median filtering to suppress extreme impulse values while preserving edges.
3. **Evaluation:** Benchmarked on 12 standard 512×512 grayscale images (USC-SIPI) using MSE, PSNR, and SSIM, achieving an average PSNR of 32.38 dB and SSIM of 0.9401 across 10%–90% noise densities.

## Quick Start
```bash
pip install -r requirements.txt
python script/run_benchmark.py --image data/cameraman.png --noise 0.5 --alpha 6
