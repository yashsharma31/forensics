"""
Block-level Noise Inconsistency Map

How it works:
  1. Convert the page to grayscale.
  2. Divide into non-overlapping BLOCK_SIZE × BLOCK_SIZE tiles.
  3. Estimate the local noise sigma for each tile using skimage's
     `estimate_sigma` (wavelet-based, channel-aware).
  4. Compute the coefficient of variation (std / mean) across all tile sigmas.
     A real scan has spatially consistent noise; tampered regions break that uniformity.

Visualisation:
  Each block is coloured on a blue→red heatmap proportional to its noise level.
  Blocks that are significantly above the median noise level glow red — these are
  candidate tampered regions (e.g. a pasted-in image with different scanner noise).

Score driver: coefficient of variation of block noise levels, normalised to 0–100.
  - Uniform noise (CV ≈ 0) → low score.
  - High variance noise (different blocks wildly different) → high score.
"""

import io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.restoration import estimate_sigma

from forensics import ForensicResult

BLOCK_SIZE = 32   # pixels per tile side


def _tile_noise(gray_arr: np.ndarray) -> np.ndarray:
    """Return 2-D array of per-tile noise sigma estimates."""
    H, W = gray_arr.shape
    rows = H // BLOCK_SIZE
    cols = W // BLOCK_SIZE
    noise_map = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            tile = gray_arr[r * BLOCK_SIZE:(r + 1) * BLOCK_SIZE,
                            c * BLOCK_SIZE:(c + 1) * BLOCK_SIZE]
            # estimate_sigma on a single 2-D tile
            sigma = estimate_sigma(tile, average_sigmas=True)
            noise_map[r, c] = float(sigma)

    return noise_map


def analyse(pil_img: Image.Image) -> ForensicResult:
    gray = np.array(pil_img.convert("L"), dtype=np.float32) / 255.0

    noise_map = _tile_noise(gray)

    mean_sigma = float(noise_map.mean())
    std_sigma  = float(noise_map.std())
    cv         = (std_sigma / mean_sigma) if mean_sigma > 1e-6 else 0.0

    # Normalise CV to 0–100 (empirically, CV > 0.6 is very suspicious)
    score = min(100.0, cv / 0.6 * 100.0)

    visual = _compose_panel(pil_img, noise_map, score, mean_sigma, std_sigma)

    if score < 20:
        verdict = "noise is spatially uniform — consistent with a single-source scan."
    elif score < 50:
        verdict = "moderate noise variation across the page — possible re-sampling or light editing."
    else:
        verdict = "strong noise inconsistency detected — red blocks differ significantly from the page baseline, suggesting pasted content."

    explanation = (
        f"The image was divided into {BLOCK_SIZE}×{BLOCK_SIZE}px tiles and noise sigma estimated per tile. "
        f"Page mean σ={mean_sigma:.4f}, std={std_sigma:.4f} (CV={cv:.3f}). "
        f"{verdict}"
    )

    return ForensicResult(
        score=round(score, 1),
        visual=visual,
        explanation=explanation,
        details={"mean_sigma": round(mean_sigma, 5), "std_sigma": round(std_sigma, 5), "cv": round(cv, 4)},
    )


def _compose_panel(original: Image.Image, noise_map: np.ndarray,
                   score: float, mean_s: float, std_s: float) -> Image.Image:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.patch.set_facecolor("#1a1a2e")

    # Left: original
    axes[0].imshow(original)
    axes[0].set_title("Original Page", color="white", fontsize=11, pad=6)
    axes[0].axis("off")

    # Right: block noise heatmap
    im = axes[1].imshow(noise_map, cmap="RdYlGn_r", interpolation="nearest",
                        aspect="auto")
    axes[1].set_title(
        f"Noise Map  (score {score:.0f}/100)\nμ={mean_s:.4f}  σ={std_s:.4f}",
        color="white", fontsize=10, pad=6,
    )
    axes[1].set_xlabel("Block column", color="#aaaaaa", fontsize=8)
    axes[1].set_ylabel("Block row",    color="#aaaaaa", fontsize=8)
    axes[1].tick_params(colors="#aaaaaa", labelsize=7)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="#aaaaaa")

    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
