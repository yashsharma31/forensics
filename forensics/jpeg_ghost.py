"""
JPEG Ghost Analysis

How it works:
  1. Resave the image at a range of JPEG quality levels (Q50 → Q95, step 5).
  2. For each quality Q, compute the mean-squared difference (MSD) between
     the original and the Q-resaved version at every pixel.
  3. The quality level that minimises the MSD is the "native quality" — i.e.,
     the quality at which the image was originally saved.
  4. Compute a ghost map: difference between the MSD at the *minimum* quality
     and the MSD at each other quality level. Regions that were pasted from a
     different source image have a different native quality, so they do NOT
     minimise at the same quality level as the rest of the page.
  5. The ghost image is the per-pixel minimum MSD across all qualities,
     amplified and displayed. Distinct ghost boundaries reveal spliced content.

Interpretation:
  - Uniform, textureless ghost map → the whole page came from the same source.
  - Localised bright/dark regions → a sub-region has a different JPEG history
    (e.g. a photograph was cut from a different file and pasted in).

Score driver: ratio of the ghost peak (99th percentile) to the median,
  normalised to 0–100. Uniform ghost → score near 0; strong ghost boundary → high score.
"""

import io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forensics import ForensicResult

_QUALITIES     = list(range(50, 96, 5))   # [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
_AMPLIFY       = 8


def _resave_msd(orig_arr: np.ndarray, quality: int) -> np.ndarray:
    """Return per-pixel mean-squared difference after JPEG resave at given quality."""
    pil = Image.fromarray(orig_arr.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = (orig_arr.astype(np.float32) - resaved) ** 2
    return diff.mean(axis=2)   # (H, W) MSD map


def analyse(pil_img: Image.Image) -> ForensicResult:
    img = pil_img.convert("RGB")
    arr = np.array(img, dtype=np.float32)

    # Compute MSD at each quality level
    msd_stack = np.stack([_resave_msd(arr, q) for q in _QUALITIES], axis=0)  # (Q, H, W)

    # Best-fit quality index per pixel
    best_q_idx = np.argmin(msd_stack, axis=0)   # (H, W)

    # Ghost image: min MSD across all qualities, amplified
    min_msd    = msd_stack.min(axis=0)           # (H, W)
    ghost_norm = np.sqrt(np.clip(min_msd, 0, None))
    ghost_amp  = np.clip(ghost_norm * _AMPLIFY, 0, 255).astype(np.uint8)

    # Score: how non-uniform is the ghost?
    p99    = float(np.percentile(ghost_amp, 99))
    median = float(np.median(ghost_amp)) + 1e-6
    ratio  = p99 / median
    score  = min(100.0, max(0.0, (ratio - 1.0) / 9.0 * 100.0))

    # Most common "best quality" (tells us the page's native JPEG quality)
    dominant_q_idx = int(np.bincount(best_q_idx.ravel()).argmax())
    dominant_q     = _QUALITIES[dominant_q_idx]

    visual = _compose_panel(pil_img, ghost_amp, best_q_idx, dominant_q, score)

    if score < 20:
        verdict = f"Ghost map is uniform — the whole page appears to originate from a single JPEG source (native Q≈{dominant_q})."
    elif score < 55:
        verdict = f"Moderate ghost variation — possible minor splicing or mixed-quality saves (dominant Q≈{dominant_q})."
    else:
        verdict = (f"Strong ghost boundaries detected — a sub-region has a different JPEG history "
                   f"from the rest of the page (dominant Q≈{dominant_q}), indicating spliced content.")

    explanation = (
        f"The image was resaved at {len(_QUALITIES)} quality levels ({_QUALITIES[0]}–{_QUALITIES[-1]}). "
        f"The per-pixel best-fit quality map reveals the native JPEG quality of each region. "
        f"{verdict}"
    )

    return ForensicResult(
        score=round(score, 1),
        visual=visual,
        explanation=explanation,
        details={"dominant_quality": dominant_q, "ghost_p99": round(p99, 2),
                 "ghost_median": round(median, 2), "ratio": round(ratio, 3)},
    )


def _compose_panel(original: Image.Image, ghost_amp: np.ndarray,
                   best_q_idx: np.ndarray, dominant_q: int, score: float) -> Image.Image:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.patch.set_facecolor("#1a1a2e")

    # Original
    axes[0].imshow(original)
    axes[0].set_title("Original Page", color="white", fontsize=11, pad=6)
    axes[0].axis("off")

    # Ghost image (amplified min-MSD)
    axes[1].imshow(ghost_amp, cmap="hot", vmin=0, vmax=80)
    axes[1].set_title(
        f"JPEG Ghost Map\n(amplified residual,  score {score:.0f}/100)",
        color="white", fontsize=10, pad=6,
    )
    axes[1].axis("off")

    # Best-fit quality map
    q_labels = np.array(_QUALITIES)
    q_display = q_labels[best_q_idx]
    im3 = axes[2].imshow(q_display, cmap="plasma",
                          vmin=q_labels.min(), vmax=q_labels.max())
    axes[2].set_title(
        f"Native Quality Map\nDominant Q={dominant_q}",
        color="white", fontsize=10, pad=6,
    )
    axes[2].axis("off")
    cbar = plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("JPEG quality", color="#aaaaaa", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
