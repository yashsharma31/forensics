"""
Error Level Analysis (ELA)

How it works:
  1. Resave the input image as JPEG at a known quality (Q92).
  2. Compute the absolute per-pixel difference between original and resaved.
  3. Amplify × SCALE and map to a red-channel heatmap.

Interpretation:
  - Authentic regions: small, uniform residual (the image has already "settled" at that quality).
  - Tampered regions: were last saved at a different quality, so they show higher residual → glow bright.
  - High bright-red patches in a specific region (not uniformly spread) indicate likely manipulation.

Score driver: mean brightness of the top 5% brightest pixels in the residual map, normalised to 0–100.
"""

import io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from forensics import ForensicResult

_JPEG_QUALITY = 92   # reference quality for resave
_AMPLIFY      = 15   # how much to brighten the residual
_TOP_PERCENTILE = 95 # score uses pixels above this brightness


def analyse(pil_img: Image.Image) -> ForensicResult:
    # Work on RGB
    img = pil_img.convert("RGB")

    # Resave at reference quality in-memory
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=_JPEG_QUALITY)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    # Compute residual
    orig_arr    = np.array(img,     dtype=np.int32)
    resaved_arr = np.array(resaved, dtype=np.int32)
    diff        = np.abs(orig_arr - resaved_arr).astype(np.float32)

    # Amplify and clip
    amplified = np.clip(diff * _AMPLIFY, 0, 255).astype(np.uint8)

    # Grayscale residual for scoring
    gray_residual = amplified.mean(axis=2)

    # Score: mean of top N% pixels, normalised
    threshold  = np.percentile(gray_residual, _TOP_PERCENTILE)
    bright_pixels = gray_residual[gray_residual >= threshold]
    raw_score  = float(bright_pixels.mean()) if len(bright_pixels) > 0 else 0.0
    score      = min(100.0, raw_score / 255.0 * 100.0)

    # Build coloured heatmap: use red channel dominant
    # Map grayscale residual to a warm colormap
    norm = gray_residual / 255.0
    rgba = cm.hot(norm)                                     # (H, W, 4) float 0-1
    heat_arr = (rgba[:, :, :3] * 255).astype(np.uint8)     # drop alpha
    heat_img = Image.fromarray(heat_arr, "RGB")

    # Compose side-by-side: original thumbnail | ELA heatmap
    visual = _compose_panel(img, heat_img, score)

    # Explanation
    if score < 20:
        verdict = "residual is uniformly low — consistent with an unmodified image."
    elif score < 50:
        verdict = "moderate bright patches detected — image may have been re-saved or lightly edited."
    else:
        verdict = "strong bright regions present — significant JPEG quality inconsistency suggests splicing or manipulation."

    explanation = (
        f"ELA resaved the image at Q{_JPEG_QUALITY} and measured the per-pixel difference. "
        f"Bright red areas in the heatmap indicate regions with higher compression artifact levels than their surroundings. "
        f"The {verdict}"
    )

    return ForensicResult(
        score=round(score, 1),
        visual=visual,
        explanation=explanation,
        details={"top5pct_mean": round(raw_score, 2), "amplify_factor": _AMPLIFY},
    )


def _compose_panel(original: Image.Image, heatmap: Image.Image, score: float) -> Image.Image:
    """Side-by-side: resized original + ELA heatmap with a score bar at the bottom."""
    W, H = 480, 360
    orig_thumb  = original.resize((W, H), Image.LANCZOS)
    heat_thumb  = heatmap.resize((W, H), Image.LANCZOS)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.patch.set_facecolor("#1a1a2e")

    for ax, im, title in zip(axes,
                             [orig_thumb, heat_thumb],
                             ["Original Page", f"ELA Heatmap  (score {score:.0f}/100)"]):
        ax.imshow(im)
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.axis("off")

    plt.tight_layout(pad=0.5)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
