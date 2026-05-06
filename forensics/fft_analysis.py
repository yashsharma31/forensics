"""
2-D FFT Spectrum + Printer Halftone Detection

How it works:
  1. Convert page to grayscale, apply 2-D Fast Fourier Transform.
  2. Shift the DC component to the centre, take log-magnitude.
  3. Look for periodic peaks away from the DC centre — these are the
     halftone dot-pattern frequencies produced by physical printers.

Interpretation:
  - Real scanned document: printer lays down ink dots in a regular halftone grid
    (screen angle typically 45°/75°/105°). The FFT shows distinct bright peaks
    arranged in a ring at a characteristic radius from DC.
  - Digitally created fake (never printed): no halftone grid → smooth FFT,
    no periodic peaks outside the low-frequency blob.

Score driver:
  "Peakiness" of the annular FFT band (radius 5–50% of spectrum).
  Low peakiness = likely never printed = higher suspicion score.
  Note: a high score here does NOT by itself mean forged — it means
  the page shows no print evidence (consistent with a digital fake).
"""

import io
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from forensics import ForensicResult

# Annular band to search for halftone peaks (fraction of half-spectrum width)
_INNER_FRAC = 0.05
_OUTER_FRAC = 0.50
_SMOOTH_SIGMA = 1.5     # gaussian smoothing before peak detection
_PEAK_THRESHOLD = 1.8   # peak must be this many std-devs above band mean


def analyse(pil_img: Image.Image) -> ForensicResult:
    gray = np.array(pil_img.convert("L"), dtype=np.float32)

    # 2-D FFT
    fft_raw  = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft_raw)
    magnitude = np.log1p(np.abs(fft_shift))

    H, W = magnitude.shape
    cy, cx = H // 2, W // 2

    # Build distance map from DC centre
    ys, xs = np.ogrid[:H, :W]
    dist_map = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    half_diag = np.sqrt(cx**2 + cy**2)

    inner_r = _INNER_FRAC * half_diag
    outer_r = _OUTER_FRAC * half_diag

    # Mask to annular band
    band_mask = (dist_map >= inner_r) & (dist_map <= outer_r)
    band_vals  = magnitude[band_mask]

    band_mean = float(band_vals.mean())
    band_std  = float(band_vals.std())

    # Smooth and find peaks in band
    smooth_mag = gaussian_filter(magnitude, sigma=_SMOOTH_SIGMA)
    peak_threshold = band_mean + _PEAK_THRESHOLD * band_std
    peaks_in_band = (smooth_mag > peak_threshold) & band_mask
    n_peaks = int(peaks_in_band.sum())

    # Peakiness: ratio of peak-region mean to band mean
    if n_peaks > 0:
        peakiness = float(smooth_mag[peaks_in_band].mean()) / (band_mean + 1e-9)
    else:
        peakiness = 1.0

    halftone_found = n_peaks >= 4 and peakiness > 1.3

    # Score: absence of halftone = suspicious
    # peakiness 1 (no peaks) → score 80; strong peaks → score 10
    if halftone_found:
        score = max(0.0, min(30.0, (2.0 - peakiness) / 0.7 * 30.0))
    else:
        raw = (1.0 / max(peakiness, 0.01)) * 50.0
        score = min(80.0, raw)

    visual = _compose_panel(pil_img, magnitude, band_mask, peaks_in_band,
                            halftone_found, n_peaks, score)

    if halftone_found:
        verdict = (f"Halftone peaks detected ({n_peaks} peaks, peakiness={peakiness:.2f}) — "
                   f"page shows physical print evidence, consistent with a genuine scan.")
    else:
        verdict = (f"No halftone peaks found in the frequency band — "
                   f"the page may have been generated digitally and never printed.")

    explanation = (
        f"2-D FFT was computed on the grayscale page. "
        f"The annular band (radius {_INNER_FRAC*100:.0f}–{_OUTER_FRAC*100:.0f}% of spectrum) "
        f"was searched for periodic printer halftone peaks. "
        f"{verdict}"
    )

    return ForensicResult(
        score=round(score, 1),
        visual=visual,
        explanation=explanation,
        details={"n_peaks": n_peaks, "peakiness": round(peakiness, 3),
                 "halftone_found": halftone_found, "band_mean": round(band_mean, 3)},
    )


def _compose_panel(original: Image.Image, magnitude: np.ndarray,
                   band_mask: np.ndarray, peaks: np.ndarray,
                   halftone_found: bool, n_peaks: int, score: float) -> Image.Image:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.patch.set_facecolor("#1a1a2e")

    # Original
    axes[0].imshow(original)
    axes[0].set_title("Original Page", color="white", fontsize=11, pad=6)
    axes[0].axis("off")

    # Full FFT spectrum
    axes[1].imshow(magnitude, cmap="inferno", origin="upper")
    axes[1].set_title("Log-Magnitude FFT\n(DC centred)", color="white", fontsize=10, pad=6)
    axes[1].axis("off")

    # Annular band + peaks overlay
    overlay = np.zeros((*magnitude.shape, 3), dtype=np.float32)
    norm_mag = (magnitude - magnitude.min()) / (np.ptp(magnitude) + 1e-9)
    overlay[..., 0] = norm_mag  # red channel = magnitude
    overlay[..., 1] = norm_mag * 0.4
    overlay[band_mask, 2] = 0.3   # blue tint in search band
    if peaks.any():
        overlay[peaks, 0] = 1.0
        overlay[peaks, 1] = 1.0
        overlay[peaks, 2] = 0.0   # yellow = detected peaks

    axes[2].imshow(np.clip(overlay, 0, 1), origin="upper")
    status = f"FOUND ({n_peaks} peaks)" if halftone_found else "NOT FOUND"
    colour = "#00ff88" if halftone_found else "#ff4444"
    axes[2].set_title(
        f"Halftone Search Band\nPeaks: {status}  |  score {score:.0f}/100",
        color=colour, fontsize=10, pad=6,
    )
    axes[2].axis("off")

    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
