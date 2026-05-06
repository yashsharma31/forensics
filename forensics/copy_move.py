"""
Copy-Move Forgery Detection (SIFT + FLANN + RANSAC)

How it works:
  1. Detect SIFT keypoints and descriptors across the entire image.
  2. Use FLANN nearest-neighbour matcher to find pairs of keypoints
     whose descriptors are very similar (Lowe ratio test, k=2).
  3. For each candidate match pair, check that the two keypoints are
     spatially far apart (MIN_DIST_PX). Close matches are likely
     repetitive textures (brick, tile), not copy-paste forgeries.
  4. Cluster remaining matches with RANSAC homography estimation to
     keep only geometrically consistent groups.
  5. Draw bounding boxes around source and destination clusters and
     connect them with lines.

Interpretation:
  - Zero verified matches: no copy-move evidence.
  - ≥1 geometrically verified cluster: likely cloning within the document
    (e.g. a stamp, signature, or text block was duplicated).

Score driver: number of verified inlier pairs / (image area / 1e5), capped at 100.
"""

import io
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from forensics import ForensicResult

_MIN_DIST_PX    = 40    # minimum spatial separation for a valid copy-move match
_LOWE_RATIO     = 0.75  # Lowe's ratio test threshold
_MIN_MATCHES    = 4     # minimum matches for RANSAC homography
_MAX_KEYPOINTS  = 3000  # cap to keep inference fast


def analyse(pil_img: Image.Image) -> ForensicResult:
    img_rgb = np.array(pil_img.convert("RGB"))
    gray    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    H, W    = gray.shape

    sift = cv2.SIFT_create(nfeatures=_MAX_KEYPOINTS)
    kps, descs = sift.detectAndCompute(gray, None)

    n_keypoints = len(kps) if kps else 0
    verified_pairs: list[tuple] = []

    if descs is not None and len(descs) >= _MIN_MATCHES * 2:
        # FLANN matcher
        index_params  = dict(algorithm=1, trees=5)   # FLANN_INDEX_KDTREE
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(descs, descs, k=2)

        # Lowe ratio test + spatial separation filter
        good = []
        for m, n in matches:
            if m.queryIdx == m.trainIdx:
                continue
            if m.distance < _LOWE_RATIO * n.distance:
                pt1 = np.array(kps[m.queryIdx].pt)
                pt2 = np.array(kps[m.trainIdx].pt)
                if np.linalg.norm(pt1 - pt2) > _MIN_DIST_PX:
                    good.append(m)

        # RANSAC geometric verification
        if len(good) >= _MIN_MATCHES:
            src_pts = np.float32([kps[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if mask is not None:
                inlier_mask = mask.ravel().astype(bool)
                verified_pairs = [(kps[good[i].queryIdx].pt, kps[good[i].trainIdx].pt)
                                  for i in range(len(good)) if inlier_mask[i]]

    n_verified = len(verified_pairs)
    area_units = (H * W) / 1e5
    score = min(100.0, (n_verified / max(area_units, 1.0)) * 25.0)

    visual = _compose_panel(pil_img, img_rgb, verified_pairs, n_keypoints, n_verified, score)

    if n_verified == 0:
        verdict = "No copy-move matches found — no evidence of region cloning."
    elif n_verified < 10:
        verdict = f"{n_verified} verified match(es) found — possible minor copy-paste."
    else:
        verdict = f"{n_verified} geometrically verified matches — strong evidence of copy-move cloning."

    explanation = (
        f"SIFT detected {n_keypoints} keypoints. After FLANN matching and RANSAC verification, "
        f"{n_verified} spatially-separated inlier pairs remain. "
        f"{verdict}"
    )

    return ForensicResult(
        score=round(score, 1),
        visual=visual,
        explanation=explanation,
        details={"n_keypoints": n_keypoints, "n_verified_pairs": n_verified},
    )


def _compose_panel(original: Image.Image, img_rgb: np.ndarray,
                   pairs: list, n_kps: int, n_verified: int, score: float) -> Image.Image:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#1a1a2e")

    # Left: original
    axes[0].imshow(original)
    axes[0].set_title("Original Page", color="white", fontsize=11, pad=6)
    axes[0].axis("off")

    # Right: match visualisation
    axes[1].imshow(img_rgb)
    axes[1].set_title(
        f"Copy-Move Detection\n{n_kps} keypoints  |  {n_verified} verified matches  |  score {score:.0f}/100",
        color="white", fontsize=10, pad=6,
    )
    axes[1].axis("off")

    colours = plt.cm.Set1(np.linspace(0, 1, max(len(pairs), 1)))
    for idx, (pt1, pt2) in enumerate(pairs[:50]):   # draw at most 50
        c = colours[idx % len(colours)]
        x1, y1 = pt1
        x2, y2 = pt2
        axes[1].plot([x1, x2], [y1, y2], "-", color=c, lw=0.8, alpha=0.7)
        axes[1].plot(x1, y1, "o", color=c, ms=4, alpha=0.9)
        axes[1].plot(x2, y2, "s", color=c, ms=4, alpha=0.9)

    if not pairs:
        axes[1].text(0.5, 0.5, "No copy-move\nmatches found",
                     transform=axes[1].transAxes,
                     ha="center", va="center", fontsize=14,
                     color="#00ff88", fontweight="bold")

    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
