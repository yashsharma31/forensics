"""
Weighted Forensics Scorer

Combines the six individual layer scores into a single 0–100 suspicion score
and maps it to a human-readable verdict.

Weights (must sum to 1.0):
  ELA          0.25   — strongest single signal for JPEG splicing
  Noise Map    0.25   — strong signal for pasted regions with different noise
  Copy-Move    0.20   — direct evidence of region cloning
  FFT          0.15   — evidence the page was never physically printed
  JPEG Ghost   0.10   — corroborates ELA with multi-quality view
  Metadata     0.05   — supporting contextual evidence

Verdict thresholds:
  0  – 30   CLEAN         (green)
  31 – 60   SUSPICIOUS    (orange)
  61 – 100  HIGH RISK     (red)
"""

from dataclasses import dataclass

_WEIGHTS = {
    "ela":       0.25,
    "noise":     0.25,
    "copy_move": 0.20,
    "fft":       0.15,
    "ghost":     0.10,
    "metadata":  0.05,
}

assert abs(sum(_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1"


@dataclass
class VerdictResult:
    total_score: float          # 0–100
    label: str                  # "CLEAN" | "SUSPICIOUS" | "HIGH RISK"
    colour: str                 # hex for UI
    emoji: str                  # visual cue
    breakdown: dict[str, float] # layer → raw score
    weighted: dict[str, float]  # layer → weighted contribution
    summary: str                # one-sentence plain-English summary


def compute(scores: dict[str, float]) -> VerdictResult:
    """
    Args:
        scores: dict with keys matching _WEIGHTS keys, values 0–100.
                Missing keys are treated as 0.
    Returns:
        VerdictResult
    """
    weighted_contributions = {}
    total = 0.0
    for layer, weight in _WEIGHTS.items():
        s = float(scores.get(layer, 0.0))
        contribution = s * weight
        weighted_contributions[layer] = round(contribution, 2)
        total += contribution

    total = round(min(100.0, max(0.0, total)), 1)

    if total <= 30:
        label   = "CLEAN"
        colour  = "#00c853"
        emoji   = "✅"
        summary = (f"Overall score {total:.0f}/100 — no significant forensic anomalies detected. "
                   f"The document appears consistent with an authentic source.")
    elif total <= 60:
        label   = "SUSPICIOUS"
        colour  = "#ff9800"
        emoji   = "⚠️"
        summary = (f"Overall score {total:.0f}/100 — moderate forensic signals detected. "
                   f"Further investigation is recommended before trusting this document.")
    else:
        label   = "HIGH RISK"
        colour  = "#f44336"
        emoji   = "🚨"
        summary = (f"Overall score {total:.0f}/100 — strong forensic evidence of manipulation. "
                   f"The document shows multiple indicators of tampering or digital fabrication.")

    return VerdictResult(
        total_score=total,
        label=label,
        colour=colour,
        emoji=emoji,
        breakdown={k: round(float(scores.get(k, 0.0)), 1) for k in _WEIGHTS},
        weighted=weighted_contributions,
        summary=summary,
    )
