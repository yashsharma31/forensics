from dataclasses import dataclass, field
from PIL import Image


@dataclass
class ForensicResult:
    """Returned by every forensics analyser."""
    score: float          # 0.0–100.0, higher = more suspicious
    visual: Image.Image   # Visual explanation image (same size as input or derived)
    explanation: str      # 1–3 sentence plain-English description of what was found
    details: dict = field(default_factory=dict)  # Layer-specific numeric details
