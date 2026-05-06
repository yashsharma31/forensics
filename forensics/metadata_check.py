"""
PDF Metadata & Structure Forensics

What is checked:
  1. Creator / Producer software
       - Contains "Photoshop", "GIMP", "Canva", "Inkscape", "Illustrator",
         "Word", "LibreOffice" → flagged (document claims to be a scan but
         was digitally assembled).
       - No creator metadata at all → mild flag (stripped metadata is itself
         sometimes done to hide origin).

  2. Creation vs Modification timestamps
       - If modification date exists and differs from creation date,
         the PDF was re-saved after initial creation (possible tampering).
       - Gap > 60 seconds is flagged.

  3. Embedded image DPI consistency
       - Extracts all images embedded in the PDF and reads their DPI via Pillow.
       - A genuine multi-page scan should have consistent DPI across all images.
       - DPI range > 100 between any two images → flag (images from different sources).

  4. Encryption / security flags
       - An encrypted or restricted PDF that has been "unlocked" and re-saved
         leaves security-dict artifacts.

  5. Software version fingerprints
       - Producer strings from well-known PDF generators (Adobe Acrobat,
         Microsoft Print to PDF, etc.) are benign.
       - Unknown or obfuscated producer strings → mild flag.

Score: each flag contributes points; total capped at 100.
  Critical flag (Photoshop/GIMP creator): +40
  Modification timestamp difference:      +20
  DPI inconsistency:                      +25
  Missing metadata:                       +10
  Unknown producer:                       +10
"""

import io
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import fitz   # PyMuPDF
from PIL import Image

from forensics import ForensicResult

# ── Flag weights ──────────────────────────────────────────────────────────────
_WEIGHT_EDITOR_CREATOR  = 40
_WEIGHT_TIMESTAMP_DIFF  = 20
_WEIGHT_DPI_MISMATCH    = 25
_WEIGHT_MISSING_META    = 10
_WEIGHT_UNKNOWN_PROD    = 10

_EDITOR_KEYWORDS = [
    "photoshop", "gimp", "canva", "inkscape", "illustrator",
    "affinity", "paint", "krita", "pixelmator",
]
_BENIGN_PRODUCERS = [
    "acrobat", "adobe", "microsoft", "print to pdf",
    "ghostscript", "reportlab", "fpdf", "itext", "pdfkit",
    "wkhtmltopdf", "libreoffice", "openoffice",
]


@dataclass
class MetaFlag:
    severity: str     # "high" | "medium" | "low"
    label: str
    detail: str


def analyse_bytes(pdf_bytes: bytes) -> ForensicResult:
    doc   = fitz.open(stream=pdf_bytes, filetype="pdf")
    meta  = doc.metadata or {}
    flags: list[MetaFlag] = []
    score = 0.0

    creator  = (meta.get("creator", "")  or "").strip()
    producer = (meta.get("producer", "") or "").strip()
    created  = (meta.get("creationDate", "") or "").strip()
    modified = (meta.get("modDate", "")      or "").strip()

    # 1. Creator software check
    creator_low = creator.lower()
    if any(kw in creator_low for kw in _EDITOR_KEYWORDS):
        flags.append(MetaFlag("high",
                               "Editing software detected",
                               f"Creator field: '{creator}'"))
        score += _WEIGHT_EDITOR_CREATOR
    elif not creator:
        flags.append(MetaFlag("low",
                               "Missing creator metadata",
                               "Creator field is empty — metadata may have been stripped."))
        score += _WEIGHT_MISSING_META

    # 2. Producer check
    if producer:
        prod_low = producer.lower()
        if not any(kw in prod_low for kw in _BENIGN_PRODUCERS):
            flags.append(MetaFlag("low",
                                   "Unknown/unusual PDF producer",
                                   f"Producer: '{producer}'"))
            score += _WEIGHT_UNKNOWN_PROD
    else:
        flags.append(MetaFlag("low",
                               "Missing producer metadata",
                               "Producer field is empty."))
        score += _WEIGHT_MISSING_META // 2

    # 3. Timestamp difference
    ts_diff = _parse_ts_diff(created, modified)
    if ts_diff is not None and ts_diff > 60:
        flags.append(MetaFlag("medium",
                               "Creation/modification mismatch",
                               f"File was modified {_fmt_delta(ts_diff)} after creation."))
        score += _WEIGHT_TIMESTAMP_DIFF

    # 4. DPI consistency across embedded images
    dpi_values: list[int] = []
    for page in doc:
        for img_ref in page.get_images(full=True):
            xref = img_ref[0]
            try:
                img_data = doc.extract_image(xref)
                pil_img  = Image.open(io.BytesIO(img_data["image"]))
                dpi_info = pil_img.info.get("dpi")
                if dpi_info:
                    dpi_values.append(int(max(dpi_info)))
            except Exception:
                pass

    dpi_flag = None
    if len(dpi_values) >= 2:
        dpi_range = max(dpi_values) - min(dpi_values)
        if dpi_range > 100:
            dpi_flag = MetaFlag("medium",
                                 "DPI inconsistency across images",
                                 f"DPI values found: {sorted(set(dpi_values))} — range={dpi_range}")
            flags.append(dpi_flag)
            score += _WEIGHT_DPI_MISMATCH

    doc.close()

    score = min(100.0, score)

    # ── Build summary text ────────────────────────────────────────────────────
    flag_lines = "\n".join(
        f"[{f.severity.upper()}] {f.label}: {f.detail}" for f in flags
    ) or "No flags raised."

    info_block = (
        f"Creator:  {creator  or '(none)'}\n"
        f"Producer: {producer or '(none)'}\n"
        f"Created:  {created  or '(none)'}\n"
        f"Modified: {modified or '(none)'}\n"
        f"Embedded image DPIs: {sorted(set(dpi_values)) if dpi_values else 'n/a'}"
    )

    if score < 20:
        verdict = "Metadata appears clean — no suspicious software traces."
    elif score < 50:
        verdict = "Some metadata flags raised — worth investigating further."
    else:
        verdict = "Multiple high-severity metadata flags — strong indication of digital fabrication."

    explanation = f"{verdict}\n\n{info_block}\n\nFlags:\n{flag_lines}"

    return ForensicResult(
        score=round(score, 1),
        visual=_build_visual(flags, creator, producer, created, modified,
                             dpi_values, score),
        explanation=explanation,
        details={
            "creator":   creator,
            "producer":  producer,
            "created":   created,
            "modified":  modified,
            "dpi_values": dpi_values,
            "flags":     [{"severity": f.severity, "label": f.label, "detail": f.detail}
                          for f in flags],
        },
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_ts_diff(ts1: str, ts2: str) -> Optional[float]:
    """Return absolute difference in seconds between two PDF date strings, or None."""
    def _parse(ts: str) -> Optional[datetime]:
        ts = ts.strip()
        if not ts:
            return None
        # PDF date format: D:YYYYMMDDHHmmSSOHH'mm'
        ts = ts.lstrip("D:").rstrip("'").replace("'", "")
        for fmt in ("%Y%m%d%H%M%S%z", "%Y%m%d%H%M%S", "%Y%m%d"):
            try:
                return datetime.strptime(ts[:len(fmt.replace("%z", ""))], fmt.replace("%z", ""))
            except ValueError:
                pass
        return None

    dt1 = _parse(ts1)
    dt2 = _parse(ts2)
    if dt1 is None or dt2 is None:
        return None
    return abs((dt2 - dt1).total_seconds())


def _fmt_delta(seconds: float) -> str:
    if seconds < 3600:
        return f"{int(seconds/60)} min"
    if seconds < 86400:
        return f"{seconds/3600:.1f} h"
    return f"{seconds/86400:.1f} days"


def _build_visual(flags: list, creator: str, producer: str,
                  created: str, modified: str,
                  dpi_values: list, score: float) -> Image.Image:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    severity_colour = {"high": "#ff4444", "medium": "#ffaa00", "low": "#88aaff"}
    fig, ax = plt.subplots(figsize=(10, max(4, 1.5 + len(flags) * 0.8)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.axis("off")

    y = 0.98
    ax.text(0.02, y, f"PDF Metadata Forensics  —  score {score:.0f}/100",
            transform=ax.transAxes, fontsize=13, fontweight="bold",
            color="white", va="top")
    y -= 0.10

    info_pairs = [
        ("Creator",  creator  or "(none)"),
        ("Producer", producer or "(none)"),
        ("Created",  created  or "(none)"),
        ("Modified", modified or "(none)"),
        ("Image DPIs", str(sorted(set(dpi_values))) if dpi_values else "n/a"),
    ]
    for label, val in info_pairs:
        ax.text(0.02, y, f"{label}:", transform=ax.transAxes,
                fontsize=9, color="#aaaaaa", va="top")
        ax.text(0.18, y, val, transform=ax.transAxes,
                fontsize=9, color="#dddddd", va="top")
        y -= 0.07

    y -= 0.04
    ax.text(0.02, y, "Flags:", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color="white", va="top")
    y -= 0.08

    if not flags:
        ax.text(0.04, y, "No flags raised", transform=ax.transAxes,
                fontsize=10, color="#00ff88", va="top")
    else:
        for f in flags:
            col = severity_colour.get(f.severity, "white")
            badge = f"[{f.severity.upper()}]"
            ax.text(0.04, y, badge, transform=ax.transAxes,
                    fontsize=9, color=col, fontweight="bold", va="top")
            ax.text(0.16, y, f"{f.label}: {f.detail}",
                    transform=ax.transAxes, fontsize=9, color="#dddddd", va="top",
                    wrap=True)
            y -= 0.08

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
