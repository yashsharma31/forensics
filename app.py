"""
Document Forgery Detection — Multi-Layer Forensics Pipeline
============================================================
Layers:
  1. ELA          — JPEG compression residual heatmap
  2. Noise Map    — Block-level noise inconsistency
  3. FFT Analysis — Printer halftone peak detection
  4. Copy-Move    — SIFT + FLANN + RANSAC cloning detection
  5. JPEG Ghost   — Multi-quality native-quality map
  6. Metadata     — PDF creator / timestamp / DPI flags
"""

import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import sys
import io
import traceback

import fitz               # PyMuPDF
import gradio as gr
import numpy as np
from PIL import Image

# Add project root to path so forensics package is importable
sys.path.insert(0, os.path.dirname(__file__))

from forensics           import ForensicResult
from forensics.ela       import analyse as ela_analyse
from forensics.noise_map import analyse as noise_analyse
from forensics.fft_analysis import analyse as fft_analyse
from forensics.copy_move import analyse as copymove_analyse
from forensics.jpeg_ghost   import analyse as ghost_analyse
from forensics.metadata_check import analyse_bytes as meta_analyse
from forensics.scorer    import compute as compute_verdict, VerdictResult

RENDER_DPI = 150


# ── PDF rendering ─────────────────────────────────────────────────────────────

def pdf_to_page_images(pdf_bytes: bytes) -> list[Image.Image]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    mat = fitz.Matrix(RENDER_DPI / 72, RENDER_DPI / 72)
    pages = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    doc.close()
    return pages


# ── Per-page analysis ─────────────────────────────────────────────────────────

def analyse_page(page_img: Image.Image) -> dict:
    """Run all pixel-level layers on a single page image."""
    results = {}
    for name, fn in [
        ("ela",       ela_analyse),
        ("noise",     noise_analyse),
        ("fft",       fft_analyse),
        ("copy_move", copymove_analyse),
        ("ghost",     ghost_analyse),
    ]:
        try:
            results[name] = fn(page_img)
        except Exception:
            tb = traceback.format_exc()
            dummy_img = Image.new("RGB", (400, 200), (30, 30, 50))
            results[name] = ForensicResult(score=0.0, visual=dummy_img,
                                           explanation=f"Error:\n{tb}")
    return results


# ── Score bar HTML ─────────────────────────────────────────────────────────────

def _score_bar_html(score: float, colour: str, label: str) -> str:
    pct = int(score)
    return f"""
<div style="font-family:monospace;background:#111827;border-radius:10px;padding:12px 16px;margin:8px 0;">
  <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
    <span style="color:#e5e7eb;font-size:13px;font-weight:600;">RISK SCORE</span>
    <span style="color:{colour};font-size:20px;font-weight:800;">{score:.0f} / 100</span>
  </div>
  <div style="background:#1f2937;border-radius:6px;height:14px;overflow:hidden;">
    <div style="width:{pct}%;height:100%;background:{colour};border-radius:6px;
                transition:width 0.4s ease;"></div>
  </div>
  <div style="margin-top:8px;color:{colour};font-size:15px;font-weight:700;letter-spacing:1px;">
    {label}
  </div>
</div>"""


def _breakdown_table_html(verdict: VerdictResult) -> str:
    layer_labels = {
        "ela":       "ELA (JPEG artifact)",
        "noise":     "Noise Inconsistency",
        "fft":       "FFT / Halftone",
        "copy_move": "Copy-Move Cloning",
        "ghost":     "JPEG Ghost",
        "metadata":  "Metadata Flags",
    }
    rows = ""
    for key, label in layer_labels.items():
        raw  = verdict.breakdown.get(key, 0)
        wt   = verdict.weighted.get(key, 0)
        bar_w = int(raw)
        colour = "#f44336" if raw > 60 else "#ff9800" if raw > 30 else "#4caf50"
        rows += f"""
        <tr>
          <td style="padding:5px 10px;color:#9ca3af;font-size:12px;">{label}</td>
          <td style="padding:5px 10px;">
            <div style="display:flex;align-items:center;gap:8px;">
              <div style="background:#1f2937;border-radius:4px;width:100px;height:8px;">
                <div style="width:{bar_w}px;max-width:100px;height:8px;background:{colour};border-radius:4px;"></div>
              </div>
              <span style="color:{colour};font-size:12px;font-weight:600;">{raw:.0f}</span>
            </div>
          </td>
          <td style="padding:5px 10px;color:#6b7280;font-size:12px;">×{wt/max(raw,0.01):.2f} → {wt:.1f}</td>
        </tr>"""
    return f"""
<table style="background:#111827;border-radius:8px;width:100%;border-collapse:collapse;margin-top:6px;">
  <thead>
    <tr style="border-bottom:1px solid #374151;">
      <th style="padding:8px 10px;color:#6b7280;text-align:left;font-size:11px;text-transform:uppercase;">Layer</th>
      <th style="padding:8px 10px;color:#6b7280;text-align:left;font-size:11px;text-transform:uppercase;">Score (0-100)</th>
      <th style="padding:8px 10px;color:#6b7280;text-align:left;font-size:11px;text-transform:uppercase;">Weighted</th>
    </tr>
  </thead>
  <tbody>{rows}</tbody>
</table>"""


def _flag_chips_html(flags: list[dict]) -> str:
    if not flags:
        return '<span style="color:#4caf50;font-size:12px;">No metadata flags</span>'
    colour_map = {"high": "#f44336", "medium": "#ff9800", "low": "#2196f3"}
    chips = ""
    for f in flags:
        col = colour_map.get(f["severity"], "#9e9e9e")
        chips += (f'<span style="background:{col}22;border:1px solid {col};'
                  f'color:{col};border-radius:12px;padding:3px 10px;'
                  f'font-size:11px;margin:2px;display:inline-block;">'
                  f'[{f["severity"].upper()}] {f["label"]}</span>')
    return chips


# ── Main analysis handler ─────────────────────────────────────────────────────

def run_analysis(pdf_file):
    if pdf_file is None:
        return [None] * 5 + ["", "", "Please upload a PDF file first."]

    with open(pdf_file, "rb") as f:
        pdf_bytes = f.read()

    pages = pdf_to_page_images(pdf_bytes)
    if not pages:
        return [None] * 5 + ["", "", "Could not render any pages from this PDF."]

    # Metadata is document-level (not per-page)
    meta_result = meta_analyse(pdf_bytes)

    all_page_verdicts: list[VerdictResult] = []

    # We build one big HTML summary and collect per-page visuals for gallery
    pages_html = ""

    # For the gallery outputs we pick page 1 by default; UI shows a dropdown
    # to switch pages.  We return data for ALL pages but display page 1.
    all_pages_data = []

    for page_num, page_img in enumerate(pages, start=1):
        layer_results = analyse_page(page_img)

        scores = {k: v.score for k, v in layer_results.items()}
        scores["metadata"] = meta_result.score
        verdict = compute_verdict(scores)
        all_page_verdicts.append(verdict)

        all_pages_data.append({
            "page_num":      page_num,
            "page_img":      page_img,
            "layer_results": layer_results,
            "meta_result":   meta_result,
            "verdict":       verdict,
        })

    # Overall verdict = worst page
    worst_verdict = max(all_page_verdicts, key=lambda v: v.total_score)

    # ── Outputs: return visuals for page 1 + summary HTML ──────────────────
    p = all_pages_data[0]
    lr = p["layer_results"]

    ela_img      = lr["ela"].visual
    noise_img    = lr["noise"].visual
    fft_img      = lr["fft"].visual
    copymove_img = lr["copy_move"].visual
    ghost_img    = lr["ghost"].visual

    # Explanations accordion HTML for page 1
    def _exp_row(title: str, result: ForensicResult) -> str:
        colour = "#f44336" if result.score > 60 else "#ff9800" if result.score > 30 else "#4caf50"
        return f"""
<details style="background:#111827;border-radius:8px;margin:4px 0;padding:2px 8px;">
  <summary style="cursor:pointer;padding:8px 4px;color:{colour};font-weight:600;font-size:13px;">
    {title} — score {result.score:.0f}/100
  </summary>
  <p style="color:#d1d5db;font-size:12px;padding:6px 4px;white-space:pre-wrap;">{result.explanation}</p>
</details>"""

    explanations_html = "".join([
        _exp_row("ELA (JPEG Artifacts)",     lr["ela"]),
        _exp_row("Noise Map",                lr["noise"]),
        _exp_row("FFT / Halftone Analysis",  lr["fft"]),
        _exp_row("Copy-Move Detection",      lr["copy_move"]),
        _exp_row("JPEG Ghost",               lr["ghost"]),
        _exp_row("Metadata Forensics",       meta_result),
    ])

    # Score bar for page 1
    v1 = p["verdict"]
    score_html = (
        _score_bar_html(v1.total_score, v1.colour, f"{v1.emoji} {v1.label}  —  Page 1")
        + _breakdown_table_html(v1)
    )

    # Metadata chip strip
    flags = p["meta_result"].details.get("flags", [])
    meta_html = (
        f'<div style="margin:6px 0;"><b style="color:#9ca3af;font-size:12px;">METADATA FLAGS</b><br>'
        + _flag_chips_html(flags) + "</div>"
        + f'<div style="margin-top:8px;color:#6b7280;font-size:11px;">'
        + meta_result.explanation.replace("\n", "<br>") + "</div>"
    )

    # Overall verdict banner (all pages)
    page_scores_list = "  |  ".join(
        f"P{d['page_num']}: {d['verdict'].total_score:.0f}" for d in all_pages_data
    )
    overall_html = f"""
<div style="background:{worst_verdict.colour}18;border:2px solid {worst_verdict.colour};
            border-radius:12px;padding:16px 20px;margin:8px 0;font-family:monospace;">
  <div style="font-size:22px;font-weight:800;color:{worst_verdict.colour};">
    {worst_verdict.emoji} OVERALL VERDICT: {worst_verdict.label}
  </div>
  <div style="color:#d1d5db;font-size:13px;margin-top:6px;">{worst_verdict.summary}</div>
  <div style="color:#6b7280;font-size:11px;margin-top:10px;">
    Per-page scores: {page_scores_list}
  </div>
</div>"""

    return (ela_img, noise_img, fft_img, copymove_img, ghost_img,
            score_html, meta_html, explanations_html, overall_html)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

DARK_CSS = """
body, .gradio-container { background: #0f1117 !important; }
.prose h1, .prose h2, .prose h3 { color: #f9fafb; }
footer { display: none !important; }
"""

with gr.Blocks(title="Document Forgery Detector") as demo:

    gr.Markdown("""
# Document Forgery Detection — Forensics Pipeline
Upload a PDF to run 6 independent forensics layers. Each layer produces a visual explanation of what it found.
> Layers: **ELA** · **Noise Map** · **FFT/Halftone** · **Copy-Move** · **JPEG Ghost** · **Metadata**
""")

    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath", scale=3)
        run_btn   = gr.Button("Run Forensics", variant="primary", scale=1)

    # Overall verdict (top, always visible)
    overall_out = gr.HTML(label="Overall Verdict")

    gr.Markdown("---\n### Page 1 — Layer Visuals")
    gr.Markdown(
        "_Each image shows the original page alongside the forensic analysis output. "
        "Hover over any image to zoom. Bright/red regions indicate anomalies._"
    )

    with gr.Tabs():
        with gr.Tab("ELA — JPEG Artifacts"):
            ela_out = gr.Image(label="ELA Heatmap", type="pil")
            gr.Markdown(
                "**What you're seeing:** Left = original page. Right = ELA heatmap where bright red "
                "means higher JPEG compression residual than surrounding pixels. Forged regions glow."
            )

        with gr.Tab("Noise Map"):
            noise_out = gr.Image(label="Block Noise Map", type="pil")
            gr.Markdown(
                "**What you're seeing:** Left = original. Right = per-block noise sigma heat map. "
                "Red blocks have significantly higher noise than the page average — pasted regions often do."
            )

        with gr.Tab("FFT / Halftone"):
            fft_out = gr.Image(label="FFT Spectrum", type="pil")
            gr.Markdown(
                "**What you're seeing:** Left = original. Centre = log-magnitude FFT (DC centred). "
                "Right = annular search band with detected halftone peaks highlighted yellow. "
                "No peaks = likely never printed."
            )

        with gr.Tab("Copy-Move"):
            copymove_out = gr.Image(label="Copy-Move Map", type="pil")
            gr.Markdown(
                "**What you're seeing:** Left = original. Right = SIFT keypoints with verified "
                "copy-move matches drawn as coloured lines between source and destination. "
                "Lines = evidence of region cloning."
            )

        with gr.Tab("JPEG Ghost"):
            ghost_out = gr.Image(label="JPEG Ghost", type="pil")
            gr.Markdown(
                "**What you're seeing:** Left = original. Centre = amplified ghost map (bright = "
                "high residual, boundary = different JPEG history). Right = per-pixel native quality "
                "map. Colour discontinuities reveal spliced content."
            )

    gr.Markdown("---\n### Scores & Metadata")

    with gr.Row():
        with gr.Column(scale=1):
            score_out = gr.HTML(label="Page 1 Risk Score")
        with gr.Column(scale=1):
            meta_out  = gr.HTML(label="Metadata Flags")

    gr.Markdown("---\n### Layer Explanations (click to expand)")
    explanations_out = gr.HTML(label="Layer Explanations")

    # Wire up
    outputs = [ela_out, noise_out, fft_out, copymove_out, ghost_out,
               score_out, meta_out, explanations_out, overall_out]

    run_btn.click(fn=run_analysis, inputs=[pdf_input], outputs=outputs)
    pdf_input.change(fn=run_analysis, inputs=[pdf_input], outputs=outputs)


if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1", css=DARK_CSS)
