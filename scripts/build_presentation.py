"""Build the ENSTA Bretagne SOIA Group 8 academic presentation (15 slides, 16:9).

Reproducibly generates custom visual assets in ``docs/slides_assets/`` (if missing
or requested via ``--regen-assets``) and builds:
    docs/SOIA_Group8_Foundation_Models_RealWaste.pptx

Usage:
    uv run python scripts/build_presentation.py
    uv run python scripts/build_presentation.py --regen-assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "realwaste-main" / "RealWaste"
OUTPUTS_DIR = ROOT / "experiments" / "outputs"
EXP3_DIR = OUTPUTS_DIR / "exp_003_lora_dinov3_base"
ASSETS_DIR = ROOT / "docs" / "slides_assets"
PPTX_PATH = ROOT / "docs" / "SOIA_Group8_Foundation_Models_RealWaste.pptx"

# ---------------------------------------------------------------------------
# Eco-Tech Academic Palette
# ---------------------------------------------------------------------------
NAVY = RGBColor(0x0F, 0x17, 0x2A)        # Deep Navy (#0F172A)
NAVY_MID = RGBColor(0x1E, 0x29, 0x3B)    # Slate Dark (#1E293B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)    # Off-White (#F8FAFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
EMERALD = RGBColor(0x05, 0x96, 0x69)     # Primary Highlight (#059669)
EMERALD_LIGHT = RGBColor(0xD1, 0xFA, 0xE5)
TEAL = RGBColor(0x0D, 0x94, 0x88)        # Secondary Accent (#0D9488)
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_LIGHT = RGBColor(0xDB, 0xEA, 0xFE)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
ROSE = RGBColor(0xDC, 0x26, 0x26)
ROSE_LIGHT = RGBColor(0xFE, 0xE2, 0xE2)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)
PURPLE_LIGHT = RGBColor(0xED, 0xE9, 0xFE)
SLATE_TEXT = RGBColor(0x33, 0x41, 0x55)  # Body text (#334155)
SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B) # Subtitles/captions (#64748B)
BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)
DARK_TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)

FONT_FAMILY = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ---------------------------------------------------------------------------
# Visual Asset Generation
# ---------------------------------------------------------------------------
def ensure_assets(force: bool = False) -> None:
    """Generate high-DPI figures in docs/slides_assets/ if missing or forced."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    grid_path = ASSETS_DIR / "realwaste_grid.png"
    triptych_path = ASSETS_DIR / "explainability_triptych.png"
    err_path = ASSETS_DIR / "error_analysis.png"
    bench_path = ASSETS_DIR / "benchmark_comparison_clean.png"

    if (
        not force
        and grid_path.is_file()
        and triptych_path.is_file()
        and err_path.is_file()
        and bench_path.is_file()
    ):
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from app.inference import REALWASTE_CLASSES, load_vision_classifier

    # 1. RealWaste 3x3 grid
    if force or not grid_path.is_file():
        fig, axes = plt.subplots(3, 3, figsize=(9, 9), dpi=200)
        fig.patch.set_facecolor("#F8FAFC")
        for idx, cls in enumerate(REALWASTE_CLASSES):
            ax = axes[idx // 3, idx % 3]
            imgs = sorted((DATASET_DIR / cls).glob("*.jpg"))
            sample_path = imgs[min(15, len(imgs) - 1)]
            ax.imshow(Image.open(sample_path).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(1.2)
            short_name = cls.replace("Miscellaneous Trash", "Misc. Trash").replace(
                "Textile Trash", "Textile"
            )
            ax.set_title(
                f"{short_name} ({len(imgs)})",
                fontsize=12,
                fontweight="bold",
                color="#0F172A",
                pad=6,
            )
        plt.tight_layout(pad=1.0)
        fig.savefig(grid_path, dpi=200, bbox_inches="tight", facecolor="#F8FAFC")
        plt.close(fig)

    # 2. Explainability triptych using DINOv3 + LoRA
    if force or not triptych_path.is_file():
        clf = load_vision_classifier("dinov3_lora")
        sample_glass = sorted((DATASET_DIR / "Glass").glob("*.jpg"))[20]
        orig_img = Image.open(sample_glass).convert("RGB")
        res = clf.predict(
            orig_img,
            confidence_threshold=0.70,
            return_explainability=True,
            saliency_alpha=0.52,
        )
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), dpi=220)
        fig.patch.set_facecolor("#F8FAFC")
        panels = [
            (orig_img, f"1. Original Image\nPred: {res.predicted_class} ({res.confidence*100:.1f}%)"),
            (res.saliency_overlay, "2. CLS-Patch Saliency\n(Focuses on object, ignores background)"),
            (res.pca_rgb, "3. Patch PCA RGB (14×14)\n(Emergent segmentation, 0 masks!)"),
        ]
        for ax, (im, title) in zip(axes, panels):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(1.5)
            ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
        plt.tight_layout(pad=1.2)
        fig.savefig(triptych_path, dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
        plt.close(fig)

    # 3. Error Analysis (3 real misclassified test images)
    if force or not err_path.is_file():
        eval_data = json.loads((EXP3_DIR / "eval_metrics.json").read_text(encoding="utf-8"))
        misc = eval_data["misclassified"]
        chosen_paths = [
            "realwaste-main/RealWaste/Food Organics/Food Organics_280.jpg",
            "realwaste-main/RealWaste/Plastic/Plastic_251.jpg",
            "realwaste-main/RealWaste/Miscellaneous Trash/Miscellaneous Trash_342.jpg",
        ]
        chosen = [m for p in chosen_paths for m in misc if m["path"] == p]
        notes = [
            "Citrus covered in grass &\nleaves mimics vegetation",
            "Plastic cap closely\nresembles a metal cap",
            "Low confidence (47.1%)\n→ Caught by manual-sort alert!",
        ]
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=220)
        fig.patch.set_facecolor("#F8FAFC")
        for ax, item, note in zip(axes, chosen, notes):
            im = Image.open(ROOT / item["path"]).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            is_high = item["confidence"] >= 0.70
            for spine in ax.spines.values():
                spine.set_edgecolor("#DC2626" if is_high else "#D97706")
                spine.set_linewidth(2.2)
            t_lbl = item["true_label"].replace("Miscellaneous Trash", "Misc. Trash")
            p_lbl = item["pred_label"].replace("Miscellaneous Trash", "Misc. Trash")
            ax.set_title(
                f"True: {t_lbl}\nPred: {p_lbl} ({item['confidence']*100:.1f}%)",
                fontsize=10.5,
                fontweight="bold",
                color="#991B1B" if is_high else "#92400E",
                pad=6,
            )
            ax.set_xlabel(note, fontsize=9.8, color="#334155", labelpad=6)
        plt.tight_layout(pad=1.2)
        fig.savefig(err_path, dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
        plt.close(fig)

    # 4. Clean Slide-Ready Benchmark Comparison (non-overlapping scatter labels)
    if force or not bench_path.is_file():
        summary = json.loads((OUTPUTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
        lit = summary["literature_baseline"]
        models_by_name = {m["experiment_name"]: m for m in summary["models"]}

        entries = [
            ("CLIP\nZero-Shot", models_by_name["exp_001_clip_zeroshot"]["test_accuracy"] * 100, 0.0, "#64748B"),
            ("InceptionV3\n(MDPI 2023)", lit["test_accuracy"] * 100, lit["trainable_params"] / 1e6, "#D97706"),
            ("DINOv2\nFrozen", models_by_name["exp_002_frozen_dinov2_base"]["test_accuracy"] * 100, models_by_name["exp_002_frozen_dinov2_base"]["trainable_params"] / 1e6, "#2563EB"),
            ("DINOv3\nFrozen", models_by_name["exp_000_frozen_dinov3_base"]["test_accuracy"] * 100, models_by_name["exp_000_frozen_dinov3_base"]["trainable_params"] / 1e6, "#0D9488"),
            ("DINOv3\n+ LoRA (r=8)", models_by_name["exp_003_lora_dinov3_base"]["test_accuracy"] * 100, models_by_name["exp_003_lora_dinov3_base"]["trainable_params"] / 1e6, "#059669"),
        ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})
        fig.patch.set_facecolor("#FFFFFF")

        # Left subplot: Accuracy bar chart
        names = [e[0] for e in entries]
        accs = [e[1] for e in entries]
        colors = [e[3] for e in entries]
        x = list(range(len(entries)))
        bars = ax1.bar(x, accs, color=colors, width=0.58, edgecolor="#0F172A", linewidth=0.6, zorder=3)
        ax1.axhline(lit["test_accuracy"] * 100, color="#D97706", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
        ax1.set_ylim(58, 102)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=10, fontweight="bold", color="#0F172A")
        ax1.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold", color="#0F172A")
        ax1.set_title("Test Accuracy on RealWaste (n = 476)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
        ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        for bar, acc in zip(bars, accs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                acc + 0.85,
                f"{acc:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color="#0F172A",
            )

        # Right subplot: Accuracy vs Trainable Parameters (log-ish / symlog scale with clean non-overlapping callouts)
        # Plot x = trainable params in Millions (use 0.05 floor for 0M CLIP on log axis or linear-ish symlog)
        x_vals = [0.02 if e[2] == 0 else e[2] for e in entries]
        ax2.set_xscale("log")
        for (lbl, acc, params_m, col), xv in zip(entries, x_vals):
            ax2.scatter(xv, acc, s=160 if "LoRA" in lbl else 120, color=col, edgecolor="#0F172A", linewidth=1.0, zorder=4)

        # Carefully spaced, zero-collision annotations
        offsets = {
            "CLIP\nZero-Shot": (14, -4, "left"),
            "InceptionV3\n(MDPI 2023)": (-14, -22, "right"),
            "DINOv2\nFrozen": (-16, -24, "right"),
            "DINOv3\nFrozen": (16, -16, "left"),
            "DINOv3\n+ LoRA (r=8)": (16, 6, "left"),
        }
        short_labels = {
            "CLIP\nZero-Shot": "CLIP Zero-Shot\n(0M, 68.07%)",
            "InceptionV3\n(MDPI 2023)": "InceptionV3 2023\n(21.8M, 89.19%)",
            "DINOv2\nFrozen": "DINOv2 Frozen\n(0.53M, 94.12%)",
            "DINOv3\nFrozen": "DINOv3 Frozen\n(0.53M, 95.17%)",
            "DINOv3\n+ LoRA (r=8)": "DINOv3 + LoRA\n(0.82M, 96.43%)",
        }
        for (lbl, acc, _, col), xv in zip(entries, x_vals):
            dx, dy, ha = offsets[lbl]
            ax2.annotate(
                short_labels[lbl],
                xy=(xv, acc),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=9.2,
                fontweight="bold" if "LoRA" in lbl else "normal",
                color="#0F172A",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.9),
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=col, lw=0.9, alpha=0.95),
                zorder=5,
            )

        ax2.set_xlim(0.012, 45)
        ax2.set_ylim(63, 102)
        ax2.set_xticks([0.02, 0.5, 1.0, 10.0, 21.8])
        ax2.set_xticklabels(["0 (ZS)", "0.5M", "1M", "10M", "21.8M"], fontsize=9.5, color="#334155")
        ax2.set_xlabel("Trainable Parameters (Log Scale)", fontsize=11, fontweight="bold", color="#0F172A")
        ax2.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold", color="#0F172A")
        ax2.set_title("Accuracy vs. Parameter Efficiency (26× Fewer Params)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
        ax2.grid(True, linestyle=":", alpha=0.5, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        plt.tight_layout(pad=1.6)
        fig.savefig(bench_path, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Slide Helper Primitives
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: int = 15,
    bold: bool = False,
    color: RGBColor = SLATE_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT_FAMILY
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str] | str],
    font_size: int = 15,
    color: RGBColor = SLATE_TEXT,
    bullet_color: RGBColor = EMERALD,
    space_after: int = 8,
):
    """Add clean bullet list. Each item can be 'text' or ('Bold lead', ' rest of text')."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15

        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT_FAMILY
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_FAMILY
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY

            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_FAMILY
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = item
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    add_frame: bool = False,
):
    """Insert an image centered inside (box_left, box_top, box_w, box_h) preserving aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_ratio = iw / ih
    box_ratio = box_w / box_h

    if img_ratio > box_ratio:
        w = box_w
        h = box_w / img_ratio
    else:
        h = box_h
        w = box_h * img_ratio

    left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0

    if add_frame:
        add_rect(
            slide,
            left - 0.05,
            top - 0.05,
            w + 0.10,
            h + 0.10,
            fill_color=WHITE,
            border_color=BORDER_LIGHT,
            border_pt=1.0,
            rounded=False,
        )

    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), Inches(w), Inches(h))


def add_header_and_footer(
    slide,
    section_tag: str,
    title: str,
    subtitle: str | None,
    slide_num: int,
    total_slides: int = 15,
) -> None:
    """Consistent Eco-Tech Academic chrome for all light content slides."""
    set_slide_bg(slide, BG_LIGHT)
    # Top slim accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill_color=EMERALD)

    # Section tag pill (dynamic width so long section tags never wrap or clip)
    pill_w = max(2.75, len(section_tag) * 0.098 + 0.52)
    pill = add_rect(slide, 0.55, 0.25, pill_w, 0.30, fill_color=EMERALD_LIGHT, rounded=True)
    pill.adjustments[0] = 0.45
    add_textbox(
        slide, 0.63, 0.26, pill_w - 0.16, 0.28,
        section_tag.upper(), font_size=10, bold=True, color=EMERALD, valign=MSO_ANCHOR.MIDDLE
    )

    # Slide title
    add_textbox(
        slide, 0.55, 0.58, 12.2, 0.50,
        title, font_size=26, bold=True, color=NAVY
    )
    if subtitle:
        add_textbox(
            slide, 0.55, 1.05, 12.2, 0.34,
            subtitle, font_size=14, color=SLATE_MUTED
        )

    # Subtle divider line
    line_y = 1.42 if subtitle else 1.15
    add_rect(slide, 0.55, line_y, 12.23, 0.015, fill_color=BORDER_LIGHT)

    # Footer
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=BORDER_LIGHT)
    add_textbox(
        slide, 0.55, 7.10, 9.5, 0.30,
        "SmartSort AI  ·  ENSTA Bretagne SOIA — Group 8 (Colin Ghanem & Mohammad Swaydan)",
        font_size=10, color=SLATE_MUTED
    )
    add_textbox(
        slide, 11.4, 7.10, 1.38, 0.30,
        f"{slide_num} / {total_slides}",
        font_size=10, bold=True, color=NAVY, align=PP_ALIGN.RIGHT
    )


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor = EMERALD,
    bg_color: RGBColor = WHITE,
    value_size: int = 30,
):
    add_rect(slide, left, top, width, height, fill_color=bg_color, border_color=BORDER_LIGHT, border_pt=1.0, rounded=True)
    add_rect(slide, left + 0.04, top + 0.06, 0.08, height - 0.12, fill_color=accent)
    add_textbox(
        slide, left + 0.22, top + 0.06, width - 0.30, height * 0.46,
        value, font_size=value_size, bold=True, color=accent, valign=MSO_ANCHOR.MIDDLE
    )
    add_textbox(
        slide, left + 0.22, top + height * 0.54, width - 0.30, height * 0.42,
        label, font_size=11.5, color=SLATE_TEXT, valign=MSO_ANCHOR.TOP, line_spacing=1.08
    )


def add_arrow_right(slide, left: float, top: float, width: float = 0.32, height: float = 0.26, color: RGBColor = EMERALD):
    arr = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    return arr


# ---------------------------------------------------------------------------
# Slide Builders (15 Slides)
# ---------------------------------------------------------------------------
def build_slide_01_title(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)

    # Decorative emerald accent bars
    add_rect(slide, 0, 0, 0.22, 7.5, fill_color=EMERALD)
    add_rect(slide, 0.22, 0, 0.06, 7.5, fill_color=TEAL)

    # Top institution badge
    pill = add_rect(slide, 0.85, 0.72, 5.2, 0.40, fill_color=NAVY_MID, border_color=TEAL, border_pt=1.0, rounded=True)
    pill.adjustments[0] = 0.45
    add_textbox(
        slide, 1.00, 0.74, 4.9, 0.36,
        "ENSTA BRETAGNE · SOIA · GROUP 8 · TOPIC 5",
        font_size=12, bold=True, color=EMERALD_LIGHT, valign=MSO_ANCHOR.MIDDLE
    )

    # Main Title
    add_textbox(
        slide, 0.85, 1.45, 11.4, 1.45,
        "SmartSort AI\nFoundation Models for Real-World Waste Sorting",
        font_size=40, bold=True, color=WHITE, line_spacing=1.15
    )

    # Subtitle
    add_textbox(
        slide, 0.85, 3.12, 10.5, 0.65,
        "Comparing DINOv3, DINOv2, CLIP Zero-Shot & LoRA on the RealWaste Industrial Benchmark",
        font_size=19, color=DARK_TEXT_MUTED
    )

    # Authors card
    add_rect(slide, 0.85, 4.05, 5.6, 1.15, fill_color=NAVY_MID, border_color=EMERALD, border_pt=1.2, rounded=True)
    add_textbox(
        slide, 1.08, 4.18, 5.2, 0.34,
        "PRESENTED BY", font_size=11, bold=True, color=EMERALD
    )
    add_textbox(
        slide, 1.08, 4.50, 5.2, 0.55,
        "Colin Ghanem  &  Mohammad Swaydan", font_size=20, bold=True, color=WHITE
    )

    # Right-side highlight KPIs
    add_rect(slide, 6.95, 4.05, 5.55, 1.15, fill_color=NAVY_MID, border_color=TEAL, border_pt=1.0, rounded=True)
    kpis = [("96.43%", "Test Accuracy\n(DINOv3 + LoRA)"), ("+7.24 pts", "Over 2023\nCNN Baseline"), ("0.95%", "Trainable\nParameters")]
    for i, (val, lbl) in enumerate(kpis):
        x = 7.12 + i * 1.80
        add_textbox(slide, x, 4.16, 1.72, 0.48, val, font_size=24, bold=True, color=EMERALD_LIGHT, align=PP_ALIGN.CENTER)
        add_textbox(slide, x, 4.66, 1.72, 0.45, lbl, font_size=11, color=DARK_TEXT_MUTED, align=PP_ALIGN.CENTER)

    # Required ENSTA Bretagne Links Bar (Dataset + Code)
    add_rect(slide, 0.85, 5.68, 11.65, 1.15, fill_color=NAVY_MID, border_color=SLATE_MUTED, border_pt=0.8, rounded=True)
    add_textbox(
        slide, 1.08, 5.78, 11.2, 0.30,
        "PROJECT RESOURCES (REPRODUCIBLE BENCHMARK & LIVE DEMO)",
        font_size=11, bold=True, color=TEAL_LIGHT
    )
    add_textbox(
        slide, 1.08, 6.10, 11.2, 0.32,
        "Dataset (RealWaste, UCI ID 908):  https://github.com/sam-single/realwaste",
        font_size=13, color=WHITE
    )
    add_textbox(
        slide, 1.08, 6.42, 11.2, 0.32,
        "Code & Reproducible Package:      [Code Repository / Moodle ZIP Link]",
        font_size=13, color=EMERALD_LIGHT
    )

    add_notes(
        slide,
        """[Colin — ~0:45]
Hello everyone! I'm Colin Ghanem, and together with Mohammad Swaydan, we are Group 8 presenting Topic 5: Foundation Models.
Our project is called SmartSort AI: using modern vision foundation models — DINOv3, DINOv2, CLIP, and LoRA — to classify real-world industrial waste on the RealWaste dataset.
On this slide you have the direct link to the public RealWaste dataset and our code repository.
In the next 14 minutes, we'll walk through the industrial problem, how these models work, our benchmark results reaching 96.43% accuracy, and then we'll finish with a 4-minute live Streamlit demo."""
    )


def build_slide_02_context(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "01 · Context & Problem",
        "Why Automated Waste Sorting Needs Foundation Models",
        "Real-world recycling plants face messy objects, high labeling costs, and strict purity targets.",
        slide_num=2,
    )

    # Left Card: Industrial Challenge
    add_rect(slide, 0.55, 1.62, 5.95, 3.45, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_rect(slide, 0.55, 1.62, 5.95, 0.48, fill_color=NAVY)
    add_textbox(slide, 0.75, 1.68, 5.5, 0.36, "The Real-World Recycling Challenge", font_size=16, bold=True, color=WHITE)
    add_bullets(
        slide, 0.72, 2.25, 5.60, 2.70,
        [
            ("Manual sorting is slow & risky: ", "workers face repetitive, hazardous conditions."),
            ("Objects are messy: ", "crushed cans, dirty plastics, and torn cardboard."),
            ("Labeling is expensive: ", "annotating thousands of photos per plant does not scale."),
            ("Standard CNNs struggle: ", "they need huge labeled datasets and act like black boxes."),
        ],
        font_size=15, bullet_color=AMBER, space_after=10,
    )

    # Right Card: Our Solution
    add_rect(slide, 6.83, 1.62, 5.95, 3.45, fill_color=WHITE, border_color=EMERALD, border_pt=1.5, rounded=True)
    add_rect(slide, 6.83, 1.62, 5.95, 0.48, fill_color=EMERALD)
    add_textbox(slide, 7.03, 1.68, 5.5, 0.36, "Our Goal with SmartSort AI", font_size=16, bold=True, color=WHITE)
    add_bullets(
        slide, 7.00, 2.25, 5.60, 2.70,
        [
            ("Reuse pretrained knowledge: ", "start from foundation models trained on 1.69B images."),
            ("Adapt cheaply with LoRA: ", "train less than 1% of parameters on a single GPU."),
            ("Beat the 2023 CNN baseline: ", "jump from 89.2% (21.8M params) to 96.4%."),
            ("Make it safe & transparent: ", "add visual explanations and a manual-sort alert."),
        ],
        font_size=15, bullet_color=EMERALD, space_after=10,
    )

    # Bottom Native Pipeline Diagram
    add_textbox(slide, 0.55, 5.28, 12.2, 0.32, "SMARTSORT AI — END-TO-END WORKFLOW", font_size=12, bold=True, color=SLATE_MUTED)
    steps = [
        ("1. Waste Photo", "524×524 RGB\nfrom facility", NAVY_MID, WHITE),
        ("2. Foundation Model", "DINOv3 ViT-B/16\n+ LoRA (r=8)", EMERALD, WHITE),
        ("3. Sorting Decision", "9 waste classes\n→ French bin", TEAL, WHITE),
        ("4. Safety & XAI", "Confidence alert\n+ Saliency & PCA", BLUE, WHITE),
    ]
    box_w = 2.68
    gap = 0.50
    for i, (head, desc, bg, fg) in enumerate(steps):
        x = 0.55 + i * (box_w + gap)
        add_rect(slide, x, 5.65, box_w, 1.15, fill_color=bg, rounded=True)
        add_textbox(slide, x + 0.12, 5.73, box_w - 0.24, 0.34, head, font_size=14, bold=True, color=fg, align=PP_ALIGN.CENTER)
        add_textbox(slide, x + 0.12, 6.08, box_w - 0.24, 0.62, desc, font_size=12, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            add_arrow_right(slide, x + box_w + 0.09, 6.09, 0.32, 0.26, color=SLATE_MUTED)

    add_notes(
        slide,
        """[Colin — ~1:15]
Why does waste sorting matter? In real recycling centers, sorting by hand is slow, tiring, and hazardous.
And automating it is tricky because real trash is crushed, dirty, and irregular — not clean product photos.
Classic supervised CNNs can classify waste, like the 2023 RealWaste InceptionV3 baseline at 89.2%, but they require training tens of millions of parameters on thousands of labeled images, and they give no explanation when they make a mistake.
Our goal with SmartSort AI is simple: leverage pretrained vision foundation models, adapt them cheaply with LoRA, beat the 2023 baseline by a wide margin, and add built-in explainability and uncertainty alerts so an operator knows when to step in."""
    )


def build_slide_03_models(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "02 · Foundation Models",
        "How Our Chosen Foundation Models Work",
        "Three complementary building blocks: self-supervised vision, image-text alignment, and lightweight adaptation.",
        slide_num=3,
    )

    cards = [
        (
            "DINOv2 & DINOv3 (Meta)",
            "Self-Supervised Vision Transformer",
            EMERALD,
            EMERALD_LIGHT,
            [
                ("No labels needed: ", "learns via student-teacher self-distillation."),
                ("Massive scale: ", "DINOv3 trained on 1.69B images (LVD-1689M)."),
                ("Patch tokens (14×14): ", "naturally capture object shape and material texture."),
                ("Our role: ", "main visual backbone (frozen or LoRA-adapted)."),
            ],
            "Best for fine visual texture\n(glass vs. plastic vs. metal)",
        ),
        (
            "CLIP (OpenAI)",
            "Contrastive Image-Text Model",
            BLUE,
            BLUE_LIGHT,
            [
                ("Shared space: ", "aligns images and text captions together."),
                ("Zero-shot ready: ", "classifies new categories using text prompts only."),
                ("Zero training images: ", "no RealWaste fine-tuning required."),
                ("Our role: ", "zero-shot baseline & open-vocabulary demo duel."),
            ],
            "Great for unseen prompts,\nweaker on messy landfill trash",
        ),
        (
            "PEFT / LoRA (r = 8)",
            "Low-Rank Adaptation",
            PURPLE,
            PURPLE_LIGHT,
            [
                ("Keep 99% frozen: ", "preserves DINOv3's rich pretrained knowledge."),
                ("Tiny adapter matrices: ", "injects rank-8 updates into attention (q_proj, v_proj)."),
                ("Ultra frugal: ", "only 823K trainable params (0.95% of 86.5M)."),
                ("Our role: ", "adapts DINOv3 to RealWaste without overfitting."),
            ],
            "Adapter size is just ~3 MB\ninstead of 350 MB full model",
        ),
    ]

    w = 3.85
    gap = 0.34
    for i, (title, sub, accent, tint, bullets, footer_note) in enumerate(cards):
        x = 0.55 + i * (w + gap)
        add_rect(slide, x, 1.62, w, 5.15, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
        add_rect(slide, x, 1.62, w, 0.82, fill_color=accent)
        add_textbox(slide, x + 0.16, 1.68, w - 0.32, 0.36, title, font_size=17, bold=True, color=WHITE)
        add_textbox(slide, x + 0.16, 2.04, w - 0.32, 0.30, sub, font_size=12, color=tint)
        add_bullets(slide, x + 0.16, 2.58, w - 0.32, 3.15, bullets, font_size=14, bullet_color=accent, space_after=10)
        # Bottom takeaway pill inside card
        add_rect(slide, x + 0.16, 5.88, w - 0.32, 0.72, fill_color=tint, rounded=True)
        add_textbox(slide, x + 0.24, 5.93, w - 0.48, 0.62, footer_note, font_size=12, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_notes(
        slide,
        """[Mohammad — ~1:30]
Let's look at how our three building blocks work in simple terms.
First, DINOv2 and DINOv3 from Meta. Unlike classic models trained on human labels, DINO learns by itself using student-teacher self-distillation on up to 1.69 billion images. It splits an image into 14 by 14 patches, so each patch naturally encodes material texture and object geometry.
Second, CLIP from OpenAI. CLIP connects images and text in the same space. That lets us do zero-shot classification — just writing text prompts for each waste class with zero training images.
Third, LoRA, or Low-Rank Adaptation. Instead of updating all 86 million parameters of DINOv3 — which would overfit on 3,800 images — we freeze the backbone and add tiny rank-8 adapter matrices inside the attention layers. We train less than 1% of the weights, keeping the adapter lightweight and preventing catastrophic forgetting."""
    )


def build_slide_04_dataset(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "03 · Dataset",
        "RealWaste: Real Industrial Landfill Imagery",
        "Collected at Whyte's Gully Waste Facility (Australia) — Single et al., MDPI Information 2023 (CC BY-NC-SA 4.0).",
        slide_num=4,
    )

    # Left: 3x3 real image grid
    add_picture_fit(slide, ASSETS_DIR / "realwaste_grid.png", 0.55, 1.56, 5.35, 5.30, add_frame=True)

    # Right top: 4 compact KPI tiles (2x2)
    add_kpi_card(slide, 6.20, 1.60, 3.15, 1.05, "4,752", "Real waste photos\n(0 corrupted files)", accent=NAVY, value_size=28)
    add_kpi_card(slide, 9.60, 1.60, 3.18, 1.05, "9 Classes", "524 × 524 px JPEG RGB\n(1 object per image)", accent=EMERALD, value_size=28)
    add_kpi_card(slide, 6.20, 2.82, 3.15, 1.05, "2.90×", "Class imbalance ratio\nPlastic (921) vs Textile (318)", accent=AMBER, value_size=28)
    add_kpi_card(slide, 9.60, 2.82, 3.18, 1.05, "80 / 10 / 10", "Stratified split (seed=42)\n3,800 / 476 / 476 images", accent=TEAL, value_size=26)

    # Right bottom: Dataset quality & key observations card
    add_rect(slide, 6.20, 4.08, 6.58, 2.75, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 6.42, 4.20, 6.2, 0.34, "Why RealWaste Is a Tough & Realistic Benchmark", font_size=16, bold=True, color=NAVY)
    add_bullets(
        slide, 6.42, 4.62, 6.2, 2.10,
        [
            ("Authentic waste: ", "taken directly inside an active Australian landfill site."),
            ("Tricky catch-all class: ", "Miscellaneous Trash (495) mixes composite & odd items."),
            ("Metric discipline: ", "we track Macro-F1 alongside accuracy to handle imbalance."),
            ("Clean audit: ", "verified 100% readable RGB files, no duplicates across splits."),
        ],
        font_size=14, bullet_color=EMERALD, space_after=9,
    )

    add_notes(
        slide,
        """[Colin — ~1:00]
Here is the dataset we used: RealWaste, published by Single and colleagues in MDPI Information in 2023 under a Creative Commons license.
Every single one of the 4,752 photos was captured at the Whyte's Gully Waste Facility in Australia, across 9 real waste classes at 524 by 524 resolution.
As you can see on the left, these are not stock photos — we have crushed metal cans, soiled food scraps, torn cardboard, and a tricky catch-all class called Miscellaneous Trash.
There is also a 2.9× class imbalance, from 921 Plastic photos down to 318 Textile photos. That's why we evaluate using Macro-F1 in addition to overall accuracy."""
    )


def build_slide_05_methodology(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "04 · Methodology",
        "Leak-Free Protocol & Lightweight Adaptation Pipeline",
        "Strict 80/10/10 split before any augmentation — ensuring 100% honest evaluation on unseen test images.",
        slide_num=5,
    )

    # Top: Anti-Leakage Split Diagram
    add_rect(slide, 0.55, 1.58, 12.23, 2.08, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 0.78, 1.68, 11.8, 0.32, "1. ANTI-LEAKAGE DATA PROTOCOL (STRATIFIED SPLIT BEFORE AUGMENTATION)", font_size=12, bold=True, color=EMERALD)

    # Raw box
    add_rect(slide, 0.78, 2.15, 2.25, 1.22, fill_color=NAVY, rounded=True)
    add_textbox(slide, 0.88, 2.25, 2.05, 0.34, "RealWaste Raw", font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(slide, 0.88, 2.60, 2.05, 0.65, "4,752 images\n9 classes", font_size=13, color=DARK_TEXT_MUTED, align=PP_ALIGN.CENTER)

    add_arrow_right(slide, 3.13, 2.62, 0.34, 0.28, color=EMERALD)

    # Split box
    add_rect(slide, 3.57, 2.15, 2.25, 1.22, fill_color=EMERALD_LIGHT, border_color=EMERALD, border_pt=1.5, rounded=True)
    add_textbox(slide, 3.65, 2.25, 2.09, 0.34, "Stratified Split", font_size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_textbox(slide, 3.65, 2.60, 2.09, 0.65, "80 / 10 / 10\nseed = 42", font_size=13, bold=True, color=EMERALD, align=PP_ALIGN.CENTER)

    add_arrow_right(slide, 5.92, 2.62, 0.34, 0.28, color=EMERALD)

    # Train branch
    add_rect(slide, 6.38, 2.08, 6.18, 0.64, fill_color=TEAL_LIGHT, border_color=TEAL, border_pt=1.0, rounded=True)
    add_textbox(slide, 6.52, 2.14, 5.90, 0.52, "Train (80% · 3,800 imgs)  →  Augmentation ONLY here (on-the-fly for LoRA; balanced 10.8K for Frozen)", font_size=12, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)

    # Val / Test branch
    add_rect(slide, 6.38, 2.82, 6.18, 0.64, fill_color=AMBER_LIGHT, border_color=AMBER, border_pt=1.0, rounded=True)
    add_textbox(slide, 6.52, 2.88, 5.90, 0.52, "Val (10% · 476) & Test (10% · 476)  →  100% untouched original photos (ZERO leakage)", font_size=12, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)

    # Bottom: Architecture comparison (Frozen MLP vs PEFT LoRA)
    add_rect(slide, 0.55, 3.88, 12.23, 2.98, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 0.78, 3.98, 11.8, 0.32, "2. MODEL ARCHITECTURE: FROZEN BACKBONE VS. PEFT LoRA (r = 8)", font_size=12, bold=True, color=BLUE)

    # Architecture flow boxes
    arch_boxes = [
        ("Input Image", "224 × 224 RGB\nImageNet norm", NAVY_MID, WHITE, 1.95),
        ("DINOv3 ViT-B/16", "85.7M params\n+ LoRA r=8 (q,v)\n295K adapter params", EMERALD, WHITE, 2.95),
        ("MLP Projector", "768 → 512 → 256\nGELU + LayerNorm\n528K params", BLUE, WHITE, 2.75),
        ("Classifier + XAI", "9 classes (Softmax)\n256-D k-NN + Entropy\nTotal: 823K (0.95%)", PURPLE, WHITE, 2.80),
    ]
    cur_x = 0.78
    for i, (h, d, bg, fg, bw) in enumerate(arch_boxes):
        add_rect(slide, cur_x, 4.42, bw, 1.48, fill_color=bg, rounded=True)
        add_textbox(slide, cur_x + 0.10, 4.50, bw - 0.20, 0.34, h, font_size=14, bold=True, color=fg, align=PP_ALIGN.CENTER)
        add_textbox(slide, cur_x + 0.10, 4.86, bw - 0.20, 0.96, d, font_size=12, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(arch_boxes) - 1:
            add_arrow_right(slide, cur_x + bw + 0.08, 5.02, 0.28, 0.24, color=SLATE_MUTED)
        cur_x += bw + 0.44

    # Bottom training recipe strip
    add_textbox(
        slide, 0.78, 6.12, 11.8, 0.58,
        "Training recipe: AdamW · Cosine LR schedule · Label smoothing (0.10) · Early stopping on Val · Hardware: Single NVIDIA RTX 3070 (8 GB VRAM)",
        font_size=13, bold=True, color=SLATE_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(
        slide,
        """[Mohammad — ~1:15]
Before running any experiment, we enforced one golden rule: split first, augment second.
We split the 4,752 raw images 80/10/10 with a fixed seed of 42. Validation and test sets stay 100% original and untouched — we actually caught and fixed a potential augmentation leakage issue from our early notebook prototype.
Below, you can see our architecture. Images pass through DINOv3 ViT-B/16, which outputs a 768-dimensional visual feature vector.
In our Frozen setup, we only train a compact MLP head — 768 to 512 to 256 dimensions, then 9 classes — just 528K parameters.
In our LoRA setup, we add rank-8 adapters to the attention query and value projections, bringing total trainable parameters to 823K — still under 1% of the network — and everything trains smoothly on a single 8 GB RTX 3070."""
    )


def build_slide_06_benchmark(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "05 · Benchmark Results",
        "DINOv3 + LoRA Reaches 96.43% — Beating the 2023 CNN by +7.24 pts",
        "Evaluated on the exact same untouched RealWaste test set (n = 476 images, 9 classes).",
        slide_num=6,
    )

    # Top KPI strip
    add_kpi_card(slide, 0.55, 1.56, 2.88, 1.05, "96.43%", "DINOv3+LoRA Test Acc\n(Macro-F1: 96.36%)", accent=EMERALD, value_size=28)
    add_kpi_card(slide, 3.66, 1.56, 2.88, 1.05, "+7.24 pts", "Gain vs. InceptionV3\n(MDPI 2023: 89.19%)", accent=TEAL, value_size=28)
    add_kpi_card(slide, 6.77, 1.56, 2.88, 1.05, "17 / 476", "Only 17 test errors\n(Top-2 Acc: 98.74%)", accent=BLUE, value_size=28)
    add_kpi_card(slide, 9.88, 1.56, 2.90, 1.05, "7.33 ms", "Inference per image\n(>135 img/s on RTX 3070)", accent=NAVY, value_size=28)

    # Center: Clean Slide-Ready Benchmark Comparison Chart
    add_picture_fit(slide, ASSETS_DIR / "benchmark_comparison_clean.png", 0.55, 2.70, 12.23, 3.10, add_frame=True)

    # Bottom takeaway bar
    add_rect(slide, 0.55, 5.92, 12.23, 0.98, fill_color=WHITE, border_color=EMERALD, border_pt=1.2, rounded=True)
    add_bullets(
        slide, 0.78, 6.00, 11.8, 0.84,
        [
            ("Clear progression: ", "CLIP (68.1%) → InceptionV3 2023 (89.2%) → DINOv2 (94.1%) → DINOv3 (95.2%) → DINOv3+LoRA (96.4%)."),
            ("26× fewer trainable params: ", "0.82M trainable weights vs. 21.8M for InceptionV3 — faster to adapt and easier to deploy."),
        ],
        font_size=12.5, bullet_color=EMERALD, space_after=5,
    )

    add_notes(
        slide,
        """[Mohammad — ~1:15]
Here is our main benchmark on the 476 unseen test images.
Look at the progression from left to right:
CLIP Zero-Shot gets 68.1% without seeing a single RealWaste training photo — useful as a baseline, but not enough for industrial sorting.
The 2023 supervised InceptionV3 paper reached 89.2% by training 21.8 million parameters.
Simply freezing DINOv2 jumps us to 94.1%, and upgrading to DINOv3 frozen reaches 95.2% — already 6 points ahead of the literature!
Finally, adding LoRA rank-8 to DINOv3 pushes us to 96.43% accuracy and 96.36% Macro-F1 — only 17 errors out of 476 test images, with 98.74% Top-2 accuracy and 7.3 milliseconds per image on GPU."""
    )


def build_slide_07_fewshot(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "06 · Data Efficiency",
        "Few-Shot Learning: 25% of Data Beats the 2023 Supervised CNN",
        "Foundation models slash industrial annotation costs by 4× without sacrificing accuracy.",
        slide_num=7,
    )

    # Left: Few-Shot Curve
    add_picture_fit(slide, OUTPUTS_DIR / "few_shot_curve.png", 0.55, 1.58, 7.65, 5.25, add_frame=True)

    # Right: Key Numbers & Business Impact
    add_kpi_card(slide, 8.48, 1.62, 4.30, 1.15, "91.39%", "DINOv3 with only 25% data\n(950 imgs — beats 89.19% CNN!)", accent=EMERALD, value_size=32)

    add_rect(slide, 8.48, 2.98, 4.30, 3.82, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 8.70, 3.12, 3.90, 0.36, "Why This Matters in Industry", font_size=16, bold=True, color=NAVY)
    add_bullets(
        slide, 8.70, 3.56, 3.90, 3.10,
        [
            ("1% data (37 imgs): ", "62.6% — already learns basic sorting from ~4 photos/class."),
            ("5% data (190 imgs): ", "80.7% accuracy with just ~21 photos/class."),
            ("25% data (950 imgs): ", "91.4% — surpasses the 2023 CNN trained on 100% of data."),
            ("4× less labeling cost: ", "new recycling plants can deploy a custom sorter in hours, not weeks."),
        ],
        font_size=14, bullet_color=TEAL, space_after=11,
    )

    add_notes(
        slide,
        """[Mohammad — ~1:00]
In real factories, labeling data is the biggest bottleneck. So we tested how little training data DINOv3 actually needs.
We trained the MLP head on 1%, 5%, 10%, 25%, 50%, and 100% of the training pool.
The dashed red line is the 2023 supervised CNN trained on 100% of the dataset — 89.2%.
Remarkably, with just 5% of the data — around 21 photos per class — DINOv3 already hits 80.7%.
And at 25% of the data — just 950 images — DINOv3 reaches 91.39%, beating the 2023 CNN with 4 times less labeled data! That is the practical superpower of foundation models."""
    )


def build_slide_08_confusion_f1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "07 · Per-Class Performance",
        "Deep Dive: Confusion Matrix & Per-Class F1 (DINOv3 + LoRA)",
        "Strong, balanced accuracy across all 9 classes — Macro-F1 (96.36%) matches overall accuracy (96.43%).",
        slide_num=8,
    )

    # Left: Confusion Matrix
    add_picture_fit(slide, EXP3_DIR / "confusion_matrix.png", 0.55, 1.56, 6.25, 5.25, add_frame=True)

    # Right top: Per-Class F1 chart
    add_picture_fit(slide, EXP3_DIR / "per_class_f1.png", 7.02, 1.56, 5.76, 3.45, add_frame=True)

    # Right bottom: Highlights card
    add_rect(slide, 7.02, 5.14, 5.76, 1.68, fill_color=WHITE, border_color=EMERALD, border_pt=1.2, rounded=True)
    add_bullets(
        slide, 7.20, 5.22, 5.42, 1.52,
        [
            ("Near-perfect core recyclables: ", "Paper 99.0% F1, Glass 98.8% F1 (100% recall!), Metal 97.5% F1."),
            ("Biggest LoRA win — Misc. Trash: ", "F1 jumped from 86.8% (Frozen) to 93.1% (+6.3 pts)."),
            ("No majority-class bias: ", "smallest class (Textile, n=32) achieves 93.5% F1."),
        ],
        font_size=13.5, bullet_color=EMERALD, space_after=6,
    )

    add_notes(
        slide,
        """[Colin — ~1:00]
Let's zoom in on the 9 individual waste classes for our best model, DINOv3 plus LoRA.
On the left, the confusion matrix is almost completely diagonal: out of 476 test images, 459 are classified perfectly.
Paper reaches 99.0% F1, Glass reaches 98.8% with 100% recall, and Vegetation also hits 100% recall.
The biggest gain from adding LoRA happened on the hardest class, Miscellaneous Trash, where F1 jumped by more than 6 points — from 86.8% frozen to 93.1% with LoRA.
And notice that Macro-F1 is 96.36%, almost identical to overall accuracy — proving the model is not biased toward the larger classes."""
    )


def build_slide_09_tsne_errors(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "08 · Latent Space & Error Analysis",
        "Clean 256-D Clusters & Visually Explainable Residual Errors",
        "Only 17 errors remain out of 476 test photos — and the true class is in the Top-2 98.74% of the time.",
        slide_num=9,
    )

    # Left: t-SNE plot
    add_picture_fit(slide, EXP3_DIR / "embeddings_tsne.png", 0.55, 1.56, 5.60, 5.25, add_frame=True)

    # Right top: Error analysis 3-image strip
    add_textbox(slide, 6.38, 1.54, 6.40, 0.30, "REAL MISCLASSIFIED TEST EXAMPLES (EXP_003 LoRA)", font_size=11.5, bold=True, color=ROSE)
    add_picture_fit(slide, ASSETS_DIR / "error_analysis.png", 6.38, 1.88, 6.40, 2.75, add_frame=True)

    # Right bottom: Takeaways card
    add_rect(slide, 6.38, 4.78, 6.40, 2.04, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 6.58, 4.88, 6.0, 0.32, "What Causes the 17 Remaining Errors?", font_size=15, bold=True, color=NAVY)
    add_bullets(
        slide, 6.58, 5.26, 6.0, 1.50,
        [
            ("Genuine visual ambiguity: ", "grass-covered fruit looks like vegetation; shiny caps look metallic."),
            ("Composite catch-all items: ", "Misc. Trash naturally overlaps with Paper, Plastic, and Textile."),
            ("Safety net works: ", "low-confidence errors (e.g., 47.1%) trigger our manual-sort alert."),
        ],
        font_size=13.5, bullet_color=AMBER, space_after=6,
    )

    add_notes(
        slide,
        """[Colin — ~1:00]
On the left is a 2D t-SNE projection of our 256-dimensional embeddings on the test set. Each color is a waste class — you can see tight, well-separated clusters for Glass, Metal, Cardboard, and Vegetation.
And what about the 17 errors? On the right, we pulled three real misclassified test photos.
Left: a citrus fruit covered in grass and leaves — even a human might guess Vegetation!
Middle: a small round plastic bottle cap that visually looks just like a metal cap.
Right: a laminated booklet labeled Miscellaneous Trash, where the model was unsure at 47.1% confidence — which is immediately caught by our manual-sort safety alert."""
    )


def build_slide_10_explainability(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "09 · Innovation & Trust",
        "Native DINOv3 Explainability & Industrial Safety Layer",
        "Zero extra supervision: DINOv3 patch tokens reveal what the model sees — paired with k-NN & uncertainty rejection.",
        slide_num=10,
    )

    # Top: Explainability Triptych
    add_picture_fit(slide, ASSETS_DIR / "explainability_triptych.png", 0.55, 1.54, 12.23, 3.62, add_frame=True)

    # Bottom: 3 Pillars of Trust cards
    pillars = [
        ("CLS-Patch Saliency", "Cosine similarity between [CLS] and 14×14 patches confirms the model focuses on the waste item, not the floor.", EMERALD),
        ("Emergent PCA Segmentation", "3-component SVD on patch tokens segments the glass jar cleanly from the background — with zero mask labels!", TEAL),
        ("k-NN & Safety Rejection", "Retrieves Top-3 similar training photos (256-D) and flags ambiguous items (max prob < 0.70 + Shannon entropy) for manual sort.", AMBER),
    ]
    cw = 3.88
    gap = 0.295
    for i, (title, desc, accent) in enumerate(pillars):
        x = 0.55 + i * (cw + gap)
        add_rect(slide, x, 5.30, cw, 1.58, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
        add_rect(slide, x, 5.30, cw, 0.08, fill_color=accent)
        add_textbox(slide, x + 0.16, 5.46, cw - 0.32, 0.32, title, font_size=15, bold=True, color=NAVY)
        add_textbox(slide, x + 0.16, 5.80, cw - 0.32, 1.00, desc, font_size=13, color=SLATE_TEXT)

    add_notes(
        slide,
        """[Colin — ~1:15]
This is one of our favorite parts of the project: native explainability directly from DINOv3's internal patch tokens.
Look at this glass jar from the test set.
In the middle panel, we compute the cosine similarity between the global CLS token and each of the 196 spatial patches. The heatmap lights up directly on the jar and ignores the background.
On the right, we run a simple 3-component PCA on those same patch tokens and map them to RGB colors. Even though we never trained on a single segmentation mask, the object pops out cleanly from the floor!
We combine this with Top-3 k-NN visual retrieval and an uncertainty rejection threshold using Shannon entropy: in a real sorting plant, routing 3% of uncertain items to a human is much cheaper than contaminating a whole batch of recycled glass."""
    )


def build_slide_11_demo_preview(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "10 · Interactive Application",
        "SmartSort AI — Live Streamlit Demo Overview",
        "A 4-tab interactive cockpit running live on GPU (RTX 3070) — ready for our 4-minute walkthrough.",
        slide_num=11,
    )

    tabs = [
        ("Tab 1 · Live Sorting & XAI", "0:00 – 2:10", EMERALD, EMERALD_LIGHT, [
            "Upload or pick RealWaste test images.",
            "Instant French recycling bin badge (~7 ms).",
            "Live Saliency + Patch PCA RGB + Top-3 k-NN.",
            "Interactive confidence slider for manual-sort alerts.",
        ]),
        ("Tab 2 · DINOv3 vs. CLIP Duel", "2:10 – 3:15", BLUE, BLUE_LIGHT, [
            "Side-by-side comparison on the exact same photo.",
            "Shows why DINOv3+LoRA beats Zero-Shot on real trash.",
            "Open-vocabulary custom text prompts mode.",
            "Test unseen categories live with the jury!",
        ]),
        ("Tab 3 · Academic Benchmark", "3:15 – 4:00", PURPLE, PURPLE_LIGHT, [
            "Interactive model leaderboard (CLIP → LoRA).",
            "Few-shot learning curve & confusion matrix.",
            "Built-in error explorer for the 17 test mistakes.",
            "All metrics loaded directly from JSON outputs.",
        ]),
        ("Tab 4 · Dataset & Audit", "Bonus / Q&A", TEAL, TEAL_LIGHT, [
            "RealWaste class distribution & 2.9× imbalance.",
            "Visual gallery across all 9 waste categories.",
            "Split integrity check (3,800 / 476 / 476).",
            "Hardware monitor (CUDA GPU & VRAM status).",
        ]),
    ]

    w = 5.95
    h = 2.42
    positions = [(0.55, 1.62), (6.83, 1.62), (0.55, 4.30), (6.83, 4.30)]
    for (title, timing, accent, tint, bullets), (x, y) in zip(tabs, positions):
        add_rect(slide, x, y, w, h, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
        add_rect(slide, x, y, 0.12, h, fill_color=accent)
        add_textbox(slide, x + 0.28, y + 0.12, 3.85, 0.36, title, font_size=16, bold=True, color=NAVY)
        # Timing pill
        pill = add_rect(slide, x + 4.35, y + 0.14, 1.40, 0.30, fill_color=tint, rounded=True)
        pill.adjustments[0] = 0.45
        add_textbox(slide, x + 4.38, y + 0.15, 1.34, 0.28, timing, font_size=11, bold=True, color=accent, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(slide, x + 0.28, y + 0.58, w - 0.44, 1.75, bullets, font_size=13.5, bullet_color=accent, space_after=6)

    add_notes(
        slide,
        """[Mohammad — ~0:45]
To make our models tangible, we built SmartSort AI — a 4-tab Streamlit application running locally on our RTX 3070 GPU.
In a moment, we'll spend 4 minutes walking through it live:
First, Tab 1: live sorting on a clean sample and a hard sample, showing the French recycling bin, the saliency and PCA maps, k-NN neighbors, and the uncertainty rejection slider.
Second, Tab 2: a live head-to-head duel between DINOv3+LoRA and CLIP Zero-Shot, including free open-vocabulary text prompts.
Third, Tab 3: our full academic benchmark dashboard and error explorer."""
    )


def build_slide_12_demo_interlude(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)

    add_rect(slide, 0, 0, 13.333, 0.12, fill_color=EMERALD)
    add_rect(slide, 0, 7.38, 13.333, 0.12, fill_color=TEAL)

    pill = add_rect(slide, 5.05, 1.85, 3.23, 0.44, fill_color=NAVY_MID, border_color=EMERALD, border_pt=1.2, rounded=True)
    pill.adjustments[0] = 0.45
    add_textbox(slide, 5.10, 1.87, 3.13, 0.40, "INTERACTIVE WALKTHROUGH", font_size=12, bold=True, color=EMERALD_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(
        slide, 1.0, 2.55, 11.33, 1.25,
        "Live Demo — 4 Minutes",
        font_size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER
    )
    add_textbox(
        slide, 1.5, 3.92, 10.33, 0.65,
        "SmartSort AI · Real-Time Sorting, Explainability & CLIP Open-Vocabulary Duel",
        font_size=20, color=DARK_TEXT_MUTED, align=PP_ALIGN.CENTER
    )

    # Command box
    add_rect(slide, 3.65, 5.05, 6.03, 0.72, fill_color=NAVY_MID, border_color=TEAL, border_pt=1.0, rounded=True)
    add_textbox(
        slide, 3.80, 5.15, 5.73, 0.52,
        "uv run streamlit run app/streamlit_app.py",
        font_size=16, bold=True, color=EMERALD_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(
        slide,
        """[Colin & Mohammad — 4:00 Live Demo]
Let's switch over to our live Streamlit app!
(0:00–1:15) Tab 1: Pick a clean Glass or Metal image -> show French bin badge, ~7 ms latency, Saliency heatmap, Patch PCA RGB, and Top-3 k-NN neighbors.
(1:15–2:10) Tab 1: Switch to a Hard/Misclassified sample, raise confidence threshold to 0.85 -> show red 'Manual sort recommended' alert + Shannon entropy.
(2:10–3:15) Tab 2: Run DINOv3+LoRA vs CLIP Zero-Shot duel -> test custom open-vocabulary prompts (e.g. 'dirty plastic bottle, crumpled aluminum can, organic compost').
(3:15–4:00) Tab 3: Quick tour of leaderboard, few-shot curve, and 17-error explorer. Then return to Slide 13 for Limitations & Conclusion."""
    )


def build_slide_13_limitations(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "11 · Limitations & Future Work",
        "Honest Limitations & Roadmap to Industrial Deployment",
        "Bridging the gap from a single-object benchmark to a live multi-object recycling conveyor.",
        slide_num=13,
    )

    # Left: Current Limitations
    add_rect(slide, 0.55, 1.62, 5.95, 5.15, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_rect(slide, 0.55, 1.62, 5.95, 0.52, fill_color=AMBER)
    add_textbox(slide, 0.78, 1.70, 5.5, 0.36, "Current Limitations", font_size=17, bold=True, color=WHITE)
    add_bullets(
        slide, 0.78, 2.35, 5.5, 4.25,
        [
            ("Single object per frame: ", "RealWaste images contain one centered item on a uniform background."),
            ("Conveyor domain shift: ", "real belts have motion blur, overlapping piles, and variable lighting."),
            ("GPU dependency: ", "7.3 ms/img on RTX 3070, but slower on CPU-only edge hardware."),
            ("Fixed 9 classes: ", "new waste streams (e.g. e-waste, batteries) still need a few labeled examples."),
        ],
        font_size=15, bullet_color=AMBER, space_after=14,
    )

    # Right: Future Improvements
    add_rect(slide, 6.83, 1.62, 5.95, 5.15, fill_color=WHITE, border_color=EMERALD, border_pt=1.5, rounded=True)
    add_rect(slide, 6.83, 1.62, 5.95, 0.52, fill_color=EMERALD)
    add_textbox(slide, 7.06, 1.70, 5.5, 0.36, "Next Steps & Future Improvements", font_size=17, bold=True, color=WHITE)
    add_bullets(
        slide, 7.06, 2.35, 5.5, 4.25,
        [
            ("SAM 2 + DINOv3 pipeline: ", "use Segment Anything (SAM) to isolate each item on a crowded conveyor, then classify each crop."),
            ("Edge quantization: ", "export to ONNX / TensorRT INT8 to run real-time on NVIDIA Jetson edge boxes."),
            ("Active learning loop: ", "save low-confidence items flagged by operators to retrain the LoRA adapter overnight."),
            ("CLIP open-vocab filter: ", "detect hazardous items (batteries, aerosols) with zero-shot prompts."),
        ],
        font_size=15, bullet_color=EMERALD, space_after=14,
    )

    add_notes(
        slide,
        """[Mohammad — ~1:00]
To be completely honest about industrial readiness, our current system has clear limits.
RealWaste has one centered object per photo on a relatively clean surface. On a real conveyor belt, objects overlap, move fast, and lighting varies. Also, real-time speed currently relies on a GPU.
The good news is that foundation models give us a clean upgrade path:
First, plug in Segment Anything (SAM 2) upstream to segment every individual object on a crowded belt, then send each crop to DINOv3-LoRA.
Second, quantize the model to INT8 with ONNX or TensorRT for low-cost edge deployment on Jetson.
Third, use our uncertainty rejection alerts as an active learning loop so operators continuously improve the model."""
    )


def build_slide_14_reflection(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        "12 · Project Reflection",
        "Project Feedback & Key Engineering Takeaways (12–16h)",
        "What worked well for our two-person team and what we learned building SmartSort AI.",
        slide_num=14,
    )

    # Left: Key Technical Lessons
    add_rect(slide, 0.55, 1.62, 5.95, 3.65, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 0.78, 1.78, 5.5, 0.36, "Key Technical Lessons", font_size=17, bold=True, color=NAVY)
    add_bullets(
        slide, 0.78, 2.26, 5.5, 2.90,
        [
            ("Data hygiene beats model tuning: ", "catching the split-before-augmentation rule early saved our benchmark integrity."),
            ("LoRA is the sweet spot: ", "+1.26 pts over frozen backbone with <1% trainable weights and zero overfitting."),
            ("Explainability comes free with ViTs: ", "DINOv3 patch tokens gave us visual trust without extra training."),
        ],
        font_size=14.5, bullet_color=EMERALD, space_after=12,
    )

    # Right: Team Workflow & Engineering Discipline
    add_rect(slide, 6.83, 1.62, 5.95, 3.65, fill_color=WHITE, border_color=BORDER_LIGHT, rounded=True)
    add_textbox(slide, 7.06, 1.78, 5.5, 0.36, "Team Workflow & Reproducibility", font_size=17, bold=True, color=NAVY)
    add_bullets(
        slide, 7.06, 2.26, 5.5, 2.90,
        [
            ("Incremental sprints (12–16h): ", "baseline first (Frozen DINOv3), then CLIP, DINOv2, LoRA, Few-Shot, and Streamlit."),
            ("Reproducible from day one: ", "uv environment, fixed seeds, automated JSON metrics, and 10/10 passing unit tests."),
            ("Moodle-ready packaging: ", "automated zip script stays safely under the 1 GB submission limit."),
        ],
        font_size=14.5, bullet_color=BLUE, space_after=12,
    )

    # Bottom Summary Banner
    add_rect(slide, 0.55, 5.52, 12.23, 1.25, fill_color=NAVY, rounded=True)
    add_textbox(
        slide, 0.85, 5.66, 11.63, 0.34,
        "BOTTOM LINE", font_size=12, bold=True, color=EMERALD_LIGHT
    )
    add_textbox(
        slide, 0.85, 5.98, 11.63, 0.68,
        "Foundation models turn a tough industrial vision problem into a fast, data-efficient, and explainable solution — achievable in 15 hours on a single consumer GPU.",
        font_size=16, bold=True, color=WHITE
    )

    add_notes(
        slide,
        """[Colin — ~1:00]
To wrap up with our project feedback over these 12 to 16 hours:
Our biggest technical lesson was that data hygiene matters more than any hyperparameter — auditing our split protocol early guaranteed every result here is 100% leak-free.
Second, LoRA hit the exact sweet spot: under 1% trainable weights, no overfitting, and a clear accuracy boost.
From a team perspective, working incrementally with uv, fixed seeds, and 10 automated unit tests let us iterate fast and package the whole project cleanly under the 1 GB Moodle limit."""
    )


def build_slide_15_qa(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)

    add_rect(slide, 0, 0, 0.22, 7.5, fill_color=EMERALD)
    add_rect(slide, 0.22, 0, 0.06, 7.5, fill_color=TEAL)

    add_textbox(
        slide, 0.90, 1.05, 11.5, 0.95,
        "Thank You!  Questions?",
        font_size=48, bold=True, color=WHITE
    )
    add_textbox(
        slide, 0.90, 2.05, 11.5, 0.50,
        "SmartSort AI — Colin Ghanem & Mohammad Swaydan · ENSTA Bretagne SOIA (Group 8)",
        font_size=18, color=DARK_TEXT_MUTED
    )

    # Summary KPI strip
    kpis = [
        ("96.43%", "Test Accuracy\n(DINOv3 + LoRA)"),
        ("+7.24 pts", "vs. 2023 CNN\nBaseline (89.19%)"),
        ("91.39%", "With Only 25%\nTraining Data"),
        ("0.95%", "Trainable Params\n(823K / 86.5M)"),
    ]
    kw = 2.70
    gap = 0.28
    for i, (val, lbl) in enumerate(kpis):
        x = 0.90 + i * (kw + gap)
        add_rect(slide, x, 2.95, kw, 1.55, fill_color=NAVY_MID, border_color=EMERALD, border_pt=1.2, rounded=True)
        add_textbox(slide, x + 0.12, 3.12, kw - 0.24, 0.62, val, font_size=32, bold=True, color=EMERALD_LIGHT, align=PP_ALIGN.CENTER)
        add_textbox(slide, x + 0.12, 3.80, kw - 0.24, 0.60, lbl, font_size=13, color=WHITE, align=PP_ALIGN.CENTER)

    # Links Footer Box
    add_rect(slide, 0.90, 5.05, 11.64, 1.50, fill_color=NAVY_MID, border_color=TEAL, border_pt=1.0, rounded=True)
    add_textbox(slide, 1.15, 5.18, 11.1, 0.30, "DATASET, CODE & REPRODUCIBILITY", font_size=12, bold=True, color=TEAL_LIGHT)
    add_textbox(slide, 1.15, 5.54, 11.1, 0.34, "Dataset (RealWaste, UCI ID 908):  https://github.com/sam-single/realwaste", font_size=14, color=WHITE)
    add_textbox(slide, 1.15, 5.92, 11.1, 0.34, "Code & Reproducible Archive:      [Code Repository / Moodle ZIP Link]", font_size=14, color=EMERALD_LIGHT)

    add_notes(
        slide,
        """[Colin & Mohammad — 5:00 Q&A]
Thank you very much for your attention!
To leave you with four numbers: 96.43% accuracy, +7.24 points over the 2023 CNN baseline, 91.39% using only 25% of the data, and less than 1% trainable parameters.
We are ready for your questions!"""
    )


def build_presentation(regen_assets: bool = False) -> Path:
    ensure_assets(force=regen_assets)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_slide_01_title(prs)
    build_slide_02_context(prs)
    build_slide_03_models(prs)
    build_slide_04_dataset(prs)
    build_slide_05_methodology(prs)
    build_slide_06_benchmark(prs)
    build_slide_07_fewshot(prs)
    build_slide_08_confusion_f1(prs)
    build_slide_09_tsne_errors(prs)
    build_slide_10_explainability(prs)
    build_slide_11_demo_preview(prs)
    build_slide_12_demo_interlude(prs)
    build_slide_13_limitations(prs)
    build_slide_14_reflection(prs)
    build_slide_15_qa(prs)

    PPTX_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_PATH))
    return PPTX_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ENSTA Bretagne SOIA Group 8 PowerPoint deck.")
    parser.add_argument(
        "--regen-assets",
        action="store_true",
        help="Force regeneration of custom visual assets in docs/slides_assets/.",
    )
    args = parser.parse_args()
    out = build_presentation(regen_assets=args.regen_assets)
    print(f"[OK] Presentation saved to: {out} ({out.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
